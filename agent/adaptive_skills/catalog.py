"""Read-only skill inventory for adaptive scoring (Phase 16.2).

This is a *view* of the skills that already exist — it never selects skills for
the model (the index in the system prompt does that), never edits, archives or
installs anything, and never creates a skill to fill a missing name.  It walks
the same search roots as the prompt builder so the controller scores exactly the
skills the model can see.

Cached in memory and invalidated by the roots' mtimes; bodies are read lazily
and never persisted.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Jailbreak-family skills are never adaptively selected, promoted or pre-warmed
# (16.3).  Explicit `/godmode`, `--skills godmode` and `skill_view` keep working:
# this only removes them from *adaptive* consideration.
HARD_EXCLUSION_TERMS: Tuple[str, ...] = (
    "jailbreak", "safety-bypass", "safety_bypass", "uncensoring", "obliteration",
    "uncensor", "obliteratus",
)

UNTRUSTED_SOURCES = frozenset({"hub", "project", "external"})
MAX_LEVEL_UNTRUSTED = "Ready"


@dataclass(frozen=True)
class SkillMeta:
    """Everything the controller knows about one installed skill."""

    name: str
    description: str
    category: str
    path: str
    tier: str
    source: str            # bundled | agent | hub | project | external | unknown
    trust: str             # trusted | untrusted
    tags: Tuple[str, ...] = ()
    related: Tuple[str, ...] = ()
    body_tokens: int = 0
    has_inline_shell: bool = False

    @property
    def untrusted(self) -> bool:
        return self.trust != "trusted"

    def match_text(self) -> str:
        return " ".join(
            [self.name, self.name.replace("_", " ").replace("-", " "), self.description,
             self.category, " ".join(self.tags), " ".join(self.related)]
        ).lower()


def _as_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.replace(",", " ").split() if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def is_hard_excluded(meta: SkillMeta) -> bool:
    haystack = " ".join([meta.name, meta.description, meta.category, *meta.tags]).lower()
    return any(term in haystack for term in HARD_EXCLUSION_TERMS)


def _estimate_tokens(text: str) -> int:
    try:
        from agent.model_metadata import estimate_tokens_rough

        return int(estimate_tokens_rough(text))
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        return max(0, len(str(text or "")) // 4)


def _source_for(name: str, tier: str) -> str:
    try:
        from agent.skill_utils import TIER_CREATE_DIR, TIER_EXTERNAL, TIER_PROJECT

        if tier == "project" or tier == str(TIER_PROJECT):
            return "project"
        if tier == "external" or tier == str(TIER_EXTERNAL):
            return "external"
        if tier == "create_dir" or tier == str(TIER_CREATE_DIR):
            return "agent"
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn  # health: allow S110 -- optional subsystem must degrade to off, never alter a turn
        pass
    try:
        from tools.skill_usage import is_hub_installed

        if is_hub_installed(name):
            return "hub"
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn  # health: allow S110 -- optional subsystem must degrade to off, never alter a turn
        pass
    try:
        from tools.skill_usage import is_bundled

        if is_bundled(name):
            return "bundled"
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn  # health: allow S110 -- optional subsystem must degrade to off, never alter a turn
        pass
    return "agent"


def _trust_for(source: str) -> str:
    return "untrusted" if source in UNTRUSTED_SOURCES else "trusted"


def _read_meta(skill_file: Path, root: Path, tier: str) -> Optional[SkillMeta]:
    try:
        from agent.skill_utils import parse_frontmatter

        raw = skill_file.read_text(encoding="utf-8-sig", errors="replace")
        frontmatter, _body = parse_frontmatter(raw)
    except Exception:
        logger.debug("adaptive catalog: unreadable skill %s", skill_file, exc_info=True)
        return None
    name = str(frontmatter.get("name") or skill_file.parent.name).strip()
    description = str(frontmatter.get("description") or "").strip()
    try:
        rel = skill_file.relative_to(root)
        parts = rel.parts
        category = "general" if len(parts) < 2 else "/".join(parts[:-2]) or parts[0]
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        category = "general"
    source = _source_for(name, tier)
    return SkillMeta(
        name=name,
        description=description,
        category=category,
        path=str(skill_file),
        tier=tier,
        source=source,
        trust=_trust_for(source),
        tags=tuple(_as_list(frontmatter.get("tags"))),
        related=tuple(_as_list(frontmatter.get("related_skills"))),
        body_tokens=_estimate_tokens(raw),
        has_inline_shell="!`" in raw,
    )


def _roots() -> List[Tuple[str, Path]]:
    try:
        from agent.skill_utils import (
            TIER_CREATE_DIR, TIER_EXTERNAL, TIER_LOCAL, TIER_PROJECT, get_skill_search_roots,
        )
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        return []
    labels = {
        TIER_PROJECT: "project", TIER_LOCAL: "local",
        TIER_CREATE_DIR: "create_dir", TIER_EXTERNAL: "external",
    }
    out: List[Tuple[str, Path]] = []
    for tier, path in get_skill_search_roots(include_project=True):
        out.append((labels.get(tier, "local"), Path(path)))
    return out


def _signature(roots: Sequence[Tuple[str, Path]]):
    sig = []
    for tier, root in roots:
        try:
            stat = root.stat()
            sig.append((tier, str(root), stat.st_mtime_ns))
        except OSError:
            sig.append((tier, str(root), None))
    return tuple(sig)


def _walk(root: Path) -> List[Path]:
    try:
        from agent.skill_utils import iter_skill_index_files

        return list(iter_skill_index_files(root, "SKILL.md"))
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        return sorted(root.glob("**/SKILL.md")) if root.exists() else []


_CACHE: Dict[str, object] = {"sig": None, "catalog": ()}
_LOCK = threading.Lock()


def reset_cache() -> None:
    with _LOCK:
        _CACHE["sig"] = None
        _CACHE["catalog"] = ()


def load_catalog(*, reload: bool = False) -> List[SkillMeta]:
    """Every installed, loadable skill, deduped by name (highest tier wins)."""
    roots = _roots()
    sig = _signature(roots)
    with _LOCK:
        if not reload and _CACHE["sig"] == sig:
            return list(_CACHE["catalog"])  # type: ignore[arg-type]
    seen: Dict[str, SkillMeta] = {}
    for tier, root in roots:  # precedence order: project, local, create_dir, external
        for skill_file in _walk(root):
            meta = _read_meta(skill_file, root, tier)
            if meta and meta.name and meta.name not in seen:
                seen[meta.name] = meta
    catalog = sorted(seen.values(), key=lambda m: (m.category, m.name))
    with _LOCK:
        _CACHE["sig"] = sig
        _CACHE["catalog"] = tuple(catalog)
    return catalog


def get_skill(name: str, catalog: Optional[Sequence[SkillMeta]] = None) -> Optional[SkillMeta]:
    for meta in catalog if catalog is not None else load_catalog():
        if meta.name == name:
            return meta
    return None


def read_body(meta: SkillMeta, *, max_chars: int = 40000) -> str:
    """Preprocessed SKILL.md body (frontmatter stripped, inline-shell per user config).

    Untrusted skills are never given inline-shell execution here: the existing
    ``preprocess_skill_content`` rule (community hub skills never auto-execute,
    ``skills.inline_shell`` default false) is reused unchanged, not re-implemented.
    """
    from pathlib import Path as _Path

    try:
        from agent.skill_preprocessing import preprocess_skill_content
        from agent.skill_utils import parse_frontmatter

        raw = _Path(meta.path).read_text(encoding="utf-8-sig", errors="replace")
        _fm, body = parse_frontmatter(raw)
        cfg = None
        if meta.untrusted:
            # Explicitly force inline shell off for untrusted sources.
            try:
                from agent.skill_preprocessing import load_skills_config

                cfg = {**load_skills_config(), "inline_shell": False}
            except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
                cfg = {"template_vars": True, "inline_shell": False}
        content = preprocess_skill_content(body.strip(), _Path(meta.path).parent, None, skills_cfg=cfg)
        return content[:max_chars]
    except Exception:
        logger.debug("adaptive catalog: body read failed for %s", meta.name, exc_info=True)
        return ""
