"""Local comparison (spec 17.6).

Answers "does this instance already have it, have part of it, or have something of
its own in the same place?" using deterministic git evidence — patch-ids,
``git cherry``, provenance trailers, symbol search — plus an ownership class per
touched file. Text equality is never the answer when both sides implement a feature.

Also inventories untracked and ignored files: a clean ``git status`` does not mean
nothing needs protecting.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .sources import Git

# -- states (spec 17.6) ------------------------------------------------------
MISSING = "Missing"
EQUIVALENT = "Present and equivalent"
OUTDATED = "Present but outdated"
PARTIAL = "Partially implemented"
LOCALLY_CUSTOMIZED = "Locally customized"
CONFLICTING = "Conflicting"
SUPERSEDED = "Superseded"
INCOMPATIBLE = "Incompatible"

COMPARISON_STATES = (MISSING, EQUIVALENT, OUTDATED, PARTIAL, LOCALLY_CUSTOMIZED,
                     CONFLICTING, SUPERSEDED, INCOMPATIBLE)

# -- ownership classes -------------------------------------------------------
ORIGINAL_UPSTREAM = "original-upstream"
MODIFIED_UPSTREAM = "locally-modified-upstream"
CUSTOM = "fully-custom"
INTEGRATED = "previously-integrated-upstream"
LOCAL_CONFIG = "local-config-and-dependencies"

CONFIG_PATHS = ("config.yaml", "cli-config.yaml", "hermes_cli/config_defaults.py",
                "pyproject.toml", "uv.lock", "package.json", "package-lock.json",
                ".env", ".env.local")

_SYMBOL_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)",
                        re.MULTILINE)


def normalise_path(path: str) -> str:
    return str(path).replace("\\", "/").lstrip("./")


def compute_patch_id(git: Git, sha: str) -> Optional[str]:
    """``git show <sha> | git patch-id --stable`` — stable across rebases."""
    diff = git.run("show", "--no-color", "--format=", "--patch", sha, check=False)
    if diff.returncode != 0 or not diff.stdout.strip():
        return None
    pid = git.run("patch-id", "--stable", stdin_text=diff.stdout, check=False)
    if pid.returncode != 0:
        return None
    text = pid.stdout.strip()
    return text.split()[0] if text else None


def patch_ids_for_paths(git: Git, ref: str, paths: Sequence[str], *,
                        limit: int = 200) -> Dict[str, str]:
    """Map patch-id → commit sha for local commits that touch ``paths``."""
    if not paths:
        return {}
    out = git.run("log", f"-n{limit}", "--format=%H", ref, "--", *paths, check=False)
    mapping: Dict[str, str] = {}
    for sha in out.stdout.split():
        pid = compute_patch_id(git, sha)
        if pid:
            mapping.setdefault(pid, sha)
    return mapping


def cherry_status(git: Git, head_ref: str, upstream_ref: str,
                  sha: str) -> Optional[str]:
    """``git cherry <head> <upstream>`` status for ``sha``: ``-`` present, ``+`` not."""
    out = git.run("cherry", head_ref, upstream_ref, check=False)
    if out.returncode != 0:
        return None
    prefix = sha[:8]
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].startswith(prefix):
            return parts[0]
    return None


def trailer_lookup(git: Git, upstream_sha: str, *, ref: str = "HEAD") -> List[str]:
    """Local commits carrying ``Upstream-Commit: <sha>`` (provenance, spec 17.12)."""
    out = git.run("log", ref, f"--fixed-strings", f"--grep=Upstream-Commit: {upstream_sha}",
                  "--format=%H", check=False)
    if out.returncode != 0:
        return []
    return [s for s in out.stdout.split() if s]


def trailer_provenance(git: Git, ref: str = "HEAD") -> List[Dict[str, str]]:
    out = git.run("log", ref, "--format=%H%x1f%B%x1e", check=False)
    records: List[Dict[str, str]] = []
    for chunk in out.stdout.split("\x1e"):
        if "\x1f" not in chunk:
            continue
        local_sha, body = chunk.strip().split("\x1f", 1)
        trailers = {}
        for line in body.splitlines():
            for key in ("Upstream-Commit", "Upstream-PR", "Upstream-Issue",
                        "RUSIE-Candidate", "RUSIE-Batch"):
                if line.strip().startswith(f"{key}:"):
                    trailers[key] = line.split(":", 1)[1].strip()
        if trailers:
            records.append({"local_sha": local_sha, **trailers})
    return records


def content_hash(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def symbols_in(path: Path) -> List[str]:
    try:
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    return _SYMBOL_RE.findall(text)


def _has_provenance(git: Git, path: str, *, ref: str = "HEAD", limit: int = 30) -> bool:
    out = git.run("log", f"-n{limit}", "--format=%B", ref, "--", path, check=False)
    return "Upstream-Commit:" in (out.stdout or "")


def ownership(git: Git, path: str, *, merge_base: Optional[str],
              ref: str = "HEAD") -> str:
    """Ownership class for one file, from ``git log`` against the merge-base."""
    path = normalise_path(path)
    if _has_provenance(git, path, ref=ref):
        return INTEGRATED
    existed_upstream = False
    if merge_base:
        out = git.run("log", "-n1", "--format=%H", merge_base, "--", path, check=False)
        existed_upstream = out.returncode == 0 and bool(out.stdout.strip())
    local_commits = git.run("log", "-n1", "--format=%H", f"{merge_base or ref}..{ref}",
                            "--", path, check=False)
    modified_locally = local_commits.returncode == 0 and bool(local_commits.stdout.strip())
    if not existed_upstream:
        return CUSTOM
    if modified_locally:
        return MODIFIED_UPSTREAM
    return ORIGINAL_UPSTREAM


def ownership_for_config(path: str) -> Optional[str]:
    path = normalise_path(path)
    if path in CONFIG_PATHS or path.endswith((".lock", "package-lock.json")):
        return LOCAL_CONFIG
    return None


def merge_base(git: Git, a: str, b: str) -> Optional[str]:
    out = git.run("merge-base", a, b, check=False)
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


@dataclass
class Inventory:
    tracked_modified: List[str] = field(default_factory=list)
    untracked: List[str] = field(default_factory=list)
    ignored: List[str] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)
    protected: List[str] = field(default_factory=list)

    @property
    def user_owned(self) -> List[str]:
        return sorted(set(self.untracked) | set(self.ignored) | set(self.extra))

    def as_dict(self) -> Dict[str, Any]:
        return {"tracked_modified": list(self.tracked_modified),
                "untracked": list(self.untracked), "ignored": list(self.ignored),
                "extra": list(self.extra), "protected": list(self.protected),
                "user_owned_count": len(self.user_owned)}


def inventory(git: Git, *, extra_paths: Iterable[Path] = ()) -> Inventory:
    """Untracked, ignored and user-data files — the things a clean tree hides."""
    out = git.run("status", "--ignored", "--porcelain", "-z", check=False).stdout
    inv = Inventory()
    for entry in out.split("\x00"):
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        path = normalise_path(path)
        if code == "??":
            inv.untracked.append(path)
        elif code == "!!":
            inv.ignored.append(path)
        elif code.strip():
            inv.tracked_modified.append(path)
    for path in extra_paths:
        p = Path(path)
        if p.exists():
            inv.extra.append(str(p))
    inv.protected = sorted(set(inv.untracked) | set(inv.ignored) | set(inv.extra))
    return inv


@dataclass
class Comparison:
    state: str
    reason: str
    matched_members: List[str] = field(default_factory=list)
    missing_members: List[str] = field(default_factory=list)
    ownership: Dict[str, str] = field(default_factory=dict)
    local_symbols: List[str] = field(default_factory=list)
    inventory: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def needs_integration(self) -> bool:
        return self.state in (MISSING, OUTDATED, PARTIAL)

    @property
    def needs_review(self) -> bool:
        return self.state in (CONFLICTING, INCOMPATIBLE, LOCALLY_CUSTOMIZED)

    def as_dict(self) -> Dict[str, Any]:
        return {"state": self.state, "reason": self.reason,
                "matched_members": list(self.matched_members),
                "missing_members": list(self.missing_members),
                "ownership": dict(self.ownership),
                "local_symbols": list(self.local_symbols),
                "inventory": dict(self.inventory), "evidence": dict(self.evidence)}


def compare(ledger, git: Git, group, *, upstream_ref: str, ref: str = "HEAD",
            repo_root: Optional[Path] = None,
            inventory_extra: Iterable[Path] = ()) -> Comparison:
    """Classify one feature group against the local checkout.

    ``group`` is a :class:`agent.upstream.features.FeatureGroup` (or its dict form
    with ``members``).
    """
    members = (getattr(group, "effective_members", None)
               or [m for m in getattr(group, "members", [])])
    files = [normalise_path(f) for f in (getattr(group, "files", None) or [])]
    base = merge_base(git, ref, upstream_ref)
    own = {f: (ownership_for_config(f) or ownership(git, f, merge_base=base, ref=ref))
           for f in files}
    inv = inventory(git, extra_paths=inventory_extra)

    if getattr(group, "fully_reverted", False):
        return Comparison(SUPERSEDED, "upstream reverted the feature; nothing to integrate",
                          ownership=own, inventory=inv.as_dict())

    # 1. provenance trailer: we already integrated this exact upstream commit.
    trailers = []
    for member in members:
        trailers.extend(trailer_lookup(git, member.sha, ref=ref))
    if trailers:
        return Comparison(EQUIVALENT, "provenance trailer Upstream-Commit matches",
                          matched_members=[m.sha for m in members],
                          ownership=own, inventory=inv.as_dict(),
                          evidence={"trailers": trailers})

    # 2. patch-id / git cherry: the same change is already in local history.
    local_pids = patch_ids_for_paths(git, ref, files)
    matched: List[str] = []
    missing: List[str] = []
    for member in members:
        pid = compute_patch_id(git, member.sha)
        status = cherry_status(git, ref, upstream_ref, member.sha)
        if (pid and pid in local_pids) or status == "-":
            matched.append(member.sha)
        else:
            missing.append(member.sha)

    if members and not missing:
        return Comparison(EQUIVALENT, "patch-id/git cherry match for every commit",
                          matched_members=matched, ownership=own,
                          inventory=inv.as_dict(),
                          evidence={"local_patch_ids": len(local_pids)})
    if matched and missing:
        return Comparison(PARTIAL, f"{len(matched)}/{len(members)} commits already present",
                          matched_members=matched, missing_members=missing,
                          ownership=own, inventory=inv.as_dict())

    # 3. local files: symbols present? locally modified? absent?
    local_syms: List[str] = []
    present_files: List[str] = []
    for f in files:
        p = (Path(repo_root) / f) if repo_root else Path(f)
        if p.exists():
            present_files.append(f)
            local_syms.extend(symbols_in(p))

    classes = set(own.values())
    if INCOMPATIBLE_OWNERSHIP.intersection(classes) and present_files:
        return Comparison(CONFLICTING, "feature touches fully-custom local files",
                          missing_members=missing, ownership=own,
                          local_symbols=sorted(set(local_syms)),
                          inventory=inv.as_dict())
    if MODIFIED_UPSTREAM in classes and present_files:
        shared = set(local_syms) & set(getattr(group, "symbols", ()) or ())
        state = OUTDATED if shared else LOCALLY_CUSTOMIZED
        return Comparison(state, "local files were modified away from upstream",
                          missing_members=missing, ownership=own,
                          local_symbols=sorted(set(local_syms)),
                          inventory=inv.as_dict())
    if present_files and set(getattr(group, "symbols", ()) or ()):
        shared = set(local_syms) & set(getattr(group, "symbols", ()) or ())
        if shared:
            return Comparison(LOCALLY_CUSTOMIZED,
                              "same symbols exist locally with different text",
                              missing_members=missing, ownership=own,
                              local_symbols=sorted(shared), inventory=inv.as_dict())
    return Comparison(MISSING, "no equivalent change found locally",
                      missing_members=[m.sha for m in members], ownership=own,
                      local_symbols=sorted(set(local_syms)),
                      inventory=inv.as_dict())


INCOMPATIBLE_OWNERSHIP = frozenset({CUSTOM})


def compare_to_state(comparison: Comparison) -> str:
    """Map a comparison to the candidate state it implies (spec 17.11)."""
    from .ledger import (STATE_ALREADY_PRESENT, STATE_CLASSIFIED, STATE_NEEDS_REVIEW,
                         STATE_READY, STATE_SUPERSEDED)

    return {
        MISSING: STATE_CLASSIFIED,
        EQUIVALENT: STATE_ALREADY_PRESENT,
        SUPERSEDED: STATE_SUPERSEDED,
        PARTIAL: STATE_READY,
        OUTDATED: STATE_READY,
        LOCALLY_CUSTOMIZED: STATE_NEEDS_REVIEW,
        CONFLICTING: STATE_NEEDS_REVIEW,
        INCOMPATIBLE: STATE_NEEDS_REVIEW,
    }.get(comparison.state, STATE_CLASSIFIED)


def user_code_conflict(git: Git, paths: Sequence[str], *, merge_base_ref: str,
                       ref: str = "HEAD") -> bool:
    """True when a would-be hunk touches custom or locally-modified code."""
    for path in paths:
        cls = ownership_for_config(path) or ownership(git, path,
                                                      merge_base=merge_base_ref, ref=ref)
        if cls in (CUSTOM, MODIFIED_UPSTREAM):
            return True
    return False
