"""Deterministic per-turn features (Phase 16.6, no LLM).

Every value here is derived from the user's turn text and cheap ambient state
(attached file count, prior tool errors, active goal / open todo count).  The
same turn always produces the same features, so scoring is reproducible and the
shadow baseline is comparable across restarts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

# -- vocabulary -------------------------------------------------------------
INFRA_TERMS: Tuple[str, ...] = (
    "esxi", "vcenter", "vmware", "vsphere", "vmx", "vmdk", "datastore", "esxcli",
    "proxmox", "hypervisor", "vm", "vms", "snapshot", "cluster", "evc", "raid",
    "zfs", "nfs", "smb", "cifs", "iscsi", "nas", "synology", "truenas", "unraid",
    "router", "switch", "vlan", "dhcp", "dns", "pihole", "pfsense", "unifi",
    "firewall", "wireguard", "vpn", "ssh", "systemd", "nginx", "apache", "docker",
    "kubernetes", "k8s", "container", "nas", "disk", "smart", "mount", "fstab",
    "ups", "plex", "sonarr", "radarr", "qbittorrent", "transcode", "backup",
)

CODE_TERMS: Tuple[str, ...] = (
    "python", "javascript", "typescript", "rust", "golang", "java", "c++", "sql",
    "function", "class", "module", "package", "import", "refactor", "bug", "test",
    "pytest", "unittest", "traceback", "exception", "stack", "git", "branch",
    "commit", "pull request", "patch", "diff", "api", "endpoint", "server",
    "database", "schema", "migration", "regex", "parser", "build", "lint",
    "typescript", "node", "npm", "pip", "dependency", "config", "cli",
)

RESEARCH_TERMS: Tuple[str, ...] = (
    "research", "paper", "study", "cite", "citation", "source", "sources",
    "evidence", "literature", "survey", "compare", "analysis", "report",
)

MEDIA_TERMS: Tuple[str, ...] = (
    "video", "audio", "episode", "season", "movie", "subtitle", "codec",
    "ffmpeg", "mp4", "mkv", "transcode", "bitrate", "artwork", "library",
)

WRITING_TERMS: Tuple[str, ...] = (
    "write", "draft", "document", "doc", "email", "letter", "summary", "blog",
    "article", "report", "slides", "presentation", "readme", "changelog",
)

OPS_TERMS: Tuple[str, ...] = (
    "deploy", "deployment", "restart", "service", "cron", "schedule", "monitor",
    "alert", "log", "logs", "metrics", "incident", "rollback", "upgrade",
    "install", "provision", "fleet", "host", "hosts",
)

#: Named systems whose appearance in a turn is a strong "this is that domain" hint.
SYSTEMS: Tuple[str, ...] = (
    "esxi", "vcenter", "plex", "qbittorrent", "sonarr", "radarr", "bazarr",
    "pihole", "pfsense", "unifi", "synology", "truenas", "proxmox", "docker",
    "kubernetes", "hermes", "tabby", "seafile", "samba", "nginx", "postgres",
    "sqlite", "redis", "windows", "linux", "macos", "raspberry", "router",
)

_STEP_PATTERNS = (
    re.compile(r"(?im)^\s{0,3}(?:\d{1,2}[.)]|[-*])\s+\S"),
    re.compile(r"(?i)\b(?:first|then|next|after that|finally|lastly|step\s+\d+)\b"),
    re.compile(r"(?i)\b(?:and then|also|afterwards|once done|before that)\b"),
    re.compile(r"(?i)\b(?:1\)|2\)|3\))\s"),
)

_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)[^\s'\"<>|]+")
_HOST_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.I)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")

_CATEGORY_ORDER = ("infrastructure", "software", "media", "research", "operations", "writing")


def _terms() -> Dict[str, frozenset]:
    def as_set(items: Iterable[str]) -> frozenset:
        return frozenset(items)

    return {
        "infrastructure": as_set(INFRA_TERMS),
        "software": as_set(CODE_TERMS),
        "media": as_set(MEDIA_TERMS),
        "research": as_set(RESEARCH_TERMS),
        "operations": as_set(OPS_TERMS),
        "writing": as_set(WRITING_TERMS),
    }


_VOCAB = _terms()
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#_-]{1,30}")


@dataclass(frozen=True)
class Turn:
    """One user turn plus the ambient state the controller may look at.

    ``text`` is the only conversational field and it is **never** stored; the
    controller converts it to features and lets it go.
    """

    text: str = ""
    session_id: str = ""
    context: str = "cli"
    turn_index: int = 0
    attachments: Sequence[str] = ()
    prior_tool_errors: int = 0
    prior_tool_calls: int = 0
    retries: int = 0
    corrections: int = 0
    active_goal: bool = False
    open_todos: int = 0
    resumed: bool = False


@dataclass(frozen=True)
class TurnFeatures:
    text_length: int
    word_count: int
    step_markers: int
    targets: int
    systems: Tuple[str, ...]
    infra_hits: int
    code_hits: int
    media_hits: int
    research_hits: int
    ops_hits: int
    writing_hits: int
    attachments: int
    prior_tool_errors: int
    prior_tool_calls: int
    retries: int
    corrections: int
    active_goal: bool
    open_todos: int
    resumed: bool
    category: str
    complexity: float
    tokens: frozenset
    vocabulary_hits: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        data = {
            "text_length": self.text_length,
            "word_count": self.word_count,
            "step_markers": self.step_markers,
            "targets": self.targets,
            "systems": list(self.systems),
            "infra_hits": self.infra_hits,
            "code_hits": self.code_hits,
            "attachments": self.attachments,
            "prior_tool_errors": self.prior_tool_errors,
            "retries": self.retries,
            "active_goal": self.active_goal,
            "open_todos": self.open_todos,
            "category": self.category,
            "complexity": round(self.complexity, 4),
        }
        data.update({f"{k}_hits": v for k, v in self.vocabulary_hits.items()})
        return data


def _count_hits(haystack: str, terms: Iterable[str]) -> int:
    return sum(1 for term in terms if term in haystack)


def tokenize(text: str) -> frozenset:
    """Lowercased content tokens, stable across runs (used for relevance)."""
    return frozenset(_TOKEN_RE.findall(str(text or "").lower()))


def _count_steps(text: str) -> int:
    counted = 0
    for pattern in _STEP_PATTERNS:
        counted += len(pattern.findall(text))
    return counted


def _count_targets(text: str) -> int:
    paths = {m.group(0) for m in _PATH_RE.finditer(text)}
    ips = {m.group(0) for m in _IP_RE.finditer(text)}
    hosts = {m.group(0).lower() for m in _HOST_RE.finditer(text) if not m.group(0).endswith(".py")}
    return len(paths | ips | hosts)


def _pick_category(hits: Dict[str, int]) -> str:
    best, best_count = "general", 0
    for name in _CATEGORY_ORDER:
        count = hits.get(name, 0)
        if count > best_count:
            best, best_count = name, count
    if best_count == 0:
        return "general"
    # Two infra/code hits are a stronger signal than one research hit.
    if best in ("infrastructure", "software") and best_count < 2:
        runner_up = max((v for k, v in hits.items() if k != best), default=0)
        if runner_up >= best_count:
            for name in _CATEGORY_ORDER:
                if hits.get(name, 0) == runner_up:
                    return name
    return best


def _complexity(features: "TurnFeatures") -> float:
    """0..1: independent steps, distinct targets, tool-use likelihood, length."""
    steps = min(features.step_markers, 8) / 8.0
    targets = min(features.targets, 6) / 6.0
    length = min(features.text_length, 1200) / 1200.0
    toolish = 1.0 if (features.code_hits or features.infra_hits or features.attachments) else 0.0
    prior = 1.0 if features.prior_tool_errors else 0.0
    return max(0.0, min(1.0, 0.45 * steps + 0.25 * targets + 0.15 * length + 0.10 * toolish + 0.05 * prior))


def extract(turn: Turn) -> TurnFeatures:
    """Deterministic features for one turn.  Pure: no I/O, no clock, no LLM."""
    text = str(turn.text or "")
    lowered = text.lower()
    words = re.findall(r"\S+", lowered)
    hits = {name: _count_hits(lowered, vocab) for name, vocab in _VOCAB.items()}
    systems = tuple(sorted({name for name in SYSTEMS if name in lowered}))
    draft = TurnFeatures(
        text_length=len(text),
        word_count=len(words),
        step_markers=_count_steps(text),
        targets=_count_targets(text),
        systems=systems,
        infra_hits=hits["infrastructure"],
        code_hits=hits["software"],
        media_hits=hits["media"],
        research_hits=hits["research"],
        ops_hits=hits["operations"],
        writing_hits=hits["writing"],
        attachments=len(turn.attachments or ()),
        prior_tool_errors=max(0, int(turn.prior_tool_errors or 0)),
        prior_tool_calls=max(0, int(turn.prior_tool_calls or 0)),
        retries=max(0, int(turn.retries or 0)),
        corrections=max(0, int(turn.corrections or 0)),
        active_goal=bool(turn.active_goal),
        open_todos=max(0, int(turn.open_todos or 0)),
        resumed=bool(turn.resumed),
        category=_pick_category(hits),
        complexity=0.0,
        tokens=tokenize(text),
        vocabulary_hits=hits,
    )
    return TurnFeatures(**{**draft.__dict__, "complexity": _complexity(draft)})
