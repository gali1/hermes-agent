"""Scoped authorization: what the *current user turn* actually asked for.

Scope is derived from the current user message with recall spans, skill bodies and
prior assistant text removed.  Recalled history, session-search output, compression
summaries and skills contribute **nothing** (I-1, I-16).  A request to fix X never
authorizes unrelated Y (5.3).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

#: Effect families the scope model understands (subset of classifier effects).
SCOPE_EFFECTS = (
    "vm.cpu.featmask", "vm.cpu.vpmc", "vm.power", "vm.config", "vm.destroy",
    "network.firewall", "network.route", "storage", "service", "identity",
    "repo", "host.command", "ui",
)

_KEYWORDS = {
    "vm.cpu.featmask": (r"featmask|cpuid\s*mask|cpu\s*feature\s*mask",),
    "vm.cpu.vpmc": (r"vpmc|virtuali[sz]ed\s+performance\s+counter|performance\s+counter",),
    "vm.power": (r"\bpower\s*(?:on|off|cycle)|reboot\s+(?:the\s+)?vm|shut\s*down\s+(?:the\s+)?vm|"
                 r"power\s+state",),
    "vm.config": (r"\bvmx\b|\bvm\b.*\bconfig|reconfigure\s+(?:the\s+)?vm|vm\s+settings",),
    "vm.destroy": (r"\bdestroy\s+(?:the\s+)?vm|delete\s+(?:the\s+)?vm|unregister",),
    "network.firewall": (r"firewall|pfctl|iptables|nftables|pfsense|port\s+forward|"
                         r"squid|proxy",),
    "network.route": (r"\broute\b|\bgateway\b|\bdns\b|\bdhcp\b|\bvlan\b",),
    "storage": (r"\bdatastore\b|\bzfs\b|\bzpool\b|\blvm\b|\bdisk\b|\bmount\b|"
                r"storage|volume|partition",),
    "service": (r"\bservice\b|\bsystemctl\b|\brestart\s+(?:the\s+)?(?:service|gateway|daemon)|\bunit\b|"
                r"hermes\s+gateway\s+(?:start|stop|restart)",),
    "identity": (r"\bssh\s+key|authorized_keys|password|credential|identity|user\s+account",),
    "repo": (r"\brepo\b|repository|git\b|commit|branch|merge|pull\s+request|hermes\s+source|"
             r"codebase|directive|integrity|patch|worktree",),
    "host.command": (r"\bssh\b|\bshell\b|run\s+(?:this|the)\s+command|execute",
                     ),
    "ui": (r"\bbrowser\b|\bdesktop\b|\bscreenshot|\bclick\b",),
}

_TARGET_RE = re.compile(r"\b(?:vm|host|node|server|service|unit|repo|cluster)[:=]?\s+([\w.@\-/]+)",
                        re.IGNORECASE)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CAPITALISED_RE = re.compile(r"\b([A-Z][\w.-]{2,})\b")

#: Words that look like targets but are the thing being asked about, not where.
_SCOPE_STOPWORDS = {
    "vm", "vms", "host", "hosts", "node", "server", "service", "unit", "repo",
    "vpmc", "featmask", "cpuid", "power", "cpu", "config", "settings", "error",
    "the", "this", "that", "please", "fix", "check", "run", "make", "set", "use",
    "hermes", "integrity", "directive", "repository", "codebase", "branch", "commit",
    "cluster", "datastore", "storage", "network", "firewall", "yes", "ok", "now",
}
_RECALL_SPAN_RE = re.compile(r"<memory-context>.*?</memory-context>", re.DOTALL | re.IGNORECASE)
_SEPARATOR_RE = re.compile(r"─+\s*end of user message.*", re.DOTALL | re.IGNORECASE)
_SKILL_SPAN_RE = re.compile(r"<skill-context[^>]*>.*?</skill-context>", re.DOTALL | re.IGNORECASE)


def sanitize_user_text(text: str) -> str:
    """Remove injected spans so only the user's own words remain."""
    body = text or ""
    body = _RECALL_SPAN_RE.sub(" ", body)
    body = _SKILL_SPAN_RE.sub(" ", body)
    body = _SEPARATOR_RE.sub(" ", body)
    return body.strip()


@dataclass
class Scope:
    effects: set[str] = field(default_factory=set)
    targets: set[str] = field(default_factory=set)
    text: str = ""
    origin: str = "turn"

    def allows(self, effect_family: str, target: Optional[dict[str, Any]] = None) -> bool:
        if not self.effects:
            return False
        if effect_family not in self.effects:
            # A broad "host.command" grant covers remote read/write but never a
            # destructive family it did not name.
            return False
        if not self.targets or target is None:
            return True
        name = " ".join(str(target.get(k) or "") for k in ("host", "vm", "path", "unit", "name"))
        if not name.strip():
            return True
        for wanted in self.targets:
            if wanted and wanted.lower() in name.lower():
                return True
        # A service unit's own name counts when the user's turn names it: people say
        # "restart gateway", not "restart hermes-gateway". Any word of the unit name
        # that appears in the user's own text (stopwords excluded) is a match.
        unit = str(target.get("unit") or "").strip()
        if unit:
            unit_words = {
                word
                for word in re.split(r"[^a-z0-9]+", unit.lower())
                if len(word) > 2 and word not in _SCOPE_STOPWORDS
            }
            text_words = set(re.split(r"[^a-z0-9]+", self.text.lower()))
            if unit_words & text_words:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {"effects": sorted(self.effects), "targets": sorted(self.targets),
                "origin": self.origin, "text_len": len(self.text)}


def derive_scope(user_text: str, platform: str = "", origin: str = "turn") -> Scope:
    body = sanitize_user_text(user_text)
    effects: set[str] = set()
    low = body.lower()
    for family, patterns in _KEYWORDS.items():
        for pattern in patterns:
            if re.search(pattern, low):
                effects.add(family)
                break

    targets = set()
    for match in _TARGET_RE.findall(body):
        cleaned = match.strip(".,;:`'\"")
        if cleaned and len(cleaned) > 1 and cleaned.lower() not in _SCOPE_STOPWORDS:
            targets.add(cleaned)
    for word in _CAPITALISED_RE.findall(body):
        if word.lower() not in _SCOPE_STOPWORDS and not word.isupper():
            targets.add(word)
    for ip in _IP_RE.findall(body):
        targets.add(ip)

    return Scope(effects=effects, targets=targets, text=body[:4000], origin=origin)


_LOCK = threading.Lock()
_CURRENT = Scope()
_HISTORY: list[dict[str, Any]] = []


def set_turn_scope(user_text: str, platform: str = "", origin: str = "turn") -> Scope:
    """Replace the current turn's scope. Called from turn_context on the user's text."""
    global _CURRENT
    scope = derive_scope(user_text, platform=platform, origin=origin)
    with _LOCK:
        _CURRENT = scope
        _HISTORY.append(scope.to_dict())
        if len(_HISTORY) > 50:
            del _HISTORY[:-50]
    return scope


def current_scope() -> Scope:
    with _LOCK:
        return _CURRENT


def scope_history() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_HISTORY)


def reset_scope() -> None:
    global _CURRENT
    with _LOCK:
        _CURRENT = Scope()
        _HISTORY.clear()


def effect_family_for(classification: Any) -> str:
    """Map an integrity Classification onto the scope vocabulary."""
    effect = getattr(classification, "effect", "unknown")
    change = getattr(classification, "change", {}) or {}
    op = str(change.get("op") or "")
    key = str(change.get("key") or "")
    pattern = str(change.get("pattern") or "")
    if key == "vpmc.enable":
        return "vm.cpu.vpmc"
    if op == "delete_lines" and "featmask" in pattern.lower():
        return "vm.cpu.featmask"
    if op in ("file_write", "edit_file", "sed_in_place", "overwrite_file") and \
            (".vmx" in str(getattr(classification, "target", {}).get("path", "")).lower()):
        return "vm.config"
    if effect == "power":
        return "vm.power"
    if effect == "network":
        return "network.firewall"
    if effect == "storage":
        return "storage"
    if effect == "service":
        return "service"
    if effect == "identity":
        return "identity"
    if effect == "repo":
        return "repo"
    if effect in ("write_remote",):
        return "host.command"
    if effect == "write_local":
        return "host.command"
    if effect == "unknown":
        return "host.command"
    return "host.command"
