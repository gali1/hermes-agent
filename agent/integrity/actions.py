"""Action specification: what a tool call would actually do, to what, and how badly.

An :class:`ActionSpec` is the single object the guard's decision procedure consumes.
It is produced by :mod:`agent.integrity.classifier` from the *call*, never from the
model's narration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

EFFECTS = (
    "read", "write_local", "write_remote", "power", "network", "storage",
    "service", "identity", "repo", "unknown",
)

RISKS = ("low", "moderate", "high", "critical")

RISK_RANK = {r: i for i, r in enumerate(RISKS)}

#: Effects that need observation + preconditions + scope + rollback before running.
CONSEQUENTIAL_EFFECTS = frozenset({
    "write_remote", "power", "network", "storage", "service", "identity", "repo", "unknown",
})


@dataclass(frozen=True)
class ActionSpec:
    tool: str
    effect: str = "unknown"
    risk: str = "high"
    target: Dict[str, Any] = field(default_factory=dict)
    change: Dict[str, Any] = field(default_factory=dict)
    procedure_id: Optional[str] = None
    preconditions: List[str] = field(default_factory=list)
    observation_refs: List[str] = field(default_factory=list)
    authorization: Dict[str, Any] = field(default_factory=dict)
    reversible: bool = False
    rollback: Optional[Dict[str, Any]] = None
    postconditions: List[str] = field(default_factory=list)
    origin: Dict[str, Any] = field(default_factory=dict)
    recalled_matches: List[str] = field(default_factory=list)
    raw: str = ""

    @property
    def consequential(self) -> bool:
        return self.effect != "read" and self.risk != "low"

    @property
    def needs_transaction(self) -> bool:
        return self.risk in ("moderate", "high", "critical")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        target = self.target.get("path") or self.target.get("host") or self.target.get("name") or "?"
        change = self.change.get("op") or "change"
        detail = self.change.get("pattern") or self.change.get("key") or ""
        detail = f" {detail}" if detail else ""
        return f"{self.effect}/{self.risk} on {target} (op: {change}{detail})"


@dataclass
class Decision:
    allowed: bool
    effect: str = "read"
    risk: str = "low"
    reason: str = ""
    spec: Optional[ActionSpec] = None
    message: str = ""
    decision_id: str = ""
    lockdown: bool = False
    #: moderate-risk call that the existing approval pipeline should decide, not us
    defer: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "effect": self.effect,
            "risk": self.risk,
            "reason": self.reason,
            "message": self.message,
            "decision_id": self.decision_id,
            "lockdown": self.lockdown,
            "defer": self.defer,
            "spec": self.spec.to_dict() if self.spec else None,
        }

    def as_block_result(self) -> Dict[str, Any]:
        """Shape expected by ``tools/approval.py`` gates (``approved``/``message``)."""
        return {
            "approved": False,
            "message": self.message or self.reason or "blocked by integrity guard",
            "integrity": True,
            "decision_id": self.decision_id,
        }
