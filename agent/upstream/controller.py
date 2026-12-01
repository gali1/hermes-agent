"""Adaptive activation (spec 17.10).

The Release 2 controller decides how much upstream work is worth doing. This module
turns a scan snapshot into an explicit plan: which of the eight roles run, whether
any sub-agent is spawned at all, and what the coordinator does itself. No changes
means a metadata check and a checkpoint — not eight agents waking up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .classify import RANK_THRESHOLD
from .ledger import Ledger, STATE_READY

ROLE_NAMES = {
    1: "upstream-discovery",
    2: "issue-feature-intelligence",
    3: "commit-classification",
    4: "local-comparison",
    5: "dependency-investigator",
    6: "feature-reconstruction",
    7: "integration-compatibility",
    8: "independent-verification",
}
MAX_ROLES = 8


@dataclass
class UpstreamConfig:
    """``upstream.*`` from ``config.yaml``. ``mode: off`` keeps today's behaviour."""

    mode: str = "off"                 # off | scan | auto
    repositories: Sequence[str] = ("NousResearch/hermes-agent",)
    interval_hours: float = 6.0
    max_agents: int = 8
    batch_max_features: int = 5
    batch_max_lines: int = 1500
    auto_integrate: bool = False
    fork_sync_push: Optional[bool] = None
    remote: str = "upstream"
    rank_threshold: float = RANK_THRESHOLD

    @classmethod
    def from_mapping(cls, config: Optional[dict]) -> "UpstreamConfig":
        raw = ((config or {}).get("upstream") or {}) if isinstance(config, dict) else {}
        fields = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "repositories" in fields and isinstance(fields["repositories"], str):
            fields["repositories"] = (fields["repositories"],)
        cfg = cls(**fields)
        cfg.max_agents = max(1, min(MAX_ROLES, int(cfg.max_agents)))
        cfg.batch_max_features = max(1, min(5, int(cfg.batch_max_features)))
        cfg.batch_max_lines = max(1, min(1500, int(cfg.batch_max_lines)))
        cfg.mode = (cfg.mode or "off").lower()
        return cfg

    @property
    def enabled(self) -> bool:
        # "monitor" is the documented name for scan-and-classify-without-integrating
        # (Phase 17.13); "scan" is kept as its historical alias.
        return self.mode in ("monitor", "scan", "auto")

    @property
    def integrates_automatically(self) -> bool:
        return self.mode == "auto" and self.auto_integrate

    def as_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "repositories": list(self.repositories),
                "interval_hours": self.interval_hours, "max_agents": self.max_agents,
                "batch_max_features": self.batch_max_features,
                "batch_max_lines": self.batch_max_lines,
                "auto_integrate": self.auto_integrate,
                "fork_sync_push": self.fork_sync_push, "remote": self.remote,
                "rank_threshold": self.rank_threshold}


@dataclass
class Snapshot:
    """What the last scan and the ledger say. All fields are facts, not guesses."""

    new_commits: int = 0
    etag_304: bool = False
    refs_unchanged: bool = False
    rewrites: int = 0
    deleted_refs: int = 0
    new_evidence_groups: int = 0
    related_changes: int = 0
    top_rank: float = 0.0
    ready_candidates: int = 0
    conflicts: int = 0
    batch_integrated: int = 0
    qualifying_improvements: int = 0
    budget: int = MAX_ROLES

    @classmethod
    def from_ledger(cls, ledger: Ledger, *, new_commits: int = 0, etag_304: bool = False,
                    rewrites: int = 0, deleted_refs: int = 0,
                    new_evidence_groups: int = 0, related_changes: int = 0,
                    batch_integrated: int = 0, budget: int = MAX_ROLES) -> "Snapshot":
        ready = ledger.list_candidates(state=STATE_READY)
        classified = ledger.list_candidates(state="Classified")
        needs_review = ledger.list_candidates(state="Needs review")
        qualifying = [c for c in classified + ready
                      if c.eligibility in ("eligible", "conditional")]
        top = max([c.rank or 0.0 for c in qualifying] or [0.0])
        return cls(new_commits=new_commits, etag_304=etag_304,
                   refs_unchanged=new_commits == 0, rewrites=rewrites,
                   deleted_refs=deleted_refs, new_evidence_groups=new_evidence_groups,
                   related_changes=related_changes, top_rank=top,
                   ready_candidates=len(ready), conflicts=len(needs_review),
                   batch_integrated=batch_integrated,
                   qualifying_improvements=len(qualifying), budget=budget)


@dataclass
class Activation:
    level: str
    roles: List[int] = field(default_factory=list)
    spawn_subagent: bool = False
    reason: str = ""
    actions: List[str] = field(default_factory=list)
    checkpoint: bool = True

    @property
    def role_names(self) -> List[str]:
        return [ROLE_NAMES.get(r, str(r)) for r in self.roles]

    @property
    def quiet(self) -> bool:
        return not self.roles

    def as_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "roles": list(self.roles),
                "role_names": self.role_names, "spawn_subagent": self.spawn_subagent,
                "reason": self.reason, "actions": list(self.actions),
                "checkpoint": self.checkpoint, "quiet": self.quiet}


def decide(snapshot: Snapshot, *, threshold: float = RANK_THRESHOLD) -> Activation:
    """Apply the 17.10 table in order of precedence."""
    if snapshot.batch_integrated:
        return Activation(
            level="verification", roles=[8], spawn_subagent=True,
            reason="batch integrated; an independent verifier must not share context "
                   "with roles 6-7",
            actions=["spawn fresh verifier with diff + candidates + test commands"])

    has_work = bool(snapshot.new_commits or snapshot.rewrites or snapshot.deleted_refs
                    or snapshot.new_evidence_groups or snapshot.ready_candidates
                    or snapshot.top_rank >= threshold)
    if not has_work:
        if snapshot.etag_304 or snapshot.refs_unchanged:
            return Activation(level="metadata", roles=[], spawn_subagent=False,
                              reason="no upstream changes (ETag 304 / same ref SHAs)",
                              actions=["checkpoint"])
        return Activation(level="idle", roles=[], spawn_subagent=False,
                          reason="no qualifying improvements",
                          actions=["record checkpoint", "stop"])

    roles: List[int] = []
    spawn = False
    actions: List[str] = []

    if snapshot.rewrites or snapshot.deleted_refs:
        roles.append(1)
        spawn = True
        actions.append("triage rewrite/deleted refs (Role 1 sub-agent)")

    if snapshot.new_commits:
        roles.extend([1, 3])
        actions.append("incremental discovery + deterministic classification")

    if snapshot.new_evidence_groups:
        roles.append(2)
        spawn = True
        actions.append("read fenced evidence for linked groups (Role 2)")

    if snapshot.related_changes >= 3:
        roles.append(5)
        spawn = True
        actions.append("dependency investigation for related changes (Role 5)")

    if snapshot.ready_candidates > 0 or snapshot.top_rank >= threshold:
        if snapshot.top_rank >= threshold or snapshot.ready_candidates:
            roles.extend([6, 7])
            spawn = True
            actions.append("reconstruct + integrate ranked features in a worktree")

    if snapshot.conflicts:
        actions.append("coordinator reviews local-customisation conflicts; unresolved "
                       "candidates stay Needs review")
        roles.append(4)

    if not roles:
        return Activation(level="idle", roles=[], spawn_subagent=False,
                          reason="no qualifying improvements",
                          actions=["record checkpoint", "stop"])

    deduped = sorted(set(roles))[: min(MAX_ROLES, max(1, snapshot.budget))]
    level = ("reconstruction" if 6 in deduped else
             "dependencies" if 5 in deduped else
             "intelligence" if 2 in deduped else
             "inbound")
    return Activation(level=level, roles=deduped, spawn_subagent=spawn,
                      reason=_reason(snapshot, deduped), actions=actions)


def _reason(snapshot: Snapshot, roles: Sequence[int]) -> str:
    bits = []
    if snapshot.new_commits:
        bits.append(f"{snapshot.new_commits} new commit(s)")
    if snapshot.rewrites:
        bits.append(f"{snapshot.rewrites} rewritten ref(s)")
    if snapshot.new_evidence_groups:
        bits.append(f"{snapshot.new_evidence_groups} group(s) with new evidence")
    if snapshot.ready_candidates:
        bits.append(f"{snapshot.ready_candidates} ready candidate(s)")
    if snapshot.conflicts:
        bits.append(f"{snapshot.conflicts} conflict(s) to review")
    return "; ".join(bits) + f" → roles {list(roles)}"


def roles_for(activation: Activation) -> List[str]:
    return activation.role_names


def plan_from_scan(ledger: Ledger, scan_report: Any, *,
                   threshold: float = RANK_THRESHOLD,
                   budget: int = MAX_ROLES) -> Activation:
    """Build a Snapshot from a :class:`agent.upstream.scanner.ScanReport`."""
    snapshot = Snapshot.from_ledger(
        ledger,
        new_commits=int(getattr(scan_report, "commits", 0) or 0),
        etag_304=bool(getattr(scan_report, "api_304", 0)),
        rewrites=int(getattr(scan_report, "rewrites", 0) or 0),
        deleted_refs=int(getattr(scan_report, "deletions", 0) or 0),
        new_evidence_groups=int(getattr(scan_report, "features", 0) or 0)
        if getattr(scan_report, "commits", 0) else 0,
        related_changes=int(getattr(scan_report, "features", 0) or 0),
        budget=budget,
    )
    return decide(snapshot, threshold=threshold)


def should_spawn(activation: Activation, role: int) -> bool:
    """A role runs as a sub-agent only if it is planned and spawning is on."""
    return activation.spawn_subagent and role in activation.roles
