"""Classification and ranking (spec 17.5).

Eligibility uses the proposal's table unchanged. Two rules are added:

* a **security fix ranks first** and its details stay private — the only text that
  may leave the instance is ``security fix from upstream <SHA>``;
* evidence is *required but not sufficient*: the diff must still qualify, the linked
  issue must be resolved and not reverted.

``rank = benefit - risk`` where benefit is weight × evidence strength × local
relevance, and risk grows with size, core-file touches, migrations, conflicts with
local customisation and breaking API changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Eligibility policy. ``weight`` feeds the benefit term; ``eligible`` is the gate.
POLICY: Dict[str, Dict[str, Any]] = {
    "bug": {"weight": 1.00, "eligible": True, "conditional": False},
    "security": {"weight": 1.00, "eligible": True, "conditional": False},
    "reliability": {"weight": 0.90, "eligible": True, "conditional": False},
    "feature": {"weight": 0.90, "eligible": True, "conditional": False},
    "performance": {"weight": 0.85, "eligible": True, "conditional": False},
    "agent": {"weight": 0.85, "eligible": True, "conditional": False},
    "compatibility": {"weight": 0.80, "eligible": True, "conditional": False},
    "memory": {"weight": 0.80, "eligible": True, "conditional": False},
    "cli": {"weight": 0.70, "eligible": True, "conditional": False},
    "architecture": {"weight": 0.60, "eligible": True, "conditional": True},
    "tests": {"weight": 0.40, "eligible": False, "conditional": False},
    "documentation": {"weight": 0.30, "eligible": True, "conditional": True},
    "formatting": {"weight": 0.10, "eligible": False, "conditional": False},
    "cosmetic-refactor": {"weight": 0.10, "eligible": False, "conditional": False},
    "duplicate": {"weight": 0.00, "eligible": False, "conditional": False},
    "breaking": {"weight": 0.50, "eligible": True, "conditional": True},
    "unknown": {"weight": 0.50, "eligible": False, "conditional": True},
}

#: Files whose touch is a risk multiplier: the narrow waist of the agent.
CORE_FILES: Tuple[str, ...] = (
    "model_tools.py",
    "toolsets.py",
    "agent/conversation_loop.py",
    "agent/turn_loop_errors.py",
    "agent/tool_executor.py",
    "hermes_cli/main.py",
    "hermes_cli/config_defaults.py",
    "hermes_state_schema.py",
    "hermes_state_common.py",
    "tools/registry.py",
)

RANK_THRESHOLD = 0.15

_SECURITY_RE = re.compile(
    r"\b(?:security|vulnerab\w*|cve-\d{4}-\d+|xss|ssrf|rce|injection|sanitiz\w*|"
    r"path traversal|privilege escalation)\b", re.IGNORECASE)
_FORMAT_RE = re.compile(r"^(?:style|format|chore)\(?.*\)?!?\s*:?\s*(?:format|fmt|lint|"
                        r"whitespace|reformat)", re.IGNORECASE)
_CONVENTIONAL_RE = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]*\))?!?:\s*(?P<rest>.*)$",
                              re.IGNORECASE)

_TYPE_MAP = {
    "fix": "bug",
    "bugfix": "bug",
    "hotfix": "bug",
    "feat": "feature",
    "feature": "feature",
    "perf": "performance",
    "docs": "documentation",
    "doc": "documentation",
    "test": "tests",
    "tests": "tests",
    "style": "formatting",
    "chore": "formatting",
    "refactor": "cosmetic-refactor",
    "build": "architecture",
    "ci": "architecture",
    "revert": "bug",
}


@dataclass
class Classification:
    category: str
    eligibility: str            # eligible | conditional | not-eligible | duplicate
    eligible: bool
    conditional: bool
    reason: str
    benefit: float
    risk: float
    rank: float
    security: bool = False
    details_private: bool = False
    risk_factors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def above_threshold(self) -> bool:
        return self.eligible and self.rank >= RANK_THRESHOLD

    def as_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category, "eligibility": self.eligibility,
            "eligible": self.eligible, "conditional": self.conditional,
            "reason": self.reason, "benefit": round(self.benefit, 4),
            "risk": round(self.risk, 4), "rank": round(self.rank, 4),
            "security": self.security, "details_private": self.details_private,
            "risk_factors": list(self.risk_factors), "notes": list(self.notes),
            "above_threshold": self.above_threshold,
        }


def infer_category(subjects: Sequence[str], files: Sequence[str],
                   *, body: str = "") -> str:
    """Deterministic first pass: conventional-commit prefix, then paths, then text."""
    subjects = [s for s in subjects if s]
    text = " ".join(subjects) + " " + (body or "")
    file_list = [str(f) for f in files]

    if any(_SECURITY_RE.search(s) for s in subjects) or _SECURITY_RE.search(body or ""):
        return "security"
    if subjects and all(f.startswith("docs/") or f.endswith((".md", ".mdx", ".rst"))
                        for f in file_list) and file_list:
        return "documentation"
    if file_list and all(f.startswith("tests/") or "/tests/" in f or f.startswith("tests-js/")
                         for f in file_list):
        return "tests"

    for subject in subjects:
        m = _CONVENTIONAL_RE.match(subject)
        if m:
            mapped = _TYPE_MAP.get(m.group("type").lower())
            if mapped:
                if mapped == "formatting" and not _FORMAT_RE.match(subject):
                    continue
                if mapped == "cosmetic-refactor" and m.group("type").lower() == "refactor":
                    return "cosmetic-refactor"
                return mapped

    low = text.lower()
    for word, category in (
        ("memory", "memory"), ("prompt cache", "performance"), ("latency", "performance"),
        ("speed up", "performance"), ("cli", "cli"), ("subcommand", "cli"),
        ("fallback", "reliability"), ("race condition", "reliability"),
        ("retry", "reliability"), ("compat", "compatibility"), ("deprecat", "compatibility"),
        ("agent loop", "agent"), ("tool call", "agent"), ("refactor", "architecture"),
    ):
        if word in low:
            return category
    return "unknown"


def _risk(
    *, lines: int, files: Sequence[str], migrations: bool, breaking: bool,
    conflicting_paths: Sequence[str] = (), touches_core: Optional[bool] = None,
) -> Tuple[float, List[str]]:
    factors: List[str] = []
    size = min(0.35, max(0.0, lines) / 1500.0 * 0.35)
    if size:
        factors.append(f"size {lines} lines")
    core = [f for f in files if f in CORE_FILES]
    core_risk = min(0.30, 0.10 * len(core))
    if core:
        factors.append("core files: " + ", ".join(core[:3]))
    if touches_core is False and not core:
        core_risk = 0.0
    migration_risk = 0.25 if migrations else 0.0
    if migrations:
        factors.append("schema/config migration")
    conflict_risk = min(0.40, 0.20 * len(conflicting_paths))
    if conflicting_paths:
        factors.append("conflicts with local customisation: "
                       + ", ".join(conflicting_paths[:3]))
    breaking_risk = 0.30 if breaking else 0.0
    if breaking:
        factors.append("breaking API")
    return (size + core_risk + migration_risk + conflict_risk + breaking_risk,
            factors)


def classify(
    *,
    subjects: Sequence[str],
    files: Sequence[str] = (),
    body: str = "",
    lines: int = 0,
    evidence_strength: float = 0.0,
    resolved: bool = True,
    reverted: bool = False,
    local_relevance: float = 1.0,
    migrations: bool = False,
    breaking: bool = False,
    conflicting_paths: Sequence[str] = (),
    duplicate: bool = False,
    category: Optional[str] = None,
) -> Classification:
    """Classify one feature group. Pure; no I/O."""
    cat = category or infer_category(subjects, files, body=body)
    if duplicate:
        cat = "duplicate"
    policy = POLICY.get(cat, POLICY["unknown"])
    eligible = bool(policy["eligible"]) and not duplicate
    conditional = bool(policy["conditional"])
    reason_bits: List[str] = []

    if duplicate:
        eligible = False
        reason_bits.append("duplicate of an existing capability")
    if not resolved:
        eligible = False
        reason_bits.append("linked issue not resolved")
    if reverted:
        eligible = False
        reason_bits.append("reverted after merge")
    if conditional:
        reason_bits.append("conditional: needs migration analysis")
    if not reason_bits:
        reason_bits.append(f"{cat} change is eligible")

    weight = float(policy["weight"])
    strength = max(0.0, min(1.0, float(evidence_strength)))
    relevance = max(0.0, min(1.0, float(local_relevance)))
    benefit = weight * (0.5 + 0.5 * strength) * (0.6 + 0.4 * relevance)
    risk, factors = _risk(lines=lines, files=files, migrations=migrations,
                          breaking=breaking, conflicting_paths=conflicting_paths)
    if reverted:
        risk += 0.2
        factors.append("reverted upstream")
    rank = benefit - risk

    security = cat == "security"
    if security:
        # Security fixes rank first: treat evidence as at least as strong as a bug
        # fix and never let size alone bury them.
        benefit = max(benefit, 0.9)
        rank = benefit - min(risk, 0.35)
        reason_bits = ["security fix: ranked first, details private"]
        factors = ["security detail withheld"]

    return Classification(
        category=cat, eligibility=("duplicate" if duplicate else
                                   "conditional" if conditional else
                                   "eligible" if eligible else "not-eligible"),
        eligible=eligible, conditional=conditional,
        reason="; ".join(reason_bits), benefit=benefit, risk=risk, rank=rank,
        security=security, details_private=security, risk_factors=factors,
    )


def public_summary(classification: Classification, sha: str) -> str:
    """Text safe to put in a relay, a log line or a commit subject."""
    if classification.security or classification.details_private:
        return f"security fix from upstream {sha[:12]}"
    return f"{classification.category}: rank {classification.rank:.2f}"


def rank_candidates(candidates: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Security first, then rank desc, then id. Stable for equal ranks."""
    def key(c: Mapping[str, Any]) -> Tuple[int, float, str]:
        return (0 if c.get("security") else 1, -(float(c.get("rank") or 0.0)),
                str(c.get("id", "")))

    return sorted(candidates, key=key)


def apply_classification(ledger, candidate_id: str, classification: Classification,
                         *, actor: str = "classifier") -> None:
    """Persist a classification and move the candidate to Classified."""
    from .ledger import STATE_CLASSIFIED

    cand = ledger.get_candidate(candidate_id)
    ledger.upsert_candidate({
        "id": cand.id, "repo": cand.repo, "origin_type": cand.origin_type,
        "origin_ref": cand.origin_ref, "title": cand.title, "summary": cand.summary,
        "category": classification.category, "eligibility": classification.eligibility,
        "rank": round(classification.rank, 4),
        "benefit": round(classification.benefit, 4),
        "risk": round(classification.risk, 4),
        "security": classification.security,
    }, state=STATE_CLASSIFIED, reason=classification.reason, actor=actor)
    ledger.record_decision(candidate_id, "improvement",
                           "pass" if classification.eligible else "fail",
                           reason=classification.reason,
                           payload=classification.as_dict())
