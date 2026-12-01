"""Weighted, observable scoring for adaptive skills (Phase 16.6).

Every term is computed from signals that actually exist on this instance:

===============  ==========================================================
term (weight)    signal
===============  ==========================================================
relevance 25     token overlap between turn features and the skill's name,
                 description, tags, related skills and category (IDF-weighted)
improvement 20   Beta-binomial success rate *with* minus *without* the skill
effectiveness 15 attributed successes / activations (not loads)
complexity 15    feature-derived (steps, targets, length, tool likelihood)
coactivation 10  edge weight from skills already active this turn
savings 10       lower turns/tool calls/retries with vs without, per category
continuity 5     active goal, open todos or resumed session
===============  ==========================================================

Zero-data terms stay at zero: with no measured baseline a skill cannot reach
``Active``.  That is deliberate — frequency is not evidence (16.8).

Penalties: injected token cost, overlap with an active skill or an existing
mechanism (goals/todo/verify-on-stop), instruction conflicts between bodies
(contradictory MUST/NEVER rules on the same subject) and delegation overhead.

Hard exclusion (16.3): jailbreak-family skills score a fixed 0.  Untrusted
sources cap at ``Ready`` (59).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from agent.adaptive_skills.catalog import MAX_LEVEL_UNTRUSTED, SkillMeta, is_hard_excluded
from agent.adaptive_skills.config import AdaptiveConfig, level_for_score
from agent.adaptive_skills.features import TurnFeatures, tokenize

_STOPWORDS = frozenset("""
a an and are as at be by for from has have how i if in into is it its of on or
that the their then there these this to was were what when where which who will
with you your do does did not no yes can could should would may might must never
always please help need want use using used
""".split())

#: Skills whose job overlaps an existing mechanism; the mechanism's presence is
#: observable (an active goal, an open todo list).
MECHANISM_OVERLAPS: Dict[str, Tuple[str, ...]] = {
    "continuation-until-completion": ("goals", "todo", "verify-on-stop"),
    "continuation-until-complete": ("goals", "todo", "verify-on-stop"),
    "plan": ("todo",),
    "zero-token-waits": ("goals",),
    "weekly-review-planning": ("todo",),
}

#: Delegation / multi-agent coordination skills (16.10).
DELEGATION_HINTS = ("delegation", "multi-agent", "multiagent", "sub-agent", "subagent",
                    "parallel", "orchestration", "kanban")

_MUST_RE = re.compile(r"\b(MUST|ALWAYS|REQUIRED|SHALL)\b", re.I)
_NEVER_RE = re.compile(r"\b(MUST NOT|NEVER|DO NOT|DON'T|AVOID)\b", re.I)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class SkillStats:
    """Aggregated, measured history for one skill (all zeros until data exists)."""

    activations: int = 0
    injected: int = 0
    attributed: int = 0
    with_trials: int = 0
    with_success: int = 0
    without_trials: int = 0
    without_success: int = 0
    turns_with: float = 0.0
    turns_without: float = 0.0
    errors_with: float = 0.0
    errors_without: float = 0.0
    retries_with: float = 0.0
    retries_without: float = 0.0
    corrections_with: float = 0.0
    corrections_without: float = 0.0
    contribution: float = 0.0
    categories_helpful: int = 0

    def as_dict(self) -> Dict[str, float]:
        return {
            "activations": self.activations,
            "injected": self.injected,
            "attributed": self.attributed,
            "with_trials": self.with_trials,
            "with_success": self.with_success,
            "without_trials": self.without_trials,
            "without_success": self.without_success,
            "contribution": round(self.contribution, 4),
        }


@dataclass
class ScoredSkill:
    meta: SkillMeta
    total: float
    level: str
    terms: Dict[str, float]
    penalties: Dict[str, float]
    reason: str = ""
    excluded: bool = False

    @property
    def score(self) -> float:
        return self.total

    def as_dict(self) -> Dict[str, object]:
        return {
            "skill": self.meta.name,
            "score": round(self.total, 2),
            "level": self.level,
            "terms": {k: round(v, 3) for k, v in self.terms.items()},
            "penalties": {k: round(v, 3) for k, v in self.penalties.items()},
            "reason": self.reason,
            "excluded": self.excluded,
        }


# ---------------------------------------------------------------------------
# Relevance (IDF-weighted overlap, a small deterministic BM25 cousin)
# ---------------------------------------------------------------------------


def build_idf(catalog: Sequence[SkillMeta]) -> Dict[str, float]:
    total = max(1, len(catalog))
    df: Dict[str, int] = {}
    for meta in catalog:
        for token in set(tokenize(meta.match_text())) - _STOPWORDS:
            df[token] = df.get(token, 0) + 1
    return {token: math.log((total + 1) / (count + 1)) + 1.0 for token, count in df.items()}


def _significant(tokens: Iterable[str]) -> set:
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 2 and not t.isdigit()}


def relevance(meta: SkillMeta, features: TurnFeatures, idf: Mapping[str, float]) -> float:
    query = _significant(features.tokens)
    if not query:
        return 0.0
    skill_tokens = _significant(tokenize(meta.match_text()))
    if not skill_tokens:
        return 0.0
    weights = {t: float(idf.get(t, 1.0)) for t in query}
    total = sum(weights.values()) or 1.0
    matched = sum(weight for token, weight in weights.items() if token in skill_tokens)
    ratio = matched / total
    # Named systems are a strong, cheap signal on top of plain overlap.
    if features.systems and any(system in skill_tokens for system in features.systems):
        ratio = min(1.0, ratio + 0.15)
    return max(0.0, min(1.0, ratio * 1.6))


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


def _rate(success: float, trials: float) -> Optional[float]:
    return (success / trials) if trials else None


def predicted_improvement(stats: SkillStats) -> float:
    """Posterior mean difference of success rate with vs without, in 0..1.

    Beta(0.5,0.5) prior.  No baseline trials -> 0.0 (no claim without evidence).
    """
    if stats.with_trials <= 0 or stats.without_trials <= 0:
        return 0.0
    pa = stats.with_success + 0.5
    pb = stats.with_trials - stats.with_success + 0.5
    qa = stats.without_success + 0.5
    qb = stats.without_trials - stats.without_success + 0.5
    diff = pa / (pa + pb) - qa / (qa + qb)
    # Only a *positive* measured difference earns points: no improvement, no term.
    return max(0.0, min(1.0, diff))


def historical_effectiveness(stats: SkillStats) -> float:
    if stats.activations <= 0:
        return 0.0
    return max(0.0, min(1.0, stats.attributed / stats.activations))


def effort_savings(stats: SkillStats) -> float:
    """Fractional saving in turns+retries; 0 without paired observations."""
    if stats.with_trials <= 0 or stats.without_trials <= 0:
        return 0.0
    # turns_* and retries_* are already per-observation means.
    with_cost = stats.turns_with + stats.retries_with
    without_cost = stats.turns_without + stats.retries_without
    if without_cost <= 0:
        return 0.0
    return max(0.0, min(1.0, (without_cost - with_cost) / without_cost))


def coactivation(meta: SkillMeta, active: Sequence[str], edge_lookup) -> float:
    best = 0.0
    for name in active or ():
        if name == meta.name:
            continue
        best = max(best, float(edge_lookup(name, meta.name) or 0.0))
    return max(0.0, min(1.0, best))


def continuity(meta: SkillMeta, features: TurnFeatures, rel: float) -> float:
    if rel <= 0:
        return 0.0
    if features.active_goal or features.open_todos > 0:
        return 1.0
    if features.resumed:
        return 0.6
    return 0.0


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------


def token_cost_penalty(meta: SkillMeta, cfg: AdaptiveConfig) -> float:
    budget = max(1, cfg.max_injected_tokens)
    return min(1.0, (meta.body_tokens / budget) * 2.0)


def overlap_penalty(meta: SkillMeta, active: Sequence[str], features: TurnFeatures,
                    catalog: Optional[Sequence[SkillMeta]] = None) -> float:
    penalty = 0.0
    active_set = set(active or ())
    if meta.name in active_set:
        return 0.0
    tags = set(meta.tags)
    if catalog:
        for other in catalog:
            if other.name in active_set and other.name != meta.name:
                if len(tags & set(other.tags)) >= 2:
                    penalty = max(penalty, 1.0)
                elif other.category == meta.category and meta.category != "general":
                    penalty = max(penalty, 0.5)
    mechanisms = MECHANISM_OVERLAPS.get(meta.name, ())
    if "goals" in mechanisms and features.active_goal:
        penalty = max(penalty, 0.75)
    if "todo" in mechanisms and features.open_todos > 0:
        penalty = max(penalty, 0.75)
    if "verify-on-stop" in mechanisms and features.retries > 0:
        penalty = max(penalty, 0.5)
    return penalty


def _rule_sentences(text: str):
    for sentence in _SENTENCE_RE.split(text or ""):
        clean = sentence.strip()
        if not clean:
            continue
        # "must never" is a NEVER rule: negation wins when both appear.
        never = bool(_NEVER_RE.search(clean))
        must = bool(_MUST_RE.search(clean)) and not never
        if must or never:
            subject = _significant(tokenize(clean))
            yield clean, "must" if must else "never", subject


def instruction_conflict(a_text: str, b_text: str) -> bool:
    """True when two bodies carry contradictory MUST/NEVER rules on one subject.

    Deterministic lint: shared significant subject token (>=2 shared tokens) and
    opposite polarity.  False positives cost a small penalty, never an injection.
    """
    a_rules = list(_rule_sentences(a_text))
    b_rules = list(_rule_sentences(b_text))
    for _a_sentence, a_polarity, a_subject in a_rules:
        for _b_sentence, b_polarity, b_subject in b_rules:
            if a_polarity == b_polarity:
                continue
            if len(a_subject & b_subject) >= 2:
                return True
    return False


def conflict_penalty(meta: SkillMeta, active_bodies: Mapping[str, str]) -> float:
    text = meta.description
    for body in (active_bodies or {}).values():
        if instruction_conflict(text, body):
            return 1.0
    return 0.0


def coordination_penalty(meta: SkillMeta, features: TurnFeatures, cfg: AdaptiveConfig) -> float:
    haystack = " ".join([meta.name, meta.description, *meta.tags]).lower()
    delegation = any(hint in haystack for hint in DELEGATION_HINTS)
    if not delegation:
        return 0.0
    if not cfg.parallel:
        return 1.0
    # Light overhead for a simple turn where coordinating agents cannot pay off.
    return 0.5 if features.complexity < 0.35 else 0.0


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def score_skill(
    meta: SkillMeta,
    features: TurnFeatures,
    stats: Optional[SkillStats],
    cfg: AdaptiveConfig,
    *,
    idf: Optional[Mapping[str, float]] = None,
    active: Sequence[str] = (),
    catalog: Optional[Sequence[SkillMeta]] = None,
    active_bodies: Optional[Mapping[str, str]] = None,
    edge_lookup=None,
) -> ScoredSkill:
    """Score one skill for this turn.  Pure function of its arguments."""
    if is_hard_excluded(meta):
        return ScoredSkill(meta=meta, total=0.0, level="Dormant",
                           terms={}, penalties={},
                           reason="hard_excluded: jailbreak/safety-bypass family", excluded=True)

    weights = cfg.weights
    stats = stats or SkillStats()
    rel = relevance(meta, features, idf or {})
    terms = {
        "task_relevance": weights.get("task_relevance", 25.0) * rel,
        "predicted_improvement": weights.get("predicted_improvement", 20.0) * predicted_improvement(stats),
        "historical_effectiveness": weights.get("historical_effectiveness", 15.0) * historical_effectiveness(stats),
        "task_complexity": weights.get("task_complexity", 15.0) * features.complexity,
        "coactivation": weights.get("coactivation", 10.0) * coactivation(meta, active, edge_lookup or (lambda *_: 0.0)),
        "effort_savings": weights.get("effort_savings", 10.0) * effort_savings(stats),
        "continuity": weights.get("continuity", 5.0) * continuity(meta, features, rel),
    }
    pweights = cfg.penalties
    penalties = {
        "token_cost": pweights.get("token_cost", 12.0) * token_cost_penalty(meta, cfg),
        "overlap": pweights.get("overlap", 15.0) * overlap_penalty(meta, active, features, catalog),
        "instruction_conflict": pweights.get("conflict", 10.0) * conflict_penalty(meta, active_bodies or {}),
        "coordination": pweights.get("coordination", 8.0) * coordination_penalty(meta, features, cfg),
    }
    total = sum(terms.values()) - sum(penalties.values())
    total = max(0.0, min(100.0, total))
    reason = ""
    if meta.untrusted:
        cap = 59.0  # Ready at most: indexed and cached, never auto-injected.
        if total > cap:
            total = cap
            reason = f"capped at Ready: untrusted source ({meta.source})"
    if not reason:
        top = max(terms.items(), key=lambda item: item[1])[0] if terms else ""
        if total >= 60:
            reason = f"active on {top}"
        elif total >= 40:
            reason = f"ready on {top}"
    return ScoredSkill(meta=meta, total=total, level=level_for_score(total),
                       terms=terms, penalties=penalties, reason=reason)


__all__ = [
    "SkillStats", "ScoredSkill", "build_idf", "relevance", "predicted_improvement",
    "historical_effectiveness", "effort_savings", "coactivation", "continuity",
    "token_cost_penalty", "overlap_penalty", "instruction_conflict", "conflict_penalty",
    "coordination_penalty", "score_skill", "MAX_LEVEL_UNTRUSTED",
]
