"""Outcome attribution, promotion, demotion and reset (Phase 16.8).

The rule the whole layer exists to obey: **loads are not successes.**  Nothing is
promoted on frequency.  Promotion needs measured, paired outcomes across several
sessions and days, with a one-sided confidence bound and no regression in errors,
retries or corrections.

One long task cannot promote anything: observations are counted per ``task_id``,
so thirty activations inside one task count once.

Demotion is exponential decay with a 14-day half-life; it is recorded and
reversible and never archives, deletes or edits a skill (the Curator owns
lifecycle — 16.2).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.adaptive_skills.catalog import SkillMeta, is_hard_excluded
from agent.adaptive_skills.config import AdaptiveConfig
from agent.adaptive_skills.scoring import SkillStats
from agent.adaptive_skills.store import AdaptiveStore, OutcomeRow

logger = logging.getLogger(__name__)

PROMOTION_KINDS = ("skill", "group")


@dataclass
class PromotionVerdict:
    skill: str
    eligible: bool
    reasons: List[str] = field(default_factory=list)
    confidence: float = 0.0
    observations: int = 0
    sessions: int = 0
    days: int = 0
    trials_with: int = 0
    trials_without: int = 0
    categories: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "skill": self.skill, "eligible": self.eligible, "reasons": list(self.reasons),
            "confidence": round(self.confidence, 4), "observations": self.observations,
            "sessions": self.sessions, "days": self.days, "trials_with": self.trials_with,
            "trials_without": self.trials_without, "categories": self.categories,
        }


@dataclass
class DemotionVerdict:
    skill: str
    demote: bool
    decayed_contribution: float = 0.0
    window: int = 0
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "skill": self.skill, "demote": self.demote,
            "decayed_contribution": round(self.decayed_contribution, 4),
            "window": self.window, "reasons": list(self.reasons),
        }


def _day(created: float) -> str:
    return datetime.fromtimestamp(created, tz=timezone.utc).strftime("%Y-%m-%d")


def _outcomes(store: AdaptiveStore, skill: str) -> List[OutcomeRow]:
    return store.outcome_rows(skill)


def _mean(total: float, count: int) -> float:
    return float(total) / count if count else 0.0


def stats_for(store: AdaptiveStore, skill: str, *, now: Optional[float] = None,
              half_life_days: float = 14.0) -> SkillStats:
    """Aggregate measured history for one skill.  Zero rows -> all zeros."""
    rows = _outcomes(store, skill)
    with_rows = [r for r in rows if not r.baseline]
    without_rows = [r for r in rows if r.baseline]
    now_ts = now if now is not None else datetime.now(timezone.utc).timestamp()
    contribution = 0.0
    for row in rows:
        age_days = max(0.0, (now_ts - row.created) / 86400.0)
        weight = 0.5 ** (age_days / max(0.1, half_life_days))
        if row.success is True:
            contribution += weight
        elif row.success is False:
            contribution -= weight
        elif row.contribution:
            contribution += weight * float(row.contribution)
    helpful_categories = {
        r.category for r in with_rows if r.success is True and r.category
    }
    return SkillStats(
        activations=store.activation_count(skill),
        injected=store.activation_count(skill, injected_only=True),
        attributed=sum(1 for r in with_rows if r.success is True),
        with_trials=len([r for r in with_rows if r.success is not None]),
        with_success=sum(1 for r in with_rows if r.success is True),
        without_trials=len([r for r in without_rows if r.success is not None]),
        without_success=sum(1 for r in without_rows if r.success is True),
        turns_with=_mean(sum(r.turns for r in with_rows), len(with_rows)),
        turns_without=_mean(sum(r.turns for r in without_rows), len(without_rows)),
        errors_with=_mean(sum(r.tool_errors for r in with_rows), len(with_rows)),
        errors_without=_mean(sum(r.tool_errors for r in without_rows), len(without_rows)),
        retries_with=_mean(sum(r.retries for r in with_rows), len(with_rows)),
        retries_without=_mean(sum(r.retries for r in without_rows), len(without_rows)),
        corrections_with=_mean(sum(r.corrections for r in with_rows), len(with_rows)),
        corrections_without=_mean(sum(r.corrections for r in without_rows), len(without_rows)),
        contribution=contribution,
        categories_helpful=len(helpful_categories),
    )


def one_sided_confidence(success_with: int, trials_with: int,
                         success_without: int, trials_without: int) -> float:
    """P(p_with > p_without) from Beta(0.5,0.5) posteriors (normal approximation)."""
    if trials_with <= 0 or trials_without <= 0:
        return 0.0
    a1, b1 = success_with + 0.5, trials_with - success_with + 0.5
    a2, b2 = success_without + 0.5, trials_without - success_without + 0.5
    mean1, mean2 = a1 / (a1 + b1), a2 / (a2 + b2)
    var1 = (a1 * b1) / ((a1 + b1) ** 2 * (a1 + b1 + 1.0))
    var2 = (a2 * b2) / ((a2 + b2) ** 2 * (a2 + b2 + 1.0))
    sd = math.sqrt(var1 + var2)
    if sd <= 0:
        return 1.0 if mean1 > mean2 else 0.0
    z = (mean1 - mean2) / sd
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def evaluate_promotion(store: AdaptiveStore, skill: str, cfg: AdaptiveConfig, *,
                       category: Optional[str] = None) -> PromotionVerdict:
    """SEMI promotion gate.  Every threshold configurable under ``skills.adaptive.promotion``."""
    promotion = cfg.promotion
    min_obs = int(promotion.get("min_observations", 10))
    min_sessions = int(promotion.get("min_sessions", 3))
    min_days = int(promotion.get("min_days", 3))
    min_conf = float(promotion.get("min_confidence", 0.80))

    verdict = PromotionVerdict(skill=skill, eligible=False)
    rows = [r for r in _outcomes(store, skill) if (category is None or r.category == category)]
    with_rows = [r for r in rows if not r.baseline and r.success is not None]
    without_rows = [r for r in rows if r.baseline and r.success is not None]

    tasks = {r.task_id for r in with_rows if r.task_id}
    verdict.observations = len(tasks)
    verdict.sessions = len({r.session_hash for r in with_rows if r.session_hash})
    verdict.days = len({_day(r.created) for r in with_rows})
    verdict.trials_with = len(with_rows)
    verdict.trials_without = len(without_rows)
    verdict.categories = len({r.category for r in with_rows if r.success is True and r.category})

    reasons = verdict.reasons
    if verdict.observations < min_obs:
        reasons.append(f"observations {verdict.observations} < {min_obs}")
    if verdict.sessions < min_sessions:
        reasons.append(f"sessions {verdict.sessions} < {min_sessions}")
    if verdict.days < min_days:
        reasons.append(f"days {verdict.days} < {min_days}")
    if not with_rows:
        reasons.append("no outcome observations (frequency alone never promotes)")
    if not without_rows:
        reasons.append("no baseline (without) observations")
    if with_rows and without_rows:
        confidence = one_sided_confidence(
            sum(1 for r in with_rows if r.success is True), len(with_rows),
            sum(1 for r in without_rows if r.success is True), len(without_rows),
        )
        verdict.confidence = confidence
        if confidence < min_conf:
            reasons.append(f"confidence {confidence:.2f} < {min_conf:.2f}")
        # No regression: errors, retries and corrections must not rise.
        for name, attr in (("errors", "tool_errors"), ("retries", "retries"),
                           ("corrections", "corrections")):
            with_mean = _mean(sum(getattr(r, attr) for r in with_rows), len(with_rows))
            without_mean = _mean(sum(getattr(r, attr) for r in without_rows), len(without_rows))
            if with_mean > without_mean + 1e-9:
                reasons.append(f"{name} increased ({with_mean:.2f} > {without_mean:.2f})")
    if verdict.categories < 1:
        reasons.append("no category where the skill helped")

    verdict.eligible = not reasons
    return verdict


def evaluate_group_promotion(store: AdaptiveStore, group: str, skills: Sequence[str],
                             cfg: AdaptiveConfig) -> PromotionVerdict:
    """A promoted *combination* needs usefulness in >= 2 task categories (16.8)."""
    min_categories = int(cfg.promotion.get("group_min_categories", 2))
    verdict = PromotionVerdict(skill=group, eligible=False)
    for skill in skills:
        single = evaluate_promotion(store, skill, cfg)
        verdict.observations = max(verdict.observations, single.observations)
        verdict.sessions = max(verdict.sessions, single.sessions)
        verdict.days = max(verdict.days, single.days)
        verdict.trials_with = max(verdict.trials_with, single.trials_with)
        verdict.trials_without = max(verdict.trials_without, single.trials_without)
        verdict.confidence = max(verdict.confidence, single.confidence)
        verdict.categories = max(verdict.categories, single.categories)
        if not single.eligible:
            verdict.reasons.append(f"{skill}: " + "; ".join(single.reasons or ["not eligible"]))
    if verdict.categories < min_categories:
        verdict.reasons.append(f"categories {verdict.categories} < {min_categories} (group)")
    verdict.eligible = not verdict.reasons
    return verdict


def evaluate_demotion(store: AdaptiveStore, skill: str, cfg: AdaptiveConfig, *,
                      now: Optional[float] = None, override: Optional[str] = None) -> DemotionVerdict:
    """Demote when decayed contribution over the window turns negative, or on exclude."""
    half_life = float(cfg.promotion.get("half_life_days", 14.0))
    window = int(cfg.promotion.get("demotion_window", 10))
    verdict = DemotionVerdict(skill=skill, demote=False)
    if override == "exclude":
        verdict.demote = True
        verdict.reasons.append("user excluded the skill")
        return verdict
    rows = [r for r in _outcomes(store, skill) if r.success is not None][:window]
    verdict.window = len(rows)
    if not rows:
        return verdict
    now_ts = now if now is not None else datetime.now(timezone.utc).timestamp()
    total = 0.0
    for row in rows:
        age_days = max(0.0, (now_ts - row.created) / 86400.0)
        weight = 0.5 ** (age_days / max(0.1, half_life))
        total += weight * (1.0 if row.success else -1.0)
    verdict.decayed_contribution = total
    if total < 0:
        verdict.demote = True
        verdict.reasons.append(f"decayed contribution {total:.3f} < 0 over last {len(rows)}")
    return verdict


# ---------------------------------------------------------------------------
# Promotion side effects (never tools, never approvals, never skill edits)
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    out = []
    for char in str(text or "").lower():
        if char.isalnum():
            out.append(char)
        elif out and out[-1] != "-":
            out.append("-")
    return "".join(out).strip("-")


def materialize_bundle(name: str, skills: Sequence[str], description: str = "") -> Optional[Path]:
    """Write ``adaptive-<name>.yaml`` in the existing bundles directory.

    ``generated_by: adaptive`` marks it so a user (and the loader) can tell it
    apart from a hand-written bundle.  A same-named bundle that is not ours is
    never overwritten.
    """
    cleaned = [str(s).strip() for s in skills if str(s).strip()]
    if not cleaned:
        return None
    from agent.skill_bundles import bundle_path_for, scan_bundles
    import hermes_yaml as yaml

    bundle_name = f"adaptive-{_slug(name) or _slug('group')}"
    path = bundle_path_for(bundle_name)
    if path.exists():
        try:
            existing = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            existing = {}
        if str((existing or {}).get("generated_by", "")) != "adaptive":
            logger.warning("adaptive: refusing to overwrite user bundle %s", path)
            return None
    payload = {
        "name": bundle_name,
        "skills": cleaned,
        "generated_by": "adaptive",
    }
    if description:
        payload["description"] = description
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8-sig")
    try:
        scan_bundles()
    except Exception:
        logger.debug("adaptive: bundle cache refresh failed", exc_info=True)
    return path


def promote(store: AdaptiveStore, verdict: PromotionVerdict, *, group_skills: Sequence[str] = (),
            materialize: bool = True) -> Dict[str, Any]:
    """Record a promotion; for a group, also materialize the bundle.  Never promotes exclusions."""
    if not verdict.eligible:
        return {"promoted": False, "reasons": verdict.reasons}
    # Hard exclusions are never promoted, whatever the numbers say (16.3).
    from agent.adaptive_skills.catalog import get_skill

    meta = get_skill(verdict.skill)
    if meta is not None and is_hard_excluded(meta):
        return {"promoted": False, "reasons": ["hard-excluded: jailbreak/safety-bypass family"]}
    kind = "group" if group_skills else "skill"
    store.record_promotion({
        "skill": verdict.skill, "kind": kind, "action": "promote",
        "confidence": verdict.confidence,
        "reason": f"{verdict.observations} obs / {verdict.sessions} sessions / "
                  f"{verdict.days} days, confidence {verdict.confidence:.2f}",
    })
    bundle_path = None
    if group_skills and materialize:
        bundle_path = materialize_bundle(
            verdict.skill, group_skills,
            description=f"adaptive bundle promoted after {verdict.observations} measured tasks",
        )
    return {"promoted": True, "kind": kind, "bundle": str(bundle_path) if bundle_path else None}


def demote(store: AdaptiveStore, verdict: DemotionVerdict) -> bool:
    if not verdict.demote:
        return False
    store.record_promotion({
        "skill": verdict.skill, "kind": "skill", "action": "demote",
        "confidence": 0.0, "reason": "; ".join(verdict.reasons)[:180],
    })
    return True


def reset_learning(store: AdaptiveStore, *, backup: bool = True) -> Dict[str, Any]:
    """Clear learned tables after a backup copy.  Overrides and mode state survive."""
    backup_path: Optional[str] = None
    if backup:
        try:
            path = store.backup()
            backup_path = str(path) if path else None
        except Exception:
            logger.warning("adaptive: reset backup failed; refusing to clear", exc_info=True)
            return {"reset": False, "reason": "backup_failed", "backup": None}
    store.clear_learned()
    store.drain()
    return {"reset": True, "backup": backup_path,
            "kept": ["overrides", "mode_state"]}


__all__ = [
    "PromotionVerdict", "DemotionVerdict", "stats_for", "one_sided_confidence",
    "evaluate_promotion", "evaluate_group_promotion", "evaluate_demotion",
    "materialize_bundle", "promote", "demote", "reset_learning",
]
