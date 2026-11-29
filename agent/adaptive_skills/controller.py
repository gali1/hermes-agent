"""Per-turn adaptive controller (Phase 16.4, 16.5).

``evaluate(turn) -> ActivationPlan`` is called at a turn boundary (where memory
prefetch runs).  It is deterministic local code: no LLM, no network, no mutation
of the system prompt or toolsets.

Modes (16.11):

* ``off``   — the controller is never constructed; nothing is scored, no DB file
  is opened.  ``evaluate_turn`` returns a disabled plan.
* ``always``— runs every turn; promoted/pinned skills pre-warmed at session start.
* ``auto``  — runs every turn, starts Passive, escalates on features only.
* ``semi``  — ``auto`` plus learning and promotion; promoted sets pre-warm from
  the next session.

Hysteresis lives here: enter ``Active`` at >= 60 immediately (one turn), drop
below ``Ready`` only at <= 45 for two consecutive turns, minimum dwell 2 turns.
Budgets: ``max_active`` concurrent skills, ``max_injected_tokens`` per session.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent.adaptive_skills import injection, learning, scoring
from agent.adaptive_skills.catalog import SkillMeta, load_catalog, read_body
from agent.adaptive_skills.config import (
    AdaptiveConfig, level_for_score, level_rank, load_config, LEVELS,
)
from agent.adaptive_skills.features import Turn, TurnFeatures, extract
from agent.adaptive_skills.store import AdaptiveStore, hash_id, open_store

logger = logging.getLogger(__name__)

PASSIVE_CAP = "Passive"


@dataclass
class SkillState:
    level: str = "Dormant"
    turns_at_level: int = 0
    low_streak: int = 0
    score: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "turns": self.turns_at_level,
                "low": self.low_streak, "score": round(self.score, 3)}


@dataclass
class Decision:
    skill: str
    score: float
    level: str
    previous_level: str
    injected: bool
    reason: str
    terms: Dict[str, float] = field(default_factory=dict)
    penalties: Dict[str, float] = field(default_factory=dict)
    untrusted: bool = False
    excluded: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "skill": self.skill, "score": round(self.score, 2), "level": self.level,
            "previous_level": self.previous_level, "injected": self.injected,
            "reason": self.reason, "untrusted": self.untrusted, "excluded": self.excluded,
            "terms": {k: round(v, 2) for k, v in self.terms.items()},
            "penalties": {k: round(v, 2) for k, v in self.penalties.items()},
        }


@dataclass
class ActivationPlan:
    mode: str
    session_hash: str
    category: str = "general"
    features: Optional[TurnFeatures] = None
    decisions: List[Decision] = field(default_factory=list)
    to_inject: List[SkillMeta] = field(default_factory=list)
    baseline_candidates: List[str] = field(default_factory=list)
    tokens_injected: int = 0
    budget_tokens: int = 0
    shadow: bool = False
    disabled: bool = False
    passive_context: bool = False
    stopped: bool = False
    task_id: str = ""

    # -- ergonomics --------------------------------------------------------
    @property
    def injected(self) -> List[str]:
        return [d.skill for d in self.decisions if d.injected]

    @property
    def suppressed(self) -> List[str]:
        return [d.skill for d in self.decisions if not d.injected and d.level in ("Active", "Intensive", "Critical")]

    def decision(self, name: str) -> Optional[Decision]:
        for item in self.decisions:
            if item.skill == name:
                return item
        return None

    def explain(self, name: str) -> str:
        item = self.decision(name)
        if item is None:
            return f"{name}: not in the catalog"
        parts = [f"{name}: {item.level} ({item.score:.1f})", item.reason]
        if item.terms:
            parts.append("terms " + ", ".join(f"{k}={v:.1f}" for k, v in sorted(item.terms.items())))
        if item.penalties:
            parts.append("penalties " + ", ".join(f"{k}={v:.1f}" for k, v in sorted(item.penalties.items())))
        return " | ".join(p for p in parts if p)

    def why_not(self, name: str) -> str:
        item = self.decision(name)
        if item is None:
            return f"{name}: not installed, so it cannot be selected"
        if item.injected:
            return f"{name}: was injected ({item.level}, {item.score:.1f})"
        return f"{name}: not injected ({item.level}, {item.score:.1f}) — {item.reason}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode, "disabled": self.disabled, "shadow": self.shadow,
            "category": self.category, "passive_context": self.passive_context,
            "stopped": self.stopped, "tokens_injected": self.tokens_injected,
            "budget_tokens": self.budget_tokens,
            "features": self.features.as_dict() if self.features else {},
            "decisions": [d.as_dict() for d in self.decisions],
        }

    @classmethod
    def disabled_plan(cls) -> "ActivationPlan":
        return cls(mode="off", session_hash="", disabled=True)


@dataclass
class TurnResult:
    plan: ActivationPlan
    injection_text: str = ""
    injected_names: List[str] = field(default_factory=list)


class Controller:
    """Scores every installed skill each turn and applies hysteresis + budget."""

    def __init__(self, cfg: AdaptiveConfig, *, store: Optional[AdaptiveStore] = None,
                 catalog: Optional[Sequence[SkillMeta]] = None) -> None:
        self.cfg = cfg
        self.store = store
        self._catalog: Optional[List[SkillMeta]] = list(catalog) if catalog is not None else None
        self._idf: Optional[Dict[str, float]] = None
        self._states: Dict[str, SkillState] = {}
        self._stats: Dict[str, scoring.SkillStats] = {}
        self._overrides: Dict[str, Dict[str, Any]] = {}

    # -- lazily loaded, read-only inventory --------------------------------
    @property
    def catalog(self) -> List[SkillMeta]:
        if self._catalog is None:
            self._catalog = load_catalog()
        return self._catalog

    def reset_catalog(self, catalog: Sequence[SkillMeta]) -> None:
        self._catalog = list(catalog)
        self._idf = None

    @property
    def idf(self) -> Dict[str, float]:
        if self._idf is None:
            self._idf = scoring.build_idf(self.catalog)
        return self._idf

    def state(self, name: str) -> SkillState:
        return self._states.setdefault(name, SkillState())

    def stats(self, name: str) -> scoring.SkillStats:
        if name not in self._stats:
            if self.store is None:
                self._stats[name] = scoring.SkillStats()
            else:
                self._stats[name] = learning.stats_for(
                    self.store, name,
                    half_life_days=float(self.cfg.promotion.get("half_life_days", 14.0)),
                )
        return self._stats[name]

    def refresh_stats(self) -> None:
        self._stats.clear()

    def overrides(self) -> Dict[str, Dict[str, Any]]:
        if not self._overrides and self.store is not None:
            try:
                self._overrides = self.store.overrides()
            except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
                self._overrides = {}
        return self._overrides

    def invalidate_overrides(self) -> None:
        self._overrides = {}

    # -- persistence of hysteresis across restarts -------------------------
    def _state_key(self, session_hash: str) -> str:
        return f"hysteresis:{session_hash}"

    def load_state(self, session_hash: str) -> None:
        if self.store is None:
            return
        raw = self.store.get_state(self._state_key(session_hash))
        if not isinstance(raw, dict):
            return
        self._states = {
            str(name): SkillState(
                level=str(data.get("level", "Dormant")),
                turns_at_level=int(data.get("turns", 0)),
                low_streak=int(data.get("low", 0)),
                score=float(data.get("score", 0.0)),
            )
            for name, data in raw.items() if isinstance(data, dict)
        }

    def save_state(self, session_hash: str) -> None:
        if self.store is None:
            return
        try:
            self.store.set_state(self._state_key(session_hash), {
                name: state.as_dict() for name, state in self._states.items()
            })
        except Exception:
            logger.debug("adaptive: hysteresis state save failed", exc_info=True)

    def prewarm(self, names: Sequence[str]) -> None:
        """Session-start readiness for promoted/pinned skills (next session only)."""
        for name in names:
            meta = next((m for m in self.catalog if m.name == name), None)
            if meta is None or meta.untrusted or scoring.is_hard_excluded(meta):
                continue
            state = self.state(name)
            state.level = "Active"
            state.turns_at_level = 1
            state.score = max(state.score, float(self.cfg.hysteresis.get("enter_active", 60)))

    # -- hysteresis --------------------------------------------------------
    def _advance(self, name: str, raw_level: str, score: float) -> str:
        h = self.cfg.hysteresis
        min_dwell = int(h.get("min_dwell", 2))
        drop_turns = int(h.get("drop_turns", 2))
        drop_below = float(h.get("drop_below_ready", 45))
        enter_active = float(h.get("enter_active", 60))
        state = self.state(name)
        previous = state.level
        state.turns_at_level += 1
        state.score = score
        if score <= drop_below:
            state.low_streak += 1
        else:
            state.low_streak = 0
        cur_rank, raw_rank = level_rank(previous), level_rank(raw_level)
        if raw_rank > cur_rank:
            if raw_rank >= level_rank("Active") and score < enter_active:
                return previous
            state.level = raw_level
            state.turns_at_level = 1
        elif raw_rank < cur_rank:
            if state.turns_at_level < min_dwell:
                return previous
            if cur_rank >= level_rank("Active") and raw_rank < level_rank("Ready"):
                if state.low_streak < drop_turns:
                    return previous
            state.level = raw_level
            state.turns_at_level = 1
        return state.level

    # -- evaluate ----------------------------------------------------------
    def evaluate(self, turn: Turn, *, already_injected: Optional[Sequence[str]] = None,
                 tokens_used: int = 0, stopped: bool = False) -> ActivationPlan:
        cfg = self.cfg
        features = extract(turn)
        session_hash = hash_id(turn.session_id or "ephemeral")
        passive = cfg.context_mode(turn.context) == "passive"
        cap = PASSIVE_CAP if passive else "Critical"
        already = set(already_injected or ())
        overrides = self.overrides()

        plan = ActivationPlan(
            mode=cfg.mode, session_hash=session_hash, category=features.category,
            features=features, budget_tokens=cfg.max_injected_tokens, task_id=session_hash,
            passive_context=passive, stopped=bool(stopped),
        )
        if stopped:
            for meta in self.catalog:
                state = self.state(meta.name)
                plan.decisions.append(Decision(
                    skill=meta.name, score=state.score, level="Dormant",
                    previous_level=state.level, injected=False,
                    reason="task completed: injections stopped (16.9)",
                ))
            return plan

        active_now = [name for name, state in self._states.items()
                      if level_rank(state.level) >= level_rank("Active")]

        scored: List[scoring.ScoredSkill] = []
        for meta in self.catalog:
            stats = self.stats(meta.name)
            result = scoring.score_skill(
                meta, features, stats, cfg, idf=self.idf, active=active_now,
                catalog=self.catalog, edge_lookup=self._edge,
            )
            scored.append(result)

        by_name = {item.meta.name: item for item in scored}
        decisions: List[Decision] = []
        for item in scored:
            meta = item.meta
            previous = self.state(meta.name).level
            override = overrides.get(meta.name, {})
            action = str(override.get("action") or "")
            reason_bits: List[str] = []
            score = item.total
            raw_level = item.level
            excluded = item.excluded

            if excluded:
                self._states[meta.name] = SkillState(level="Dormant")
                decisions.append(Decision(
                    skill=meta.name, score=0.0, level="Dormant", previous_level=previous,
                    injected=False, reason=f"never adaptively selected: {item.reason}",
                    excluded=True,
                ))
                continue
            if action == "exclude":
                self._states[meta.name] = SkillState(level="Dormant")
                decisions.append(Decision(
                    skill=meta.name, score=score, level="Dormant", previous_level=previous,
                    injected=False, reason="user excluded (override)", excluded=True,
                ))
                continue
            if action in ("pin", "boost"):
                score = max(score, float(cfg.hysteresis.get("enter_active", 60)))
                raw_level = level_for_score(score)
                reason_bits.append(f"user {action}")
            level = self._advance(meta.name, raw_level, score)
            if level_rank(level) > level_rank(cap):
                level = cap
                self._states[meta.name].level = cap
            if meta.untrusted and level_rank(level) > level_rank("Ready"):
                level = "Ready"
                score = min(score, float(59.0))
                self._states[meta.name].level = "Ready"
                reason_bits.append(f"untrusted source ({meta.source}): Ready at most")

            eligible = level_rank(level) >= level_rank("Active")
            if eligible and level_rank(level) > level_rank(cap):
                eligible = False
            if eligible and meta.name in already:
                reason_bits.append("already injected this session (dedupe)")
                eligible = False
            if eligible and meta.untrusted:
                reason_bits.append("untrusted skills are never auto-injected")
                eligible = False
            decisions.append(Decision(
                skill=meta.name, score=score, level=level, previous_level=previous,
                injected=False, reason="; ".join(filter(None, [item.reason, *reason_bits])),
                terms=item.terms, penalties=item.penalties, untrusted=meta.untrusted,
            ))
            if eligible:
                plan.baseline_candidates.append(meta.name)

        # Shadow window: score and log, inject nothing (baseline, 16.6).
        plan.shadow = self._in_shadow()
        if plan.shadow:
            for decision in decisions:
                if level_rank(decision.level) >= level_rank("Active"):
                    decision.reason = (decision.reason + "; shadow mode: scored, not injected").strip("; ")

        # Budget: concurrent active cap + session token budget.
        budget_left = max(0, cfg.max_injected_tokens - max(0, int(tokens_used)))
        active_slots = max(0, cfg.max_active - len(already))
        candidates = [
            d for d in decisions
            if level_rank(d.level) >= level_rank("Active") and d.skill not in already
            and not d.untrusted and not d.excluded
        ]
        candidates.sort(key=lambda d: (-d.score, d.skill))
        chosen: List[Decision] = []
        for decision in candidates:
            meta = by_name[decision.skill].meta
            estimated = meta.body_tokens
            if plan.shadow:
                decision.reason = decision.reason or "shadow mode"
                continue
            if len(chosen) >= active_slots:
                decision.reason = f"budget: max_active {cfg.max_active} reached"
                continue
            if estimated > budget_left:
                decision.reason = (f"budget: needs ~{estimated} tokens, {budget_left} left "
                                   f"of {cfg.max_injected_tokens}")
                continue
            chosen.append(decision)
            budget_left -= estimated
        chosen_names = {d.skill for d in chosen}
        for decision in decisions:
            if decision.skill in chosen_names:
                decision.injected = True
                decision.reason = (decision.reason + "; injected") if decision.reason else "injected"
        plan.decisions = decisions
        plan.to_inject = [by_name[name].meta for name in chosen_names]
        plan.to_inject.sort(key=lambda m: (-by_name[m.name].total, m.name))
        plan.tokens_injected = sum(m.body_tokens for m in plan.to_inject)
        if plan.shadow:
            plan.baseline_candidates = [
                d.skill for d in decisions if level_rank(d.level) >= level_rank("Active")
            ]
        return plan

    def _edge(self, a: str, b: str) -> float:
        if self.store is None:
            return 0.0
        try:
            return self.store.edge_weight(a, b)
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            return 0.0

    def _in_shadow(self) -> bool:
        window = self.cfg.shadow_tasks
        if window <= 0:
            return False
        if self.store is None:
            return True
        try:
            # The current task is already marked when this runs: tasks 1..N are shadow.
            return self.store.task_count() <= window
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            return True


class AdaptiveSession:
    """One conversation's adaptive state: controller + injection + attribution.

    This is the single call site a runtime needs::

        session = AdaptiveSession(session_id, context="cli")
        result = session.begin_turn(turn)          # plan + text to prepend
        ...
        session.end_turn(success=True, verified=True)

    With ``mode: off`` ``begin_turn`` returns in constant time and never touches
    the disk.
    """

    def __init__(self, session_id: str, *, context: str = "cli",
                 cfg: Optional[AdaptiveConfig] = None,
                 catalog: Optional[Sequence[SkillMeta]] = None,
                 store: Optional[AdaptiveStore] = None) -> None:
        self.session_id = str(session_id or "ephemeral")
        self.context = str(context or "cli")
        self.cfg = cfg or load_config()
        self.session_hash = hash_id(self.session_id)
        self.task_id = hash_id(f"{self.session_id}:task")
        self._catalog = list(catalog) if catalog is not None else None
        self._store_owned = False
        self.store = store
        self.controller: Optional[Controller] = None
        self.tokens_used = 0
        self._completed = False
        self._last_plan: Optional[ActivationPlan] = None
        if self.cfg.is_off():
            return
        if self.store is None:
            self.store = open_store()
            self._store_owned = True
        self.controller = Controller(self.cfg, store=self.store, catalog=self._catalog)
        self.controller.load_state(self.session_hash)
        if self.cfg.mode in ("always", "semi"):
            self.controller.prewarm(self.promoted_names())

    # -- lifecycle ---------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.controller is not None

    def promoted_names(self) -> List[str]:
        if self.store is None:
            return []
        try:
            rows = self.store.query(
                "SELECT skill, action FROM promotions ORDER BY created DESC LIMIT 128"
            )
            latest: dict[str, str] = {}
            for row in rows:
                latest.setdefault(str(row["skill"]), str(row["action"]))
            return [name for name, action in latest.items() if action == "promote"]
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            return []

    def close(self) -> None:
        if self.store is not None and self._store_owned:
            self.store.close()

    def complete(self) -> None:
        """Task reached a terminal state: stop injecting and stop structured aids."""
        self._completed = True

    def reset_task(self, task_id: Optional[str] = None) -> None:
        self.task_id = hash_id(task_id or f"{self.session_id}:task:{self.tokens_used}")
        self._completed = False

    # -- turn --------------------------------------------------------------
    def begin_turn(self, text: str, *, turn_index: int = 0, attachments: Sequence[str] = (),
                   prior_tool_errors: int = 0, prior_tool_calls: int = 0, retries: int = 0,
                   corrections: int = 0, active_goal: bool = False, open_todos: int = 0,
                   resumed: bool = False) -> TurnResult:
        if not self.enabled:
            return TurnResult(plan=ActivationPlan.disabled_plan())
        turn = Turn(
            text=text, session_id=self.session_id, context=self.context, turn_index=turn_index,
            attachments=attachments, prior_tool_errors=prior_tool_errors,
            prior_tool_calls=prior_tool_calls, retries=retries, corrections=corrections,
            active_goal=active_goal, open_todos=open_todos, resumed=resumed,
        )
        if self.store is not None:
            # One "task seen" marker per task: the shadow window counts tasks (16.6).
            self.store.mark_seen(self.session_hash, self.task_id)
        already = self.store.injected_names(self.session_hash) if self.store else set()
        plan = self.controller.evaluate(
            turn, already_injected=already, tokens_used=self.tokens_used, stopped=self._completed,
        )
        payload = injection.InjectedPayload()
        if plan.to_inject and not plan.shadow:
            entries = [(meta, read_body(meta)) for meta in plan.to_inject]
            payload = injection.build_payload(
                entries, cfg=self.cfg,
                remaining_tokens=max(0, self.cfg.max_injected_tokens - self.tokens_used),
            )
            if payload.skipped:
                for name in payload.skipped:
                    decision = plan.decision(name)
                    if decision and decision.injected:
                        decision.injected = False
                        decision.reason = "budget: body did not fit the remaining session budget"
                        plan.to_inject = [m for m in plan.to_inject if m.name != name]
            self.tokens_used += payload.tokens
            plan.tokens_injected = payload.tokens
        self._record_plan(plan, payload)
        self._last_plan = plan
        return TurnResult(plan=plan, injection_text=payload.text, injected_names=payload.names)

    def _record_plan(self, plan: ActivationPlan, payload: injection.InjectedPayload) -> None:
        if self.store is None:
            return
        previous = self.store.session_skill_states(self.session_hash)
        for decision in plan.decisions:
            if level_rank(decision.level) < level_rank("Prepared") and not decision.injected:
                continue
            before = previous.get(decision.skill)
            if before and before[0] == decision.level and before[1] == int(decision.injected):
                continue  # one activation row per (session, skill, level change)
            self.store.record_activation({
                "session_hash": self.session_hash, "task_id": self.task_id, "skill": decision.skill,
                "category": plan.category, "score": decision.score, "level": decision.level,
                "injected": decision.injected, "tokens": 0, "shadow": plan.shadow,
                "reason": decision.reason[:120],
            }, synchronous=True)
        for name in payload.names:
            self._bump_coactivation(name)
        self.store.record_metric("task_seen", 1.0, plan.category)
        self.store.record_metric("injected_tokens", float(plan.tokens_injected), plan.category)
        self.store.record_metric("turn_scored", 1.0, plan.category)
        self.controller.save_state(self.session_hash)

    def _bump_coactivation(self, name: str) -> None:
        if self.store is None:
            return
        injected = self.store.injected_names(self.session_hash)
        for other in injected:
            if other != name:
                self.store.bump_edge(name, other)

    # -- attribution -------------------------------------------------------
    def end_turn(self, *, success: bool, verified: bool = False, retries: int = 0,
                 tool_errors: int = 0, corrections: int = 0, turns: int = 0,
                 wall_ms: int = 0, outcome: str = "") -> Dict[str, Any]:
        """Attribute the task outcome to what was injected and to the baseline."""
        if not self.enabled or self.store is None or not self.cfg.learning:
            return {"recorded": False, "reason": "learning disabled" if self.enabled else "mode off"}
        plan = self._last_plan
        if plan is None:
            return {"recorded": False, "reason": "no plan for this turn"}
        state_label = outcome or ("success" if success else "failure")
        payload_base = {
            "session_hash": self.session_hash, "task_id": self.task_id,
            "category": plan.category, "outcome": state_label, "success": bool(success),
            "verified": bool(verified), "retries": retries, "tool_errors": tool_errors,
            "corrections": corrections, "turns": turns, "wall_ms": wall_ms,
            "contribution": 1.0 if success else -1.0,
        }
        recorded = 0
        for name in plan.injected:
            self.store.record_outcome({**payload_base, "skill": name, "baseline": 0})
            recorded += 1
        for name in plan.baseline_candidates:
            if name in plan.injected:
                continue
            self.store.record_outcome({**payload_base, "skill": name, "baseline": 1})
            recorded += 1
        self.controller.refresh_stats()
        self.controller.save_state(self.session_hash)
        return {"recorded": True, "rows": recorded}

    # -- explanation -------------------------------------------------------
    def explain(self, name: str) -> str:
        if self._last_plan is None:
            return f"{name}: no turn has been scored yet"
        return self._last_plan.explain(name)

    def why_not(self, name: str) -> str:
        if self._last_plan is None:
            return f"{name}: no turn has been scored yet"
        return self._last_plan.why_not(name)

    def status(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"mode": "off", "enabled": False}
        return {
            "mode": self.cfg.mode, "enabled": True, "session_hash": self.session_hash,
            "task_id": self.task_id, "context": self.context,
            "tokens_used": self.tokens_used, "budget": self.cfg.max_injected_tokens,
            "completed": self._completed,
            "catalog_size": len(self.controller.catalog),
            "last_plan": self._last_plan.to_dict() if self._last_plan else None,
        }


def evaluate_turn(turn: Turn, *, cfg: Optional[AdaptiveConfig] = None,
                  catalog: Optional[Sequence[SkillMeta]] = None,
                  store: Optional[AdaptiveStore] = None) -> ActivationPlan:
    """One-shot evaluation for tools and tests.  Mode ``off``: no DB, no writes."""
    config = cfg or load_config()
    if config.is_off():
        return ActivationPlan.disabled_plan()
    session = AdaptiveSession(turn.session_id or "ephemeral", context=turn.context,
                              cfg=config, catalog=catalog, store=store)
    try:
        return session.begin_turn(
            turn.text, turn_index=turn.turn_index, attachments=turn.attachments,
            prior_tool_errors=turn.prior_tool_errors, prior_tool_calls=turn.prior_tool_calls,
            retries=turn.retries, corrections=turn.corrections,
            active_goal=turn.active_goal, open_todos=turn.open_todos, resumed=turn.resumed,
        ).plan
    finally:
        session.close()


__all__ = [
    "Controller", "AdaptiveSession", "ActivationPlan", "Decision", "TurnResult",
    "SkillState", "evaluate_turn", "LEVELS",
]
