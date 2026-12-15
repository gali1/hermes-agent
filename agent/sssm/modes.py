"""SSSM budget derivation and operating-mode selection.

Invariants
----------
* The budget is derived from the live model's context window. No provider or
  model size is hardcoded, so a model switch recomputes every threshold.
* A resolved mode never flip-flops between adjacent turns. Escalation is
  immediate (one signal is enough to stop discarding context), de-escalation
  waits for three consecutive clean turns or very low pressure, and lateral
  switches are throttled to at most one every three turns.
* ``select_mode`` is pure: the hysteresis counters travel in (``previous``,
  ``escalations``, ``clean_turns``, ``turns_since_switch``) and out again via
  ``ModeController.snapshot()`` for the ``sssm_mode_state`` row.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

logger = logging.getLogger(__name__)

MODES: tuple[str, ...] = (
    "adaptive",
    "single_action",
    "threshold",
    "full_history",
    "selective_reading",
    "hybrid",
)

SIGNALS: tuple[str, ...] = (
    "multi_source_compare",
    "conflict_reconciliation",
    "cross_module_change",
    "coupled_dependencies",
    "retrieval_misses",
    "long_input_sources",
    "action_count",
    "tool_heavy",
    "context_pressure",
)

# A single one of these says "we are about to lose information that cannot be
# reconstructed from the state block": the reply is needed verbatim, not summarised.
ESCALATION_SIGNALS: tuple[str, ...] = (
    "multi_source_compare",
    "conflict_reconciliation",
    "cross_module_change",
    "coupled_dependencies",
)

ESCALATORY_MODES: tuple[str, ...] = ("full_history", "single_action")

#: Modes that keep the working set small.  ``adaptive`` de-escalates back into
#: one of these once the escalation signals clear (Directive 7.2, §1029).
COMPACT_MODES: tuple[str, ...] = (
    "hybrid",
    "threshold",
    "selective_reading",
    "single_action",
)


# How much context a mode insists on keeping. Escalation to a higher rank is
# applied immediately; anything else has to clear the hysteresis gates below.
MODE_RANK: dict[str, int] = {
    "full_history": 3,
    "single_action": 2,
    "hybrid": 1,
    "threshold": 1,
    "selective_reading": 1,
}

CLEAN_TURNS_TO_DEESCALATE = 3
LATERAL_SWITCH_TURNS = 3
LOW_PRESSURE = 0.30
SELECTIVE_READING_PRESSURE = 0.35
THRESHOLD_PRESSURE_FACTOR = 0.75
SINGLE_ACTION_MIN_ACTIONS = 8
RETRIEVAL_MISS_ESCALATION = 2

# Mirrors ``memory.sssm`` defaults; used only when the caller passes no config.
DEFAULTS: dict[str, Any] = {
    "mode": "adaptive",
    "threshold_fraction": 0.60,
    "preflight_fraction": 0.90,
    "output_reserve_fraction": 0.15,
    "output_reserve_max_tokens": 32768,
    "min_headroom_tokens": 4096,
    "keep_last_messages": 6,
    "protect_first_n": 3,
    "continuity_turns": 2,
    "state_block_budget_chars": 2600,
    "max_turns": 40,
}

__all__ = [
    "CLEAN_TURNS_TO_DEESCALATE",
    "COMPACT_MODES",
    "DEFAULTS",
    "ESCALATION_SIGNALS",
    "ESCALATORY_MODES",
    "LATERAL_SWITCH_TURNS",
    "MODES",
    "MODE_RANK",
    "SIGNALS",
    "Budget",
    "ModeController",
    "ModeShape",
    "ModeState",
    "compute_budget",
    "config_value",
    "merge_signals",
    "mode_shape",
    "model_metadata_field",
    "select_mode",
]


# ---------------------------------------------------------------------------
# value coercion
# ---------------------------------------------------------------------------


def config_value(config: Any, key: str, default: Any = None) -> Any:
    """Read one config key from a mapping or an attribute-style config object."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    number = _as_float(value, default)
    if not math.isfinite(number):
        return default
    return min(max(number, low), high)


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    return min(max(_as_int(value, default), low), high)


def _truthy(value: Any) -> bool:
    """Boolean-ish test for signals that may be flags or counts."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "none", "no")
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return bool(value)


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """Token/char budget for one request, derived from real model metadata.

    ``state_block_budget`` is a character budget (the state block is rendered
    as text before it is measured), ``max_turns`` bounds how many conversational
    turns the assembler may retain, and the remaining fields are token counts.
    """

    total_context_limit: int
    compaction_threshold: int
    state_block_budget: int
    max_turns: int
    usable_tokens: int = 0
    output_reserve: int = 0
    preflight_threshold: int = 0
    min_headroom: int = 0

    def __post_init__(self) -> None:
        if self.total_context_limit <= 0:
            raise ValueError("total_context_limit must be positive")
        if self.compaction_threshold <= 0:
            raise ValueError("compaction_threshold must be positive")

    @property
    def context_length(self) -> int:
        """Alias used by the ContextEngine seam (``engine.context_length``)."""
        return self.total_context_limit

    @property
    def state_block_budget_chars(self) -> int:
        return self.state_block_budget

    def pressure(self, tokens: int) -> float:
        """Fraction of usable context currently occupied, clamped to [0, 1+]."""
        usable = max(self.usable_tokens, 1)
        return max(_as_int(tokens, 0), 0) / usable

    def tail_budget(self, reserved_tokens: int = 0) -> int:
        """Tokens left for the retained tail once fixed parts are accounted for."""
        return max(self.compaction_threshold - max(reserved_tokens, 0), 0)

    def fits(self, tokens: int) -> bool:
        return _as_int(tokens, 0) <= self.compaction_threshold

    def as_dict(self) -> dict[str, int]:
        return {
            "total_context_limit": self.total_context_limit,
            "usable_tokens": self.usable_tokens,
            "output_reserve": self.output_reserve,
            "compaction_threshold": self.compaction_threshold,
            "preflight_threshold": self.preflight_threshold,
            "min_headroom": self.min_headroom,
            "state_block_budget": self.state_block_budget,
            "max_turns": self.max_turns,
        }


def _metadata_field(metadata: Any, *keys: str) -> Any:
    for key in keys:
        if isinstance(metadata, Mapping):
            value = metadata.get(key)
            if value is not None:
                return value
        else:
            value = getattr(metadata, key, None)
            if value is not None:
                return value
    return None


def compute_budget(
    model_metadata: Any = None,
    config: Any = None,
    *,
    context_length: int | None = None,
    max_tokens: int | None = None,
) -> Budget:
    """Derive a :class:`Budget` from model metadata plus the SSSM config clamps.

    ``model_metadata`` is the host's model metadata (mapping or object) and may
    be omitted when ``context_length`` is supplied. A missing context window is
    an error, never a silently assumed default: compaction thresholds derived
    from a guessed window are worse than no compaction at all.
    """
    if context_length is None:
        context_length = _metadata_field(
            model_metadata,
            "context_length",
            "context_window",
            "max_context_window",
            "max_input_tokens",
        )
    total = _as_int(context_length, 0)
    if total <= 0:
        raise ValueError(
            "compute_budget requires the model's context length "
            "(pass context_length or a model_metadata with one)"
        )

    if max_tokens is None:
        max_tokens = _metadata_field(
            model_metadata, "max_tokens", "max_output_tokens"
        )
    completion = max(_as_int(max_tokens, 0), 0)

    reserve_fraction = _clamp_float(
        config_value(
            config,
            "output_reserve_fraction",
            DEFAULTS["output_reserve_fraction"],
        ),
        0.02,
        0.40,
        DEFAULTS["output_reserve_fraction"],
    )
    reserve_cap = _clamp_int(
        config_value(
            config,
            "output_reserve_max_tokens",
            DEFAULTS["output_reserve_max_tokens"],
        ),
        256,
        1_000_000,
        DEFAULTS["output_reserve_max_tokens"],
    )
    output_reserve = min(
        max(completion, math.ceil(total * reserve_fraction)), reserve_cap
    )
    # Never reserve the whole window; one usable token must remain.
    output_reserve = min(output_reserve, max(total - 1, 0))
    usable = max(total - output_reserve, 1)

    threshold_fraction = _clamp_float(
        config_value(
            config, "threshold_fraction", DEFAULTS["threshold_fraction"]
        ),
        0.30,
        0.90,
        DEFAULTS["threshold_fraction"],
    )
    preflight_fraction = _clamp_float(
        config_value(
            config, "preflight_fraction", DEFAULTS["preflight_fraction"]
        ),
        0.50,
        0.99,
        DEFAULTS["preflight_fraction"],
    )
    requested_headroom = max(
        _as_int(
            config_value(
                config,
                "min_headroom_tokens",
                DEFAULTS["min_headroom_tokens"],
            ),
            0,
        ),
        0,
    )
    headroom = min(requested_headroom, usable // 2)

    if usable > headroom:
        compaction_threshold = min(
            int(usable * threshold_fraction), usable - headroom
        )
    else:  # pathological tiny window: keep half the usable context
        compaction_threshold = max(usable // 2, 1)
    compaction_threshold = max(compaction_threshold, 1)

    preflight_threshold = max(
        1, min(int(compaction_threshold * preflight_fraction), compaction_threshold)
    )

    state_block_budget = _clamp_int(
        config_value(
            config,
            "state_block_budget_chars",
            DEFAULTS["state_block_budget_chars"],
        ),
        600,
        12000,
        DEFAULTS["state_block_budget_chars"],
    )
    max_turns = _clamp_int(
        config_value(config, "max_turns", DEFAULTS["max_turns"]),
        2,
        200,
        DEFAULTS["max_turns"],
    )

    return Budget(
        total_context_limit=total,
        compaction_threshold=compaction_threshold,
        state_block_budget=state_block_budget,
        max_turns=max_turns,
        usable_tokens=usable,
        output_reserve=output_reserve,
        preflight_threshold=preflight_threshold,
        min_headroom=headroom,
    )


# ---------------------------------------------------------------------------
# per-mode context shape
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModeShape:
    """How one mode lays out a request.

    The six modes are not labels: each resolves to a different shape (retained
    head, retained tail, state block, evidence note). ``runtime.assemble_context``
    passes this to ``context_builder.build_active_context`` so the difference is
    visible in the assembled request, not just in ``state.mode``.
    """

    mode: str
    keep_last: int
    protect_first_n: int
    inject_block: bool
    elide: bool
    include_evidence: bool
    strategy: str
    carry_turns: int = 0

    @property
    def max_messages(self) -> int:
        """Hard cap on retained transcript messages (0 == no cap)."""
        return self.keep_last + self.protect_first_n if self.elide else 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "keep_last": self.keep_last,
            "protect_first_n": self.protect_first_n,
            "max_messages": self.max_messages,
            "inject_block": self.inject_block,
            "elide": self.elide,
            "include_evidence": self.include_evidence,
            "strategy": self.strategy,
            "carry_turns": self.carry_turns,
        }


def mode_shape(mode: str | None, config: Any = None) -> ModeShape:
    """Resolve the concrete request shape for ``mode``.

    Derived from the configured ``keep_last_messages`` / ``protect_first_n`` so
    an operator can tune the base; each mode then applies its own policy:

    ==================  ========  =========  =================================
    mode                tail      head       purpose
    ==================  ========  =========  =================================
    adaptive            base      base       default bounded working set
    hybrid              2×base    base       state + retained raw history
    threshold           base      0          over-threshold: newest turns only
    single_action       1         0          one turn, nothing else
    selective_reading   base/3    base       long sources stay out; head kept
    full_history        —         —          untouched (original behaviour)
    ==================  ========  =========  =================================

    ``full_history`` has ``elide=False``: assembly must return the input list
    byte for byte.
    """
    name = str(mode or "adaptive")
    if name not in MODES:
        name = "adaptive"
    base_keep = _clamp_int(
        config_value(config, "keep_last_messages", DEFAULTS["keep_last_messages"]),
        1,
        40,
        DEFAULTS["keep_last_messages"],
    )
    base_protect = _clamp_int(
        config_value(config, "protect_first_n", DEFAULTS["protect_first_n"]),
        0,
        20,
        DEFAULTS["protect_first_n"],
    )
    base_carry = _clamp_int(
        config_value(config, "continuity_turns", DEFAULTS["continuity_turns"]),
        0,
        10,
        DEFAULTS["continuity_turns"],
    )

    if name == "full_history":
        return ModeShape(name, 0, 0, False, False, False, "verbatim")
    if name == "single_action":
        return ModeShape(name, 1, 0, True, True, False, "single_turn")
    if name == "threshold":
        return ModeShape(name, base_keep, 0, True, True, False, "tail_only")
    if name == "hybrid":
        return ModeShape(
            name,
            min(base_keep * 2, 40),
            base_protect,
            True,
            True,
            True,
            "state_plus_history",
            base_carry,
        )
    if name == "selective_reading":
        return ModeShape(
            name,
            max(2, base_keep // 3),
            base_protect,
            True,
            True,
            False,
            "head_plus_tail",
            base_carry,
        )
    return ModeShape(
        name, base_keep, base_protect, True, True, False, "bounded", base_carry
    )


def model_metadata_field(metadata: Any, *keys: str) -> Any:
    """First non-``None`` value among ``keys`` on a mapping or object."""
    return _metadata_field(metadata, *keys)


# ---------------------------------------------------------------------------
# mode selection
# ---------------------------------------------------------------------------


def _history_signals(history: Any) -> dict[str, Any]:
    """Extract signal flags from the history carrier.

    ``history`` may be a signal mapping, a per-turn sequence of mappings (each
    with a ``signals`` sub-mapping or bare signal keys), or a transcript whose
    entries carry no signals in which case nothing is inferred.
    """
    found: dict[str, Any] = {}
    if history is None or isinstance(history, (str, bytes)):
        return found
    if isinstance(history, Mapping):
        nested = history.get("signals")
        if isinstance(nested, Mapping):
            found.update({k: v for k, v in nested.items() if k in SIGNALS})
        found.update({k: v for k, v in history.items() if k in SIGNALS})
        return found
    try:
        turns = list(history)
    except TypeError:
        return found
    for turn in turns:
        if not isinstance(turn, Mapping):
            continue
        nested = turn.get("signals")
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                if key in SIGNALS and _truthy(value):
                    found[key] = value
        for key in SIGNALS:
            if key in turn and _truthy(turn[key]):
                found[key] = turn[key]
    return found


def _desired_mode(
    *,
    pressure: float,
    signals: Mapping[str, Any],
    action_count: int,
    retrieval_misses: int,
    threshold_fraction: float,
) -> str:
    escalated = any(_truthy(signals.get(k)) for k in ESCALATION_SIGNALS)
    escalated = escalated or retrieval_misses >= RETRIEVAL_MISS_ESCALATION

    if escalated:
        return "full_history"
    if action_count >= SINGLE_ACTION_MIN_ACTIONS and _truthy(
        signals.get("tool_heavy")
    ):
        return "single_action"
    if (
        _truthy(signals.get("long_input_sources"))
        and pressure < SELECTIVE_READING_PRESSURE
    ):
        return "selective_reading"
    if pressure >= THRESHOLD_PRESSURE_FACTOR * threshold_fraction:
        return "threshold"
    return "hybrid"


def select_mode(
    budget: Budget | None = None,
    current_tokens: int | None = None,
    history: Any = None,
    *,
    requested: str | None = None,
    pressure: float | None = None,
    signals: Mapping[str, Any] | None = None,
    action_count: int | None = None,
    turns: int = 0,
    config: Any = None,
    previous: str | None = None,
    escalations: int = 0,
    clean_turns: int = 0,
    turns_since_switch: int = 0,
    retrieval_misses: int | None = None,
) -> str:
    """Resolve one of the six operating modes for this turn.

    A non-adaptive ``requested`` mode short-circuits selection. Otherwise the
    desired mode is derived from signals and pressure, then passed through the
    hysteresis gate so two adjacent turns can never disagree.
    """
    requested_mode = str(requested or config_value(config, "mode", "adaptive"))
    if requested_mode not in MODES:
        logger.debug("unknown sssm mode %r; falling back to adaptive", requested_mode)
        requested_mode = "adaptive"
    if requested_mode != "adaptive":
        return requested_mode

    merged: dict[str, Any] = _history_signals(history)
    if signals:
        merged.update(signals)

    if pressure is None:
        pressure = (
            budget.pressure(current_tokens)
            if budget is not None and current_tokens is not None
            else 0.0
        )
    pressure = max(_as_float(pressure, 0.0), 0.0)

    if action_count is None:
        action_count = _as_int(merged.get("action_count"), 0)
    if retrieval_misses is None:
        retrieval_misses = _as_int(merged.get("retrieval_misses"), 0)

    threshold_fraction = _clamp_float(
        config_value(
            config, "threshold_fraction", DEFAULTS["threshold_fraction"]
        ),
        0.30,
        0.90,
        DEFAULTS["threshold_fraction"],
    )

    desired = _desired_mode(
        pressure=pressure,
        signals=merged,
        action_count=max(_as_int(action_count, 0), 0),
        retrieval_misses=max(_as_int(retrieval_misses, 0), 0),
        threshold_fraction=threshold_fraction,
    )

    if previous is None or previous not in MODES or previous == "adaptive":
        return desired
    if desired == previous:
        return previous
    # Needing more context is safe to act on at once: one signal is enough.
    if desired in ESCALATORY_MODES and MODE_RANK.get(
        desired, 0
    ) > MODE_RANK.get(previous, 0):
        return desired
    # Two switches on adjacent turns is exactly the flip-flop the gate forbids.
    if turns_since_switch < 1:
        logger.debug(
            "sssm mode held at %r (switch %r blocked: adjacent turn)", previous, desired
        )
        return previous
    if previous in ESCALATORY_MODES:
        if clean_turns >= CLEAN_TURNS_TO_DEESCALATE or pressure < LOW_PRESSURE:
            return desired
        return previous
    # Lateral churn (threshold <-> hybrid <-> selective_reading) is rate limited.
    if turns_since_switch < LATERAL_SWITCH_TURNS:
        return previous
    return desired


@dataclass
class ModeState:
    """Persisted hysteresis counters (mirrors the ``sssm_mode_state`` columns)."""

    mode: str = "adaptive"
    requested: str = "adaptive"
    escalations: int = 0
    clean_turns: int = 0
    turns_since_switch: int = 0
    turns: int = 0
    retrieval_misses: int = 0
    pressure: float = 0.0
    last_signals: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "selected_mode": self.mode,
            "escalations": self.escalations,
            "clean_turns": self.clean_turns,
            "retrieval_misses": self.retrieval_misses,
            "pressure": round(self.pressure, 6),
        }

    def restore(self, row: Mapping[str, Any] | None) -> None:
        """Adopt persisted counters (``sssm_mode_state`` row) without bumping turns."""
        if not isinstance(row, Mapping):
            return
        mode = str(row.get("selected_mode") or row.get("mode") or "adaptive")
        if mode in MODES:
            self.mode = mode
        self.requested = str(row.get("requested") or self.requested)
        self.escalations = max(_as_int(row.get("escalations"), 0), 0)
        self.clean_turns = max(_as_int(row.get("clean_turns"), 0), 0)
        self.retrieval_misses = max(_as_int(row.get("retrieval_misses"), 0), 0)
        self.pressure = max(_as_float(row.get("pressure"), 0.0), 0.0)


class ModeController:
    """Stateful wrapper that carries the hysteresis counters across turns.

    The engine owns one controller per task; ``observe_turn`` is called once per
    finished turn with the freshly measured pressure and the observed signals.
    """

    def __init__(self, config: Any = None, *, requested: str | None = None) -> None:
        self._config = config
        self._requested = requested or str(
            config_value(config, "mode", "adaptive") or "adaptive"
        )
        self._state = ModeState(
            mode="adaptive",
            requested=self._requested,
        )
        self._started = False

    @property
    def mode(self) -> str:
        return self._state.mode

    @property
    def state(self) -> ModeState:
        return self._state

    def reset(self) -> None:
        self._state = ModeState(mode="adaptive", requested=self._requested)
        self._started = False

    def restore(self, row: Mapping[str, Any] | None) -> None:
        """Prime the controller from a persisted row (survives process restarts).

        A restored mode is settled, not a switch on the current turn: the
        adjacent-turn guard starts satisfied so a stored escalation can still be
        released by clean turns (or low pressure) instead of blocking forever.
        """
        self._state = ModeState(mode="adaptive", requested=self._requested)
        self._state.restore(row)
        self._state.turns_since_switch = 1
        self._started = self._state.mode != "adaptive"

    def observe_turn(
        self,
        budget: Budget | None,
        current_tokens: int | None = None,
        *,
        signals: Mapping[str, Any] | None = None,
        action_count: int = 0,
        retrieval_misses: int | None = None,
        requested: str | None = None,
    ) -> str:
        merged: dict[str, Any] = dict(signals or {})
        if retrieval_misses is None:
            retrieval_misses = _as_int(merged.get("retrieval_misses"), 0)
        self._state.retrieval_misses = max(_as_int(retrieval_misses, 0), 0)

        pressure = (
            budget.pressure(current_tokens)
            if budget is not None and current_tokens is not None
            else 0.0
        )
        # A turn is clean when it brings no new escalation signal. Pressure is a
        # separate release valve (LOW_PRESSURE), not a cleanliness test, otherwise
        # a task stuck at high pressure could never de-escalate.
        clean = not any(_truthy(merged.get(k)) for k in ESCALATION_SIGNALS)

        previous = self._state.mode if self._started else None
        mode = select_mode(
            budget,
            current_tokens,
            None,
            requested=requested or self._requested,
            pressure=pressure,
            signals=merged,
            action_count=action_count,
            turns=self._state.turns,
            config=self._config,
            previous=previous,
            escalations=self._state.escalations,
            clean_turns=self._state.clean_turns,
            turns_since_switch=self._state.turns_since_switch,
            retrieval_misses=self._state.retrieval_misses,
        )

        if previous is None:
            self._state.turns_since_switch = 0
            self._state.clean_turns = 0
        elif mode != previous:
            self._state.turns_since_switch = 0
            self._state.clean_turns = 0
            if mode in ESCALATORY_MODES:
                self._state.escalations += 1
            elif previous in ESCALATORY_MODES:
                self._state.escalations = 0
        else:
            self._state.turns_since_switch += 1
            self._state.clean_turns = (
                self._state.clean_turns + 1 if clean else 0
            )

        self._state.mode = mode
        self._state.turns += 1
        self._state.pressure = pressure
        self._state.last_signals = merge_signals(
            self._state.last_signals, merged
        )
        self._started = True
        return mode

    def snapshot(self) -> dict[str, Any]:
        return self._state.as_row()


def merge_signals(
    base: Mapping[str, Any] | None, update: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Union two signal mappings, keeping the highest count per signal."""
    merged: dict[str, Any] = dict(base or {})
    for key, value in (update or {}).items():
        if key not in SIGNALS:
            continue
        current = merged.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            merged[key] = max(_as_int(current, 0), _as_int(value, 0))
        else:
            merged[key] = _truthy(current) or value
    return merged
