"""Operating-mode and budget harness (W7): M-1 .. M-8.

Directive 7.1-7.2 / Appendix E. This is the missing ``test_sssm_modes.py`` the
audit named (F-09): ``select_mode``, ``compute_budget`` and ``ModeController``
had no test coverage at all.

  M-1 adaptive default resolves to hybrid at low pressure
  M-2 single-action for a tool-heavy, many-action task
  M-3 threshold near the compaction threshold
  M-4 full-history on an escalation signal (and on repeated retrieval misses)
  M-5 selective-reading for large sources under low pressure
  M-6 an explicit non-adaptive mode short-circuits selection
  M-7 escalation is immediate (one signal, adjacent turn)
  M-8 de-escalation waits three clean turns; lateral switches are rate limited

Budget cases (B-1 .. B-4) assert the numbers come from model metadata and the
configured fractions, never from a hardcoded window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.modes import (  # noqa: E402
    CLEAN_TURNS_TO_DEESCALATE,
    LATERAL_SWITCH_TURNS,
    MODES,
    ModeController,
    compute_budget,
    select_mode,
)


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    """See tests/agent/test_sssm_bridge.py: shadow the repo MoA fixture."""
    yield


# --- M-1 .. M-5: desired mode from signals/pressure ------------------------
def test_m1_adaptive_defaults_to_hybrid_at_low_pressure():
    assert select_mode() == "hybrid"
    assert select_mode(None, pressure=0.0) == "hybrid"
    assert select_mode(None, pressure=0.44) == "hybrid"


def test_m2_single_action_for_a_tool_heavy_task():
    assert (
        select_mode(None, signals={"tool_heavy": True}, action_count=8) == "single_action"
    )
    # one action short of the trigger stays adaptive
    assert select_mode(None, signals={"tool_heavy": True}, action_count=7) != "single_action"


def test_m3_threshold_near_the_compaction_threshold():
    # default threshold_fraction 0.60, trigger at 0.75 * 0.60 = 0.45
    assert select_mode(None, pressure=0.45) == "threshold"
    assert select_mode(None, pressure=0.60) == "threshold"


@pytest.mark.parametrize(
    "signal",
    ["multi_source_compare", "conflict_reconciliation", "cross_module_change", "coupled_dependencies"],
)
def test_m4_full_history_on_an_escalation_signal(signal):
    assert select_mode(None, pressure=0.9, signals={signal: True}) == "full_history"


def test_m4_full_history_after_repeated_retrieval_misses():
    assert select_mode(None, signals={"retrieval_misses": 1}) != "full_history"
    assert select_mode(None, signals={"retrieval_misses": 2}) == "full_history"


def test_m5_selective_reading_for_large_sources_at_low_pressure():
    assert (
        select_mode(None, pressure=0.1, signals={"long_input_sources": True})
        == "selective_reading"
    )
    # at high pressure the threshold policy wins
    assert (
        select_mode(None, pressure=0.6, signals={"long_input_sources": True})
        == "threshold"
    )


# --- M-6: explicit request ------------------------------------------------
@pytest.mark.parametrize("mode", [m for m in MODES if m != "adaptive"])
def test_m6_explicit_non_adaptive_mode_short_circuits(mode):
    assert select_mode(None, pressure=0.9, signals={"multi_source_compare": True}, requested=mode) == mode


def test_m6_unknown_mode_falls_back_to_adaptive():
    assert select_mode(None, requested="telepathy") == "hybrid"


# --- M-7: escalation -------------------------------------------------------
def test_m7_escalation_applies_on_the_adjacent_turn():
    assert (
        select_mode(
            None,
            signals={"conflict_reconciliation": True},
            previous="threshold",
            turns_since_switch=0,
            clean_turns=0,
        )
        == "full_history"
    )


# --- M-8: hysteresis -------------------------------------------------------
def test_m8_deescalation_waits_three_clean_turns():
    budget = compute_budget(context_length=200_000)
    tokens = int(0.35 * budget.usable_tokens)  # above LOW_PRESSURE, below threshold
    controller = ModeController()
    controller.observe_turn(budget, 0, signals={"multi_source_compare": True})
    observed = []
    for _ in range(CLEAN_TURNS_TO_DEESCALATE + 1):
        observed.append(controller.observe_turn(budget, tokens, signals={}))
    assert observed[:CLEAN_TURNS_TO_DEESCALATE] == ["full_history"] * CLEAN_TURNS_TO_DEESCALATE
    assert observed[CLEAN_TURNS_TO_DEESCALATE] == "hybrid"


def test_m8_lateral_switch_is_rate_limited():
    kwargs = dict(pressure=0.35, previous="threshold", clean_turns=99)
    for turns in range(LATERAL_SWITCH_TURNS):
        assert select_mode(None, turns_since_switch=turns, **kwargs) == "threshold"
    assert select_mode(None, turns_since_switch=LATERAL_SWITCH_TURNS, **kwargs) == "hybrid"


def test_m8_no_adjacent_flip_flop():
    # desired would be hybrid, previous is threshold, adjacent turn -> hold
    assert select_mode(None, pressure=0.35, previous="threshold", turns_since_switch=0) == "threshold"
    assert select_mode(None, pressure=0.35, previous="threshold", turns_since_switch=1) == "threshold"


def test_m8_controller_snapshot_carries_the_counters():
    budget = compute_budget(context_length=200_000)
    controller = ModeController()
    controller.observe_turn(budget, 0, signals={"multi_source_compare": True})
    row = controller.snapshot()
    assert set(row) >= {"mode", "selected_mode", "clean_turns", "pressure"}
    assert row["mode"] == "full_history"
    controller.reset()
    assert controller.mode == "adaptive"


# --- B: budget -------------------------------------------------------------
def test_b1_budget_scales_with_the_model_window():
    small = compute_budget(context_length=32_000)
    large = compute_budget(context_length=200_000)
    assert small.total_context_limit == 32_000
    assert large.total_context_limit == 200_000
    assert small.compaction_threshold < large.compaction_threshold
    assert small.compaction_threshold == int(small.usable_tokens * 0.60)
    assert large.usable_tokens == 170_000
    assert large.compaction_threshold == 102_000
    assert large.preflight_threshold == int(102_000 * 0.90)


def test_b2_missing_metadata_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        compute_budget({})
    with pytest.raises(ValueError):
        compute_budget(context_length=0)


def test_b3_output_reserve_comes_from_the_model_max_tokens():
    budget = compute_budget(context_length=200_000, max_tokens=8192)
    assert budget.output_reserve == 30_000  # 15% of the window
    assert budget.usable_tokens == 170_000
    assert budget.compaction_threshold % 1 == 0


def test_b4_config_fractions_and_clamps_are_honoured():
    budget = compute_budget({"context_length": 100_000, "max_tokens": 4000}, {"threshold_fraction": 0.5})
    assert budget.compaction_threshold == int(budget.usable_tokens * 0.5)
    tuned = compute_budget(
        context_length=100_000,
        config={"state_block_budget_chars": 99_999_999, "max_turns": 1},
    )
    assert tuned.state_block_budget == 12_000  # clamp high
    assert tuned.max_turns == 2  # clamp low
