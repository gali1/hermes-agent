"""Contract tests for ``agent.sssm.modes`` (Directive 7, D-13/D-14).

These are the tests the audit said did not exist (F-09): the six modes were an
unexercised library, and the budget derivation had never been compared across
two models.  Four properties are asserted here:

* the six modes resolve to six *different* request shapes, and building a
  context with each shape produces six different message lists,
* ``adaptive`` escalates to a larger context on repeated retrieval misses or
  conflicting evidence and returns to compact operation afterwards,
* the budget is derived from model metadata: a 32K model and a 200K model get
  proportional thresholds, and a delegate that only reports ``threshold_tokens``
  still yields a window-derived budget,
* the five config keys the audit called inert really change the budget/shape.

Stdlib only; runnable as ``python tests/agent/test_sssm_modes.py`` or pytest.
"""

from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_OWNED = (
    "agent/sssm/runtime.py",
    "agent/sssm/modes.py",
    "agent/sssm/context_builder.py",
    "agent/sssm/compaction.py",
    "agent/sssm/config.py",
)


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


def _cfg(**overrides):
    config = _mod("agent.sssm.config")
    section = {"enabled": True}
    section.update(overrides)
    return config.load_config(section=section)


def _state():
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t-modes",
        version=7,
        objective_original="Audit parser.py against CRLF inputs without touching run_agent.py",
        objective_current="Audit parser.py against CRLF inputs without touching run_agent.py",
        requirements=[
            schema.Requirement(
                id="r1", kind="constraint", text="never edit run_agent.py", pinned=True
            )
        ],
        evidence=[
            schema.EvidenceRef(id="e1", kind="file", locator="file:parser.py"),
            schema.EvidenceRef(id="e2", kind="test_run", locator="pytest:tests/agent"),
        ],
        claims=[
            schema.Claim(
                id="f1", claim_type="fact", text="CRLF breaks the lexer", evidence_ids=["e1"]
            )
        ],
        decisions=[
            schema.Decision(
                id="d1", text="normalise CRLF before lexing", rationale="hash parity"
            )
        ],
        actions=[
            schema.ActionRecord(
                id="a1", intent="run the lexer test", status="observed_failure", error="AssertionError"
            )
        ],
        open_questions=["which fixture uses CRLF?"],
        next_action="patch normalisation in parser.py",
    )


def _messages(pairs: int = 12, size: int = 900):
    messages = [{"role": "system", "content": "You are a careful engineer."}]
    for index in range(pairs):
        messages.append({"role": "user", "content": f"turn {index}: " + "u" * size})
        messages.append({"role": "assistant", "content": f"reply {index}: " + "a" * size})
    return messages


def _build(mode: str, *, budget, messages, config):
    modes = _mod("agent.sssm.modes")
    builder = _mod("agent.sssm.context_builder")
    state = _state()
    shape = modes.mode_shape(mode, config)
    return builder.build_active_context(
        messages=messages,
        state=state,
        budget=budget,
        mode=mode,
        block=(
            "[objective] " + state.objective_original + "\n[constraint] never edit run_agent.py"
        ),
        config=config,
        keep_last=shape.keep_last,
        protect_first_n=shape.protect_first_n,
        max_messages=shape.max_messages or None,
        evidence_slices=["- e1 file:parser.py"] if shape.include_evidence else None,
    )


# --------------------------------------------------------------------------- #
# D-13: six modes, six shapes
# --------------------------------------------------------------------------- #
def test_six_modes_resolve_to_six_distinct_shapes():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    shapes = {name: modes.mode_shape(name, config) for name in modes.MODES}

    signature = {
        name: (
            shape.keep_last,
            shape.protect_first_n,
            shape.inject_block,
            shape.elide,
            shape.include_evidence,
        )
        for name, shape in shapes.items()
    }
    assert len(set(signature.values())) == 6, signature

    assert shapes["full_history"].elide is False
    assert shapes["full_history"].inject_block is False
    assert shapes["single_action"].keep_last == 1
    assert shapes["single_action"].protect_first_n == 0
    assert shapes["threshold"].protect_first_n == 0 < shapes["adaptive"].protect_first_n
    assert shapes["hybrid"].keep_last > shapes["adaptive"].keep_last
    assert shapes["selective_reading"].keep_last < shapes["threshold"].keep_last
    assert shapes["selective_reading"].protect_first_n == shapes["adaptive"].protect_first_n


def test_each_mode_builds_a_different_request():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    budget = modes.compute_budget(context_length=64000, config=config)
    messages = _messages()

    built = {name: _build(name, budget=budget, messages=messages, config=config) for name in modes.MODES}
    for name, assembly in built.items():
        assert assembly.mode == name
        assert len(assembly) < len(messages) or name == "full_history", name

    fingerprints = {
        name: tuple(str(message.get("content")) for message in assembly.messages)
        for name, assembly in built.items()
    }
    assert len(set(fingerprints.values())) == 6, "each mode must produce its own request"

    # full_history is byte-equivalent to the input.
    assert built["full_history"].messages == messages
    assert built["full_history"].injected is False

    # single_action keeps one turn and nothing else.
    assert built["single_action"].elided >= len(messages) - 4
    joined_single = "\n".join(str(m.get("content")) for m in built["single_action"].messages)
    assert "turn 0:" not in joined_single
    assert "turn 11:" in joined_single, "the current turn must survive single_action"

    # threshold keeps the tail only; adaptive/selective_reading keep the head.
    joined_threshold = "\n".join(str(m.get("content")) for m in built["threshold"].messages)
    joined_adaptive = "\n".join(str(m.get("content")) for m in built["adaptive"].messages)
    joined_selective = "\n".join(str(m.get("content")) for m in built["selective_reading"].messages)
    assert "turn 0:" not in joined_threshold
    assert "turn 0:" in joined_adaptive
    assert "turn 0:" in joined_selective
    assert built["hybrid"].elided < built["threshold"].elided

    # hybrid is the only mode that keeps an inline evidence note.
    joined_hybrid = "\n".join(str(m.get("content")) for m in built["hybrid"].messages)
    assert "<sssm_evidence>" in joined_hybrid
    assert "<sssm_evidence>" not in joined_adaptive

    # every eliding mode says what it dropped.
    for name, assembly in built.items():
        if name == "full_history":
            continue
        assert any(
            str(m.get("content", "")).startswith("[sssm:elided")
            for m in assembly.messages
        ), name


def test_adaptive_escalates_on_retrieval_misses_and_returns_to_compact():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    budget = modes.compute_budget(context_length=32000, config=config)
    tokens = int(budget.usable_tokens * 0.5)  # pressure well above LOW_PRESSURE

    controller = modes.ModeController(config, requested="adaptive")
    start = controller.observe_turn(budget, tokens)
    assert start in modes.COMPACT_MODES, start

    escalated = controller.observe_turn(budget, tokens, retrieval_misses=2)
    assert escalated == "full_history", "repeated retrieval misses must widen the context"

    held = controller.observe_turn(budget, tokens, retrieval_misses=0)
    assert held == "full_history", "an adjacent-turn flip-flop must be refused"

    sequence = [controller.observe_turn(budget, tokens, retrieval_misses=0) for _ in range(4)]
    assert sequence[-1] in modes.COMPACT_MODES, sequence
    assert "adaptive" not in sequence, "adaptive must resolve to a concrete mode"


def test_adaptive_escalates_on_conflicting_evidence():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    budget = modes.compute_budget(context_length=32000, config=config)
    controller = modes.ModeController(config, requested="adaptive")
    controller.observe_turn(budget, 2000)
    assert controller.observe_turn(
        budget, 2000, signals={"conflict_reconciliation": True}
    ) == "full_history"


def test_escalated_mode_releases_fast_at_low_pressure():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    budget = modes.compute_budget(context_length=32000, config=config)
    controller = modes.ModeController(config, requested="adaptive")
    controller.observe_turn(budget, 1000)
    controller.observe_turn(budget, 1000, retrieval_misses=2)
    sequence = [controller.observe_turn(budget, 1000, retrieval_misses=0) for _ in range(3)]
    assert sequence[-1] in modes.COMPACT_MODES, sequence


# --------------------------------------------------------------------------- #
# D-14: budget from metadata, never a literal
# --------------------------------------------------------------------------- #
def test_two_models_get_proportional_budgets():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    small = modes.compute_budget(model_metadata={"context_length": 32_000}, config=config)
    large = modes.compute_budget(model_metadata={"context_length": 200_000}, config=config)

    assert small.total_context_limit == 32_000
    assert large.total_context_limit == 200_000
    assert small.compaction_threshold == int((32_000 - 4_800) * 0.60)
    assert large.compaction_threshold == int((200_000 - 30_000) * 0.60)
    assert large.compaction_threshold > small.compaction_threshold * 5
    assert large.preflight_threshold > small.preflight_threshold
    assert large.usable_tokens > small.usable_tokens


def test_budget_is_recomputed_when_the_model_changes():
    modes = _mod("agent.sssm.modes")
    config = _cfg()
    delegate = {"context_length": 32_000, "threshold_tokens": 16_320}
    before = modes.compute_budget(delegate, config)
    delegate["context_length"] = 200_000
    delegate["threshold_tokens"] = 102_000
    after = modes.compute_budget(delegate, config)
    assert after.compaction_threshold != before.compaction_threshold
    assert after.total_context_limit == 200_000


def test_threshold_tokens_metadata_also_derives_a_budget():
    runtime = _mod("agent.sssm.runtime")
    config = _cfg()

    class ThresholdOnly:
        threshold_tokens = 60_000

    budget = runtime.derive_budget(ThresholdOnly(), config)
    # ceil(60000 / threshold_fraction 0.60) — still observed metadata, no window literal.
    assert budget.total_context_limit == 100_000
    assert budget.compaction_threshold > 0


def test_missing_metadata_refuses_to_invent_a_window():
    runtime = _mod("agent.sssm.runtime")
    try:
        runtime.derive_budget(object(), _cfg())
    except ValueError as exc:
        assert "context_length" in str(exc) or "threshold_tokens" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("derive_budget invented a context window from nothing")


def test_owned_modules_contain_no_literal_context_window():
    window_assignment = re.compile(
        r"(context_length|context_window|max_context_window|max_input_tokens)"
        r"\s*=\s*[0-9]"
    )
    offenders: list[str] = []
    for relative in _OWNED:
        path = _REPO_ROOT / relative
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or "getattr(" in stripped:
                continue
            if window_assignment.search(stripped) and "Type | None" not in stripped:
                offenders.append(f"{relative}:{number}: {stripped}")
    assert not offenders, "hardcoded context window(s): " + "; ".join(offenders)


# --------------------------------------------------------------------------- #
# F-03: the five supposedly inert config keys change real behaviour
# --------------------------------------------------------------------------- #
def test_threshold_and_preflight_fractions_feed_the_budget():
    modes = _mod("agent.sssm.modes")
    low = modes.compute_budget(
        context_length=200_000,
        config=_cfg(threshold_fraction=0.35, preflight_fraction=0.55),
    )
    high = modes.compute_budget(
        context_length=200_000,
        config=_cfg(threshold_fraction=0.85, preflight_fraction=0.95),
    )
    assert low.compaction_threshold < high.compaction_threshold
    assert low.preflight_threshold < high.preflight_threshold


def test_min_headroom_tokens_lowers_the_threshold():
    modes = _mod("agent.sssm.modes")
    base = modes.compute_budget(context_length=32_000, config=_cfg())
    padded = modes.compute_budget(
        context_length=32_000, config=_cfg(min_headroom_tokens=20_000)
    )
    assert padded.min_headroom > base.min_headroom
    assert padded.compaction_threshold < base.compaction_threshold


def test_keep_last_and_protect_first_change_the_assembly():
    modes = _mod("agent.sssm.modes")
    messages = _messages(pairs=10, size=40)
    budget = modes.compute_budget(context_length=200_000, config=_cfg())

    narrow = _cfg(keep_last_messages=2, protect_first_n=0)
    wide = _cfg(keep_last_messages=12, protect_first_n=3)

    narrow_shape = modes.mode_shape("adaptive", narrow)
    wide_shape = modes.mode_shape("adaptive", wide)
    assert narrow_shape.keep_last == 2 and narrow_shape.protect_first_n == 0
    assert wide_shape.keep_last == 12 and wide_shape.protect_first_n == 3

    narrow_build = _build("adaptive", budget=budget, messages=messages, config=narrow)
    wide_build = _build("adaptive", budget=budget, messages=messages, config=wide)
    assert len(narrow_build) < len(wide_build)
    assert narrow_build.elided > wide_build.elided
    wide_joined = "\n".join(str(m.get("content")) for m in wide_build.messages)
    narrow_joined = "\n".join(str(m.get("content")) for m in narrow_build.messages)
    assert "turn 0:" in wide_joined
    assert "turn 0:" not in narrow_joined


# --------------------------------------------------------------------------- #
# standalone runner
# --------------------------------------------------------------------------- #
def _run_standalone() -> int:
    failures = 0
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    for name in names:
        try:
            globals()[name]()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(names) - failures} passed, {failures} failed ({len(names)} total)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
