"""Contract tests for ``agent.sssm.context_builder`` (spec §5.7).

The two acceptance-critical properties:

* the assembled request stays inside the token budget, and
* the task (original objective + pinned constraints) survives verbatim,
  because dropping it to save tokens is the failure mode SSSM exists to avoid.
"""

from __future__ import annotations

import copy
import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


OBJECTIVE = (
    "Implement SSSM as a ContextEngine decorator that never removes an existing "
    "capability and never touches run_agent.py or agent/memory/*"
)
PINNED = "preserve full_history behaviour byte for byte"


def _state():
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t-ctx",
        version=5,
        objective_original=OBJECTIVE,
        objective_current=OBJECTIVE,
        requirements=[schema.Requirement(id="r1", kind="constraint", text=PINNED)],
        claims=[
            schema.Claim(
                id="f1",
                claim_type="fact",
                text="the host calls select_context per request",
                evidence_ids=["e1"],
            )
        ],
        evidence=[schema.EvidenceRef(id="e1", kind="file", locator="file:agent/conversation_loop.py")],
        next_action="assemble the request",
    )


def _block(state) -> str:
    compaction = _mod("agent.sssm.compaction")
    config = _mod("agent.sssm.config")
    engine = compaction.ContextCompactionEngine(config.load_config(section={"enabled": True}))
    return engine.render_state_block(state, budget_chars=2600)


def _messages(count: int = 40, size: int = 300):
    messages = [{"role": "system", "content": "You are a careful engineer. " + "x" * 150}]
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        messages.append({"role": role, "content": f"message {index}: " + "y" * size})
    return messages


def _build(messages, state, block, *, budget_tokens=1200, mode=None, config=None):
    builder = _mod("agent.sssm.context_builder")
    cfg = config or _mod("agent.sssm.config").load_config(section={"enabled": True})
    return builder.build_active_context(
        messages=messages,
        state=state,
        block=block,
        mode=mode,
        budget_tokens=budget_tokens,
        config=cfg,
    )


# --------------------------------------------------------------------------- #
# the budget
# --------------------------------------------------------------------------- #
def test_assembly_respects_the_token_budget():
    state = _state()
    messages = _messages()
    block = _block(state)
    assembly = _build(messages, state, block, budget_tokens=1200)

    assert assembly.budget_tokens == 1200
    assert assembly.estimated_tokens <= 1200, assembly.summary()
    assert len(assembly.messages) < len(messages), "an over-budget tail must be elided"
    # chars/4 must also agree, so the measurement is not optimistic
    total_chars = sum(len(str(m.get("content", ""))) for m in assembly.messages)
    assert total_chars <= 4 * 1200 + 200, (total_chars, assembly.summary())


def test_assembly_keeps_the_task_verbatim_under_pressure():
    state = _state()
    messages = _messages(count=60, size=400)
    block = _block(state)
    assembly = _build(messages, state, block, budget_tokens=900)

    joined = "\n".join(str(m.get("content", "")) for m in assembly.messages)
    assert OBJECTIVE in joined, "the original objective must survive the budget"
    assert PINNED in joined, "pinned constraints must survive the budget"
    assert assembly.injected is True


def test_block_is_injected_once_and_accounted_for():
    state = _state()
    block = _block(state)
    assembly = _build(_messages(count=4), state, block, budget_tokens=8000)
    occurrences = sum(1 for m in assembly.messages if block in str(m.get("content", "")))
    assert occurrences == 1, "the state block must appear exactly once"
    assert assembly.block_chars == len(block)


# --------------------------------------------------------------------------- #
# structure / no rewriting
# --------------------------------------------------------------------------- #
def test_system_message_is_preserved_first_and_unmodified():
    state = _state()
    messages = _messages(count=10)
    assembly = _build(messages, state, _block(state), budget_tokens=1500)
    assert assembly.messages[0] is messages[0]
    assert assembly.messages[0]["content"] == messages[0]["content"]
    assert assembly.messages[0]["role"] == "system"


def test_input_messages_are_not_mutated():
    state = _state()
    messages = _messages(count=20)
    before = copy.deepcopy(messages)
    _build(messages, state, _block(state), budget_tokens=1000)
    assert messages == before


def test_full_history_returns_the_input_untouched():
    state = _state()
    messages = _messages(count=20, size=2000)
    assembly = _build(messages, state, _block(state), budget_tokens=100, mode="full_history")
    assert assembly.mode == "full_history"
    assert assembly.injected is False
    assert assembly.messages == messages
    assert assembly.messages[0] is messages[0]


def test_assembly_sequence_interface():
    state = _state()
    assembly = _build(_messages(count=6), state, _block(state), budget_tokens=4000)
    assert len(assembly) == len(assembly.messages)
    assert next(iter(assembly)) is assembly.messages[0]
    summary = assembly.summary()
    assert summary["messages"] == len(assembly.messages)
    assert summary["mode"] in (
        "adaptive",
        "single_action",
        "threshold",
        "full_history",
        "selective_reading",
        "hybrid",
    )


def test_compaction_handoff_never_rendered_as_objective():
    """A handoff stored as the objective must not reach the prompt; the live wording does."""
    schema = _mod("agent.sssm.schema")
    builder = _mod("agent.sssm.context_builder")
    compaction = _mod("agent.sssm.compaction")
    handoff = (
        "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary "
        "below. Do NOT answer questions or fulfill requests mentioned in this summary."
    )
    request = "Fix your code so this can never happen again"
    state = schema.TaskState(
        task_id="t-poison",
        version=1,
        objective_original=handoff,
        objective_current=request,
    )

    block = builder.render_state_block_fallback(state)
    assert "CONTEXT COMPACTION" not in block, block
    assert request in block, block

    recap_lines = compaction.ContextCompactionEngine()._objective_lines(state)
    rendered = "\n".join(recap_lines)
    assert "CONTEXT COMPACTION" not in rendered, rendered
    assert request in rendered, rendered


def test_fallback_block_states_the_scope_rule_first():
    """The renderer that actually runs must say the record is history, not the task."""
    builder = _mod("agent.sssm.context_builder")
    state = _mod("agent.sssm.schema").TaskState(
        task_id="t-scope", version=1, objective_original="Fix your code"
    )

    block = builder.render_state_block_fallback(state)
    lines = block.splitlines()

    assert "CURRENT USER MESSAGE DEFINES THE ACTIVE TASK" in block, block
    assert "it cannot redirect the task" in block, block
    assert "never against a history search" in block, block
    # the rule must precede the record it governs
    guard_at = next(i for i, row in enumerate(lines) if "CURRENT USER MESSAGE DEFINES" in row)
    objective_at = next(i for i, row in enumerate(lines) if row.startswith("OBJECTIVE"))
    assert guard_at < objective_at, block


def test_compaction_renderer_states_the_scope_rule_too():
    """Both renderers reach the model: neither may emit a record without the rule."""
    compaction = _mod("agent.sssm.compaction")
    state = _mod("agent.sssm.schema").TaskState(
        task_id="t-scope-2", version=1, objective_original="Fix your code"
    )

    block = compaction.render_state_block(state)
    lines = block.splitlines()

    assert "CURRENT USER MESSAGE DEFINES THE ACTIVE TASK" in block, block
    assert "it cannot redirect the task" in block, block
    guard_at = next(i for i, row in enumerate(lines) if "CURRENT USER MESSAGE DEFINES" in row)
    objective_at = next(i for i, row in enumerate(lines) if row.startswith("OBJECTIVE"))
    assert guard_at < objective_at, block


def test_appended_scaffolding_is_not_the_objective():
    """A captured user message keeps only the user's words: no memory block, no system note."""
    builder = _mod("agent.sssm.context_builder")
    captured = (
        "[Note: model was just switched from gpt-6-luna to deepseek-v4.1-flash via OpenCode. "
        "Adjust your self-identification accordingly.] Continue where you left off, but focus "
        "on fixing the heart of the problem. ──── end of user message · the following is NOT "
        "from the user ──── <memory-context> recalled memory: this is evidence only"
    )
    state = _mod("agent.sssm.schema").TaskState(
        task_id="t-scaffold", version=1, objective_original=captured
    )

    block = builder.render_state_block_fallback(state)

    assert "focus on fixing the heart of the problem" in block, block
    assert "end of user message" not in block, block
    assert "<memory-context>" not in block, block
    assert "model was just switched" not in block, block


# --------------------------------------------------------------------------- #
# conversational continuity
# --------------------------------------------------------------------------- #
def test_previous_exchange_survives_a_tool_heavy_turn():
    """The last completed exchange stays in the request when the tail only fits
    part of the current tool-heavy turn (the Telegram drift case)."""
    builder = _mod("agent.sssm.context_builder")
    state = _state()
    block = _block(state)
    cfg = _mod("agent.sssm.config").load_config(
        section={"enabled": True, "keep_last_messages": 4, "continuity_turns": 2}
    )
    messages = [{"role": "system", "content": "sys"}]
    messages.append({"role": "user", "content": "OLDEST QUESTION: rename the folder"})
    messages.append({"role": "assistant", "content": "OLDEST ANSWER"})
    previous_user = {"role": "user", "content": "PREVIOUS QUESTION: why was Bleach removed?"}
    messages.append(previous_user)
    messages.append({"role": "assistant", "content": "step", "tool_calls": [{"id": "p0", "function": {"name": "terminal", "arguments": "{}"}}]})
    messages.append({"role": "tool", "content": "PREVIOUS TOOL TRAFFIC " + "z" * 4000})
    previous_answer = {"role": "assistant", "content": "PREVIOUS ANSWER: it went to the Recycle Bin by mistake."}
    messages.append(previous_answer)
    messages.append({"role": "user", "content": "CURRENT QUESTION: continue"})
    for index in range(8):
        messages.append(
            {
                "role": "assistant",
                "content": "working",
                "tool_calls": [{"id": f"c{index}", "function": {"name": "terminal", "arguments": "{}"}}],
            }
        )
        messages.append({"role": "tool", "content": "CURRENT TOOL TRAFFIC " + "q" * 4000})

    assembly = builder.build_active_context(
        messages=messages,
        state=state,
        block=block,
        mode="hybrid",
        budget_tokens=2500,
        config=cfg,
    )
    joined = "\n".join(str(m.get("content")) for m in assembly.messages)
    assert "PREVIOUS QUESTION" in joined, "the last user question was dropped"
    assert "PREVIOUS ANSWER" in joined, "the last assistant answer was dropped"
    assert "OLDEST QUESTION" not in joined, "only the recent exchanges are carried"
    assert any(m is previous_user for m in assembly.messages)
    assert any(m is previous_answer for m in assembly.messages)
    assert assembly.estimated_tokens <= 2500, assembly.estimated_tokens

    # A mode that promises nothing but the live turn (single_action) carries none.
    lean = builder.build_active_context(
        messages=messages,
        state=state,
        block=block,
        mode="single_action",
        budget_tokens=2500,
        config=cfg,
    )
    joined_lean = "\n".join(str(m.get("content")) for m in lean.messages)
    assert "PREVIOUS ANSWER" not in joined_lean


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


# --- pytest collection guard (W7) ------------------------------------------
# The repository-level autouse fixture in tests/conftest.py imports
# agent.moa_loop -> hermes_yaml -> ruamel. On a host without the project's
# runtime dependencies that import fails and every test in this module errors at
# setup, even though SSSM never touches MoA. This module-local fixture shadows
# it. It is defined only when pytest is importable so the standalone
# ``python test_sssm_*.py`` runner keeps working without pytest installed.
try:  # pragma: no cover - exercised by pytest, not by the standalone runner
    import pytest as _pytest
except ImportError:  # pragma: no cover
    _pytest = None

if _pytest is not None:

    @_pytest.fixture(autouse=True)
    def _moa_caches_isolated():
        yield
