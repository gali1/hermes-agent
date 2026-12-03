"""Contract tests for ``agent.sssm.runtime`` (contract v2 §7, D-13…D-15).

The runtime seam is what makes the Directive-7 machinery run at all: the audit
found ``modes``/``context_builder``/``compaction`` orphaned (F-01, F-02, F-07).
These tests therefore assert behaviour at the seam, not inside the helpers:

* the returned request is bounded (older turns elided with an explicit marker),
* the state block sits directly after the current user message, fenced and
  labelled as data,
* the budget — and so how much is retained — follows the delegate's metadata,
* every configured mode assembles a different request,
* an invalid compaction recap is refused (the original messages come back),
* the selected mode and its hysteresis counters persist in ``sssm_mode_state``,
* the function never raises.

Stdlib only; runnable as ``python tests/agent/test_sssm_runtime.py`` or pytest.
"""

from __future__ import annotations

import sys
import tempfile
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


OBJECTIVE = "Audit parser.py against CRLF inputs without touching run_agent.py"
PINNED = "never edit run_agent.py"


class _Delegate:
    """Stand-in for the host's ContextEngine delegate (metadata only)."""

    def __init__(self, context_length: int, threshold_tokens: int | None = None):
        self.context_length = context_length
        self.threshold_tokens = (
            threshold_tokens if threshold_tokens is not None else int(context_length * 0.6)
        )
        self.last_prompt_tokens = 0
        self.max_tokens = 4096


def _cfg(**overrides):
    config = _mod("agent.sssm.config")
    section = {"enabled": True}
    section.update(overrides)
    return config.load_config(section=section)


def _state():
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t-runtime",
        version=9,
        objective_original=OBJECTIVE,
        objective_current=OBJECTIVE,
        requirements=[
            schema.Requirement(id="r1", kind="constraint", text=PINNED, pinned=True)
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
            schema.Decision(id="d1", text="normalise CRLF before lexing", rationale="hash parity")
        ],
        actions=[
            schema.ActionRecord(
                id="a1",
                intent="run the lexer test",
                status="observed_failure",
                error="AssertionError: DEADBEEFCAFE1234 mismatch",
            )
        ],
        open_questions=["which fixture uses CRLF?"],
        next_action="patch normalisation in parser.py",
    )


def _conversation(pairs: int = 20, size: int = 600):
    messages = [{"role": "system", "content": "You are a careful engineer."}]
    for index in range(pairs):
        messages.append({"role": "user", "content": f"turn {index}: " + "u" * size})
        messages.append({"role": "assistant", "content": f"reply {index}: " + "a" * size})
    messages.append({"role": "user", "content": "turn final: please continue"})
    return messages


def _block_message(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and "<sssm_state" in content:
            return message
    return None


# --------------------------------------------------------------------------- #
# assembly: bounded, placed, labelled
# --------------------------------------------------------------------------- #
def test_older_turns_are_elided_with_a_marker_not_ignored():
    runtime = _mod("agent.sssm.runtime")
    messages = _conversation()
    out = runtime.assemble_context(_state(), messages, delegate=_Delegate(32_000), config=_cfg())

    assert isinstance(out, list) and out is not messages
    assert len(out) < len(messages), "assembly must actually elide older turns"
    marker = [
        m for m in out if str(m.get("content", "")).startswith("[sssm:elided")
    ]
    assert marker, "eliding without a marker would be silent data loss"
    assert "session store" in marker[0]["content"]

    # Retained transcript messages are the very same objects (never rewritten).
    kept = [m for m in out if m in messages]
    assert kept, "no input message survived assembly"
    for message in kept:
        assert message in messages
    roles = [m["role"] for m in out]
    assert roles[0] == "system"


def test_state_block_follows_the_current_user_message_and_is_labelled():
    runtime = _mod("agent.sssm.runtime")
    messages = _conversation()
    current = messages[-1]
    out = runtime.assemble_context(_state(), messages, delegate=_Delegate(32_000), config=_cfg())

    block = _block_message(out)
    assert block is not None, "assembly must inject the state block"
    index = out.index(block)
    assert out[index - 1] is current, "the block must sit directly after the current user message"
    assert block["role"] == "system", "the block is data, not a user request"

    content = block["content"]
    assert content.startswith("```text")
    assert content.rstrip().endswith("```")
    assert runtime.BLOCK_LABEL in content
    assert "PRIOR WORK" in content
    assert OBJECTIVE in content, "the objective must survive verbatim"
    assert PINNED in content, "pinned constraints must survive verbatim"
    assert 'mode="' in content.split("\n", 2)[1], "the resolved mode is recorded on the block"


def test_full_history_mode_is_byte_equivalent():
    runtime = _mod("agent.sssm.runtime")
    messages = _conversation(pairs=4)
    out = runtime.assemble_context(
        _state(), messages, delegate=_Delegate(32_000), config=_cfg(mode="full_history")
    )
    assert out == messages
    assert out[0] is messages[0]
    assert _block_message(out) is None


# --------------------------------------------------------------------------- #
# budget: from delegate metadata
# --------------------------------------------------------------------------- #
def test_retention_follows_the_delegate_context_window():
    runtime = _mod("agent.sssm.runtime")
    messages = _conversation(pairs=26, size=2_400)
    wide = _cfg(mode="hybrid", keep_last_messages=40, protect_first_n=20)

    small = runtime.assemble_context(_state(), messages, delegate=_Delegate(32_000), config=wide)
    large = runtime.assemble_context(_state(), messages, delegate=_Delegate(200_000), config=wide)

    assert len(small) < len(large), "a 32K model must retain less than a 200K model"
    assert any(str(m.get("content", "")).startswith("[sssm:elided") for m in small)
    assert not any(str(m.get("content", "")).startswith("[sssm:elided") for m in large)

    small_budget = runtime.derive_budget(_Delegate(32_000), wide)
    large_budget = runtime.derive_budget(_Delegate(200_000), wide)
    assert small_budget.total_context_limit == 32_000
    assert large_budget.total_context_limit == 200_000
    assert large_budget.compaction_threshold > small_budget.compaction_threshold * 5


# --------------------------------------------------------------------------- #
# six modes at the seam
# --------------------------------------------------------------------------- #
def test_each_configured_mode_assembles_a_different_request():
    runtime = _mod("agent.sssm.runtime")
    modes = _mod("agent.sssm.modes")
    messages = _conversation(pairs=16)
    delegate = _Delegate(64_000)

    built = {}
    for mode in ("threshold", "hybrid", "single_action", "selective_reading", "full_history"):
        built[mode] = runtime.assemble_context(
            _state(), messages, delegate=delegate, config=_cfg(mode=mode)
        )

    fingerprints = {
        name: tuple(str(m.get("content")) for m in out) for name, out in built.items()
    }
    assert len(set(fingerprints.values())) == 5, "each concrete mode must differ"
    assert built["full_history"] == messages
    assert len(built["single_action"]) < len(built["hybrid"])

    # adaptive is a policy, not a shape: it resolves to a concrete compact mode.
    adaptive_out = runtime.assemble_context(
        _state(), messages, delegate=_Delegate(64_000), config=_cfg()
    )
    block = _block_message(adaptive_out)
    assert block is not None
    header = block["content"].split("\n")[1]
    resolved = header.split('mode="', 1)[1].split('"', 1)[0]
    assert resolved in modes.COMPACT_MODES, resolved


# --------------------------------------------------------------------------- #
# D-15: invalid recap refused
# --------------------------------------------------------------------------- #
def _valid_recap(state, config, messages):
    compaction = _mod("agent.sssm.compaction")
    engine = compaction.ContextCompactionEngine(config)
    return engine.compact(state, messages, budget_tokens=4000)


def test_valid_recap_is_swapped_in_after_the_block():
    runtime = _mod("agent.sssm.runtime")
    state = _state()
    config = _cfg()
    messages = _conversation(pairs=3, size=200)
    recap = _valid_recap(state, config, messages)
    assert runtime.validate_recap(state, recap, config=config).ok is True

    out = runtime.assemble_context(
        state, messages, delegate=_Delegate(32_000), config=config, recap=recap
    )
    recap_messages = [
        m for m in out if "sssm_recap" in str(m.get("content", ""))
    ]
    assert recap_messages, "a valid recap must be offered to the model"
    assert out.index(recap_messages[0]) == out.index(_block_message(out)) + 1


def test_recap_that_drops_a_pinned_item_is_refused():
    runtime = _mod("agent.sssm.runtime")
    state = _state()
    config = _cfg()
    messages = _conversation(pairs=3, size=200)
    recap = _valid_recap(state, config, messages)

    for lossy in (
        recap.replace(PINNED, "(constraint omitted)"),
        recap.replace(OBJECTIVE, "(task paraphrased)"),
        recap.replace("which fixture uses CRLF?", "(question dropped)"),
        recap.replace("run the lexer test", "(failed action dropped)"),
        recap.replace("DEADBEEFCAFE1234", "(identifier dropped)"),
    ):
        result = runtime.validate_recap(state, lossy, config=config)
        assert result.ok is False, "validate must reject the lossy recap"
        out = runtime.assemble_context(
            state, messages, delegate=_Delegate(32_000), config=config, recap=lossy
        )
        assert out is messages, "an invalid recap must not be swapped in"


def test_validate_rejects_an_open_conflict_being_dropped():
    runtime = _mod("agent.sssm.runtime")
    schema = _mod("agent.sssm.schema")
    state = _state()
    config = _cfg()
    messages = _conversation(pairs=2, size=120)
    state.claims.append(
        schema.Claim(id="f2", claim_type="fact", text="CRLF is fine", evidence_ids=["e2"])
    )
    state.conflicts.append(
        schema.Conflict(
            id="c1",
            claim_a_id="f1",
            claim_b_id="f2",
            description="two sources disagree on whether CRLF breaks the lexer",
        )
    )
    recap = _valid_recap(state, config, messages)
    lossy = recap.replace("two sources disagree on whether CRLF breaks the lexer", "(resolved)")
    result = runtime.validate_recap(state, lossy, config=config)
    assert result.ok is False
    assert any(v.startswith("missing_open_conflict") for v in result.violations), result.violations


# --------------------------------------------------------------------------- #
# persistence: sssm_mode_state
# --------------------------------------------------------------------------- #
def _store(config):
    store_mod = _mod("agent.sssm.store")
    directory = tempfile.TemporaryDirectory()
    store = store_mod.SSSMStore(str(Path(directory.name) / "sssm.db"), config=config)
    store.open()
    store.upsert_task(
        {
            "task_id": "t-runtime",
            "objective_original": OBJECTIVE,
            "mode": "adaptive",
            "status": "active",
        }
    )
    store.drain()
    return directory, store


def test_selected_mode_and_counters_persist_to_the_store():
    runtime = _mod("agent.sssm.runtime")
    state = _state()
    config = _cfg()
    messages = _conversation(pairs=3, size=200)
    directory, store = _store(config)
    try:
        runtime.reset_runtime_state()
        runtime.assemble_context(
            state,
            messages,
            delegate=_Delegate(32_000),
            config=config,
            store=store,
            signals={"retrieval_misses": 2},
        )
        rows = store.read_sql(
            "SELECT mode, selected_mode, escalations, clean_turns, retrieval_misses "
            "FROM sssm_mode_state WHERE task_id = ?",
            ("t-runtime",),
        )
        assert rows, "the runtime must write sssm_mode_state when a store is passed"
        assert rows[0]["mode"] == "full_history"
        assert rows[0]["selected_mode"] == "full_history"
        assert int(rows[0]["retrieval_misses"]) == 2

        # A restart (fresh in-process cache) must resume the escalation from the
        # store, not from the configured default: full history means the request
        # comes back untouched, with no block at all.
        runtime.reset_runtime_state()
        first = runtime.assemble_context(
            state,
            messages,
            delegate=_Delegate(32_000),
            config=config,
            store=store,
            signals={"retrieval_misses": 0},
            current_tokens=12_000,
        )
        assert first == messages, "the escalation must survive the restart"

        # ... and then release back to compact operation after clean turns.
        modes_seen = []
        for _ in range(4):
            runtime.reset_runtime_state()
            out = runtime.assemble_context(
                state,
                messages,
                delegate=_Delegate(32_000),
                config=config,
                store=store,
                signals={"retrieval_misses": 0},
                current_tokens=12_000,
            )
            block = _block_message(out)
            if block is not None:
                modes_seen.append(block["content"].split("\n")[1])
        assert modes_seen, "the runtime never returned to compact operation"
        assert any(
            'mode="hybrid"' in header or 'mode="threshold"' in header for header in modes_seen
        )
        assert 'mode="full_history"' not in modes_seen[-1]
    finally:
        store.close()
        directory.cleanup()


def test_no_store_means_no_persistence_but_still_works():
    runtime = _mod("agent.sssm.runtime")
    runtime.reset_runtime_state()
    out = runtime.assemble_context(
        _state(), _conversation(pairs=3), delegate=_Delegate(32_000), config=_cfg()
    )
    assert _block_message(out) is not None


# --------------------------------------------------------------------------- #
# engine projection compatibility (W1 passes SssmState)
# --------------------------------------------------------------------------- #
class _Projection:
    """Mirror of ``engine.SssmState``: the shape W1 actually holds."""

    task_id = "t-projection"
    version = 3
    objective = "Fix the CRLF lexer in parser.py"
    constraints = ["never edit run_agent.py", "keep the diff under 200 lines"]
    questions = ["which fixture uses CRLF?"]
    facts = ["the lexer fails on CRLF"]
    decisions = [{"text": "normalise CRLF before lexing", "rationale": "hash parity"}]
    actions = {
        "a1": {
            "id": "a1",
            "tool_name": "shell",
            "status": "observed_failure",
            "error": "AssertionError: boom",
            "evidence_id": "ev1",
        }
    }
    next_action = "patch normalisation in parser.py"
    phase = "build"


def test_engine_projection_is_adapted_not_dropped():
    runtime = _mod("agent.sssm.runtime")
    out = runtime.assemble_context(
        _Projection(), _conversation(pairs=8), delegate=_Delegate(32_000), config=_cfg()
    )
    block = _block_message(out)
    assert block is not None, "the projection must still produce a state block"
    content = block["content"]

    assert "never edit run_agent.py" in content, "constraints live in a list, not requirements"
    assert "keep the diff under 200 lines" in content
    assert "the lexer fails on CRLF" in content
    assert "normalise CRLF before lexing" in content and "hash parity" in content
    assert "AssertionError: boom" in content
    assert "which fixture uses CRLF?" in content
    assert "patch normalisation in parser.py" in content


# --------------------------------------------------------------------------- #
# never raises
# --------------------------------------------------------------------------- #
def test_never_raises_and_returns_the_input_unchanged():
    runtime = _mod("agent.sssm.runtime")
    messages = _conversation(pairs=3, size=100)

    assert runtime.assemble_context(_state(), None) == []
    assert runtime.assemble_context(None, messages) is messages
    assert runtime.assemble_context("not-a-state", messages) is messages
    assert runtime.assemble_context(_state(), messages) is messages  # no delegate metadata
    assert runtime.assemble_context(_state(), messages, delegate=object()) is messages
    assert runtime.assemble_context(_state(), messages, delegate=_Delegate(0)) is messages
    assert runtime.assemble_context(_state(), "just a string") == "just a string"
    assert runtime.assemble_context(_state(), [1, 2, 3]) == [1, 2, 3]
    assert runtime.assemble_context({"task_id": ""}, messages) is messages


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


def test_current_request_is_never_duplicated_by_the_tail_fallback():
    """Regression: the tail fallback re-appended the anchor, sending the user's
    current request to the model twice (same dict object at two positions)."""
    from agent.sssm.runtime import assemble_context
    from agent.sssm.config import load_config

    class Delegate:
        context_length = 128_000
        threshold_tokens = 96_000

    cfg = load_config(section={"enabled": True})
    messages = [
        {"role": "system", "content": "SYSTEM PROMPT"},
        {"role": "user", "content": "older question"},
        {"role": "assistant", "content": "older answer"},
        {"role": "user", "content": "the current request"},
    ]
    anchor = messages[-1]
    out = assemble_context(
        {"objective": "Ship the lifecycle fix"},
        messages,
        delegate=Delegate(),
        config=cfg,
        current_user_message=anchor,
    )
    assert sum(1 for m in out if m is anchor) == 1, [m.get("content") for m in out]
    assert [m.get("role") for m in out].count("user") == 2
    assert out[-1].get("role") == "system" or out[-2] is anchor
