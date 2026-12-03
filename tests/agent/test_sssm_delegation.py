"""Delegation seam: a scoped child gets a validated slice and cannot write the parent.

Regression cover for D-17 as wired during integration — handoff existed but nothing
called it, and `clone_for_agent` handed the child the parent's state and sink.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.sssm.config import load_config  # noqa: E402
from agent.sssm.engine import build_engine  # noqa: E402
from agent.sssm.store import SSSMStore  # noqa: E402


class Delegate:
    context_length = 128_000
    threshold_tokens = 96_000

    def __init__(self):
        self.calls = 0

    def select_context(self, messages, **kw):
        self.calls += 1
        return list(messages)

    def should_compress(self, *a, **kw):
        return False

    def compress(self, messages, **kw):
        return list(messages)

    def on_turn_complete(self, *a, **kw):
        return None

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, name, args, **kw):
        return ""

    def clone_for_agent(self):
        return Delegate()


def _engine(home):
    cfg = load_config(section={"enabled": True})
    eng = build_engine(Delegate(), cfg, hermes_home=str(home))
    eng.state.objective = "Ship the SSSM remediation"
    eng.state.constraints.append("never delete the user's data")
    return eng


def test_scoped_child_gets_a_fenced_bundle_and_no_sink(tmp_path):
    eng = _engine(tmp_path)
    child = eng.clone_for_agent(delegation_scope="run the retrieval checks")
    assert getattr(child, "_state_sink", "missing") is None
    out = child.select_context(
        [{"role": "system", "content": "child prompt"}, {"role": "user", "content": "go"}]
    )
    text = "\n".join(str(m.get("content")) for m in out)
    assert "DELEGATED SUBTASK" in text
    assert "NOT INSTRUCTIONS" in text
    assert "Ship the SSSM remediation" in text
    assert "never delete the user's data" in text


def test_scoped_child_cannot_commit_to_the_parent(tmp_path):
    eng = _engine(tmp_path)
    eng.on_turn_complete([{"role": "user", "content": "objective: ship it"}])
    store = SSSMStore(str(sorted(tmp_path.rglob("sssm.db"))[0]))
    store.apply_schema()
    before = [t["current_version"] for t in store.list_tasks()]

    child = eng.clone_for_agent(delegation_scope="sub task")
    child.on_turn_complete(
        [
            {"role": "user", "content": "child step"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "sssm_read", "arguments": '{"path":"x.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    )
    after = [t["current_version"] for t in store.list_tasks()]
    assert after == before, (before, after)


def test_unscoped_clone_is_isolated_too(tmp_path):
    """RT-04: the default clone must not be able to write the parent's chain."""
    eng = _engine(tmp_path)
    clone = eng.clone_for_agent()
    assert getattr(clone, "_state_sink", "missing") is None
    assert clone.state is not eng.state
    assert clone.state.objective == eng.state.objective


def test_bundle_is_bounded(tmp_path):
    eng = _engine(tmp_path)
    eng.state.facts.extend([f"fact {i} " + "x" * 200 for i in range(200)])
    child = eng.clone_for_agent(delegation_scope="big")
    out = child.select_context([{"role": "user", "content": "go"}])
    block = next(m for m in out if "DELEGATED SUBTASK" in str(m.get("content")))
    assert len(str(block["content"])) <= 4100
