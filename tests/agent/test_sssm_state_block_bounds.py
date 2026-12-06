"""The state block must fit its budget, and a compaction handoff is not the objective.

Live evidence (2026-12-06, task 4e0912996ec4): the task row's ``objective_original`` began with
``[CONTEXT COMPACTION — REFERENCE ONLY]``, and ``render_state_block`` emitted 6,777 chars against
a 2,600 budget — FAILED ACTIONS alone was 26 unbounded entries / 3,068 chars — so every request
carried ``truncated="true"``. Both are continuity defects: the block is what the next turn sees.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.compaction import ContextCompactionEngine
from agent.sssm.config import load_config
from agent.sssm.engine import build_engine
from agent.sssm.schema import ActionRecord, EvidenceRef, Requirement, TaskState


class Delegate:
    def select_context(self, messages, **kw):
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


class Agent:
    def __init__(self, home):
        self.session_id = "sess-bounds"
        self.hermes_home = str(home)
        self.model = "test-model"


def _engine(tmp_path):
    cfg = load_config(section={"enabled": True, "commit_granularity": "per_turn"})
    engine = build_engine(Delegate(), cfg, agent=Agent(tmp_path), hermes_home=str(tmp_path))
    assert engine is not None
    return engine


def _crowded_state() -> TaskState:
    """The shape the live task had: long objective, 12 pinned constraints, 26 failures, 408 refs."""
    return TaskState(
        task_id="crowded",
        version=9,
        objective_original="Wire SSSM continuity into every entry point. " * 9,
        requirements=[
            Requirement(
                id=f"req-{i}",
                kind="constraint",
                text="Keep the guard strict and never relax a check on a live path. " * 3,
                pinned=True,
                status="active",
            )
            for i in range(1, 13)
        ],
        actions=[
            ActionRecord(
                id=f"a{i:02d}",
                intent=f"run probe {i}",
                status="observed_failure",
                error="exit code 1",
            )
            for i in range(26)
        ],
        evidence=[
            EvidenceRef(id=f"ev_{i:04d}", kind="tool", locator=f"tool:call_{i}")
            for i in range(408)
        ],
        open_questions=["keep it short. Did you fix the continuity issue?"],
    )


def test_a_handoff_block_is_not_the_objective(tmp_path):
    engine = _engine(tmp_path)
    engine.observe_messages(
        [
            {
                "role": "user",
                "content": (
                    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted. "
                    "HARD CONSTRAINT: MUST keep the EVC vmx flag. Historical only."
                ),
            },
            {"role": "assistant", "content": "Continuing."},
            {"role": "user", "content": "fix the cutover guard"},
        ]
    )

    assert engine._state.objective == "fix the cutover guard"
    assert not any("MUST keep" in text for text in engine._state.constraints)


def test_a_handoff_alone_leaves_the_objective_empty(tmp_path):
    engine = _engine(tmp_path)
    engine.observe_messages(
        [{"role": "user", "content": "[PRIOR CONTEXT — for reference only] rebuilt the node."}]
    )
    assert engine._state.objective == ""


def test_failed_actions_are_capped_and_the_newest_are_kept():
    engine = ContextCompactionEngine()
    block = engine.render_state_block(_crowded_state())

    assert "run probe 25" in block
    assert "run probe 0" not in block
    assert "earlier failures held in state" in block


def test_evidence_index_is_capped_at_every_level():
    engine = ContextCompactionEngine()
    state = _crowded_state()
    level_zero = engine._render_state_block(state, 0)
    refs = [line for line in level_zero.splitlines() if line.strip().startswith("- ev_")]
    assert len(refs) <= 48
    assert "more refs held in state" in level_zero


def test_the_block_fits_its_budget_instead_of_always_being_truncated():
    engine = ContextCompactionEngine()
    block = engine.render_state_block(_crowded_state())

    assert len(block) <= 2600
    assert 'truncated="true"' not in block
    # The section is never dropped: every pinned constraint keeps its id and one line.
    for i in range(1, 13):
        assert f"[req-{i}]" in block
