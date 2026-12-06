"""A closing offer survives as pending state, so "do it" never needs a transcript search.

The directive's acceptance test is: the assistant says "I found the two defects. Say the word
and I'll fix both." and the user answers "do it" — the proposal must still be in execution state
at that point, with no session-history lookup. These tests drive the real engine and the real
store, and assert the offer reaches the injected state block and the persisted task row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.config import load_config
from agent.sssm.engine import (
    _NEXT_ACTION_LABEL,
    _PENDING_OFFER_PREFIX,
    build_engine,
)
from agent.sssm.manager import SemanticStateManager
from agent.sssm.store import SSSMStore


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    yield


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
        self.session_id = "sess-continuity"
        self.hermes_home = str(home)
        self.model = "test-model"


def _engine(tmp_path):
    cfg = load_config(section={"enabled": True, "commit_granularity": "per_turn"})
    engine = build_engine(Delegate(), cfg, agent=Agent(tmp_path), hermes_home=str(tmp_path))
    assert engine is not None
    return engine


def test_closing_offer_becomes_pending_state(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {"role": "user", "content": "why are three routing tests red?"},
            {
                "role": "assistant",
                "content": (
                    "Both roots are proven. I found the two defects. "
                    "Say the word and I'll fix both."
                ),
            },
        ]
    )
    assert engine._state.next_action.startswith(_PENDING_OFFER_PREFIX)
    # Scope rides along: the sentence before the offer is kept, not just the cue.
    assert "two defects" in engine._state.next_action
    assert "Say the word" in engine._state.next_action

    block = engine.render_state_block()
    assert _NEXT_ACTION_LABEL in block
    assert "two defects" in block


def test_offer_survives_a_store_round_trip(tmp_path):
    """The point of the field: it is in the task row, not only in the live object."""
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {"role": "user", "content": "check the hook"},
            {
                "role": "assistant",
                "content": "The hook cannot bootstrap uv. Say the word and I'll switch it to a manual lint.",
            },
        ]
    )
    dbs = sorted(tmp_path.rglob("sssm.db"))
    assert dbs, "no store was written"
    task_id = engine._state.task_id
    reloaded = SemanticStateManager(SSSMStore(str(dbs[0]))).load(task_id)
    assert reloaded is not None
    assert reloaded.next_action.startswith(_PENDING_OFFER_PREFIX)
    assert "manual lint" in reloaded.next_action


def test_a_later_reply_without_an_offer_retires_it(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [{"role": "assistant", "content": "Both are fixed and verified. Say the word and I'll push."}]
    )
    assert engine._state.next_action.startswith(_PENDING_OFFER_PREFIX)
    engine.on_turn_complete(
        [
            {"role": "user", "content": "what is the version?"},
            {"role": "assistant", "content": "The checkout reports 0d459414247."},
        ]
    )
    assert engine._state.next_action == ""


def test_tool_call_rows_are_not_offers(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": "reading the file",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    )
    assert not engine._state.next_action.startswith(_PENDING_OFFER_PREFIX)


def test_plain_questions_are_not_offers(tmp_path):
    engine = _engine(tmp_path)
    engine.observe_messages(
        [{"role": "assistant", "content": "Which of the two files should I inspect first?"}]
    )
    assert not engine._state.next_action.startswith(_PENDING_OFFER_PREFIX)
