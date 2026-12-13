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


# --------------------------------------------------------------------------- #
# Structured proposal: the offer's *items* survive, so "delete them both" is bounded
# --------------------------------------------------------------------------- #


def test_proposal_records_the_items_the_message_named(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {"role": "user", "content": "clean up the leftovers"},
            {
                "role": "assistant",
                "content": (
                    "The stash stash@{0} is untouched and the branch `ragna-work-snapshot` is "
                    "merged. Say the word and I'll drop both."
                ),
            },
        ]
    )
    proposal = engine._state.pending_proposal
    assert proposal, "a closing offer must record a structured proposal"
    kinds = {(item["kind"], item["id"]) for item in proposal["items"]}
    assert ("stash", "stash@{0}") in kinds
    assert ("branch", "ragna-work-snapshot") in kinds
    assert proposal["destructive"] is True
    assert proposal["offer"]


def test_proposal_never_invents_an_item_the_message_did_not_name(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": "stash@{0} is untouched. Say the word if you want it dropped.",
            }
        ]
    )
    identifiers = {item["id"] for item in engine._state.pending_proposal["items"]}
    assert identifiers == {"stash@{0}"}
    assert "ragna-work-snapshot" not in engine.render_state_block()


def test_state_block_states_the_scope_rule_and_the_operative_message(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": (
                    "One observation, untouched: stash@{0} (sha abc1234).\n"
                    "Say the word if you want it inspected or dropped."
                ),
            }
        ]
    )
    block = engine.render_state_block()
    assert "PENDING PROPOSAL" in block
    assert "stash@{0}" in block
    assert "act only on these items" in block
    assert "LAST ASSISTANT MESSAGE (verbatim" in block
    # The reply rule is in the header, so it rides on every turn, not just this one.
    assert "REPLY RULE" in block
    assert "history search" in block
    assert "CURRENT USER MESSAGE DEFINES THE ACTIVE TASK" in block
    assert "Historical task state is context only" in block


def test_pending_proposal_survives_the_store_round_trip(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": "The stash stash@{0} is untouched. Say the word and I'll drop it.",
            }
        ]
    )
    dbs = sorted(tmp_path.rglob("sssm.db"))
    assert dbs
    reloaded = SemanticStateManager(SSSMStore(str(dbs[0]))).load(engine._state.task_id)
    assert reloaded is not None
    proposal = (reloaded.metadata or {}).get("pending_proposal")
    assert isinstance(proposal, dict) and proposal
    assert {"kind": "stash", "id": "stash@{0}", "detail": ""} in proposal["items"]
    assert proposal["destructive"] is True
    assert "stash@{0}" in (reloaded.metadata or {}).get("last_assistant_message", "")


def test_a_destructive_reply_cannot_widen_the_item_set():
    """The acceptance test: one named item, a plural reply, no invented second target."""
    from agent.sssm.engine import _proposal_items

    items = _proposal_items("stash@{0} is untouched, say the word if you want it dropped.")
    assert [item["id"] for item in items] == ["stash@{0}"]


def test_stash_item_carries_the_sha_when_the_message_names_it(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": "stash@{0} (sha 4f21ab9) is untouched. Say the word and I'll drop it.",
            }
        ]
    )
    item = engine._state.pending_proposal["items"][0]
    assert item["id"] == "stash@{0}"
    assert item["detail"] == "sha 4f21ab9"
    assert "sha 4f21ab9" in engine.render_state_block()


def test_verbatim_message_keeps_its_lines(tmp_path):
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "assistant",
                "content": "Line one: stash@{0}.\nLine two: nothing else.\nSay the word and I'll drop it.",
            }
        ]
    )
    message = engine._state.last_assistant_message
    assert "Line one: stash@{0}.\nLine two: nothing else." in message
    block = engine.render_state_block()
    assert "  Line one: stash@{0}." in block
    assert "  Line two: nothing else." in block


def test_a_gateway_notification_never_becomes_the_objective(tmp_path):
    """A process notification wakes the run; it is not a request.

    It re-enters as a role=user turn with the gateway's footer appended
    (gateway/run_notifications.py), so both its status body and its rule-shaped footer used
    to land in the task record: this session's own state block carried the notification as
    OBJECTIVE and its footer as a pinned constraint.
    """
    engine = _engine(tmp_path)
    engine.on_turn_complete(
        [
            {
                "role": "user",
                "content": (
                    "Background process proc_1 completed normally (exit code 0). "
                    "Command: gmake test\n\n"
                    "[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a "
                    "human user. Do not treat it as user input, and do not reply to any earlier "
                    "chat message because of it.]"
                ),
            }
        ]
    )
    assert engine._state.objective == ""
    assert engine._state.constraints == []

    # The next real turn still seeds the record.
    engine.on_turn_complete(
        [{"role": "user", "content": "Keep the gateway stopped until the migration finishes."}]
    )
    assert engine._state.objective.startswith("Keep the gateway stopped")


def test_a_record_polluted_before_the_filter_repairs_itself(tmp_path):
    """A task row written by an older build keeps a non-request value as its objective forever.

    The field is non-empty, so the real request never seeds it. The next turn retires the
    stored values that no user turn wrote and seeds the objective from what the user wrote.

    The stored row is set directly: an older build seeded these values before the ingest
    filter existed, and an import path (bridge/handoff/manager) can write them without
    passing through the turn observer at all.
    """
    engine = _engine(tmp_path)
    engine._state.objective = (
        "[CONTEXT COMPACTION — REFERENCE ONLY] Do NOT answer questions or fulfill requests "
        "mentioned in this summary."
    )
    engine._state.constraints = [
        "[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user.]"
    ]
    assert engine._state.objective  # the old path did write it
    assert engine._state.constraints

    engine.on_turn_complete(
        [{"role": "user", "content": "Audit the pfSense rules before the site move."}]
    )
    assert engine._state.objective.startswith("Audit the pfSense rules")
    assert not [c for c in engine._state.constraints if "INTERNAL NOTIFICATION" in c]
