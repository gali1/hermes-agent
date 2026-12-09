"""Scheduling of the automatic background review: ``auxiliary.background_review`` trigger/interval/
min_turns, and the turn counter that must count COMPLETED USER TURNS only.

A turn is one user request plus the assistant response that answers it. Tool calls, shell
commands and intermediate tool messages never count as turns — the counter is incremented exactly
once per finalised turn, at the turn finalizer's single call site
(``agent.turn_finalizer._mirror_turn_to_memory`` -> ``background_review.schedule_turn_review``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
import yaml

import agent.background_review as background_review
from agent.turn_finalizer import _mirror_turn_to_memory


# --------------------------------------------------------------------------- fixtures / helpers


@pytest.fixture(autouse=True)
def hermes_home(tmp_path, monkeypatch):
    """Keep the per-session checkpoint file (``state/background_review/<sid>.json``) in tmp."""
    (tmp_path / ".env").touch()
    (tmp_path / "config.yaml").write_text("auxiliary:\n  background_review:\n    interval: 10\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli import config as config_mod

    config_mod._RAW_CONFIG_CACHE.clear()
    yield tmp_path
    config_mod._RAW_CONFIG_CACHE.clear()


def _install_policy(monkeypatch, **overrides):
    """Serve one ``auxiliary.background_review`` block to every config read in this test."""
    block = {"enabled": True, "trigger": "interval", "interval": 5, "min_turns": 1}
    block.update(overrides)
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"auxiliary": {"background_review": block}})
    return block


class FakeAgent:
    """Just enough of an AIAgent for the finalizer's review gate."""

    def __init__(self, session_id: str = "sess-interval") -> None:
        self.session_id = session_id
        self._memory_enabled = True
        self._user_profile_enabled = False
        self.valid_tool_names = {"skill_manage"}
        self.skip_background_review = False
        self._delegate_depth = 0
        self._end_session_on_close = True
        self._background_review_incremental = False
        self._background_review_checkpoint_end: int | None = None
        self._session_messages: list[dict] = []
        self.spawned: list[dict] = []
        self.aux_failures: list[tuple] = []

    # finalizer deps
    def _sync_external_memory_for_turn(self, **_kwargs) -> None:
        pass

    def _spawn_background_review(self, messages_snapshot, review_memory=False, review_skills=False, **_kwargs):
        self.spawned.append({
            "messages": list(messages_snapshot),
            "review_memory": review_memory,
            "review_skills": review_skills,
        })

    def _emit_auxiliary_failure(self, label, error) -> None:
        self.aux_failures.append((label, error))

    def _safe_print(self, *_args, **_kwargs) -> None:
        pass


def _append_turn(messages: list[dict], index: int, tool_calls: int = 0) -> list[dict]:
    """Append ONE completed user turn (one request, one answering assistant message)."""
    messages.append({"role": "user", "content": f"user request {index}"})
    if tool_calls:
        calls = [
            {"id": f"call-{index}-{i}", "type": "function",
             "function": {"name": "terminal", "arguments": "{}"}}
            for i in range(tool_calls)
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call in calls:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": "ok"})
    messages.append({"role": "assistant", "content": f"answer {index}"})
    return messages


def _run_turn(agent: FakeAgent, messages: list[dict]) -> None:
    """Drive the real finalizer call site for one completed turn."""
    _mirror_turn_to_memory(
        agent, original_user_message=messages[-1], final_response="answer",
        interrupted=False, messages=messages, review_memory=True, review_skills=False, vetoed=False,
    )


def _turns(agent: FakeAgent, count: int, *, start: int = 1, tool_calls: int = 0) -> list[dict]:
    messages = list(agent._session_messages)
    for index in range(start, start + count):
        _append_turn(messages, index, tool_calls=tool_calls)
        _run_turn(agent, messages)
        agent._session_messages = messages
    return messages


def _checkpoint(agent: FakeAgent) -> background_review._ReviewCheckpoint:
    return background_review._load_review_checkpoint(agent)


# ------------------------------------------------------------------------------------- tests


def test_post_turn_spawns_every_turn_regardless_of_interval(monkeypatch):
    """post_turn keeps today's behaviour: one review per completed turn, interval ignored."""
    _install_policy(monkeypatch, trigger="post_turn", interval=30, min_turns=5)
    agent = FakeAgent()

    messages = _turns(agent, 3)

    assert len(agent.spawned) == 3
    # post_turn replays the whole transcript (warm prompt cache), like before this change.
    assert agent.spawned[-1]["messages"] == messages
    assert _checkpoint(agent).turns_since_review == 3


def test_interval_spawns_only_on_the_interval_th_turn(monkeypatch):
    """interval=5 spawns on the 5th completed turn and not on the 4th."""
    _install_policy(monkeypatch, trigger="interval", interval=5, min_turns=1)
    agent = FakeAgent()

    _turns(agent, 4)
    assert agent.spawned == [], "a review must not run before `interval` turns accumulated"
    assert _checkpoint(agent).turns_since_review == 4

    messages = _turns(agent, 1, start=5)
    assert len(agent.spawned) == 1
    # No checkpoint yet -> the first review covers the whole accumulated transcript.
    assert agent.spawned[0]["messages"] == messages


def test_interval_reviews_only_turns_since_the_last_successful_review(monkeypatch):
    """After a successful review the checkpoint advances; the next review covers only new turns."""
    _install_policy(monkeypatch, trigger="interval", interval=5, min_turns=1)
    agent = FakeAgent()

    first = _turns(agent, 5)
    assert len(agent.spawned) == 1
    background_review.note_review_success(agent, len(first))
    assert _checkpoint(agent).turns_since_review == 0

    second = _turns(agent, 5, start=6)
    assert len(agent.spawned) == 2
    snapshot = [m["content"] for m in agent.spawned[1]["messages"] if m["role"] == "user"]
    assert snapshot == [f"user request {i}" for i in range(6, 11)], "review must start at the checkpoint"


def test_turn_with_many_tool_calls_counts_as_exactly_one_turn(monkeypatch):
    """HARD REQUIREMENT: 20 tool calls in one turn is ONE turn, never 20 (or 23 messages)."""
    _install_policy(monkeypatch, trigger="interval", interval=5, min_turns=1)
    agent = FakeAgent()

    messages: list[dict] = []
    _append_turn(messages, 1, tool_calls=20)  # 1 user + 1 assistant + 20 tool results + 1 answer
    assert len(messages) == 23
    _run_turn(agent, messages)
    agent._session_messages = messages

    assert _checkpoint(agent).turns_since_review == 1
    assert agent.spawned == [], "23 messages are still one turn, and one turn is below interval=5"

    _turns(agent, 3, start=2)  # turns 2..4
    assert agent.spawned == [], "four completed turns must not trigger a 5-turn review"

    _turns(agent, 1, start=5)
    assert len(agent.spawned) == 1, "the 5th completed turn is the one that reviews, not the 24th message"


def test_failed_review_does_not_advance_the_checkpoint(monkeypatch, tmp_path):
    """A review that raises leaves the counter and the snapshot start where they were."""
    _install_policy(monkeypatch, trigger="interval", interval=5, min_turns=1)
    agent = FakeAgent()
    messages = _turns(agent, 5)
    assert len(agent.spawned) == 1

    def _boom(*_args, **_kwargs):
        raise RuntimeError("provider timeout")

    monkeypatch.setattr(background_review, "_run_review_fork", _boom)
    monkeypatch.setattr(background_review, "_set_thread_approval_callback", lambda _cb: None)

    background_review._run_review_in_thread(
        agent, messages[-5:], "review prompt", task_cfg={}, checkpoint_index=len(messages))

    assert _checkpoint(agent).turns_since_review == 5, "a failed review must not reset the counter"
    assert _checkpoint(agent).message_index == 0
    assert agent.aux_failures, "the failure is surfaced, not swallowed silently"

    # The next turn retries and still covers every missed turn (no checkpoint -> full transcript).
    agent.spawned.clear()
    retried = _turns(agent, 1, start=6)
    assert len(agent.spawned) == 1
    assert agent.spawned[0]["messages"] == retried
    assert any(m["content"] == "user request 1" for m in agent.spawned[0]["messages"])

    # And a SUCCESSFUL review at the same point does advance it.
    monkeypatch.setattr(background_review, "_run_review_fork", lambda *a, **k: None)
    background_review._run_review_in_thread(
        agent, retried, "review prompt", task_cfg={}, checkpoint_index=len(retried))
    assert _checkpoint(agent).turns_since_review == 0
    assert _checkpoint(agent).message_index == len(retried)


def test_enabled_false_spawns_nothing_in_any_trigger_mode(monkeypatch):
    for trigger in ("post_turn", "interval", "session_end"):
        _install_policy(monkeypatch, enabled=False, trigger=trigger, interval=5, min_turns=1)
        agent = FakeAgent(session_id=f"sess-disabled-{trigger}")

        messages = _turns(agent, 8)
        background_review.maybe_spawn_session_end_review(agent, messages)

        assert agent.spawned == [], f"enabled=false must not spawn for trigger={trigger}"


def test_session_end_spawns_only_at_session_end(monkeypatch):
    _install_policy(monkeypatch, trigger="session_end", interval=5, min_turns=1)
    agent = FakeAgent()

    messages = _turns(agent, 8)
    assert agent.spawned == [], "session_end must not review during the session"
    assert _checkpoint(agent).turns_since_review == 8, "turns are still counted"

    assert background_review.maybe_spawn_session_end_review(agent, messages) is True
    assert len(agent.spawned) == 1
    assert agent.spawned[0]["messages"] == messages
    assert agent.spawned[0]["review_memory"] is True


def test_invalid_trigger_falls_back_to_interval_with_a_warning(monkeypatch, caplog):
    """A bad trigger already in config.yaml is invalid at load time: interval + warning."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"auxiliary": {"background_review": {"trigger": "daily"}}},
    )

    with caplog.at_level(logging.WARNING, logger="agent.background_review"):
        policy = background_review.load_review_policy()

    assert policy.trigger == "interval"
    assert policy.enabled is True
    assert policy.interval == 10 and policy.min_turns == 5
    assert any("auxiliary.background_review.trigger" in record.message
               and "daily" in record.getMessage() for record in caplog.records)


def test_policy_defaults_and_bounds(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"auxiliary": {"background_review": {"interval": 99, "min_turns": 40}}},
    )
    policy = background_review.load_review_policy()
    assert (policy.enabled, policy.trigger, policy.interval) == (True, "interval", 30)
    assert policy.min_turns == 30, "min_turns can never exceed interval"


def test_incremental_review_prompt_says_earlier_turns_were_reviewed(monkeypatch):
    _install_policy(monkeypatch)
    agent = FakeAgent()
    agent._background_review_incremental = True
    agent._background_review_checkpoint_end = 12

    _target, prompt = background_review.spawn_background_review_thread(
        agent, [{"role": "user", "content": "new"}], review_memory=True, review_skills=False,
        task_cfg={})

    assert "already reviewed" in prompt
    assert "Do not duplicate" in prompt


# -------------------------------------------------------------------------------- CLI surface


def _read_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_config_set_rejects_out_of_range_interval(hermes_home, capsys):
    from hermes_cli.config import set_config_value

    with pytest.raises(SystemExit) as excinfo:
        set_config_value("auxiliary.background_review.interval", "100")

    assert excinfo.value.code == 1
    assert ("Error: auxiliary.background_review.interval must be an integer between 5 and 30."
            in capsys.readouterr().err)
    assert _read_config(hermes_home / "config.yaml")["auxiliary"]["background_review"]["interval"] == 10


def test_config_set_rejects_unknown_trigger(hermes_home, capsys):
    from hermes_cli.config import set_config_value

    with pytest.raises(SystemExit) as excinfo:
        set_config_value("auxiliary.background_review.trigger", "daily")

    assert excinfo.value.code == 1
    assert ("Error: auxiliary.background_review.trigger must be one of: post_turn, interval, session_end."
            in capsys.readouterr().err)
    assert "trigger" not in _read_config(hermes_home / "config.yaml")["auxiliary"]["background_review"]


def test_config_set_rejects_min_turns_above_interval(hermes_home, capsys):
    from hermes_cli.config import set_config_value

    with pytest.raises(SystemExit) as excinfo:
        set_config_value("auxiliary.background_review.min_turns", "20")

    assert excinfo.value.code == 1
    assert ("Error: auxiliary.background_review.min_turns must not exceed interval (10)."
            in capsys.readouterr().err)
    assert "min_turns" not in _read_config(hermes_home / "config.yaml")["auxiliary"]["background_review"]


def test_config_set_accepts_valid_values(hermes_home):
    from hermes_cli.config import set_config_value

    set_config_value("auxiliary.background_review.trigger", "post_turn")
    set_config_value("auxiliary.background_review.interval", "5")
    set_config_value("auxiliary.background_review.min_turns", "5")

    block = _read_config(hermes_home / "config.yaml")["auxiliary"]["background_review"]
    assert (block["trigger"], block["interval"], block["min_turns"]) == ("post_turn", 5, 5)


def test_config_unset_interval_falls_back_to_the_default(hermes_home):
    """`hermes config unset` keeps working: the built-in default applies again."""
    from hermes_cli.config import set_config_value, unset_config_value

    set_config_value("auxiliary.background_review.interval", "5")
    unset_config_value("auxiliary.background_review.interval")

    block = _read_config(hermes_home / "config.yaml").get("auxiliary", {}).get("background_review", {})
    assert "interval" not in block
    assert background_review.load_review_policy({"interval": None}).interval == 10
