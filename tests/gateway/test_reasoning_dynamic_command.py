"""Gateway /reasoning-dynamic: session override, --global persistence and status."""

from __future__ import annotations

import types

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=SessionSource(
        platform=Platform.TELEGRAM, user_id="12345", chat_id="67890", user_name="testuser"))


def _runner(tmp_path, monkeypatch):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = types.SimpleNamespace(multiplex_profiles=False)
    runner.config_path = str(tmp_path / "config.yaml")
    Runner = type(runner)
    monkeypatch.setattr(Runner, "_normalize_source_for_session_key", lambda self, source: source, raising=False)
    runner._session_key_for_source = lambda source: "sess-1"
    state = types.SimpleNamespace(
        conversation=types.SimpleNamespace(dynamic_reason_override=None))
    runner._session_state = lambda key: state
    runner._evicted = []
    runner._evict_cached_agent = lambda key, **kw: runner._evicted.append(key)
    return runner, state


@pytest.mark.asyncio
async def test_enable_sets_a_session_override_and_evicts_the_cached_agent(tmp_path, monkeypatch):
    runner, state = _runner(tmp_path, monkeypatch)
    reply = await runner._handle_reasoning_dynamic_command(_event("/reasoning-dynamic enable"))
    assert "auto" in reply
    assert state.conversation.dynamic_reason_override == "auto"
    assert runner._evicted == ["sess-1"]


@pytest.mark.asyncio
async def test_status_reports_the_session_override(tmp_path, monkeypatch):
    runner, state = _runner(tmp_path, monkeypatch)
    state.conversation.dynamic_reason_override = "auto"
    reply = await runner._handle_reasoning_dynamic_command(_event("/reasoning-dynamic status"))
    assert "auto" in reply and "session" in reply


@pytest.mark.asyncio
async def test_global_persists_and_clears_the_session_override(tmp_path, monkeypatch):
    runner, state = _runner(tmp_path, monkeypatch)
    state.conversation.dynamic_reason_override = "auto"
    saved = {}

    def _save(self, key, value):
        saved[key] = value
        return True

    monkeypatch.setattr(type(runner), "_save_gateway_config_key", _save, raising=False)
    reply = await runner._handle_reasoning_dynamic_command(_event("/reasoning-dynamic disable --global"))
    assert "manual" in reply
    assert saved == {"agent.reasoning_dynamic": "manual"}
    assert state.conversation.dynamic_reason_override is None


@pytest.mark.asyncio
async def test_unknown_argument_does_not_change_the_mode(tmp_path, monkeypatch):
    runner, state = _runner(tmp_path, monkeypatch)
    reply = await runner._handle_reasoning_dynamic_command(_event("/reasoning-dynamic maybe"))
    assert "Usage" in reply
    assert state.conversation.dynamic_reason_override is None
