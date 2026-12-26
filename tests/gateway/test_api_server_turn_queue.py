"""Durable queue/idempotency behaviour of the synchronous OpenAI-compatible endpoints.

The contract under test: one turn per ``Idempotency-Key``, a stored response a retry replays
verbatim, a ``202`` (job id, turns ahead, ``Retry-After``) instead of a held connection when a
turn is already ahead (or the caller opted in with ``Prefer: respond-async``), and ``410
job_expired`` when a restart left a key unsettled — never a second turn. An ordinary single
call keeps its exact 200 shape.
"""

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from unittest.mock import patch

from gateway.config import PlatformConfig
from gateway.platforms.api_server import (
    APIServerAdapter, cors_middleware, security_headers_middleware)
from gateway.platforms.api_server_run_idempotency import RunIdempotencyStore

_RESULT = {"final_response": "hello there", "messages": [], "completed": True, "api_calls": 1}
_USAGE = {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8}

_CHAT_BODY = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
_RESPONSES_BODY = {"model": "test-model", "input": "hi"}


@pytest.fixture
def adapter(tmp_path):
    instance = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    instance._run_idempotency_store.close()
    instance._run_idempotency_store = RunIdempotencyStore(str(tmp_path / "runs_idempotency.db"))
    yield instance
    instance._run_idempotency_store.close()


def _app(adapter) -> web.Application:
    app = web.Application(middlewares=[
        mw for mw in (cors_middleware, security_headers_middleware) if mw is not None])
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    app.router.add_post("/v1/responses", adapter._handle_responses)
    return app


class _Turns:
    """A fake ``_run_agent``: records calls, optionally parks the first one on ``release``."""

    def __init__(self, *, gate_first: bool = False):
        self.calls = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.gate_first = gate_first

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.gate_first and len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
        return dict(_RESULT), dict(_USAGE)


def _threshold(adapter, monkeypatch, value: int) -> None:
    """Make ``gateway.api_server.queue_async_threshold`` read *value* for this adapter."""
    original = adapter._resolve_api_server_int

    def _resolve(key, *, default=0):
        return value if key == "queue_async_threshold" else original(key, default=default)

    monkeypatch.setattr(adapter, "_resolve_api_server_int", _resolve)


# ---------------------------------------------------------------------------
# Nothing changes for a normal single call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unkeyed_single_call_is_unchanged(adapter):
    turns = _Turns()
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY)
            body = await resp.json()

    assert resp.status == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hello there"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "Retry-After" not in resp.headers
    assert "Idempotency-Replayed" not in resp.headers
    assert len(turns.calls) == 1


@pytest.mark.asyncio
async def test_keyed_single_call_is_synchronous_and_unchanged(adapter):
    turns = _Turns()
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY,
                                  headers={"Idempotency-Key": "one"})
            body = await resp.json()

    assert resp.status == 200
    assert "Retry-After" not in resp.headers
    assert body["choices"][0]["message"]["content"] == "hello there"
    assert len(turns.calls) == 1


# ---------------------------------------------------------------------------
# One turn per key
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_completed_retry_replays_the_stored_body_without_rerunning(adapter):
    turns = _Turns()
    headers = {"Idempotency-Key": "replay-me"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            first = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            original = await first.json()
            second = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            replayed = await second.json()

    assert first.status == second.status == 200
    # Byte-for-byte the same completion: the retry learns the outcome it never saw.
    assert replayed == original
    assert second.headers["Idempotency-Replayed"] == "true"
    assert len(turns.calls) == 1


@pytest.mark.asyncio
async def test_concurrent_duplicate_waits_and_shares_one_turn(adapter):
    turns = _Turns(gate_first=True)
    headers = {"Idempotency-Key": "same-key"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            first = asyncio.create_task(cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers))
            await turns.started.wait()
            duplicate = asyncio.create_task(
                cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers))
            await asyncio.sleep(0.1)
            assert len(turns.calls) == 1, "a duplicate key must never start a second turn"
            assert not duplicate.done(), "without the opt-in the duplicate waits for the result"

            turns.release.set()
            first_response, duplicate_response = await asyncio.gather(first, duplicate)
            first_body = await first_response.json()
            duplicate_body = await duplicate_response.json()

    assert first_response.status == duplicate_response.status == 200
    assert duplicate_body == first_body
    assert duplicate_response.headers["Idempotency-Replayed"] == "true"
    assert len(turns.calls) == 1


@pytest.mark.asyncio
async def test_same_key_with_a_different_body_is_not_a_retry(adapter):
    """A keyed retry replays; the same key with a different payload is a new request.

    That is the endpoints' long-standing contract (under session authority the admission makes
    its own conflict call), and it is why the ledger stores the latest payload for replay.
    """
    turns = _Turns()
    other = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "a different question entirely"}]}
    headers = {"Idempotency-Key": "k"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            first = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            second = await cli.post("/v1/chat/completions", json=other, headers=headers)
            again = await cli.post("/v1/chat/completions", json=other, headers=headers)
            first_body = await first.json()
            second_body = await second.json()
            again_body = await again.json()

    assert first.status == second.status == again.status == 200
    assert first_body["choices"][0]["message"]["content"] == "hello there"
    assert second_body["choices"][0]["message"]["content"] == "hello there"
    assert again_body == second_body, "the latest payload's retries replay it"
    assert len(turns.calls) == 2, "one turn per distinct payload, never per repeat"


# ---------------------------------------------------------------------------
# 202 + queue position + Retry-After instead of hanging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_queued_request_gets_202_with_position_and_retry_after(adapter, monkeypatch):
    _threshold(adapter, monkeypatch, 1)
    turns = _Turns(gate_first=True)
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            first = asyncio.create_task(cli.post(
                "/v1/chat/completions", json=_CHAT_BODY, headers={"Idempotency-Key": "busy-1"}))
            await turns.started.wait()
            queued = await cli.post(
                "/v1/chat/completions", json=_CHAT_BODY, headers={"Idempotency-Key": "busy-2"})
            queued_body = await queued.json()

            assert queued.status == 202
            assert queued.headers["Retry-After"] == "15"
            assert queued_body["object"] == "hermes.job"
            assert queued_body["job_id"].startswith("job_")
            assert queued_body["queue_position"] == 1, "one turn is ahead of it"
            assert queued_body["queue_depth"] == 2
            assert queued_body["status"] in {"queued", "running"}

            turns.release.set()
            first_response = await first

    assert first_response.status == 200
    # The accepted job ran exactly once, in the background; polling it returns its own turn.
    assert len(turns.calls) == 2


@pytest.mark.asyncio
async def test_prefer_respond_async_returns_202_then_the_result(adapter):
    turns = _Turns()
    headers = {"Idempotency-Key": "async-1", "Prefer": "respond-async"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            accepted = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            assert accepted.status == 202
            accepted_body = await accepted.json()
            assert accepted_body["queue_position"] == 0
            assert accepted.headers["X-Hermes-Job-Id"] == accepted_body["job_id"]

            poll = None
            for _ in range(100):
                poll = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
                if poll.status == 200:
                    break
                assert poll.status == 202
                await asyncio.sleep(0.02)
            body = await poll.json()

    assert poll.status == 200
    assert body["choices"][0]["message"]["content"] == "hello there"
    assert len(turns.calls) == 1


@pytest.mark.asyncio
async def test_prefer_respond_async_without_a_key_is_refused(adapter):
    turns = _Turns()
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY,
                                  headers={"Prefer": "respond-async"})
            body = await resp.json()

    assert resp.status == 400
    assert body["error"]["code"] == "idempotency_key_required"
    assert len(turns.calls) == 0


@pytest.mark.asyncio
async def test_responses_endpoint_replays_a_keyed_job(adapter):
    turns = _Turns()
    headers = {"Idempotency-Key": "resp-1"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            first = await cli.post("/v1/responses", json=_RESPONSES_BODY, headers=headers)
            original = await first.json()
            second = await cli.post("/v1/responses", json=_RESPONSES_BODY, headers=headers)
            replayed = await second.json()

    assert first.status == second.status == 200
    assert replayed == original
    assert second.headers["Idempotency-Replayed"] == "true"
    assert len(turns.calls) == 1


# ---------------------------------------------------------------------------
# Restart: unknown/expired, never a silent re-run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_after_restart_returns_expired_not_a_rerun(adapter):
    turns = _Turns()
    headers = {"Idempotency-Key": "crashed", "Prefer": "respond-async"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            accepted = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            job_id = (await accepted.json())["job_id"]
            done = None
            for _ in range(100):
                done = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
                if done.status == 200:
                    break
                await asyncio.sleep(0.02)
            assert done is not None and done.status == 200 and len(turns.calls) == 1

            # What the next process reads: the row was still running when its owner died.
            import sqlite3
            db_path = adapter._run_idempotency_store._db_path
            with sqlite3.connect(db_path) as db:
                db.execute(
                    "UPDATE run_idempotency SET owner_pid=?, owner_started=0, status_json=? "
                    "WHERE run_id=?",
                    (2 ** 22 + 7,
                     json.dumps({"status": "running", "job_id": job_id, "session_id": ""}),
                     job_id))
                db.commit()

            resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            body = await resp.json()

    assert resp.status == 410
    assert body["error"]["code"] == "job_expired"
    assert body["error"]["job_id"] == job_id
    assert len(turns.calls) == 1, "a key left unsettled by a restart must never re-run the turn"


@pytest.mark.asyncio
async def test_a_queued_job_whose_owner_died_is_safely_reclaimed(adapter):
    """A row a dead process left *queued* never started the turn, so the retry runs it once."""
    turns = _Turns()
    headers = {"Idempotency-Key": "never-started", "Prefer": "respond-async"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=turns):
            accepted = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            job_id = (await accepted.json())["job_id"]
            done = None
            for _ in range(100):
                done = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
                if done.status == 200:
                    break
                await asyncio.sleep(0.02)
            assert done is not None and done.status == 200 and len(turns.calls) == 1

            import sqlite3
            with sqlite3.connect(adapter._run_idempotency_store._db_path) as db:
                db.execute(
                    "UPDATE run_idempotency SET owner_pid=?, owner_started=0, status_json=? "
                    "WHERE run_id=?",
                    (2 ** 22 + 7,
                     json.dumps({"status": "queued", "job_id": job_id, "session_id": ""}),
                     job_id))
                db.commit()

            resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
            assert resp.status == 202, "the retry opted into async, so it is accepted again"
            for _ in range(100):
                resp = await cli.post("/v1/chat/completions", json=_CHAT_BODY, headers=headers)
                if resp.status == 200:
                    break
                await asyncio.sleep(0.02)
            body = await resp.json()

    assert resp.status == 200
    assert body["choices"][0]["message"]["content"] == "hello there"
    assert len(turns.calls) == 2, "the reclaimed key runs the turn it never started"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_default_config_declares_the_queue_keys():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    api_server = DEFAULT_CONFIG["gateway"]["api_server"]
    assert api_server["queue_async_threshold"] == 0, "default must be transparent (never 202)"
    assert isinstance(api_server["queue_retry_after_seconds"], int)
    assert 1 <= api_server["queue_retry_after_seconds"] <= 300
