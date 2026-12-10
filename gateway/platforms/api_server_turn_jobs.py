"""Durable accepted-work ledger for the synchronous OpenAI-compatible endpoints.

``POST /v1/chat/completions`` and ``POST /v1/responses`` hold the connection for the whole
turn. Under session authority that turn waits in the session's admission FIFO, so a caller
that sends a second and third request behind a long first one has no way to see where it
stands, and a caller whose HTTP client times out learns nothing about the outcome.

This module gives a keyed (``Idempotency-Key``) non-streaming request three things, on top of
the engine that already exists in :mod:`gateway.platforms.api_server_run_idempotency`:

* **One turn per key.**  The key is reserved in the same ``runs_idempotency.db`` row space as
  ``POST /v1/runs`` (namespaced per route), so a duplicate never starts a second turn: it
  replays the stored HTTP response, or reports the in-progress state.
* **A visible queue.**  A request queued behind another turn on the same session can answer
  ``202 Accepted`` with a job id, the number of turns ahead of it and a ``Retry-After``,
  instead of holding the socket. The caller polls by re-sending the same request with the same
  ``Idempotency-Key``.
* **A restart-safe outcome.**  A row left ``queued``/``running`` by a process that died is
  never re-run: the retry gets ``410 job_expired`` ("unknown outcome"), while a settled row
  replays its stored response for the store's retention window.

Nothing here engages without an ``Idempotency-Key`` and a body builder, so an ordinary single
call keeps its exact response shape, status codes and latency.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
import uuid
from typing import Any, Optional

try:
    from aiohttp import web
except ImportError:  # pragma: no cover - mirrors api_server's optional import
    web = None  # type: ignore[assignment]

from gateway.platforms.api_server_run_idempotency import TERMINAL_STATUSES

logger = logging.getLogger("gateway.platforms.api_server")

JOB_ID_PREFIX = "job_"
#: Turns that may already be ahead of a request before it is answered 202 instead of waiting.
DEFAULT_ASYNC_THRESHOLD = 0
#: ``Retry-After`` hint on a 202 (seconds).
DEFAULT_RETRY_AFTER_SECONDS = 15
_RETRY_AFTER_MAX_SECONDS = 300
#: ``Prefer`` tokens that ask for an immediate 202 rather than a held connection.
_ASYNC_PREFERENCE_TOKENS = frozenset({"respond-async"})
_ASYNC_HEADER_VALUES = frozenset({"1", "true", "yes", "on"})
#: Headers of a stored response that are safe to replay verbatim (CORS/hop-by-hop are re-added
#: per connection by the middleware and must never be replayed from storage).
_REPLAYED_HEADER_PREFIX = "x-hermes-"
_EXPIRED_ERROR = (
    "This Idempotency-Key belonged to a request whose gateway restarted before it settled. "
    "Its outcome is unknown; resubmit with a new Idempotency-Key.")

#: Headers that choose *which conversation* a request targets; they are part of a job's identity.
_TARGET_HEADERS = ("X-Hermes-Session-Id", "X-Hermes-Session-Key")
_STATE_LOCK = threading.Lock()


def fingerprint(body: dict[str, Any], keys: list[str]) -> str:
    """Payload identity of one job (the endpoint's fingerprint keys)."""
    from gateway.platforms.api_server import _make_request_fingerprint
    return _make_request_fingerprint(body, keys=keys)


def target(request) -> str:
    """Digest of the headers that choose *which conversation* a request targets (``""`` if none).

    Two sessions reusing one client key are separate jobs: the key is spent per conversation,
    exactly as the authority's admission binds it, so neither replays the other's completion.
    """
    raw = "\0".join(_header(request, name).strip() for name in _TARGET_HEADERS)
    if not raw.strip("\0"):
        return ""
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def job_key(route: str, idempotency_key: str, target_digest: str = "") -> str:
    """Store key of one endpoint's idempotent job: never collides with a ``/v1/runs`` key."""
    if target_digest:
        return f"job:{route}:{target_digest}:{idempotency_key}"
    return f"job:{route}:{idempotency_key}"


def _state(adapter) -> dict[str, Any]:
    """Per-adapter queue registry (lazily created; bare ``__new__`` fixtures still work)."""
    state = getattr(adapter, "_turn_job_state", None)
    if state is not None:
        return state
    with _STATE_LOCK:
        state = getattr(adapter, "_turn_job_state", None)
        if state is None:
            state = {"lock": threading.Lock(), "sessions": {}, "waiters": {}}
            adapter._turn_job_state = state
    return state


def _store(adapter):
    return getattr(adapter, "_run_idempotency_store", None)


# ---------------------------------------------------------------------------
# In-process queue view
# ---------------------------------------------------------------------------


def register(adapter, session_id: Optional[str], job_id: str) -> tuple[int, int]:
    """Append *job_id* to its session's queue -> ``(turns_ahead, depth)``; idempotent."""
    state = _state(adapter)
    with state["lock"]:
        queue = state["sessions"].setdefault(session_id or "", [])
        if job_id in queue:
            return queue.index(job_id), len(queue)
        queue.append(job_id)
        return len(queue) - 1, len(queue)


def unregister(adapter, session_id: Optional[str], job_id: str) -> None:
    state = _state(adapter)
    with state["lock"]:
        queue = state["sessions"].get(session_id or "")
        if not queue:
            return
        if job_id in queue:
            queue.remove(job_id)
        if not queue:
            state["sessions"].pop(session_id or "", None)


def queue_snapshot(adapter, session_id: Optional[str], job_id: str) -> tuple[Optional[int], int]:
    """``(turns_ahead in this process, depth)``; ``(None, depth)`` when the job is not queued here."""
    state = _state(adapter)
    with state["lock"]:
        queue = list(state["sessions"].get(session_id or "") or ())
    return (queue.index(job_id) if job_id in queue else None), len(queue)


class JobAborted(Exception):
    """The in-process owner of a job ended without an answer (cancelled or crashed)."""


def attach_waiter(adapter, job_id: str) -> asyncio.Future:
    """The future a same-process duplicate awaits; the owner resolves it when its turn ends."""
    state = _state(adapter)
    with state["lock"]:
        waiter = state["waiters"].get(job_id)
        if waiter is None or waiter.done():
            waiter = asyncio.get_running_loop().create_future()
            state["waiters"][job_id] = waiter
        return waiter


def resolve_waiter(adapter, job_id: str, error: Optional[BaseException] = None) -> None:
    state = _state(adapter)
    with state["lock"]:
        waiter = state["waiters"].pop(job_id, None)
    if waiter is None or waiter.done():
        return
    if error is None:
        waiter.set_result(True)
    else:
        waiter.set_exception(error)
        # Mark it retrieved: a future nobody awaits must not log "exception was never retrieved".
        waiter.exception()


def waiter_if_any(adapter, job_id: str):
    state = _state(adapter)
    with state["lock"]:
        waiter = state["waiters"].get(job_id)
    return waiter if waiter is not None and not waiter.done() else None


async def wait_for_owner(adapter, job_id: str) -> None:
    """Await the in-process owner of *job_id*; ``JobAborted`` when it ended without an answer."""
    waiter = waiter_if_any(adapter, job_id)
    if waiter is None:
        raise JobAborted(job_id)
    try:
        await asyncio.shield(waiter)
    except asyncio.CancelledError:
        if not waiter.cancelled():
            raise  # the CALLER was cancelled (client disconnect), not the owner
        raise JobAborted(job_id) from None


# ---------------------------------------------------------------------------
# Request intent
# ---------------------------------------------------------------------------


def _header(request, name: str) -> str:
    try:
        return str((request.headers or {}).get(name, "") or "")
    except Exception:
        return ""


def wants_async(request) -> bool:
    """``Prefer: respond-async`` (or ``X-Hermes-Queue-Async: 1``) asks for an immediate 202."""
    tokens = {token.strip().lower() for token in _header(request, "Prefer").split(",")}
    if tokens & _ASYNC_PREFERENCE_TOKENS:
        return True
    return _header(request, "X-Hermes-Queue-Async").strip().lower() in _ASYNC_HEADER_VALUES


def async_threshold(adapter) -> int:
    """``gateway.api_server.queue_async_threshold``; 0 (the default) disables automatic 202s."""
    try:
        return max(0, int(adapter._resolve_api_server_int(
            "queue_async_threshold", default=DEFAULT_ASYNC_THRESHOLD)))
    except Exception:
        return DEFAULT_ASYNC_THRESHOLD


def retry_after_seconds(adapter) -> int:
    try:
        value = int(adapter._resolve_api_server_int(
            "queue_retry_after_seconds", default=DEFAULT_RETRY_AFTER_SECONDS))
    except Exception:
        value = DEFAULT_RETRY_AFTER_SECONDS
    return min(_RETRY_AFTER_MAX_SECONDS, max(1, value))


def async_requested(adapter, request, *, turns_ahead: int) -> bool:
    """The caller opted in, or the configured threshold says this request would wait."""
    if wants_async(request):
        return True
    threshold = async_threshold(adapter)
    return threshold > 0 and turns_ahead >= threshold


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


def _owner_alive(record: dict[str, Any]) -> bool:
    from gateway.platforms.api_server_runs import _owner_alive as alive
    return alive(int(record.get("owner_pid") or 0), int(record.get("owner_started") or 0))


def begin(adapter, *, scope: str, route: str, idempotency_key: str, fingerprint: str,
          session_id: Optional[str], target_digest: str = "",
          _reclaim: bool = False) -> tuple[str, str, dict[str, Any], int, int]:
    """Reserve one job -> ``(outcome, job_id, stored_status, turns_ahead, depth)``.

    ``outcome`` is ``created`` (this request owns the turn), ``reused`` (a row already exists:
    replay it, report it in progress, or wait for it), ``conflict`` (same key, other payload)
    or ``expired`` (a dead owner left a started row unsettled; never re-run it).  ``disabled``
    when the adapter has no idempotency store (a bare test double).

    A row a dead owner left ``queued`` never started a turn, so it is reclaimed: the retry owns
    the work (only a ``running`` row is an unknown outcome).
    """
    store = _store(adapter)
    if store is None:
        return "disabled", "", {}, 0, 0
    job_id = JOB_ID_PREFIX + uuid.uuid4().hex
    turns_ahead, depth = register(adapter, session_id, job_id)
    status = {
        "status": "queued", "job_id": job_id, "route": route, "session_id": session_id or "",
        "queue_position": turns_ahead, "queue_depth": depth, "created_at": time.time(),
    }
    try:
        outcome, record = store.reserve(
            scope, job_key(route, idempotency_key, target_digest), fingerprint, job_id, status,
            owner_pid=getattr(adapter, "_run_owner_pid", 0),
            owner_started=getattr(adapter, "_run_owner_started", 0))
    except BaseException:
        # The reservation never landed: the provisional queue slot must not leak.
        unregister(adapter, session_id, job_id)
        raise
    if outcome == "created":
        return "created", job_id, status, turns_ahead, depth
    # This request admitted nothing: the provisional id must not keep its queue slot.
    unregister(adapter, session_id, job_id)
    if outcome == "conflict":
        return "conflict", job_id, {}, 0, 0
    stored = dict(record.get("status") or {})
    stored["job_id"] = stored.get("job_id") or str(record.get("run_id") or job_id)
    if stored.get("status") in TERMINAL_STATUSES:
        return "reused", stored["job_id"], stored, 0, 0
    if stored.get("expired"):
        return "expired", stored["job_id"], stored, 0, 0
    if not _owner_alive(record):
        if stored.get("status") == "queued" and not _reclaim:
            # Reserved but never started (mark_running flips it first thing): safe to reclaim.
            try:
                store.forget(scope, job_key(route, idempotency_key, target_digest))
            except Exception:
                logger.warning("[api_server] could not reclaim job %s", stored["job_id"], exc_info=True)
            return begin(adapter, scope=scope, route=route, idempotency_key=idempotency_key,
                         fingerprint=fingerprint, session_id=session_id,
                         target_digest=target_digest, _reclaim=True)
        stored.update(status="interrupted", expired=True, error=_EXPIRED_ERROR, updated_at=time.time())
        try:
            store.update_status(stored["job_id"], stored)
        except Exception:
            logger.warning("[api_server] could not mark job %s expired", stored["job_id"], exc_info=True)
        return "expired", stored["job_id"], stored, 0, 0
    return "reused", stored["job_id"], stored, int(stored.get("queue_position") or 0), 0


def turns_ahead(adapter, status: dict[str, Any], job_id: str) -> int:
    """Live turns ahead of *job_id* on its session (stored admission position as the fallback)."""
    ahead, _depth = queue_snapshot(adapter, status.get("session_id"), job_id)
    if ahead is not None:
        return ahead
    return max(0, int(status.get("queue_position") or 0))


def read(adapter, *, scope: str, route: str, idempotency_key: str,
         fingerprint: str, target_digest: str = "") -> Optional[dict[str, Any]]:
    """The current stored status for one key (``None`` when absent or held by another payload)."""
    store = _store(adapter)
    if store is None:
        return None
    outcome, record = store.lookup(scope, job_key(route, idempotency_key, target_digest), fingerprint)
    if outcome != "reused" or record is None:
        return None
    return dict(record.get("status") or {})


def forget(adapter, *, scope: str, route: str, idempotency_key: str,
           target_digest: str = "") -> None:
    """Release a key whose turn never ran (a refusal), so an exact retry may admit again."""
    store = _store(adapter)
    if store is None:
        return
    try:
        store.forget(scope, job_key(route, idempotency_key, target_digest))
    except Exception:
        logger.warning("[api_server] could not release job key for %s", route, exc_info=True)


def mark_running(adapter, job_id: str, status: dict[str, Any]) -> dict[str, Any]:
    status = {**status, "status": "running", "started_at": time.time(), "updated_at": time.time()}
    _write(adapter, job_id, status)
    return status


def mark_failed(adapter, job_id: str, status: dict[str, Any], *, outcome: str,
                error: str) -> dict[str, Any]:
    status = {**status, "status": outcome, "error": error, "updated_at": time.time()}
    _write(adapter, job_id, status)
    return status


def _write(adapter, job_id: str, status: dict[str, Any]) -> None:
    store = _store(adapter)
    if store is None:
        return
    try:
        store.update_status(job_id, status)
    except Exception:
        logger.warning("[api_server] could not persist job %s", job_id, exc_info=True)


def _replayed_headers(headers) -> dict[str, str]:
    try:
        items = (headers or {}).items()
    except Exception:
        return {}
    return {str(name): str(value) for name, value in items
            if str(name).lower().startswith(_REPLAYED_HEADER_PREFIX)}


def _stored_response(response) -> dict[str, Any]:
    body = getattr(response, "body", None)
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    return {
        "http_status": int(getattr(response, "status", 200) or 200),
        "headers": _replayed_headers(getattr(response, "headers", None)),
        "body": body if isinstance(body, str) else "",
    }


def record_response(adapter, job_id: str, status: dict[str, Any], response) -> dict[str, Any]:
    """Persist the exact HTTP response of a settled job (the async/background owner)."""
    stored = _stored_response(response)
    status = {**status, **stored,
              "status": "completed" if stored["http_status"] < 400 else "failed",
              "updated_at": time.time()}
    _write(adapter, job_id, status)
    return status


def record_http_response(adapter, request, route: str, response) -> None:
    """Persist the exact HTTP response by ``(scope, key)`` — the synchronous handler's job.

    A no-op without an ``Idempotency-Key`` (or without a store), so an ordinary call writes
    nothing at all.
    """
    key = _header(request, "Idempotency-Key").strip()
    store = _store(adapter)
    if not key or store is None:
        return
    try:
        scope = adapter._run_idempotency_scope(request)
        payload = _stored_response(response)
        payload["status"] = "completed" if payload["http_status"] < 400 else "failed"
        payload["updated_at"] = time.time()
        store.merge_status_for_key(scope, job_key(route, key, target(request)), payload)
    except Exception:
        logger.warning("[api_server] could not record the response for keyed %s", route, exc_info=True)


async def run_detached(adapter, *, job_id: str, scope: str, route: str, idempotency_key: str,
                       target_digest: str = "", status: dict[str, Any], compute, build_body,
                       log_label: str) -> None:
    """Background owner of an accepted-async turn: run it once, store its exact response."""
    from persistence import AuthorityRefusal
    state = _state(adapter)
    with state["lock"]:
        waiter = state["waiters"].get(job_id)
        if waiter is None or waiter.done():
            waiter = asyncio.get_running_loop().create_future()
            state["waiters"][job_id] = waiter
    settled = False
    try:
        mark_running(adapter, job_id, status)
        result, usage = await compute()
        response = await build_body(result, usage)
        record_response(adapter, job_id, status, response)
        settled = True
    except asyncio.CancelledError:
        # Shutdown/teardown cancelled the detached worker: the turn may have run part-way, so
        # the key stays spent and a poll replays this answer rather than starting a second turn.
        record_response(adapter, job_id, status, _failure_response(
            "The accepted turn was cancelled before it settled; resubmit with a new Idempotency-Key.",
            "job_cancelled"))
        raise
    except AuthorityRefusal as exc:
        # A refused admission owns no turn: release the key so an exact retry may try again.
        forget(adapter, scope=scope, route=route, idempotency_key=idempotency_key,
               target_digest=target_digest)
        settled = True
    except Exception as exc:
        logger.exception("[api_server] detached %s job %s failed", log_label, job_id)
        record_response(adapter, job_id, status, _failure_response(
            "The accepted turn failed; resubmit with a new Idempotency-Key.", "agent_error", 500))
    finally:
        unregister(adapter, status.get("session_id"), job_id)
        resolve_waiter(adapter, job_id, None if settled else JobAborted(job_id))


# ---------------------------------------------------------------------------
# HTTP shapes
# ---------------------------------------------------------------------------


def accepted_response(adapter, job_id: str, status: dict[str, Any], *, replayed: bool) -> "web.Response":
    """``202 Accepted``: job id, turns ahead, depth and ``Retry-After``; poll with the same key."""
    turns_ahead, depth = queue_snapshot(adapter, status.get("session_id"), job_id)
    if turns_ahead is None:
        turns_ahead = int(status.get("queue_position") or 0)
    retry_after = retry_after_seconds(adapter)
    body = {
        "object": "hermes.job",
        "job_id": job_id,
        "status": status.get("status") or "queued",
        # Turns ahead of this one on its session (0 = it is the one running now).
        "queue_position": max(0, int(turns_ahead)),
        "queue_depth": max(1, int(depth or 0)),
        "retry_after": retry_after,
        "poll": {"method": "POST", "same_idempotency_key": True},
        "idempotency_replayed": bool(replayed),
    }
    headers = {"Retry-After": str(retry_after), "X-Hermes-Job-Id": job_id}
    if replayed:
        headers["Idempotency-Replayed"] = "true"
    return web.json_response(body, status=202, headers=headers)


def _failure_response(message: str, code: str, status: int = 503):
    """A settled-failure body for a detached job, so its polls replay the failure, not 409."""
    return web.json_response(
        {"error": {"message": message, "type": "server_error", "param": None, "code": code}},
        status=status)


def replay_response(status: dict[str, Any]) -> "web.Response":
    """The stored HTTP response of a settled job, unchanged except the replay marker."""
    headers = dict(status.get("headers") or {})
    headers["Idempotency-Replayed"] = "true"
    return web.Response(
        body=str(status.get("body") or "").encode("utf-8"),
        status=int(status.get("http_status") or 200),
        headers=headers, content_type="application/json")


def expired_response(_openai_error, job_id: str, status: dict[str, Any]) -> "web.Response":
    """``410 Gone``: a dead owner left the outcome unknown, so the turn is never re-run."""
    body = _openai_error(status.get("error") or _EXPIRED_ERROR, err_type="server_error", code="job_expired")
    body["error"]["job_id"] = job_id
    return web.json_response(body, status=410, headers={"X-Hermes-Job-Id": job_id})
