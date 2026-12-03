"""Replica sync for the optional libsql storage engine (F6).

``state.db`` stays a stock SQLite database. This module is only useful when the
optional libsql wheel is importable and ``storage.engine`` is ``libsql``: it opens
an *embedded replica* of a remote primary and refreshes it on a timer.

Three public entry points:

``open_replica(path, url, auth_token)``
    Open a libsql embedded replica at ``path`` synced from ``url``. Raises
    ``RuntimeError("libsql_unavailable")`` when the libsql wheel cannot be
    imported -- the normal case on Windows / CPython 3.14, where it does not
    build.

``SyncScheduler(conn, interval_s=30.0)``
    Daemon thread that calls ``conn.sync()`` every ``interval_s`` seconds under
    a lock shared with every other opener of the same replica file, so a
    checkpoint never lands in the middle of somebody else's write.
    ``status()`` reports ``{"synced_at", "age_s", "error"}``. On a plain
    ``sqlite3.Connection`` (no ``.sync()``) the scheduler starts no thread and
    records ``"engine_missing"`` instead of raising.

``sync_lock(conn_or_path)``
    The shared lock itself, for any other opener that needs to serialise on the
    same replica (a manual sync, a write burst, a backup).

The invariant that makes all of this safe: **one owner process per replica
file**, and nobody reads or opens that file while a sync is in flight. See
``docs/storage/MULTI_HOST.md``.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time

__all__ = [
    "ENGINE_MISSING",
    "SyncScheduler",
    "open_replica",
    "sync_lock",
]

logger = logging.getLogger("hermes_sync")

#: ``status()["error"]`` value when the connection has no ``.sync()`` at all
#: (a stdlib ``sqlite3.Connection``). Not an exception: the deployment is simply
#: running the stock engine.
ENGINE_MISSING = "engine_missing"

#: Candidate module names for the libsql Python binding, newest first.
_LIBSQL_MODULES = ("libsql", "libsql_experimental")

#: Cap on a recorded error string. A driver exception can carry a whole page of
#: HTTP body; ``status()`` is polled by health checks and must stay cheap.
_ERROR_MAX_CHARS = 500

#: Bounds for ``close()``'s join. A sync already in flight cannot be interrupted
#: (libsql has no cancellation), so close() waits a bounded time and returns.
_CLOSE_JOIN_MIN_S = 1.0
_CLOSE_JOIN_MAX_S = 10.0

# Per-replica shared locks, keyed by normalised replica path. Small and bounded:
# one entry per replica file this process has ever opened.
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _normalise(path: object) -> str:
    """Absolute, case-folded form of *path* so two spellings share one lock."""
    raw = os.fspath(path)  # type: ignore[arg-type]
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    return os.path.normcase(os.path.abspath(raw))


def _lock_key(target: object) -> str:
    """Resolve a connection (or path) to the key of its replica file.

    Connections expose different attributes depending on the driver; when none
    of them is a path we fall back to the object identity, which still
    serialises every scheduler wrapped around *that* connection.
    """
    if isinstance(target, (str, bytes, os.PathLike)):
        return _normalise(target)
    for attr in ("db_path", "database", "path", "_db_path"):
        value = getattr(target, attr, None)
        if isinstance(value, (str, bytes, os.PathLike)):
            return _normalise(value)
    return f"id:{id(target)}"


def sync_lock(target: object) -> threading.RLock:
    """Return the process-wide lock shared by every opener of *target*.

    *target* is a replica connection or its path. Reentrant, so a caller that
    already holds it (``sync_now()`` inside a write transaction) will not
    deadlock itself.
    """
    key = _lock_key(target)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.RLock()
        return lock


def _load_libsql():
    """Import the libsql binding, or return ``None`` when it is not installed."""
    for name in _LIBSQL_MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # ImportError, but also broken wheels (OSError)
            logger.debug("libsql module %r unavailable: %s", name, exc)
            continue
        if module is not None and callable(getattr(module, "connect", None)):
            return module
    return None


def open_replica(path, url, auth_token=None):
    """Open a libsql embedded replica of the primary at *url*.

    ``path`` is the local replica file (created if absent), ``url`` the primary's
    endpoint (``http://``, ``https://`` or ``libsql://``), ``auth_token`` the
    bearer token when the primary requires one.

    Raises ``RuntimeError("libsql_unavailable")`` when the wheel cannot be
    imported -- which is the case on this host, see
    ``docs/storage/README.md``. The returned connection is *not* synced yet and
    is not wrapped in a scheduler; compose the two explicitly:

    >>> conn = open_replica("path/to/replica.db", "http://127.0.0.1:8080")  # doctest: +SKIP
    >>> sched = SyncScheduler(conn, interval_s=30.0)                       # doctest: +SKIP
    """
    module = _load_libsql()
    if module is None:
        # Deliberately a bare, greppable token: callers branch on the string and
        # the runtime reports it verbatim to the user.
        raise RuntimeError("libsql_unavailable")

    local = os.fspath(path)
    if isinstance(local, bytes):
        local = os.fsdecode(local)

    kwargs = {"sync_url": url}
    if auth_token:
        kwargs["auth_token"] = auth_token
    try:
        return module.connect(database=local, **kwargs)
    except TypeError:
        # Older bindings take the path positionally and reject ``database=``.
        return module.connect(local, **kwargs)


class SyncScheduler:
    """Refresh a libsql replica on a timer, safely, in a daemon thread.

    Usage is one object per replica file, held for the life of the process::

        sched = SyncScheduler(conn, interval_s=30.0)
        sched.status()      # {"synced_at": 1764..., "age_s": 3.1, "error": None}
        sched.sync_now()    # force a sync, True on success
        sched.close()       # stop the thread; idempotent

    Behaviour worth knowing:

    * The first sync happens immediately in the worker thread, then every
      ``interval_s``. Construction never blocks on the network.
    * ``conn.sync()`` always runs under :func:`sync_lock` for the replica, so a
      second opener (another scheduler, a CLI, a backup) cannot checkpoint the
      same file concurrently -- it blocks until the lock is free.
    * Errors do not kill the loop and are never raised to the caller. The last
      one is recorded in ``status()["error"]`` as ``"Type: message"``.
    * ``status()`` never waits on an in-flight sync: it takes only the short
      state lock, so a hung sync shows up as a growing ``age_s``, not a hung
      health check.
    * A connection with no ``.sync()`` (stdlib ``sqlite3``) is not an error: the
      scheduler starts no thread and reports ``error == "engine_missing"``.
    """

    def __init__(self, replica_conn, interval_s=30.0):
        try:
            interval = float(interval_s)
        except (TypeError, ValueError):
            raise ValueError(f"interval_s must be a number, got {interval_s!r}") from None
        if not interval > 0:
            raise ValueError("interval_s must be > 0")

        self._conn = replica_conn
        self._interval_s = interval
        self._sync = getattr(replica_conn, "sync", None)
        self._io_lock = sync_lock(replica_conn)

        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._synced_at = None
        self._error = None

        self._thread = None
        if not callable(self._sync):
            # Stock sqlite3 connection, or a driver that exposes sync only on
            # the client object. Nothing to schedule; record why.
            self._error = ENGINE_MISSING
            logger.debug("sync scheduler disabled: connection has no .sync()")
            return

        self._thread = threading.Thread(
            target=self._run,
            name=f"hermes-sync-{_lock_key(replica_conn)}",
            daemon=True,
        )
        self._thread.start()

    # -- public surface ---------------------------------------------------

    def status(self) -> dict:
        """Return ``{"synced_at", "age_s", "error"}``.

        ``synced_at`` is the epoch seconds of the last *successful* sync (``None``
        before the first one), ``age_s`` the seconds elapsed since it (``None``
        when there is none), ``error`` the last failure or ``"engine_missing"``.
        Cheap and non-blocking.
        """
        with self._state_lock:
            synced_at = self._synced_at
            error = self._error
        age = None if synced_at is None else max(0.0, time.time() - synced_at)
        return {"synced_at": synced_at, "age_s": age, "error": error}

    def sync_now(self) -> bool:
        """Sync immediately on the calling thread. ``True`` on success.

        A failure is recorded in :meth:`status` and returns ``False``; it is never
        raised. On a connection without ``.sync()`` this is a no-op returning
        ``False`` with ``error == "engine_missing"``.
        """
        if not callable(self._sync):
            with self._state_lock:
                self._error = ENGINE_MISSING
            return False
        return self._sync_once()

    def close(self) -> None:
        """Stop the worker and wait (bounded) for a sync in flight. Idempotent."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return
        timeout = min(_CLOSE_JOIN_MAX_S, max(_CLOSE_JOIN_MIN_S, self._interval_s + 1.0))
        thread.join(timeout)
        if thread.is_alive():
            logger.warning(
                "sync thread did not stop within %.1fs; it will exit after the "
                "in-flight sync returns",
                timeout,
            )

    # -- internals --------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sync_once()
            if self._stop.wait(self._interval_s):
                break

    def _sync_once(self) -> bool:
        sync_fn = self._sync
        if not callable(sync_fn):
            with self._state_lock:
                self._error = ENGINE_MISSING
            return False

        try:
            with self._io_lock:
                sync_fn()
        except Exception as exc:  # noqa: BLE001 - a broken sync must not kill the loop
            error = f"{type(exc).__name__}: {exc}"[:_ERROR_MAX_CHARS]
            with self._state_lock:
                self._error = error
            logger.warning("replica sync failed: %s", error)
            return False

        now = time.time()
        with self._state_lock:
            self._synced_at = now
            self._error = None
        logger.debug("replica synced at %.3f", now)
        return True
