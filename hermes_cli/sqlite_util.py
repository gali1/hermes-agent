"""Shared SQLite primitives for the small per-profile / board stores.

``open_db`` is the one connect + PRAGMA stack; ``transaction`` is the one commit-and-ALWAYS-close
shape. Every hand-rolled ``_connect``/``_transaction`` pair used to re-carry the #69567 fix (a
``with conn:`` only commits — it never closes, so each call leaked a connection and its WAL/SHM fds
until GC, exhausting ``RLIMIT_NOFILE`` on long-running gateways) and at least one copy missed it.

Schema DDL now runs at most once per (file, initializer, process). Phase 10 of the
execution-integrity directive: the cron ledgers pass ``initialize=`` on EVERY transaction, so
``CREATE TABLE IF NOT EXISTS`` plus a stack of ``ALTER TABLE`` statements were re-executed — and
re-failed with ``duplicate column name`` — on every cron fire, i.e. a write-lock acquisition per
transaction just to learn nothing had changed. ``open_db`` resolves a bookmark with a plain READ
before the initializer is allowed to run, so the common path takes no write lock and no DDL at all.
See :func:`_initialize_at_most_once` for the bookmark's shape and why it is invalidated when the
initializer's own source changes.

Two kinds of ``initialize`` callable, because they have genuinely different contracts:

* a **schema step** — a module-level function of the connection only
  (``cron.executions._initialize_schema``). Its identity is stable across processes, so it is
  bookmarked once per file and skipped afterwards.
* a **per-open gate** — a closure, lambda or ``functools.partial`` that captures call-site state
  and decides on EVERY connection whether a transition is still needed
  (``gateway.hosted_rooms_common.connect``'s ``ready(conn)`` check,
  ``gateway.hosted_room_driver``'s migrate-or-create lambda). A ``(module, qualname)`` bookmark
  cannot represent captured state, so these keep running on every open; pass
  ``initialize_once=True`` at the call site once it is known to be skip-safe.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import logging
import sqlite3
import threading
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional

logger = logging.getLogger(__name__)

# Durable "this exact initializer already ran against this file" bookmark.
#
# A row in ``hermes_schema_meta`` rather than ``PRAGMA user_version``: these files carry more than
# one initializer (``cron/executions.db`` is initialized by both ``cron.executions`` and
# ``cron.incidents``), and ``user_version`` is one global integer per file that other consumers of
# a SQLite file may already own. One row per initializer is per-file, per-initializer, and needs
# no cross-process coordination: whoever wins the race writes the row, the loser finds it.
_SCHEMA_META_TABLE = "hermes_schema_meta"
_SCHEMA_META_DDL = (
    f"CREATE TABLE IF NOT EXISTS {_SCHEMA_META_TABLE} ("
    " initializer TEXT PRIMARY KEY,"
    " fingerprint TEXT NOT NULL,"
    " applied_at TEXT NOT NULL)"
)
# Part of every fingerprint: bump it if the bookmark's own shape ever changes so stale rows stop
# matching and each initializer re-applies once.
_BOOKMARK_VERSION = "1"

_initializer_locks: Dict[str, threading.Lock] = {}
_initializer_locks_guard = threading.Lock()
_initializer_threads = threading.local()
# Function object → source digest. Weak keys so a test-local initializer is collected with its test.
_fingerprint_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _initializer_key(initialize: Callable[[sqlite3.Connection], None]) -> str:
    """Stable bookmark key for ``initialize``: ``<module>.<qualname>``.

    Must match across PROCESSES (a restarted cron scheduler is a new process opening the same
    file), so it is the qualified name, never ``id()``.
    """
    module = getattr(initialize, "__module__", None) or "?"
    name = getattr(initialize, "__qualname__", None) or getattr(initialize, "__name__", None)
    if not isinstance(name, str) or not name:
        name = type(initialize).__name__
    return f"{module}.{name}"


def _is_schema_step(initialize: Callable[[sqlite3.Connection], None]) -> bool:
    """True for a module-level callable; False for a closure/lambda/partial.

    Only a module-level function is a pure function of the connection, i.e. the thing a
    ``(module, qualname)`` bookmark can honestly describe. A nested ``def``, a lambda or a
    ``functools.partial`` closes over per-call state (a ``ready`` probe, a resolved path, a
    migrate-or-create choice), so its behaviour on THIS connection is not implied by having run
    once — those keep their run-on-every-open contract unless the caller opts in explicitly.
    """
    qualname = getattr(initialize, "__qualname__", None)
    if not isinstance(qualname, str) or not qualname:
        return False
    return "<locals>" not in qualname and "<lambda>" not in qualname


def _initializer_fingerprint(initialize: Callable[[sqlite3.Connection], None]) -> Optional[str]:
    """SHA-256 of the initializer's own source, or ``None`` when it cannot be introspected.

    This is what keeps the bookmark honest across upgrades. The bookmark claims "this exact DDL
    already ran against this file"; adding a column (``add_column_if_missing``) or changing a
    ``CREATE TABLE`` changes the source, so the hash changes, the bookmark stops matching and the
    idempotent migration re-applies exactly once. A callable we cannot read (a C function, a
    ``exec``'d lambda) returns ``None`` and keeps the historical run-on-every-open behaviour: an
    unprovable bookmark would silence real migrations, which is worse than redundant DDL.
    """
    try:
        return _fingerprint_cache[initialize]
    except (KeyError, TypeError):
        pass
    try:
        source = inspect.getsource(initialize)
    except Exception:  # OSError/SyntaxError/TypeError: an unreadable callable is not a bookmark
        logger.debug("cannot introspect initializer %s; running it on every open", initialize)
        return None
    digest = hashlib.sha256(
        f"hermes_schema_meta/{_BOOKMARK_VERSION}\x00{source}".encode("utf-8", "replace")
    ).hexdigest()
    try:
        _fingerprint_cache[initialize] = digest
    except TypeError:
        pass
    return digest


def _bookmark(conn: sqlite3.Connection, key: str) -> Optional[str]:
    """Stored fingerprint for ``key``; ``None`` when there is no bookmark (or it is unreadable).

    A READ: no write lock, no DDL, no ``BEGIN IMMEDIATE``. A missing table and a locked/absent
    schema both read as "not initialized", so the caller runs the initializer exactly as the old
    always-run path did (and an initializer that is genuinely broken still raises to the caller).
    """
    try:
        row = conn.execute(
            f"SELECT fingerprint FROM {_SCHEMA_META_TABLE} WHERE initializer = ?", (key,)
        ).fetchone()
    except sqlite3.Error:
        logger.debug("no readable schema bookmark for %s", key, exc_info=True)
        return None
    return None if row is None else str(row[0])


def _record_bookmark(conn: sqlite3.Connection, key: str, fingerprint: str) -> None:
    """Persist "``key`` with this fingerprint already ran" in its own committed statement."""
    if conn.in_transaction:
        # The initializer left an open transaction (or started one): never commit somebody
        # else's in-flight work to stamp a bookmark that could then roll back with it. The
        # next open simply re-runs the idempotent DDL.
        logger.debug("initializer %s left an open transaction; schema bookmark not recorded", key)
        return
    try:
        conn.execute(_SCHEMA_META_DDL)
        conn.execute(
            f"INSERT OR REPLACE INTO {_SCHEMA_META_TABLE}"
            "(initializer, fingerprint, applied_at) VALUES (?, ?, ?)",
            (key, fingerprint, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        conn.commit()
    except sqlite3.Error:
        with contextlib.suppress(sqlite3.Error):
            conn.rollback()
        logger.debug("could not record the schema bookmark for %s", key, exc_info=True)


def _initializer_lock(lock_key: str) -> threading.Lock:
    """Process-wide mutex for one (file, initializer) pair, so peers serialize instead of racing."""
    with _initializer_locks_guard:
        lock = _initializer_locks.get(lock_key)
        if lock is None:
            lock = _initializer_locks[lock_key] = threading.Lock()
        return lock


def _active_initializers() -> set:
    """Bookmark keys this THREAD is currently inside ``initialize`` for (re-entrancy guard)."""
    active = getattr(_initializer_threads, "active", None)
    if active is None:
        active = _initializer_threads.active = set()
    return active


def _initialize_at_most_once(
    conn: sqlite3.Connection,
    path: Path,
    initialize: Callable[[sqlite3.Connection], None],
    *,
    once: bool = True,
) -> None:
    """Run ``initialize`` at most once per (resolved path, initializer, process) when ``once``.

    1. Compute the initializer's identity (``<module>.<qualname>``) and source fingerprint.
    2. READ the bookmark for that identity — no write lock is taken for the check.
    3. Only on a miss (first open, or the initializer's DDL changed) take the process mutex,
       re-check, run the initializer, and place the bookmark.

    The re-check inside the mutex is what makes N concurrent openers of one file run the DDL
    once; the on-disk row is what makes the NEXT process skip it. Both are needed: the mutex is
    process memory, the row is the file.

    ``once=False`` (a per-open gate — see :func:`_is_schema_step`) keeps the historical
    run-on-every-open contract: the callable is consulted on the connection it was given.
    """
    if not once:
        initialize(conn)
        return
    key = _initializer_key(initialize)
    fingerprint = _initializer_fingerprint(initialize)
    if fingerprint is None:  # not introspectable: preserve the historical run-every-open contract
        initialize(conn)
        return
    if _bookmark(conn, key) == fingerprint:
        return
    if key in _active_initializers():
        # A re-entrant ``open_db(..., initialize=<same fn>)`` from inside the initializer itself:
        # the DDL is already in flight on this thread, so recursing would just deadlock.
        return
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        resolved = str(path)
    with _initializer_lock(f"{key}\x00{resolved}"):
        if _bookmark(conn, key) == fingerprint:
            return
        active = _active_initializers()
        active.add(key)
        try:
            initialize(conn)
        finally:
            active.discard(key)
        _record_bookmark(conn, key, fingerprint)


def run_schema_once(
    conn: sqlite3.Connection,
    version: int,
    initialize: Callable[[sqlite3.Connection], None],
) -> None:
    """Apply ``initialize`` at most once per FILE, gated by ``PRAGMA user_version``.

    The gate is the file's own version integer, so it survives process restarts with no bookmark
    table and no extra read of a side table: an up-to-date file answers in one ``PRAGMA`` read.

    The sequence is the one that makes concurrent openers safe against each other and against a
    peer process that won the race *between* our read and our write lock:

    1. read ``user_version``; ``>= version`` means the file is already at (or past) this step and
       nothing (no DDL, no write lock) happens;
    2. ``BEGIN IMMEDIATE`` — the earliest point at which this connection holds the write lock;
    3. re-read ``user_version`` under the lock. A peer that applied the step while we waited makes
       this true, and we roll back having applied nothing (the double-apply guard);
    4. ``initialize(conn)``, stamp ``PRAGMA user_version=version`` and ``COMMIT`` in ONE
       transaction, so a half-applied step can never be stamped as applied. Any exception rolls
       back both the DDL and the stamp and propagates.

    ``version`` is a LADDER position, not an initializer id: N means "every step up to N". Files
    with more than one initializer (``cron/executions.db`` is set up by both ``cron.executions``
    and ``cron.incidents``) must use increasing versions where the later initializer also creates
    everything the earlier one would — otherwise whichever runs first would silence the other.

    ``initialize`` must not commit or start its own transaction; it runs inside ours. A callable
    that does commit anyway cannot be rolled back by this function (its work is already durable),
    which is why that contract is stated rather than guessed at.
    """
    target = int(version)
    if target < 1:
        raise ValueError(f"schema version must be >= 1, got {version!r}")
    if conn.in_transaction:
        # The re-check-then-write window is only meaningful if we own the transaction boundary.
        raise ValueError("run_schema_once requires a connection outside any transaction")
    if _user_version(conn) >= target:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if _user_version(conn) >= target:
            conn.execute("ROLLBACK")
            return
        initialize(conn)
        conn.execute(f"PRAGMA user_version={target}")
        if conn.in_transaction:  # an initializer that committed ours leaves nothing to commit
            conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _user_version(conn: sqlite3.Connection) -> int:
    """``PRAGMA user_version`` as an int (0 for a fresh file)."""
    row = conn.execute("PRAGMA user_version").fetchone()
    try:
        return int(row[0]) if row is not None and row[0] is not None else 0
    except (TypeError, ValueError):
        return 0


def open_db(
    path: Path | str,
    *,
    db_label: str,
    busy_timeout_ms: int = 5000,
    wal: bool = True,
    foreign_keys: bool = False,
    synchronous_full: bool = False,
    row_factory=sqlite3.Row,
    check_same_thread: bool = True,
    wal_lock_retries: int = 1,
    initialize: Callable[[sqlite3.Connection], None] | None = None,
    initialize_once: Optional[bool] = None,
    schema_version: Optional[int] = None,
) -> sqlite3.Connection:
    """Open ``path`` (parent created), apply the PRAGMA set, run ``initialize``; closed if anything raises.

    ``initialize`` is a schema step (``CREATE TABLE IF NOT EXISTS`` / additive ``ALTER TABLE``) and
    runs at most once per (resolved path, initializer, process): see
    :func:`_initialize_at_most_once`. It must therefore be idempotent and safe to skip — which is
    what every caller already relies on, since concurrent processes always raced on it.

    ``initialize_once`` selects that treatment: ``None`` (default) applies it to a module-level
    initializer and leaves a closure/lambda/partial running on every open (see
    :func:`_is_schema_step`); ``True`` forces once-per-file; ``False`` forces run-on-every-open.

    ``busy_timeout_ms`` is the single busy knob: it is passed as ``connect(timeout=)`` AND set as the
    explicit PRAGMA so it is observable. ``wal=True`` goes through ``apply_wal_with_fallback`` — the
    only journal-mode setter that carries the WAL-reset-bug gate, the network-FS silent-refusal
    fallback and the never-live-downgrade invariant; a raw ``PRAGMA journal_mode=WAL`` bypasses all
    three. Only the transient ``database is locked`` from that pragma is retried (``wal_lock_retries``):
    a first opener initializing a shared DB can make it ignore the busy timeout, notably on Windows.

    ``schema_version`` switches ``initialize`` from the bookmark in :func:`_initialize_at_most_once`
    to :func:`run_schema_once`, i.e. a ``PRAGMA user_version`` ladder. Use it for a file this
    build owns end to end; leave it unset for a file whose ``user_version`` another consumer owns
    (see the module docstring on why the bookmark exists at all).
    """
    from sqlite_support import apply_wal_with_fallback

    if schema_version is not None and initialize is None:
        raise ValueError("schema_version requires an initialize callable")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Resolved at call time: fd-leak tests patch ``sqlite3.connect`` through the caller's module.
    conn = sqlite3.connect(path, timeout=busy_timeout_ms / 1000, check_same_thread=check_same_thread)
    try:
        conn.row_factory = row_factory
        conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        if wal:
            for attempt in range(wal_lock_retries):
                try:
                    apply_wal_with_fallback(conn, db_label=db_label)
                    break
                except sqlite3.OperationalError as exc:
                    if str(exc).lower() != "database is locked" or attempt + 1 == wal_lock_retries:
                        raise
                    time.sleep(0.01 * (2**attempt))
        if foreign_keys:
            conn.execute("PRAGMA foreign_keys=ON")
        if synchronous_full:
            conn.execute("PRAGMA synchronous=FULL")
        if initialize is not None:
            if schema_version is not None:
                run_schema_once(conn, schema_version, initialize)
            else:
                once = _is_schema_step(initialize) if initialize_once is None else bool(initialize_once)
                _initialize_at_most_once(conn, path, initialize, once=once)
    except BaseException:
        conn.close()
        raise
    return conn


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, and ALWAYS close ``conn`` (see the module docstring)."""
    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        with conn:
            yield conn
    finally:
        conn.close()


def add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> bool:
    """``ALTER TABLE <table> ADD COLUMN <ddl>``, idempotent across races: True when this call added
    it, False on the ``duplicate column name`` a concurrent migrator caused.

    ``column`` is the human-readable name for the call site; ``ddl`` carries the actual definition. See
    #21708.

    Still the migration primitive: it lives INSIDE an ``initialize`` callback, so the bookmark's
    source fingerprint changes whenever a call site adds a column and the additive migration
    re-applies (once) against an existing file.
    """
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
        return True
    except sqlite3.OperationalError as exc:
        if "duplicate column name" in str(exc).lower():
            return False
        raise


@contextlib.contextmanager
def write_txn(conn: sqlite3.Connection):
    """An IMMEDIATE write transaction on a long-lived connection (stays open). The explicit ROLLBACK is
    guarded so a SQLite auto-rollback (no transaction left under EIO / contention / corruption) cannot
    shadow the original error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        raise
    else:
        conn.execute("COMMIT")
