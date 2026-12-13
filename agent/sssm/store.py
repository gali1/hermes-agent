"""SSSM persistent store (SQLite).

Owns ``sssm.db``: normative DDL, ``PRAGMA user_version`` migrations, the
compare-and-swap commit protocol, immutable version history with a hash chain,
FTS5 index maintenance and a single writer thread.

Design rules that must not drift (spec 5.3 / 6.1):

* one connection guarded by an ``RLock`` (so a ``:memory:`` DB works too) and a
  single daemon writer thread; callers submit work and only block when they
  need the result (``commit_state``) or call :meth:`SSSMStore.drain`.
* ``commit_state`` runs ``BEGIN IMMEDIATE``, re-reads ``current_version`` and
  aborts with ``CommitResult(committed=False, conflict=True)`` when it does not
  match ``expected_version``.  Never a blind overwrite.
* each version row stores ``parent_hash`` = previous version's ``payload_hash``
  and ``payload_hash = payload_hash(canonical payload)``.
* a write is atomic: version row + task row + normalized entity rows commit
  together or not at all.
* ``PRAGMA user_version`` gates migrations.  A database newer than this build is
  opened read-only and reported as ``schema_too_new`` -- never downgrade-write.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
import uuid
import warnings
from concurrent.futures import Future
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import payload_codec

logger = logging.getLogger(__name__)

# The repository's shared SQLite plumbing owns the journal-mode policy: WAL with
# its DELETE fallbacks, the WAL-reset-bug gate and the never-live-downgrade
# invariant.  ssmm.db must open through it rather than issuing a raw
# ``PRAGMA journal_mode`` (D-10).  Local fallbacks keep the module importable in
# scaffold installs where the root-level helpers are not on ``sys.path``.
try:  # pragma: no cover - whichever import wins is environment-specific
    from sqlite_support import (
        add_column_if_missing as _shared_add_column_if_missing,
        open_db as _shared_open_db,
        secure_db_files as _shared_secure_db_files,
    )

    SQLITE_SUPPORT_BACKEND = "sqlite_support"
except Exception:  # ImportError, or the helper module not yet installed
    _shared_open_db = None  # type: ignore[assignment]
    _shared_secure_db_files = None  # type: ignore[assignment]
    _shared_add_column_if_missing = None  # type: ignore[assignment]
    SQLITE_SUPPORT_BACKEND = "agent.sssm.store.fallback"

try:  # pragma: no cover - whichever import wins is environment-specific
    from storage_errors import is_sqlite_lock_error as _shared_is_sqlite_lock_error

    LOCK_ERROR_BACKEND = "storage_errors"
except Exception:  # ImportError
    _shared_is_sqlite_lock_error = None  # type: ignore[assignment]
    LOCK_ERROR_BACKEND = "agent.sssm.store.fallback"

__all__ = [
    "HASH_BACKEND",
    "LOCK_ERROR_BACKEND",
    "MAX_STATE_BYTES",
    "SCHEMA_VERSION",
    "SQLITE_SUPPORT_BACKEND",
    "CommitResult",
    "CorruptionError",
    "ReadOnlyStoreError",
    "SSSMStore",
    "WriteQueue",
    "canonical_json",
    "is_lock_error",
    "normalize_newlines",
    "payload_hash",
]

#: ``PRAGMA user_version`` this build writes.  v1 built the normative schema;
#: v2 adds ``project_key`` / ``user_key`` to ``sssm_tasks`` (forward-only).
SCHEMA_VERSION = 2
MAX_STATE_BYTES = 262144

#: ``PRAGMA synchronous`` levels accepted for ssmm.db.  FULL is the default:
#: the hash chain is the point of this store, so a committed version must be on
#: the platter before the next one is computed.  NORMAL stays available for
#: callers that prefer WAL throughput.
SYNCHRONOUS_LEVELS: dict[str, int] = {"OFF": 0, "NORMAL": 1, "FULL": 2, "EXTRA": 3}
DEFAULT_SYNCHRONOUS = "FULL"


# ---------------------------------------------------------------------------
# canonical json / hashing (schema.py is the canonical source; a byte-identical
# local fallback keeps this module importable while schema.py lands)
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _normalize_newlines(value: Any) -> Any:
    """CRLF/lone-CR -> LF for every string, recursively (D-12)."""
    if isinstance(value, str):
        return value.replace("\r\n", "\n").replace("\r", "\n") if "\r" in value else value
    if isinstance(value, Mapping):
        return {key: _normalize_newlines(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_newlines(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_newlines(asdict(value))
    return value


normalize_newlines = _normalize_newlines


def _fallback_canonical_json(obj: Any) -> str:
    return json.dumps(
        _normalize_newlines(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def _fallback_payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_fallback_canonical_json(payload).encode("utf-8")).hexdigest()


try:  # pragma: no cover - exercised by whichever module exists first
    from .schema import canonical_json, payload_hash  # type: ignore

    HASH_BACKEND = "agent.sssm.schema"
except Exception:  # ImportError, or schema.py present but not yet complete
    canonical_json = _fallback_canonical_json  # type: ignore[assignment]
    payload_hash = _fallback_payload_hash  # type: ignore[assignment]
    HASH_BACKEND = "agent.sssm.store.fallback"
    warnings.warn(
        "agent.sssm.schema is unavailable; using the store-local canonical_json/"
        "payload_hash fallback (identical algorithm).",
        RuntimeWarning,
        stacklevel=2,
    )


# ---------------------------------------------------------------------------
# errors / helpers
# ---------------------------------------------------------------------------


def is_lock_error(exc: BaseException | str) -> bool:
    """SQLITE_BUSY / SQLITE_LOCKED, decided by result code where possible.

    Delegates to ``storage_errors.is_sqlite_lock_error`` so every store in the
    repository classifies contention the same way; the text fallback exists only
    for installs where that module is not importable (D-10).
    """
    if _shared_is_sqlite_lock_error is not None:
        return bool(_shared_is_sqlite_lock_error(exc))
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def _add_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> bool:
    """Idempotent ``ALTER TABLE ... ADD COLUMN`` (shared helper when available)."""
    if _shared_add_column_if_missing is not None:
        return bool(_shared_add_column_if_missing(conn, table, column, ddl))
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
        return True
    except sqlite3.OperationalError as exc:
        if "duplicate column name" in str(exc).lower():
            return False
        raise


class CorruptionError(RuntimeError):
    """A stored payload does not match its recorded hash."""

    def __init__(self, task_id: str, version: int, detail: str = "") -> None:
        self.task_id = task_id
        self.version = version
        super().__init__(f"corrupt state task={task_id} version={version} {detail}".strip())


class ReadOnlyStoreError(RuntimeError):
    """A write was attempted on a store opened read-only (schema_too_new)."""


class _Abort(Exception):
    """Roll an explicit transaction back and return an already-built result."""

    def __init__(self, result: CommitResult) -> None:
        self.result = result
        super().__init__(result.reason or "abort")


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, str):
        return 1 if value.strip().lower() in ("1", "true", "yes", "on") else 0
    return 1 if value else 0


def _json_list(value: Any, default: str = "[]") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    try:
        return canonical_json(list(value))
    except Exception:
        return default


def _fts_tokens(query: str) -> str:
    tokens = [t for t in re.split(r"[^\w]+", query or "", flags=re.UNICODE) if t]
    return " ".join(f'"{t}"' for t in tokens)


def _like_escape(needle: str) -> str:
    return (needle or "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _quote_uri_path(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    return "file://" + p


# ---------------------------------------------------------------------------
# results / write queue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommitResult:
    task_id: str
    version: int
    payload_hash: str
    committed: bool
    reason: str = ""
    conflict: bool = False

    @property
    def ok(self) -> bool:
        return self.committed

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "version": self.version,
            "payload_hash": self.payload_hash,
            "committed": self.committed,
            "reason": self.reason,
            "conflict": self.conflict,
        }

    def __bool__(self) -> bool:  # `if result:` reads naturally at call sites
        return self.committed


class WriteQueue:
    """Single daemon writer thread: serialises every SQLite write."""

    def __init__(self, name: str = "sssm-writer") -> None:
        self.name = name
        self._q: queue.Queue[Any] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._pending = 0
        self._cond = threading.Condition()
        self._closed = False
        self._last_error: BaseException | None = None

    @property
    def pending(self) -> int:
        with self._cond:
            return self._pending

    @property
    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> WriteQueue:
        with self._cond:
            if self._thread and self._thread.is_alive():
                return self
            self._closed = False
            self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:  # pragma: no cover - thread body
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                fn, fut = item
                if fut.set_running_or_notify_cancel():
                    try:
                        fut.set_result(fn())
                    except BaseException as exc:
                        self._last_error = exc
                        fut.set_exception(exc)
            finally:
                with self._cond:
                    self._pending -= 1
                    self._cond.notify_all()
                self._q.task_done()

    def submit(self, fn: Callable[[], Any]) -> Future:
        fut: Future = Future()
        with self._cond:
            if self._closed:
                raise RuntimeError("write queue is closed")
            if not self.alive:
                raise RuntimeError("write queue is not running")
            self._pending += 1
        self._q.put((fn, fut))
        return fut

    def drain(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True

    def stop(self, timeout: float = 5.0) -> None:
        thread = self._thread
        if thread is None:
            return
        with self._cond:
            self._closed = True
        self.drain(timeout)
        self._q.put(None)
        thread.join(timeout)
        if not thread.is_alive():
            self._thread = None


# ---------------------------------------------------------------------------
# normative DDL (spec section 6) -- every statement is IF NOT EXISTS
# ---------------------------------------------------------------------------

DDL_V1: tuple[str, ...] = (
    # ---- tasks -----------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_tasks (
        task_id            TEXT PRIMARY KEY,
        project            TEXT NOT NULL DEFAULT '',
        origin_session_id  TEXT NOT NULL DEFAULT '',
        title              TEXT NOT NULL DEFAULT '',
        objective_original TEXT NOT NULL,
        status             TEXT NOT NULL DEFAULT 'active',
        mode               TEXT NOT NULL DEFAULT '',
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL,
        current_version    INTEGER NOT NULL DEFAULT 0,
        checkpoint_version INTEGER NOT NULL DEFAULT 0,
        metadata           TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_tasks_project ON sssm_tasks(project, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_tasks_status  ON sssm_tasks(status, updated_at DESC)",
    # ---- immutable version history --------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_versions (
        task_id        TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        version        INTEGER NOT NULL,
        parent_hash    TEXT,
        payload        TEXT NOT NULL,
        payload_hash   TEXT NOT NULL,
        schema_version INTEGER NOT NULL,
        kind           TEXT NOT NULL,
        reason         TEXT NOT NULL DEFAULT '',
        actor          TEXT NOT NULL DEFAULT 'agent',
        quarantined    INTEGER NOT NULL DEFAULT 0,
        created_at     TEXT NOT NULL,
        PRIMARY KEY (task_id, version)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_versions_created ON sssm_versions(task_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_versions_hash    ON sssm_versions(task_id, payload_hash)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_versions_kind    ON sssm_versions(kind, created_at DESC)",
    # ---- requirements ----------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_requirements (
        id                 TEXT PRIMARY KEY,
        task_id            TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        kind               TEXT NOT NULL,
        text               TEXT NOT NULL,
        exact              INTEGER NOT NULL DEFAULT 1,
        pinned             INTEGER NOT NULL DEFAULT 1,
        status             TEXT NOT NULL DEFAULT 'active',
        source_evidence_id TEXT NOT NULL DEFAULT '',
        introduced_version INTEGER NOT NULL,
        retired_version    INTEGER,
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_req_task   ON sssm_requirements(task_id, kind, status)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_req_pinned ON sssm_requirements(task_id, pinned, status)",
    # ---- claims ----------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_claims (
        id                 TEXT PRIMARY KEY,
        task_id            TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        claim_type         TEXT NOT NULL,
        text               TEXT NOT NULL,
        confidence         REAL NOT NULL DEFAULT 0.5,
        status             TEXT NOT NULL DEFAULT 'open',
        pinned             INTEGER NOT NULL DEFAULT 0,
        contradicts        TEXT NOT NULL DEFAULT '[]',
        evidence_ids       TEXT NOT NULL DEFAULT '[]',
        introduced_version INTEGER NOT NULL,
        updated_version    INTEGER NOT NULL,
        superseded_by      TEXT,
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_claims_task   ON sssm_claims(task_id, claim_type, status)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_claims_pinned ON sssm_claims(task_id, pinned, status)",
    # ---- decisions -------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_decisions (
        id                 TEXT PRIMARY KEY,
        task_id            TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        text               TEXT NOT NULL,
        rationale          TEXT NOT NULL,
        alternatives       TEXT NOT NULL DEFAULT '[]',
        evidence_ids       TEXT NOT NULL DEFAULT '[]',
        status             TEXT NOT NULL DEFAULT 'active',
        introduced_version INTEGER NOT NULL,
        created_at         TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_decisions_task ON sssm_decisions(task_id, created_at DESC)",
    # ---- actions ---------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_actions (
        id                 TEXT PRIMARY KEY,
        task_id            TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        intent             TEXT NOT NULL,
        tool_name          TEXT NOT NULL DEFAULT '',
        args_digest        TEXT NOT NULL DEFAULT '',
        status             TEXT NOT NULL DEFAULT 'intended',
        exit_code          INTEGER,
        error              TEXT NOT NULL DEFAULT '',
        output_evidence_id TEXT NOT NULL DEFAULT '',
        intended_version   INTEGER NOT NULL,
        observed_version   INTEGER,
        started_at         TEXT NOT NULL DEFAULT '',
        ended_at           TEXT NOT NULL DEFAULT ''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_actions_task   ON sssm_actions(task_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_actions_time   ON sssm_actions(task_id, started_at DESC)",
    # ---- artifacts -------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_artifacts (
        id          TEXT PRIMARY KEY,
        task_id     TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        kind        TEXT NOT NULL,
        locator     TEXT NOT NULL,
        version     TEXT NOT NULL DEFAULT '',
        sha256      TEXT NOT NULL DEFAULT '',
        size_bytes  INTEGER NOT NULL DEFAULT 0,
        evidence_id TEXT NOT NULL DEFAULT '',
        created_at  TEXT NOT NULL
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_sssm_artifacts_uniq ON sssm_artifacts(task_id, locator, version)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_artifacts_kind ON sssm_artifacts(task_id, kind)",
    # ---- evidence --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_evidence (
        id             TEXT PRIMARY KEY,
        task_id        TEXT NOT NULL DEFAULT '',
        kind           TEXT NOT NULL,
        locator        TEXT NOT NULL,
        session_id     TEXT NOT NULL DEFAULT '',
        message_row_id INTEGER,
        tool_call_id   TEXT NOT NULL DEFAULT '',
        path           TEXT NOT NULL DEFAULT '',
        line_start     INTEGER,
        line_end       INTEGER,
        sha256         TEXT NOT NULL DEFAULT '',
        captured_at    TEXT NOT NULL,
        source_quality REAL NOT NULL DEFAULT 0.5,
        missing        INTEGER NOT NULL DEFAULT 0,
        resolver_hint  TEXT NOT NULL DEFAULT ''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_evidence_task    ON sssm_evidence(task_id, kind)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_evidence_session ON sssm_evidence(session_id, message_row_id)",
    "CREATE INDEX IF NOT EXISTS idx_sssm_evidence_tool    ON sssm_evidence(tool_call_id)",
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_sssm_evidence_uniq
        ON sssm_evidence(task_id, kind, locator, sha256)
    """,
    """
    CREATE TABLE IF NOT EXISTS sssm_evidence_text (
        evidence_id TEXT PRIMARY KEY REFERENCES sssm_evidence(id) ON DELETE CASCADE,
        text        TEXT NOT NULL
    )
    """,
    # ---- links -----------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_links (
        from_kind  TEXT NOT NULL,
        from_id    TEXT NOT NULL,
        to_kind    TEXT NOT NULL,
        to_id      TEXT NOT NULL,
        relation   TEXT NOT NULL DEFAULT 'supports',
        created_at TEXT NOT NULL,
        PRIMARY KEY (from_kind, from_id, to_kind, to_id, relation)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_links_to ON sssm_links(to_kind, to_id)",
    # ---- conflicts -------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_conflicts (
        id               TEXT PRIMARY KEY,
        task_id          TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE,
        claim_a_id       TEXT NOT NULL,
        claim_b_id       TEXT NOT NULL,
        description      TEXT NOT NULL,
        status           TEXT NOT NULL DEFAULT 'open',
        resolution       TEXT NOT NULL DEFAULT '',
        resolved_version INTEGER,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sssm_conflicts_task ON sssm_conflicts(task_id, status)",
    # ---- mode state ------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_mode_state (
        task_id            TEXT PRIMARY KEY,
        mode               TEXT NOT NULL DEFAULT 'adaptive',
        selected_mode      TEXT NOT NULL DEFAULT 'adaptive',
        escalations        INTEGER NOT NULL DEFAULT 0,
        clean_turns        INTEGER NOT NULL DEFAULT 0,
        retrieval_misses   INTEGER NOT NULL DEFAULT 0,
        pressure           REAL NOT NULL DEFAULT 0.0,
        last_compaction_at TEXT NOT NULL DEFAULT '',
        compactions        INTEGER NOT NULL DEFAULT 0,
        updated_at         TEXT NOT NULL
    )
    """,
    # ---- meta ------------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS sssm_meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    # ---- invariants ------------------------------------------------------
    """
    CREATE TRIGGER IF NOT EXISTS sssm_objective_immutable
    BEFORE UPDATE OF objective_original ON sssm_tasks
    WHEN OLD.objective_original <> NEW.objective_original
    BEGIN
        SELECT RAISE(ABORT, 'objective_original is immutable');
    END
    """,
)

DDL_FTS: tuple[str, ...] = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS sssm_claims_fts USING fts5(
        text, content='sssm_claims', content_rowid='rowid',
        tokenize="unicode61 remove_diacritics 2"
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_claims_ai AFTER INSERT ON sssm_claims BEGIN
        INSERT INTO sssm_claims_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_claims_ad AFTER DELETE ON sssm_claims BEGIN
        INSERT INTO sssm_claims_fts(sssm_claims_fts, rowid, text) VALUES('delete', old.rowid, old.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_claims_au AFTER UPDATE ON sssm_claims BEGIN
        INSERT INTO sssm_claims_fts(sssm_claims_fts, rowid, text) VALUES('delete', old.rowid, old.text);
        INSERT INTO sssm_claims_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS sssm_evidence_fts USING fts5(
        text, content='sssm_evidence_text', content_rowid='rowid',
        tokenize="unicode61 remove_diacritics 2"
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_evidence_ai AFTER INSERT ON sssm_evidence_text BEGIN
        INSERT INTO sssm_evidence_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_evidence_ad AFTER DELETE ON sssm_evidence_text BEGIN
        INSERT INTO sssm_evidence_fts(sssm_evidence_fts, rowid, text) VALUES('delete', old.rowid, old.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sssm_evidence_au AFTER UPDATE ON sssm_evidence_text BEGIN
        INSERT INTO sssm_evidence_fts(sssm_evidence_fts, rowid, text) VALUES('delete', old.rowid, old.text);
        INSERT INTO sssm_evidence_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
)

# ---- v2: task identity keys ------------------------------------------------
# Forward-only: ``project_key`` / ``user_key`` let several instances of the
# semantic memory talk about the same task namespace without rewriting the
# version history.  Both default to the empty string so an existing row keeps
# its meaning; ``project_key`` is backfilled from ``project`` exactly once, on
# the v1 -> 2 transition.


def _apply_v1(conn: sqlite3.Connection) -> None:
    for stmt in DDL_V1:
        conn.execute(stmt)


def _apply_v2(conn: sqlite3.Connection) -> None:
    """Add the identity keys.  DDL only: idempotent, so re-running is free.

    The ``project_key`` backfill is a write and therefore belongs to the actual
    v1 -> 2 transition (:meth:`SSSMStore._apply_migrations`), never to the
    self-heal pass every ``open()`` performs.
    """
    _add_column(conn, "sssm_tasks", "project_key", "project_key TEXT NOT NULL DEFAULT ''")
    _add_column(conn, "sssm_tasks", "user_key", "user_key TEXT NOT NULL DEFAULT ''")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_sssm_tasks_project_key "
        "ON sssm_tasks(project_key, updated_at DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_sssm_tasks_user_key "
        "ON sssm_tasks(user_key, updated_at DESC)"
    )


#: One-time data move for v2; runs inside the migration transaction only.
_BACKFILL_V2 = (
    "UPDATE sssm_tasks SET project_key = project WHERE project_key = '' AND project <> ''",
)


#: index ``version - 1`` -> executor for the migration that writes that
#: ``user_version``.  Append-only: an existing version's DDL is never redefined.
_MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [_apply_v1, _apply_v2]

TABLES = (
    "sssm_tasks",
    "sssm_versions",
    "sssm_requirements",
    "sssm_claims",
    "sssm_decisions",
    "sssm_actions",
    "sssm_artifacts",
    "sssm_evidence",
    "sssm_evidence_text",
    "sssm_links",
    "sssm_conflicts",
    "sssm_mode_state",
    "sssm_meta",
)


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------


class SSSMStore:
    """SQLite-backed semantic state store."""

    def __init__(
        self,
        db_path: str,
        *,
        config: Any = None,
        writer: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self.config = config
        self._writer_enabled = bool(writer)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._writer: WriteQueue | None = WriteQueue() if writer else None
        self._closed = False
        self._read_only = False
        self._schema_state = "unopened"
        self._fts_available = False
        self._user_version = 0
        self._statements = 0

    # -- lifecycle --------------------------------------------------------

    def __enter__(self) -> SSSMStore:
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def schema_state(self) -> str:
        return self._schema_state

    @property
    def user_version(self) -> int:
        with self._lock:
            if self._conn is not None:
                try:
                    self._user_version = int(
                        self._conn.execute("PRAGMA user_version").fetchone()[0]
                    )
                except sqlite3.Error:
                    pass
            return self._user_version

    @property
    def fts_available(self) -> bool:
        return self._fts_available

    def _cfg(self, name: str, default: Any) -> Any:
        if self.config is None:
            return default
        if isinstance(self.config, Mapping):
            return self.config.get(name, default)
        return getattr(self.config, name, default)

    def _busy_timeout_ms(self) -> int:
        return max(100, _as_int(self._cfg("busy_timeout_ms", 5000), 5000))

    def _retry_max(self) -> int:
        return max(0, _as_int(self._cfg("retry_max", 3), 3))

    def _backoff_ms(self) -> list[int]:
        raw = self._cfg("backoff_ms", [50, 150, 450])
        if isinstance(raw, (int, float)):
            return [int(raw)]
        try:
            return [int(x) for x in raw]
        except (TypeError, ValueError):
            return [50, 150, 450]

    def _verify_on_read(self) -> bool:
        return bool(self._cfg("verify_on_read", True))

    def _verify_on_write(self) -> bool:
        return bool(self._cfg("verify_on_write", True))

    def open(self) -> SSSMStore:
        with self._lock:
            if self._closed:
                raise RuntimeError("store is closed")
            if self._conn is not None:
                return self
            path = self.db_path
            is_uri = path.startswith("file:")
            if path != ":memory:" and not is_uri:
                parent = os.path.dirname(os.path.abspath(path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
            conn = self._connect(path, uri=is_uri)
            self._conn = conn
            if not is_uri and path != ":memory:" and _shared_secure_db_files is not None:
                # tighten sssm.db + sidecars to 0600 (no-op on Windows)
                try:
                    _shared_secure_db_files(Path(path))
                except OSError as exc:  # pragma: no cover - permission edge
                    logger.debug("sssm.db: could not tighten file mode: %s", exc)
            self._apply_pragmas(conn)
            uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if uv > SCHEMA_VERSION:
                conn.close()
                self._conn = None
                if path == ":memory:":
                    # cannot reopen a private in-memory db; degrade in place
                    self._conn = self._connect(":memory:", uri=False)
                    self._apply_pragmas(self._conn)
                    self._read_only = True
                else:
                    self._conn = self._connect(_quote_uri_path(path) + "?mode=ro", uri=True)
                    self._apply_pragmas(self._conn, read_only=True)
                    self._read_only = True
                self._user_version = uv
                self._schema_state = "schema_too_new"
            else:
                self._user_version = uv
                self._fts_available = self._probe_fts5(self._conn)
                self._ensure_schema_locked()
                self._schema_state = "ok"
            if self._writer_enabled and self._writer is not None:
                self._writer.start()
            return self

    def _synchronous_level(self) -> int:
        """Configured ``synchronous`` level for ssmm.db (FULL unless overridden)."""
        raw = self._cfg("synchronous", DEFAULT_SYNCHRONOUS)
        name = str(raw).strip().upper() if raw is not None else DEFAULT_SYNCHRONOUS
        if name in SYNCHRONOUS_LEVELS:
            level = SYNCHRONOUS_LEVELS[name]
        else:
            try:
                level = int(str(raw).strip())
            except (TypeError, ValueError):
                level = SYNCHRONOUS_LEVELS[DEFAULT_SYNCHRONOUS]
            if level not in (0, 1, 2, 3):
                level = SYNCHRONOUS_LEVELS[DEFAULT_SYNCHRONOUS]
        if level < SYNCHRONOUS_LEVELS["NORMAL"]:
            # OFF is not a durability level any state store may pick: a power
            # loss would silently truncate the hash chain.
            logger.warning(
                "sssm.db: refusing database.synchronous=%r (durability OFF); using FULL", raw
            )
            level = SYNCHRONOUS_LEVELS[DEFAULT_SYNCHRONOUS]
        return level

    def _connect(self, target: str, *, uri: bool) -> sqlite3.Connection:
        """Open through the shared plumbing so WAL policy is applied once.

        ``sqlite_support.open_db`` owns the WAL/DELETE policy, the WAL-reset-bug
        gate and the never-live-downgrade invariant.  ``isolation_level=None``
        keeps this store's explicit ``BEGIN IMMEDIATE`` transactions exactly as
        before; the readonly degraded open needs a ``mode=ro`` URI, which
        ``open_db`` does not accept, so it stays a direct connect.
        """
        if uri or target == ":memory:" or _shared_open_db is None:
            conn = sqlite3.connect(
                target,
                timeout=self._busy_timeout_ms() / 1000.0,
                isolation_level=None,
                check_same_thread=False,
                uri=uri,
            )
            conn.row_factory = sqlite3.Row
            return conn

        conn = _shared_open_db(
            Path(target),
            db_label="sssm.db",
            busy_timeout_ms=self._busy_timeout_ms(),
            wal=True,
            foreign_keys=True,
            row_factory=sqlite3.Row,
            check_same_thread=False,
        )
        # open_db leaves Python's legacy transaction control on; this store
        # issues its own BEGIN/COMMIT, so keep autocommit semantics.
        conn.isolation_level = None
        return conn

    def _apply_pragmas(self, conn: sqlite3.Connection, *, read_only: bool = False) -> None:
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms()}")
        conn.execute("PRAGMA foreign_keys = ON")
        if not read_only:
            # journal_mode is owned by sqlite_support.open_db (already applied);
            # only durability is left, and it defaults to FULL here.
            try:
                conn.execute(f"PRAGMA synchronous = {self._synchronous_level()}")
            except sqlite3.Error as exc:  # pragma: no cover - read-only filesystem
                logger.warning("sssm.db: could not set synchronous: %s", exc)

    @staticmethod
    def _probe_fts5(conn: sqlite3.Connection) -> bool:
        try:
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.__sssm_fts_probe USING fts5(x)")
            conn.execute("DROP TABLE IF EXISTS temp.__sssm_fts_probe")
            return True
        except sqlite3.Error:
            return False

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("store is closed")
        if self._conn is None:
            self.open()
        assert self._conn is not None
        return self._conn

    def close(self) -> None:
        if self._closed:
            return
        writer = self._writer
        if writer is not None:
            try:
                writer.drain(timeout=5.0)
            finally:
                writer.stop(timeout=5.0)
        with self._lock:
            conn = self._conn
            self._conn = None
            self._closed = True
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def drain(self, timeout: float = 5.0) -> bool:
        if self._writer is None:
            return True
        return self._writer.drain(timeout)

    # -- schema / migrations ---------------------------------------------

    def _ensure_schema_locked(self) -> None:
        conn = self._require_conn()
        uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self._user_version = uv
        if uv >= SCHEMA_VERSION:
            # Re-run every additive migration so a half-created file self-heals.
            # These statements are DDL-only (no data writes); if a concurrent
            # opener holds the write lock the schema is already in place, so a
            # lock here is not an error.
            try:
                for version in range(1, SCHEMA_VERSION + 1):
                    self._exec_migration(conn, version)
            except sqlite3.OperationalError as exc:
                if not is_lock_error(exc):
                    raise
                logger.debug("sssm.db: schema self-heal skipped (locked by peer): %s", exc)
            return
        self._apply_migrations(conn, max(1, uv + 1), SCHEMA_VERSION)

    def _exec_migration(self, conn: sqlite3.Connection, version: int) -> None:
        executor = _MIGRATIONS[version - 1]
        executor(conn)
        if self._fts_available:
            for stmt in DDL_FTS:
                conn.execute(stmt)

    def _apply_migrations(self, conn: sqlite3.Connection, start: int, target: int) -> int:
        target = min(int(target), SCHEMA_VERSION)
        if start > target:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])
        first = max(1, int(start))
        conn.execute("BEGIN IMMEDIATE")
        try:
            for version in range(first, target + 1):
                self._exec_migration(conn, version)
                if version == 2 and first <= 2:
                    for statement in _BACKFILL_V2:
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {int(version)}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        self._user_version = target
        self._schema_state = "ok"
        return target

    def apply_schema(self) -> SSSMStore:
        """Create/extend the schema.  Idempotent (every statement is IF NOT EXISTS)."""
        with self._lock:
            if self._conn is None:
                self.open()
                return self
            if self._read_only:
                raise ReadOnlyStoreError(
                    f"database schema {self._user_version} is newer than {SCHEMA_VERSION}"
                )
            if not self._fts_available:
                self._fts_available = self._probe_fts5(self._conn)
            self._ensure_schema_locked()
            return self

    def migrate(self, target: int | None = None) -> int:
        """Apply pending migrations behind the ``PRAGMA user_version`` gate."""
        with self._lock:
            if self._conn is None:
                self.open()
            if self._read_only:
                return self._user_version
            conn = self._require_conn()
            uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
            target_v = SCHEMA_VERSION if target is None else int(target)
            if uv >= target_v:
                return uv
            return self._apply_migrations(conn, uv + 1, target_v)

    # -- transactions / dispatch -----------------------------------------

    def _run_write(self, fn: Callable[[sqlite3.Connection], Any], *, retry: bool = True) -> Any:
        if self._read_only:
            raise ReadOnlyStoreError("store is read-only (schema_too_new)")
        attempts = self._retry_max() + 1 if retry else 1
        backoff = self._backoff_ms()
        last: BaseException | None = None
        for attempt in range(attempts):
            try:
                return self._dispatch(fn)
            except sqlite3.OperationalError as exc:
                if not is_lock_error(exc):
                    raise
                last = exc
                if attempt < attempts - 1:
                    time.sleep(backoff[min(attempt, len(backoff) - 1)] / 1000.0)
        assert last is not None
        raise last

    def _dispatch(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        writer = self._writer
        if writer is None:
            with self._lock:
                conn = self._require_conn()
                self._statements += 1
                return fn(conn)
        fut = writer.submit(lambda: self._with_lock(fn))
        return fut.result(timeout=120.0)

    def _with_lock(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        with self._lock:
            conn = self._require_conn()
            self._statements += 1
            return fn(conn)

    def _txn(self, conn: sqlite3.Connection, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        conn.execute("BEGIN IMMEDIATE")
        try:
            result = fn(conn)
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        conn.execute("COMMIT")
        return result

    # -- reads ------------------------------------------------------------

    @staticmethod
    def _bind(params: Sequence[Any] | Any) -> tuple:
        if params is None:
            return ()
        if isinstance(params, (str, bytes)):
            return (params,)
        return tuple(params)

    def read_sql(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(sql, self._bind(params)).fetchall()
            return [dict(r) for r in rows]

    def _row(self, table: str, key_col: str, key: Any) -> dict | None:
        rows = self.read_sql(f"SELECT * FROM {table} WHERE {key_col} = ?", (key,))
        return rows[0] if rows else None

    def get_task(self, task_id: str) -> dict | None:
        return self._row("sssm_tasks", "task_id", task_id)

    def _current_version(self, task_id: str) -> int:
        """Best-effort ``current_version`` read that never raises (CAS reporting)."""
        try:
            rows = self.read_sql(
                "SELECT current_version FROM sssm_tasks WHERE task_id = ?", (str(task_id),)
            )
        except sqlite3.Error:
            return 0
        return int(rows[0]["current_version"]) if rows else 0

    def list_tasks(
        self, *, project: str | None = None, status: str | None = None, limit: int = 50
    ) -> list[dict]:
        sql = "SELECT * FROM sssm_tasks WHERE 1=1"
        params: list[Any] = []
        if project:
            sql += " AND project = ?"
            params.append(project)
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, int(limit)))
        return self.read_sql(sql, params)

    def get_version(self, task_id: str, version: int) -> dict | None:
        rows = self.read_sql(
            "SELECT * FROM sssm_versions WHERE task_id = ? AND version = ?",
            (task_id, int(version)),
        )
        if not rows:
            return None
        row = rows[0]
        row["payload"] = payload_codec.decode(row.get("payload"))
        return row

    def get_current(self, task_id: str) -> dict | None:
        task = self.get_task(task_id)
        if not task:
            return None
        return self.get_version(task_id, int(task["current_version"]))

    def list_versions(
        self, task_id: str, *, limit: int = 50, desc: bool = True, include_payload: bool = True
    ) -> list[dict]:
        order = "DESC" if desc else "ASC"
        rows = self.read_sql(
            f"SELECT * FROM sssm_versions WHERE task_id = ? ORDER BY version {order} LIMIT ?",
            (task_id, max(1, int(limit))),
        )
        for row in rows:
            row["payload"] = payload_codec.decode(row.get("payload"))
        if not include_payload:
            for row in rows:
                row.pop("payload", None)
        return rows

    def history(
        self, task_id: str, *, limit: int = 50, desc: bool = True, include_payload: bool = False
    ) -> list[dict]:
        """Version timeline (no payloads by default) for UI/CLI rendering."""
        return self.list_versions(
            task_id, limit=limit, desc=desc, include_payload=include_payload
        )

    def read_state(
        self, task_id: str, version: int | None = None, *, verify: bool | None = None
    ) -> dict | None:
        row = self.get_version(task_id, version) if version is not None else self.get_current(task_id)
        if not row:
            return None
        try:
            payload = payload_codec.loads(row["payload"])
        except (TypeError, ValueError) as exc:
            raise CorruptionError(task_id, int(row["version"]), f"unparseable payload: {exc}")
        check = self._verify_on_read() if verify is None else bool(verify)
        if check and payload_hash(payload) != row["payload_hash"]:
            raise CorruptionError(task_id, int(row["version"]), "payload hash mismatch")
        return payload

    # -- tasks ------------------------------------------------------------

    def upsert_task(self, row: Mapping[str, Any]) -> None:
        values = dict(row)
        task_id = str(values.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("task_id is required")
        now = utcnow()
        metadata = values.get("metadata", "{}")
        if not isinstance(metadata, str):
            metadata = canonical_json(metadata)
        project = str(values.get("project") or "")
        project_key = str(values.get("project_key") or project or "")
        user_key = str(values.get("user_key") or "")
        params = (
            task_id,
            project,
            project_key,
            user_key,
            str(values.get("origin_session_id") or ""),
            str(values.get("title") or ""),
            str(values.get("objective_original") or ""),
            str(values.get("status") or "active"),
            str(values.get("mode") or ""),
            str(values.get("created_at") or now),
            str(values.get("updated_at") or now),
            _as_int(values.get("current_version"), 0),
            _as_int(values.get("checkpoint_version"), 0),
            metadata,
        )
        sql = """
            INSERT INTO sssm_tasks (
                task_id, project, project_key, user_key, origin_session_id, title,
                objective_original, status, mode, created_at, updated_at,
                current_version, checkpoint_version, metadata
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(task_id) DO UPDATE SET
                project = excluded.project,
                project_key = CASE WHEN excluded.project_key <> '' THEN excluded.project_key
                                   ELSE sssm_tasks.project_key END,
                user_key = CASE WHEN excluded.user_key <> '' THEN excluded.user_key
                                ELSE sssm_tasks.user_key END,
                origin_session_id = excluded.origin_session_id,
                title = excluded.title,
                status = excluded.status,
                mode = CASE WHEN excluded.mode <> '' THEN excluded.mode ELSE sssm_tasks.mode END,
                updated_at = excluded.updated_at,
                metadata = excluded.metadata
        """

        def _op(conn: sqlite3.Connection) -> None:
            self._txn(conn, lambda c: c.execute(sql, params))

        self._run_write(_op)

    # -- commit -----------------------------------------------------------

    def _normalize_payload(self, payload: Mapping[str, Any], expected_version: int) -> dict:
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        out = dict(payload)
        out["version"] = int(expected_version) + 1
        out.setdefault("schema_version", 1)
        return out

    def commit_state(
        self,
        *,
        task_id: str,
        expected_version: int,
        payload: Mapping[str, Any],
        kind: str,
        reason: str = "",
        actor: str = "agent",
        normalized: Mapping[str, Iterable[Any]] | None = None,
        parent_hash: str | None = None,
    ) -> CommitResult:
        """CAS commit: version row + task row + entities in one transaction."""
        task_id = str(task_id)
        expected = int(expected_version)
        body = self._normalize_payload(payload, expected)
        payload_json = canonical_json(body)
        p_hash = payload_hash(body)
        now = utcnow()
        new_version = expected + 1
        kind = str(kind or "progress")
        actor = str(actor or "agent")
        mode = str(body.get("mode") or "")

        def _op(conn: sqlite3.Connection) -> CommitResult:
            def _inner(c: sqlite3.Connection) -> CommitResult:
                row = c.execute(
                    "SELECT current_version FROM sssm_tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                if row is None:
                    raise _Abort(
                        CommitResult(task_id, expected, p_hash, False, "task_not_found")
                    )
                current = int(row["current_version"])
                if current != expected:
                    raise _Abort(
                        CommitResult(
                            task_id, current, p_hash, False, "version_conflict", conflict=True
                        )
                    )
                prev_hash = parent_hash
                if prev_hash is None and expected > 0:
                    prev = c.execute(
                        "SELECT payload_hash FROM sssm_versions WHERE task_id = ? AND version = ?",
                        (task_id, expected),
                    ).fetchone()
                    if prev is None:
                        raise _Abort(
                            CommitResult(
                                task_id, current, p_hash, False, "missing_parent_version"
                            )
                        )
                    prev_hash = prev["payload_hash"]
                c.execute(
                    """
                    INSERT INTO sssm_versions (
                        task_id, version, parent_hash, payload, payload_hash,
                        schema_version, kind, reason, actor, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        task_id,
                        new_version,
                        prev_hash,
                        # Stored compressed: the payload embeds the whole action
                        # log and grows with the session (see payload_codec).
                        payload_codec.encode(payload_json),
                        p_hash,
                        _as_int(body.get("schema_version"), 1),
                        kind,
                        str(reason or ""),
                        actor,
                        now,
                    ),
                )
                c.execute(
                    """
                    UPDATE sssm_tasks
                       SET current_version = ?,
                           updated_at = ?,
                           mode = CASE WHEN ? <> '' THEN ? ELSE mode END,
                           checkpoint_version = CASE WHEN ? = 'checkpoint' THEN ? ELSE checkpoint_version END
                     WHERE task_id = ?
                    """,
                    (new_version, now, mode, mode, kind, new_version, task_id),
                )
                if normalized:
                    self._upsert_normalized(c, task_id, new_version, normalized, now)
                return CommitResult(task_id, new_version, p_hash, True)

            try:
                return self._txn(conn, _inner)
            except _Abort as abort:
                return abort.result

        try:
            result = self._run_write(_op)
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            # The write lock was not available inside busy_timeout + retries.
            # This is contention on the CAS contract, not corruption, so report
            # it as a conflict instead of leaking "database is locked" to a
            # caller that only understands committed/conflict (D-11).
            logger.warning(
                "sssm.db: commit for %s could not take the write lock; reporting conflict", task_id
            )
            return CommitResult(
                task_id,
                self._current_version(task_id),
                p_hash,
                False,
                "lock_contention",
                conflict=True,
            )
        if result.committed and self._verify_on_write():
            self._post_commit_verify(task_id, result.version, payload_json, p_hash)
        return result

    def commit(self, **kwargs: Any) -> CommitResult:
        """Spec-named alias of :meth:`commit_state`."""
        return self.commit_state(**kwargs)

    def _post_commit_verify(
        self, task_id: str, version: int, payload_json: str, expected_hash: str
    ) -> None:
        row = self.get_version(task_id, version)
        if row is None:
            self.set_meta(f"verify_failed:{task_id}:{version}", "row_missing")
            return
        try:
            recomputed = payload_hash(payload_codec.loads(row["payload"]))
        except (TypeError, ValueError):
            recomputed = ""
        if recomputed != expected_hash or row["payload_hash"] != expected_hash:
            self.set_meta(
                f"verify_failed:{task_id}:{version}",
                canonical_json(
                    {"expected": expected_hash, "stored": row["payload_hash"], "at": utcnow()}
                ),
            )

    def set_checkpoint(self, task_id: str, version: int, reason: str = "") -> bool:
        version = int(version)
        task = self.get_task(task_id)
        if not task or version < 1 or version > int(task["current_version"]):
            return False
        now = utcnow()

        def _op(conn: sqlite3.Connection) -> bool:
            return bool(
                self._txn(
                    conn,
                    lambda c: c.execute(
                        "UPDATE sssm_tasks SET checkpoint_version = ?, updated_at = ? WHERE task_id = ?",
                        (version, now, task_id),
                    ).rowcount
                    > 0,
                )
            )

        ok = bool(self._run_write(_op))
        if ok and reason:
            self.set_meta(f"checkpoint:{task_id}:{version}", reason)
        return ok

    # -- normalized entity upserts ---------------------------------------

    @staticmethod
    def _insert_sql(table: str, columns: Sequence[str], conflict_cols: Sequence[str],
                    updates: Sequence[str]) -> str:
        cols = ",".join(columns)
        marks = ",".join("?" for _ in columns)
        sql = f"INSERT INTO {table} ({cols}) VALUES ({marks})"
        if updates:
            sets = ", ".join(f"{u} = excluded.{u}" for u in updates)
            sql += f" ON CONFLICT({','.join(conflict_cols)}) DO UPDATE SET {sets}"
        else:
            sql += f" ON CONFLICT({','.join(conflict_cols)}) DO NOTHING"
        return sql

    _CLAIM_COLUMNS = (
        "id", "task_id", "claim_type", "text", "confidence", "status", "pinned",
        "contradicts", "evidence_ids", "introduced_version", "updated_version",
        "superseded_by", "created_at", "updated_at",
    )
    _REQ_COLUMNS = (
        "id", "task_id", "kind", "text", "exact", "pinned", "status",
        "source_evidence_id", "introduced_version", "retired_version",
        "created_at", "updated_at",
    )
    _DECISION_COLUMNS = (
        "id", "task_id", "text", "rationale", "alternatives", "evidence_ids",
        "status", "introduced_version", "created_at",
    )
    _ACTION_COLUMNS = (
        "id", "task_id", "intent", "tool_name", "args_digest", "status", "exit_code",
        "error", "output_evidence_id", "intended_version", "observed_version",
        "started_at", "ended_at",
    )
    _ARTIFACT_COLUMNS = (
        "id", "task_id", "kind", "locator", "version", "sha256", "size_bytes",
        "evidence_id", "created_at",
    )
    _EVIDENCE_COLUMNS = (
        "id", "task_id", "kind", "locator", "session_id", "message_row_id",
        "tool_call_id", "path", "line_start", "line_end", "sha256", "captured_at",
        "source_quality", "missing", "resolver_hint",
    )
    _CONFLICT_COLUMNS = (
        "id", "task_id", "claim_a_id", "claim_b_id", "description", "status",
        "resolution", "resolved_version", "created_at", "updated_at",
    )
    _LINK_COLUMNS = (
        "from_kind", "from_id", "to_kind", "to_id", "relation", "created_at",
    )

    def _upsert_normalized(
        self,
        conn: sqlite3.Connection,
        task_id: str,
        version: int,
        normalized: Mapping[str, Iterable[Any]],
        now: str,
    ) -> None:
        self._write_requirements(conn, task_id, version, normalized.get("requirements") or (), now)
        self._write_claims(conn, task_id, version, normalized.get("claims") or (), now)
        self._write_decisions(conn, task_id, version, normalized.get("decisions") or (), now)
        self._write_actions(conn, task_id, version, normalized.get("actions") or (), now)
        self._write_artifacts(conn, task_id, version, normalized.get("artifacts") or (), now)
        self._write_evidence(conn, task_id, version, normalized.get("evidence") or (), now)
        self._write_conflicts(conn, task_id, version, normalized.get("conflicts") or (), now)
        self._write_links(conn, task_id, normalized.get("links") or (), now)
        self._write_mode_state(conn, task_id, normalized.get("mode_state"), now)

    def _write_claims(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_claims", self._CLAIM_COLUMNS, ("id",),
            ("text", "claim_type", "confidence", "status", "pinned", "contradicts",
             "evidence_ids", "updated_version", "superseded_by", "updated_at"),
        )
        for item in items:
            cid = str(_field(item, "id") or "")
            if not cid:
                continue
            conn.execute(
                sql,
                (
                    cid,
                    task_id,
                    str(_field(item, "claim_type", "") or ""),
                    str(_field(item, "text", "") or ""),
                    _as_float(_field(item, "confidence"), 0.5),
                    str(_field(item, "status", "open") or "open"),
                    _as_bool_int(_field(item, "pinned"), 0),
                    _json_list(_field(item, "contradicts")),
                    _json_list(_field(item, "evidence_ids")),
                    _as_int(_field(item, "introduced_version"), version),
                    _as_int(_field(item, "updated_version"), version),
                    _field(item, "superseded_by"),
                    str(_field(item, "created_at") or now),
                    now,
                ),
            )

    def _write_requirements(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_requirements", self._REQ_COLUMNS, ("id",),
            ("kind", "text", "exact", "pinned", "status", "source_evidence_id",
             "retired_version", "updated_at"),
        )
        for item in items:
            rid = str(_field(item, "id") or "")
            if not rid:
                continue
            conn.execute(
                sql,
                (
                    rid,
                    task_id,
                    str(_field(item, "kind", "") or ""),
                    str(_field(item, "text", "") or ""),
                    _as_bool_int(_field(item, "exact"), 1),
                    _as_bool_int(_field(item, "pinned"), 1),
                    str(_field(item, "status", "active") or "active"),
                    str(_field(item, "source_evidence_id", "") or ""),
                    _as_int(_field(item, "introduced_version"), version),
                    _field(item, "retired_version"),
                    str(_field(item, "created_at") or now),
                    now,
                ),
            )

    def _write_decisions(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_decisions", self._DECISION_COLUMNS, ("id",),
            ("text", "rationale", "alternatives", "evidence_ids", "status"),
        )
        for item in items:
            did = str(_field(item, "id") or "")
            if not did:
                continue
            alternatives = _field(item, "alternatives", None)
            if alternatives is None:
                alternatives = _field(item, "alternatives_rejected")
            conn.execute(
                sql,
                (
                    did,
                    task_id,
                    str(_field(item, "text", "") or ""),
                    str(_field(item, "rationale", "") or ""),
                    _json_list(alternatives),
                    _json_list(_field(item, "evidence_ids")),
                    str(_field(item, "status", "active") or "active"),
                    _as_int(_field(item, "introduced_version"), version),
                    str(_field(item, "created_at") or now),
                ),
            )

    def _write_actions(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_actions", self._ACTION_COLUMNS, ("id",),
            ("intent", "tool_name", "args_digest", "status", "exit_code", "error",
             "output_evidence_id", "observed_version", "started_at", "ended_at"),
        )
        for item in items:
            aid = str(_field(item, "id") or "")
            if not aid:
                continue
            conn.execute(
                sql,
                (
                    aid,
                    task_id,
                    str(_field(item, "intent", "") or ""),
                    str(_field(item, "tool_name", "") or ""),
                    str(_field(item, "args_digest", "") or ""),
                    str(_field(item, "status", "intended") or "intended"),
                    _field(item, "exit_code"),
                    str(_field(item, "error", "") or ""),
                    str(_field(item, "output_evidence_id", "") or ""),
                    _as_int(_field(item, "intended_version"), version),
                    _field(item, "observed_version"),
                    str(_field(item, "started_at") or now),
                    str(_field(item, "ended_at") or ""),
                ),
            )

    def _write_artifacts(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_artifacts", self._ARTIFACT_COLUMNS, ("id",),
            ("kind", "locator", "version", "sha256", "size_bytes", "evidence_id"),
        )
        for item in items:
            aid = str(_field(item, "id") or "")
            if not aid:
                continue
            params = (
                aid,
                task_id,
                str(_field(item, "kind", "") or ""),
                str(_field(item, "locator", "") or ""),
                str(_field(item, "version", "") or ""),
                str(_field(item, "sha256", "") or ""),
                _as_int(_field(item, "size_bytes"), 0),
                str(_field(item, "evidence_id", "") or ""),
                str(_field(item, "created_at") or now),
            )
            try:
                conn.execute(sql, params)
            except sqlite3.IntegrityError:
                conn.execute(
                    """
                    UPDATE sssm_artifacts
                       SET id = ?, kind = ?, sha256 = ?, size_bytes = ?, evidence_id = ?
                     WHERE task_id = ? AND locator = ? AND version = ?
                    """,
                    (aid, params[2], params[5], params[6], params[7],
                     task_id, params[3], params[4]),
                )

    def _write_evidence(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_evidence", self._EVIDENCE_COLUMNS, ("id",),
            ("kind", "locator", "session_id", "message_row_id", "tool_call_id", "path",
             "line_start", "line_end", "sha256", "captured_at", "source_quality",
             "missing", "resolver_hint"),
        )
        for item in items:
            eid = str(_field(item, "id") or "")
            if not eid:
                continue
            params = (
                eid,
                str(_field(item, "task_id", task_id) or task_id),
                str(_field(item, "kind", "") or ""),
                str(_field(item, "locator", "") or ""),
                str(_field(item, "session_id", "") or ""),
                _field(item, "message_row_id"),
                str(_field(item, "tool_call_id", "") or ""),
                str(_field(item, "path", "") or ""),
                _field(item, "line_start"),
                _field(item, "line_end"),
                str(_field(item, "sha256", "") or ""),
                str(_field(item, "captured_at") or now),
                _as_float(_field(item, "source_quality"), 0.5),
                _as_bool_int(_field(item, "missing"), 0),
                str(_field(item, "resolver_hint", "") or ""),
            )
            try:
                conn.execute(sql, params)
            except sqlite3.IntegrityError:
                conn.execute(
                    """
                    UPDATE sssm_evidence
                       SET id = ?, session_id = ?, message_row_id = ?, tool_call_id = ?,
                           path = ?, line_start = ?, line_end = ?, sha256 = ?,
                           captured_at = ?, source_quality = ?, missing = ?, resolver_hint = ?
                     WHERE task_id = ? AND kind = ? AND locator = ? AND sha256 = ?
                    """,
                    (eid, params[4], params[5], params[6], params[7], params[8],
                     params[9], params[10], params[11], params[12], params[13],
                     params[14], params[1], params[2], params[3], params[10]),
                )
            excerpt = _field(item, "excerpt", None)
            if excerpt is None:
                excerpt = _field(item, "text", None)
            if excerpt:
                max_chars = max(0, _as_int(self._cfg("evidence_max_excerpt_chars", 2000), 2000))
                text = str(excerpt)
                if max_chars and len(text) > max_chars:
                    text = text[:max_chars]
                conn.execute(
                    "INSERT INTO sssm_evidence_text (evidence_id, text) VALUES (?, ?) "
                    "ON CONFLICT(evidence_id) DO UPDATE SET text = excluded.text",
                    (eid, text),
                )

    def _write_conflicts(self, conn, task_id, version, items, now) -> None:
        sql = self._insert_sql(
            "sssm_conflicts", self._CONFLICT_COLUMNS, ("id",),
            ("claim_a_id", "claim_b_id", "description", "status", "resolution",
             "resolved_version", "updated_at"),
        )
        for item in items:
            cid = str(_field(item, "id") or "")
            if not cid:
                continue
            conn.execute(
                sql,
                (
                    cid,
                    task_id,
                    str(_field(item, "claim_a_id", "") or ""),
                    str(_field(item, "claim_b_id", "") or ""),
                    str(_field(item, "description", "") or ""),
                    str(_field(item, "status", "open") or "open"),
                    str(_field(item, "resolution", "") or ""),
                    _field(item, "resolved_version"),
                    str(_field(item, "created_at") or now),
                    now,
                ),
            )

    def _write_links(self, conn, task_id, items, now) -> None:
        # (from_kind, from_id, to_kind, to_id, relation) is the PK; created_at is
        # intentionally not updated on conflict.
        sql = """
            INSERT INTO sssm_links (from_kind, from_id, to_kind, to_id, relation, created_at)
            VALUES (?,?,?,?,?,?)
            ON CONFLICT(from_kind, from_id, to_kind, to_id, relation) DO NOTHING
        """
        for item in items:
            from_kind = str(_field(item, "from_kind", "") or "")
            from_id = str(_field(item, "from_id", "") or "")
            to_kind = str(_field(item, "to_kind", "") or "")
            to_id = str(_field(item, "to_id", "") or "")
            if not (from_kind and from_id and to_kind and to_id):
                continue
            conn.execute(
                sql,
                (
                    from_kind,
                    from_id,
                    to_kind,
                    to_id,
                    str(_field(item, "relation", "supports") or "supports"),
                    str(_field(item, "created_at") or now),
                ),
            )

    def _write_mode_state(self, conn, task_id, mode_state: Any, now) -> None:
        if not mode_state:
            return
        if not isinstance(mode_state, Mapping):
            if is_dataclass(mode_state) and not isinstance(mode_state, type):
                mode_state = asdict(mode_state)
            else:
                mode_state = {"mode": str(mode_state)}
        conn.execute(
            """
            INSERT INTO sssm_mode_state (
                task_id, mode, selected_mode, escalations, clean_turns,
                retrieval_misses, pressure, last_compaction_at, compactions, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(task_id) DO UPDATE SET
                mode = excluded.mode,
                selected_mode = excluded.selected_mode,
                escalations = excluded.escalations,
                clean_turns = excluded.clean_turns,
                retrieval_misses = excluded.retrieval_misses,
                pressure = excluded.pressure,
                last_compaction_at = excluded.last_compaction_at,
                compactions = excluded.compactions,
                updated_at = excluded.updated_at
            """,
            (
                task_id,
                str(mode_state.get("mode", "adaptive") or "adaptive"),
                str(mode_state.get("selected_mode", mode_state.get("mode", "adaptive")) or "adaptive"),
                _as_int(mode_state.get("escalations"), 0),
                _as_int(mode_state.get("clean_turns"), 0),
                _as_int(mode_state.get("retrieval_misses"), 0),
                _as_float(mode_state.get("pressure"), 0.0),
                str(mode_state.get("last_compaction_at", "") or ""),
                _as_int(mode_state.get("compactions"), 0),
                str(mode_state.get("updated_at") or now),
            ),
        )

    def upsert_claims(self, task_id: str, claims: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_claims", task_id, claims, version)

    def upsert_requirements(self, task_id: str, requirements: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_requirements", task_id, requirements, version)

    def upsert_decisions(self, task_id: str, decisions: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_decisions", task_id, decisions, version)

    def upsert_actions(self, task_id: str, actions: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_actions", task_id, actions, version)

    def upsert_artifacts(self, task_id: str, artifacts: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_artifacts", task_id, artifacts, version)

    def upsert_evidence(self, task_id: str, evidence: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_evidence", task_id, evidence, version)

    def upsert_conflicts(self, task_id: str, conflicts: Iterable[Any], version: int) -> None:
        self._upsert_one("_write_conflicts", task_id, conflicts, version)

    def _upsert_one(self, writer_name: str, task_id: str, items: Iterable[Any], version: int) -> None:
        rows = list(items)
        if not rows:
            return
        now = utcnow()
        writer = getattr(self, writer_name)

        def _op(conn: sqlite3.Connection) -> None:
            self._txn(conn, lambda c: writer(c, task_id, int(version), rows, now))

        self._run_write(_op)

    # -- search -----------------------------------------------------------

    def _search_claims_like(self, query: str, task_id: str | None, limit: int) -> list[dict]:
        like = f"%{_like_escape(query)}%"
        sql = "SELECT * FROM sssm_claims WHERE text LIKE ? ESCAPE '\\'"
        params: list[Any] = [like]
        if task_id:
            sql += " AND task_id = ?"
            params.append(task_id)
        sql += " ORDER BY pinned DESC, updated_version DESC LIMIT ?"
        params.append(limit)
        return self.read_sql(sql, params)

    def search_claims(
        self,
        query: str,
        *,
        task_id: str | None = None,
        limit: int = 20,
        kinds: Sequence[str] | None = None,
    ) -> list[dict]:
        limit = max(1, int(limit))
        if not (query or "").strip():
            return []
        match = _fts_tokens(query)
        rows: list[dict] = []
        if self._fts_available and match:
            sql = (
                "SELECT c.* FROM sssm_claims_fts f JOIN sssm_claims c ON c.rowid = f.rowid "
                "WHERE sssm_claims_fts MATCH ?"
            )
            params: list[Any] = [match]
            if task_id:
                sql += " AND c.task_id = ?"
                params.append(task_id)
            if kinds:
                marks = ",".join("?" for _ in kinds)
                sql += f" AND c.claim_type IN ({marks})"
                params.extend(kinds)
            sql += " ORDER BY bm25(sssm_claims_fts) LIMIT ?"
            params.append(limit)
            try:
                rows = self.read_sql(sql, params)
            except sqlite3.Error:
                rows = []
        if not rows:
            rows = self._search_claims_like(query, task_id, limit)
            if kinds:
                rows = [r for r in rows if r.get("claim_type") in set(kinds)]
        return rows[:limit]

    def search_evidence(self, query: str, *, task_id: str | None = None, limit: int = 20) -> list[dict]:
        limit = max(1, int(limit))
        if not (query or "").strip():
            return []
        match = _fts_tokens(query)
        rows: list[dict] = []
        if self._fts_available and match:
            sql = (
                "SELECT e.*, t.text AS excerpt, bm25(sssm_evidence_fts) AS score "
                "FROM sssm_evidence_fts f "
                "JOIN sssm_evidence_text t ON t.rowid = f.rowid "
                "JOIN sssm_evidence e ON e.id = t.evidence_id "
                "WHERE sssm_evidence_fts MATCH ?"
            )
            params: list[Any] = [match]
            if task_id:
                sql += " AND e.task_id = ?"
                params.append(task_id)
            sql += " ORDER BY bm25(sssm_evidence_fts) LIMIT ?"
            params.append(limit)
            try:
                rows = self.read_sql(sql, params)
            except sqlite3.Error:
                rows = []
        if not rows:
            like = f"%{_like_escape(query)}%"
            sql = (
                "SELECT e.*, t.text AS excerpt FROM sssm_evidence e "
                "LEFT JOIN sssm_evidence_text t ON t.evidence_id = e.id "
                "WHERE (t.text LIKE ? ESCAPE '\\' OR e.locator LIKE ? ESCAPE '\\' "
                "OR e.path LIKE ? ESCAPE '\\' OR e.tool_call_id LIKE ? ESCAPE '\\')"
            )
            params = [like, like, like, like]
            if task_id:
                sql += " AND e.task_id = ?"
                params.append(task_id)
            sql += " ORDER BY e.captured_at DESC LIMIT ?"
            params.append(limit)
            rows = self.read_sql(sql, params)
        return rows[:limit]

    def exact_evidence(self, needle: str, *, task_id: str | None = None, limit: int = 20) -> list[dict]:
        if not (needle or "").strip():
            return []
        like = f"%{_like_escape(needle)}%"
        sql = (
            "SELECT e.*, t.text AS excerpt FROM sssm_evidence e "
            "LEFT JOIN sssm_evidence_text t ON t.evidence_id = e.id "
            "WHERE (e.locator LIKE ? ESCAPE '\\' OR e.path LIKE ? ESCAPE '\\' "
            "OR e.sha256 = ? OR t.text LIKE ? ESCAPE '\\')"
        )
        params: list[Any] = [like, like, str(needle or ""), like]
        if task_id:
            sql += " AND e.task_id = ?"
            params.append(task_id)
        sql += " LIMIT ?"
        params.append(max(1, int(limit)))
        return self.read_sql(sql, params)

    def evidence_by_ids(self, ids: Sequence[str]) -> list[dict]:
        cleaned = [str(i) for i in ids if str(i or "").strip()]
        if not cleaned:
            return []
        marks = ",".join("?" for _ in cleaned)
        return self.read_sql(
            f"SELECT * FROM sssm_evidence WHERE id IN ({marks})", cleaned
        )

    # -- FTS maintenance --------------------------------------------------

    def rebuild_fts(self) -> dict:
        """Rebuild both external-content FTS indexes from their base tables."""
        result = {"claims": False, "evidence": False, "available": self._fts_available}
        if not self._fts_available:
            return result

        def _op(conn: sqlite3.Connection) -> dict:
            out = dict(result)
            for table, key in (("sssm_claims_fts", "claims"), ("sssm_evidence_fts", "evidence")):
                conn.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
                out[key] = True
            return out

        return self._run_write(_op)

    def fts_status(self) -> dict:
        if not self._fts_available:
            return {"available": False}
        claims = self.read_sql("SELECT count(*) AS n FROM sssm_claims_fts")[0]["n"]
        evidence = self.read_sql("SELECT count(*) AS n FROM sssm_evidence_fts")[0]["n"]
        base_claims = self.read_sql("SELECT count(*) AS n FROM sssm_claims")[0]["n"]
        base_evidence = self.read_sql("SELECT count(*) AS n FROM sssm_evidence_text")[0]["n"]
        return {
            "available": True,
            "claims_indexed": int(claims),
            "claims_rows": int(base_claims),
            "evidence_indexed": int(evidence),
            "evidence_rows": int(base_evidence),
            "in_sync": int(claims) == int(base_claims) and int(evidence) == int(base_evidence),
        }

    # -- maintenance ------------------------------------------------------

    def prune_versions(self, task_id: str, *, keep: int) -> int:
        keep = max(50, int(keep))
        task = self.get_task(task_id)
        if not task:
            return 0
        current = int(task["current_version"])
        checkpoint = int(task["checkpoint_version"] or 0)
        threshold = current - keep
        if threshold < 1:
            return 0

        def _op(conn: sqlite3.Connection) -> int:
            return int(
                self._txn(
                    conn,
                    lambda c: c.execute(
                        """
                        DELETE FROM sssm_versions
                         WHERE task_id = ?
                           AND version <= ?
                           AND version <> ?
                           AND version <> ?
                           AND quarantined = 0
                        """,
                        (task_id, threshold, current, checkpoint),
                    ).rowcount,
                )
            )

        return int(self._run_write(_op))

    def recompress_payloads(self, *, chunk: int = 100, dry_run: bool = False) -> dict:
        """Re-encode stored payloads with the current codec.  Idempotent.

        Rows written before :mod:`agent.sssm.payload_codec` existed are plain
        text; this rewrites them compressed so a legacy database stops paying
        the full state document per version.  ``payload_hash`` is computed over
        the canonical *plain* JSON, so re-encoding can never change a hash and
        the verify chain is unaffected.
        """
        stats: dict[str, Any] = {
            "rows": 0,
            "rewritten": 0,
            "bytes_before": 0,
            "bytes_after": 0,
            "dry_run": bool(dry_run),
        }
        keys = self.read_sql("SELECT task_id, version FROM sssm_versions ORDER BY task_id, version")
        pending: list[tuple[Any, str, int]] = []

        def _flush() -> int:
            if not pending:
                return 0
            batch = list(pending)
            pending.clear()

            def _op(conn: sqlite3.Connection) -> int:
                wrote = 0
                for blob, tid, ver in batch:
                    wrote += conn.execute(
                        "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = ?",
                        (blob, tid, ver),
                    ).rowcount
                return wrote

            return int(self._run_write(lambda conn: self._txn(conn, _op)))

        step = max(1, int(chunk))
        for i in range(0, len(keys), step):
            window = keys[i : i + step]
            for key in window:
                rows = self.read_sql(
                    "SELECT payload FROM sssm_versions WHERE task_id = ? AND version = ?",
                    (key["task_id"], int(key["version"])),
                )
                if not rows:
                    continue
                raw = rows[0]["payload"]
                text = payload_codec.decode(raw)
                packed = payload_codec.encode(text)
                before = len(raw) if isinstance(raw, (bytes, bytearray)) else len(text)
                after = len(packed) if isinstance(packed, (bytes, bytearray)) else len(text)
                stats["rows"] += 1
                stats["bytes_before"] += before
                stats["bytes_after"] += after
                if after < before:
                    pending.append((packed, str(key["task_id"]), int(key["version"])))
            if not dry_run:
                stats["rewritten"] += _flush()
        if not dry_run:
            stats["rewritten"] += _flush()
        return stats

    def space_stats(self) -> dict:
        """Page accounting for the store file (read-only; never rewrites anything)."""
        def _int(sql: str, key: str, default: int) -> int:
            try:
                rows = self.read_sql(sql)
                return int(rows[0][key]) if rows else default
            except (sqlite3.Error, KeyError, TypeError, ValueError):
                return default

        page_size = _int("PRAGMA page_size", "page_size", 4096) or 4096
        page_count = _int("PRAGMA page_count", "page_count", 0)
        free_pages = _int("PRAGMA freelist_count", "freelist_count", 0)
        return {
            "page_size": page_size,
            "page_count": page_count,
            "free_pages": free_pages,
            "free_bytes": free_pages * page_size,
            "total_bytes": page_count * page_size,
        }

    def reclaim_space(
        self,
        *,
        min_free_bytes: int = 64 * 1024 * 1024,
        min_free_ratio: float = 0.15,
        dry_run: bool = False,
    ) -> dict:
        """VACUUM the store when enough pages are free; a cheap no-op otherwise.

        SQLite moves deleted pages to its freelist but never shrinks the file, so a store that
        prunes and recompresses rows keeps its high-water size forever.  This rewrites the file
        only when the free pages clear *both* thresholds (absolute bytes and share of pages), so
        the unthrottled maintenance tick stays harmless.  How often a rewrite may happen is the
        caller's decision (marker file), not this method's.

        Safe for the hash chain: ``payload_hash`` covers the canonical *plain* JSON, and VACUUM
        copies pages verbatim, so no recorded version or hash changes.  A lock error is reported
        in ``error`` instead of raised, so callers never fail their chore.
        """
        before = self.space_stats()
        free_bytes = int(before.get("free_bytes") or 0)
        total_bytes = int(before.get("total_bytes") or 0)
        ratio = (free_bytes / total_bytes) if total_bytes else 0.0
        worth = free_bytes >= max(0, int(min_free_bytes)) and ratio >= float(min_free_ratio)
        result: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "worth": worth,
            "vacuumed": False,
            "reclaimed_bytes": 0,
            "before": before,
            "after": before,
            "error": None,
        }
        if not worth or dry_run:
            return result

        def _rewrite(conn: sqlite3.Connection) -> None:
            # VACUUM cannot run inside a transaction; go through the writer queue untransacted.
            conn.execute("VACUUM")
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass

        try:
            self._run_write(_rewrite)
        except sqlite3.Error as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            return result
        after = self.space_stats()
        result["after"] = after
        result["vacuumed"] = True
        result["reclaimed_bytes"] = max(
            0, int(before.get("total_bytes") or 0) - int(after.get("total_bytes") or 0))
        return result

    # -- archival (D-21) --------------------------------------------------
    # Archiving is reversible by construction: it flips a status flag and
    # optionally writes a compressed export.  Nothing is ever DELETEd here; the
    # only destructive operation is the explicit, logged :meth:`delete_task`,
    # and it refuses to run until an export is on disk.

    _ARCHIVE_TABLES = (
        "sssm_requirements",
        "sssm_claims",
        "sssm_decisions",
        "sssm_actions",
        "sssm_artifacts",
        "sssm_evidence",
        "sssm_evidence_text",
        "sssm_links",
        "sssm_conflicts",
        "sssm_mode_state",
    )

    def _archive_dir(self) -> Path:
        configured = self._cfg("archive_dir", None)
        if configured:
            return Path(str(configured))
        db = Path(self.db_path)
        if str(db) == ":memory:" or str(db).startswith("file:"):
            return Path(os.getcwd()) / "sssm-archive"
        return db.parent / (db.name + ".archive")

    def export_task(
        self,
        task_id: str,
        *,
        directory: str | os.PathLike[str] | None = None,
        compress: bool = True,
    ) -> str:
        """Write one task (row + every version + entities) to an archive file.

        Atomic: the export lands on a temp name and is ``os.replace``d, so a
        crash never leaves a truncated file that ``delete_task`` would trust.
        """
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"task {task_id!r} does not exist")
        target_dir = Path(directory) if directory is not None else self._archive_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task_id)).strip("._") or "task"
        path = target_dir / (safe + (".json.gz" if compress else ".json"))

        entities: dict[str, list[dict]] = {}
        for table in self._ARCHIVE_TABLES:
            try:
                entities[table] = self.read_sql(
                    f"SELECT * FROM {table} WHERE task_id = ? ORDER BY rowid", (task_id,)
                )
            except sqlite3.Error:
                entities[table] = []
        document = {
            "format": "sssm-archive-v1",
            "exported_at": utcnow(),
            "task": task,
            "versions": self.list_versions(task_id, limit=2_000_000_000, desc=False),
            "entities": entities,
        }
        blob = canonical_json(document).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        try:
            if compress:
                with gzip.open(tmp, "wb") as handle:
                    handle.write(blob)
            else:
                tmp.write_bytes(blob)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return str(path)

    def archive_task(
        self,
        task_id: str,
        *,
        export_dir: str | os.PathLike[str] | None = None,
        compress: bool = True,
        export: bool = True,
    ) -> dict:
        """Mark a task archived (status flag) and optionally write its export."""
        task = self.get_task(task_id)
        if task is None:
            return {"archived": False, "task_id": task_id, "reason": "task_not_found"}
        export_path: str | None = None
        export_error: str | None = None
        if export:
            try:
                export_path = self.export_task(task_id, directory=export_dir, compress=compress)
            except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                export_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "sssm.db: archive export for %s failed (%s); task is still flagged archived",
                    task_id,
                    export_error,
                )

        already = str(task.get("status") or "") == "archived"
        now = utcnow()
        if not already:
            self.execute_write(
                "UPDATE sssm_tasks SET status = 'archived', updated_at = ? WHERE task_id = ?",
                (now, task_id),
            )
        record = {
            "task_id": task_id,
            "archived_at": now,
            "already_archived": already,
            "export_path": export_path,
            "export_error": export_error,
            "current_version": int(task.get("current_version") or 0),
        }
        self.set_meta(f"archive:{task_id}", canonical_json(record))
        self.append_event("task_archived", record)
        logger.info(
            "sssm.db: archived task %s (already=%s, export=%s)", task_id, already, export_path
        )
        return {"archived": True, **record}

    def delete_task(
        self,
        task_id: str,
        *,
        export_dir: str | os.PathLike[str] | None = None,
        compress: bool = True,
    ) -> dict:
        """Delete an ARCHIVED task after proving its export is on disk.

        Refuses (raises) for an active task or an archived one with no export;
        this is the only method in the store that removes version rows.
        """
        task = self.get_task(task_id)
        if task is None:
            return {"deleted": False, "task_id": task_id, "reason": "task_not_found", "rows": 0}
        status = str(task.get("status") or "")
        if status != "archived":
            raise ValueError(
                f"delete_task refuses {task_id!r}: status is {status!r}, not 'archived'"
            )

        if export_dir is not None:
            export_path: str | None = self.export_task(
                task_id, directory=export_dir, compress=compress
            )
        else:
            export_path = None
            record = self.get_meta(f"archive:{task_id}")
            if record:
                try:
                    export_path = json.loads(record).get("export_path")
                except (TypeError, ValueError):
                    export_path = None
        if not export_path or not Path(str(export_path)).is_file():
            raise RuntimeError(
                f"delete_task refuses {task_id!r}: no archive export on disk "
                f"(re-run archive_task with export=True, or pass export_dir)"
            )

        def _op(conn: sqlite3.Connection) -> int:
            def _inner(c: sqlite3.Connection) -> int:
                deleted = 0
                for table in self._ARCHIVE_TABLES:
                    try:
                        deleted += c.execute(
                            f"DELETE FROM {table} WHERE task_id = ?", (task_id,)
                        ).rowcount
                    except sqlite3.Error:
                        continue
                deleted += c.execute(
                    "DELETE FROM sssm_versions WHERE task_id = ?", (task_id,)
                ).rowcount
                for key in (
                    f"archive:{task_id}",
                    f"quarantine:{task_id}",
                    f"checkpoint:{task_id}:%",
                    f"verify_failed:{task_id}:%",
                ):
                    deleted += c.execute(
                        "DELETE FROM sssm_meta WHERE key LIKE ?", (key,)
                    ).rowcount
                deleted += c.execute(
                    "DELETE FROM sssm_tasks WHERE task_id = ? AND status = 'archived'",
                    (task_id,),
                ).rowcount
                return int(deleted)

            return self._txn(conn, _inner)

        rows = int(self._run_write(_op))
        logger.warning(
            "sssm.db: DELETED archived task %s (%d rows); export retained at %s",
            task_id,
            rows,
            export_path,
        )
        return {
            "deleted": True,
            "task_id": task_id,
            "rows": rows,
            "export_path": str(export_path),
        }

    def archive_old(self, *, days: int, export_dir: str | os.PathLike[str] | None = None,
                    compress: bool = True) -> int:
        """Archive (never delete) tasks untouched for ``days``.

        Returns the number of tasks newly flagged archived.  Version history is
        preserved in full; retention of *versions* is :meth:`prune_versions`,
        which is explicit and floored, and outright removal is
        :meth:`delete_task`, which requires an export first.
        """
        cutoff = datetime.now(UTC) - timedelta(days=max(0, int(days)))
        cutoff_iso = cutoff.isoformat(timespec="seconds").replace("+00:00", "Z")
        tasks = self.read_sql(
            "SELECT task_id FROM sssm_tasks "
            "WHERE status <> 'archived' AND updated_at < ? ORDER BY updated_at ASC",
            (cutoff_iso,),
        )
        archived = 0
        for row in tasks:
            result = self.archive_task(
                row["task_id"], export_dir=export_dir, compress=compress, export=True
            )
            if result.get("archived") and not result.get("already_archived"):
                archived += 1
        return archived

    def quarantine_versions(self, task_id: str, versions: Sequence[int], *, note: str = "") -> int:
        cleaned = [int(v) for v in versions]
        if not cleaned:
            return 0
        marks = ",".join("?" for _ in cleaned)

        def _op(conn: sqlite3.Connection) -> int:
            return int(
                self._txn(
                    conn,
                    lambda c: c.execute(
                        f"UPDATE sssm_versions SET quarantined = 1 "
                        f"WHERE task_id = ? AND version IN ({marks})",
                        [task_id, *cleaned],
                    ).rowcount,
                )
            )

        count = int(self._run_write(_op))
        if note:
            self.set_meta(f"quarantine:{task_id}", canonical_json({"versions": cleaned, "note": note, "at": utcnow()}))
        return count

    # -- meta -------------------------------------------------------------

    def set_meta(self, key: str, value: Any) -> None:
        text = value if isinstance(value, str) else canonical_json(value)
        self.execute_write(
            "INSERT INTO sssm_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(key), text),
        )

    def get_meta(self, key: str, default: Any = None) -> Any:
        rows = self.read_sql("SELECT value FROM sssm_meta WHERE key = ?", (str(key),))
        return rows[0]["value"] if rows else default

    def append_event(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        key = f"event:{utcnow()}:{uuid.uuid4().hex[:8]}"
        self.set_meta(key, canonical_json({"kind": kind, "payload": dict(payload or {})}))

    def execute_write(self, sql: str, params: Sequence[Any] = ()) -> int:
        bound = self._bind(params)

        def _op(conn: sqlite3.Connection) -> int:
            return int(self._txn(conn, lambda c: c.execute(sql, bound).rowcount))

        return int(self._run_write(_op))

    # -- diagnostics ------------------------------------------------------

    def diagnostics(self) -> dict:
        state = self._schema_state
        if state == "unopened" and self._conn is not None:
            state = "ok"
        out: dict[str, Any] = {
            "db_path": self.db_path,
            "schema_version": SCHEMA_VERSION,
            "user_version": self.user_version,
            "state": state,
            "read_only": self._read_only,
            "hash_backend": HASH_BACKEND,
            "sqlite_support_backend": SQLITE_SUPPORT_BACKEND,
            "lock_error_backend": LOCK_ERROR_BACKEND,
            "synchronous": self._synchronous_level(),
            "fts_available": self._fts_available,
            "writer": self._writer is not None,
            "writer_alive": bool(self._writer and self._writer.alive),
            "pending_writes": self._writer.pending if self._writer else 0,
            "statements": self._statements,
        }
        try:
            out["tables"] = [
                r["name"]
                for r in self.read_sql(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'sssm%' ORDER BY name"
                )
            ]
            out["tasks"] = int(self.read_sql("SELECT count(*) AS n FROM sssm_tasks")[0]["n"])
            out["versions"] = int(self.read_sql("SELECT count(*) AS n FROM sssm_versions")[0]["n"])
            out["quarantined"] = int(
                self.read_sql("SELECT count(*) AS n FROM sssm_versions WHERE quarantined = 1")[0]["n"]
            )
        except sqlite3.Error as exc:
            out["error"] = str(exc)
        return out

    def integrity_check(self) -> dict:
        result: dict[str, Any] = {
            "ok": False,
            "db_path": self.db_path,
            "integrity_check": [],
            "foreign_key_violations": [],
            "journal_mode": None,
        }
        try:
            result["integrity_check"] = [
                r.get("integrity_check") for r in self.read_sql("PRAGMA integrity_check")
            ]
            result["foreign_key_violations"] = self.read_sql("PRAGMA foreign_key_check")
            result["journal_mode"] = self.read_sql("PRAGMA journal_mode")[0].get("journal_mode")
            result["ok"] = result["integrity_check"] == ["ok"] and not result[
                "foreign_key_violations"
            ]
        except sqlite3.Error as exc:
            result["error"] = str(exc)
        return result

    def db_integrity_ok(self) -> bool:
        try:
            return bool(self.integrity_check().get("ok"))
        except Exception:
            return False

    def __repr__(self) -> str:  # pragma: no cover
        return f"SSSMStore({self.db_path!r}, schema={self._user_version}, ro={self._read_only})"
