"""Persistence for the adaptive skill controller.

One SQLite file, ``<hermes home>/skills/.adaptive.db``, following the integrity
ledger rules (Phase 16.7):

* WAL, ``synchronous=NORMAL``, ``busy_timeout``;
* schema migration once per file per process, tracked by ``PRAGMA user_version``;
* all writes go through a **single writer thread** (control of the turn never
  waits on SQLite); ``record_*`` enqueues, ``drain()`` is for tests and reset.

**No conversation content is stored.**  Only skill names, category labels,
hashed session/task ids, timestamps, counts and outcome signals.  Every text
value is additionally passed through :func:`agent.redact.redact_sensitive_text`
before it touches the file, so a caller mistake cannot leak a secret here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_MIGRATED: set[str] = set()
_MIGRATION_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mode_state (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated REAL
);
CREATE TABLE IF NOT EXISTS activations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    session_hash TEXT,
    task_id TEXT,
    turn INTEGER,
    skill TEXT NOT NULL,
    category TEXT,
    score REAL,
    level TEXT,
    injected INTEGER DEFAULT 0,
    tokens INTEGER DEFAULT 0,
    shadow INTEGER DEFAULT 0,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_activations_session ON activations(session_hash, skill);
CREATE INDEX IF NOT EXISTS idx_activations_skill ON activations(skill, created);
CREATE TABLE IF NOT EXISTS outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    session_hash TEXT,
    task_id TEXT,
    skill TEXT,
    category TEXT,
    outcome TEXT,
    success INTEGER,
    verified INTEGER,
    retries INTEGER DEFAULT 0,
    tool_errors INTEGER DEFAULT 0,
    corrections INTEGER DEFAULT 0,
    turns INTEGER DEFAULT 0,
    wall_ms INTEGER DEFAULT 0,
    baseline INTEGER DEFAULT 0,
    contribution REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_outcomes_skill ON outcomes(skill, created);
CREATE INDEX IF NOT EXISTS idx_outcomes_task ON outcomes(task_id);
CREATE TABLE IF NOT EXISTS coactivation_edges (
    a TEXT NOT NULL,
    b TEXT NOT NULL,
    weight REAL DEFAULT 0,
    observations INTEGER DEFAULT 0,
    updated REAL,
    PRIMARY KEY (a, b)
);
CREATE TABLE IF NOT EXISTS promotions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    skill TEXT,
    kind TEXT,
    action TEXT,
    confidence REAL,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS overrides (
    skill TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    turns INTEGER DEFAULT 0,
    ts TEXT,
    created REAL
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    category TEXT,
    name TEXT NOT NULL,
    value REAL
);
CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name, created);
"""

_LEARNED_TABLES = ("activations", "outcomes", "coactivation_edges", "promotions", "metrics")
_MAX_TEXT = 200


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_path() -> Path:
    try:
        from hermes_constants import get_hermes_home

        base = Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        base = Path.home() / ".hermes"
    return base / "skills" / ".adaptive.db"


def hash_id(value: str) -> str:
    """Stable, non-reversible id for a session or task (stored values are hashes)."""
    return hashlib.sha256(str(value or "").encode("utf-8", "replace")).hexdigest()[:16]


def _clean(value: Any) -> str:
    """Redact and truncate a short label before storing it."""
    text = "" if value is None else str(value)
    text = text.replace("\x00", "")[:_MAX_TEXT]
    try:
        from agent.redact import redact_sensitive_text

        return redact_sensitive_text(text)
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        return text


@dataclass(frozen=True)
class OutcomeRow:
    skill: str
    category: str
    success: Optional[int]
    verified: int
    retries: int
    tool_errors: int
    corrections: int
    turns: int
    baseline: int
    contribution: float
    created: float
    task_id: str
    session_hash: str


class AdaptiveStore:
    """Durable store.  Construction opens the file; mode ``off`` never gets here."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path else default_path()
        self.available = False
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=10000)
        self._writer: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._write_lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
            self.available = True
            self._start_writer()
        except Exception as exc:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            logger.warning("adaptive skills store unavailable (%s); controller stays in-memory", exc)
            self.available = False

    # -- schema -------------------------------------------------------------
    def _initialize(self) -> None:
        key = str(self.path.resolve())
        with _MIGRATION_LOCK:
            if key in _MIGRATED:
                return
            conn = self._connect()
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version < SCHEMA_VERSION:
                    conn.executescript(_SCHEMA)
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    conn.commit()
            finally:
                conn.close()
            _MIGRATED.add(key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.row_factory = sqlite3.Row
        return conn

    # -- writer thread ------------------------------------------------------
    def _start_writer(self) -> None:
        if self._writer and self._writer.is_alive():
            return
        self._stopping.clear()
        self._writer = threading.Thread(target=self._drain, name="adaptive-skills-store", daemon=True)
        self._writer.start()

    def _drain(self) -> None:
        while not self._stopping.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                item()
            except Exception:
                logger.debug("adaptive store async write failed", exc_info=True)

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait until queued writes have landed (tests, reset, shutdown)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.empty():
                time.sleep(0.02)
                if self._queue.empty():
                    return True
            time.sleep(0.01)
        return self._queue.empty()

    def close(self) -> None:
        try:
            self.drain()
            self._stopping.set()
            self._queue.put_nowait(None)  # type: ignore[arg-type]  # sentinel
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn  # health: allow S110 -- optional subsystem must degrade to off, never alter a turn
            pass

    # -- primitives ---------------------------------------------------------
    def _submit(self, fn, *, synchronous: bool = False) -> None:
        if not self.available:
            return
        if synchronous:
            try:
                with self._write_lock:
                    fn()
            except Exception as exc:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
                logger.warning("adaptive store sync write failed: %s", exc)
            return
        try:
            self._queue.put_nowait(fn)
        except queue.Full:
            logger.debug("adaptive store queue full; dropping write")

    def _insert(self, sql: str, params: Iterable[Any]) -> None:
        conn = self._connect()
        try:
            conn.execute(sql, tuple(params))
            conn.commit()
        finally:
            conn.close()

    def query(self, sql: str, params: Iterable[Any] = ()) -> List[sqlite3.Row]:
        if not self.available:
            return []
        conn = self._connect()
        try:
            return list(conn.execute(sql, tuple(params)).fetchall())
        except Exception:
            logger.debug("adaptive store read failed", exc_info=True)
            return []
        finally:
            conn.close()

    def count(self, table: str) -> int:
        if table not in _LEARNED_TABLES + ("mode_state", "overrides"):
            raise ValueError(f"unknown table {table!r}")
        rows = self.query(f"SELECT COUNT(*) AS n FROM {table}")
        return int(rows[0]["n"]) if rows else 0

    # -- writes -------------------------------------------------------------
    def set_state(self, key: str, value: Any) -> None:
        payload = json.dumps(value, default=str)

        def _write() -> None:
            self._insert(
                "INSERT INTO mode_state (key, value, updated) VALUES (?,?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
                (_clean(key), payload, time.time()),
            )

        self._submit(_write, synchronous=True)

    def get_state(self, key: str, default: Any = None) -> Any:
        rows = self.query("SELECT value FROM mode_state WHERE key=?", (_clean(key),))
        if not rows:
            return default
        try:
            return json.loads(rows[0]["value"])
        except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
            return default

    def record_activation(self, payload: Dict[str, Any], *, synchronous: bool = False) -> None:
        def _write() -> None:
            self._insert(
                "INSERT INTO activations (ts, created, session_hash, task_id, turn, skill, category,"
                " score, level, injected, tokens, shadow, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    _utc(), time.time(), _clean(payload.get("session_hash")),
                    _clean(payload.get("task_id")), int(payload.get("turn") or 0),
                    _clean(payload.get("skill")), _clean(payload.get("category")),
                    float(payload.get("score") or 0.0), _clean(payload.get("level")),
                    int(bool(payload.get("injected"))), int(payload.get("tokens") or 0),
                    int(bool(payload.get("shadow"))), _clean(payload.get("reason")),
                ),
            )

        self._submit(_write, synchronous=synchronous)

    def record_outcome(self, payload: Dict[str, Any], *, synchronous: bool = False) -> None:
        def _write() -> None:
            self._insert(
                "INSERT INTO outcomes (ts, created, session_hash, task_id, skill, category, outcome,"
                " success, verified, retries, tool_errors, corrections, turns, wall_ms, baseline,"
                " contribution) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    _utc(), time.time(), _clean(payload.get("session_hash")),
                    _clean(payload.get("task_id")), _clean(payload.get("skill")),
                    _clean(payload.get("category")), _clean(payload.get("outcome")),
                    None if payload.get("success") is None else int(bool(payload.get("success"))),
                    int(bool(payload.get("verified"))), int(payload.get("retries") or 0),
                    int(payload.get("tool_errors") or 0), int(payload.get("corrections") or 0),
                    int(payload.get("turns") or 0), int(payload.get("wall_ms") or 0),
                    int(bool(payload.get("baseline"))), float(payload.get("contribution") or 0.0),
                ),
            )

        self._submit(_write, synchronous=synchronous)

    def record_metric(self, name: str, value: float, category: str = "") -> None:
        def _write() -> None:
            self._insert(
                "INSERT INTO metrics (ts, created, category, name, value) VALUES (?,?,?,?,?)",
                (_utc(), time.time(), _clean(category), _clean(name), float(value)),
            )

        self._submit(_write)

    def record_promotion(self, payload: Dict[str, Any], *, synchronous: bool = True) -> None:
        def _write() -> None:
            self._insert(
                "INSERT INTO promotions (ts, created, skill, kind, action, confidence, reason)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    _utc(), time.time(), _clean(payload.get("skill")), _clean(payload.get("kind")),
                    _clean(payload.get("action")), float(payload.get("confidence") or 0.0),
                    _clean(payload.get("reason")),
                ),
            )

        self._submit(_write, synchronous=synchronous)

    def bump_edge(self, a: str, b: str, *, delta: float = 0.1) -> None:
        a, b = sorted((_clean(a), _clean(b)))
        if not a or not b or a == b:
            return

        def _write() -> None:
            self._insert(
                "INSERT INTO coactivation_edges (a, b, weight, observations, updated)"
                " VALUES (?,?,?,?,?) ON CONFLICT(a, b) DO UPDATE SET"
                " weight=MIN(1.0, coactivation_edges.weight + excluded.weight),"
                " observations=coactivation_edges.observations + 1, updated=excluded.updated",
                (a, b, float(delta), 1, time.time()),
            )

        self._submit(_write)

    def edge_weight(self, a: str, b: str) -> float:
        a, b = sorted((_clean(a), _clean(b)))
        rows = self.query("SELECT weight FROM coactivation_edges WHERE a=? AND b=?", (a, b))
        return float(rows[0]["weight"]) if rows else 0.0

    # -- overrides ----------------------------------------------------------
    def set_override(self, skill: str, action: str, turns: int = 0) -> None:
        def _write() -> None:
            self._insert(
                "INSERT INTO overrides (skill, action, turns, ts, created) VALUES (?,?,?,?,?)"
                " ON CONFLICT(skill) DO UPDATE SET action=excluded.action, turns=excluded.turns,"
                " ts=excluded.ts, created=excluded.created",
                (_clean(skill), _clean(action), int(turns or 0), _utc(), time.time()),
            )

        self._submit(_write, synchronous=True)

    def clear_override(self, skill: str) -> None:
        def _write() -> None:
            self._insert("DELETE FROM overrides WHERE skill=?", (_clean(skill),))

        self._submit(_write, synchronous=True)

    def overrides(self) -> Dict[str, Dict[str, Any]]:
        return {
            str(row["skill"]): {"action": str(row["action"]), "turns": int(row["turns"] or 0)}
            for row in self.query("SELECT skill, action, turns FROM overrides")
        }

    # -- reads used by the controller and learning -------------------------
    def session_skill_states(self, session_hash: str) -> Dict[str, Tuple[str, int]]:
        """``skill -> (last level, ever injected)`` for this session (dedupe aid)."""
        rows = self.query(
            "SELECT skill, level, MAX(injected) AS injected FROM activations"
            " WHERE session_hash=? GROUP BY skill",
            (_clean(session_hash),),
        )
        return {str(row["skill"]): (str(row["level"] or ""), int(row["injected"] or 0)) for row in rows}

    def injected_names(self, session_hash: str) -> set[str]:
        return {
            str(row["skill"])
            for row in self.query(
                "SELECT DISTINCT skill FROM activations WHERE session_hash=? AND injected=1",
                (_clean(session_hash),),
            )
        }

    def mark_seen(self, session_hash: str, task_id: str) -> None:
        """Record that a task was scored — the shadow baseline counts tasks, not loads."""
        self.set_state(f"seen:{_clean(session_hash)}:{_clean(task_id)}", time.time())

    def task_count(self) -> int:
        rows = self.query("SELECT COUNT(*) AS n FROM mode_state WHERE key LIKE 'seen:%'")
        return int(rows[0]["n"]) if rows else 0

    def activation_count(self, skill: str, *, injected_only: bool = False) -> int:
        sql = "SELECT COUNT(*) AS n FROM activations WHERE skill=?"
        if injected_only:
            sql += " AND injected=1"
        rows = self.query(sql, (_clean(skill),))
        return int(rows[0]["n"]) if rows else 0

    def outcome_rows(self, skill: str, limit: Optional[int] = None) -> List[OutcomeRow]:
        sql = "SELECT * FROM outcomes WHERE skill=? ORDER BY created DESC"
        params: List[Any] = [_clean(skill)]
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self.query(sql, params)
        return [
            OutcomeRow(
                skill=str(row["skill"]), category=str(row["category"] or ""),
                success=None if row["success"] is None else bool(row["success"]),
                verified=int(row["verified"] or 0),
                retries=int(row["retries"] or 0), tool_errors=int(row["tool_errors"] or 0),
                corrections=int(row["corrections"] or 0), turns=int(row["turns"] or 0),
                baseline=int(row["baseline"] or 0), contribution=float(row["contribution"] or 0.0),
                created=float(row["created"]),
                task_id=str(row["task_id"] or ""), session_hash=str(row["session_hash"] or ""),
            )
            for row in rows
        ]

    def metric_sum(self, name: str, category: str = "") -> float:
        sql = "SELECT COALESCE(SUM(value), 0) AS total FROM metrics WHERE name=?"
        params: List[Any] = [_clean(name)]
        if category:
            sql += " AND category=?"
            params.append(_clean(category))
        rows = self.query(sql, params)
        return float(rows[0]["total"]) if rows else 0.0

    # -- maintenance --------------------------------------------------------
    def backup(self, suffix: Optional[str] = None) -> Optional[Path]:
        """Consistent copy of the database (used before reset)."""
        if not self.available:
            return None
        self.drain()
        stamp = suffix or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = self.path.with_name(f"{self.path.name}.bak-{stamp}")
        conn = self._connect()
        try:
            dest = sqlite3.connect(str(target))
            try:
                conn.backup(dest)
                dest.commit()
            finally:
                dest.close()
        finally:
            conn.close()
        return target

    def clear_learned(self) -> None:
        """Delete learned signal; keeps ``overrides`` and ``mode_state``."""
        def _write() -> None:
            conn = self._connect()
            try:
                for table in _LEARNED_TABLES:
                    conn.execute(f"DELETE FROM {table}")
                # The shadow baseline is learned state too: a reset starts it over.
                conn.execute("DELETE FROM mode_state WHERE key LIKE 'seen:%'")
                conn.commit()
            finally:
                conn.close()

        self._submit(_write, synchronous=True)


def open_store(path: Optional[Path | str] = None) -> Optional[AdaptiveStore]:
    """A store, or ``None`` when SQLite is unavailable — callers degrade, never fail."""
    try:
        store = AdaptiveStore(path)
        return store if store.available else None
    except Exception:
        logger.debug("adaptive store open failed", exc_info=True)
        return None
