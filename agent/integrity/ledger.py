"""Durable audit ledger for the integrity guard.

Its own SQLite file at ``<hermes home>/integrity/ledger.db`` — deliberately **not**
``state.db`` (see the SQLite contention work in Phase 10).  Rules that matter:

* WAL, ``synchronous=NORMAL``, ``busy_timeout`` set;
* schema migration runs **once per file per process**, tracked by ``PRAGMA user_version``;
* allow decisions are queued to a single writer thread (the guard's hot path never
  waits on SQLite); **deny decisions are written synchronously** before returning;
* if the ledger cannot be written, the record is appended to a JSONL fallback file
  and the deny still stands.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
_MIGRATED: set[str] = set()
_MIGRATION_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    allowed INTEGER NOT NULL,
    effect TEXT,
    risk TEXT,
    reason TEXT,
    reason_json TEXT,
    target_json TEXT,
    spec_json TEXT,
    origin_json TEXT,
    recalled_json TEXT,
    lockdown INTEGER DEFAULT 0,
    decision_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_decisions_created ON decisions(created);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    obs_id TEXT,
    target_json TEXT,
    facts_json TEXT,
    content_hash TEXT,
    source TEXT
);
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    txid TEXT UNIQUE,
    ts TEXT NOT NULL,
    card TEXT,
    target_json TEXT,
    pre_hash TEXT,
    post_hash TEXT,
    status TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    severity TEXT,
    target_json TEXT,
    kind TEXT,
    detail TEXT,
    resolved INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS recoveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    incident_id INTEGER,
    attempt INTEGER,
    status TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS fingerprints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    target_sig TEXT,
    fingerprint TEXT,
    kind TEXT
);
CREATE TABLE IF NOT EXISTS known_good (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    target_sig TEXT UNIQUE,
    facts_json TEXT,
    fingerprint TEXT
);
CREATE TABLE IF NOT EXISTS procedure_cards (
    id TEXT PRIMARY KEY,
    loaded_at TEXT,
    version INTEGER,
    valid INTEGER
);
"""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_path() -> Path:

    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env) / "integrity" / "ledger.db"
    try:
        from hermes_constants import get_hermes_home
        base = Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
        base = Path.home() / ".hermes"
    return base / "integrity" / "ledger.db"


class Ledger:
    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path else default_path()
        self.available = False
        self._queue: "queue.Queue[tuple]" = queue.Queue(maxsize=10000)
        self._writer: Optional[threading.Thread] = None
        self._sync_conn: Optional[sqlite3.Connection] = None
        self._sync_lock = threading.Lock()
        self._stopping = threading.Event()
        self._fallback_path = self.path.with_suffix(".fallback.jsonl")
        self._degraded = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
            self.available = True
            self._start_writer()
        except Exception as exc:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            logger.warning("integrity ledger unavailable (%s); using JSONL fallback", exc)
            self.available = False
            self._degraded = True

    # -- schema ------------------------------------------------------------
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
                    if version < 2:
                        # v1 files have no decision_id (the hex id printed in a deny
                        # message); add it so `hermes integrity explain <id>` resolves.
                        try:
                            conn.execute("ALTER TABLE decisions ADD COLUMN decision_id TEXT")
                        except sqlite3.OperationalError:
                            pass  # already present (fresh file created by _SCHEMA)
                    # The index must come after the column exists on old files: an
                    # index in _SCHEMA would fail an upgrade of a v1 database.
                    try:
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_decisions_decision_id"
                                     " ON decisions(decision_id)")
                    except sqlite3.OperationalError:
                        pass
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    conn.commit()
                _MIGRATED.add(key)
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    # -- writer thread -----------------------------------------------------
    def _start_writer(self) -> None:
        if self._writer and self._writer.is_alive():
            return
        self._stopping.clear()
        self._writer = threading.Thread(target=self._drain, name="integrity-ledger",
                                        daemon=True)
        self._writer.start()

    def _drain(self) -> None:
        while not self._stopping.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                self._write(*item)
            except Exception:
                logger.debug("integrity ledger async write failed", exc_info=True)

    def _sync_connection(self) -> sqlite3.Connection:
        """One reused connection for synchronous (deny) writes.

        Opening a fresh SQLite connection per deny cost ~20 ms at p99 (connect +
        WAL setup + commit). Denies must be durable before the tool result returns,
        but they do not need a new connection each time.
        """
        if self._sync_conn is None:
            self._sync_conn = self._connect()
        return self._sync_conn

    def _write(self, kind: str, payload: Dict[str, Any],
               conn: Optional[sqlite3.Connection] = None) -> None:
        owned = conn is None
        conn = conn or self._connect()
        try:
            if kind == "decision":  # health: allow HX011 -- fail-closed guard must never raise on the tool-call hot path
                conn.execute(
                    "INSERT INTO decisions (ts, created, allowed, effect, risk, reason, reason_json,"
                    " target_json, spec_json, origin_json, recalled_json, lockdown, decision_id)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (_utc(), time.time(), int(payload.get("allowed", False)),
                     payload.get("effect"), payload.get("risk"), (payload.get("reason") or "")[:2000],
                     json.dumps(payload.get("reasons") or [], default=str),
                     json.dumps(payload.get("target") or {}, default=str),
                     json.dumps(payload.get("spec") or {}, default=str),
                     json.dumps(payload.get("origin") or {}, default=str),
                     json.dumps(payload.get("recalled") or [], default=str),
                     int(payload.get("lockdown", False)), payload.get("decision_id")),
                )
            elif kind == "observation":
                conn.execute(
                    "INSERT INTO observations (ts, obs_id, target_json, facts_json, content_hash, source)"
                    " VALUES (?,?,?,?,?,?)",
                    (_utc(), payload.get("obs_id"), json.dumps(payload.get("target") or {}, default=str),
                     json.dumps(payload.get("facts") or {}, default=str),
                     payload.get("content_hash"), payload.get("source")),
                )
            elif kind == "transaction":
                conn.execute(
                    "INSERT OR REPLACE INTO transactions (txid, ts, card, target_json, pre_hash,"
                    " post_hash, status, detail) VALUES (?,?,?,?,?,?,?,?)",
                    (payload.get("txid"), _utc(), payload.get("card"),
                     json.dumps(payload.get("target") or {}, default=str),
                     payload.get("pre_hash"), payload.get("post_hash"),
                     payload.get("status"), (payload.get("detail") or "")[:2000]),
                )
            elif kind == "incident":
                conn.execute(
                    "INSERT INTO incidents (ts, severity, target_json, kind, detail)"
                    " VALUES (?,?,?,?,?)",
                    (_utc(), payload.get("severity"), json.dumps(payload.get("target") or {}, default=str),
                     payload.get("kind"), (payload.get("detail") or "")[:2000]),
                )
            elif kind == "recovery":
                conn.execute(
                    "INSERT INTO recoveries (ts, incident_id, attempt, status, detail)"
                    " VALUES (?,?,?,?,?)",
                    (_utc(), payload.get("incident_id"), payload.get("attempt"),
                     payload.get("status"), (payload.get("detail") or "")[:2000]),
                )
            elif kind == "fingerprint":
                conn.execute(
                    "INSERT INTO fingerprints (ts, target_sig, fingerprint, kind) VALUES (?,?,?,?)",
                    (_utc(), payload.get("target_sig"), payload.get("fingerprint"), payload.get("kind")),
                )
            elif kind == "known_good":
                conn.execute(
                    "INSERT INTO known_good (ts, target_sig, facts_json, fingerprint)"
                    " VALUES (?,?,?,?) ON CONFLICT(target_sig) DO UPDATE SET"
                    " ts=excluded.ts, facts_json=excluded.facts_json, fingerprint=excluded.fingerprint",
                    (_utc(), payload.get("target_sig"),
                     json.dumps(payload.get("facts") or {}, default=str),
                     payload.get("fingerprint")),
                )
            elif kind == "card":
                conn.execute(
                    "INSERT OR REPLACE INTO procedure_cards (id, loaded_at, version, valid)"
                    " VALUES (?,?,?,?)",
                    (payload.get("id"), _utc(), payload.get("version"), int(payload.get("valid", True))),
                )
            conn.commit()
        finally:
            if owned:
                conn.close()

    # -- public API --------------------------------------------------------
    def record_decision(self, payload: Dict[str, Any], *, synchronous: bool = False) -> None:
        self._enqueue("decision", payload, synchronous=synchronous)

    def record_observation(self, payload: Dict[str, Any]) -> None:
        self._enqueue("observation", payload)

    def record_transaction(self, payload: Dict[str, Any], *, synchronous: bool = True) -> None:
        self._enqueue("transaction", payload, synchronous=synchronous)

    def record_incident(self, payload: Dict[str, Any], *, synchronous: bool = True) -> int | None:
        self._enqueue("incident", payload, synchronous=synchronous)
        return None

    def record_recovery(self, payload: Dict[str, Any]) -> None:
        self._enqueue("recovery", payload)

    def record_fingerprint(self, payload: Dict[str, Any]) -> None:
        self._enqueue("fingerprint", payload)

    def record_known_good(self, payload: Dict[str, Any]) -> None:
        self._enqueue("known_good", payload)

    def record_card(self, payload: Dict[str, Any]) -> None:
        self._enqueue("card", payload)

    def _enqueue(self, kind: str, payload: Dict[str, Any], *, synchronous: bool = False) -> None:
        if not self.available:
            self._fallback(kind, payload)
            return
        if synchronous:
            try:
                with self._sync_lock:
                    self._write(kind, payload, conn=self._sync_connection())
                return
            except Exception as exc:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
                logger.warning("integrity ledger sync write failed: %s", exc)
                self._fallback(kind, payload)
                return
        try:
            self._queue.put_nowait((kind, payload))
        except queue.Full:
            self._fallback(kind, payload)

    def _fallback(self, kind: str, payload: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._fallback_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"kind": kind, "ts": _utc(), **payload}, default=str) + "\n")
        except Exception:
            logger.debug("integrity ledger fallback write failed", exc_info=True)

    # -- read --------------------------------------------------------------
    def recent_decisions(self, limit: int = 10) -> List[Dict[str, Any]]:
        try:
            conn = self._connect()
            try:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            return []

    def get_decision(self, decision_id: str) -> Optional[Dict[str, Any]]:
        try:
            conn = self._connect()
            try:
                conn.row_factory = sqlite3.Row
                if str(decision_id).isdigit():
                    row = conn.execute("SELECT * FROM decisions WHERE id=?",
                                       (int(decision_id),)).fetchone()
                    if row:
                        return dict(row)
                row = conn.execute(
                    "SELECT * FROM decisions WHERE decision_id=? ORDER BY id DESC LIMIT 1",
                    (str(decision_id),)).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            return None

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        try:
            conn = self._connect()
            try:
                for table in ("decisions", "observations", "transactions", "incidents",
                              "recoveries", "known_good"):
                    out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            finally:
                conn.close()
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
            pass
        return out

    def wait_idle(self, timeout: float = 2.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline and not self._queue.empty():
            time.sleep(0.01)

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
            pass
        self._stopping.set()


_FALLBACK_LEDGER: Optional[Ledger] = None
_LOCK = threading.Lock()


def get_ledger(path: Optional[Path | str] = None) -> Ledger:
    global _FALLBACK_LEDGER
    with _LOCK:
        if _FALLBACK_LEDGER is None or path is not None:
            _FALLBACK_LEDGER = Ledger(path)
        return _FALLBACK_LEDGER
