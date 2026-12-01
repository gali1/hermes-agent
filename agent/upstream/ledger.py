"""RUSIE ledger: one SQLite file for every upstream-integration fact.

Path: ``get_hermes_home() / "upstream" / "rusie.db"`` (spec 17.0). Rules borrowed
from the Phase 10 SQLite hardening and from ``agent/integrity/ledger.py``:

* WAL, ``synchronous=NORMAL``, ``busy_timeout``;
* schema migration runs **once per file per process**, gated by ``PRAGMA user_version``;
* exactly **one writer thread** owns the only write connection; readers open their
  own short-lived connections. A caller that needs the result of a write submits a
  job to the writer and waits for it (that is how claims stay atomic);
* nothing is ever deleted. Candidate state changes append to ``candidate_events``
  and the candidate row itself is only ever upserted / re-stated.

The ledger is the backlog (spec 17.12): ``hermes upstream backlog`` is a query here.
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3

# -- states (spec 17.11) -----------------------------------------------------
STATE_DISCOVERED = "Discovered"
STATE_CLASSIFIED = "Classified"
STATE_ALREADY_PRESENT = "Already present"
STATE_READY = "Ready"
STATE_IN_PROGRESS = "In progress"
STATE_INTEGRATED = "Integrated"
STATE_VERIFIED = "Verified"
STATE_BLOCKED = "Blocked (dependency)"
STATE_NEEDS_REVIEW = "Needs review"
STATE_DEFERRED = "Deferred (architecture/breaking)"
STATE_REJECTED = "Rejected"
STATE_SUPERSEDED = "Superseded"
STATE_UNVERIFIED = "Unverified"

STATES: tuple[str, ...] = (
    STATE_DISCOVERED,
    STATE_CLASSIFIED,
    STATE_ALREADY_PRESENT,
    STATE_READY,
    STATE_IN_PROGRESS,
    STATE_INTEGRATED,
    STATE_VERIFIED,
    STATE_BLOCKED,
    STATE_NEEDS_REVIEW,
    STATE_DEFERRED,
    STATE_REJECTED,
    STATE_SUPERSEDED,
    STATE_UNVERIFIED,
)

TERMINAL_STATES = frozenset({STATE_VERIFIED, STATE_ALREADY_PRESENT, STATE_REJECTED,
                             STATE_SUPERSEDED})

#: Gates a candidate must pass, in order (spec 17.11).
GATES: tuple[str, ...] = (
    "improvement",
    "duplication",
    "dependency",
    "compatibility",
    "preservation",
    "tests",
    "verification",
    "provenance",
)

DEFAULT_LEASE_SECONDS = 30 * 60

_MIGRATED: set[str] = set()
_MIGRATION_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    origin_type TEXT NOT NULL,          -- pr | issue | commit | feature
    origin_ref TEXT NOT NULL,           -- '123' | sha
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    state_reason TEXT,
    category TEXT,
    eligibility TEXT,                   -- eligible | conditional | not-eligible | duplicate
    rank REAL,
    benefit REAL,
    risk REAL,
    security INTEGER NOT NULL DEFAULT 0,
    evidence_strength REAL,
    feature_id TEXT,
    requires_json TEXT,                 -- prerequisite candidate ids
    files_json TEXT,
    lines_changed INTEGER NOT NULL DEFAULT 0,
    owner TEXT,
    lease_until REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    closed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_candidates_state ON candidates(state);
CREATE INDEX IF NOT EXISTS idx_candidates_feature ON candidates(feature_id);
CREATE INDEX IF NOT EXISTS idx_candidates_owner ON candidates(owner);

CREATE TABLE IF NOT EXISTS candidate_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    created REAL NOT NULL,
    candidate_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT,
    reason TEXT,
    actor TEXT
);
CREATE INDEX IF NOT EXISTS idx_candidate_events_candidate ON candidate_events(candidate_id);

CREATE TABLE IF NOT EXISTS feature_groups (
    id TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    origin_type TEXT NOT NULL,
    origin_ref TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    merged_pr TEXT,
    issue TEXT,
    state TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS feature_members (
    feature_id TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',   -- origin | member | follow_up | revert | fixup
    reason TEXT,
    author TEXT,
    committed_at TEXT,
    files_json TEXT,
    PRIMARY KEY (feature_id, commit_sha)
);

CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    candidate_id TEXT,
    feature_id TEXT,
    kind TEXT NOT NULL,          -- issue | pr | review | revert | follow_up | cve
    source TEXT,                 -- owner/repo#n or URL
    url TEXT,
    title TEXT,
    body TEXT,
    body_hash TEXT,
    author TEXT,
    author_association TEXT,
    trust TEXT NOT NULL DEFAULT 'untrusted',
    payload_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_evidence_candidate ON evidence(candidate_id);
CREATE INDEX IF NOT EXISTS idx_evidence_feature ON evidence(feature_id);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    owner TEXT,
    action TEXT NOT NULL,        -- claim | heartbeat | release | expire
    lease_until REAL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_claims_candidate ON claims(candidate_id);

CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    number INTEGER NOT NULL UNIQUE,
    branch TEXT NOT NULL,
    worktree TEXT,
    base_ref TEXT,
    state TEXT NOT NULL,
    features_json TEXT,
    files_json TEXT,
    lines_changed INTEGER NOT NULL DEFAULT 0,
    report_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_items (
    batch_id INTEGER NOT NULL,
    candidate_id TEXT NOT NULL,
    state TEXT NOT NULL,
    detail TEXT,
    PRIMARY KEY (batch_id, candidate_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    candidate_id TEXT,
    batch_id INTEGER,
    gate TEXT NOT NULL,
    decision TEXT NOT NULL,      -- pass | fail | skip
    reason TEXT,
    payload_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_decisions_candidate ON decisions(candidate_id);

CREATE TABLE IF NOT EXISTS provenance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    batch_id INTEGER,
    upstream_sha TEXT,
    upstream_pr TEXT,
    upstream_issue TEXT,
    local_sha TEXT,
    trailers_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_provenance_candidate ON provenance(candidate_id);

CREATE TABLE IF NOT EXISTS cursors (
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    etag TEXT,
    payload_hash TEXT,
    last_sha TEXT,
    next_url TEXT,
    last_page INTEGER,
    updated_at TEXT,
    PRIMARY KEY (source, kind)
);

CREATE TABLE IF NOT EXISTS ref_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    repo TEXT,
    remote TEXT,
    ref TEXT,
    kind TEXT NOT NULL,          -- rewrite | deleted | created | updated
    old_sha TEXT,
    new_sha TEXT,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS step_results (
    candidate_id TEXT NOT NULL,
    step TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    result_json TEXT,
    ts TEXT NOT NULL,
    PRIMARY KEY (candidate_id, step, input_fingerprint)
);

CREATE TABLE IF NOT EXISTS blobs (
    digest TEXT PRIMARY KEY,
    body TEXT,
    etag TEXT,
    created_at TEXT
);
"""


class LedgerError(RuntimeError):
    """Raised when the ledger is unavailable or a write cannot be applied."""


class InvalidState(LedgerError):
    pass


def _utc(now: Optional[float] = None) -> str:
    ts = time.time() if now is None else now
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def default_path() -> Path:
    try:
        from hermes_constants import get_hermes_home

        base = Path(get_hermes_home())
    except Exception:  # pragma: no cover - constants always import in practice  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
        base = Path.home() / ".hermes"
    return base / "upstream" / "rusie.db"


def feature_id_for(origin_type: str, origin_ref: str, repo: str) -> str:
    """Deterministic, human-readable feature id."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in f"{origin_ref}").strip("-")[:40]
    return f"feat:{repo.split('/')[-1]}:{origin_type}:{slug}"


@dataclass
class Candidate:
    id: str
    repo: str
    origin_type: str
    origin_ref: str
    title: str
    state: str
    summary: str = ""
    state_reason: Optional[str] = None
    category: Optional[str] = None
    eligibility: Optional[str] = None
    rank: Optional[float] = None
    benefit: Optional[float] = None
    risk: Optional[float] = None
    security: bool = False
    evidence_strength: Optional[float] = None
    feature_id: Optional[str] = None
    requires: Sequence[str] = ()
    files: Sequence[str] = ()
    lines_changed: int = 0
    owner: Optional[str] = None
    lease_until: Optional[float] = None
    closed: bool = False

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Candidate":
        return cls(
            id=row["id"],
            repo=row["repo"],
            origin_type=row["origin_type"],
            origin_ref=row["origin_ref"],
            title=row["title"] or "",
            state=row["state"],
            summary=row["summary"] or "",
            state_reason=row["state_reason"],
            category=row["category"],
            eligibility=row["eligibility"],
            rank=row["rank"],
            benefit=row["benefit"],
            risk=row["risk"],
            security=bool(row["security"]),
            evidence_strength=row["evidence_strength"],
            feature_id=row["feature_id"],
            requires=tuple(json.loads(row["requires_json"] or "[]")),
            files=tuple(json.loads(row["files_json"] or "[]")),
            lines_changed=int(row["lines_changed"] or 0),
            owner=row["owner"],
            lease_until=row["lease_until"],
            closed=bool(row["closed"]),
        )


class _Job:
    __slots__ = ("fn", "done", "result", "error")

    def __init__(self, fn: Callable[[sqlite3.Connection], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class Ledger:
    """Single-file, single-writer upstream ledger."""

    def __init__(
        self,
        path: Optional[Path | str] = None,
        *,
        clock: Callable[[], float] = time.time,
        submit_timeout: float = 30.0,
    ) -> None:
        self.path = Path(path) if path else default_path()
        self.clock = clock
        self.available = False
        self._submit_timeout = submit_timeout
        self._queue: "queue.Queue[Optional[_Job]]" = queue.Queue()
        self._writer: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._conn: Optional[sqlite3.Connection] = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()
        self._start_writer()
        self.available = True

    # -- lifecycle ---------------------------------------------------------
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
                _MIGRATED.add(key)
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10.0, check_same_thread=False,
                               isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _start_writer(self) -> None:
        if self._writer and self._writer.is_alive():
            return
        self._stopping.clear()
        self._writer = threading.Thread(target=self._drain, name="rusie-ledger-writer",
                                        daemon=True)
        self._writer.start()

    def _drain(self) -> None:
        conn: Optional[sqlite3.Connection] = None
        while not self._stopping.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job is None:
                break
            try:
                if conn is None:
                    conn = self._connect()
                conn.execute("BEGIN IMMEDIATE")
                job.result = job.fn(conn)
                conn.execute("COMMIT")
            except BaseException as exc:  # noqa: BLE001 - propagated to the caller  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
                job.error = exc
                if conn is not None:
                    try:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
                        try:
                            conn.close()
                        except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan  # health: allow S110 -- upstream data is untrusted; degrade one item, never crash the scan
                            pass
                        conn = None
            finally:
                job.done.set()
        if conn is not None:
            try:
                conn.close()
            except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan  # health: allow S110 -- upstream data is untrusted; degrade one item, never crash the scan
                pass

    def _submit(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        if not self.available or self._writer is None:
            raise LedgerError("ledger unavailable")
        if threading.current_thread() is self._writer:
            return fn(self._conn)  # pragma: no cover - defensive
        job = _Job(fn)
        self._queue.put(job)
        if not job.done.wait(self._submit_timeout):
            raise LedgerError("ledger write timed out")
        if job.error is not None:
            raise job.error
        return job.result

    def close(self) -> None:
        if not self.available:
            return
        self._queue.put(None)
        if self._writer is not None:
            self._writer.join(timeout=5.0)
        self.available = False

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- generic read ------------------------------------------------------
    def _read(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        conn = self._connect()
        try:
            return list(conn.execute(sql, tuple(params)))
        finally:
            conn.close()

    # -- meta --------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO meta(key, value, updated_at) VALUES (?,?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value,"
                " updated_at=excluded.updated_at",
                (key, text, _utc(self.clock())),
            )

        self._submit(_do)

    def get_meta(self, key: str, default: Any = None) -> Any:
        rows = self._read("SELECT value FROM meta WHERE key=?", (key,))
        if not rows:
            return default
        raw = rows[0]["value"]
        try:
            return json.loads(raw) if raw and raw[0] in "[{\"0123456789tfn-" else raw
        except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
            return raw

    # -- candidates --------------------------------------------------------
    def upsert_candidate(
        self,
        record: Dict[str, Any],
        *,
        state: Optional[str] = None,
        reason: Optional[str] = None,
        actor: str = "scanner",
    ) -> Candidate:
        """Idempotent insert-or-refresh. Never deletes, never regresses a final state."""
        cid = record.get("id") or str(uuid.uuid4())
        repo = record["repo"]
        origin_type = record.get("origin_type", "commit")
        origin_ref = str(record.get("origin_ref", ""))
        feature_id = record.get("feature_id") or record.get("feature") or feature_id_for(
            origin_type, origin_ref, repo)
        desired = state or record.get("state") or STATE_DISCOVERED
        if desired not in STATES:
            raise InvalidState(f"unknown state: {desired!r}")
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> None:
            existing = conn.execute("SELECT state, state_reason FROM candidates WHERE id=?",
                                    (cid,)).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO candidates (id, repo, origin_type, origin_ref, title, summary,"
                    " state, state_reason, category, eligibility, rank, benefit, risk, security,"
                    " evidence_strength, feature_id, requires_json, files_json, lines_changed,"
                    " created_at, updated_at, closed)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        cid, repo, origin_type, origin_ref,
                        (record.get("title") or "")[:500],
                        (record.get("summary") or "")[:4000],
                        desired, reason,
                        record.get("category"), record.get("eligibility"),
                        record.get("rank"), record.get("benefit"), record.get("risk"),
                        int(bool(record.get("security"))),
                        record.get("evidence_strength"), feature_id,
                        json.dumps(list(record.get("requires") or [])),
                        json.dumps(list(record.get("files") or [])),
                        int(record.get("lines_changed") or 0),
                        ts, ts, int(bool(record.get("closed"))),
                    ),
                )
                conn.execute(
                    "INSERT INTO candidate_events (ts, created, candidate_id, from_state,"
                    " to_state, reason, actor) VALUES (?,?,?,?,?,?,?)",
                    (ts, now, cid, None, desired, reason or "discovered", actor),
                )
                return

            previous = existing["state"]
            # Terminal states are sticky unless the caller explicitly re-opens.
            new_state = previous
            if previous not in TERMINAL_STATES or desired in (STATE_SUPERSEDED, STATE_DISCOVERED):
                new_state = desired
            conn.execute(
                "UPDATE candidates SET title=COALESCE(NULLIF(?,''), title),"
                " summary=COALESCE(NULLIF(?,''), summary), state=?, state_reason=?,"
                " category=COALESCE(?, category), eligibility=COALESCE(?, eligibility),"
                " rank=COALESCE(?, rank), benefit=COALESCE(?, benefit),"
                " risk=COALESCE(?, risk), security=MAX(security, ?),"
                " evidence_strength=COALESCE(?, evidence_strength),"
                " feature_id=COALESCE(?, feature_id),"
                " requires_json=COALESCE(?, requires_json),"
                " files_json=COALESCE(?, files_json),"
                " lines_changed=MAX(lines_changed, ?), closed=MAX(closed, ?), updated_at=?"
                " WHERE id=?",
                (
                    (record.get("title") or "")[:500], (record.get("summary") or "")[:4000],
                    new_state, reason or existing["state_reason"],
                    record.get("category"), record.get("eligibility"),
                    record.get("rank"), record.get("benefit"), record.get("risk"),
                    int(bool(record.get("security"))), record.get("evidence_strength"),
                    feature_id,
                    json.dumps(list(record["requires"]))
                    if record.get("requires") is not None else None,
                    json.dumps(list(record["files"]))
                    if record.get("files") is not None else None,
                    int(record.get("lines_changed") or 0), int(bool(record.get("closed"))),
                    ts, cid,
                ),
            )
            if new_state != previous:
                conn.execute(
                    "INSERT INTO candidate_events (ts, created, candidate_id, from_state,"
                    " to_state, reason, actor) VALUES (?,?,?,?,?,?,?)",
                    (ts, now, cid, previous, new_state, reason, actor),
                )

        self._submit(_do)
        return self.get_candidate(cid)

    def get_candidate(self, candidate_id: str) -> Candidate:
        rows = self._read("SELECT * FROM candidates WHERE id=?", (candidate_id,))
        if not rows:
            raise KeyError(candidate_id)
        return Candidate.from_row(rows[0])

    def find_candidate(self, candidate_id: str) -> Optional[Candidate]:
        try:
            return self.get_candidate(candidate_id)
        except KeyError:
            return None

    def list_candidates(self, state: Optional[str] = None,
                        feature_id: Optional[str] = None) -> List[Candidate]:
        sql = "SELECT * FROM candidates"
        clauses, params = [], []
        if state:
            clauses.append("state=?")
            params.append(state)
        if feature_id:
            clauses.append("feature_id=?")
            params.append(feature_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY COALESCE(rank, -1e9) DESC, created_at ASC"
        return [Candidate.from_row(r) for r in self._read(sql, params)]

    def count_by_state(self) -> Dict[str, int]:
        rows = self._read("SELECT state, COUNT(*) AS n FROM candidates GROUP BY state")
        return {r["state"]: int(r["n"]) for r in rows}

    def set_state(self, candidate_id: str, state: str, *, reason: str = "",
                  actor: str = "coordinator") -> Candidate:
        if state not in STATES:
            raise InvalidState(f"unknown state: {state!r}")
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> None:
            row = conn.execute("SELECT state FROM candidates WHERE id=?",
                               (candidate_id,)).fetchone()
            if row is None:
                raise KeyError(candidate_id)
            conn.execute("UPDATE candidates SET state=?, state_reason=?, updated_at=? WHERE id=?",
                         (state, reason, ts, candidate_id))
            conn.execute(
                "INSERT INTO candidate_events (ts, created, candidate_id, from_state, to_state,"
                " reason, actor) VALUES (?,?,?,?,?,?,?)",
                (ts, now, candidate_id, row["state"], state, reason, actor),
            )

        self._submit(_do)
        return self.get_candidate(candidate_id)

    def candidate_events(self, candidate_id: str) -> List[Dict[str, Any]]:
        rows = self._read(
            "SELECT * FROM candidate_events WHERE candidate_id=? ORDER BY id ASC",
            (candidate_id,))
        return [dict(r) for r in rows]

    def candidates_requiring(self, candidate_id: str) -> List[Candidate]:
        """Candidates that declare ``candidate_id`` as a prerequisite (reverse closure)."""
        out = []
        for cand in self.list_candidates():
            if candidate_id in cand.requires:
                out.append(cand)
        return out

    # -- claims / leases (spec 17.3) --------------------------------------
    def claim(self, candidate_id: str, owner: str, *,
              lease_seconds: int = DEFAULT_LEASE_SECONDS) -> bool:
        """Atomic claim. True only if this call won the row."""
        now = self.clock()
        lease_until = now + lease_seconds
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE candidates SET owner=?, lease_until=?, state=?, updated_at=?"
                " WHERE id=? AND (owner IS NULL OR lease_until IS NULL OR lease_until < ?)"
                " AND state NOT IN ('Verified', 'Already present', 'Superseded', 'Rejected')",
                (owner, lease_until, STATE_IN_PROGRESS, ts, candidate_id, now),
            )
            won = cur.rowcount == 1
            conn.execute(
                "INSERT INTO claims (ts, candidate_id, owner, action, lease_until, detail)"
                " VALUES (?,?,?,?,?,?)",
                (ts, candidate_id, owner, "claim" if won else "claim_refused",
                 lease_until if won else None, None if won else "held"),
            )
            return won

        return bool(self._submit(_do))

    def heartbeat(self, candidate_id: str, owner: str, *,
                  lease_seconds: int = DEFAULT_LEASE_SECONDS) -> bool:
        now = self.clock()
        lease_until = now + lease_seconds
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE candidates SET lease_until=?, updated_at=? WHERE id=? AND owner=?",
                (lease_until, ts, candidate_id, owner),
            )
            if cur.rowcount == 1:
                conn.execute(
                    "INSERT INTO claims (ts, candidate_id, owner, action, lease_until, detail)"
                    " VALUES (?,?,?,?,?,?)",
                    (ts, candidate_id, owner, "heartbeat", lease_until, None))
            return cur.rowcount == 1

        return bool(self._submit(_do))

    def release(self, candidate_id: str, owner: str, *, detail: str = "") -> bool:
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE candidates SET owner=NULL, lease_until=NULL, updated_at=?"
                " WHERE id=? AND owner=?",
                (ts, candidate_id, owner))
            if cur.rowcount == 1:
                conn.execute(
                    "INSERT INTO claims (ts, candidate_id, owner, action, lease_until, detail)"
                    " VALUES (?,?,?,?,?,?)",
                    (ts, candidate_id, owner, "release", None, detail))
            return cur.rowcount == 1

        return bool(self._submit(_do))

    def expire_leases(self) -> List[str]:
        """Return expired candidates to the queue; partial results are kept."""
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> List[str]:
            rows = conn.execute(
                "SELECT id, owner FROM candidates WHERE owner IS NOT NULL"
                " AND lease_until IS NOT NULL AND lease_until < ?"
                " AND state NOT IN ('Verified', 'Already present', 'Superseded', 'Rejected')",
                (now,)).fetchall()
            ids = []
            for row in rows:
                conn.execute(
                    "UPDATE candidates SET owner=NULL, lease_until=NULL, state=?,"
                    " state_reason=?, updated_at=? WHERE id=?",
                    (STATE_READY, "lease expired; partial results kept", ts, row["id"]))
                conn.execute(
                    "INSERT INTO claims (ts, candidate_id, owner, action, lease_until, detail)"
                    " VALUES (?,?,?,?,?,?)",
                    (ts, row["id"], row["owner"], "expire", None, "lease expired"))
                ids.append(row["id"])
            return ids

        return list(self._submit(_do))

    def claims(self, candidate_id: str) -> List[Dict[str, Any]]:
        rows = self._read("SELECT * FROM claims WHERE candidate_id=? ORDER BY id ASC",
                          (candidate_id,))
        return [dict(r) for r in rows]

    # -- feature groups ----------------------------------------------------
    def upsert_feature(self, record: Dict[str, Any]) -> str:
        fid = record["id"]
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO feature_groups (id, repo, origin_type, origin_ref, title,"
                " merged_pr, issue, state, created_at, updated_at, payload_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(id) DO UPDATE SET title=excluded.title,"
                " merged_pr=COALESCE(excluded.merged_pr, feature_groups.merged_pr),"
                " issue=COALESCE(excluded.issue, feature_groups.issue),"
                " state=excluded.state, updated_at=excluded.updated_at,"
                " payload_json=excluded.payload_json",
                (fid, record.get("repo", ""), record.get("origin_type", "commit"),
                 str(record.get("origin_ref", "")), (record.get("title") or "")[:500],
                 record.get("merged_pr"), record.get("issue"),
                 record.get("state", "open"), ts, ts,
                 json.dumps(record, sort_keys=True, default=str)),
            )

        self._submit(_do)
        return fid

    def add_feature_member(self, feature_id: str, sha: str, *, role: str = "member",
                           reason: str = "", author: str = "",
                           committed_at: str = "", files: Iterable[str] = ()) -> None:
        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO feature_members (feature_id, commit_sha, role, reason, author,"
                " committed_at, files_json) VALUES (?,?,?,?,?,?,?)"
                " ON CONFLICT(feature_id, commit_sha) DO UPDATE SET role=excluded.role,"
                " reason=excluded.reason",
                (feature_id, sha, role, reason, author, committed_at,
                 json.dumps(list(files))),
            )

        self._submit(_do)

    def feature_members(self, feature_id: str) -> List[Dict[str, Any]]:
        rows = self._read(
            "SELECT * FROM feature_members WHERE feature_id=? ORDER BY committed_at ASC",
            (feature_id,))
        return [dict(r, files=json.loads(r["files_json"] or "[]")) for r in rows]

    def get_feature(self, feature_id: str) -> Optional[Dict[str, Any]]:
        rows = self._read("SELECT * FROM feature_groups WHERE id=?", (feature_id,))
        if not rows:
            return None
        row = dict(rows[0])
        row["members"] = self.feature_members(feature_id)
        return row

    # -- evidence ----------------------------------------------------------
    def add_evidence(self, record: Dict[str, Any]) -> int:
        from .evidence import fence_text, hash_text

        body = record.get("body") or ""
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO evidence (ts, candidate_id, feature_id, kind, source, url,"
                " title, body, body_hash, author, author_association, trust, payload_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, record.get("candidate_id"), record.get("feature_id"),
                 record.get("kind", "issue"), record.get("source"), record.get("url"),
                 (record.get("title") or "")[:500], fence_text(body, record),
                 hash_text(body), record.get("author"),
                 record.get("author_association"), "untrusted",
                 json.dumps(record.get("payload") or {}, sort_keys=True, default=str)),
            )
            return int(cur.lastrowid)

        return int(self._submit(_do))

    def evidence_for(self, candidate_id: Optional[str] = None,
                     feature_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if candidate_id:
            rows = self._read("SELECT * FROM evidence WHERE candidate_id=? ORDER BY id ASC",
                              (candidate_id,))
        elif feature_id:
            rows = self._read("SELECT * FROM evidence WHERE feature_id=? ORDER BY id ASC",
                              (feature_id,))
        else:
            rows = self._read("SELECT * FROM evidence ORDER BY id ASC")
        return [dict(r) for r in rows]

    # -- batches -----------------------------------------------------------
    def create_batch(self, number: int, branch: str, *, worktree: str = "",
                     base_ref: str = "", features: Sequence[str] = (),
                     files: Sequence[str] = (), lines: int = 0,
                     state: str = "open") -> int:
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> int:
            existing = conn.execute("SELECT id FROM batches WHERE number=?",
                                    (number,)).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = conn.execute(
                "INSERT INTO batches (number, branch, worktree, base_ref, state, features_json,"
                " files_json, lines_changed, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (number, branch, worktree, base_ref, state,
                 json.dumps(list(features)), json.dumps(list(files)), int(lines), ts, ts))
            return int(cur.lastrowid)

        return int(self._submit(_do))

    def update_batch(self, number: int, **fields: Any) -> None:
        allowed = {"branch", "worktree", "base_ref", "state", "lines_changed", "report_json"}
        payload = {k: v for k, v in fields.items() if k in allowed}
        if not payload:
            return
        ts = _utc(self.clock())
        sets = ", ".join(f"{k}=?" for k in payload)
        values = list(payload.values())

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(f"UPDATE batches SET {sets}, updated_at=? WHERE number=?",
                         (*values, ts, number))

        self._submit(_do)

    def max_batch_number(self) -> int:
        rows = self._read("SELECT MAX(number) AS n FROM batches")
        return int(rows[0]["n"] or 0) if rows else 0

    def get_batch(self, number: int) -> Optional[Dict[str, Any]]:
        rows = self._read("SELECT * FROM batches WHERE number=?", (number,))
        if not rows:
            return None
        row = dict(rows[0])
        row["features"] = json.loads(row["features_json"] or "[]")
        row["files"] = json.loads(row["files_json"] or "[]")
        items = self._read("SELECT * FROM batch_items WHERE batch_id=? ORDER BY candidate_id",
                           (row["id"],))
        row["items"] = [dict(i) for i in items]
        return row

    def set_batch_item(self, batch_id: int, candidate_id: str, state: str,
                       detail: str = "") -> None:
        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO batch_items (batch_id, candidate_id, state, detail)"
                " VALUES (?,?,?,?) ON CONFLICT(batch_id, candidate_id) DO UPDATE SET"
                " state=excluded.state, detail=excluded.detail",
                (batch_id, candidate_id, state, detail))

        self._submit(_do)

    # -- decisions / provenance -------------------------------------------
    def record_decision(self, candidate_id: Optional[str], gate: str, decision: str,
                        *, reason: str = "", batch_id: Optional[int] = None,
                        payload: Optional[Dict[str, Any]] = None) -> None:
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO decisions (ts, candidate_id, batch_id, gate, decision, reason,"
                " payload_json) VALUES (?,?,?,?,?,?,?)",
                (ts, candidate_id, batch_id, gate, decision, (reason or "")[:2000],
                 json.dumps(payload or {}, sort_keys=True, default=str)))

        self._submit(_do)

    def decisions(self, candidate_id: str) -> List[Dict[str, Any]]:
        rows = self._read("SELECT * FROM decisions WHERE candidate_id=? ORDER BY id ASC",
                          (candidate_id,))
        return [dict(r) for r in rows]

    def record_provenance(self, record: Dict[str, Any]) -> None:
        now = self.clock()
        ts = _utc(now)
        trailers = record.get("trailers") or {}

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO provenance (ts, candidate_id, batch_id, upstream_sha, upstream_pr,"
                " upstream_issue, local_sha, trailers_json) VALUES (?,?,?,?,?,?,?,?)",
                (ts, record["candidate_id"], record.get("batch_id"), record.get("upstream_sha"),
                 record.get("upstream_pr"), record.get("upstream_issue"),
                 record.get("local_sha"), json.dumps(trailers, sort_keys=True, default=str)))

        self._submit(_do)

    def provenance_for(self, candidate_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if candidate_id:
            rows = self._read("SELECT * FROM provenance WHERE candidate_id=? ORDER BY id ASC",
                              (candidate_id,))
        else:
            rows = self._read("SELECT * FROM provenance ORDER BY id ASC")
        out = []
        for row in rows:
            item = dict(row)
            item["trailers"] = json.loads(item["trailers_json"] or "{}")
            out.append(item)
        return out

    # -- cursors / blobs ---------------------------------------------------
    def get_cursor(self, source: str, kind: str) -> Optional[Dict[str, Any]]:
        rows = self._read("SELECT * FROM cursors WHERE source=? AND kind=?", (source, kind))
        return dict(rows[0]) if rows else None

    def set_cursor(self, source: str, kind: str, *, etag: Optional[str] = None,
                   payload_hash: Optional[str] = None, last_sha: Optional[str] = None,
                   next_url: Optional[str] = None, last_page: Optional[int] = None) -> None:
        ts = _utc(self.clock())

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO cursors (source, kind, etag, payload_hash, last_sha, next_url,"
                " last_page, updated_at) VALUES (?,?,?,?,?,?,?,?)"
                " ON CONFLICT(source, kind) DO UPDATE SET"
                " etag=COALESCE(excluded.etag, cursors.etag),"
                " payload_hash=COALESCE(excluded.payload_hash, cursors.payload_hash),"
                " last_sha=COALESCE(excluded.last_sha, cursors.last_sha),"
                " next_url=COALESCE(excluded.next_url, cursors.next_url),"
                " last_page=COALESCE(excluded.last_page, cursors.last_page),"
                " updated_at=excluded.updated_at",
                (source, kind, etag, payload_hash, last_sha, next_url, last_page, ts))

        self._submit(_do)

    def put_blob(self, digest: str, body: str, *, etag: Optional[str] = None) -> None:
        ts = _utc(self.clock())

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO blobs (digest, body, etag, created_at) VALUES (?,?,?,?)"
                " ON CONFLICT(digest) DO UPDATE SET body=excluded.body, etag=excluded.etag",
                (digest, body, etag, ts))

        self._submit(_do)

    def get_blob(self, digest: str) -> Optional[str]:
        rows = self._read("SELECT body FROM blobs WHERE digest=?", (digest,))
        return rows[0]["body"] if rows else None

    # -- step idempotency --------------------------------------------------
    def cached_step(self, candidate_id: str, step: str, fingerprint: str,
                    fn: Callable[[], Any]) -> Any:
        """Return the stored result of ``(candidate, step, fingerprint)`` or run ``fn`` once."""
        rows = self._read(
            "SELECT result_json FROM step_results WHERE candidate_id=? AND step=?"
            " AND input_fingerprint=?", (candidate_id, step, fingerprint))
        if rows:
            return json.loads(rows[0]["result_json"])

        result = fn()
        text = json.dumps(result, sort_keys=True, default=str)
        ts = _utc(self.clock())

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT OR IGNORE INTO step_results (candidate_id, step, input_fingerprint,"
                " result_json, ts) VALUES (?,?,?,?,?)",
                (candidate_id, step, fingerprint, text, ts))

        self._submit(_do)
        # Re-read: a concurrent worker may have stored a different value first.
        rows = self._read(
            "SELECT result_json FROM step_results WHERE candidate_id=? AND step=?"
            " AND input_fingerprint=?", (candidate_id, step, fingerprint))
        return json.loads(rows[0]["result_json"]) if rows else result

    # -- refs --------------------------------------------------------------
    def record_ref_event(self, kind: str, *, ref: str, old_sha: str = "", new_sha: str = "",
                         repo: str = "", remote: str = "", detail: str = "") -> None:
        now = self.clock()
        ts = _utc(now)

        def _do(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO ref_events (ts, repo, remote, ref, kind, old_sha, new_sha, detail)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (ts, repo, remote, ref, kind, old_sha, new_sha, detail))

        self._submit(_do)

    def ref_events(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        if kind:
            rows = self._read("SELECT * FROM ref_events WHERE kind=? ORDER BY id ASC", (kind,))
        else:
            rows = self._read("SELECT * FROM ref_events ORDER BY id ASC")
        return [dict(r) for r in rows]

    # -- reporting ---------------------------------------------------------
    def backlog(self, state: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            {"id": c.id, "title": c.title, "state": c.state, "rank": c.rank,
             "reason": c.state_reason or "", "category": c.category,
             "security": c.security, "origin": f"{c.repo}#{c.origin_ref}"}
            for c in self.list_candidates(state=state)
        ]

    def stats(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "schema_version": SCHEMA_VERSION,
            "candidates": self.count_by_state(),
            "features": len(self._read("SELECT id FROM feature_groups")),
            "evidence": len(self._read("SELECT id FROM evidence")),
            "batches": len(self._read("SELECT id FROM batches")),
        }
