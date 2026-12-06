"""The execution guards read the whole runtime lineage in bounded statements, not two point reads per id.

``require_not_executing`` / ``require_idle`` must refuse exactly as the per-id probes did: same reason,
decided by the first busy id in the caller's order, with queued admissions still allowed and an id that
has no row still passable.  A lineage longer than one bind-variable chunk must stay identical and issue
one statement per table per chunk.
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._runtime_guards import require_not_executing

_SCHEMA = """
CREATE TABLE session_admissions (target_session_id TEXT, status TEXT);
CREATE TABLE worker_executions (session_id TEXT, status TEXT);
"""


class _Counting:
    def __init__(self, conn):
        self._conn = conn
        self.calls = 0

    def execute(self, sql, params=()):
        self.calls += 1
        return self._conn.execute(sql, params)


def _db(admissions=(), workers=()):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.executemany("INSERT INTO session_admissions VALUES (?,?)", admissions)
    conn.executemany("INSERT INTO worker_executions VALUES (?,?)", workers)
    return conn


def _per_id(conn, session_ids):
    """The per-id probes ``require_not_executing`` used to issue, kept as the reference."""
    for sid in session_ids:
        admissions = conn.execute(
            "SELECT status FROM session_admissions WHERE target_session_id=? AND status IN ('started','unknown')",
            (sid,)).fetchall()
        workers = conn.execute(
            "SELECT status FROM worker_executions WHERE session_id=? AND status IN ('registered','running','unknown')",
            (sid,)).fetchall()
        states = {row[0] for row in [*admissions, *workers]}
        if 'unknown' in states:
            raise AuthorityRefusal('unknown_execution')
        if states:
            raise AuthorityRefusal('session_busy')


def _outcome(fn, conn, ids):
    try:
        return ("ok", fn(conn, ids))
    except AuthorityRefusal as exc:
        return ("refused", exc.reason)


MATRIX = [
    pytest.param([], [], ["a"], id="idle"),
    pytest.param([("a", "queued")], [], ["a"], id="queued-is-allowed"),
    pytest.param([("a", "started")], [], ["a"], id="started"),
    pytest.param([("a", "unknown")], [], ["a"], id="unknown"),
    pytest.param([], [("a", "registered")], ["a"], id="worker-registered"),
    pytest.param([], [("a", "running")], ["a"], id="worker-running"),
    pytest.param([("a", "started")], [("b", "unknown")], ["b", "a"], id="unknown-first"),
    pytest.param([("a", "started")], [("b", "unknown")], ["a", "b"], id="busy-first"),
    pytest.param([("a", "started")], [], ["missing", "a"], id="missing-id-before-busy"),
    pytest.param([("a", "started")], [], ["missing"], id="missing-id-only"),
]


@pytest.mark.parametrize("admissions, workers, ids", MATRIX)
def test_batched_guard_matches_the_per_id_probes(admissions, workers, ids):
    conn = _db(admissions, workers)
    assert _outcome(require_not_executing, conn, ids) == _outcome(_per_id, conn, ids)


def test_a_busy_id_past_the_chunk_boundary_still_refuses():
    ids = [f"seg-{index:03d}" for index in range(501)]  # 501 > 500: two chunks
    conn = _db(admissions=[(ids[500], "unknown")])
    assert _outcome(require_not_executing, conn, ids) == ("refused", "unknown_execution")
    batched, per_id = _Counting(conn), _Counting(conn)
    assert _outcome(require_not_executing, batched, ids) == ("refused", "unknown_execution")
    assert batched.calls == 4          # 2 chunks x (admissions + workers)
    assert _outcome(_per_id, per_id, ids) == ("refused", "unknown_execution")
    assert per_id.calls == 2 * 501


def test_a_long_idle_lineage_issues_one_statement_per_table_per_chunk():
    ids = [f"seg-{index:03d}" for index in range(501)]
    conn = _Counting(_db())
    assert require_not_executing(conn, ids) is None
    assert conn.calls == 4


def test_duplicate_ids_are_probed_once_and_keep_their_order():
    conn = _db(admissions=[("b", "started")])
    assert _outcome(require_not_executing, conn, ["a", "b", "a"]) == ("refused", "session_busy")
    counting = _Counting(conn)
    with pytest.raises(AuthorityRefusal):
        require_not_executing(counting, ["a", "b", "a"])
    assert counting.calls == 2
