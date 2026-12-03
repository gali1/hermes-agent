"""``run_schema_once`` — the ``PRAGMA user_version`` gate the cron stores' DDL now sits behind.

The contract pinned here, in the order the task states it:

(a) a first open runs the initializer exactly once and stamps ``user_version`` in the file;
(b) a second open executes no ``CREATE``/``ALTER``/``DROP`` at all — not "the callback was
    skipped", the statements are gone — and takes no write lock;
(c) a failing initializer rolls back the DDL it did issue AND the version stamp, and propagates;
(d) the re-check under ``BEGIN IMMEDIATE`` absorbs a peer that stamped the version while we were
    waiting for the lock, so the step is never applied twice;
(e) an up-to-date file is left completely alone (existing-file behaviour is unchanged);
(f) the shared ``cron/executions.db`` ladder is order-independent: ``cron.executions`` (v1) and
    ``cron.incidents`` (v2, which also runs v1) can open in either order without either module's
    tables going missing.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # runnable without conftest/site setup

from hermes_cli import sqlite_util  # noqa: E402

_DDL_RE = re.compile(r"\b(CREATE|ALTER|DROP)\b", re.IGNORECASE)

# Counters are module-level lists so the initializers can stay module-level callables, which is
# the shape ``run_schema_once`` is written for (no bookmark, no fingerprint: only the version).
_RUNS: list[str] = []


def _init(conn: sqlite3.Connection) -> None:
    _RUNS.append("init")
    conn.execute("CREATE TABLE IF NOT EXISTS widgets (id INTEGER PRIMARY KEY, label TEXT)")
    sqlite_util.add_column_if_missing(conn, "widgets", "extra", "extra TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_widgets_label ON widgets(label)")


def _up_to_date(conn: sqlite3.Connection) -> None:  # pragma: no cover - must never run
    raise AssertionError("initializer ran against an already-stamped file")


def _failing_init(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS doomed (id INTEGER PRIMARY KEY)")
    raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _reset_counters():
    _RUNS.clear()
    yield
    _RUNS.clear()


class _RecordingConnection(sqlite3.Connection):
    """A real connection that records the SQL passed to ``execute`` and the SQL SQLite ran.

    ``statements`` is the Python-level call log (what the caller asked for, including the PRAGMA
    probes); ``traced`` is SQLite's own trace, which is what proves nothing was *executed*.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.statements: list[str] = []
        self.traced: list[str] = []
        self.set_trace_callback(self.traced.append)

    def execute(self, sql, parameters=(), /):
        self.statements.append(sql)
        return super().execute(sql, parameters)


def _connect(db: Path) -> _RecordingConnection:
    return sqlite3.connect(str(db), factory=_RecordingConnection)


def _ddl(statements) -> list[str]:
    return [s for s in statements if _DDL_RE.search(s)]


def _rows(db: Path, sql: str, params=()):
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _user_version(db: Path) -> int:
    return int(_rows(db, "PRAGMA user_version")[0][0])


def _tables(db: Path) -> set[str]:
    return {row[0] for row in _rows(db, "SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(db: Path, table: str) -> set[str]:
    return {row[1] for row in _rows(db, f"PRAGMA table_info({table})")}


# --- (a) first open ---------------------------------------------------------------------------


def test_first_open_runs_initializer_once_and_stamps_the_file(tmp_path):
    db = tmp_path / "fresh.db"

    conn = sqlite_util.open_db(
        db, db_label="fresh.db", initialize=_init, schema_version=3
    )
    conn.close()

    assert _RUNS == ["init"], "the initializer must run exactly once on a fresh file"
    assert _user_version(db) == 3, "the doorway must stamp PRAGMA user_version"
    assert _columns(db, "widgets") == {"id", "label", "extra"}


# --- (b) second open: no DDL, no write lock ---------------------------------------------------


def test_second_open_issues_no_ddl_and_takes_no_write_lock(tmp_path):
    db = tmp_path / "second.db"

    first = _connect(db)
    sqlite_util.run_schema_once(first, 5, _init)
    assert _RUNS == ["init"]
    assert _ddl(first.statements), "the first open must actually create the schema"
    first.close()

    second = _connect(db)
    sqlite_util.run_schema_once(second, 5, _init)
    statements, traced = list(second.statements), list(second.traced)
    second.close()

    assert _RUNS == ["init"], "a second open must not run the initializer"
    assert _ddl(statements) == [], f"re-open issued DDL: {_ddl(statements)}"
    assert _ddl(traced) == [], f"SQLite executed DDL on re-open: {_ddl(traced)}"
    assert [s.strip().upper() for s in statements] == ["PRAGMA USER_VERSION"], statements
    assert not any("BEGIN IMMEDIATE" in s.upper() for s in traced), "re-open took the write lock"


# --- (c) failing initializer ------------------------------------------------------------------


def test_failing_initializer_rolls_back_ddl_and_leaves_user_version_unchanged(tmp_path):
    db = tmp_path / "fail.db"
    conn = sqlite3.connect(str(db))

    with pytest.raises(RuntimeError, match="boom"):
        sqlite_util.run_schema_once(conn, 4, _failing_init)

    assert conn.in_transaction is False, "the rollback must leave no transaction open"
    assert _user_version(db) == 0, "a failed step must not be stamped"
    assert "doomed" not in _tables(db), "the rolled-back CREATE TABLE must be gone"
    conn.close()


def test_failing_initializer_preserves_an_already_stamped_version(tmp_path):
    """An interrupted upgrade to v4 must not disturb a file that legitimately sits at v2."""
    db = tmp_path / "fail-stamped.db"
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA user_version=2")
    conn.commit()

    with pytest.raises(RuntimeError, match="boom"):
        sqlite_util.run_schema_once(conn, 4, _failing_init)

    assert _user_version(db) == 2
    assert "doomed" not in _tables(db)
    conn.close()


# --- (d) re-check under the lock ---------------------------------------------------------------


class _PeerStampsBeforeBegin(sqlite3.Connection):
    """Reproduces the losing side of the open race deterministically.

    On our ``BEGIN IMMEDIATE`` — i.e. after the unlocked version read said "not applied" and
    before we actually hold the lock — a *second* connection stamps the target version. That is
    exactly what a peer process that won the race looks like from here.
    """

    def __init__(self, *args, db_path: str, version: int, **kwargs):
        super().__init__(*args, **kwargs)
        self._db_path = db_path
        self._version = version
        self.peer_applied = False
        self.statements: list[str] = []
        self.traced: list[str] = []
        self.set_trace_callback(self.traced.append)

    def execute(self, sql, parameters=(), /):
        self.statements.append(sql)
        if not self.peer_applied and sql.strip().upper() == "BEGIN IMMEDIATE":
            self.peer_applied = True
            peer = sqlite3.connect(self._db_path, timeout=5)
            try:
                peer.execute(f"PRAGMA user_version={int(self._version)}")
                peer.commit()
            finally:
                peer.close()
        return super().execute(sql, parameters)


def test_recheck_under_the_lock_does_not_double_apply(tmp_path):
    db = tmp_path / "race.db"
    conn = _PeerStampsBeforeBegin(str(db), timeout=5, db_path=str(db), version=6)

    sqlite_util.run_schema_once(conn, 6, _init)

    assert conn.peer_applied, "the test must actually interpose before BEGIN IMMEDIATE"
    assert _RUNS == [], "the re-check under the lock must absorb the peer's work"
    assert _user_version(db) == 6
    assert conn.in_transaction is False
    assert "widgets" not in _tables(db), "this opener must not have applied anything"
    upper = [s.strip().upper() for s in conn.statements]
    assert "ROLLBACK" in upper, conn.statements
    assert "COMMIT" not in upper, "the no-op path must roll back, not commit"
    conn.close()


# --- (e) up-to-date file unchanged -------------------------------------------------------------


def test_an_up_to_date_file_is_left_completely_alone(tmp_path):
    db = tmp_path / "current.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE widgets (id INTEGER PRIMARY KEY)")
    conn.execute("PRAGMA user_version=3")
    conn.commit()
    conn.close()

    second = _connect(db)
    sqlite_util.run_schema_once(second, 3, _up_to_date)  # raises if ever consulted

    assert [s.strip().upper() for s in second.statements] == ["PRAGMA USER_VERSION"]
    assert not any("BEGIN" in s.upper() for s in second.traced)
    assert _user_version(db) == 3
    second.close()


# --- (f) the shared-file ladder ------------------------------------------------------------------
#
# ``cron/executions.db`` is opened by two modules: ``cron.executions`` at ladder position 1 and
# ``cron.incidents`` at position 2 (whose initializer runs the position-1 step first). Below is that
# arrangement reproduced with plain tables, because the ``cron`` package itself cannot be imported
# in this stdlib-only harness (its import chain wants ``ruamel.yaml``); the wiring in the two real
# modules is pinned by the source checks at the end of this file.

_STEP_ONE_RUNS: list[str] = []
_STEP_TWO_RUNS: list[str] = []


def _ladder_v1(conn: sqlite3.Connection) -> None:
    _STEP_ONE_RUNS.append("v1")
    conn.execute("CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY, status TEXT)")
    sqlite_util.add_column_if_missing(conn, "ledger", "progress_at", "progress_at TEXT")


def _ladder_v2(conn: sqlite3.Connection) -> None:
    _STEP_TWO_RUNS.append("v2")
    _ladder_v1(conn)  # position 2 implies position 1
    conn.execute("CREATE TABLE IF NOT EXISTS incidents (id TEXT PRIMARY KEY, state TEXT)")


@pytest.fixture(autouse=True)
def _reset_ladder():
    _STEP_ONE_RUNS.clear()
    _STEP_TWO_RUNS.clear()
    yield
    _STEP_ONE_RUNS.clear()
    _STEP_TWO_RUNS.clear()


@pytest.mark.parametrize("order", [(1, 2), (2, 1)], ids=["executions-then-incidents", "incidents-then-executions"])
def test_shared_file_ladder_leaves_both_initializers_tables_in_place(tmp_path, order):
    db = tmp_path / f"order-{order[0]}{order[1]}" / "executions.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    steps = {1: (1, _ladder_v1), 2: (2, _ladder_v2)}

    for position in order:
        version, initializer = steps[position]
        conn = sqlite3.connect(str(db))
        try:
            sqlite_util.run_schema_once(conn, version, initializer)
        finally:
            conn.close()

    assert {"ledger", "incidents"} <= _tables(db), (
        f"order {order} lost a module's tables: {_tables(db)}"
    )
    assert "progress_at" in _columns(db, "ledger")
    assert _user_version(db) == 2, "the file must land on the highest step that ran"


_CRON_DIR = Path(__file__).resolve().parents[2] / "cron"
_GATED_STORES = ("executions", "delivery_queue", "incidents")


def _declared_version(module: str) -> int:
    import ast

    tree = ast.parse((_CRON_DIR / f"{module}.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SCHEMA_VERSION":
                    return int(ast.literal_eval(node.value))
    raise AssertionError(f"cron/{module}.py declares no SCHEMA_VERSION")


@pytest.mark.parametrize("module", _GATED_STORES)
def test_cron_stores_open_behind_the_version_gate(module):
    source = (_CRON_DIR / f"{module}.py").read_text(encoding="utf-8")
    connect_body = source.split("def _connect(", 1)[1]

    assert _declared_version(module) >= 1
    assert "initialize=_initialize_schema" in connect_body
    assert "schema_version=SCHEMA_VERSION" in connect_body, (
        f"cron/{module}.py opens its database without the run_schema_once gate"
    )


def test_incidents_leads_the_shared_files_ladder_and_runs_step_one():
    source = (_CRON_DIR / "incidents.py").read_text(encoding="utf-8")
    assert _declared_version("incidents") > _declared_version("executions")
    assert "_executions._initialize_schema(conn)" in source, (
        "incidents must create the executions ledger it shares the file with"
    )

