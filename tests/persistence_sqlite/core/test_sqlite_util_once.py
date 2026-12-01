"""Schema DDL must run once per (file, initializer, process) — Phase 10 of the integrity directive.

``cron/executions.py``, ``cron/incidents.py``, ``cron/delivery_queue.py`` and ``cron/notepad.py``
open their SQLite file with ``open_db(..., initialize=_initialize_schema)`` on every transaction, so
before this contract each cron fire re-ran ``CREATE TABLE IF NOT EXISTS`` plus a stack of
``ALTER TABLE`` statements (each of which re-failed with ``duplicate column name``) — a write lock
acquisition per transaction to learn nothing had changed.

These tests pin the replacement contract:

* one initializer invocation for 100 opens, and ZERO DDL statements after the first open;
* the bookmark is durable in the FILE (a second process does not re-run unchanged DDL);
* a changed initializer (an on-disk upgrade) re-applies exactly once, then stops again;
* ``add_column_if_missing`` migrations still land on a legacy file;
* closures/lambdas/partials keep the run-on-every-open contract, because they are per-open gates,
  not schema steps (``gateway.hosted_rooms_common``'s ``ready(conn)`` probe relies on it).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hermes_cli import sqlite_util

# Module-level on purpose: a module-level callable is the "schema step" shape open_db bookmarks
# (see sqlite_util._is_schema_step). A nested def would be a per-open gate.
_RUNS: list[str] = []


def _schema_step(conn: sqlite3.Connection) -> None:
    _RUNS.append("run")
    conn.execute("CREATE TABLE IF NOT EXISTS widgets (id INTEGER PRIMARY KEY, label TEXT)")


_MIGRATION_RUNS: list[str] = []


def _migrating_step(conn: sqlite3.Connection) -> None:
    """A cron-ledger-shaped initializer: CREATE TABLE IF NOT EXISTS + additive ALTER TABLE."""
    _MIGRATION_RUNS.append("run")
    conn.execute("CREATE TABLE IF NOT EXISTS widgets (id INTEGER PRIMARY KEY)")
    sqlite_util.add_column_if_missing(conn, "widgets", "label", "label TEXT")


@pytest.fixture(autouse=True)
def _reset_counters():
    _RUNS.clear()
    _MIGRATION_RUNS.clear()
    yield
    _RUNS.clear()
    _MIGRATION_RUNS.clear()


def _count_rows(db: Path, sql: str) -> int:
    with sqlite3.connect(db) as check:
        return check.execute(sql).fetchone()[0]


def test_initializer_runs_once_for_100_transactions(tmp_path):
    """The directive's headline case: 100 cron-style transactions, one schema init."""
    db = tmp_path / "cron.db"

    for index in range(100):
        conn = sqlite_util.open_db(db, db_label="cron.db", initialize=_schema_step)
        with sqlite_util.transaction(conn) as c:
            c.execute("INSERT INTO widgets (label) VALUES (?)", (f"row-{index}",))

    assert len(_RUNS) == 1, f"initializer ran {len(_RUNS)} times, expected once"
    assert _count_rows(db, "SELECT count(*) FROM widgets") == 100
    # One bookmark row, keyed by the initializer's module-level identity.
    assert _count_rows(db, "SELECT count(*) FROM hermes_schema_meta") == 1


def test_no_ddl_is_executed_after_the_first_open(tmp_path, monkeypatch):
    """Not just "the callback was skipped": the statements themselves must be gone.

    A trace callback installed on every connection open_db creates records the SQL SQLite actually
    executes, so this asserts the write path disappeared rather than that a Python function did not
    get called.
    """
    db = tmp_path / "traced.db"
    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite_util.sqlite3, "connect", tracked_connect)

    first = sqlite_util.open_db(db, db_label="traced.db", initialize=_schema_step)
    first.close()
    assert any(re.search(r"\bCREATE\b", s, re.IGNORECASE) for s in statements)
    assert len(_RUNS) == 1

    statements.clear()
    for _ in range(20):
        sqlite_util.open_db(db, db_label="traced.db", initialize=_schema_step).close()

    ddl = [s for s in statements if re.search(r"\b(CREATE|ALTER|DROP)\b", s, re.IGNORECASE)]
    assert ddl == [], f"re-opens still issued DDL: {ddl[:5]}"
    # The check that replaced it is a READ of the bookmark, not a write transaction.
    assert any(
        "HERMES_SCHEMA_META" in s.upper() and s.lstrip().upper().startswith("SELECT")
        for s in statements
    )
    assert not [s for s in statements if "BEGIN IMMEDIATE" in s.upper()]
    assert len(_RUNS) == 1


def test_bookmark_is_per_file(tmp_path):
    """A different file was never initialized, so it gets its own init and its own row."""
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    sqlite_util.open_db(a, db_label="a.db", initialize=_schema_step).close()
    assert len(_RUNS) == 1
    sqlite_util.open_db(a, db_label="a.db", initialize=_schema_step).close()
    assert len(_RUNS) == 1, "same file must not re-run"
    sqlite_util.open_db(b, db_label="b.db", initialize=_schema_step).close()
    assert len(_RUNS) == 2, "a new file must be initialized exactly once"


def test_bookmark_is_file_state_not_process_memory(tmp_path):
    """Wiping every in-process cache must not resurrect the DDL: the claim lives in the FILE."""
    db = tmp_path / "durable.db"
    sqlite_util.open_db(db, db_label="durable.db", initialize=_schema_step).close()
    assert len(_RUNS) == 1

    # Simulate a cold process: no cached fingerprints, no cached locks.
    sqlite_util._fingerprint_cache.clear()
    sqlite_util._initializer_locks.clear()

    sqlite_util.open_db(db, db_label="durable.db", initialize=_schema_step).close()
    assert len(_RUNS) == 1, "the skip must come from the file's bookmark, not process memory"


def test_stale_bookmark_reapplies_the_schema_once(tmp_path):
    """An upgraded initializer (new source ⇒ new fingerprint) re-runs once, then stops.

    Simulated by aging the stored fingerprint: this is exactly the state an on-disk Hermes upgrade
    leaves behind, and exactly what makes ``add_column_if_missing`` migrations still land.
    """
    db = tmp_path / "upgrade.db"
    sqlite_util.open_db(db, db_label="upgrade.db", initialize=_schema_step).close()
    assert len(_RUNS) == 1

    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE hermes_schema_meta SET fingerprint = 'stale'")
        conn.commit()

    sqlite_util.open_db(db, db_label="upgrade.db", initialize=_schema_step).close()
    assert len(_RUNS) == 2, "a mismatched fingerprint must re-apply the schema"
    with sqlite3.connect(db) as conn:
        stored = conn.execute("SELECT fingerprint FROM hermes_schema_meta").fetchone()[0]
    assert stored != "stale", "the bookmark must be refreshed to the current fingerprint"

    sqlite_util.open_db(db, db_label="upgrade.db", initialize=_schema_step).close()
    assert len(_RUNS) == 2, "and then the refreshed bookmark must hold again"


def test_add_column_migration_still_lands_on_a_legacy_file(tmp_path):
    """The migration primitive keeps working: a pre-column file gets its column once."""
    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:  # a pre-``label`` database, as an older Hermes left it
        conn.execute("CREATE TABLE widgets (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO widgets (id) VALUES (1)")

    sqlite_util.open_db(db, db_label="legacy.db", initialize=_migrating_step).close()
    assert len(_MIGRATION_RUNS) == 1
    with sqlite3.connect(db) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(widgets)")}
        assert "label" in columns
        assert conn.execute("SELECT id FROM widgets").fetchone()[0] == 1

    for _ in range(5):
        sqlite_util.open_db(db, db_label="legacy.db", initialize=_migrating_step).close()
    assert len(_MIGRATION_RUNS) == 1, "the same migration must not be re-attempted per open"


def test_concurrent_openers_initialize_exactly_once(tmp_path):
    """N threads opening one file at the same instant share the single initialization."""
    db = tmp_path / "concurrent.db"
    threads = 8
    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=10)
            sqlite_util.open_db(db, db_label="concurrent.db", initialize=_schema_step).close()
        except BaseException as exc:  # collected and re-raised on the main thread
            errors.append(exc)

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join(timeout=30)

    assert errors == [], errors
    assert len(_RUNS) == 1, f"race re-ran the initializer {len(_RUNS)} times"
    assert _count_rows(db, "SELECT count(*) FROM hermes_schema_meta") == 1


def test_closure_initializer_stays_a_per_open_gate(tmp_path):
    """A closure is consulted on EVERY open — it may decide against migrating each time.

    ``gateway.hosted_rooms_common.connect`` passes exactly this shape (``if not ready(conn): ...
    migrate``) and its tests downgrade a schema mid-process expecting the next open to fix it.
    """
    db = tmp_path / "gate.db"
    runs: list[int] = []

    def gate(conn: sqlite3.Connection) -> None:
        runs.append(1)
        conn.execute("CREATE TABLE IF NOT EXISTS gated (x INTEGER)")

    for _ in range(3):
        sqlite_util.open_db(db, db_label="gate.db", initialize=gate).close()
    assert len(runs) == 3
    sqlite_util.open_db(db, db_label="gate.db", initialize=gate).close()
    assert len(runs) == 4

    # The same callable may opt in explicitly once the call site knows the step is skip-safe.
    db2 = tmp_path / "gate-once.db"
    runs.clear()
    for _ in range(3):
        conn = sqlite_util.open_db(
            db2, db_label="gate.db", initialize=gate, initialize_once=True
        )
        conn.close()
    assert len(runs) == 1


def test_non_introspectable_initializer_keeps_run_every_open(tmp_path, monkeypatch):
    """No source ⇒ no fingerprint ⇒ no bookmark: never silence a migration we cannot hash."""
    db = tmp_path / "opaque.db"
    monkeypatch.setattr(sqlite_util, "_initializer_fingerprint", lambda _fn: None)
    for _ in range(3):
        sqlite_util.open_db(db, db_label="opaque.db", initialize=_schema_step).close()
    assert len(_RUNS) == 3
    # Nothing was stamped, so the file carries no false "already initialized" claim.
    assert _count_rows(db, "SELECT count(*) FROM sqlite_master WHERE name='hermes_schema_meta'") == 0


# ---------------------------------------------------------------------------------------------
# The bookmark is per FILE, not per process memory: a second interpreter must find it.
# ---------------------------------------------------------------------------------------------

_CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
import helper
from hermes_cli.sqlite_util import open_db

db = sys.argv[2]
for _ in range(3):
    open_db(db, db_label="helper.db", initialize=helper.init).close()
print(json.dumps({"calls": helper.CALLS}))
"""

_HELPER_V1 = """
CALLS = 0


def init(conn):
    global CALLS
    CALLS += 1
    conn.execute("CREATE TABLE IF NOT EXISTS t (a INTEGER)")
"""

_HELPER_V2 = """
CALLS = 0


def init(conn):
    global CALLS
    CALLS += 1
    from hermes_cli.sqlite_util import add_column_if_missing
    conn.execute("CREATE TABLE IF NOT EXISTS t (a INTEGER)")
    add_column_if_missing(conn, "t", "b", "b TEXT")
"""


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _run_child(tmp_path: Path, db: Path) -> dict:
    """Run the child interpreter and return its reported call count."""
    env = dict(os.environ)
    worktree = Path(sqlite_util.__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(worktree), str(tmp_path)])
    env["HERMES_HOME"] = str(tmp_path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # a stale helper .pyc would fake a bookmark hit
    for junk in (tmp_path / "__pycache__",):
        if junk.exists():
            for entry in junk.iterdir():
                entry.unlink()
    proc = subprocess.run(
        [sys.executable, str(tmp_path / "child.py"), str(tmp_path), str(db)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, f"child failed: {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_second_process_reads_the_bookmark_and_reapplies_only_a_changed_initializer(tmp_path):
    """Per FILE, not per process memory — and an upgraded initializer re-runs exactly once.

    1. this process initializes ``t(a)`` once;
    2. a fresh interpreter opens the same file three times → 0 runs (the bookmark is on disk);
    3. ``helper.init`` is rewritten to also add column ``b`` (an on-disk upgrade) → the next
       interpreter runs it exactly once, and the column lands;
    4. a third interpreter with the *same* upgraded source → 0 runs again.
    """
    helper_path = tmp_path / "helper.py"
    db = tmp_path / "shared.db"
    _write(helper_path, _HELPER_V1)
    _write(tmp_path / "child.py", _CHILD)

    spec = importlib.util.spec_from_file_location("helper", helper_path)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    sqlite_util.open_db(db, db_label="helper.db", initialize=helper.init).close()
    assert helper.CALLS == 1

    # (2) unchanged DDL: the second process must NOT re-run it.
    assert _run_child(tmp_path, db) == {"calls": 0}
    assert _count_rows(db, "SELECT count(*) FROM sqlite_master WHERE name='t'") == 1

    # (3) upgraded initializer: re-applies once, in the second process.
    _write(helper_path, _HELPER_V2)
    assert _run_child(tmp_path, db) == {"calls": 1}
    with sqlite3.connect(db) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(t)")}
    assert {"a", "b"} <= columns, columns

    # (4) and the refreshed bookmark holds.
    assert _run_child(tmp_path, db) == {"calls": 0}


# ---------------------------------------------------------------------------------------------
# The real cron stores: their module-level initializers get the once-per-file treatment with no
# call-site change, which is the whole point of putting the mechanism in open_db.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name, path_attr",
    [
        ("cron.executions", "EXECUTIONS_FILE"),
        ("cron.incidents", "EXECUTIONS_FILE"),
        ("cron.delivery_queue", "DELIVERY_DB"),
        ("cron.notepad", "NOTEPAD_FILE"),
    ],
)
def test_cron_stores_stop_re_running_ddl(monkeypatch, tmp_path, module_name, path_attr):
    import importlib

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    module = importlib.import_module(module_name)
    if module_name == "cron.incidents":
        monkeypatch.setattr(module._executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    elif hasattr(module, path_attr):
        monkeypatch.setattr(module, path_attr, tmp_path / f"{module_name.rsplit('.', 1)[1]}.db")

    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite_util.sqlite3, "connect", tracked_connect)

    first = module._connect()
    first.close()
    assert any(re.search(r"\bCREATE\b", s, re.IGNORECASE) for s in statements), module_name

    statements.clear()
    for _ in range(5):
        module._connect().close()
    ddl = [s for s in statements if re.search(r"\b(CREATE|ALTER|DROP)\b", s, re.IGNORECASE)]
    assert ddl == [], f"{module_name} still issues DDL per transaction: {ddl[:3]}"
