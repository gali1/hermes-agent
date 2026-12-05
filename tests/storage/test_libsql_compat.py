"""Contract tests for the sqlite3-compatible facade over the libsql binding.

Each test corresponds to a defect the binding probe observed, so a future binding upgrade or a
regression in ``sqlite_libsql_compat`` fails here instead of corrupting a live store.
"""

from __future__ import annotations

import sqlite3

import pytest

libsql = pytest.importorskip("libsql", reason="libsql binding not installed")

from sqlite_libsql_compat import Row, translate_error, wrap  # noqa: E402


@pytest.fixture()
def conn(tmp_path):
    raw = libsql.connect(str(tmp_path / "t.db"), autocommit=False)
    connection = wrap(raw, path=str(tmp_path / "t.db"))
    connection.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, n INTEGER)")
    yield connection
    connection.close()


def test_rows_index_by_name_and_position(conn):
    conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("alice", 7))
    row = conn.execute("SELECT id, name, n FROM t").fetchone()
    assert isinstance(row, Row)
    assert row[0] == 1 and row["name"] == "alice"            # both index styles
    assert row.keys() == ["id", "name", "n"]
    assert dict(row) == {"id": 1, "name": "alice", "n": 7}    # dict(row) is used 110 times
    assert len(row) == 3 and tuple(row) == (1, "alice", 7)
    with pytest.raises(IndexError):
        row["missing"]


def test_membership_scans_values_not_keys(conn):
    conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("alice", 7))
    row = conn.execute("SELECT id, name, n FROM t").fetchone()
    assert 7 in row and "alice" in row        # sqlite3 semantics: values
    assert "id" not in row                    # keys are NOT membership


def test_cursor_is_iterable_and_terminates(conn):
    conn.executemany("INSERT INTO t (name, n) VALUES (?, ?)", [("a", 1), ("b", 2), ("c", 3)])
    rows = list(conn.execute("SELECT name FROM t ORDER BY id"))
    assert [r["name"] for r in rows] == ["a", "b", "c"]


def test_fetchone_does_not_rewind_after_exhaustion(conn):
    conn.executemany("INSERT INTO t (name, n) VALUES (?, ?)", [("a", 1), ("b", 2)])
    cur = conn.execute("SELECT name FROM t ORDER BY id")
    assert cur.fetchone()["name"] == "a"
    assert cur.fetchone()["name"] == "b"
    assert cur.fetchone() is None
    assert cur.fetchone() is None       # the binding would return 'a' again here
    assert cur.fetchall() == []


def test_rowcount_is_per_statement_on_a_reused_cursor(conn):
    cur = conn.cursor()
    cur.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("a", 1))
    assert cur.rowcount == 1
    cur.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("b", 2))
    assert cur.rowcount == 1                 # binding would report 2 (cumulative)
    cur.execute("UPDATE t SET n = 0")
    assert cur.rowcount == 2                 # binding would report 3
    cur.execute("SELECT * FROM t")
    assert cur.rowcount == -1                # binding would report a stale 2


def test_lastrowid_is_not_stale_after_update(conn):
    cur = conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("a", 1))
    first = cur.lastrowid
    cur = conn.execute("UPDATE t SET n = 9")
    assert cur.lastrowid is None             # binding would keep the INSERT's rowid


def test_named_parameters_are_rewritten(conn):
    conn.execute("INSERT INTO t (name, n) VALUES (:name, :n)", {"name": "bob", "n": 3})
    assert conn.execute("SELECT name FROM t WHERE name = :who", {"who": "bob"}).fetchone()[0] == "bob"
    # a repeated placeholder binds once per occurrence
    assert conn.execute(
        "SELECT count(*) FROM t WHERE name LIKE :q OR name LIKE :q", {"q": "b%"}
    ).fetchone()[0] == 1


def test_named_parameter_inside_a_literal_is_untouched(conn):
    conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("12:30", 0))
    assert conn.execute("SELECT name FROM t WHERE name = :v", {"v": "12:30"}).fetchone()[0] == "12:30"
    # and a colon inside a literal must not be consumed as a placeholder
    assert conn.execute("SELECT 'a:b' AS v").fetchone()[0] == "a:b"


def test_missing_named_parameter_raises_programming_error(conn):
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT :missing", {})


def test_nul_and_oversized_int_are_rejected_not_silently_corrupted(conn):
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("INSERT INTO t (name) VALUES (?)", ("a\x00b",))
    with pytest.raises(OverflowError):
        conn.execute("INSERT INTO t (n) VALUES (?)", (2**63,))


def test_multi_statement_execute_raises_like_sqlite3(conn):
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("INSERT INTO t (name) VALUES ('x'); INSERT INTO t (name) VALUES ('y')")


def test_failures_map_to_sqlite_classes(conn):
    conn.execute("INSERT INTO t (id, name) VALUES (1, 'a')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t (id, name) VALUES (1, 'dup')")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT * FROM no_such_table")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELEC 1")


def test_all_errors_are_sqlite3_errors():
    for message in ("database is locked", "UNIQUE constraint failed: t.id",
                    "no such table: x", "table t has no column named y",
                    "nothing familiar"):
        assert isinstance(translate_error(ValueError(message)), sqlite3.Error)


def test_schema_errors_land_on_operational_not_database():
    # sqlite3 raises OperationalError for both; the runtime's lock/repair classifiers key on it.
    assert isinstance(translate_error(ValueError("table t has no column named y")), sqlite3.OperationalError)
    assert isinstance(translate_error(ValueError("no such column: y")), sqlite3.OperationalError)


def test_context_manager_commits_and_rolls_back(tmp_path):
    path = str(tmp_path / "cm.db")
    raw = libsql.connect(path, autocommit=False)
    connection = wrap(raw, path=path)
    connection.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")

    with connection:
        connection.execute("INSERT INTO t (v) VALUES ('kept')")

    assert connection.execute("SELECT count(*) FROM t").fetchone()[0] == 1

    with pytest.raises(RuntimeError):
        with connection:
            connection.execute("INSERT INTO t (v) VALUES ('discarded')")
            raise RuntimeError("boom")

    assert connection.execute("SELECT count(*) FROM t").fetchone()[0] == 1
    connection.close()


def test_use_after_close_raises_sqlite_error_not_a_rust_panic(conn):
    conn.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.commit()
    conn.close()  # idempotent


def test_description_supports_the_one_real_consumer(conn):
    conn.execute("INSERT INTO t (name) VALUES ('a')")
    cur = conn.execute("SELECT id, name FROM t")
    assert [d[0] for d in cur.description] == ["id", "name"]


def test_executescript_and_explicit_transactions(conn):
    conn.executescript("CREATE TABLE s (id INTEGER); INSERT INTO s VALUES (1);")
    assert conn.execute("SELECT count(*) FROM s").fetchone()[0] == 1

    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO s VALUES (2)")
    assert conn.in_transaction is True
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM s").fetchone()[0] == 1


def test_in_transaction_and_total_changes(conn):
    assert conn.in_transaction is False
    conn.execute("INSERT INTO t (name) VALUES ('a')")
    assert conn.in_transaction is True          # implicit txn, like sqlite3 legacy mode
    assert conn.total_changes >= 1
    conn.commit()
    assert conn.in_transaction is False


def test_backup_raises_with_an_actionable_message(conn):
    with pytest.raises(NotImplementedError) as exc:
        conn.backup(object())
    assert "VACUUM INTO" in str(exc.value)


def test_create_function_holds_the_callable(conn):
    def release():
        return None

    conn.create_function("hermes_release", 0, release)
    assert "hermes_release" in conn._functions
    conn.close()
    assert conn._functions == {}


def test_large_result_streams_completely(conn):
    """Beyond PREFETCH the cursor must stream - and still return every row, in order."""
    from sqlite_libsql_compat import PREFETCH

    rows = [(f"n{i}", i) for i in range(PREFETCH * 3)]
    conn.executemany("INSERT INTO t (name, n) VALUES (?, ?)", rows)
    got = conn.execute("SELECT name, n FROM t ORDER BY id").fetchall()
    assert len(got) == len(rows)
    assert [r["n"] for r in got] == list(range(len(rows)))
    # and iteration gives the same set
    again = [r["n"] for r in conn.execute("SELECT name, n FROM t ORDER BY id")]
    assert again == list(range(len(rows)))


def test_fetchmany_walks_a_large_result_in_chunks(conn):
    from sqlite_libsql_compat import PREFETCH

    conn.executemany("INSERT INTO t (name, n) VALUES (?, ?)",
                     [(f"n{i}", i) for i in range(PREFETCH * 2)])
    cur = conn.execute("SELECT n FROM t ORDER BY id")
    seen = []
    while True:
        chunk = cur.fetchmany(10)
        if not chunk:
            break
        seen.extend(r["n"] for r in chunk)
    assert seen == list(range(PREFETCH * 2))


def test_repeated_identical_queries_return_the_same_answer(conn):
    """Cursor reuse must never hand a later call the previous statement's rows."""
    conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("only", 1))
    for _ in range(5):
        row = conn.execute("SELECT name, n FROM t WHERE name = ?", ("only",)).fetchone()
        assert row is not None and row["n"] == 1
    # a different statement on the same connection still sees its own result
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_a_small_then_large_statement_on_one_connection(conn):
    from sqlite_libsql_compat import PREFETCH

    conn.execute("INSERT INTO t (name, n) VALUES (?, ?)", ("one", 1))
    assert conn.execute("SELECT n FROM t WHERE name = ?", ("one",)).fetchone()[0] == 1
    conn.executemany("INSERT INTO t (name, n) VALUES (?, ?)",
                     [(f"m{i}", i) for i in range(PREFETCH + 5)])
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == PREFETCH + 6
    assert len(conn.execute("SELECT n FROM t").fetchall()) == PREFETCH + 6
