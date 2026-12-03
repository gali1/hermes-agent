"""Tests for the driver seam (``hermes_state_engine``): engine choice, probe, backup, group commit.

sqlite3 is the reference engine on this host (no libsql wheel), so every assertion about driver
behaviour is made against sqlite3 and the libsql gate is tested by removing the binding.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # tests/ has no conftest under --noconftest; make the repo root importable
    sys.path.insert(0, str(ROOT))

import hermes_state_engine as engine  # noqa: E402


# --------------------------------------------------------------------------------------------------
# engine selection
# --------------------------------------------------------------------------------------------------


def test_default_engine_is_sqlite3_and_opens_existing_file(tmp_path):
    db_path = tmp_path / "state.db"
    seed = sqlite3.connect(db_path)
    seed.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT)")
    seed.execute("INSERT INTO sessions VALUES ('s1', 'kept')")
    seed.commit()
    seed.close()

    conn = engine.connect(db_path)
    try:
        assert type(conn) is sqlite3.Connection
        assert conn.execute("SELECT title FROM sessions WHERE id = 's1'").fetchone() == ("kept",)
        resolution = engine.last_resolution()
        assert resolution is not None
        assert (resolution.requested, resolution.engine, resolution.fallback) == ("sqlite3", "sqlite3", False)
    finally:
        conn.close()


def test_unknown_engine_falls_back_to_sqlite3_and_records_it(tmp_path):
    conn = engine.connect(tmp_path / "unknown.db", engine="duckdb")
    try:
        assert type(conn) is sqlite3.Connection
        assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        conn.close()
    resolution = engine.last_resolution()
    assert resolution is not None
    assert resolution.requested == "duckdb"
    assert resolution.engine == "sqlite3"
    assert resolution.fallback is True
    assert "unknown" in resolution.reason


def test_libsql_without_binding_falls_back_and_records_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_load_libsql", lambda: (None, None))

    conn = engine.connect(tmp_path / "libsql.db", engine="libsql")
    try:
        assert type(conn) is sqlite3.Connection
        assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        conn.close()
    resolution = engine.last_resolution()
    assert resolution is not None
    assert resolution.requested == "libsql"
    assert resolution.engine == "sqlite3"
    assert resolution.fallback is True
    assert "not importable" in resolution.reason


def test_compat_pragma_mode_leaves_journal_mode_alone(tmp_path):
    """The default must not set journal_mode/synchronous: sqlite_support owns both."""
    conn = engine.connect(tmp_path / "pragma.db")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert int(conn.execute("PRAGMA cache_size").fetchone()[0]) == -engine.COMPAT_CACHE_SIZE_KIB
        assert int(conn.execute("PRAGMA temp_store").fetchone()[0]) == engine.COMPAT_TEMP_STORE
        assert int(conn.execute("PRAGMA mmap_size").fetchone()[0]) == engine.COMPAT_MMAP_SIZE_BYTES
    finally:
        conn.close()


def test_read_only_connection_refuses_writes(tmp_path):
    db_path = tmp_path / "ro.db"
    writer = engine.connect(db_path)
    writer.execute("CREATE TABLE t (v INTEGER)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.close()

    conn = engine.connect(db_path, read_only=True)
    try:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (2)")
    finally:
        conn.close()


def test_encryption_key_is_refused_on_sqlite3(tmp_path):
    with pytest.raises(ValueError):
        engine.connect(tmp_path / "secret.db", encryption_key=b"k")


def test_pragma_mode_rejects_unknown_value(tmp_path):
    with pytest.raises(ValueError):
        engine.connect(tmp_path / "x.db", pragma_mode="turbo")


def test_engine_from_config_reads_storage_engine_and_alias():
    assert engine.engine_from_config({}) == "sqlite3"
    assert engine.engine_from_config({"storage": {"engine": "libsql"}}) == "libsql"
    assert engine.engine_from_config({"storage": {"engine": "SQLite"}}) == "sqlite3"
    # deprecated alias
    assert engine.engine_from_config({"database": {"driver": "libsql"}}) == "libsql"
    # storage.engine wins over the alias
    assert engine.engine_from_config(
        {"storage": {"engine": "sqlite3"}, "database": {"driver": "libsql"}}
    ) == "sqlite3"


@pytest.mark.parametrize("cfg", [None, {}, {"storage": None}, {"storage": {"engine": 7}},
                                 {"storage": {"engine": "mysql"}}, {"storage": {"engine": ""}}])
def test_engine_from_config_never_raises(cfg):
    assert engine.engine_from_config(cfg) in engine.KNOWN_ENGINES


# --------------------------------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------------------------------


def test_probe_reports_fts5_on_sqlite3(tmp_path):
    conn = engine.connect(tmp_path / "probe.db")
    try:
        capabilities = engine.probe(conn)
        assert capabilities["fts5"] is True
        assert capabilities["sqlite_version"] == sqlite3.sqlite_version
        assert isinstance(capabilities["trigram"], bool)
        assert isinstance(capabilities["vector"], bool)
        # temp tables are always dropped, whatever the capability outcome
        assert conn.execute("SELECT count(*) FROM sqlite_temp_master").fetchone()[0] == 0
    finally:
        conn.close()


def test_probe_is_per_capability(tmp_path):
    """A missing module must not mask the capabilities that do work."""
    conn = engine.connect(tmp_path / "probe2.db")
    try:
        assert engine.probe(conn)["fts5"] is True
        # fts5 is compiled in, so a trigram failure can only be the tokenizer: force it and re-probe.
        assert engine._probe_capability(
            conn, "CREATE VIRTUAL TABLE temp.{name} USING fts5(body, tokenize='nonsense-tokenizer')"
        ) is False
        assert engine.probe(conn)["fts5"] is True
    finally:
        conn.close()


def test_probe_refuses_open_transaction(tmp_path):
    conn = engine.connect(tmp_path / "probe3.db")
    try:
        conn.execute("CREATE TABLE t (v INTEGER)")
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(RuntimeError):
            engine.probe(conn)
    finally:
        conn.rollback()
        conn.close()


# --------------------------------------------------------------------------------------------------
# backup
# --------------------------------------------------------------------------------------------------


def test_backup_to_creates_readable_copy(tmp_path):
    db_path = tmp_path / "source.db"
    conn = engine.connect(db_path)
    try:
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, body TEXT)")
        conn.executemany("INSERT INTO messages (body) VALUES (?)", [("a",), ("b",), ("c",)])
        dest = tmp_path / "backups" / "snapshot.db"
        returned = engine.backup_to(conn, dest)
        assert returned == dest
        assert dest.is_file()
    finally:
        conn.close()

    copy = sqlite3.connect(dest)
    try:
        assert copy.execute("SELECT count(*) FROM messages").fetchone() == (3,)
        assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        copy.close()


def test_backup_to_refuses_overwrite(tmp_path):
    conn = engine.connect(tmp_path / "source.db")
    try:
        conn.execute("CREATE TABLE t (v INTEGER)")
        dest = tmp_path / "snapshot.db"
        dest.write_bytes(b"pre-existing")
        with pytest.raises(FileExistsError):
            engine.backup_to(conn, dest)
        assert dest.read_bytes() == b"pre-existing"
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------------
# group commit
# --------------------------------------------------------------------------------------------------


def _assert_commit_counts(trace, *, begins, commits):
    begin_events = [s for s in trace if s.strip().upper().startswith("BEGIN")]
    commit_events = [s for s in trace if s.strip().upper().startswith("COMMIT")]
    assert len(begin_events) == begins, begin_events
    assert len(commit_events) == commits, commit_events


def test_group_commit_resolves_n_futures_and_commits_once(tmp_path):
    db_path = tmp_path / "group.db"
    conn = engine.connect(db_path)
    try:
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, seq INTEGER, body TEXT)")
        trace: list[str] = []
        conn.set_trace_callback(trace.append)

        writer = engine.GroupCommitWriter(conn, max_batch=512, slow_ms=5000.0)
        try:
            # Hold the write lock so the worker's BEGIN IMMEDIATE blocks while every submit lands;
            # releasing it then lets one drain cover the whole burst (deterministic, no sleeps).
            locker = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
            locker.execute("BEGIN IMMEDIATE")
            try:
                futures = [
                    writer.submit("INSERT INTO events (seq, body) VALUES (?, ?)", (i, f"e{i}"))
                    for i in range(40)
                ]
            finally:
                locker.commit()
                locker.close()

            assert writer.close(timeout=30.0) is True
        finally:
            writer.close(timeout=5.0)

        assert [future.result(0) for future in futures] == [1] * 40
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 40
        assert conn.execute("SELECT count(DISTINCT seq) FROM events").fetchone()[0] == 40
        _assert_commit_counts(trace, begins=1, commits=1)
        stats = writer.stats()
        assert stats["batches"] == 1
        assert stats["statements"] == 40
        assert stats["batch_failures"] == 0
    finally:
        conn.close()


def test_bad_statement_fails_only_its_own_future(tmp_path):
    conn = engine.connect(tmp_path / "bad.db")
    try:
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        writer = engine.GroupCommitWriter(conn, max_batch=64, slow_ms=5000.0)
        try:
            good = [writer.submit("INSERT INTO events (body) VALUES (?)", (f"g{i}",)) for i in range(6)]
            bad = writer.submit("INSERT INTO events (body) VALUES (NULL)")
            missing_table = writer.submit("INSERT INTO does_not_exist (body) VALUES ('x')")
            assert writer.close(timeout=30.0) is True
        finally:
            writer.close(timeout=5.0)

        assert [future.result(0) for future in good] == [1] * 6
        with pytest.raises(sqlite3.IntegrityError):
            bad.result(0)
        with pytest.raises(sqlite3.OperationalError):
            missing_table.result(0)

        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 6
        assert conn.execute(
            "SELECT count(*) FROM events WHERE body LIKE 'g%'"
        ).fetchone()[0] == 6
        stats = writer.stats()
        assert stats["batch_failures"] >= 1
        assert stats["statement_failures"] >= 1
        assert stats["statements"] == 6
    finally:
        conn.close()


def test_close_drains_queued_work(tmp_path):
    conn = engine.connect(tmp_path / "drain.db")
    try:
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, seq INTEGER)")
        writer = engine.GroupCommitWriter(conn, max_queue=500, max_batch=8, slow_ms=5000.0)
        futures = [writer.submit("INSERT INTO events (seq) VALUES (?)", (i,)) for i in range(75)]

        assert writer.close(timeout=30.0) is True

        assert all(future.done() for future in futures)
        assert [future.exception() for future in futures] == [None] * 75
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 75
        assert conn.execute("SELECT count(DISTINCT seq) FROM events").fetchone()[0] == 75
        with pytest.raises(RuntimeError):
            writer.submit("INSERT INTO events (seq) VALUES (-1)")
        assert writer.close() is True  # idempotent
    finally:
        conn.close()


def test_slow_batch_is_logged_to_log_path(tmp_path):
    conn = engine.connect(tmp_path / "logged.db")
    try:
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, seq INTEGER)")
        log_path = tmp_path / "logs" / "group_commit.jsonl"
        writer = engine.GroupCommitWriter(conn, log_path=log_path, slow_ms=0.0)
        future = writer.submit("INSERT INTO events (seq) VALUES (1)")
        writer.submit("INSERT INTO nope (seq) VALUES (1)")
        assert writer.close(timeout=30.0) is True
        assert future.result(0) == 1
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines, "expected at least one slow-batch record"
        assert any("slow_batch" in line or "batch_failed" in line for line in lines)
    finally:
        conn.close()
