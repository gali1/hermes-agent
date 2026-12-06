"""Read-split tests: ``storage.read_driver`` and ``sqlite_support.read_connection``.

The split is opt-in and off by default. These tests prove (1) the default follows
``storage.engine`` and opens no second connection, (2) an explicit ``sqlite3`` read driver
opens a reusable ``PRAGMA query_only=ON`` connection, (3) unknown values fail open with one
log line, and (4) a committed write is visible to the read handle (WAL co-reader).
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # tests/ has no conftest under --noconftest; make the repo root importable
    sys.path.insert(0, str(ROOT))

import hermes_state_engine as engine
import sqlite_support


@pytest.fixture(autouse=True)
def _fresh_read_registry():
    """Each test starts and ends with no read handles registered."""
    sqlite_support.close_read_connections()
    engine._ignored_read_drivers.clear()
    yield
    sqlite_support.close_read_connections()


def _force_read_driver(monkeypatch, driver):
    """Make ``read_connection`` resolve ``storage.read_driver`` without reading a config file."""
    monkeypatch.setattr(engine, "read_driver_from_config", lambda cfg=None: driver)


# --------------------------------------------------------------------------------------------------
# configuration key: default follows storage.engine, unknown values fail open
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"storage": None},
        {"storage": {}},
        {"storage": {"read_driver": None}},
        {"storage": {"read_driver": ""}},
        {"storage": {"read_driver": "   "}},
        {"storage": {"engine": "libsql"}},  # engine never implies a read split
    ],
)
def test_read_driver_default_is_follow_storage_engine(cfg):
    assert engine.read_driver_from_config(cfg) is None


@pytest.mark.parametrize("value", ["sqlite3", "SQLite", " sqlite3 "])
def test_read_driver_accepts_sqlite3_and_alias(value):
    assert engine.read_driver_from_config({"storage": {"read_driver": value}}) == "sqlite3"


def test_unknown_read_driver_falls_back_and_logs_one_line(caplog):
    cfg = {"storage": {"read_driver": "duckdb"}}
    with caplog.at_level(logging.WARNING, logger="hermes.state_engine"):
        assert engine.read_driver_from_config(cfg) is None
        assert engine.read_driver_from_config(cfg) is None  # deduped per process per value
    records = [r for r in caplog.records if "storage.read_driver" in r.getMessage()]
    assert len(records) == 1, [r.getMessage() for r in records]
    assert "following storage.engine" in records[0].getMessage()


def test_libsql_read_driver_is_not_implemented_and_follows_engine(caplog):
    """Only sqlite3 has a separate read path; libsql names a writer engine, not a read driver."""
    with caplog.at_level(logging.WARNING, logger="hermes.state_engine"):
        assert engine.read_driver_from_config({"storage": {"read_driver": "libsql"}}) is None
    assert any("storage.read_driver" in r.getMessage() for r in caplog.records)


def test_non_string_read_driver_fails_open(caplog):
    with caplog.at_level(logging.WARNING, logger="hermes.state_engine"):
        assert engine.read_driver_from_config({"storage": {"read_driver": 3}}) is None
    assert any("storage.read_driver" in r.getMessage() for r in caplog.records)


def test_default_config_declares_read_driver_off():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert "read_driver" in DEFAULT_CONFIG["storage"]
    assert DEFAULT_CONFIG["storage"]["read_driver"] is None


# --------------------------------------------------------------------------------------------------
# default-off: the engine in use and the number of connections are unchanged
# --------------------------------------------------------------------------------------------------


def test_read_driver_unset_opens_no_second_connection(tmp_path, monkeypatch):
    """Default config: open_db makes exactly one stdlib connection and read_connection is a no-op."""
    monkeypatch.setattr(engine, "engine_from_config", lambda cfg=None: "sqlite3")
    _force_read_driver(monkeypatch, None)
    opened: list[object] = []
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        opened.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite_support.sqlite3, "connect", counting_connect)
    db_path = tmp_path / "state.db"
    conn = sqlite_support.open_db(db_path, db_label="state.db")
    try:
        assert type(conn) is sqlite3.Connection
        assert len(opened) == 1, f"open_db opened {len(opened)} connections: {opened}"
        assert sqlite_support.read_connection(db_path) is None
        assert len(opened) == 1, "read_connection must not open a connection when following engine"
    finally:
        conn.close()


def test_read_driver_key_does_not_change_engine_resolution():
    """Adding storage.read_driver (including null) must not perturb storage.engine resolution."""
    cases = [
        {"storage": {"engine": "sqlite3"}},
        {"storage": {"engine": "sqlite3", "read_driver": None}},
        {"storage": {"engine": "libsql", "read_driver": None}},
        {"storage": {"engine": "libsql"}},
        {"storage": {"engine": "mysql", "read_driver": None}},
    ]
    for cfg in cases:
        without_read_driver = {"storage": {k: v for k, v in cfg["storage"].items() if k != "read_driver"}}
        assert engine.engine_from_config(cfg) == engine.engine_from_config(without_read_driver), cfg


# --------------------------------------------------------------------------------------------------
# sqlite3 read handle: query_only, reuse, no journal_mode/synchronous authority
# --------------------------------------------------------------------------------------------------


def _seed(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("INSERT INTO t (body) VALUES ('kept')")
        conn.commit()
    finally:
        conn.close()


def test_read_connection_is_query_only_and_reused(tmp_path, monkeypatch):
    _force_read_driver(monkeypatch, "sqlite3")
    db_path = tmp_path / "state.db"
    _seed(db_path)

    first = sqlite_support.read_connection(db_path)
    assert first is not None
    assert type(first) is sqlite3.Connection
    assert int(first.execute("PRAGMA query_only").fetchone()[0]) == 1
    assert first.execute("SELECT body FROM t WHERE id = 1").fetchone()[0] == "kept"
    assert sqlite_support.read_connection(db_path) is first, "read handle must be reused, not per query"

    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        first.execute("INSERT INTO t (id, body) VALUES (2, 'nope')")


def test_read_connection_does_not_set_journal_mode_or_synchronous(tmp_path, monkeypatch):
    _force_read_driver(monkeypatch, "sqlite3")
    db_path = tmp_path / "state.db"
    _seed(db_path)
    before = sqlite3.connect(db_path).execute("PRAGMA journal_mode").fetchone()[0]

    conn = sqlite_support.read_connection(db_path)
    assert conn is not None
    assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 2  # SQLite default, untouched by us
    # The read handle must not have flipped the file's mode (a journal_mode assert reads the header).
    assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == str(before).lower()


def test_read_connection_never_creates_a_missing_database(tmp_path, monkeypatch):
    _force_read_driver(monkeypatch, "sqlite3")
    db_path = tmp_path / "absent.db"
    assert sqlite_support.read_connection(db_path) is None
    assert not db_path.exists()
    assert not Path(str(db_path) + "-wal").exists()


@pytest.mark.parametrize("target", [":memory:", "file::memory:?cache=shared"])
def test_read_connection_skips_uri_and_memory_targets(target, monkeypatch):
    _force_read_driver(monkeypatch, "sqlite3")
    assert sqlite_support.read_connection(target) is None


# --------------------------------------------------------------------------------------------------
# WAL co-reader: a write committed through the engine connection is visible to the read handle
# --------------------------------------------------------------------------------------------------


def test_committed_write_is_visible_to_read_handle_and_a_separate_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "engine_from_config", lambda cfg=None: "sqlite3")
    _force_read_driver(monkeypatch, "sqlite3")
    db_path = tmp_path / "state.db"

    writer = sqlite_support.open_db(db_path, db_label="state.db")
    try:
        assert str(writer.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        writer.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, body TEXT)")

        reader = sqlite_support.read_connection(db_path)
        assert reader is not None
        assert reader.execute("SELECT count(*) FROM messages").fetchone()[0] == 0

        writer.execute("INSERT INTO messages (body) VALUES ('committed through the writer')")
        writer.commit()  # open_db keeps sqlite3's legacy transaction control; a write is visible after commit

        # Same read handle (opened before the write) sees the committed WAL frame...
        assert reader.execute("SELECT count(*) FROM messages").fetchone()[0] == 1
        # ...and so does a brand-new stdlib connection opened afterwards.
        other = sqlite3.connect(db_path)
        try:
            assert other.execute("SELECT body FROM messages").fetchone()[0] == "committed through the writer"
        finally:
            other.close()
    finally:
        writer.close()


def test_close_read_connections_is_scoped_and_idempotent(tmp_path, monkeypatch):
    _force_read_driver(monkeypatch, "sqlite3")
    one, two = tmp_path / "one.db", tmp_path / "two.db"
    _seed(one)
    _seed(two)
    first = sqlite_support.read_connection(one)
    second = sqlite_support.read_connection(two)
    assert first is not None and second is not None

    assert sqlite_support.close_read_connections(one) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        first.execute("SELECT 1")
    assert second.execute("SELECT count(*) FROM t").fetchone()[0] == 1
    # Reopening after close gives a fresh usable handle.
    assert sqlite_support.read_connection(one) is not first
    assert sqlite_support.close_read_connections() == 2
    assert sqlite_support.close_read_connections() == 0
