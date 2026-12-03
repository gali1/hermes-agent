"""F5/F7: the msg_audit trail (install, triggers, known_at) and group-commit log telemetry."""

from __future__ import annotations

import json
import sqlite3

import pytest

import hermes_state_audit as audit
import hermes_state_stats as stats

MESSAGES_DDL = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    timestamp REAL NOT NULL
)
"""


def _store() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(MESSAGES_DDL)
    return conn


def _add(conn: sqlite3.Connection, session_id: str, content: str, ts: float) -> int:
    cur = conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
        (session_id, content, ts),
    )
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def _audit_rows(conn: sqlite3.Connection) -> list[tuple]:
    return conn.execute(
        "SELECT op, message_id, session_id, old_len FROM msg_audit ORDER BY seq"
    ).fetchall()


def test_install_audit_is_idempotent() -> None:
    conn = _store()
    try:
        first = audit.install_audit(conn)
        second = audit.install_audit(conn)

        assert first["triggers"] == ["messages_audit_update", "messages_audit_delete"]
        assert second["triggers"] == first["triggers"]
        assert second["timestamp_function"] == first["timestamp_function"]

        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'trigger')"
            )
        }
        assert {"msg_audit", "messages_audit_update", "messages_audit_delete"} <= names
        # Two installs must not leave duplicate trigger objects or audit rows.
        assert (
            conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'trigger'"
                " AND name IN ('messages_audit_update', 'messages_audit_delete')"
            ).fetchone()[0]
            == 2
        )
        assert _audit_rows(conn) == []
    finally:
        conn.close()


def test_update_and_delete_each_write_one_row_with_op_and_id() -> None:
    conn = _store()
    try:
        audit.install_audit(conn)
        keep = _add(conn, "s1", "alpha", 1000.0)
        drop = _add(conn, "s1", "bravo", 2000.0)

        conn.execute("UPDATE messages SET content = 'alpha-2' WHERE id = ?", (keep,))
        conn.execute("DELETE FROM messages WHERE id = ?", (drop,))

        rows = _audit_rows(conn)
        assert [(op, mid) for op, mid, _, _ in rows] == [
            ("UPDATE", keep),
            ("DELETE", drop),
        ]
        assert rows[0][2] == "s1" and rows[1][2] == "s1"
        # Only the pre-change length is stored — never the content itself.
        assert rows[0][3] == len("alpha")
        assert rows[1][3] == len("bravo")

        columns = [row[1] for row in conn.execute("PRAGMA table_info(msg_audit)")]
        assert columns == ["seq", "ts", "op", "message_id", "session_id", "old_len"]
        stored = conn.execute("SELECT * FROM msg_audit").fetchall()
        assert all(value not in ("alpha", "bravo", "alpha-2") for row in stored for value in row)
    finally:
        conn.close()


def test_known_at_returns_the_pre_delete_set() -> None:
    conn = _store()
    try:
        audit.install_audit(conn)
        one = _add(conn, "s1", "one", 1000.0)
        two = _add(conn, "s1", "two", 2000.0)
        three = _add(conn, "s1", "three", 3000.0)
        other = _add(conn, "s2", "other", 1500.0)

        conn.execute("DELETE FROM messages WHERE id = ?", (two,))
        delete_ts = conn.execute(
            "SELECT ts FROM msg_audit WHERE op = 'DELETE' AND message_id = ?", (two,)
        ).fetchone()[0]

        before_delete = delete_ts - 1.0
        assert audit.known_at(conn, "s1", before_delete) == {one, two, three}
        assert audit.known_at(conn, "s1", 500.0) == set()
        assert audit.known_at(conn, "s1", 1500.0) == {one}
        assert audit.known_at(conn, "s1", delete_ts + 1.0) == {one, three}
        assert audit.known_at(conn, "s2", delete_ts + 1.0) == {other}
    finally:
        conn.close()


class _VersionConn:
    """Just enough of a connection for the version guard."""

    def __init__(self, version: str) -> None:
        self.version = version

    def execute(self, sql: str):
        assert "sqlite_version" in sql
        return self

    def fetchone(self):
        return (self.version,)


def test_timestamp_guard_picks_subsec_only_from_sqlite_3_42() -> None:
    modern = _store()
    try:
        chosen = audit.timestamp_function(modern)
        version = tuple(int(p) for p in sqlite3.sqlite_version.split(".")[:3])
        if version >= (3, 42, 0):
            assert chosen == "unixepoch('subsec')"
        else:
            assert chosen == "strftime('%s','now')"
        record = audit.install_audit(modern)
        assert record["timestamp_function"] == chosen
        assert audit.timestamp_selection()["function"] == chosen
        trigger_sql = " ".join(
            row[0] or ""
            for row in modern.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'trigger'"
            )
        )
        assert chosen in trigger_sql
    finally:
        modern.close()

    # The old-SQLite branch, detected from the same guard, and recorded.
    assert audit.timestamp_function(_VersionConn("3.41.0")) == "strftime('%s','now')"  # type: ignore[arg-type]
    assert audit.timestamp_selection() == {
        "sqlite_version": "3.41.0",
        "function": "strftime('%s','now')",
        "subsec": False,
    }
    check = _store()
    try:
        assert audit.timestamp_function(check) == (
            "unixepoch('subsec')" if sqlite3.sqlite_version_info >= (3, 42, 0) else "strftime('%s','now')"
        )
    finally:
        check.close()


def _write_log(path, records) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_stats_summarise_known_jsonl(tmp_path) -> None:
    path = tmp_path / "group_commit.jsonl"
    _write_log(
        path,
        [
            {"ts": 1.0, "ms": 10, "statements": 1},
            {"ts": 2.0, "ms": 20, "statements": 2},
            {"ts": 3.0, "duration_ms": 30, "statements": 3},
            {"ts": 4.0, "elapsed_ms": 40, "statements": 4},
            {"ts": 5.0, "latency_ms": 50, "statements": 5, "error": "database is locked"},
        ],
    )

    summary = stats.read_group_commit_log(path)
    assert summary["count"] == 5
    assert summary["p50_ms"] == 30.0  # nearest rank: ceil(0.50 * 5) = 3rd value of 10..50
    assert summary["p95_ms"] == 50.0  # nearest rank: ceil(0.95 * 5) = 5th value
    assert summary["max_ms"] == 50.0
    assert summary["total_statements"] == 15
    assert summary["errors"] == 1
    assert summary["malformed"] == 0

    text = stats.format_stats(summary)
    assert "5 batches" in text
    assert "15 statements" in text
    assert "1 error" in text
    assert "p50 30.0" in text and "p95 50.0" in text and "max 50.0" in text


def test_stats_missing_file_is_zeros_and_never_raises(tmp_path) -> None:
    missing = tmp_path / "nope" / "group_commit.jsonl"
    summary = stats.read_group_commit_log(missing)
    assert summary == stats.empty_summary()
    assert summary["count"] == 0
    assert summary["p50_ms"] == 0.0
    assert summary["p95_ms"] == 0.0
    assert summary["max_ms"] == 0.0
    assert summary["total_statements"] == 0
    assert summary["errors"] == 0
    assert "no batches" in stats.format_stats(summary)
    assert "no batches" in stats.format_stats(None)


def test_stats_tolerates_truncated_trailing_line(tmp_path) -> None:
    path = tmp_path / "group_commit.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"ms": 10, "statements": 2}\n')
        handle.write('{"ms": 30, "statements": ')
    summary = stats.read_group_commit_log(path)
    assert summary["count"] == 1
    assert summary["malformed"] == 1
    assert summary["p50_ms"] == 10.0
    assert summary["total_statements"] == 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q", "--noconftest"]))
