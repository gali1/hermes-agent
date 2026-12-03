"""F5 time-travel audit for the session store: an append-only ``msg_audit`` log plus ``known_at``.

The audit records only what is needed to answer "which messages existed at time *T*": the
operation, the message id, its session, the length of the content that was replaced or
removed, and the wall-clock time of the operation in fractional Unix seconds. Message
content itself is never copied into the audit table.

The timestamp of an audit row comes from SQLite itself so it shares the database clock
with ``messages.timestamp``. ``unixepoch('subsec')`` (sub-second resolution) exists only
on SQLite >= 3.42, so the expression is selected once per SQLite version and the choice is
recorded in :data:`SELECTED_TIMESTAMP_FUNCTION` / :func:`timestamp_selection`.

Import-safe: importing this module opens no database and reads no files. Nothing here
raises for a missing database file; only a caller that opened a connection can fail on
schema problems, and even then :func:`install_audit` reports a missing ``messages`` table
instead of raising.
"""

from __future__ import annotations

import sqlite3
from typing import Any

__all__ = [
    "MIN_SUBSEC_SQLITE_VERSION",
    "SUBSEC_TIMESTAMP_SQL",
    "SECONDS_TIMESTAMP_SQL",
    "install_audit",
    "known_at",
    "timestamp_function",
    "timestamp_selection",
]

#: First SQLite release with ``unixepoch('subsec')``.
MIN_SUBSEC_SQLITE_VERSION = (3, 42, 0)

SUBSEC_TIMESTAMP_SQL = "unixepoch('subsec')"
SECONDS_TIMESTAMP_SQL = "strftime('%s','now')"

# Detection runs once per SQLite version string; the last result is also recorded here.
_DETECTIONS: dict[str, str] = {}
SELECTED_TIMESTAMP_FUNCTION: str | None = None
_LAST_SELECTION: dict[str, Any] = {
    "sqlite_version": None,
    "function": None,
    "subsec": False,
}

_AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS msg_audit (
    seq INTEGER PRIMARY KEY,
    ts REAL,
    op TEXT,
    message_id INTEGER,
    session_id TEXT,
    old_len INTEGER
)
"""

_UPDATE_TRIGGER = "messages_audit_update"
_DELETE_TRIGGER = "messages_audit_delete"

_UPDATE_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS messages_audit_update
AFTER UPDATE OF content ON messages
FOR EACH ROW
BEGIN
    INSERT INTO msg_audit (ts, op, message_id, session_id, old_len)
    VALUES ({ts}, 'UPDATE', OLD.id, OLD.session_id, length(COALESCE(OLD.content, '')));
END
"""

_DELETE_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS messages_audit_delete
AFTER DELETE ON messages
FOR EACH ROW
BEGIN
    INSERT INTO msg_audit (ts, op, message_id, session_id, old_len)
    VALUES ({ts}, 'DELETE', OLD.id, OLD.session_id, length(COALESCE(OLD.content, '')));
END
"""


def _version_tuple(version: str) -> tuple[int, ...]:
    """``"3.53.1"`` -> ``(3, 53, 1)``; trailing non-numeric suffixes are ignored."""
    parts: list[int] = []
    for chunk in version.split("."):
        digits = ""
        for char in chunk:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _select_timestamp_expression(conn: sqlite3.Connection) -> str:
    """Pick the audit timestamp expression for this connection's SQLite, once per version."""
    global SELECTED_TIMESTAMP_FUNCTION

    try:
        row = conn.execute("SELECT sqlite_version()").fetchone()
        version = str(row[0]) if row else ""
    except sqlite3.Error:
        version = ""

    cached = _DETECTIONS.get(version)
    if cached is not None:
        function = cached
    else:
        function = (
            SUBSEC_TIMESTAMP_SQL
            if _version_tuple(version) >= MIN_SUBSEC_SQLITE_VERSION
            else SECONDS_TIMESTAMP_SQL
        )
        _DETECTIONS[version] = function

    SELECTED_TIMESTAMP_FUNCTION = function
    _LAST_SELECTION.update(
        sqlite_version=version,
        function=function,
        subsec=function == SUBSEC_TIMESTAMP_SQL,
    )
    return function


def timestamp_function(conn: sqlite3.Connection | None = None) -> str:
    """The audit timestamp expression in use; detects from ``conn`` when one is given."""
    if conn is not None:
        return _select_timestamp_expression(conn)
    if SELECTED_TIMESTAMP_FUNCTION is not None:
        return SELECTED_TIMESTAMP_FUNCTION
    return SUBSEC_TIMESTAMP_SQL


def timestamp_selection() -> dict[str, Any]:
    """Record of the last detection: SQLite version, expression chosen, and whether it is sub-second."""
    return dict(_LAST_SELECTION)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def install_audit(conn: sqlite3.Connection) -> dict[str, Any]:
    """Create ``msg_audit`` and the two content-audit triggers; safe to call repeatedly.

    Returns a record of what was installed: the audit table, the triggers this call (re)used,
    and the timestamp expression chosen by the version guard. When the store has no
    ``messages`` table yet the audit table is still created and the triggers are skipped,
    so a caller can install early and re-run after the schema lands.
    """
    conn.execute(_AUDIT_TABLE_SQL)
    timestamp_sql = _select_timestamp_expression(conn)

    installed: list[str] = []
    if _table_exists(conn, "messages"):
        conn.execute(_UPDATE_TRIGGER_SQL.format(ts=timestamp_sql))
        conn.execute(_DELETE_TRIGGER_SQL.format(ts=timestamp_sql))
        installed = [_UPDATE_TRIGGER, _DELETE_TRIGGER]

    return {
        "msg_audit": True,
        "triggers": installed,
        "timestamp_function": timestamp_sql,
        "sqlite_version": _LAST_SELECTION["sqlite_version"],
    }


def _delete_rows(
    conn: sqlite3.Connection, session_id: str
) -> list[tuple[int, float]]:
    """``(message_id, ts)`` for every audited delete in the session, oldest first."""
    try:
        rows = conn.execute(
            "SELECT message_id, ts FROM msg_audit"
            " WHERE op = 'DELETE' AND session_id = ? ORDER BY seq",
            (session_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        # No audit installed on this store: time travel degrades to "what survives now".
        return []
    return [(int(row[0]), float(row[1] or 0.0)) for row in rows if row[0] is not None]


def known_at(conn: sqlite3.Connection, session_id: str, ts: float) -> set[int]:
    """Message ids of ``session_id`` that existed at Unix time ``ts``.

    Live rows count when ``messages.timestamp <= ts``. A row deleted after ``ts`` also
    existed then, so its id is recovered from the audit trail; ids are AUTOINCREMENT and
    therefore ordered by insert time, so a recovered id is only trusted when it sits below
    the highest id known to exist at ``ts``. With no surviving row at ``ts`` there is no
    insert-order horizon, and only the survivors (an empty set) are reported.
    """
    try:
        live_rows = conn.execute(
            "SELECT id FROM messages WHERE session_id = ? AND timestamp <= ?",
            (session_id, ts),
        ).fetchall()
    except sqlite3.OperationalError:
        return set()

    audits = _delete_rows(conn, session_id)
    deleted_after = {mid for mid, when in audits if when > ts}
    live = {int(row[0]) for row in live_rows if row[0] is not None}

    result = set(live)
    if not deleted_after or not live:
        # With no survivor at ``ts`` there is no insert-order horizon to bound a recovered
        # id, so a delete cannot prove the message existed back then: return the survivors.
        return result

    boundary = max(live)
    for message_id in deleted_after:
        # A delete recorded after ``ts`` cannot have removed it earlier; the id bound keeps
        # rows inserted after ``ts`` out when any survivor pins the insert-order horizon.
        if message_id <= boundary:
            result.add(message_id)
    return result
