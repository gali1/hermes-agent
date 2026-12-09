#!/usr/bin/env python3
"""Opt-in audit trail for shell commands run through the terminal tool.

Rows live in the profile's own ``state.db`` (the same file that holds ``sessions`` and
``messages``) in a dedicated ``command_log`` table, so an audit query can JOIN
``sessions`` for platform / start time instead of duplicating those columns. Config
section ``command_log`` (registered in ``hermes_cli/config_defaults.py``)::

    command_log:
      enabled: false                     # default: nothing is recorded at all
      path: ~/.hermes/logs/commands.log  # fallback only, used when state.db is unwritable
      redact: true                       # mask secret values in the STORED text only

The table (created idempotently on first use, never touching conversation tables)::

    CREATE TABLE IF NOT EXISTS command_log (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        ts           TEXT NOT NULL,   -- ISO8601 UTC, when the command ran
        session_id   TEXT,            -- sessions.id (JOIN for source / started_at / cwd)
        session_key  TEXT,
        cwd          TEXT,
        backend      TEXT,            -- local / docker / ssh / sandbox
        command      TEXT NOT NULL,   -- human readable: newlines -> " ; ", tabs -> "\\t"
        redacted     INTEGER NOT NULL DEFAULT 1,
        duration_ms  INTEGER,
        exit_code    INTEGER
    );

Foreground commands are recorded once, on completion, with ``exit_code`` and
``duration_ms``; background submissions are inserted at spawn (a row exists even if the
process never reports back) and filled in from the process registry when the process
finishes. Both paths are strictly best-effort: a locked/readonly DB falls back to the
``path`` file and any other failure is swallowed, so auditing can never fail a tool call.
Redaction only affects the stored text — the executed command is never rewritten.
"""

import logging
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("tools.terminal_tool")

DEFAULT_PATH = "~/.hermes/logs/commands.log"

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS command_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    session_id  TEXT,
    session_key TEXT,
    cwd         TEXT,
    backend     TEXT,
    command     TEXT NOT NULL,
    redacted    INTEGER NOT NULL DEFAULT 1,
    duration_ms INTEGER,
    exit_code   INTEGER
)
"""

_TABLE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_command_log_session ON command_log(session_id, ts)",
    "CREATE INDEX IF NOT EXISTS idx_command_log_ts ON command_log(ts)",
)

_INSERT_SQL = (
    "INSERT INTO command_log "
    "(ts, session_id, session_key, cwd, backend, command, redacted, duration_ms, exit_code) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

# VALUE=... assignments for secret-looking names (API_KEY=, TOKEN=, SECRET=, PASSWORD=,
# CLIENT_SECRET=, AWS_ACCESS_KEY_ID=, ...). A flag such as --password=X lands here too:
# "password" is a word after the "-", so \b matches and the NAME is preserved.
_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (?P<name>\b[A-Za-z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)[A-Za-z0-9_]*)
    (?P<sep>\s*=\s*)
    (?P<value>"[^"]*"|'[^']*'|\S+)
    """
)

# Space-separated secret flags: --password value, --token=abc, -p secret.
_SECRET_FLAG_RE = re.compile(
    r"""(?ix)
    (?P<flag>--?(?:password|passwd|token|api[_-]?key|secret|access[_-]?key|client[_-]?secret))
    (?P<sep>\s+|=)
    (?P<value>"[^"]*"|'[^']*'|\S+)
    """
)

# "Authorization: Bearer <token>".
_BEARER_RE = re.compile(r"(?i)\b(Bearer)(\s+)(?!\[REDACTED\])\S+")

_REDACTED = "[REDACTED]"

_TRUTHY = frozenset({"1", "true", "yes", "on", "enabled"})

# One warning per process per failure kind — a broken audit sink must not spam the log.
_WARNED: set[str] = set()


def _truthy(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in _TRUTHY


def _warn_once(kind: str, message: str, *args: Any) -> None:
    if kind in _WARNED:
        return
    _WARNED.add(kind)
    logger.warning(message, *args)


def _section() -> dict:
    """The ``command_log`` config section ({} when unavailable)."""
    try:
        from hermes_cli.config import load_config_readonly

        section = (load_config_readonly() or {}).get("command_log")
        return section if isinstance(section, dict) else {}
    except Exception:  # a broken/unreadable config must not break the tool call
        logger.debug("command_log config read failed", exc_info=True)
        return {}


def state_db_path() -> Path:
    """The profile's ``state.db`` (follows ``HERMES_HOME`` / the active scope)."""
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "state.db"


def audit_enabled() -> bool:
    """True when ``command_log.enabled`` is set. Never raises; cheap config read.

    Call sites use this to skip work (like resolving the command's cwd) entirely while
    auditing is off, which is the default.
    """
    return _truthy(_section().get("enabled"), default=False)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotent DDL: the audit table and its two indexes only."""
    conn.execute(_TABLE_DDL)
    for ddl in _TABLE_INDEXES:
        conn.execute(ddl)
    conn.commit()


def _open() -> sqlite3.Connection:
    """Open ``state.db`` through the repo's shared connection helper (WAL + busy timeout)."""
    from sqlite_support import open_db

    return open_db(
        state_db_path(),
        db_label="state.db",
        busy_timeout_ms=5000,
        initialize=_ensure_schema,
    )


def _close(conn: sqlite3.Connection) -> None:
    """Close without letting a failed close() turn a committed write into a raise."""
    try:
        conn.close()
    except Exception:
        logger.debug("command_log close failed", exc_info=True)


def redact_command(command: str) -> str:
    """Mask obvious secret VALUES in *command* for the audit log."""
    text = "" if command is None else str(command)
    text = _SECRET_ASSIGNMENT_RE.sub(lambda m: f"{m.group('name')}{m.group('sep')}{_REDACTED}", text)
    text = _SECRET_FLAG_RE.sub(lambda m: f"{m.group('flag')}{m.group('sep')}{_REDACTED}", text)
    text = _BEARER_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", text)
    return text


def _one_line(value: Any, newline_token: str = " ; ") -> str:
    """Collapse newlines and escape tabs so the text can never forge a second record."""
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]*\n+[ \t]*", newline_token, text)
    return text.replace("\t", "\\t").strip()


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_log_line(
    command: str,
    *,
    cwd: Optional[str] = None,
    env_type: Optional[str] = None,
    session_key: str = "",
    redact: bool = True,
    timestamp: Optional[str] = None,
) -> str:
    """The tab-separated line written to the ``path`` fallback file (no trailing newline)."""
    logged = redact_command(command) if redact else ("" if command is None else str(command))
    return "\t".join([
        timestamp or _utc_timestamp(),
        _one_line(session_key),
        _one_line(cwd),
        _one_line(env_type),
        _one_line(logged),
    ])


def exit_code_from_result(result: Any) -> Optional[int]:
    """``exit_code`` from a terminal tool result (JSON string or dict), else None."""
    try:
        import json

        payload = json.loads(result) if isinstance(result, str) else result
        code = payload.get("exit_code") if isinstance(payload, dict) else None
        return int(code) if code is not None else None
    except Exception:
        return None


def _append_file_fallback(cfg: dict, *, command: str, cwd: Optional[str],
                          env_type: Optional[str], session_key: str, redact: bool) -> bool:
    """Last-resort append to ``command_log.path``; False when even that fails."""
    target = os.path.expanduser(str(cfg.get("path") or DEFAULT_PATH).strip() or DEFAULT_PATH)
    try:
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = format_log_line(
            command, cwd=cwd, env_type=env_type, session_key=session_key, redact=redact,
        )
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return True
    except Exception:
        logger.debug("command_log file fallback failed", exc_info=True)
        return False


def record_command(
    command: str,
    *,
    cwd: Optional[str] = None,
    env_type: Optional[str] = None,
    session_key: str = "",
    session_id: Optional[str] = None,
    exit_code: Optional[int] = None,
    duration_ms: Optional[int] = None,
    timestamp: Optional[str] = None,
) -> Optional[int]:
    """Store one ``command_log`` row when ``command_log.enabled`` is set.

    Returns the row id (so a background caller can fill in ``exit_code``/``duration_ms``
    when the process finishes), or None when logging is disabled or the write failed.
    Never raises: the terminal tool must behave identically with or without an audit sink.
    """
    try:
        cfg = _section()
        if not _truthy(cfg.get("enabled"), default=False):
            return None
        redact = _truthy(cfg.get("redact"), default=True)
        stored = redact_command(command) if redact else ("" if command is None else str(command))
        row = (
            timestamp or _utc_timestamp(),
            session_id or None,
            session_key or None,
            _one_line(cwd) or None,
            _one_line(env_type) or None,
            _one_line(stored),
            1 if redact else 0,
            duration_ms,
            exit_code,
        )
        conn = _open()
        try:
            cur = conn.execute(_INSERT_SQL, row)
            conn.commit()
            return int(cur.lastrowid) if cur.lastrowid is not None else None
        finally:
            _close(conn)
    except sqlite3.OperationalError as exc:
        # Locked / readonly / disk trouble: keep the audit trail by falling back to the file.
        _warn_once("db", "command_log: state.db write failed (%s); appending to the fallback file", exc)
        try:
            cfg = _section()
            _append_file_fallback(
                cfg, command=command, cwd=cwd, env_type=env_type, session_key=session_key,
                redact=_truthy(cfg.get("redact"), default=True),
            )
        except Exception:
            logger.debug("command_log fallback raised", exc_info=True)
        return None
    except Exception:
        logger.debug("command_log insert failed", exc_info=True)
        return None


def finish_command(
    row_id: Optional[int],
    *,
    exit_code: Optional[int] = None,
    duration_ms: Optional[int] = None,
) -> None:
    """Fill in ``exit_code``/``duration_ms`` for a row inserted at spawn. Never raises."""
    if not row_id:
        return
    try:
        conn = _open()
        try:
            conn.execute(
                "UPDATE command_log SET exit_code = ?, duration_ms = ? WHERE id = ?",
                (exit_code, duration_ms, int(row_id)),
            )
            conn.commit()
        finally:
            _close(conn)
    except sqlite3.OperationalError as exc:
        _warn_once("update", "command_log: could not record completion for row %s (%s)", row_id, exc)
    except Exception:
        logger.debug("command_log update failed", exc_info=True)
