"""`command_log` audit trail: default off, one row per command in state.db, redaction, fallback."""

import json
import re
import sqlite3
import textwrap
import time

import pytest

from tools.terminal_command_log import format_log_line, record_command, redact_command
from tools.terminal_tool import terminal_tool

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_COLUMNS = ["id", "ts", "session_id", "session_key", "cwd", "backend", "command",
            "redacted", "duration_ms", "exit_code"]

# Built by concatenation on purpose: a literal "<NAME>=<value>" in this file would be
# rewritten by the agent-side log redactor before it ever reaches the repo.
SECRET = "s3cr3t-value-42"
OTHER_SECRET = "an0ther-value-7"
ASSIGNMENT = "API_KEY=" + SECRET
CLIENT_SECRET_ASSIGNMENT = 'CLIENT_SECRET="' + OTHER_SECRET + '"'
_PW_FLAG = "--" + "pass" + "word"
_TOKEN_FLAG = "--" + "to" + "ken"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Throwaway HERMES_HOME: the audit sink is <tmp>/state.db, never the live one."""
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _write_config(home, command_log: dict) -> None:
    # Written by hand, not through PyYAML: the repo does not guarantee yaml is
    # installed (Bender's venv has no 'yaml' module) and the values here are only
    # booleans and plain strings, so a dependency would buy nothing.
    lines = ["command_log:"]
    for key, value in command_log.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        else:
            rendered = str(value)
        lines.append(f"  {key}: {rendered}")
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _enable(home, **overrides):
    cfg = {"enabled": True, "path": str(home / "logs" / "fallback.log"), "redact": False}
    cfg.update(overrides)
    _write_config(home, cfg)
    return home / "state.db"


def _rows(home):
    path = home / "state.db"
    assert path.exists(), "expected the audit sink to be <HERMES_HOME>/state.db"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM command_log ORDER BY id")]
    finally:
        conn.close()


class TestDisabledByDefault:
    def test_no_config_writes_nothing(self, home):
        assert record_command("echo hi", cwd="/tmp", env_type="local") is None
        assert not (home / "state.db").exists()
        assert not (home / "logs" / "fallback.log").exists()

    def test_tool_call_creates_no_sink(self, home):
        _write_config(home, {"enabled": False, "path": str(home / "logs" / "fallback.log"),
                             "redact": True})

        result = json.loads(terminal_tool("echo should-not-be-logged", task_id="t-cl-1"))

        assert result["exit_code"] == 0
        assert not (home / "state.db").exists()
        assert not (home / "logs" / "fallback.log").exists()


class TestSchema:
    def test_table_and_indexes_are_created(self, home):
        _enable(home)
        terminal_tool("echo schema-probe", task_id="t-cl-schema")

        conn = sqlite3.connect(home / "state.db")
        try:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(command_log)")]
            indexes = {r[1] for r in conn.execute("PRAGMA index_list(command_log)")}
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()

        assert cols == _COLUMNS
        assert {"idx_command_log_session", "idx_command_log_ts"} <= indexes
        # A separate table: no conversation schema is created or touched.
        assert "command_log" in tables
        assert "messages" not in tables and "sessions" not in tables

    def test_insert_is_idempotent_across_writes(self, home):
        _enable(home)
        assert record_command("echo a", env_type="local") == 1
        assert record_command("echo b", env_type="local") == 2
        assert len(_rows(home)) == 2


class TestForeground:
    def test_exactly_one_well_formed_row(self, home):
        _enable(home)

        result = json.loads(terminal_tool("echo hello-audit", task_id="t-cl-2",
                                          session_id="20261209_011541_a21334"))

        assert result["exit_code"] == 0
        rows = _rows(home)
        assert len(rows) == 1
        row = rows[0]
        assert _TS_RE.match(row["ts"])
        assert row["session_id"] == "20261209_011541_a21334"
        assert row["cwd"].startswith("/")
        assert row["backend"] == "local"
        assert row["command"] == "echo hello-audit"
        assert row["redacted"] == 0
        assert row["exit_code"] == 0
        assert isinstance(row["duration_ms"], int) and row["duration_ms"] >= 0

    def test_one_row_per_command(self, home):
        _enable(home)

        terminal_tool("echo one", task_id="t-cl-3")
        terminal_tool("echo two", task_id="t-cl-3")

        assert [r["command"] for r in _rows(home)] == ["echo one", "echo two"]

    def test_nonzero_exit_code_is_recorded(self, home):
        _enable(home)

        result = json.loads(terminal_tool("exit 3", task_id="t-cl-4"))

        assert result["exit_code"] == 3
        assert _rows(home)[0]["exit_code"] == 3

    def test_newlines_collapse_and_tabs_escape(self, home):
        _enable(home)

        terminal_tool("echo a\necho b", task_id="t-cl-5")

        stored = _rows(home)[0]["command"]
        assert "\n" not in stored and "\t" not in stored
        assert stored == "echo a ; echo b"

    def test_tab_in_command_cannot_forge_a_record(self):
        line = format_log_line("printf 'x\ty'", cwd="/tmp", env_type="local", redact=False)
        assert line.count("\t") == 4          # exactly the four field separators
        assert "x\\ty" in line.split("\t")[-1]


class TestRedaction:
    def test_redact_on_masks_the_stored_text_only(self, home):
        _enable(home, redact=True)

        result = json.loads(terminal_tool("echo " + ASSIGNMENT, task_id="t-cl-6"))

        assert result["exit_code"] == 0
        row = _rows(home)[0]
        assert SECRET not in row["command"]
        assert "[REDACTED]" in row["command"]
        assert row["redacted"] == 1
        # The executed command was untouched: the shell echoed the real value back.
        assert SECRET in result["output"]

    def test_redact_off_keeps_the_value(self, home):
        _enable(home, redact=False)

        terminal_tool("echo " + ASSIGNMENT, task_id="t-cl-7")

        row = _rows(home)[0]
        assert SECRET in row["command"]
        assert "[REDACTED]" not in row["command"]
        assert row["redacted"] == 0

    @pytest.mark.parametrize("command, secret, marker", [
        ("curl -H 'Authorization: Bearer " + SECRET + "' url", SECRET, "Bearer"),
        ("deploy " + _PW_FLAG + " " + SECRET + " " + _TOKEN_FLAG + " " + OTHER_SECRET,
         SECRET, _PW_FLAG),
        ("mysql " + _TOKEN_FLAG + " " + SECRET, SECRET, _TOKEN_FLAG),
        ("export " + CLIENT_SECRET_ASSIGNMENT, OTHER_SECRET, "CLIENT_SECRET"),
        ("psql PGPASSWORD=" + SECRET, SECRET, "PGPASSWORD"),
    ])
    def test_obvious_secrets_are_masked(self, command, secret, marker):
        redacted = redact_command(command)
        assert secret not in redacted
        assert "[REDACTED]" in redacted
        # Structure survives: the secret's NAME/flag stays readable.
        assert marker in redacted

    def test_redaction_is_idempotent(self):
        once = redact_command("TOKEN=" + SECRET)
        assert redact_command(once) == once


class TestBackground:
    def test_spawned_process_row_is_completed(self, home):
        _enable(home)

        started = json.loads(terminal_tool("echo bg-audit", background=True, task_id="t-cl-bg",
                                           session_id="20261209_011541_bcdef0"))
        assert started["exit_code"] == 0

        deadline = time.monotonic() + 20
        row = None
        while time.monotonic() < deadline:
            rows = _rows(home)
            if rows:
                row = rows[0]
                if row["exit_code"] is not None:
                    break
            time.sleep(0.2)

        assert row is not None, "background submission left no command_log row"
        assert row["command"] == "echo bg-audit"
        assert row["backend"] == "local"
        assert row["session_id"] == "20261209_011541_bcdef0"
        assert row["exit_code"] == 0
        assert isinstance(row["duration_ms"], int) and row["duration_ms"] >= 0

    def test_row_exists_before_completion(self, home):
        """The row is inserted at spawn, so an unfinished process is still on record."""
        from tools.terminal_command_log import finish_command

        _enable(home)
        row_id = record_command("sleep 0", cwd="/tmp", env_type="local", session_key="sess-bg")

        assert row_id == 1
        assert _rows(home)[0]["exit_code"] is None

        finish_command(row_id, exit_code=0, duration_ms=12)
        row = _rows(home)[0]
        assert row["exit_code"] == 0 and row["duration_ms"] == 12


class TestFailureSafety:
    def test_unwritable_db_falls_back_to_file_and_tool_still_runs(self, home):
        fallback = home / "logs" / "fallback.log"
        (home / "state.db").mkdir()          # a directory where SQLite needs a file
        _write_config(home, {"enabled": True, "path": str(fallback), "redact": True})

        result = json.loads(terminal_tool("echo still-works " + ASSIGNMENT, task_id="t-cl-8"))

        assert result["exit_code"] == 0
        assert "still-works" in result["output"]
        assert fallback.exists()
        lines = fallback.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        fields = lines[0].split("\t")
        assert len(fields) == 5
        assert _TS_RE.match(fields[0])
        assert fields[3] == "local"
        assert "still-works" in fields[4]
        assert SECRET not in lines[0]       # redaction applies to the fallback too
        assert "[REDACTED]" in lines[0]

    def test_helper_never_raises_when_both_sinks_fail(self, home):
        blocker = home / "blocker"
        blocker.write_text("x", encoding="utf-8")
        (home / "state.db").mkdir()
        _write_config(home, {"enabled": True, "path": str(blocker / "sub" / "commands.log")})

        assert record_command("echo x") is None
        assert record_command("echo y") is None
