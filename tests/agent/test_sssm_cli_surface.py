"""Contract tests for the ``hermes sssm`` surface: export redaction, repository-tree
refusal, import validation, and explicit task deletion / config-driven gc.

These exercise ``hermes_cli/subcommands/sssm.py`` directly with an ``argparse`` parser
built by ``build_sssm_parser`` — importing ``hermes_cli.main`` pulls host dependencies
(ruamel) that are not needed to test this module.

Every test runs against a throwaway ``HERMES_HOME`` with a synthetic ``sssm.db``; the
live store is never touched.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import hermes_cli.subcommands.sssm as sssm  # noqa: E402

TASK_ID = "aaaabbbbcccc"
SECRET_TOKEN = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
SECRET_PASSWORD = "hunter2-correct-horse"


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
_SCHEMA = """
CREATE TABLE sssm_tasks (
    task_id TEXT PRIMARY KEY, project TEXT, title TEXT, objective_original TEXT,
    status TEXT, mode TEXT, created_at TEXT, updated_at TEXT,
    current_version INTEGER, checkpoint_version INTEGER, origin_session_id TEXT
);
CREATE TABLE sssm_versions (
    task_id TEXT, version INTEGER, parent_hash TEXT, payload_hash TEXT, payload TEXT,
    schema_version INTEGER, kind TEXT, reason TEXT, actor TEXT,
    quarantined INTEGER DEFAULT 0, created_at TEXT, PRIMARY KEY (task_id, version)
);
"""


def _home(tmp_path: Path, config: str | None = None) -> Path:
    home = tmp_path / "home"
    (home / "sssm").mkdir(parents=True, exist_ok=True)
    if config is not None:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


def _payload(objective: str = "rotate credentials for the deploy") -> dict:
    return {
        "task_id": TASK_ID,
        "schema_version": 1,
        "objective_original": objective,
        "objective_current": objective,
        "requirements": [
            {"id": "r1", "kind": "constraint", "text": f"use password={SECRET_PASSWORD}", "pinned": True, "status": "active"}
        ],
        "claims": [
            {"id": "c1", "claim_type": "fact", "text": f"token={SECRET_TOKEN} works", "evidence_ids": ["e1"]}
        ],
        "decisions": [{"id": "d1", "text": "rotate via the api_key field", "rationale": "least downtime"}],
        "actions": [],
        "next_action": "verify the new credential",
        "evidence": [{"id": "e1", "kind": "tool_output", "locator": f"token={SECRET_TOKEN}"}],
    }


def _seed(home: Path, *, status: str = "active", versions: int = 1, updated_at: str = "2026-12-02T20:00:00Z") -> Path:
    db = home / "sssm" / "sssm.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.executescript(_SCHEMA)
        payload = _payload()
        conn.execute(
            "INSERT INTO sssm_tasks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (TASK_ID, "proj", "task", payload["objective_original"], status, "adaptive",
             "2026-12-01T00:00:00Z", updated_at, versions, 0, "sess"),
        )
        parent = ""
        for version in range(1, versions + 1):
            blob = dict(payload, version=version)
            text = json.dumps(blob, sort_keys=True)
            digest = sssm._canonical_hash(text)
            conn.execute(
                "INSERT INTO sssm_versions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (TASK_ID, version, parent, digest, text, 1, "turn", "", "agent", 0, updated_at),
            )
            parent = digest
        conn.commit()
    finally:
        conn.close()
    return db


def _ns(**kwargs) -> argparse.Namespace:
    defaults = {
        "task": TASK_ID,
        "json": True,
        "out": "",
        "path": "",
        "replace": False,
        "dry_run": False,
        "accept_redacted": False,
        "yes": False,
        "keep": None,
        "days": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    home = _home(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


# --------------------------------------------------------------------------- #
# D-20 — export redacts before printing or writing
# --------------------------------------------------------------------------- #
def test_export_json_redacts_secrets(home, capsys):
    _seed(home)
    assert sssm._cmd_export(_ns()) == sssm.EXIT_OK
    out = capsys.readouterr().out

    assert SECRET_TOKEN not in out
    assert SECRET_PASSWORD not in out
    bundle = json.loads(out)
    assert bundle["redacted"] is True
    assert "<redacted>" in out


def test_export_plain_stdout_redacts_secrets(home, capsys):
    _seed(home)
    assert sssm._cmd_export(_ns(json=False)) == sssm.EXIT_OK
    out = capsys.readouterr().out

    assert SECRET_TOKEN not in out
    assert SECRET_PASSWORD not in out


def test_export_out_file_is_redacted(home, tmp_path):
    _seed(home)
    target = tmp_path / "exports" / "task.json"
    assert sssm._cmd_export(_ns(json=False, out=str(target))) == sssm.EXIT_OK

    written = target.read_text(encoding="utf-8")
    assert SECRET_TOKEN not in written
    assert SECRET_PASSWORD not in written
    assert json.loads(written)["redacted"] is True


def test_export_refuses_path_inside_repository(home):
    _seed(home)
    root = sssm._repository_root()
    assert root is not None
    target = root / "sssm-export-should-not-exist.json"
    try:
        assert sssm._cmd_export(_ns(json=False, out=str(target))) == sssm.EXIT_USAGE
        assert not target.exists()
    finally:
        target.unlink(missing_ok=True)


def test_export_refuses_nested_path_inside_repository(home):
    _seed(home)
    root = sssm._repository_root()
    assert root is not None
    target = root / "docs" / "sssm-export-should-not-exist.json"
    try:
        assert sssm._cmd_export(_ns(json=False, out=str(target))) == sssm.EXIT_USAGE
        assert not target.exists()
    finally:
        target.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# D-20 — import validates the schema version and keeps the last-known-good state
# --------------------------------------------------------------------------- #
def _write_bundle(tmp_path: Path, bundle: object) -> Path:
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    return path


def test_import_refuses_newer_bundle_version_and_keeps_state(home, tmp_path, capsys):
    db = _seed(home)
    bundle = {
        "bundle_version": 2,
        "task_id": TASK_ID,
        "task": {"task_id": TASK_ID},
        "state": _payload(),
        "versions": [{"version": 1, "payload": _payload()}],
    }
    path = _write_bundle(tmp_path, bundle)
    assert sssm._cmd_import(_ns(path=str(path), replace=True)) == sssm.EXIT_INTEGRITY

    conn = sqlite3.connect(str(db))
    try:
        current = conn.execute("SELECT current_version FROM sssm_tasks WHERE task_id=?", (TASK_ID,)).fetchone()[0]
        rows = conn.execute("SELECT COUNT(*) FROM sssm_versions WHERE task_id=?", (TASK_ID,)).fetchone()[0]
    finally:
        conn.close()
    assert (current, rows) == (1, 1)
    assert "newer than this build supports" in capsys.readouterr().err


def test_import_refuses_non_increasing_versions(home, tmp_path, capsys):
    _seed(home)
    bundle = {
        "bundle_version": 1,
        "task_id": TASK_ID,
        "task": {"task_id": TASK_ID},
        "state": _payload(),
        "versions": [{"version": 2, "payload": _payload()}, {"version": 2, "payload": _payload()}],
    }
    path = _write_bundle(tmp_path, bundle)
    assert sssm._cmd_import(_ns(path=str(path), replace=True)) == sssm.EXIT_INTEGRITY
    assert "strictly increasing" in capsys.readouterr().err


def test_import_refuses_state_schema_newer_than_build(home, tmp_path, capsys):
    _seed(home)
    state = dict(_payload(), schema_version=sssm._state_schema_version() + 1)
    bundle = {"bundle_version": 1, "task_id": TASK_ID, "task": {"task_id": TASK_ID}, "state": state}
    path = _write_bundle(tmp_path, bundle)
    assert sssm._cmd_import(_ns(path=str(path), replace=True)) == sssm.EXIT_INTEGRITY
    assert "schema_version" in capsys.readouterr().err


def test_import_refuses_redacted_bundle_by_default(home, tmp_path, capsys):
    _seed(home)
    bundle = {
        "bundle_version": 1,
        "task_id": TASK_ID,
        "task": {"task_id": TASK_ID},
        "state": _payload(),
        "versions": [{"version": 1, "payload": _payload()}],
        "redacted": True,
    }
    path = _write_bundle(tmp_path, bundle)
    assert sssm._cmd_import(_ns(path=str(path), replace=True)) == sssm.EXIT_INTEGRITY
    assert "redacted" in capsys.readouterr().err
    assert sssm._cmd_import(_ns(path=str(path), dry_run=True, accept_redacted=True)) == sssm.EXIT_OK


def test_import_valid_bundle_passes_dry_run(home, tmp_path, capsys):
    _seed(home)
    bundle = {
        "bundle_version": 1,
        "task_id": TASK_ID,
        "task": {"task_id": TASK_ID},
        "state": _payload(),
        "versions": [{"version": 1, "payload": _payload()}],
    }
    path = _write_bundle(tmp_path, bundle)
    assert sssm._cmd_import(_ns(path=str(path), dry_run=True)) == sssm.EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True and result["dry_run"] is True
    assert result["redacted"] is False


# --------------------------------------------------------------------------- #
# D-21 — deletion is archived-only and logged; gc follows the retention config
# --------------------------------------------------------------------------- #
def test_delete_refuses_a_live_task(home, capsys):
    db = _seed(home, status="active")
    assert sssm._cmd_delete(_ns(yes=True)) == sssm.EXIT_INTEGRITY
    assert "only archived" in capsys.readouterr().err
    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("SELECT COUNT(*) FROM sssm_tasks").fetchone()[0] == 1
    finally:
        conn.close()


def test_archive_then_delete_is_logged(home, capsys):
    db = _seed(home, status="active")

    assert sssm._cmd_archive(_ns()) == sssm.EXIT_OK
    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("SELECT status FROM sssm_tasks WHERE task_id=?", (TASK_ID,)).fetchone()[0] == "archived"
    finally:
        conn.close()

    # archived, but deletion still needs the explicit confirmation
    assert sssm._cmd_delete(_ns(yes=False)) == sssm.EXIT_USAGE
    assert sssm._cmd_delete(_ns(yes=True)) == sssm.EXIT_OK

    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("SELECT COUNT(*) FROM sssm_tasks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sssm_versions").fetchone()[0] == 0
    finally:
        conn.close()

    log = home / "sssm" / "deletions.jsonl"
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["action"] for r in records] == ["archive", "delete"]
    assert records[-1]["task_id"] == TASK_ID
    assert records[-1]["actor"] == "cli"


def test_gc_reads_retention_from_config(home, tmp_path, monkeypatch, capsys):
    home = _home(
        tmp_path,
        config="memory:\n  sssm:\n    enabled: false\n    keep_versions: 60\n    archive_after_days: 7\n",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    _seed(home, versions=70)

    assert sssm._cmd_gc(_ns(dry_run=True)) == sssm.EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["keep"] == 60
    assert result["days"] == 7
    assert result["plan"][0]["prunable"] == 10
    assert result["wrote"] is False


def test_gc_archives_stale_tasks_when_configured(home, tmp_path, monkeypatch, capsys):
    home = _home(
        tmp_path,
        config="memory:\n  sssm:\n    enabled: false\n    keep_versions: 200\n    archive_after_days: 7\n",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    _seed(home, updated_at="2026-01-01T00:00:00Z")

    assert sssm._cmd_gc(_ns(dry_run=True)) == sssm.EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert [item["task_id"] for item in result["archive"]] == [TASK_ID]


# --------------------------------------------------------------------------- #
# parser wiring
# --------------------------------------------------------------------------- #
def test_parser_registers_new_subcommands():
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    sssm.build_sssm_parser(sub)

    for name in ("export", "import", "gc", "archive", "delete"):
        args = parser.parse_args(["sssm", name] + (["x"] if name in ("export", "import", "archive") else []))
        assert args.sssm_command == name
    args = parser.parse_args(["sssm", "delete", TASK_ID, "--yes"])
    assert args.yes is True
    args = parser.parse_args(["sssm", "gc"])
    assert args.keep is None and args.days is None
