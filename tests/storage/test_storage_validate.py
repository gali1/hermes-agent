"""Contract tests for ``scripts/storage_validate.py``.

The harness answers "which storage claims are true on this host?", so its own
contract is the thing under test: a well-formed report with a verdict for every
declared check, honest ``unavailable`` entries carrying a reason, and exit 1 only
when a check failed in a way that means data risk.

Every test runs the script in a subprocess: V6 spawns four worker processes, and
running in-process would inherit the pytest process state into those children
(and on Windows would re-import the test module instead of the script).
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "storage_validate.py"
RUN_TIMEOUT_S = 300

CHECK_KEYS = ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9")
STATUSES = {"passed", "unavailable", "failed"}


def _run(tmp_path: Path, *extra: str) -> tuple[subprocess.CompletedProcess, dict, Path]:
    out_path = tmp_path / "report.json"
    if out_path.exists():
        out_path.unlink()
    process = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--quick", "--out", str(out_path), *extra],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        cwd=str(REPO_ROOT),
    )
    assert out_path.is_file(), (
        f"harness wrote no --out file (exit {process.returncode})\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    return process, json.loads(out_path.read_text(encoding="utf-8")), out_path


def test_quick_run_emits_well_formed_report(tmp_path):
    process, document, _ = _run(tmp_path)
    assert process.returncode == 0, f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"

    # Top-level shape.
    assert document["schema_version"] == 1
    assert document["kind"] == "hermes_storage_validation"
    assert document["quick"] is True
    assert isinstance(document["generated_at"], str) and document["generated_at"]

    checks = document["checks"]
    assert tuple(checks) == CHECK_KEYS, f"check keys drifted: {tuple(checks)}"

    for key, record in checks.items():
        assert record["id"] == key
        assert record["status"] in STATUSES, record
        assert record["name"]
        assert record["verdict"]
        assert isinstance(record["details"], dict)
        assert record["duration_ms"] is not None and record["duration_ms"] >= 0
        if record["status"] == "unavailable":
            assert record["reason"], f"{key} is unavailable without a reason"
        else:
            assert record["reason"] is None, f"{key} carries a reason but status={record['status']}"

    summary = document["summary"]
    assert summary["total"] == len(CHECK_KEYS)
    assert summary["passed"] + summary["unavailable"] + summary["failed"] == summary["total"]
    assert summary["failed"] == 0
    assert summary["exit_code"] == 0
    assert summary["verdict"] == "PASS"

    # The human summary names every check and ends with the verdict line.
    assert process.stdout.count("PASSED") + process.stdout.count("UNAVAILABLE") + process.stdout.count(
        "FAILED"
    ) >= len(CHECK_KEYS)
    assert "verdict: PASS (exit 0)" in process.stdout
    for key in CHECK_KEYS:
        assert f"  {key:<3} " in process.stdout


def test_capability_probe_reports_the_measured_truth(tmp_path):
    process, document, _ = _run(tmp_path)
    assert process.returncode == 0, process.stderr
    v1 = document["checks"]["V1"]
    assert v1["status"] == "passed"

    details = v1["details"]
    assert isinstance(details["sqlite_version"], str) and details["sqlite_version"]
    for key in ("fts5", "trigram_tokenizer", "unixepoch_subsec", "libsql"):
        assert isinstance(details[key], bool), f"{key} must be a bool, got {details[key]!r}"
    assert details["missing"] == [
        name
        for name, ok in (
            ("fts5", details["fts5"]),
            ("trigram", details["trigram_tokenizer"]),
            ("unixepoch_subsec", details["unixepoch_subsec"]),
            ("libsql", details["libsql"]),
        )
        if not ok
    ]
    # The verdict line repeats the probe so a reader never has to open details.
    assert f"sqlite {details['sqlite_version']}" in v1["verdict"]
    assert ("FTS5=yes" if details["fts5"] else "FTS5=no") in v1["verdict"]
    assert ("libsql=yes" if details["libsql"] else "libsql=no") in v1["verdict"]


def test_benchmark_reports_non_negative_timings(tmp_path):
    process, document, _ = _run(tmp_path)
    assert process.returncode == 0, process.stderr

    v3 = document["checks"]["V3"]
    assert v3["status"] == "passed", v3
    details = v3["details"]
    for key in ("total_ms", "p50_ms", "p95_ms", "max_ms"):
        assert details[key] >= 0, f"V3 {key} was negative: {details[key]}"
    assert details["p50_ms"] <= details["p95_ms"] <= details["max_ms"]
    assert details["rows_requested"] == 300, "quick mode should shrink the workload"
    assert details["rows_completed"] == details["rows_landed"] == 300
    assert details["transactions_executed"] == 300

    v6 = document["checks"]["V6"]
    assert v6["status"] == "passed", v6
    assert v6["details"]["total_ms"] >= 0
    assert v6["details"]["rows_landed"] == v6["details"]["rows_expected"]
    assert v6["details"]["busy_errors"] >= 0


def test_unavailable_checks_name_their_blocker(tmp_path):
    process, document, _ = _run(tmp_path)
    assert process.returncode == 0, process.stderr

    v4 = document["checks"]["V4"]
    v9 = document["checks"]["V9"]
    # Both are environment-dependent: either the feature is present (passed with
    # measurements) or it must say exactly what was missing.
    if v4["status"] == "unavailable":
        assert "hermes_state_engine" in v4["reason"]
    else:
        assert v4["status"] == "passed"
        assert v4["details"]["total_ms"] >= 0

    if v9["status"] == "unavailable":
        assert "fastembed" in v9["reason"]
    else:
        assert v9["status"] == "passed"
        assert v9["details"]["usable"]


def test_corrupt_database_yields_exit_1(tmp_path):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a sqlite database\n" * 256)

    process, document, _ = _run(tmp_path, "--db", str(corrupt))
    assert process.returncode == 1, f"expected data-risk exit, got {process.returncode}"

    failed = [key for key, record in document["checks"].items() if record["status"] == "failed"]
    assert failed, "a corrupt db must fail at least one check"
    assert "V3" in failed
    for key in failed:
        assert document["checks"][key]["reason"], f"{key} failed without a reason"
        assert "not a database" in document["checks"][key]["verdict"].lower()

    assert document["summary"]["failed"] == len(failed)
    assert document["summary"]["exit_code"] == 1
    assert document["summary"]["verdict"] == "FAIL"
    assert "verdict: FAIL (exit 1)" in process.stdout


def test_work_dir_and_keep_control_the_throwaway_databases(tmp_path):
    work_dir = tmp_path / "work"
    process, document, _ = _run(tmp_path, "--work-dir", str(work_dir), "--keep")
    assert process.returncode == 0, process.stderr
    assert Path(document["databases"]["bench"]).parent == work_dir
    assert Path(document["databases"]["contention"]).parent == work_dir
    assert Path(document["databases"]["bench"]).is_file()
    assert Path(document["databases"]["contention"]).is_file()

    # A caller-supplied --work-dir is never deleted: the harness only cleans up a
    # directory it created itself, so a second run into the same dir just reuses it.
    process2, document2, _ = _run(tmp_path, "--work-dir", str(work_dir))
    assert process2.returncode == 0, process2.stderr
    assert Path(document2["databases"]["bench"]).is_file()

    # With no --work-dir the harness owns a fresh temp directory and removes it.
    process3, document3, _ = _run(tmp_path)
    assert process3.returncode == 0, process3.stderr
    owned = Path(document3["work_dir"])
    assert owned.name.startswith("storage-validate-")
    assert not owned.exists(), "the harness should remove the temp dir it created"


def test_stdout_json_mode_when_no_out_is_given(tmp_path):
    process = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--quick"],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        cwd=str(REPO_ROOT),
    )
    assert process.returncode == 0, process.stderr
    document = json.loads(process.stdout)
    assert tuple(document["checks"]) == CHECK_KEYS
    assert "verdict:" in process.stderr


@pytest.mark.parametrize("flag", ["--help"])
def test_cli_is_discoverable(tmp_path, flag):
    process = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), flag],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0
    for expected in ("--out", "--quick"):
        assert expected in process.stdout


# --------------------------------------------------------------------------- #
# V6 retry contract
#
# The harness used to give up on the first SQLITE_BUSY, so a lock that the product's own
# writers would retry was counted as a lost row (observed: 1 run in 4 landed 1999/2000).
# These tests pin the retry so that cannot silently come back.
# --------------------------------------------------------------------------- #
def _load_script_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("storage_validate_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, "could not load the harness script"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _LockingConn:
    """Connection whose first ``failures`` inserts raise "database is locked"."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def execute(self, _sql, _params=()):
        self.calls += 1
        if self.calls <= self.failures:
            raise sqlite3.OperationalError("database is locked")
        return None


def test_a_locked_insert_is_retried_instead_of_lost():
    module = _load_script_module()
    conn = _LockingConn(3)
    ok, retries, error = module._insert_row(conn, 0, 0)
    assert ok is True
    assert retries == 3
    assert error is None
    assert conn.calls == 4


def test_a_persistently_locked_insert_gives_up_after_the_budget():
    module = _load_script_module()
    conn = _LockingConn(10_000)
    ok, retries, error = module._insert_row(conn, 0, 0, max_retries=3)
    assert ok is False
    assert retries == 3
    assert "locked" in (error or "").lower()
    assert conn.calls == 4


def test_a_non_lock_error_is_not_retried():
    module = _load_script_module()

    class Broken:
        calls = 0

        def execute(self, _sql, _params=()):
            Broken.calls += 1
            raise sqlite3.OperationalError("no such table: contention")

    ok, retries, error = module._insert_row(Broken(), 0, 0)
    assert ok is False
    assert retries == 0
    assert "no such table" in (error or "")
    assert Broken.calls == 1
