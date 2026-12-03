"""Durability, migration, archival and cross-process CAS tests for SSSM.

Covers the D-10/D-11/D-12/D-21 remediation:

* D-10  the store opens through ``sqlite_support.open_db`` and classifies
        contention with ``storage_errors.is_sqlite_lock_error``.
* D-11  two real OS processes committing to the same task: one wins, the other
        detects the conflict, and no ``database is locked`` escapes.
* D-12  CRLF and LF payloads hash identically; ``synchronous`` defaults to FULL
        and NORMAL stays selectable.
* D-21  ``archive_old`` archives, never deletes; ``delete_task`` is explicit and
        only removes an archived task whose export is on disk.
* v1 -> v2 forward migration keeps every version and the hash chain valid.

Stdlib only, and the cross-process test really forks two interpreters
(``subprocess``), not threads.
"""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm import integrity as integrity_mod  # noqa: E402
from agent.sssm import schema as schema_mod  # noqa: E402
from agent.sssm import store as store_mod  # noqa: E402

TASK_ID = "task-durability-0001"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _store(path: Path, **config):
    cfg = {"busy_timeout_ms": 2000, "retry_max": 2}
    cfg.update(config)
    store = store_mod.SSSMStore(str(path), config=cfg)
    store.open()
    return store


def _payload(progress: str, version: int = 1) -> dict:
    return schema_mod.TaskState(
        task_id=TASK_ID,
        version=version,
        project="hermes-agent",
        objective_original="durability is the point",
        objective_current="durability is the point",
        progress=progress,
    ).to_payload()


def _seed(store, task_id: str = TASK_ID) -> None:
    store.upsert_task(
        {
            "task_id": task_id,
            "project": "hermes-agent",
            "origin_session_id": "s-1",
            "title": "durability",
            "objective_original": "durability is the point",
            "status": "active",
        }
    )
    store.drain()


def _commit(store, expected: int, progress: str, task_id: str = TASK_ID, kind: str = "progress"):
    result = store.commit(
        task_id=task_id,
        expected_version=expected,
        payload=_payload(progress, expected + 1),
        kind=kind,
    )
    store.drain()
    return result


# --------------------------------------------------------------------------- #
# D-12: line endings must not change the hash
# --------------------------------------------------------------------------- #
def test_crlf_and_lf_payloads_hash_identically():
    crlf = "line one\r\nline two\r\n"
    lf = "line one\nline two\n"

    assert schema_mod.canonical_json({"text": crlf}) == schema_mod.canonical_json({"text": lf})
    assert schema_mod.payload_hash({"text": crlf}) == schema_mod.payload_hash({"text": lf})
    # nested, and a lone CR, normalise the same way
    assert schema_mod.payload_hash({"a": [{"b": "x\ry"}]}) == schema_mod.payload_hash(
        {"a": [{"b": "x\ny"}]}
    )
    assert store_mod.canonical_json({"text": crlf}) == store_mod.canonical_json({"text": lf})


def test_two_databases_hash_the_same_logical_payload_identically():
    with tempfile.TemporaryDirectory() as tmp:
        left = _store(Path(tmp) / "left" / "sssm.db")
        right = _store(Path(tmp) / "right" / "sssm.db")
        try:
            _seed(left)
            _seed(right)
            crlf = _commit(left, 0, "same\r\ndocument\r\n", kind="create")
            lf = _commit(right, 0, "same\ndocument\n", kind="create")
            assert crlf.committed and lf.committed
            assert crlf.payload_hash == lf.payload_hash
            # and the stored payload is the normalised one, so a re-hash agrees
            assert left.read_state(TASK_ID)["progress"] == "same\ndocument\n"
            assert schema_mod.payload_hash(left.read_state(TASK_ID)) == crlf.payload_hash
        finally:
            left.close()
            right.close()


def test_synchronous_defaults_to_full_and_normal_stays_available():
    with tempfile.TemporaryDirectory() as tmp:
        default_store = _store(Path(tmp) / "full.db")
        try:
            level = default_store.read_sql("PRAGMA synchronous")[0]["synchronous"]
            assert int(level) == 2, "sssm.db must default to synchronous=FULL"
            assert default_store.diagnostics()["synchronous"] == 2
        finally:
            default_store.close()

        normal_store = _store(Path(tmp) / "normal.db", synchronous="NORMAL")
        try:
            level = normal_store.read_sql("PRAGMA synchronous")[0]["synchronous"]
            assert int(level) == 1, "NORMAL must remain selectable"
        finally:
            normal_store.close()


# --------------------------------------------------------------------------- #
# D-10: shared plumbing is actually in use
# --------------------------------------------------------------------------- #
def test_store_opens_through_shared_sqlite_support():
    assert store_mod.SQLITE_SUPPORT_BACKEND == "sqlite_support"
    assert store_mod.LOCK_ERROR_BACKEND == "storage_errors"
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            diagnostics = store.diagnostics()
            assert diagnostics["sqlite_support_backend"] == "sqlite_support"
            assert diagnostics["lock_error_backend"] == "storage_errors"
            # open_db applies the journal policy (WAL where the filesystem allows)
            mode = store.read_sql("PRAGMA journal_mode")[0]["journal_mode"].lower()
            assert mode in ("wal", "delete")
        finally:
            store.close()


def test_lock_classification_uses_result_codes_not_strings():
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    assert store_mod.is_lock_error(busy) is True

    unrelated = sqlite3.OperationalError("no such table: nope")
    unrelated.sqlite_errorcode = sqlite3.SQLITE_ERROR
    # a result code outranks prose: this is a schema error, not contention
    assert store_mod.is_lock_error(unrelated) is False


# --------------------------------------------------------------------------- #
# v1 -> v2 migration
# --------------------------------------------------------------------------- #
def _build_v1_database(path: Path) -> list[dict]:
    """Create a genuine user_version=1 database with a two-version hash chain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        for statement in store_mod.DDL_V1:
            conn.execute(statement)
        now = "2026-01-01T00:00:00Z"
        conn.execute(
            """
            INSERT INTO sssm_tasks (
                task_id, project, origin_session_id, title, objective_original, status,
                mode, created_at, updated_at, current_version, checkpoint_version, metadata
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (TASK_ID, "legacy-proj", "s-old", "legacy", "legacy objective", "active",
             "", now, now, 2, 0, "{}"),
        )
        chain: list[dict] = []
        parent_hash = None
        for version in (1, 2):
            payload = _payload(f"legacy step {version}", version)
            body = store_mod.canonical_json(payload)
            digest = store_mod.payload_hash(payload)
            conn.execute(
                """
                INSERT INTO sssm_versions (
                    task_id, version, parent_hash, payload, payload_hash,
                    schema_version, kind, reason, actor, quarantined, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (TASK_ID, version, parent_hash, body, digest, 1, "progress", "", "agent", 0, now),
            )
            chain.append({"version": version, "payload_hash": digest, "payload": body})
            parent_hash = digest
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()
    return chain


def test_v1_database_migrates_to_v2_without_losing_versions_or_chain():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        expected_versions = _build_v1_database(path)

        raw = sqlite3.connect(path)
        try:
            assert int(raw.execute("PRAGMA user_version").fetchone()[0]) == 1
            columns = {row[1] for row in raw.execute("PRAGMA table_info(sssm_tasks)")}
            assert "project_key" not in columns and "user_key" not in columns
        finally:
            raw.close()

        store = _store(path)
        try:
            assert store.user_version == 2
            assert store_mod.SCHEMA_VERSION == 2

            rows = sorted(store.list_versions(TASK_ID), key=lambda row: row["version"])
            assert [int(row["version"]) for row in rows] == [1, 2]
            for row, expected in zip(rows, expected_versions):
                assert row["payload_hash"] == expected["payload_hash"]
                assert row["payload"] == expected["payload"]

            ok, broken = integrity_mod.verify_chain(store, TASK_ID)
            assert ok is True and broken is None, "the hash chain must survive migration"

            task = store.get_task(TASK_ID)
            assert task["project_key"] == "legacy-proj", "project_key backfills from project"
            assert task["user_key"] == ""
            assert int(task["current_version"]) == 2

            # the migrated file is writable at v2 and keeps extending the chain
            result = _commit(store, 2, "post-migration")
            assert result.committed is True and result.version == 3
            assert result_parent(store, 3) == expected_versions[-1]["payload_hash"]
        finally:
            store.close()

        # reopening a v2 file is a no-op migration, not a reset
        reopened = _store(path)
        try:
            assert reopened.user_version == 2
            assert len(reopened.list_versions(TASK_ID)) == 3
        finally:
            reopened.close()


def result_parent(store, version: int) -> str:
    row = store.get_version(TASK_ID, version)
    return row["parent_hash"]


# --------------------------------------------------------------------------- #
# D-21: archiving never deletes; delete_task is explicit
# --------------------------------------------------------------------------- #
def test_archive_old_flags_tasks_and_keeps_every_row():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        store = _store(path)
        try:
            _seed(store)
            for version in (1, 2, 3):
                _commit(store, version - 1, f"v{version}")
            # pretend the task has been idle for a month
            store.execute_write(
                "UPDATE sssm_tasks SET updated_at = '2020-01-01T00:00:00Z' WHERE task_id = ?",
                (TASK_ID,),
            )
            before = len(store.list_versions(TASK_ID))
            archived = store.archive_old(days=7)
            assert archived == 1
            assert len(store.list_versions(TASK_ID)) == before, "archive_old must not DELETE rows"
            task = store.get_task(TASK_ID)
            assert task["status"] == "archived"
            record = json.loads(store.get_meta(f"archive:{TASK_ID}"))
            assert record["export_path"] and Path(record["export_path"]).is_file()
            with gzip.open(record["export_path"], "rt", encoding="utf-8") as handle:
                exported = json.load(handle)
            assert exported["task"]["task_id"] == TASK_ID
            assert len(exported["versions"]) == before
            # idempotent: a second sweep archives nothing new and deletes nothing
            assert store.archive_old(days=7) == 0
        finally:
            store.close()


def test_archive_task_and_delete_task_contract():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        exports = Path(tmp) / "exports"
        store = _store(path)
        try:
            _seed(store)
            _commit(store, 0, "keep me", kind="create")

            # 1. an active task is never deleted
            with pytest.raises(ValueError):
                store.delete_task(TASK_ID)

            # 2. archiving flips the flag and writes a compressed export
            result = store.archive_task(TASK_ID, export_dir=exports)
            assert result["archived"] is True
            assert Path(result["export_path"]).is_file()
            assert store.get_task(TASK_ID)["status"] == "archived"
            assert len(store.list_versions(TASK_ID)) == 1

            # 3. an archived task whose export vanished is still refused
            Path(result["export_path"]).unlink()
            with pytest.raises(RuntimeError):
                store.delete_task(TASK_ID)
            assert store.get_task(TASK_ID) is not None

            # 4. with the export present, the explicit delete proceeds and logs
            again = store.archive_task(TASK_ID, export_dir=exports)
            assert Path(again["export_path"]).is_file()
            deleted = store.delete_task(TASK_ID)
            assert deleted["deleted"] is True and deleted["rows"] > 0
            assert store.get_task(TASK_ID) is None
            assert store.list_versions(TASK_ID) == []
            assert Path(again["export_path"]).is_file(), "the export outlives the rows"
        finally:
            store.close()


# --------------------------------------------------------------------------- #
# D-11: two real OS processes, one winner
# --------------------------------------------------------------------------- #
_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])

from agent.sssm.store import SSSMStore

db_path, task_id, barrier, ready = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]

store = SSSMStore(db_path, config={"busy_timeout_ms": 5000, "retry_max": 4})
store.open()
open(ready, "w").close()
deadline = time.time() + 20
while not os.path.exists(barrier):
    if time.time() > deadline:
        print(json.dumps({"ok": False, "error": "barrier timeout"}))
        sys.exit(2)
    time.sleep(0.005)

payload = {
    "task_id": task_id,
    "version": 1,
    "schema_version": 1,
    "project": "hermes-agent",
    "objective_original": "one writer wins",
    "objective_current": "one writer wins",
    "progress": sys.argv[6],
}
result = store.commit(
    task_id=task_id, expected_version=0, payload=payload, kind="create"
)
store.close()
print(json.dumps(result.as_dict()))
"""


def test_two_processes_race_one_wins_the_other_conflicts():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        store = _store(path)
        try:
            _seed(store)
        finally:
            store.close()

        barrier = Path(tmp) / "go"
        readies = [Path(tmp) / "ready-a", Path(tmp) / "ready-b"]
        procs = []
        for index, ready in enumerate(readies):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _CHILD,
                        str(_REPO_ROOT),
                        str(path),
                        TASK_ID,
                        str(barrier),
                        str(ready),
                        f"writer-{index}",
                    ],
                    cwd=str(_REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
                )
            )

        try:
            deadline = time.time() + 30
            while not all(p.is_file() for p in readies):
                assert time.time() < deadline, "children never reached the barrier"
                time.sleep(0.01)
            barrier.write_text("go", encoding="utf-8")

            outputs = []
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=60)
                outputs.append((proc.returncode, stdout.strip(), stderr.strip()))
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()

        results = []
        for code, stdout, stderr in outputs:
            assert code == 0, f"child exited {code}; stderr={stderr!r}"
            assert "database is locked" not in stdout.lower()
            assert "database is locked" not in stderr.lower()
            results.append(json.loads(stdout))

        winners = [r for r in results if r["committed"]]
        losers = [r for r in results if not r["committed"]]
        assert len(winners) == 1, f"exactly one process must commit: {results}"
        assert len(losers) == 1, results
        assert losers[0]["conflict"] is True, "the loser must report a CAS conflict"
        assert losers[0]["reason"] in ("version_conflict", "lock_contention")

        # the winner's row is the only one, and the loser never overwrote it
        reopened = _store(path)
        try:
            assert int(reopened.get_task(TASK_ID)["current_version"]) == 1
            versions = reopened.list_versions(TASK_ID)
            assert len(versions) == 1
            assert versions[0]["version"] == 1
            ok, broken = integrity_mod.verify_chain(reopened, TASK_ID)
            assert ok is True and broken is None
        finally:
            reopened.close()


_CHILD_LOCK = r"""
import json, sys
sys.path.insert(0, sys.argv[1])

from agent.sssm.store import SSSMStore

store = SSSMStore(sys.argv[2], config={"busy_timeout_ms": 100, "retry_max": 0})
store.open()
payload = {
    "task_id": sys.argv[3],
    "version": 1,
    "schema_version": 1,
    "project": "hermes-agent",
    "objective_original": "lock held",
    "objective_current": "lock held",
    "progress": "blocked",
}
try:
    result = store.commit(task_id=sys.argv[3], expected_version=0, payload=payload, kind="create")
    print(json.dumps(result.as_dict()))
except Exception as exc:  # a leaked lock error fails the test
    print(json.dumps({"raised": f"{type(exc).__name__}: {exc}"}))
store.close()
"""


def test_held_write_lock_becomes_a_conflict_not_an_exception():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        store = _store(path)
        try:
            _seed(store)
        finally:
            store.close()

        holder = sqlite3.connect(path, isolation_level=None)
        holder.execute("PRAGMA busy_timeout=0")
        holder.execute("BEGIN IMMEDIATE")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _CHILD_LOCK,
                    str(_REPO_ROOT),
                    str(path),
                    TASK_ID,
                ],
                cwd=str(_REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
                env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
            )
        finally:
            holder.execute("ROLLBACK")
            holder.close()

        assert proc.returncode == 0, proc.stderr
        assert "database is locked" not in proc.stdout.lower(), proc.stdout
        payload = json.loads(proc.stdout.strip())
        assert "raised" not in payload, payload
        assert payload["committed"] is False
        assert payload["conflict"] is True
        assert payload["reason"] == "lock_contention"

        # nothing was half-written by the blocked writer
        check = _store(path)
        try:
            assert int(check.get_task(TASK_ID)["current_version"]) == 0
            assert check.list_versions(TASK_ID) == []
        finally:
            check.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
