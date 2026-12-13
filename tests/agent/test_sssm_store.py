"""Contract tests for ``agent.sssm.store`` (spec §5.3, §6.1, §6.2).

The acceptance-critical negative is CAS: a commit computed against a stale
version must be rejected, the previous version must stay current, and nothing
may be silently overwritten. Also covered: gapless versions, the hash chain,
single-version atomicity on failure, persistence across reopen, and the
non-destructive maintenance surface.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from itertools import pairwise
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


TASK_ID = "task-cas-0001"


def _cfg():
    return _mod("agent.sssm.config").load_config(section={"enabled": True})


def _store(path: Path):
    store_mod = _mod("agent.sssm.store")
    store = store_mod.SSSMStore(str(path), config=_cfg())
    store.open()
    return store


def _seed(store) -> None:
    store.upsert_task(
        {
            "task_id": TASK_ID,
            "project": "hermes-agent",
            "origin_session_id": "s-1",
            "title": "SSSM store tests",
            "objective_original": "keep the last known-good version authoritative",
            "status": "active",
            "mode": "adaptive",
        }
    )
    store.drain()


def _payload(progress: str, version: int = 1) -> dict:
    schema = _mod("agent.sssm.schema")
    state = schema.TaskState(
        task_id=TASK_ID,
        version=version,
        objective_original="keep the last known-good version authoritative",
        objective_current="keep the last known-good version authoritative",
        progress=progress,
        next_action="commit the next transition",
    )
    return state.to_payload()


def _current_version(store) -> int:
    row = store.get_current(TASK_ID) or {}
    value = row.get("version", row.get("current_version"))
    return int(value or 0)


# --------------------------------------------------------------------------- #
# CAS
# --------------------------------------------------------------------------- #
def test_stale_commit_is_rejected_and_nothing_is_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm" / "sssm.db")
        try:
            _seed(store)
            first = store.commit(
                task_id=TASK_ID,
                expected_version=0,
                payload=_payload("first", 1),
                kind="create",
                reason="initial",
            )
            store.drain()
            assert first.committed is True
            assert first.conflict is False
            assert first.version == 1

            stale = store.commit(
                task_id=TASK_ID,
                expected_version=0,  # stale on purpose
                payload=_payload("stale write", 1),
                kind="progress",
            )
            store.drain()
            assert stale.committed is False, "a stale version must not commit"
            assert stale.conflict is True, stale.as_dict()
            assert stale.reason, "the rejection must explain itself"

            assert _current_version(store) == 1
            assert store.get_version(TASK_ID, 2) is None, "the rejected version must not exist"
            current = store.get_current(TASK_ID)
            assert "stale write" not in json.dumps(current), "the stale payload reached the task row"
        finally:
            store.close()


def test_commit_on_unknown_task_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            result = store.commit(
                task_id="does-not-exist",
                expected_version=0,
                payload=_payload("x", 1),
                kind="create",
            )
            store.drain()
            assert result.committed is False
            assert result.conflict is False
            assert "task" in result.reason.lower()
        finally:
            store.close()


# --------------------------------------------------------------------------- #
# versions + hash chain
# --------------------------------------------------------------------------- #
def test_versions_are_gapless_and_hash_chained():
    schema = _mod("agent.sssm.schema")
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            expected = 0
            for index in range(1, 4):
                result = store.commit(
                    task_id=TASK_ID,
                    expected_version=expected,
                    payload=_payload(f"step {index}", index),
                    kind="progress",
                )
                store.drain()
                assert result.committed is True, result.as_dict()
                assert result.version == index
                expected = index

            versions = sorted(store.list_versions(TASK_ID), key=lambda row: row["version"])
            assert [int(row["version"]) for row in versions] == [1, 2, 3]
            assert _current_version(store) == 3

            for previous, current in pairwise(versions):
                assert current["parent_hash"] == previous["payload_hash"], "hash chain broken"
                recomputed = schema.payload_hash(json.loads(current["payload"]))
                assert recomputed == current["payload_hash"]
            assert versions[0]["parent_hash"] in (None, "")
        finally:
            store.close()


def test_failed_write_does_not_advance_the_version():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            store.commit(
                task_id=TASK_ID, expected_version=0, payload=_payload("ok", 1), kind="create"
            )
            store.drain()

            bad_payload = _payload("bad", 2)
            bad_payload["unserialisable"] = object()  # cannot be canonicalised
            try:
                result = store.commit(
                    task_id=TASK_ID,
                    expected_version=1,
                    payload=bad_payload,
                    kind="progress",
                )
                store.drain()
                assert result.committed is False
            except (TypeError, ValueError):
                pass  # raising before the transaction is also acceptable
            assert _current_version(store) == 1
            assert store.get_version(TASK_ID, 2) is None
        finally:
            store.close()


def test_state_survives_close_and_reopen():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sssm.db"
        store = _store(path)
        try:
            _seed(store)
            store.commit(
                task_id=TASK_ID, expected_version=0, payload=_payload("persisted", 1), kind="create"
            )
            store.drain()
        finally:
            store.close()

        reopened = _store(path)
        try:
            assert _current_version(reopened) == 1
            assert reopened.get_task(TASK_ID) is not None
            assert [int(v["version"]) for v in reopened.list_versions(TASK_ID)] == [1]
        finally:
            reopened.close()


# --------------------------------------------------------------------------- #
# entity rows + search
# --------------------------------------------------------------------------- #
def test_normalized_entities_are_searchable():
    schema = _mod("agent.sssm.schema")
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            claim = schema.Claim(
                id="c1",
                claim_type="fact",
                text="the sssm store commits with a single writer thread",
                evidence_ids=["e1"],
            )
            ref = schema.EvidenceRef(
                id="e1", kind="file", locator="file:docs/sssm.md", path="docs/sssm.md"
            )
            result = store.commit(
                task_id=TASK_ID,
                expected_version=0,
                payload=_payload("entities", 1),
                kind="create",
                normalized={"claims": [claim], "evidence": [ref]},
            )
            store.drain()
            assert result.committed is True, result.as_dict()

            hits = store.search_claims("writer thread", task_id=TASK_ID)
            assert hits, "the claim must be indexed"
            assert any("writer" in json.dumps(hit).lower() for hit in hits)

            exact = store.exact_evidence("docs/sssm.md", task_id=TASK_ID)
            assert exact, "exact locator lookup must find the evidence row"
            by_id = store.evidence_by_ids(["e1"])
            assert by_id and by_id[0]["id"] == "e1"
        finally:
            store.close()


def test_checkpoint_commit_marks_the_task():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            store.commit(
                task_id=TASK_ID, expected_version=0, payload=_payload("v1", 1), kind="create"
            )
            store.commit(
                task_id=TASK_ID, expected_version=1, payload=_payload("v2", 2), kind="checkpoint"
            )
            store.drain()
            task = store.get_task(TASK_ID) or {}
            assert int(task.get("checkpoint_version") or 0) == 2
            assert int(task.get("current_version") or 0) == 2
        finally:
            store.close()


def test_diagnostics_and_integrity_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            store.commit(
                task_id=TASK_ID, expected_version=0, payload=_payload("v1", 1), kind="create"
            )
            store.drain()
            diagnostics = store.diagnostics()
            integrity = store.integrity_check()
            assert isinstance(diagnostics, dict) and diagnostics
            assert isinstance(integrity, dict) and integrity
            assert "ok" in integrity or "integrity" in json.dumps(integrity).lower()
        finally:
            store.close()


def test_prune_never_drops_below_the_keep_floor():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            for index in range(1, 4):
                store.commit(
                    task_id=TASK_ID,
                    expected_version=index - 1,
                    payload=_payload(f"v{index}", index),
                    kind="progress",
                )
            store.drain()
            # the spec floor is keep>=50; a smaller request must not delete history
            store.prune_versions(TASK_ID, keep=1)
            store.drain()
            remaining = [int(row["version"]) for row in store.list_versions(TASK_ID)]
            assert remaining, "history must never be emptied by maintenance"
        finally:
            store.close()


# --------------------------------------------------------------------------- #
# sidecar cache durability
# --------------------------------------------------------------------------- #
def test_sidecar_preserves_foreign_fields_and_recovers_from_corruption():
    integrity = _mod("agent.sssm.integrity")
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(Path(tmp) / "sssm.db")
        try:
            _seed(store)
            result = store.commit(
                task_id=TASK_ID, expected_version=0, payload=_payload("first", 1),
                kind="create",
            )
            store.drain()
            assert result.committed is True
            sidecar = Path(str(store.db_path) + ".chain.json")
            sidecar.write_text(json.dumps({"tasks": {TASK_ID: {
                "version": 0, "hash": None, "stamp": [1, 2, 3, 4]}}}), encoding="utf-8")
            integrity.remember_verified(store, TASK_ID, result.version, result.payload_hash)
            entry = json.loads(sidecar.read_text(encoding="utf-8"))["tasks"][TASK_ID]
            assert entry["stamp"] == [1, 2, 3, 4], "a foreign field was dropped"
            assert entry["hash"] == result.payload_hash
            # A corrupt sidecar is a cache miss, not a failure: the full walk still verifies.
            integrity._CHAIN_CACHE.clear()
            sidecar.write_text("{not json", encoding="utf-8")
            ok, broken = integrity.verify_chain(store, TASK_ID)
            assert ok and broken is None, (ok, broken)
            assert not list(sidecar.parent.glob("*.tmp")), "a temp sidecar was left behind"
        finally:
            store.close()


# --------------------------------------------------------------------------- #
# synchronous space reclaim (VACUUM)
# --------------------------------------------------------------------------- #
def test_reclaim_space_shrinks_a_freelist_and_is_a_noop_when_compact():
    import sqlite3

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "sssm.db"
        raw = sqlite3.connect(str(db))
        raw.execute("CREATE TABLE padding (blob BLOB)")
        raw.executemany("INSERT INTO padding (blob) VALUES (?)",
                        [(b"x" * 4096,) for _ in range(600)])
        raw.commit()
        raw.execute("DELETE FROM padding")
        raw.commit()
        raw.close()

        store = _store(db)
        try:
            before = store.space_stats()
            assert before["free_pages"] > 0, before
            reclaim = store.reclaim_space(min_free_bytes=1, min_free_ratio=0.0)
            assert reclaim["vacuumed"] is True, reclaim
            assert reclaim["error"] is None, reclaim
            assert store.space_stats()["free_pages"] == 0
            assert reclaim["reclaimed_bytes"] > 0
            # Nothing is free now: the next tick must be a cheap no-op, not a rewrite.
            again = store.reclaim_space(min_free_bytes=1, min_free_ratio=0.0)
            assert again["vacuumed"] is False, again
            # Below the absolute threshold it must leave the file alone.
            assert store.reclaim_space(min_free_bytes=10**12)["worth"] is False
        finally:
            store.close()


# --------------------------------------------------------------------------- #
# standalone runner
# --------------------------------------------------------------------------- #
def _run_standalone() -> int:
    failures = 0
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    for name in names:
        try:
            globals()[name]()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(names) - failures} passed, {failures} failed ({len(names)} total)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())


# --- pytest collection guard (W7) ------------------------------------------
# The repository-level autouse fixture in tests/conftest.py imports
# agent.moa_loop -> hermes_yaml -> ruamel. On a host without the project's
# runtime dependencies that import fails and every test in this module errors at
# setup, even though SSSM never touches MoA. This module-local fixture shadows
# it. It is defined only when pytest is importable so the standalone
# ``python test_sssm_*.py`` runner keeps working without pytest installed.
try:  # pragma: no cover - exercised by pytest, not by the standalone runner
    import pytest as _pytest
except ImportError:  # pragma: no cover
    _pytest = None

if _pytest is not None:

    @_pytest.fixture(autouse=True)
    def _moa_caches_isolated():
        yield
