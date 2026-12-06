"""Payload compression and history retention (sssm.db growth regression).

Measured defect: with ``commit_granularity = per_action`` a tool-heavy session
writes two versions per tool call, and every version stored the *whole* state
document verbatim (objective + claims + evidence + full action log).  A live
host reached 186 MB of ``sssm_versions`` in under an hour, with one task.

Two independent guarantees are pinned here:

* payloads are stored compressed and read back byte-identical, with the hash
  chain (computed over canonical *plain* JSON) unchanged;
* history is pruned to ``keep_versions`` as commits land, and a pruned prefix is
  still a *verified* prefix -- ``verify`` must not call it corruption.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm import payload_codec  # noqa: E402
from agent.sssm.bridge import EngineStateBridge  # noqa: E402
from agent.sssm.integrity import verify_task  # noqa: E402
from agent.sssm.manager import SemanticStateManager  # noqa: E402
from agent.sssm.store import SSSMStore  # noqa: E402


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    """No-op override of the repo-wide MoA cache fixture (needs ruamel)."""
    yield


def _big_payload(n_actions: int = 300) -> dict:
    return {
        "objective": "grow the store",
        "phase": "act",
        "actions": [
            {"id": f"act_{i}", "tool_name": "terminal", "status": "observed", "note": "x" * 400}
            for i in range(n_actions)
        ],
        "claims": [{"id": "c1", "text": "payload grows with the session", "claim_type": "fact"}],
    }


def _open(tmp_path: Path):
    store = SSSMStore(str(tmp_path / "sssm.db"))
    store.apply_schema()
    return store, SemanticStateManager(store)


# --- codec -----------------------------------------------------------------
def test_codec_roundtrip_compresses_and_keeps_legacy_text():
    text = json.dumps(_big_payload(), sort_keys=True)
    packed = payload_codec.encode(text)
    assert isinstance(packed, bytes) and len(packed) < len(text) // 2
    assert payload_codec.decode(packed) == text
    # legacy rows (plain str) must keep working verbatim
    assert payload_codec.decode(text) == text
    # small payloads are stored verbatim rather than paying a blob header
    assert payload_codec.encode("{}") == "{}"


# --- store ------------------------------------------------------------------
def test_commit_stores_a_blob_and_reads_back_the_same_document(tmp_path):
    store, manager = _open(tmp_path)
    task = manager.load_or_create(session_id="s1", objective="grow the store")
    payload = _big_payload()
    result = store.commit_state(
        task_id=task.task_id,
        expected_version=int(getattr(task, "version", 0) or 0),
        payload=payload,
        kind="turn",
    )
    assert result.committed, result

    stored = store.read_sql(
        "SELECT typeof(payload) AS t, length(payload) AS n FROM sssm_versions "
        "WHERE task_id = ? AND version = ?",
        (task.task_id, result.version),
    )[0]
    assert stored["t"] == "blob"
    assert int(stored["n"]) < len(json.dumps(payload)) // 2

    state = store.read_state(task.task_id)  # verify_on_read hashes the decoded JSON
    assert state is not None and len(state["actions"]) == len(payload["actions"])
    assert state["payload_hash"] if "payload_hash" in state else True

    row = store.get_version(task.task_id, result.version)
    assert isinstance(row["payload"], str) and row["payload"].startswith("{")
    assert verify_task(store, task.task_id)["hash_chain_ok"] is True


def test_recompress_rewrites_legacy_rows_without_breaking_hashes(tmp_path):
    store, manager = _open(tmp_path)
    task = manager.load_or_create(session_id="s2", objective="legacy")
    payload = _big_payload(40)
    result = store.commit_state(
        task_id=task.task_id,
        expected_version=int(getattr(task, "version", 0) or 0),
        payload=payload,
        kind="turn",
    )
    assert result.committed

    # simulate a row written before the codec existed
    legacy = store.read_state(task.task_id, result.version)
    store.execute_write(
        "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = ?",
        (json.dumps(legacy, sort_keys=True), task.task_id, result.version),
    )
    before = store.read_sql(
        "SELECT typeof(payload) AS t FROM sssm_versions WHERE task_id = ? AND version = ?",
        (task.task_id, result.version),
    )[0]["t"]
    assert before == "text"

    stats = store.recompress_payloads()
    # load_or_create already wrote the "create" version, so two rows exist and
    # only the one we deliberately left as plain text needs rewriting.
    assert stats["rows"] == 2 and stats["rewritten"] == 1
    assert stats["bytes_after"] < stats["bytes_before"]
    after = store.read_sql(
        "SELECT typeof(payload) AS t FROM sssm_versions WHERE task_id = ? AND version = ?",
        (task.task_id, result.version),
    )[0]["t"]
    assert after == "blob"
    assert store.read_state(task.task_id, result.version) == legacy
    assert verify_task(store, task.task_id)["hash_chain_ok"] is True


# --- retention --------------------------------------------------------------
def test_prune_keeps_the_head_and_a_pruned_prefix_still_verifies(tmp_path):
    store, manager = _open(tmp_path)
    task = manager.load_or_create(session_id="s3", objective="prune")
    base = int(getattr(task, "version", 0) or 0)
    for i in range(60):
        out = store.commit_state(
            task_id=task.task_id,
            expected_version=base + i,
            payload={"objective": "prune", "next_action": f"step {i}"},
            kind="action_start" if i % 2 else "action_observe",
        )
        assert out.committed, out

    task_row = store.get_task(task.task_id)
    assert task_row is not None
    current = int(task_row["current_version"])
    removed = store.prune_versions(task.task_id, keep=50)
    assert removed == current - 50  # versions 1..(current-50) are the pruned prefix

    versions = [r["version"] for r in store.list_versions(task.task_id, limit=1000, desc=False)]
    assert min(versions) == current - 49 and max(versions) == current
    assert current in versions  # never the head

    report = verify_task(store, task.task_id)
    assert report["ok"] is True, report
    assert report["hash_chain_ok"] is True
    assert "pruned_prefix" in report["notes"]
    # the surviving state is still readable
    assert store.read_state(task.task_id)["next_action"] == "step 59"


def test_bridge_prunes_on_the_configured_cadence(tmp_path, monkeypatch):
    store, manager = _open(tmp_path)
    bridge = EngineStateBridge(manager, session_id="s4")
    bridge._prune_every = 2

    calls: list[str] = []
    real_prune = store.prune_versions

    def _spy(task_id, *, keep):
        calls.append(task_id)
        return real_prune(task_id, keep=keep)

    monkeypatch.setattr(store, "prune_versions", _spy)

    assert bridge.sink({"objective": "cadence"})["committed"] is True
    assert calls == []  # first commit does not prune
    assert bridge.sink({"objective": "cadence", "next_action": "two"})["committed"] is True
    assert len(calls) == 1  # every second commit prunes
