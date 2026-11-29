"""The ledger: schema, single-writer, states, claims and idempotency."""

from __future__ import annotations

import sqlite3
import threading

import pytest

from agent.upstream.ledger import (
    SCHEMA_VERSION,
    STATE_BLOCKED,
    STATE_CLASSIFIED,
    STATE_INTEGRATED,
    STATE_READY,
    STATE_VERIFIED,
    STATES,
    InvalidState,
    Ledger,
    default_path,
)


def candidate(**overrides):
    record = {
        "id": "cand-1", "repo": "NousResearch/hermes-agent", "origin_type": "pr",
        "origin_ref": "101", "title": "Add widget loader", "feature_id": "feat:1",
    }
    record.update(overrides)
    return record


def test_schema_version_and_wal(tmp_path):
    ledger = Ledger(tmp_path / "rusie.db")
    try:
        conn = sqlite3.connect(str(tmp_path / "rusie.db"))
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for required in ("candidates", "feature_groups", "evidence", "claims", "batches",
                         "decisions", "provenance", "cursors", "candidate_events"):
            assert required in tables
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        conn.close()
    finally:
        ledger.close()


def test_default_path_lives_under_hermes_home():
    from hermes_constants import get_hermes_home

    path = default_path()
    assert path == get_hermes_home() / "upstream" / "rusie.db"


def test_upsert_is_idempotent(ledger):
    feature = ledger.upsert_candidate(candidate(), state=STATE_CLASSIFIED,
                                      reason="classified")
    again = ledger.upsert_candidate(candidate(), state=STATE_CLASSIFIED)
    assert feature.id == again.id == "cand-1"
    assert len(ledger.list_candidates()) == 1
    events = ledger.candidate_events("cand-1")
    assert len([e for e in events if e["to_state"] == STATE_CLASSIFIED]) == 1


def test_unknown_state_is_refused(ledger):
    with pytest.raises(InvalidState):
        ledger.upsert_candidate(candidate(), state="Banished")


def test_candidate_is_never_deleted_and_events_accumulate(ledger):
    ledger.upsert_candidate(candidate())
    for state, reason in ((STATE_CLASSIFIED, "a"), (STATE_READY, "b"),
                          (STATE_INTEGRATED, "c")):
        ledger.set_state("cand-1", state, reason=reason)
    assert ledger.get_candidate("cand-1").state == STATE_INTEGRATED
    assert [e["to_state"] for e in ledger.candidate_events("cand-1")] == [
        "Discovered", STATE_CLASSIFIED, STATE_READY, STATE_INTEGRATED]
    assert ledger.get_candidate("cand-1").state_reason == "c"


def test_verified_candidate_is_not_regressed_by_a_rescan(ledger):
    ledger.upsert_candidate(candidate(), state=STATE_VERIFIED)
    ledger.upsert_candidate(candidate(), state=STATE_CLASSIFIED,
                            reason="rescanned from upstream")
    assert ledger.get_candidate("cand-1").state == STATE_VERIFIED


def test_claim_is_atomic_between_two_workers(ledger, clock):
    ledger.upsert_candidate(candidate(), state=STATE_READY)
    results = []
    barrier = threading.Barrier(2)

    def worker(name):
        barrier.wait()
        results.append((name, ledger.claim("cand-1", name)))

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    winners = [name for name, won in results if won]
    assert len(winners) == 1
    assert ledger.get_candidate("cand-1").owner == winners[0]
    assert ledger.get_candidate("cand-1").state == "In progress"
    actions = [c["action"] for c in ledger.claims("cand-1")]
    assert actions.count("claim") == 1
    assert actions.count("claim_refused") == 1


def test_lease_expiry_returns_work_to_the_queue(ledger, clock):
    ledger.upsert_candidate(candidate(), state=STATE_READY)
    assert ledger.claim("cand-1", "worker-a", lease_seconds=1800)
    assert not ledger.claim("cand-1", "worker-b")
    clock.advance(1801)
    expired = ledger.expire_leases()
    assert expired == ["cand-1"]
    cand = ledger.get_candidate("cand-1")
    assert cand.owner is None and cand.state == STATE_READY
    assert "partial results kept" in (cand.state_reason or "")
    assert ledger.claim("cand-1", "worker-b")


def test_heartbeat_extends_the_lease(ledger, clock):
    ledger.upsert_candidate(candidate(), state=STATE_READY)
    assert ledger.claim("cand-1", "worker-a", lease_seconds=600)
    clock.advance(500)
    assert ledger.heartbeat("cand-1", "worker-a", lease_seconds=1800)
    clock.advance(1200)
    assert ledger.expire_leases() == []
    assert ledger.get_candidate("cand-1").owner == "worker-a"


def test_release_clears_ownership_only_for_the_owner(ledger):
    ledger.upsert_candidate(candidate(), state=STATE_READY)
    assert ledger.claim("cand-1", "worker-a")
    assert not ledger.release("cand-1", "worker-b")
    assert ledger.release("cand-1", "worker-a")
    assert ledger.get_candidate("cand-1").owner is None


def test_claim_refuses_a_finished_candidate(ledger):
    ledger.upsert_candidate(candidate(), state=STATE_VERIFIED)
    assert ledger.claim("cand-1", "late-worker") is False
    assert ledger.get_candidate("cand-1").state == STATE_VERIFIED
    assert ledger.get_candidate("cand-1").owner is None


def test_cached_step_runs_the_function_once(ledger):
    calls = []

    def slow():
        calls.append(1)
        return {"value": 42}

    first = ledger.cached_step("cand-1", "classify", "fingerprint", slow)
    second = ledger.cached_step("cand-1", "classify", "fingerprint", slow)
    third = ledger.cached_step("cand-1", "classify", "other-fingerprint", slow)
    assert first == second == third == {"value": 42}
    assert len(calls) == 2


def test_cursors_and_blobs_round_trip(ledger):
    ledger.set_cursor("repo@upstream", "pulls", etag='W/"1"', last_page=3,
                      payload_hash="abc", last_sha="deadbeef")
    cursor = ledger.get_cursor("repo@upstream", "pulls")
    assert cursor["etag"] == 'W/"1"' and cursor["last_page"] == 3
    ledger.set_cursor("repo@upstream", "pulls", etag='W/"2"')
    assert ledger.get_cursor("repo@upstream", "pulls")["last_sha"] == "deadbeef"
    ledger.put_blob("sha256:x", '{"a": 1}', etag='W/"1"')
    assert ledger.get_blob("sha256:x") == '{"a": 1}'


def test_backlog_reports_state_and_reason(ledger):
    ledger.upsert_candidate(candidate(), state=STATE_BLOCKED,
                            reason="missing prerequisite: cand-0")
    row = ledger.backlog()[0]
    assert row["state"] == STATE_BLOCKED
    assert "prerequisite" in row["reason"]
    assert row["origin"] == "NousResearch/hermes-agent#101"


def test_reopening_the_file_keeps_rows_and_migrates_once(tmp_path):
    path = tmp_path / "rusie.db"
    first = Ledger(path)
    first.upsert_candidate(candidate())
    first.close()
    second = Ledger(path)
    try:
        assert len(second.list_candidates()) == 1
        assert second.stats()["schema_version"] == SCHEMA_VERSION
    finally:
        second.close()


def test_all_states_from_17_11_exist():
    assert len(STATES) == 13
    assert STATES[0] == "Discovered" and STATES[-1] == "Unverified"
