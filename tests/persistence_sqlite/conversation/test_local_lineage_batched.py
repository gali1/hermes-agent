"""``validate_local_lineage`` reads one lineage page and one grouped continuation page, not two point
reads per hop.

The batched form must return exactly what the per-hop probes returned: the same tip, and the same
``storage_unavailable`` refusal, including a missing line member, a newer continuation sibling and a
lineage longer than one bind-variable chunk (>500 ids).
"""

from __future__ import annotations

import itertools
import json
import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage

LEGACY_PREFIX = "gateway.local_legacy.v1:"

# Every column ``_CHAIN_STEP_SQL`` and the lineage check touch, and nothing else.
_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    parent_session_id TEXT,
    end_reason TEXT,
    ended_at REAL,
    started_at REAL,
    last_activity_at REAL,
    model_config TEXT,
    session_key TEXT,
    source TEXT
);
CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, timestamp REAL);
CREATE INDEX idx_messages_session ON messages(session_id, timestamp);
CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT);
"""


class _Counting:
    """A connection proxy that counts statements (``validate_local_lineage`` only calls ``execute``)."""

    def __init__(self, conn):
        self._conn = conn
        self.calls = 0

    def execute(self, sql, params=()):
        self.calls += 1
        return self._conn.execute(sql, params)


def _insert(conn, sid, parent, *, end_reason=None, ended_at=None, started=0.0, config="{}"):
    conn.execute(
        "INSERT INTO sessions(id,parent_session_id,end_reason,ended_at,started_at,last_activity_at,"
        "model_config,session_key,source) VALUES(?,?,?,?,?,?,?,?,?)",
        (sid, parent, end_reason, ended_at, started, None, config, None, "local"))


def _db(tmp_path, ids, *, reset_at=(), extra_children=(), drop=()):
    conn = sqlite3.connect(tmp_path / "lineage.db")
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    for index, sid in enumerate(ids):
        if sid in drop:
            continue
        parent = ids[index - 1] if index else None
        last = index == len(ids) - 1
        if last:
            _insert(conn, sid, parent, started=1000.0 + index)
            continue
        _insert(conn, sid, parent, end_reason="compression", ended_at=1000.0 + index,
                started=1000.0 + index)
    # A reset hop: the parent ended at the reset boundary, the child carries its ``_reset_from`` marker.
    for child_index in reset_at:
        parent, child = ids[child_index - 1], ids[child_index]
        conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (parent,))
        conn.execute("UPDATE sessions SET model_config=? WHERE id=?",
                     (json.dumps({"_reset_from": parent}), child))
    for sid, parent, started, end_reason, ended_at in extra_children:
        _insert(conn, sid, parent, end_reason=end_reason, ended_at=ended_at, started=started)
    conn.commit()
    return conn


def _receipt(ids):
    root, tip = ids[0], ids[-1]
    payload = {"session_id": root, "profile_id": "default", "principal_id": "user-1",
               "legacy_session_id": root}
    conn_value = json.dumps(payload, sort_keys=True)
    return {"session_id": root, "legacy_session_id": root, "profile_id": "default",
            "principal_id": "user-1", "request_id": "req-1",
            "entry": {"session_id": tip}, "lineage": list(ids)}, conn_value


def _per_hop(conn, receipt):
    """The per-hop probes ``validate_local_lineage`` used to issue, kept as the reference."""
    from persistence.sqlite.conversation._store.compression import _CHAIN_STEP_SQL
    lineage = receipt["lineage"]
    for parent_id, child_id in itertools.pairwise(lineage):
        parent = conn.execute("SELECT end_reason FROM sessions WHERE id=?", (parent_id,)).fetchone()
        child = conn.execute("SELECT parent_session_id,model_config FROM sessions WHERE id=?",
                             (child_id,)).fetchone()
        if parent is None or child is None or child["parent_session_id"] != parent_id:
            raise AuthorityRefusal("storage_unavailable")
        if parent["end_reason"] == "session_reset":
            valid = json.loads(child["model_config"] or "{}").get("_reset_from") == parent_id
        else:
            tip = conn.execute(_CHAIN_STEP_SQL, (parent_id,)).fetchone()
            valid = parent["end_reason"] == "compression" and tip is not None and tip["id"] == child_id
        if not valid:
            raise AuthorityRefusal("storage_unavailable")
    if conn.execute(_CHAIN_STEP_SQL, (lineage[-1],)).fetchone() is not None:
        raise AuthorityRefusal("storage_unavailable")
    return lineage[-1]


def _outcome(fn, conn, receipt):
    """``("ok", tip)`` or ``("refused", reason)`` — the one thing both forms must agree on."""
    try:
        return ("ok", fn(conn, receipt))
    except AuthorityRefusal as exc:
        return ("refused", exc.reason)


def _validated(tmp_path, ids, **kwargs):
    conn = _db(tmp_path, ids, **kwargs)
    receipt, legacy_value = _receipt(ids)
    conn.execute("INSERT INTO state_meta(key,value) VALUES(?,?)", (LEGACY_PREFIX + ids[0], legacy_value))
    conn.commit()
    return conn, receipt


IDS = ["seg-0", "seg-1", "seg-2"]


def test_batched_validation_matches_the_per_hop_probes(tmp_path):
    conn, receipt = _validated(tmp_path, IDS)
    assert validate_local_lineage(conn, receipt) == "seg-2"
    assert _per_hop(conn, receipt) == "seg-2"


def test_missing_line_member_refuses_like_the_per_hop_probes(tmp_path):
    conn, receipt = _validated(tmp_path, IDS, drop=("seg-1",))
    assert _outcome(validate_local_lineage, conn, receipt) == _outcome(_per_hop, conn, receipt)
    assert _outcome(validate_local_lineage, conn, receipt) == ("refused", "storage_unavailable")


def test_a_newer_continuation_sibling_refuses_like_the_per_hop_probes(tmp_path):
    """The hop's child is a continuation, but not the newest one: both forms must refuse."""
    conn, receipt = _validated(tmp_path, IDS, extra_children=[
        ("seg-1c", "seg-1", 2000.0, "compression", 2000.0)])
    assert _outcome(validate_local_lineage, conn, receipt) == _outcome(_per_hop, conn, receipt)
    assert _outcome(validate_local_lineage, conn, receipt) == ("refused", "storage_unavailable")


def test_a_reset_hop_is_validated_by_its_marker_in_both_forms(tmp_path):
    conn, receipt = _validated(tmp_path, IDS, reset_at=(1,))
    assert _outcome(validate_local_lineage, conn, receipt) == _outcome(_per_hop, conn, receipt)
    assert _outcome(validate_local_lineage, conn, receipt) == ("ok", "seg-2")


def test_a_continued_tip_refuses_in_both_forms(tmp_path):
    conn, receipt = _validated(tmp_path, IDS)
    _insert(conn, "seg-3", "seg-2", started=3000.0)
    conn.execute("UPDATE sessions SET end_reason='compression', ended_at=2000.0 WHERE id='seg-2'")
    conn.commit()
    assert _outcome(validate_local_lineage, conn, receipt) == _outcome(_per_hop, conn, receipt)
    assert _outcome(validate_local_lineage, conn, receipt) == ("refused", "storage_unavailable")


def test_lineage_beyond_one_chunk_boundary_is_identical_and_bounded(tmp_path):
    ids = [f"seg-{index:03d}" for index in range(600)]  # 600 > 500: two bind-variable chunks
    conn, receipt = _validated(tmp_path, ids)
    batched, per_hop = _Counting(conn), _Counting(conn)
    assert _outcome(validate_local_lineage, batched, receipt) == _outcome(_per_hop, per_hop, receipt)
    assert validate_local_lineage(conn, receipt) == ids[-1]
    assert batched.calls == 5          # 1 legacy receipt probe + 2 chunks x (lineage + continuation)
    assert per_hop.calls == 3 * 599 + 1  # one parent + one child + one continuation read per hop, tip probe
    assert batched.calls < per_hop.calls


def test_a_busy_line_member_past_the_chunk_boundary_still_refuses(tmp_path):
    ids = [f"seg-{index:03d}" for index in range(520)]
    conn, receipt = _validated(tmp_path, ids)
    conn.execute("UPDATE sessions SET end_reason='branched', ended_at=9.0 WHERE id=?", (ids[510],))
    conn.commit()
    assert _outcome(validate_local_lineage, conn, receipt) == _outcome(_per_hop, conn, receipt)
    assert _outcome(validate_local_lineage, conn, receipt) == ("refused", "storage_unavailable")
