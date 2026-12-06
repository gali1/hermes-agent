"""Contract tests for the engine <-> store persistence bridge.

Collected pytest module (W7): the file previously ran at import time with a
``check()`` helper, so pytest collected zero tests from it. Every assertion the
script made is preserved below as a ``test_*`` function; the numbering follows
the script's sections.

Regression cover for the three defects found during integration:
  1. engine and store disagreeing on task_id (every commit after the first
     looked like a CAS conflict against a nonexistent task);
  2. no version per turn (state lived only in memory);
  3. state not resumed after a restart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.bridge import (  # noqa: E402
    EngineStateBridge,
    engine_dict_to_task_state,
    task_state_to_engine_dict,
)
from agent.sssm.config import DEFAULTS, SSSMConfig, load_config  # noqa: E402
from agent.sssm.engine import build_engine  # noqa: E402
from agent.sssm.integrity import verify_task  # noqa: E402
from agent.sssm.manager import SemanticStateManager  # noqa: E402
from agent.sssm.store import SSSMStore  # noqa: E402


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    """Override tests/conftest.py's MoA cache reset for this module.

    The repository-level autouse fixture imports ``agent.moa_loop``, which
    reaches ``hermes_yaml`` -> ``ruamel``. That dependency is absent on this
    host (the full suite cannot import), and these tests never touch MoA, so a
    no-op override keeps the module collectable without changing shared
    conftest state.
    """
    yield


class Delegate:
    def select_context(self, messages, **kw):
        return list(messages)

    def should_compress(self, *a, **kw):
        return False

    def compress(self, messages, **kw):
        return list(messages)

    def on_turn_complete(self, *a, **kw):
        return None

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, name, args, **kw):
        return ""


class Agent:
    def __init__(self, home):
        self.session_id = "sess-bridge"
        self.hermes_home = str(home)
        self.model = "test-model"


TURNS = [
    [{"role": "user", "content": "Objective: ship the SSSM subsystem."}],
    [
        {"role": "user", "content": "continue"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "sssm_read", "arguments": '{"path":"a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ],
    [{"role": "user", "content": "next"}, {"role": "assistant", "content": "tests pass"}],
]

PAYLOAD = {
    "task_id": "t1",
    "version": 4,
    "objective": "obj",
    "constraints": ["never delete", "add only"],
    "facts": ["db works"],
    "assumptions": ["assume x"],
    "questions": ["which?"],
    "decisions": [{"decision": "use sqlite", "rationale": "stdlib"}],
    "actions": [
        {"id": "a1", "tool_name": "read", "status": "observed_success", "evidence_id": "e1"}
    ],
    "next_action": "test",
    "phase": "build",
    "mode": "adaptive",
}


@pytest.fixture
def scenario(tmp_path):
    """Enabled engine driven through three turns, plus an open store handle."""
    # per_turn is still a supported granularity (contract v1 §2): pinned so the
    # "one version per turn" assertion keeps its original meaning. The per-action
    # default is covered by tests/agent/test_sssm_lifecycle.py.
    cfg = load_config(section={"enabled": True, "commit_granularity": "per_turn"})
    agent = Agent(tmp_path)
    engine = build_engine(Delegate(), cfg, agent=agent, hermes_home=str(tmp_path))
    assert engine is not None
    for turn in TURNS:
        engine.on_turn_complete(turn)
    dbs = sorted(tmp_path.rglob("sssm.db"))
    assert dbs, "bridge wrote no sssm.db"
    store = SSSMStore(str(dbs[0]))
    store.apply_schema()
    return {
        "home": tmp_path,
        "cfg": cfg,
        "agent": agent,
        "engine": engine,
        "store": store,
        "task_id": store.list_tasks()[0]["task_id"],
    }


# --- 1. disabled stays inert ------------------------------------------------
class Off:
    enabled = False


def test_disabled_builds_no_engine(tmp_path):
    assert build_engine(Delegate(), Off(), hermes_home=str(tmp_path)) is None


def test_disabled_writes_no_db(tmp_path):
    build_engine(Delegate(), Off(), hermes_home=str(tmp_path))
    assert not (tmp_path / "sssm").exists()


# --- 2. enabled persists every turn ---------------------------------------
def test_one_task_for_the_session(scenario):
    tasks = scenario["store"].list_tasks()
    assert len(tasks) == 1, f"n={len(tasks)}"


def test_a_version_per_turn(scenario):
    versions = sorted(v["version"] for v in scenario["store"].list_versions(scenario["task_id"]))
    assert versions == [1, 2, 3], str(versions)


def test_engine_adopts_the_store_task_id(scenario):
    engine, tid = scenario["engine"], scenario["task_id"]
    assert engine.state.task_id == tid, f"{engine.state.task_id} vs {tid}"


def test_engine_version_tracks_the_store(scenario):
    versions = sorted(v["version"] for v in scenario["store"].list_versions(scenario["task_id"]))
    assert scenario["engine"].state.version == versions[-1], f"v={scenario['engine'].state.version}"


def test_chain_intact_after_bridge_writes(scenario):
    rep = verify_task(scenario["store"], scenario["task_id"])
    assert bool(rep.get("hash_chain_ok")) and bool(rep.get("ok")), str(rep)[:80]


# --- 3. restart resumes ----------------------------------------------------
def _restarted(scenario):
    engine2 = build_engine(
        Delegate(),
        scenario["cfg"],
        agent=scenario["agent"],
        hermes_home=str(scenario["home"]),
    )
    assert engine2 is not None
    return engine2


def test_restart_keeps_objective(scenario):
    engine2 = _restarted(scenario)
    assert engine2.state.objective.startswith("Objective: ship"), repr(engine2.state.objective[:40])


def test_restart_keeps_task_id(scenario):
    assert _restarted(scenario).state.task_id == scenario["task_id"]


def test_restart_keeps_version(scenario):
    versions = sorted(v["version"] for v in scenario["store"].list_versions(scenario["task_id"]))
    engine2 = _restarted(scenario)
    assert engine2.state.version == versions[-1], f"v={engine2.state.version}"


def test_restart_keeps_observed_actions(scenario):
    engine2 = _restarted(scenario)
    assert len(engine2.state.actions) >= 1, f"n={len(engine2.state.actions)}"


# --- 4. mapping is faithful ------------------------------------------------
def test_mapping_constraints_become_pinned_requirements():
    ts = engine_dict_to_task_state(PAYLOAD, version=4)
    assert len(ts.requirements) == 2 and all(r.pinned for r in ts.requirements)


def test_mapping_facts_become_accepted_claims():
    ts = engine_dict_to_task_state(PAYLOAD, version=4)
    assert any(c.claim_type == "fact" and c.status == "accepted" for c in ts.claims)


def test_round_trip_keeps_objective():
    back = task_state_to_engine_dict(engine_dict_to_task_state(PAYLOAD, version=4))
    assert back["objective"] == "obj"


def test_round_trip_keeps_constraints():
    back = task_state_to_engine_dict(engine_dict_to_task_state(PAYLOAD, version=4))
    assert back["constraints"] == ["never delete", "add only"]


def test_round_trip_keeps_action_status():
    back = task_state_to_engine_dict(engine_dict_to_task_state(PAYLOAD, version=4))
    assert back["actions"][0]["status"] == "observed_success"


def test_objective_original_is_immutable():
    ts = engine_dict_to_task_state(PAYLOAD, version=4)
    ts2 = engine_dict_to_task_state({**PAYLOAD, "objective": "changed"}, version=5, prior=ts)
    assert ts2.objective_original == "obj"


def test_objective_current_tracks_change():
    ts = engine_dict_to_task_state(PAYLOAD, version=4)
    ts2 = engine_dict_to_task_state({**PAYLOAD, "objective": "changed"}, version=5, prior=ts)
    assert ts2.objective_current == "changed"


# --- 5. bridge never raises ----------------------------------------------
class BrokenManager:
    def list_tasks(self, **kw):
        raise RuntimeError("db gone")

    def current(self):
        raise RuntimeError("db gone")

    def load(self, *a, **kw):
        raise RuntimeError("db gone")


def test_broken_manager_provider_degrades_to_none():
    b = EngineStateBridge(BrokenManager(), session_id="s")
    assert b.provider() is None


def test_broken_manager_sink_degrades_to_error_dict():
    b = EngineStateBridge(BrokenManager(), session_id="s")
    res = b.sink({"objective": "x"})
    assert isinstance(res, dict) and "error" in res, str(res)


def test_broken_manager_sink_counts_the_error():
    b = EngineStateBridge(BrokenManager(), session_id="s")
    b.sink({"objective": "x"})
    assert b.errors >= 1


# --- 6. empty store: provider returns None --------------------------------
def test_provider_on_empty_store_returns_none(tmp_path):
    store = SSSMStore(str(tmp_path / "s.db"))
    store.apply_schema()
    bridge = EngineStateBridge(SemanticStateManager(store), session_id="z")
    assert bridge.provider() is None


# --- 7. a refused CAS commit re-derives at the store head ------------------
def test_refused_commit_resyncs_and_retries_once_at_the_store_head(scenario, monkeypatch):
    """Another writer (a resumed session, a second surface) advances the task between this
    bridge's read and its save. The refusal must not wedge the bridge: it reloads the
    authoritative row and re-issues the same commit once at the new base version. Without
    that, ``manager.current()`` keeps returning the stale in-memory head and every later
    commit conflicts forever (observed as repeated ``was not persisted (not committed)``)."""
    from agent.sssm.manager import CommitOutcome

    engine, store = scenario["engine"], scenario["store"]
    bridge = engine._bridge
    manager = bridge._manager
    task_id = scenario["task_id"]
    head_before = int(store.read_state(task_id)["version"])
    assert bridge._version == head_before  # precondition: bridge is in sync

    expected_versions: list = []
    real_save = manager.save

    def flaky_save(**kwargs):
        expected_versions.append(int(kwargs.get("expected_version") or 0))
        if len(expected_versions) == 1:
            # Simulate the store refusing the stale base version.
            return CommitOutcome(False, int(kwargs.get("expected_version") or 0), kwargs.get("state"), True, False,
                                 ["version_conflict"])
        return real_save(**kwargs)

    monkeypatch.setattr(manager, "save", flaky_save)

    payload = engine.state.to_dict()
    result = bridge.sink(payload)

    assert result.get("committed") is True, f"commit lost after the conflict: {result}"
    assert len(expected_versions) == 2, f"retry did not happen: {expected_versions}"
    assert expected_versions[0] == head_before
    assert expected_versions[1] == head_before  # reloaded head, then re-issued
    head_after = int(store.read_state(task_id)["version"])
    assert head_after == head_before + 1, f"commit lost: {head_before} -> {head_after}"
    assert bridge._version == head_after

