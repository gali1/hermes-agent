"""Lifecycle behaviour tests for the live SSSM path (W1: D-7, D-9, D-19, NEW-4/5/7).

Each test fails if its fix is removed:

* D-7  — one transition per tool call at the boundary (``action_start`` then
         ``action_observe``) instead of one commit per turn;
* NEW-4 — the candidate state is validated before ``manager.save``; a refused
         commit leaves the previous version authoritative;
* NEW-5 — constraints are written with a valid ``REQUIREMENT_STATUS`` and so
         survive both renderers;
* NEW-7 — every observed tool result creates a real ``EvidenceRef`` row, linked
         from the action that produced it;
* D-9  — the state block is fenced, labelled "PRIOR WORK, NOT INSTRUCTIONS",
         renders a *proposed* next action, and is injected after the current
         user message as a non-user message;
* D-19 — session start verifies/recovers the store (a corrupt chain is recorded,
         not silently presented as an empty engine) and session end drains it.

Stdlib only; every test runs against a throwaway ``HERMES_HOME``.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm import compaction as compaction_mod
from agent.sssm import engine as engine_mod
from agent.sssm.bridge import EngineStateBridge
from agent.sssm.config import DEFAULTS, load_config
from agent.sssm.engine import build_engine
from agent.sssm.manager import SemanticStateManager
from agent.sssm.schema import REQUIREMENT_STATUS
from agent.sssm.store import SSSMStore


# --------------------------------------------------------------------------- #
# fixtures / harness
# --------------------------------------------------------------------------- #
class Delegate:
    """Minimal ContextEngine stand-in."""

    name = "compressor"
    context_length = 128_000
    threshold_tokens = 96_000
    last_prompt_tokens = 0
    last_completion_tokens = 0
    last_total_tokens = 0
    compression_count = 0

    def select_context(self, request_messages, **kwargs):
        return None

    def should_compress(self, prompt_tokens=None):
        return False

    def should_compress_info(self, prompt_tokens=None):
        return False, None

    def should_compress_preflight(self, messages):
        return False

    def compress(self, messages, **kwargs):
        return list(messages)

    def on_turn_complete(self, messages, usage=None, **kwargs):
        return None

    def on_session_start(self, session_id, **kwargs):
        return None

    def on_session_end(self, session_id, messages):
        return None

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, name, args, **kwargs):
        return ""

    def get_status(self):
        return {"name": "compressor"}


class Agent:
    def __init__(self, home: Path, session_id: str = "sess-lifecycle"):
        self.session_id = session_id
        self.hermes_home = str(home)
        self.model = "test-model"


def _config(**overrides):
    """Resolved ``memory.sssm`` config; unknown keys ride through ``raw``."""
    values = {"enabled": True, **overrides}
    assert set(values) - {"enabled"} <= set(DEFAULTS) | {"commit_granularity"}
    return load_config(section=values)


def _home() -> Path:
    return Path(tempfile.mkdtemp(prefix="sssm-life-"))


def _engine(home: Path, *, session_id: str = "sess-lifecycle", **overrides):
    agent = Agent(home, session_id)
    engine = build_engine(Delegate(), _config(**overrides), agent=agent, hermes_home=str(home))
    assert engine is not None, "the enabled config must build an engine"
    return engine


def _db(home: Path) -> Path:
    found = sorted(home.rglob("sssm.db"))
    assert found, "no sssm.db was created"
    return found[0]


def _store(home: Path) -> SSSMStore:
    store = SSSMStore(str(_db(home)))
    store.apply_schema()
    return store


def _task_id(store: SSSMStore) -> str:
    rows = store.list_tasks()
    assert rows, "the bridge committed no task"
    return rows[0]["task_id"]


def _versions(store: SSSMStore, task_id: str) -> list[dict]:
    return sorted(store.list_versions(task_id), key=lambda row: row["version"])


TURN_WITH_TOOL = [
    {"role": "user", "content": "Objective: ship the SSSM lifecycle fix."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "sssm_read", "arguments": '{"path":"agent/sssm/engine.py"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call-1", "content": "engine.py: 1297 lines"},
]


# --------------------------------------------------------------------------- #
# D-7 / NEW-4 — one transition per action boundary, validated before save
# --------------------------------------------------------------------------- #
def test_tool_call_commits_action_start_then_action_observe():
    home = _home()
    engine = _engine(home)
    assert engine.config.commit_granularity == "per_action"

    engine.on_turn_complete(TURN_WITH_TOOL)

    store = _store(home)
    task_id = _task_id(store)
    rows = _versions(store, task_id)
    kinds = [row["kind"] for row in rows]
    assert kinds[-2:] == ["action_start", "action_observe"], kinds
    started, observed = rows[-2], rows[-1]
    payload = json.loads(observed["payload"])
    assert payload["version"] == observed["version"]
    actions = {a["id"]: a for a in payload["actions"]}
    assert actions["call-1"]["status"] == "observed_success", actions
    # the start boundary could never have written the success
    start_payload = json.loads(started["payload"])
    start_actions = {a["id"]: a for a in start_payload["actions"]}
    assert start_actions["call-1"]["status"] == "intended", start_actions


def test_per_turn_granularity_still_commits_once_per_turn():
    home = _home()
    engine = _engine(home, commit_granularity="per_turn")
    assert engine.config.commit_granularity == "per_turn"

    engine.on_turn_complete(TURN_WITH_TOOL)

    store = _store(home)
    kinds = [row["kind"] for row in _versions(store, _task_id(store))]
    assert "action_start" not in kinds and "action_observe" not in kinds, kinds
    assert kinds[-1] == "turn", kinds


def test_invalid_action_boundary_is_not_persisted_and_previous_version_wins():
    """NEW-4: ``validate`` gates ``manager.save``; a refusal changes nothing."""
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete([{"role": "user", "content": "Objective: guard the store."}])

    store = _store(home)
    task_id = _task_id(store)
    manager = SemanticStateManager(store)
    base = manager.load(task_id)
    assert base is not None
    before_version = int(base.version)

    bridge = EngineStateBridge(manager, session_id="sess-lifecycle")
    refused = bridge.sink(
        {
            "task_id": task_id,
            "objective": "Objective: guard the store.",
            "boundary": "action_observe",
            "action": {
                "id": "call-x",
                "tool_name": "terminal",
                "args_digest": "deadbeef",
                # an observation with neither a result nor an error is invalid
                "status": "unknown",
                "error": "",
                "evidence_id": "",
            },
        }
    )
    assert refused.get("committed") is False, refused
    assert "action_needs_observation" in refused.get("violations", []), refused
    # nothing was written: the previous version is still authoritative
    after = manager.load(task_id)
    assert int(after.version) == before_version, (after.version, before_version)
    assert len(_versions(_store(home), task_id)) == len(_versions(store, task_id))


def test_candidate_with_an_invalid_state_is_refused_before_save():
    """NEW-4: the *candidate document* is checked, not just the delta."""
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete([{"role": "user", "content": "Objective: guard the store."}])

    store = _store(home)
    task_id = _task_id(store)
    manager = SemanticStateManager(store)
    before_version = int(manager.load(task_id).version)

    bridge = EngineStateBridge(manager, session_id="sess-lifecycle")
    refused = bridge.sink(
        {
            "task_id": task_id,
            "objective": "Objective: guard the store.",
            "boundary": "action_observe",
            "action": {
                "id": "call-y",
                "tool_name": "terminal",
                "status": "observed_success",  # the delta looks fine ...
                "evidence": {
                    "id": "ev_abc123",
                    "kind": "tool_output",
                    "locator": "tool:call-y",
                    "sha256": "0" * 64,
                },
                "evidence_id": "ev_abc123",
            },
            # ... but the record says something ACTION_STATUS does not allow
            "actions": [
                {
                    "id": "call-y",
                    "tool_name": "terminal",
                    "status": "finished",
                    "evidence_id": "ev_abc123",
                }
            ],
        }
    )
    assert refused.get("committed") is False, refused
    assert "candidate_action_status" in refused.get("violations", []), refused
    assert int(manager.load(task_id).version) == before_version


# --------------------------------------------------------------------------- #
# NEW-5 — constraints keep a valid status and survive both renderers
# --------------------------------------------------------------------------- #
def test_pinned_constraint_has_a_valid_status_and_survives_renderers():
    home = _home()
    engine = _engine(home)
    # a recorded next action, so the recap has a remaining plan to render
    engine.handle_tool_call("sssm", {"action": "next", "text": "run the SSSM suite"})
    engine.on_turn_complete([{"role": "user", "content": "You must never touch run_agent.py."}])

    store = _store(home)
    task_id = _task_id(store)
    state = SemanticStateManager(store).load(task_id)
    assert state is not None
    texts = [r.text for r in state.requirements]
    assert any("never touch run_agent.py" in text for text in texts), texts
    for requirement in state.requirements:
        assert requirement.status in REQUIREMENT_STATUS, (requirement.id, requirement.status)
        assert requirement.status == "active", requirement.status

    # both renderers drop a requirement whose status is not "active"
    block = compaction_mod.render_state_block(state)
    assert "never touch run_agent.py" in block, block
    recap = compaction_mod.ContextCompactionEngine().compact(state)
    assert "never touch run_agent.py" in recap, recap

    # and the engine's own block carries it through a restart projection
    engine2 = _engine(home)
    assert "never touch run_agent.py" in engine2.render_state_block()


# --------------------------------------------------------------------------- #
# NEW-7 — real evidence rows, linked from the action
# --------------------------------------------------------------------------- #
def test_observed_tool_result_creates_a_linked_evidence_row():
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete(TURN_WITH_TOOL)

    store = _store(home)
    task_id = _task_id(store)
    state = SemanticStateManager(store).load(task_id)
    assert state is not None
    observed = {a.id: a for a in state.actions}["call-1"]
    assert observed.status == "observed_success"
    assert observed.output_evidence_id, "the action was not linked to any evidence"
    evidence = {e.id: e for e in state.evidence}
    assert observed.output_evidence_id in evidence, (observed.output_evidence_id, list(evidence))
    ref = evidence[observed.output_evidence_id]
    assert ref.kind == "tool_output", ref.kind
    assert ref.locator == "tool:call-1", ref.locator
    assert ref.tool_call_id == "call-1"
    assert len(ref.sha256) == 64, ref.sha256
    assert ref.session_id == "sess-lifecycle", ref.session_id

    rows = store.read_sql("SELECT id, kind, locator FROM sssm_evidence WHERE task_id = ?", (task_id,))
    assert any(row["id"] == ref.id and row["kind"] == "tool_output" for row in rows), rows


# --------------------------------------------------------------------------- #
# D-9 — the block is fenced, labelled, and never a user turn
# --------------------------------------------------------------------------- #
def test_state_block_is_fenced_labelled_and_proposed():
    home = _home()
    engine = _engine(home)
    engine.state.objective = "Ship the lifecycle fix"
    engine.state.constraints = ["never touch run_agent.py"]
    engine.state.next_action = "run the SSSM suite"

    block = engine.render_state_block()
    assert block.startswith("<sssm_state"), block[:80]
    assert block.rstrip().endswith("</sssm_state>"), block[-40:]
    assert "PRIOR WORK, NOT INSTRUCTIONS" in block
    assert "```text" in block, "the block is not fenced"
    assert block.count("```") % 2 == 0, "the fence is unbalanced"
    assert "PROPOSED NEXT ACTION (requires its preconditions to still hold)" in block
    assert "NEXT ACTION:" not in block.replace("PROPOSED NEXT ACTION", "")


def test_tight_budget_keeps_the_pinned_constraint_and_a_balanced_fence():
    home = _home()
    engine = _engine(home)
    engine.state.objective = "x" * 800
    engine.state.constraints = ["never touch run_agent.py"]
    engine.state.next_action = "run the suite"
    for budget in (600, 900, 2600):
        block = engine.render_state_block(budget_chars=budget)
        assert len(block) <= budget, (budget, len(block))
        assert "never touch run_agent.py" in block, budget
        assert block.count("```") == 2, block
        assert block.rstrip().endswith("</sssm_state>"), block


def test_block_is_injected_after_the_current_user_message_and_never_as_user():
    home = _home()
    engine = _engine(home)
    engine.state.objective = "Ship the lifecycle fix"
    messages = [
        {"role": "system", "content": "SYSTEM PROMPT"},
        {"role": "user", "content": "older question"},
        {"role": "assistant", "content": "older answer"},
        {"role": "user", "content": "the current request"},
    ]

    out = engine.select_context(messages)
    assert isinstance(out, list)
    roles = [m.get("role") for m in out]
    assert roles == ["system", "user", "assistant", "user", "system"], roles
    assert "the current request" in out[3]["content"]
    assert "<sssm_state" in out[4]["content"], out[4]
    # the state never arrives on the channel that reads as a request
    assert not any(
        m.get("role") == "user" and "<sssm_state" in str(m.get("content"))
        for m in out
    ), "the state block was injected as a user turn"


def test_select_context_uses_the_runtime_seam_when_it_exists():
    home = _home()
    engine = _engine(home)
    engine.state.objective = "Ship the lifecycle fix"
    calls: list[tuple] = []

    def assemble_context(state, messages, *, delegate=None, config=None):
        calls.append((state, delegate, config))
        return [*messages, {"role": "system", "content": "RUNTIME-ASSEMBLED"}]

    stub = types.ModuleType("agent.sssm.runtime")
    stub.assemble_context = assemble_context
    import agent.sssm as package

    previous = getattr(package, "runtime", None)
    package.runtime = stub
    sys.modules["agent.sssm.runtime"] = stub
    try:
        out = engine.select_context([{"role": "user", "content": "go"}])
    finally:
        sys.modules.pop("agent.sssm.runtime", None)
        if previous is not None:
            package.runtime = previous
        else:  # pragma: no cover - module did not exist before the test
            delattr(package, "runtime")

    assert out is not None and out[-1]["content"] == "RUNTIME-ASSEMBLED", out
    assert len(calls) == 1, calls
    assert engine.get_status()["sssm"]["inject_seam"] == "runtime"


def test_select_context_falls_back_when_runtime_raises():
    """The fallback path still matters: it is what runs when the seam fails."""
    home = _home()
    engine = _engine(home)
    engine.state.objective = "Ship the lifecycle fix"

    import agent.sssm.runtime as runtime_module

    def _boom(*_a, **_k):
        raise RuntimeError("runtime exploded")

    original = runtime_module.assemble_context
    runtime_module.assemble_context = _boom
    try:
        out = engine.select_context([{"role": "user", "content": "go"}])
    finally:
        runtime_module.assemble_context = original
    assert out is not None and any("<sssm_state" in str(m.get("content")) for m in out)
    assert engine.get_status()["sssm"]["inject_seam"] == "state_block"


# --------------------------------------------------------------------------- #
# D-19 — verify/recover on start, drain/close on end, corruption recorded
# --------------------------------------------------------------------------- #
def test_session_start_records_a_corrupt_store_instead_of_going_empty():
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete([{"role": "user", "content": "Objective: survive corruption."}])
    store = _store(home)
    task_id = _task_id(store)
    store.close()

    # tamper with the newest version's payload, leaving the hash chain broken
    db_path = _db(home)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = "
            "(SELECT MAX(version) FROM sssm_versions WHERE task_id = ?)",
            ('{"task_id":"x","version":1}', task_id, task_id),
        )
        conn.commit()

    engine2 = _engine(home)
    status_before = engine2.get_status()["sssm"]["store"]
    assert status_before["checked"] is False, status_before

    engine2.on_session_start("sess-lifecycle")
    status = engine2.get_status()["sssm"]["store"]
    assert status["checked"] is True, status
    assert status["ok"] is False, status
    assert status["action"] in ("recovered_previous", "checkpoint_restored", "corrupt"), status
    # recovery is reported, not silently swallowed as an empty engine
    assert status["notes"] or status["action"] == "corrupt"


def test_session_end_drains_and_closes_the_store():
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete([{"role": "user", "content": "Objective: close cleanly."}])
    assert engine.get_status()["sssm"]["store"].get("closed") is not True
    versions_before = len(_versions(_store(home), _task_id(_store(home))))

    engine.on_session_end("sess-lifecycle", [{"role": "user", "content": "Objective: close cleanly."}])

    status = engine.get_status()["sssm"]["store"]
    assert status.get("closed") is True, status
    # the handle is really closed: a later write fails loudly instead of
    # re-opening (or silently dropping) the store
    refusals_before = engine.get_status()["sssm"]["refusals"]
    engine.on_turn_complete([{"role": "user", "content": "You must never reopen the store."}])
    after = engine.get_status()["sssm"]
    assert after["refusals"] > refusals_before, after
    assert "closed" in after["last_refusal"], after["last_refusal"]

    # /new in the same process: session start must hand back a usable handle
    engine.on_session_start("sess-lifecycle")
    reopened = engine.get_status()["sssm"]["store"]
    assert reopened.get("ok") is not False, reopened
    assert reopened.get("closed") is not True, reopened
    engine.on_turn_complete([{"role": "user", "content": "You must record the boundary in the ledger."}])
    versions_after = len(_versions(_store(home), _task_id(_store(home))))
    assert versions_after > versions_before, (versions_after, versions_before)


# --------------------------------------------------------------------------- #
# O-2/O-3 — a commit is the verification of the head it just wrote
# --------------------------------------------------------------------------- #
def test_save_records_the_committed_head():
    """``save()`` remembers the row it committed before the next load reads it."""
    home = _home()
    engine = _engine(home)
    from agent.sssm import integrity

    seen = []
    original = integrity.remember_verified

    def _spy(store, task_id, version, head_hash):
        seen.append((str(task_id), int(version), head_hash))
        return original(store, task_id, version, head_hash)

    integrity.remember_verified = _spy
    try:
        engine.on_turn_complete([{"role": "user", "content": "Objective: record the head."}])
    finally:
        integrity.remember_verified = original
    assert seen, "save() did not remember the committed head"
    task_id, version, head_hash = seen[-1]
    store = _store(home)
    row = store.read_sql(
        "SELECT version, payload_hash FROM sssm_versions WHERE task_id = ? "
        "ORDER BY version DESC LIMIT 1",
        (task_id,),
    )[0]
    assert (version, head_hash) == (int(row["version"]), row["payload_hash"])


def test_commit_then_verify_uses_the_remembered_head():
    """A save leaves the head in the process cache; a cold sidecar may tail-walk only new rows."""
    home = _home()
    engine = _engine(home)
    engine.on_turn_complete([{"role": "user", "content": "Objective: keep the load cheap."}])
    store = _store(home)
    task_id = _task_id(store)
    from agent.sssm import integrity

    integrity._CHAIN_CACHE.clear()  # force the sidecar path: a cold start
    queries: list[str] = []
    original = store.read_sql

    def _spy(sql, params=()):
        queries.append(sql)
        return original(sql, params)

    store.read_sql = _spy
    ok, broken = integrity.verify_chain(store, task_id)
    assert ok and broken is None, (ok, broken)
    full_walk = [
        sql for sql in queries
        if "FROM sssm_versions" in sql
        and "version > ?" not in sql
        and "version DESC LIMIT 1" not in sql
    ]
    assert not full_walk, queries


def test_session_start_defers_the_store_open_on_a_running_loop():
    """O-4: a running asyncio loop must return from on_session_start, not walk the chain."""
    import asyncio
    import threading

    home = _home()
    engine = _engine(home)
    started = threading.Event()
    release = threading.Event()
    original = engine._open_store
    calls: list[str] = []

    def _slow():
        started.set()
        release.wait(5.0)
        original()
        calls.append("opened")

    object.__setattr__(engine, "_open_store", _slow)

    async def _on_loop():
        engine.on_session_start("sess-async", model="m", platform="cli")
        assert started.wait(2.0), "the background open never started"

    asyncio.run(_on_loop())
    assert not engine._store_open_event.is_set(), "on_session_start blocked the loop on the open"
    release.set()
    assert engine._await_store(5.0) is True
    assert calls == ["opened"]


# --------------------------------------------------------------------------- #
# standalone runner (repo convention for this suite)
# --------------------------------------------------------------------------- #
def _run_standalone() -> int:
    import traceback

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
