"""Contract tests for the engine <-> store persistence bridge.

Regression cover for the three defects found during integration:
  1. engine and store disagreeing on task_id (every commit after the first
     looked like a CAS conflict against a nonexistent task);
  2. no version per turn (state lived only in memory);
  3. state not resumed after a restart.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.sssm.bridge import EngineStateBridge, engine_dict_to_task_state, task_state_to_engine_dict
from agent.sssm.config import DEFAULTS, SSSMConfig, load_config
from agent.sssm.engine import build_engine
from agent.sssm.integrity import verify_task
from agent.sssm.manager import SemanticStateManager
from agent.sssm.schema import TaskState
from agent.sssm.store import SSSMStore

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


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
    [{"role": "user", "content": "continue"},
     {"role": "assistant", "content": "", "tool_calls": [
         {"id": "c1", "type": "function",
          "function": {"name": "sssm_read", "arguments": '{"path":"a.py"}'}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "ok"}],
    [{"role": "user", "content": "next"}, {"role": "assistant", "content": "tests pass"}],
]


def scenario():
    home = Path(tempfile.mkdtemp(prefix="sssm-bridge-"))
    # per_turn is still a supported granularity (contract v1 §2): this scenario
    # pins it so the "one version per turn" assertion keeps its original meaning.
    # The per-action default is covered by tests/agent/test_sssm_lifecycle.py.
    cfg = load_config(section={"enabled": True, "commit_granularity": "per_turn"})
    agent = Agent(home)
    engine = build_engine(Delegate(), cfg, agent=agent, hermes_home=str(home))
    for turn in TURNS:
        engine.on_turn_complete(turn)
    dbs = sorted(home.rglob("sssm.db"))
    store = SSSMStore(str(dbs[0]))
    store.apply_schema()
    return home, cfg, agent, engine, store


# --- 1. disabled stays inert ------------------------------------------------
class Off:
    enabled = False


home0 = Path(tempfile.mkdtemp(prefix="sssm-off-"))
check("disabled builds no engine", build_engine(Delegate(), Off(), hermes_home=str(home0)) is None)
check("disabled writes no db", not (home0 / "sssm").exists())

# --- 2. enabled persists every turn ---------------------------------------
home, cfg, agent, engine, store = scenario()
tasks = store.list_tasks()
check("one task for the session", len(tasks) == 1, f"n={len(tasks)}")
tid = tasks[0]["task_id"]
versions = sorted(v["version"] for v in store.list_versions(tid))
check("a version per turn", versions == [1, 2, 3], str(versions))
check("engine adopts the store task id", engine.state.task_id == tid, f"{engine.state.task_id} vs {tid}")
check("engine version tracks the store", engine.state.version == versions[-1], f"v={engine.state.version}")
rep = verify_task(store, tid)
check("chain intact after bridge writes", bool(rep.get("hash_chain_ok")) and bool(rep.get("ok")), str(rep)[:80])

# --- 3. restart resumes ----------------------------------------------------
engine2 = build_engine(Delegate(), cfg, agent=agent, hermes_home=str(home))
check("restart keeps objective", engine2.state.objective.startswith("Objective: ship"), repr(engine2.state.objective[:40]))
check("restart keeps task id", engine2.state.task_id == tid)
check("restart keeps version", engine2.state.version == versions[-1], f"v={engine2.state.version}")
check("restart keeps observed actions", len(engine2.state.actions) >= 1, f"n={len(engine2.state.actions)}")

# --- 4. mapping is faithful ------------------------------------------------
payload = {
    "task_id": "t1", "version": 4, "objective": "obj",
    "constraints": ["never delete", "add only"],
    "facts": ["db works"], "assumptions": ["assume x"], "questions": ["which?"],
    "decisions": [{"decision": "use sqlite", "rationale": "stdlib"}],
    "actions": [{"id": "a1", "tool_name": "read", "status": "observed_success", "evidence_id": "e1"}],
    "next_action": "test", "phase": "build", "mode": "adaptive",
}
ts = engine_dict_to_task_state(payload, version=4)
check("constraints become pinned requirements",
      len(ts.requirements) == 2 and all(r.pinned for r in ts.requirements))
check("facts become accepted claims",
      any(c.claim_type == "fact" and c.status == "accepted" for c in ts.claims))
back = task_state_to_engine_dict(ts)
check("round trip keeps objective", back["objective"] == "obj")
check("round trip keeps constraints", back["constraints"] == ["never delete", "add only"])
check("round trip keeps action status", back["actions"][0]["status"] == "observed_success")

# objective_original is immutable across updates
ts2 = engine_dict_to_task_state({**payload, "objective": "changed"}, version=5, prior=ts)
check("objective_original is immutable", ts2.objective_original == "obj")
check("objective_current tracks change", ts2.objective_current == "changed")

# --- 5. bridge never raises ----------------------------------------------
class BrokenManager:
    def list_tasks(self, **kw):
        raise RuntimeError("db gone")

    def current(self):
        raise RuntimeError("db gone")

    def load(self, *a, **kw):
        raise RuntimeError("db gone")


b = EngineStateBridge(BrokenManager(), session_id="s")
check("provider degrades to None", b.provider() is None)
res = b.sink({"objective": "x"})
check("sink degrades to an error dict", isinstance(res, dict) and "error" in res, str(res))
check("sink counts the error", b.errors >= 1)

# --- 6. empty store: provider returns None --------------------------------
home_e = Path(tempfile.mkdtemp(prefix="sssm-empty-"))
store_e = SSSMStore(str(home_e / "s.db"))
store_e.apply_schema()
check("provider on empty store -> None", EngineStateBridge(SemanticStateManager(store_e), session_id="z").provider() is None)

print()
print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("BRIDGE OK")
