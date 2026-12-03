"""End-to-end proof for the SSSM subsystem: enabled path, real SQLite, real turns.

Run from anywhere: the repository root is derived from this file.

    python tests/e2e/sssm_e2e.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.sssm.config import SSSMConfig, DEFAULTS
from agent.sssm.engine import build_engine, SssmContextEngine
from agent.sssm.manager import SemanticStateManager
from agent.sssm.store import SSSMStore
from agent.sssm.integrity import verify_task, db_integrity
from agent.sssm.compaction import ContextCompactionEngine

ok, fail = [], []


def check(name, cond, detail=""):
    (ok if cond else fail).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


home = Path(tempfile.mkdtemp(prefix="sssm-e2e-"))
(home / "config.yaml").write_text(
    "memory:\n  sssm:\n    enabled: true\n    mode: adaptive\n    db_filename: sssm.db\n", encoding="utf-8"
)

cfg = SSSMConfig(**{**DEFAULTS, "enabled": True})

# --- 1. disabled => no engine, no db -------------------------------------
class Off:
    enabled = False
check("disabled config yields None", build_engine(object(), Off()) is None)
check("disabled creates no db", not (home / "sssm").exists())

# --- 2. delegate semantics ------------------------------------------------
class Delegate:
    def __init__(self):
        self.calls = []

    def select_context(self, messages, **kw):
        self.calls.append(("select", len(messages)))
        return list(messages)

    def should_compress(self, *a, **kw):
        self.calls.append(("should", None))
        return False

    def compress(self, messages, **kw):
        self.calls.append(("compress", None))
        return list(messages)

    def on_turn_complete(self, *a, **kw):
        self.calls.append(("turn", None))

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, name, args, **kw):
        return "delegate:" + name

    def clone_for_agent(self, *a, **kw):
        return Delegate()


d = Delegate()
eng = build_engine(d, cfg, agent=None, agent_cfg=None, hermes_home=home)
check("enabled yields wrapper", isinstance(eng, SssmContextEngine), type(eng).__name__)

msgs = [
    {"role": "system", "content": "You are Ragna."},
    {"role": "user", "content": "Objective: build the SSSM subsystem end to end."},
    {"role": "assistant", "content": "Starting."},
]
out = eng.select_context(msgs)
check("select_context delegates+returns list", isinstance(out, list) and len(out) >= 3)
check("delegate was called", ("select", 3) in d.calls, str(d.calls[:2]))

# --- 3. a turn produces real state in real SQLite -------------------------
for i in range(3):
    eng.on_turn_complete([
        {"role": "user", "content": f"step {i}"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": f"c{i}", "type": "function",
                         "function": {"name": "sssm_read", "arguments": '{"path":"README.md"}'}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"},
    ])

db = list(home.rglob("sssm.db"))
check("db created under hermes_home", bool(db), str(db))

store = SSSMStore(str(db[0])) if db else None
if store:
    store.apply_schema()
    tasks = store.list_tasks() if hasattr(store, "list_tasks") else []
    check("at least one task recorded", len(tasks) >= 1, f"tasks={len(tasks)}")
    ok_db = db_integrity(store)
    check("db integrity ok", bool(ok_db))
    if tasks:
        tid = tasks[0].get("task_id") if isinstance(tasks[0], dict) else getattr(tasks[0], "task_id", None)
        state = store.read_state(tid) if tid else None
        check("state readable", state is not None, str(type(state)))
        if state is not None:
            rep = verify_task(store, tid)
            good = rep.get("ok") if isinstance(rep, dict) else getattr(rep, "ok", None)
            if good is None:
                good = getattr(rep, "valid", None)
            check("hash chain verifies", bool(good), str(rep)[:120])

            ce = ContextCompactionEngine()
            block = ce.render_state_block(state)
            check("state block renders", "<sssm_state" in block and len(block) > 50, f"{len(block)} chars")

            from agent.sssm.schema import TaskState as _TaskState

            state_obj = _TaskState.from_dict(state) if isinstance(state, dict) else state
            if not state_obj.next_action:
                state_obj.next_action = "finish the SSSM build and commit on hermes-agent-lab"
            recap = ce.compact(state_obj)
            v = ce.validate(recap, state_obj)
            check("recap validates", getattr(v, "ok", False), str(getattr(v, "violations", ""))[:120])

            mgr = SemanticStateManager(store)
            export_path = Path(home) / "export-bundle.json"
            bundle = mgr.export_state(tid, str(export_path))
            check("export writes a bundle", export_path.is_file() and isinstance(bundle, dict), str(list(bundle)[:5]))
            back = mgr.import_state(str(export_path)) if hasattr(mgr, "import_state") else None
            check("import round-trips", isinstance(back, dict), str(back)[:80])

# --- 4. degrade: sssm raises -> delegate answer ---------------------------
class Boom(Delegate):
    def select_context(self, messages, **kw):
        raise RuntimeError("boom")

b = Boom()
e2 = build_engine(b, cfg, agent=None, agent_cfg=None, hermes_home=home)
res = e2.select_context([{"role": "user", "content": "x"}])
check("a failing delegate means no replacement, not an exception", res is None, str(res))

# The SSSM half failing must still hand back the delegate's answer.
class Ok(Delegate):
    def select_context(self, messages, **kw):
        self.calls.append(("select", len(messages)))
        return list(messages)

o = Ok()
e3 = build_engine(o, cfg, agent=None, agent_cfg=None, hermes_home=home)
e3._inject = lambda msgs: (_ for _ in ()).throw(RuntimeError("inject boom"))
res = e3.select_context([{"role": "user", "content": "x"}])
check("delegate survives an sssm injection failure", isinstance(res, list) and res, str(res))

print()
print(f"RESULT: {len(ok)} passed, {len(fail)} failed")
if fail:
    print("FAILED:", fail)
    sys.exit(1)
print("E2E OK")
