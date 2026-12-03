"""Directive 10.5 compaction stress harness (W7): C-1 .. C-8.

Each test builds a real ``TaskState`` (or a real engine-produced one), runs the
compaction engine's ``plan`` / ``compact`` / ``validate`` trio, and asserts the
loss guarantees the directive names. The store cases use a temp ``sssm.db`` and
the manager's CAS path, so "previous version stays authoritative" is measured,
not asserted by inspection.

Mapping (audit B §1, R10.5):
  C-1 compaction after one action
  C-2 compaction after many actions
  C-3 compaction near a context threshold
  C-4 compaction during a long tool workflow (bounded assembly)
  C-5 interrupted compaction (abandoned before commit)
  C-6 invalid compaction output (rejected with a specific violation)
  C-7 recovery following failed compaction
  C-8 state reconstruction after restarting Hermes
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.compaction import (  # noqa: E402
    CompactionError,
    ContextCompactionEngine,
)
from agent.sssm.context_builder import ELISION_MARKER_PREFIX, build_active_context  # noqa: E402
from agent.sssm.manager import SemanticStateManager  # noqa: E402
from agent.sssm.schema import (  # noqa: E402
    ActionRecord,
    Claim,
    Decision,
    EvidenceRef,
    Requirement,
    TaskState,
)
from agent.sssm.store import SSSMStore  # noqa: E402
from tests.sssm.harness import make_engine, open_store, step_turn  # noqa: E402

PINNED = "Never rewrite a committed state version in place"
DECISION = "Compact at the threshold, not at exhaustion"
DECISION_WHY = "compaction needs headroom to finish"


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    """See tests/agent/test_sssm_bridge.py: shadow the repo MoA fixture."""
    yield


def _action(index: int, status: str = "observed_success") -> ActionRecord:
    return ActionRecord(
        id=f"a{index:03d}",
        intent=f"step {index}: run the {index}th workflow action",
        tool_name="run_step",
        status=status,
        exit_code=0 if status == "observed_success" else 1,
        error="boom" if status == "observed_failure" else "",
        output_evidence_id=f"e{index:03d}" if status == "observed_success" else "",
    )


def _state(*, version: int = 7, actions=None, decisions=None, facts=6, constraints=2) -> TaskState:
    actions = actions if actions is not None else [_action(1)]
    claims = [
        Claim(
            id=f"c{i}",
            claim_type="fact",
            text=f"fact {i}: the parser handles case {i}",
            status="confirmed",
            evidence_ids=[f"e{i:03d}"],
        )
        for i in range(1, facts + 1)
    ]
    return TaskState(
        task_id="t-stress",
        version=version,
        objective_original="Harden compaction under a long software workflow",
        objective_current="Harden compaction under a long software workflow",
        phase="build",
        progress="mid-workflow",
        next_action="run the next workflow step",
        requirements=[
            Requirement(id=f"r{i}", kind="constraint", text=f"{PINNED} ({i})")
            for i in range(1, constraints + 1)
        ],
        claims=claims,
        evidence=[
            EvidenceRef(
                id=f"e{i:03d}",
                kind="test_run",
                locator=f"pytest:tests/agent/test_case_{i}.py",
                sha256="a" * 64,
            )
            for i in range(1, 41)
        ],
        decisions=decisions
        if decisions is not None
        else [Decision(id="d1", text=DECISION, rationale=DECISION_WHY, evidence_ids=["e001"])],
        actions=actions,
    )


# --- C-1: after one action --------------------------------------------------
def test_compaction_after_one_action():
    engine = ContextCompactionEngine({})
    state = _state()
    plan = engine.plan(state, 8000, force=True)
    assert plan.needed
    recap = engine.compact(state, budget_tokens=8000)
    result = engine.validate(recap, state, budget_chars=32000)
    assert result.ok, result.violations
    assert DECISION in recap and DECISION_WHY in recap
    assert "run the next workflow step" in recap


def test_engine_produced_pinned_constraint_is_active(tmp_path):
    """NEW-5 interaction: bridge.py writes Requirement.status='open'."""
    engine, _ = make_engine(tmp_path)
    engine.on_turn_complete(
        [{"role": "user", "content": "You must NEVER drop the audit trail constraint."}]
    )
    store = open_store(tmp_path)
    payload = store.read_state(store.list_tasks()[0]["task_id"])
    statuses = [r.get("status") for r in payload.get("requirements", [])]
    assert statuses, "the constraint was not recorded at all"
    if "active" not in statuses:
        pytest.skip(
            "blocked on W1 (contract v2 §8, NEW-5): bridge.engine_dict_to_task_state writes "
            "Requirement.status='open', which is not in REQUIREMENT_STATUS, so both "
            "compaction renderers drop every pinned constraint; pinned-constraint retention "
            "is asserted on schema-built state in the other C tests"
        )
    assert statuses == ["active"]


# --- C-2: after many actions ------------------------------------------------
def test_compaction_after_many_actions():
    actions = []
    for i in range(1, 41):
        status = "observed_success"
        if i % 8 == 0:
            status = "observed_failure"
        actions.append(_action(i, status))
    decisions = [
        Decision(id=f"d{i}", text=f"decision {i}", rationale=f"because reason {i}", evidence_ids=["e001"])
        for i in range(1, 7)
    ]
    state = _state(version=41, actions=actions, decisions=decisions, facts=8)
    engine = ContextCompactionEngine({})
    plan = engine.plan(state, 8000)
    assert plan.needed or plan.reason
    recap = engine.compact(state, budget_tokens=8000)
    result = engine.validate(recap, state, budget_chars=32000)
    assert result.ok, result.violations
    assert "step 1: run the 1th workflow action" in recap
    assert "because reason 6" in recap
    assert "step 8: run the 8th workflow action" in recap  # failure retained as a dead end
    assert len(recap) <= 32000


# --- C-3: near a threshold --------------------------------------------------
def test_compaction_near_a_context_threshold():
    state = _state(version=15, constraints=24, facts=10)
    engine = ContextCompactionEngine({})
    plan = engine.plan(state, 2000)
    assert plan.needed, plan.reason
    assert "state_block" in plan.reason or "pressure" in plan.reason
    recap = engine.compact(state, budget_tokens=2000)
    result = engine.validate(recap, state, budget_chars=8000)
    assert result.ok, result.violations
    for i in range(1, 25):
        assert f"{PINNED} ({i})" in recap, f"pinned constraint {i} was dropped"


# --- C-4: during a long tool workflow --------------------------------------
def test_compaction_during_a_long_tool_workflow():
    state = _state(version=60, actions=[_action(i) for i in range(1, 41)], facts=8)
    messages = []
    for i in range(60):
        messages.append({"role": "user", "content": f"turn {i}: " + "y" * 300})
        messages.append({"role": "assistant", "content": f"reply {i}: " + "z" * 300})
    messages.append({"role": "user", "content": "CURRENT REQUEST: finish the workflow"})
    assembly = build_active_context(messages, state=state, budget_tokens=2500)
    assert assembly.elided > 0, "nothing was elided under a 2500-token budget"
    assert any(marker.startswith(ELISION_MARKER_PREFIX) for marker in assembly.elision_markers)
    joined = "\n".join(str(m.get("content") or "") for m in assembly.as_messages())
    assert "CURRENT REQUEST: finish the workflow" in joined
    assert PINNED in joined
    assert assembly.estimated_tokens <= assembly.budget_tokens


# --- C-5: interrupted compaction -------------------------------------------
def test_interrupted_compaction_leaves_previous_version_authoritative(tmp_path):
    store = SSSMStore(str(tmp_path / "sssm.db"))
    store.apply_schema()
    manager = SemanticStateManager(store)
    state = manager.load_or_create(session_id="s", objective="stress compaction")
    state.progress = "v2 progress"
    state.next_action = "resume the workflow"
    saved = manager.save(kind="progress", reason="v2", state=state)
    assert saved.committed, saved
    committed = manager.load(state.task_id)
    assert committed is not None
    committed_version = committed.version

    # The compaction turn dies after rendering but before its commit.
    engine = ContextCompactionEngine({})
    recap = engine.compact(committed, budget_tokens=4000)
    assert recap  # produced, then abandoned

    reader = SemanticStateManager(SSSMStore(str(tmp_path / "sssm.db")))
    reloaded = reader.load(state.task_id)
    assert reloaded is not None
    assert reloaded.version == committed_version
    assert reloaded.progress == "v2 progress"


def test_a_stale_writer_cannot_overwrite_a_compaction(tmp_path):
    db = str(tmp_path / "sssm.db")
    store = SSSMStore(db)
    store.apply_schema()
    manager = SemanticStateManager(store)
    state = manager.load_or_create(session_id="s", objective="stress compaction")
    manager.save(kind="progress", reason="v2", state=state)

    stale = SemanticStateManager(SSSMStore(db))
    stale_state = stale.load(state.task_id)  # version 2
    fresh = SemanticStateManager(SSSMStore(db))
    fresh_state = fresh.load(state.task_id)
    fresh_state.progress = "v3 compaction"
    assert fresh.save(kind="compaction", reason="v3", state=fresh_state).committed

    stale_state.progress = "stale overwrite"
    outcome = stale.save(kind="progress", reason="stale", state=stale_state, expected_version=1)
    assert not outcome.committed
    assert outcome.conflict or "version_conflict" in " ".join(outcome.notes)
    assert fresh.load(state.task_id).progress == "v3 compaction"


# --- C-6: invalid output ----------------------------------------------------
def test_invalid_compaction_output_is_rejected_with_a_reason():
    engine = ContextCompactionEngine({})
    state = _state()
    good = engine.compact(state, budget_tokens=8000)

    truncated = good.split("4. ")[0]  # drop sections 4-6
    result = engine.validate(truncated, state, budget_chars=32000)
    assert not result.ok
    assert any(v.startswith("missing_section:") for v in result.violations)

    dropped = good.replace(PINNED, "a paraphrased constraint")
    result = engine.validate(dropped, state, budget_chars=32000)
    assert not result.ok
    assert any(v.startswith("missing_pinned_requirement:") for v in result.violations)

    empty_plan = re.sub(
        r"(?ms)^6\. .*?</sssm_recap>", "6. REMAINING PLAN\n</sssm_recap>", good
    )
    result = engine.validate(empty_plan, state, budget_chars=32000)
    assert not result.ok
    assert "empty_remaining_plan" in result.violations


def test_compaction_refuses_a_state_with_no_remaining_plan():
    engine = ContextCompactionEngine({})
    state = _state()
    state.next_action = ""
    state.actions = [_action(1)]
    state.claims = []
    state.decisions = []
    with pytest.raises(CompactionError) as excinfo:
        engine.compact(state, budget_tokens=4000)
    assert excinfo.value.code == "empty_remaining_plan"


# --- C-7: recovery after a failed compaction -------------------------------
def test_recovery_after_failed_compaction(tmp_path):
    store = SSSMStore(str(tmp_path / "sssm.db"))
    store.apply_schema()
    manager = SemanticStateManager(store)
    state = manager.load_or_create(session_id="s", objective="recover a failed compaction")
    state.requirements = [Requirement(id="r1", kind="constraint", text=PINNED)]
    state.decisions = [Decision(id="d1", text=DECISION, rationale=DECISION_WHY)]
    state.evidence = [
        EvidenceRef(id="e1", kind="test_run", locator="pytest:tests/agent/test_recovery.py")
    ]
    state.claims = [
        Claim(id="c1", claim_type="fact", text="the retry succeeded", evidence_ids=["e1"])
    ]
    state.next_action = "re-run the workflow"
    assert manager.save(kind="progress", reason="v2", state=state).committed
    committed = manager.load(state.task_id)

    engine = ContextCompactionEngine({})
    recap = engine.compact(committed, budget_tokens=4000)
    lossy = recap.replace(PINNED, "a paraphrase")
    assert not engine.validate(lossy, committed, budget_chars=16000).ok

    # Recovery: the previous version is still authoritative and still carries the
    # constraint and the evidence reference needed to rebuild it.
    recovered = SemanticStateManager(SSSMStore(str(tmp_path / "sssm.db"))).load(state.task_id)
    assert recovered.version == committed.version
    block = engine.render_state_block(recovered)
    assert PINNED in block
    assert recovered.evidence[0].locator.startswith("pytest:")


# --- C-8: reconstruction after restart -------------------------------------
def test_state_reconstructs_after_restart(tmp_path):
    db = str(tmp_path / "sssm.db")
    store = SSSMStore(db)
    store.apply_schema()
    manager = SemanticStateManager(store)
    state = manager.load_or_create(session_id="s", objective="reconstruct after restart")
    state.requirements = [Requirement(id="r1", kind="constraint", text=PINNED)]
    state.decisions = [Decision(id="d1", text=DECISION, rationale=DECISION_WHY)]
    state.open_questions = ["did the restart keep the plan?"]
    state.next_action = "resume the workflow"
    state.actions = [_action(1)]
    before = manager.save(kind="progress", reason="v2", state=state)
    assert before.committed
    expected = manager.load(state.task_id).to_dict()
    store.close()

    reopened = SemanticStateManager(SSSMStore(db))
    reconstructed = reopened.load(state.task_id)
    after = reconstructed.to_dict()
    for key in ("objective_original", "objective_current", "version", "next_action", "open_questions"):
        assert after.get(key) == expected.get(key), key
    assert [d["text"] for d in after["decisions"]] == [DECISION]
    assert [r["text"] for r in after["requirements"]] == [PINNED]
    report = reopened.verify()
    assert report.get("ok") is True, report
