"""D-17: the delegation slice -- bounded briefing in, observed result out.

``clone_for_agent`` used to hand the child the parent's live state and sink, so
delegation widened scope implicitly and the child's work was never validated.
These tests pin the replacement: ``build_child_bundle`` emits exactly the six
contracted blocks and refuses to widen scope; ``apply_child_result`` records
only observed outcomes and refuses to let a child rewrite constraints or the
objective.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_EXPECTED_KEYS = {
    "schema_version",
    "kind",
    "parent_task_id",
    "parent_state_version",
    "parent_payload_hash",
    "created_at",
    "scope",
    "objective",
    "completed",
    "must_not_change",
    "evidence",
    "open_assumptions",
    "next_action",
    "next_action_source",
    "limits",
}


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


def _handoff():
    return _mod("agent.sssm.handoff")


def _parent(*, metadata=None, next_action="run the sssm suite"):
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="a1b2c3d4e5f6",
        version=4,
        objective_original="Ship SSSM remediation",
        objective_current="Ship SSSM remediation without touching run_agent.py",
        next_action=next_action,
        metadata=metadata or {},
        requirements=[
            schema.Requirement(id="r1", kind="constraint", text="never touch run_agent.py"),
            schema.Requirement(id="r2", kind="preference", text="small diffs", pinned=False),
        ],
        claims=[
            schema.Claim(
                id="a1",
                claim_type="assumption",
                text="the store is safe to reopen",
                confidence=0.6,
                evidence_ids=["e2"],
            ),
            schema.Claim(id="a2", claim_type="assumption", text="refuted idea", status="refuted"),
            schema.Claim(id="f1", claim_type="fact", text="a fact the child does not need"),
        ],
        evidence=[
            schema.EvidenceRef(id="e1", kind="test_run", locator="pytest:tests/agent/test_x.py"),
            schema.EvidenceRef(id="e2", kind="file", locator="file:agent/sssm/store.py"),
            schema.EvidenceRef(id="e3", kind="file", locator="file:docs/unrelated.md"),
        ],
        decisions=[
            schema.Decision(id="d1", text="use per-task identity", rationale="D-8"),
        ],
        actions=[
            schema.ActionRecord(
                id="act1",
                intent="ran the baseline suite",
                tool_name="pytest",
                status="observed_success",
                output_evidence_id="e1",
            ),
            schema.ActionRecord(id="act2", intent="tried a shortcut", status="observed_failure", error="boom"),
            schema.ActionRecord(id="act3", intent="will do this later", status="intended"),
        ],
    )


def _result(**overrides):
    payload = {
        "child_id": "kid-1",
        "parent_task_id": "a1b2c3d4e5f6",
        "parent_state_version": 4,
        "status": "observed_success",
        "summary": "wrote six tests, all pass",
        "next_action": "run the whole sssm suite",
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# build_child_bundle
# ---------------------------------------------------------------------------


def test_bundle_is_exactly_the_contracted_slice():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    assert set(bundle) == _EXPECTED_KEYS
    # nothing from the parent's bookkeeping leaks in
    for absent in ("decisions", "questions", "fact", "failed", "pending", "requirements"):
        assert absent not in bundle


def test_bundle_carries_constraints_verbatim_and_drops_preferences():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    assert [item["id"] for item in bundle["must_not_change"]] == ["r1"]
    assert bundle["must_not_change"][0]["text"] == "never touch run_agent.py"


def test_bundle_completed_is_only_what_the_parent_observed():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    assert [item["id"] for item in bundle["completed"]] == ["act1"]
    assert bundle["completed"][0]["output_evidence_id"] == "e1"


def test_bundle_assumptions_exclude_refuted_ones():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    assert [item["id"] for item in bundle["open_assumptions"]] == ["a1"]
    assert bundle["open_assumptions"][0]["confidence"] == 0.6


def test_bundle_evidence_is_the_slice_not_the_whole_index():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    # e1 is the completed action's output, e2 backs the open assumption, e3 is unrelated
    assert [item["id"] for item in bundle["evidence"]] == ["e1", "e2"]


def test_bundle_objective_and_next_action_are_scoped():
    bundle = _handoff().build_child_bundle(
        _parent(), scope={"text": "add identity tests", "next_action": "write the first test"}
    )
    assert bundle["objective"] == {
        "original": "Ship SSSM remediation",
        "inherited": "Ship SSSM remediation without touching run_agent.py",
        "delegated": "add identity tests",
    }
    assert bundle["next_action"] == "write the first test"
    assert bundle["next_action_source"] == "scope"
    assert bundle["parent_task_id"] == "a1b2c3d4e5f6"
    assert bundle["parent_state_version"] == 4


def test_inherited_next_action_is_labelled_as_inherited():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    assert bundle["next_action"] == "run the sssm suite"
    assert bundle["next_action_source"] == "parent"


def test_bundle_is_json_serialisable_and_carries_no_instructions():
    bundle = _handoff().build_child_bundle(_parent(), scope="add identity tests")
    encoded = json.dumps(bundle, sort_keys=True)
    assert encoded
    assert "instruction" not in encoded.lower()


def test_scope_paths_outside_the_parents_declared_scope_are_refused():
    parent = _parent(metadata={"scope": {"paths": ["agent/sssm"]}})
    handoff = _handoff()

    inside = handoff.build_child_bundle(
        parent, scope={"text": "touch the manager", "paths": ["agent/sssm/manager.py"]}
    )
    assert inside["scope"]["paths"] == ["agent/sssm/manager.py"]

    try:
        handoff.build_child_bundle(parent, scope={"text": "escape", "paths": ["run_agent.py"]})
    except ValueError as exc:
        assert str(exc) == "handoff_scope_widens_parent"
    else:  # pragma: no cover - the refusal is the point
        raise AssertionError("a scope outside the parent's paths must be refused")


def test_a_denied_path_cannot_be_delegated():
    parent = _parent(metadata={"scope": {"paths": ["agent/sssm"], "deny": ["agent/sssm/engine.py"]}})
    handoff = _handoff()
    try:
        handoff.build_child_bundle(
            parent, scope={"text": "edit the engine", "paths": ["agent/sssm/engine.py"]}
        )
    except ValueError as exc:
        assert str(exc) == "handoff_scope_denied"
    else:  # pragma: no cover
        raise AssertionError("a denied path must never be delegated")


def test_an_empty_scope_is_refused():
    handoff = _handoff()
    for empty in ("", {}, None, {"text": "   ", "paths": []}):
        try:
            handoff.build_child_bundle(_parent(), scope=empty)
        except ValueError as exc:
            assert str(exc) in ("handoff_scope_required", "handoff_scope_invalid")
        else:  # pragma: no cover
            raise AssertionError(f"empty scope {empty!r} must be refused")


# ---------------------------------------------------------------------------
# apply_child_result
# ---------------------------------------------------------------------------


def test_child_result_is_recorded_as_observed_without_mutating_the_parent():
    handoff = _handoff()
    parent = _parent()
    before_version = parent.version
    before_actions = len(parent.actions)

    updated = handoff.apply_child_result(
        parent,
        _result(
            actions=[{"intent": "ran new tests", "tool_name": "pytest", "exit_code": 0, "evidence_id": "e1"}],
            evidence=[{"id": "e1", "kind": "test_run", "locator": "pytest:tests/agent/test_new.py"}],
            assumptions=[{"text": "python 3.14 is the only interpreter", "confidence": 0.6}],
        ),
    )

    assert parent.version == before_version
    assert len(parent.actions) == before_actions
    assert updated.version == before_version + 1
    assert updated.task_id == parent.task_id

    child_action = updated.actions[-1]
    assert child_action.status == "observed_success"
    assert child_action.observed_version == updated.version
    assert child_action.output_evidence_id == "kid-1:e1"

    assert "kid-1:e1" in [ref.id for ref in updated.evidence]
    assumption = updated.claims[-1]
    assert assumption.claim_type == "assumption"
    assert assumption.status == "open"
    assert updated.next_action == "run the whole sssm suite"
    assert updated.metadata["last_child_result"]["child_id"] == "kid-1"


def test_a_failed_child_result_does_not_move_the_next_action():
    handoff = _handoff()
    parent = _parent()
    updated = handoff.apply_child_result(
        parent,
        _result(
            status="observed_failure",
            next_action="this must not be adopted",
            summary="",
            actions=[{"intent": "delegated test run", "exit_code": 1, "error": "2 failed"}],
        ),
    )
    assert updated.next_action == parent.next_action
    assert updated.actions[-1].status == "observed_failure"
    assert updated.actions[-1].exit_code == 1


def test_child_result_cannot_change_constraints():
    handoff = _handoff()
    parent = _parent()
    bundle = handoff.build_child_bundle(parent, scope="add identity tests")
    # exactly what it received is fine ...
    handoff.apply_child_result(parent, _result(must_not_change=bundle["must_not_change"]))
    # ... a narrowed or rewritten list is not
    for attempt in (
        {"must_not_change": []},
        {"must_not_change": [{"id": "r1", "kind": "constraint", "text": "touch whatever you like"}]},
        {"constraints": [{"id": "r9", "text": "new rule"}]},
    ):
        try:
            handoff.apply_child_result(parent, _result(**attempt))
        except ValueError as exc:
            assert str(exc) == "child_result_changes_constraints"
        else:  # pragma: no cover
            raise AssertionError(f"{attempt} must be refused")


def test_child_result_cannot_rewrite_the_objective():
    handoff = _handoff()
    try:
        handoff.apply_child_result(
            _parent(), _result(objective={"current": "something the child prefers"})
        )
    except ValueError as exc:
        assert str(exc) == "child_result_changes_objective"
    else:  # pragma: no cover
        raise AssertionError("a child must not change the objective")


def test_intent_is_never_recorded_as_success():
    handoff = _handoff()
    for bundle in (_result(status="intended"), _result(actions=[{"intent": "x", "status": "intended"}])):
        try:
            handoff.apply_child_result(_parent(), bundle)
        except ValueError as exc:
            assert str(exc) == "child_result_intent_is_not_observed"
        else:  # pragma: no cover
            raise AssertionError("status=intended must be refused")


def test_child_result_must_belong_to_this_parent_and_this_past():
    handoff = _handoff()
    for bundle, code in (
        (_result(parent_task_id="ffffffffffff"), "child_result_wrong_parent"),
        (_result(parent_state_version=99), "child_result_from_future"),
        (_result(child_id=""), "child_result_missing_child_id"),
        (_result(status="probably_fine"), "child_result_invalid_status:probably_fine"),
    ):
        try:
            handoff.apply_child_result(_parent(), bundle)
        except ValueError as exc:
            assert str(exc) == code, (exc, code)
        else:  # pragma: no cover
            raise AssertionError(f"{code} must be refused")


def test_applied_state_round_trips_through_the_schema():
    handoff = _handoff()
    schema = _mod("agent.sssm.schema")
    updated = handoff.apply_child_result(_parent(), _result())
    rebuilt = schema.TaskState.from_payload(updated.to_payload())

    assert rebuilt.task_id == updated.task_id
    assert rebuilt.version == updated.version
    assert [action.id for action in rebuilt.actions] == [action.id for action in updated.actions]
    assert rebuilt.hash() == updated.hash()
