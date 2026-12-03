"""Contract tests for ``agent.sssm.transition`` (spec §5.5).

Each validation code the spec names is exercised, plus the purity guarantee of
``apply``, the typed ``ValidationError.code``, and the "keep both" merge.
"""

from __future__ import annotations

import copy
import sys
import traceback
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


def _base_state(version: int = 3):
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t1",
        version=version,
        objective_original="Build the thing without touching run_agent.py",
        objective_current="Build the thing without touching run_agent.py",
        next_action="run the tests",
        requirements=[
            schema.Requirement(id="r-pin", kind="constraint", text="do not touch run_agent.py"),
            schema.Requirement(id="r-free", kind="preference", text="small diffs", pinned=False),
        ],
        claims=[
            schema.Claim(id="q1", claim_type="assumption", text="X is true"),
            schema.Claim(id="q2", claim_type="question", text="is the gateway up?"),
        ],
        evidence=[schema.EvidenceRef(id="e1", kind="file", locator="file:docs/x.md")],
        actions=[
            schema.ActionRecord(
                id="act1",
                intent="run the baseline",
                status="observed_success",
                exit_code=0,
                output_evidence_id="e1",
            ),
            schema.ActionRecord(id="act2", intent="start the gateway", status="intended"),
        ],
    )


def _t(kind: str, *, base_version: int = 3, version: int = 4, actor: str = "agent", **payload):
    transition = _mod("agent.sssm.transition")
    return transition.build_transition(
        kind=kind,
        payload=payload,
        base_version=base_version,
        version=version,
        task_id="t1",
        actor=actor,
    )


def _engine():
    transition = _mod("agent.sssm.transition")
    return transition.StateTransitionEngine()


# --------------------------------------------------------------------------- #
# happy path
# --------------------------------------------------------------------------- #
def test_valid_progress_transition_is_clean():
    engine = _engine()
    base = _base_state()
    codes = engine.validate(base, _t("progress", progress="tests written"))
    assert codes == []


def test_apply_is_pure_and_bumps_version():
    engine = _engine()
    base = _base_state()
    snapshot = copy.deepcopy(base)
    successor = engine.apply(base, _t("progress", progress="tests written"))
    assert successor is not base
    assert successor.version == 4
    assert successor.progress == "tests written"
    assert base.to_payload() == snapshot.to_payload(), "apply must not mutate its input"
    assert base.version == 3


# --------------------------------------------------------------------------- #
# validation codes
# --------------------------------------------------------------------------- #
def test_version_monotonic():
    engine = _engine()
    base = _base_state()
    assert "version_monotonic" in engine.validate(
        base, _t("progress", base_version=3, version=9, progress="p")
    )
    assert "version_monotonic" in engine.validate(
        base, _t("progress", base_version=2, version=3, progress="p")
    )


def test_objective_is_immutable():
    engine = _engine()
    base = _base_state()
    bad = engine.validate(
        base,
        _t(
            "objective_change",
            objective_original="a different mission",
            objective_current="a different mission",
        ),
    )
    assert "objective_immutable" in bad, bad
    good = engine.validate(base, _t("objective_change", objective_current="narrowed scope"))
    assert good == [], good
    assert (
        engine.apply(base, _t("objective_change", objective_current="narrowed scope")).objective_original
        == "Build the thing without touching run_agent.py"
    )


def test_fact_requires_evidence():
    schema = _mod("agent.sssm.schema")
    engine = _engine()
    base = _base_state()
    no_evidence = _t(
        "claim_add",
        claim=schema.Claim(id="f1", claim_type="fact", text="pytest is green"),
    )
    assert "fact_requires_evidence" in engine.validate(base, no_evidence)

    with_evidence = _t(
        "claim_add",
        claim=schema.Claim(
            id="f2", claim_type="fact", text="pytest is green", evidence_ids=["e1"]
        ),
    )
    # e1 exists in the base state's evidence, so the fact is admissible
    assert engine.validate(base, with_evidence) == []


def test_assumption_cannot_be_promoted_to_fact_without_new_evidence():
    engine = _engine()
    base = _base_state()
    codes = engine.validate(base, _t("claim_promote", claim_id="q1", to_type="fact"))
    assert "assumption_not_fact" in codes, codes
    assert "fact_requires_evidence" in codes, codes
    fresh = engine.validate(
        base, _t("claim_promote", claim_id="q1", to_type="fact", evidence_ids=["e1"])
    )
    assert fresh == [], fresh


def test_question_stays_open_without_answer_evidence():
    schema = _mod("agent.sssm.schema")
    engine = _engine()
    base = _base_state()
    closed = _t(
        "claim_add",
        claim=schema.Claim(
            id="q3", claim_type="question", text="did it run?", status="confirmed"
        ),
    )
    assert "question_stays_open" in engine.validate(base, closed)


def test_action_observe_needs_a_real_observation():
    engine = _engine()
    base = _base_state()
    bare = _t("action_observe", action_id="act2", status="intended")
    assert "action_needs_observation" in engine.validate(base, bare)
    no_output = _t("action_observe", action_id="act2", status="observed_success")
    assert "action_needs_observation" in engine.validate(base, no_output)
    observed = _t(
        "action_observe",
        action_id="act2",
        status="observed_failure",
        error="connection refused",
        next_action="retry after checking the port",
    )
    assert engine.validate(base, observed) == []


def test_action_cannot_downgrade_a_completed_status():
    schema = _mod("agent.sssm.schema")
    engine = _engine()
    base = _base_state()
    for status in ("cancelled", "unknown", "observed_success"):
        downgrade = _t(
            "action_intend",
            action=schema.ActionRecord(id="act3", intent="pretend", status=status),
        )
        codes = engine.validate(base, downgrade)
        assert codes, f"intent transition accepted status={status!r}"
        # spec code is no_status_downgrade; payload_invalid is the stricter sibling
        assert set(codes) <= {"no_status_downgrade", "payload_invalid"}, codes


def test_pinned_requirement_needs_user_or_handoff_to_retire():
    engine = _engine()
    base = _base_state()
    assert "pinned_never_removed" in engine.validate(
        base, _t("requirement_retire", requirement_id="r-pin", actor="agent")
    )
    assert engine.validate(
        base, _t("requirement_retire", requirement_id="r-pin", actor="user")
    ) == []
    assert engine.validate(
        base, _t("requirement_retire", requirement_id="r-free", actor="agent")
    ) == []


def test_conflict_open_needs_two_distinct_claims():
    engine = _engine()
    base = _base_state()
    assert "conflict_needs_two" in engine.validate(
        base, _t("conflict_open", claim_a_id="q1", claim_b_id="q1")
    )
    assert "conflict_needs_two" in engine.validate(
        base, _t("conflict_open", claim_a_id="q1", claim_b_id="")
    )
    assert engine.validate(base, _t("conflict_open", claim_a_id="q1", claim_b_id="q2")) == []


def test_execution_transition_requires_next_action():
    engine = _engine()
    base = _base_state()
    base.next_action = ""
    codes = engine.validate(
        base,
        _t(
            "action_observe",
            action_id="act2",
            status="observed_success",
            output_evidence_id="e1",
        ),
    )
    assert "next_action_explicit" in codes


# --------------------------------------------------------------------------- #
# errors + merge
# --------------------------------------------------------------------------- #
def test_apply_raises_typed_validation_error():
    transition = _mod("agent.sssm.transition")
    engine = _engine()
    base = _base_state()
    try:
        engine.apply(base, _t("progress", base_version=3, version=8, progress="p"))
    except transition.ValidationError as exc:
        assert exc.code == "version_monotonic"
        assert str(exc)
    else:  # pragma: no cover
        raise AssertionError("invalid transition must raise ValidationError")


def test_merge_unions_and_keeps_both_on_clash():
    schema = _mod("agent.sssm.schema")
    engine = _engine()
    local = _base_state(version=4)
    remote = _base_state(version=4)
    remote.claims = [
        schema.Claim(id="q1", claim_type="assumption", text="X is false"),  # same id, other text
        schema.Claim(id="q9", claim_type="assumption", text="only on remote"),
    ]
    merged, notes = engine.merge(local, remote)
    ids = {c.id for c in merged.claims}
    assert "q2" in ids and "q9" in ids
    assert len([c for c in merged.claims if c.text.startswith("X is")]) == 2, "both sides of a clash survive"
    assert merged.conflicts, "a same-id contradiction must open a Conflict row"
    assert isinstance(notes, list)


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

