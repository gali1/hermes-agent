"""Contract tests for ``agent.sssm.schema`` (spec §5.2, Appendix C).

Covers: the version constant, the closed vocabularies, canonical JSON,
payload hashing (stable across key order), lossless ``TaskState`` round-trip
through every field group, and the future-schema rejection path.
"""

from __future__ import annotations

import hashlib
import json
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


def _rich_state():
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t-abc123",
        version=7,
        project="hermes-agent",
        created_at="2026-12-01T10:00:00Z",
        updated_at="2026-12-02T10:00:00Z",
        objective_original="Implement SSSM without touching run_agent.py",
        objective_current="Implement SSSM behind a kill switch",
        objective_change_reason="user narrowed the scope",
        requirements=[
            schema.Requirement(id="r1", kind="user_requirement", text="keep the API stable"),
            schema.Requirement(id="r2", kind="constraint", text="do not edit agent/memory/*"),
            schema.Requirement(id="r3", kind="preference", text="prefer small diffs"),
            schema.Requirement(id="r4", kind="preservation", text="never delete state"),
        ],
        claims=[
            schema.Claim(
                id="c1",
                claim_type="fact",
                text="pytest baseline is green",
                confidence=0.9,
                status="confirmed",
                evidence_ids=["e1"],
            ),
            schema.Claim(id="c2", claim_type="assumption", text="CAS is enough"),
            schema.Claim(id="c3", claim_type="hypothesis", text="recaps shrink tokens"),
            schema.Claim(id="c4", claim_type="question", text="does the gateway restart?"),
            schema.Claim(id="c5", claim_type="conflict", text="two contradictory measurements"),
        ],
        evidence=[
            schema.EvidenceRef(
                id="e1",
                kind="session_message",
                locator="session:s-1#42",
                session_id="s-1",
                message_row_id=42,
                sha256="a" * 64,
            ),
            schema.EvidenceRef(id="e2", kind="file", locator="file:docs/x.md", path="docs/x.md"),
        ],
        artifacts=[
            schema.ArtifactRef(id="a1", kind="repo_change", locator="commit:deadbeef"),
            schema.ArtifactRef(id="a2", kind="test_run", locator="pytest:tests/agent", size_bytes=12),
        ],
        decisions=[
            schema.Decision(
                id="d1",
                text="decorate the ContextEngine",
                rationale="the host already calls the seams",
                alternatives_rejected=["new agent loop"],
                evidence_ids=["e1"],
            )
        ],
        actions=[
            schema.ActionRecord(
                id="act1",
                intent="run the baseline suite",
                tool_name="terminal",
                args_digest="abc123",
                status="observed_success",
                exit_code=0,
                output_evidence_id="e1",
                observed_version=6,
            ),
            schema.ActionRecord(id="act2", intent="start the gateway", status="intended"),
        ],
        progress="tests written",
        phase="verify",
        next_action="run pytest",
        dependencies=[schema.Dependency(id="dep1", text="venv has pytest")],
        risks=[schema.Risk(id="rk1", text="sqlite lock contention", severity="high")],
        checkpoint=schema.Checkpoint(version=6, created_at="2026-12-02T09:00:00Z", reason="pre-change"),
        confidence=0.7,
        open_questions=["does the host call on_session_start?"],
        conflicts=[
            schema.Conflict(id="cf1", claim_a_id="c1", claim_b_id="c5", description="measurement clash")
        ],
        metadata={"source": "test"},
    )


# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
def test_version_and_vocabularies():
    schema = _mod("agent.sssm.schema")
    assert schema.STATE_FORMAT_VERSION == 1
    assert tuple(schema.CLAIM_TYPES) == (
        "fact",
        "assumption",
        "hypothesis",
        "question",
        "conflict",
    )
    assert tuple(schema.ACTION_STATUS) == (
        "intended",
        "observed_success",
        "observed_failure",
        "unknown",
        "cancelled",
        "skipped",
    )
    assert set(schema.EVIDENCE_KINDS) == {
        "session_message",
        "tool_output",
        "file",
        "test_run",
        "document",
        "url",
        "approval",
        "repo_change",
    }


def test_entity_defaults_are_conservative():
    schema = _mod("agent.sssm.schema")
    claim = schema.Claim(id="c", claim_type="assumption", text="t")
    assert claim.status == "open"
    assert claim.confidence == 0.5
    assert claim.pinned is False
    action = schema.ActionRecord(id="a", intent="i")
    assert action.status == "intended"  # intent is never recorded as done
    assert action.observed_version is None
    req = schema.Requirement(id="r", kind="constraint", text="t")
    assert req.pinned is True and req.exact is True and req.status == "active"
    ref = schema.EvidenceRef(id="e", kind="file", locator="file:x")
    assert ref.missing is False and ref.source_quality == 0.5


# --------------------------------------------------------------------------- #
# canonical JSON + hashing
# --------------------------------------------------------------------------- #
def test_canonical_json_is_key_order_independent():
    schema = _mod("agent.sssm.schema")
    a = schema.canonical_json({"b": 1, "a": 2, "c": {"z": 1, "y": 2}})
    b = schema.canonical_json({"c": {"y": 2, "z": 1}, "a": 2, "b": 1})
    assert a == b
    assert a == '{"a":2,"b":1,"c":{"y":2,"z":1}}'
    assert json.loads(a) == {"a": 2, "b": 1, "c": {"y": 2, "z": 1}}


def test_payload_hash_is_sha256_of_canonical_json():
    schema = _mod("agent.sssm.schema")
    payload = {"b": [1, 2], "a": "x"}
    digest = schema.payload_hash(payload)
    assert digest == hashlib.sha256(schema.canonical_json(payload).encode("utf-8")).hexdigest()
    assert len(digest) == 64
    assert schema.payload_hash({"a": "x", "b": [1, 2]}) == digest


def test_state_hash_is_stable_and_layout_independent():
    schema = _mod("agent.sssm.schema")
    state = _rich_state()
    assert state.hash() == state.hash()
    again = schema.TaskState.from_payload(state.to_payload())
    assert again.hash() == state.hash()


# --------------------------------------------------------------------------- #
# round-trip
# --------------------------------------------------------------------------- #
def test_task_state_round_trip_is_lossless():
    schema = _mod("agent.sssm.schema")
    state = _rich_state()
    payload = state.to_payload()
    assert payload["schema_version"] == schema.STATE_FORMAT_VERSION
    assert payload["task_id"] == "t-abc123"
    assert payload["version"] == 7
    # every field group is present in the payload (an empty field is a bug, not a default)
    for key in (
        "objective_original",
        "objective_current",
        "objective_change_reason",
        "requirements",
        "claims",
        "evidence",
        "artifacts",
        "decisions",
        "actions",
        "progress",
        "phase",
        "next_action",
        "dependencies",
        "risks",
        "checkpoint",
        "confidence",
        "open_questions",
        "conflicts",
        "metadata",
    ):
        assert key in payload, f"payload lost field group {key!r}"

    restored = schema.TaskState.from_payload(json.loads(json.dumps(payload)))
    assert restored.to_payload() == payload
    assert restored.objective_original == state.objective_original
    assert restored.version == state.version
    assert [r.id for r in restored.requirements] == ["r1", "r2", "r3", "r4"]
    assert [c.id for c in restored.claims] == ["c1", "c2", "c3", "c4", "c5"]
    assert restored.claims[0].evidence_ids == ["e1"]
    assert restored.actions[0].status == "observed_success"
    assert restored.decisions[0].alternatives_rejected == ["new agent loop"]
    assert restored.conflicts[0].claim_b_id == "c5"
    assert restored.checkpoint is not None and restored.checkpoint.version == 6


def test_objective_current_defaults_to_original_on_load():
    schema = _mod("agent.sssm.schema")
    state = schema.TaskState.from_payload(
        {"task_id": "t", "version": 1, "objective_original": "do it"}
    )
    assert state.objective_original == "do it"
    assert state.objective_current == "do it"


def test_future_schema_version_is_rejected():
    schema = _mod("agent.sssm.schema")
    try:
        schema.TaskState.from_payload(
            {"task_id": "t", "version": 1, "schema_version": schema.STATE_FORMAT_VERSION + 1}
        )
    except ValueError:
        pass
    else:  # pragma: no cover - the contract is rejection
        raise AssertionError("a future schema_version must raise ValueError")


def test_projections_filter_correctly():
    schema = _mod("agent.sssm.schema")
    state = _rich_state()
    assert [r.id for r in state.pinned_requirements()] == ["r1", "r2", "r3", "r4"]
    assert [c.id for c in state.facts()] == ["c1"]
    state.requirements[1].pinned = False
    assert "r2" not in [r.id for r in state.pinned_requirements()]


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

