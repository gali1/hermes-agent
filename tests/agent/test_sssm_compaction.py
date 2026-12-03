"""Contract tests for ``agent.sssm.compaction`` (spec §5.6, §11.3).

The negative cases are the point:

* a recap missing one of the six sections is rejected,
* a recap that drops a pinned constraint / decision / next action is rejected,
* a fact without evidence is rejected,
* an over-budget recap is rejected,
* the rendered state block keeps the objective and pinned constraints verbatim
  and is fenced as data.
"""

from __future__ import annotations

import re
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


PINNED_TEXT = "do not touch run_agent.py under any circumstances"
DECISION_TEXT = "decorate the ContextEngine instead of adding a loop"
DECISION_WHY = "the host already calls select_context and should_compress"
NEXT_ACTION = "run pytest tests/agent/test_sssm_compaction.py"


def _state():
    schema = _mod("agent.sssm.schema")
    return schema.TaskState(
        task_id="t-compact",
        version=12,
        objective_original="Implement SSSM as a ContextEngine decorator, preserving every existing behaviour",
        objective_current="Implement SSSM as a ContextEngine decorator, preserving every existing behaviour",
        phase="build",
        progress="compaction engine written",
        next_action=NEXT_ACTION,
        requirements=[
            schema.Requirement(id="r1", kind="constraint", text=PINNED_TEXT),
            schema.Requirement(id="r2", kind="preference", text="small diffs", pinned=False),
        ],
        claims=[
            schema.Claim(
                id="f1",
                claim_type="fact",
                text="the baseline suite passes on this branch",
                confidence=0.95,
                evidence_ids=["e1"],
            ),
            schema.Claim(
                id="f2",
                claim_type="fact",
                text="the store keeps a single writer thread",
                confidence=0.9,
                evidence_ids=["e2"],
            ),
        ],
        evidence=[
            schema.EvidenceRef(id="e1", kind="test_run", locator="pytest:tests/agent", sha256="b" * 64),
            schema.EvidenceRef(id="e2", kind="session_message", locator="session:s1#7"),
        ],
        decisions=[
            schema.Decision(
                id="d1",
                text=DECISION_TEXT,
                rationale=DECISION_WHY,
                alternatives_rejected=["write a second agent loop"],
                evidence_ids=["e1"],
            )
        ],
        actions=[
            schema.ActionRecord(
                id="a1",
                intent="import the new package",
                status="observed_failure",
                error="ModuleNotFoundError: agent.sssm.store",
                output_evidence_id="e2",
            ),
            schema.ActionRecord(
                id="a2", intent="run the baseline suite", status="observed_success", exit_code=0
            ),
            schema.ActionRecord(id="a3", intent="restart the gateway", status="intended"),
        ],
        open_questions=["does the gateway pick up the new engine without a restart?"],
        dependencies=[schema.Dependency(id="dep1", text="pytest available in the venv")],
        risks=[schema.Risk(id="rk1", text="sqlite lock contention", severity="medium")],
    )


def _engine():
    compaction = _mod("agent.sssm.compaction")
    config = _mod("agent.sssm.config")
    cfg = config.load_config(section={"enabled": True})
    return compaction.ContextCompactionEngine(cfg)


def _drop_section(recap: str, title: str) -> str:
    """Remove one ``N. TITLE`` block from a rendered recap."""
    lines = recap.splitlines()
    start = next(i for i, line in enumerate(lines) if title in line)
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if re.match(r"^\s*\d+\.\s+[A-Z]", lines[i]):
            end = i
            break
    return "\n".join(lines[:start] + lines[end:])


# --------------------------------------------------------------------------- #
# six-part recap
# --------------------------------------------------------------------------- #
def test_recap_has_all_six_sections_and_validates():
    compaction = _mod("agent.sssm.compaction")
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [{"role": "user", "content": "hi"}] * 4, budget_tokens=4000)
    assert isinstance(recap, str)
    assert recap.strip().startswith("<sssm_recap"), recap[:80]
    assert recap.strip().endswith("</sssm_recap>")

    sections = compaction.parse_recap(recap)
    assert tuple(sections) == tuple(compaction.RECAP_SECTIONS)
    for body in sections.values():
        assert body.strip(), "every section must carry a body"

    result = engine.validate(recap, state)
    assert result.ok is True, result.violations
    assert result.missing_sections == []

    for text in (PINNED_TEXT, DECISION_TEXT, DECISION_WHY, NEXT_ACTION):
        assert text in recap, f"recap dropped {text!r}"


def test_recap_missing_a_section_is_rejected():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    broken = _drop_section(recap, "DEAD ENDS")

    result = engine.validate(broken, state)
    assert result.ok is False
    assert "dead_ends" in result.missing_sections
    assert any(v.startswith("missing_section:dead_ends") for v in result.violations), result.violations


def test_recap_missing_the_remaining_plan_is_rejected():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    broken = _drop_section(recap, "REMAINING PLAN")

    result = engine.validate(broken, state)
    assert result.ok is False
    assert "remaining_plan" in result.missing_sections


def test_recap_missing_a_pinned_constraint_is_rejected():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    assert PINNED_TEXT in recap
    lossy = recap.replace(PINNED_TEXT, "(constraint deliberately omitted)")

    result = engine.validate(lossy, state)
    assert result.ok is False
    assert any("pinned" in v for v in result.violations), result.violations


def test_recap_missing_a_decision_rationale_is_rejected():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    lossy = recap.replace(DECISION_WHY, "(because reasons)")

    result = engine.validate(lossy, state)
    assert result.ok is False
    assert any("rationale" in v for v in result.violations), result.violations


def test_fact_without_evidence_is_rejected():
    schema = _mod("agent.sssm.schema")
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    state.claims.append(
        schema.Claim(id="f3", claim_type="fact", text="an unevidenced assertion")
    )
    result = engine.validate(recap, state)
    assert result.ok is False
    assert any(v.startswith("fact_without_evidence") for v in result.violations), result.violations


def test_over_budget_recap_is_rejected():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    result = engine.validate(recap, state, budget_chars=10)
    assert result.ok is False
    assert "recap_over_budget" in result.violations


def test_empty_recap_is_rejected():
    engine = _engine()
    result = engine.validate("   ", _state())
    assert result.ok is False
    assert "recap_not_text" in result.violations


# --------------------------------------------------------------------------- #
# state block
# --------------------------------------------------------------------------- #
def test_state_block_is_fenced_and_keeps_verbatim_text():
    engine = _engine()
    state = _state()
    block = engine.render_state_block(state, budget_chars=8000)

    assert block.strip().startswith("<sssm_state"), block[:80]
    assert "</sssm_state>" in block
    assert 'version="12"' in block
    assert state.objective_original in block, "the objective is never truncated"
    assert PINNED_TEXT in block, "pinned constraints are never truncated"
    assert NEXT_ACTION in block
    assert "DECISIONS:" in block and DECISION_WHY in block
    assert "FAILED ACTIONS:" in block and "ModuleNotFoundError" in block
    assert len(block) <= 8000


def test_state_block_shrinks_but_never_loses_a_constraint():
    engine = _engine()
    state = _state()
    # make the informative sections large
    state.claims[0].text = "the baseline suite passes on this branch " * 40
    block = engine.render_state_block(state, budget_chars=900)
    assert state.objective_original in block
    assert PINNED_TEXT in block
    assert NEXT_ACTION in block
    assert len(block) <= 900 or 'truncated="true"' in block


def test_compact_refuses_a_state_with_no_remaining_plan():
    """compact() must never return a recap that validate() then rejects."""
    compaction = _mod("agent.sssm.compaction")
    engine = _engine()
    state = _state()
    for field in ("next_action",):
        setattr(state, field, "")
    state.actions = [a for a in state.actions if a.status not in ("intended", "unknown")]
    state.open_questions = []
    state.dependencies = []
    state.claims = [c for c in state.claims if c.status != "open"]

    try:
        engine.compact(state, [], budget_tokens=4000)
    except compaction.CompactionError as exc:
        assert exc.code == "empty_remaining_plan"
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("compact() returned an unvalidatable recap instead of raising")


def test_compact_then_validate_is_consistent_when_a_plan_exists():
    engine = _engine()
    state = _state()
    recap = engine.compact(state, [], budget_tokens=4000)
    assert engine.validate(recap, state).ok is True


def test_plan_needed_flag_follows_pressure_and_force():
    engine = _engine()
    state = _state()
    calm = engine.plan(state, 100_000)
    assert calm.needed is False
    pressured = engine.plan(state, 2000, pressure=0.95)
    assert pressured.needed is True
    forced = engine.plan(state, 100_000, force=True)
    assert forced.needed is True


def test_estimate_tokens_is_chars_over_four():
    compaction = _mod("agent.sssm.compaction")
    assert compaction.estimate_tokens("") == 0
    assert compaction.estimate_tokens("a" * 8) == 2
    assert compaction.estimate_tokens("a" * 9) == 3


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

