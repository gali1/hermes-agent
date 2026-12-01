"""Completion states, stop rules and injection stop on Completed (16.9)."""

from __future__ import annotations

from pathlib import Path

from agent.adaptive_skills import completion, controller
from agent.adaptive_skills.completion import CompletionSignal, TaskState
from agent.adaptive_skills.store import AdaptiveStore

from .conftest import write_config, write_skill
from .test_controller import _cfg


def test_completed_requires_deliverables_and_verification():
    verdict = completion.evaluate(CompletionSignal(deliverables_total=2, deliverables_done=2,
                                                   consequential=True, verified=False))
    assert verdict.state is TaskState.IN_PROGRESS
    assert verdict.stop is False
    assert "verif" in verdict.reason.lower()

    done = completion.evaluate(CompletionSignal(deliverables_total=2, deliverables_done=2,
                                                consequential=True, verified=True))
    assert done.state is TaskState.COMPLETED and done.stop is True
    assert completion.should_stop(done.state) is True


def test_blocked_names_its_blocker_and_is_reported():
    verdict = completion.evaluate(CompletionSignal(deliverables_total=3, deliverables_done=1,
                                                   blocker="no network route to the host"))
    assert verdict.state is TaskState.BLOCKED
    assert verdict.stop is True and verdict.blockers == ["no network route to the host"]
    assert "no network route" in completion.report(verdict)


def test_failed_follows_bounded_attempt_budget():
    verdict = completion.evaluate(CompletionSignal(deliverables_total=2, deliverables_done=1,
                                                   attempts=3, max_retries=2))
    assert verdict.state is TaskState.FAILED and verdict.stop is True
    assert completion.should_stop(verdict.state) is True


def test_cancelled_stops_everything():
    verdict = completion.evaluate(CompletionSignal(cancelled=True, deliverables_total=5))
    assert verdict.state is TaskState.CANCELLED and verdict.stop is True


def test_unfinished_items_are_never_silently_abandoned():
    verdict = completion.evaluate(CompletionSignal(deliverables_total=3, deliverables_done=1))
    assert verdict.state is TaskState.IN_PROGRESS
    assert "unfinished" in completion.report(verdict).lower()


def test_goal_and_todo_patches_are_additive():
    verdict = completion.evaluate(CompletionSignal(deliverables_total=1, deliverables_done=1,
                                                   consequential=True, verified=True))
    patch = completion.goal_patch(verdict, attempts=1, verified=True)
    assert patch["task_state"] == "completed" and patch["task_verified"] is True
    todo = completion.todo_metadata_patch(verdict)
    assert todo["stopped"] is True and todo["task_state"] == "completed"


def test_completed_session_stops_injections(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    store = AdaptiveStore(Path(adaptive_home) / "skills" / ".adaptive.db")
    try:
        store.set_override("plex-ops", "pin")
        session = controller.AdaptiveSession("complete-me", cfg=_cfg(mode="auto", shadow_tasks=0),
                                             store=store)
        first = session.begin_turn("plex esxi datastore vm operations")
        assert first.injected_names == ["plex-ops"]

        session.complete()
        after = session.begin_turn("plex esxi datastore vm operations")
        assert after.injection_text == ""
        assert after.plan.stopped is True
        assert "completed" in after.plan.decision("plex-ops").reason.lower()
        assert completion.injects_allowed(TaskState.COMPLETED) is False
    finally:
        store.close()
