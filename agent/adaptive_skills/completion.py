"""Completion discipline (Phase 16.9) — helpers for goals, todos and stop gates.

This module does **not** add a second monitor.  It provides the explicit task
states the directive asks for (Completed / Blocked / Failed / Cancelled) and the
stop rules, as small pure helpers that ``hermes_cli/goals.py``, ``tools/todo_tool.py``
and ``agent/turn_stop_gates.py`` can call.  Existing behaviour is unchanged while
the new fields are absent.

Rules encoded here:

* Completed requires every deliverable done and, for consequential work, a
  verified result.  Never claim completion without verification.
* Failed follows a bounded attempt budget (``skills.adaptive.max_retries``).
* Blocked must name its blocker; Blocked and Failed are reported, never silently
  abandoned.
* Cancelled comes from the user (``/stop``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)


class TaskState(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({TaskState.COMPLETED, TaskState.BLOCKED,
                             TaskState.FAILED, TaskState.CANCELLED})


@dataclass(frozen=True)
class CompletionSignal:
    """Inputs the runtime has at a stop boundary."""

    deliverables_total: int = 0
    deliverables_done: int = 0
    consequential: bool = False
    verified: bool = False
    attempts: int = 0
    max_retries: int = 2
    blocker: str = ""
    cancelled: bool = False
    failed: bool = False
    unfinished: Sequence[str] = ()


@dataclass
class CompletionVerdict:
    state: TaskState
    stop: bool
    reason: str
    report: str = ""
    blockers: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"state": self.state.value, "stop": self.stop, "reason": self.reason,
                "report": self.report, "blockers": list(self.blockers)}


def evaluate(signal: CompletionSignal) -> CompletionVerdict:
    """Decide the task state and whether the turn loop must stop."""
    if signal.cancelled:
        return CompletionVerdict(TaskState.CANCELLED, True, "user cancelled (/stop)")

    unfinished = [str(item) for item in (signal.unfinished or ()) if str(item).strip()]
    open_count = max(0, int(signal.deliverables_total) - int(signal.deliverables_done))
    if open_count > 0 and not unfinished:
        unfinished = [f"deliverable {index + 1}" for index in range(open_count)]

    if signal.blocker:
        return CompletionVerdict(
            TaskState.BLOCKED, True, f"blocked: {signal.blocker}",
            report=f"Blocked: {signal.blocker}", blockers=[signal.blocker],
        )
    if signal.failed or (signal.attempts > int(signal.max_retries) and unfinished):
        return CompletionVerdict(
            TaskState.FAILED, True,
            f"failed after {signal.attempts} attempts (budget {signal.max_retries})",
            report="Failed: attempt budget exhausted; unfinished: " + ", ".join(unfinished or ["-"]),
        )
    if unfinished:
        return CompletionVerdict(
            TaskState.IN_PROGRESS, False,
            f"{len(unfinished)} deliverable(s) still open: " + ", ".join(unfinished),
            report="In progress; unfinished: " + ", ".join(unfinished),
        )
    if signal.consequential and not signal.verified:
        return CompletionVerdict(
            TaskState.IN_PROGRESS, False,
            "consequential work is not verified yet; completion cannot be claimed",
            report="In progress; verification required before completion.",
        )
    return CompletionVerdict(TaskState.COMPLETED, True, "all deliverables done and verified")


def should_stop(state: TaskState, *, verified: bool = False, consequential: bool = False) -> bool:
    """Turn stop gates must not continue a verified-complete task (16.9)."""
    if state is TaskState.COMPLETED:
        return True
    if state in (TaskState.BLOCKED, TaskState.FAILED, TaskState.CANCELLED):
        return True
    return False


def injects_allowed(state: TaskState) -> bool:
    """Completed (and cancelled) tasks stop injections and structured aids."""
    return state not in TERMINAL_STATES


# ---------------------------------------------------------------------------
# Additive record patches: goals and the todo tool read these when present.
# ---------------------------------------------------------------------------


def goal_patch(verdict: CompletionVerdict, *, attempts: int = 0, verified: bool = False) -> Dict[str, Any]:
    """Fields to add to a goal record.  Absent means "old behaviour"."""
    patch: Dict[str, Any] = {
        "task_state": verdict.state.value,
        "task_state_reason": verdict.reason[:500],
        "task_verified": bool(verified),
        "task_attempts": int(attempts),
    }
    if verdict.blockers:
        patch["task_blockers"] = list(verdict.blockers)[:8]
    return patch


def todo_metadata_patch(verdict: CompletionVerdict) -> Dict[str, Any]:
    """Metadata for the todo list itself (not for individual items)."""
    return {
        "task_state": verdict.state.value,
        "task_state_reason": verdict.reason[:500],
        "stopped": bool(verdict.stop),
    }


def report(verdict: CompletionVerdict) -> str:
    """One-line status a caller can surface; never empty for a terminal state."""
    if verdict.state is TaskState.COMPLETED:
        return "Completed: all deliverables done and verified."
    return verdict.report or f"{verdict.state.value}: {verdict.reason}"


__all__ = [
    "TaskState", "TERMINAL_STATES", "CompletionSignal", "CompletionVerdict",
    "evaluate", "should_stop", "injects_allowed", "goal_patch",
    "todo_metadata_patch", "report",
]
