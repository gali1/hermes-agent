"""Bridge between the context engine's live state and the versioned SSSM store.

The engine (agent/sssm/engine.py) keeps a small in-memory state document that is
injected into each request.  The store (agent/sssm/store.py) keeps the durable,
hash-chained history that the CLI, handoff and verification operate on.  Without
this module the two never meet: the engine would work but `hermes sssm status`
would always be empty, and every restart would lose the state.

Design rules:
  * the engine stays the source of truth for turn-level detail;
  * every completed turn is committed to SQLite as a new version;
  * on start-up the newest committed version is projected back into the engine;
  * any failure here is swallowed by the caller - SSSM must never break a turn.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

from agent.sssm.schema import (
    ActionRecord,
    Claim,
    Decision,
    Requirement,
    TaskState,
)

__all__ = [
    "engine_dict_to_task_state",
    "task_state_to_engine_dict",
    "EngineStateBridge",
]


def _rid(prefix: str, text: str) -> str:
    """Stable id so re-committing the same text does not mint new rows."""
    digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def engine_dict_to_task_state(
    payload: Mapping[str, Any],
    *,
    version: int = 0,
    prior: Any = None,
) -> TaskState:
    """Project the engine's state document onto the schema's TaskState."""
    objective = str(payload.get("objective") or "")
    prior_original = str(getattr(prior, "objective_original", "") or "")
    task_id = str(payload.get("task_id") or getattr(prior, "task_id", "") or "")

    requirements: list[Requirement] = []
    seen: set[str] = set()
    for text in payload.get("constraints") or []:
        text = str(text).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        requirements.append(
            Requirement(
                id=_rid("req", text),
                kind="constraint",
                text=text,
                exact=True,
                pinned=True,
                status="open",
                introduced_version=version,
            )
        )

    claims: list[Claim] = []
    seen.clear()
    for claim_type, key in (("fact", "facts"), ("assumption", "assumptions"), ("question", "questions")):
        for text in payload.get(key) or []:
            text = str(text).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            claims.append(
                Claim(
                    id=_rid("clm", text),
                    claim_type=claim_type,
                    text=text,
                    confidence=0.9 if claim_type == "fact" else 0.5,
                    status="accepted" if claim_type == "fact" else "open",
                    pinned=False,
                    evidence_ids=[],
                    contradicts=[],
                    introduced_version=version,
                    updated_version=version,
                )
            )

    decisions: list[Decision] = []
    for item in payload.get("decisions") or []:
        text = str((item or {}).get("decision") or (item or {}).get("text") or "").strip()
        if not text:
            continue
        decisions.append(
            Decision(
                id=_rid("dec", text),
                text=text,
                rationale=str((item or {}).get("rationale") or ""),
                alternatives_rejected=list((item or {}).get("alternatives_rejected") or []),
                evidence_ids=list((item or {}).get("evidence_ids") or []),
                introduced_version=version,
            )
        )

    actions: list[ActionRecord] = []
    for item in payload.get("actions") or []:
        if not isinstance(item, Mapping) or not item.get("id"):
            continue
        actions.append(
            ActionRecord(
                id=str(item.get("id")),
                intent=str(item.get("intent") or item.get("tool_name") or ""),
                tool_name=str(item.get("tool_name") or ""),
                args_digest=str(item.get("args_digest") or ""),
                status=str(item.get("status") or "intended"),
                error=str(item.get("error") or ""),
                output_evidence_id=str(item.get("evidence_id") or ""),
                intended_version=version,
                started_at=str(item.get("started_at") or ""),
                ended_at=str(item.get("ended_at") or ""),
            )
        )

    open_questions = [str(q) for q in (payload.get("questions") or []) if str(q).strip()]
    metadata = {"mode": str(payload.get("mode") or "adaptive"), "source": "context_engine"}
    if prior is not None and isinstance(getattr(prior, "metadata", None), dict):
        metadata = {**prior.metadata, **metadata}

    return TaskState(
        task_id=task_id,
        version=version,
        project=str(getattr(prior, "project", "") or ""),
        created_at=str(getattr(prior, "created_at", "") or ""),
        updated_at="",
        objective_original=prior_original or objective,
        objective_current=objective,
        objective_change_reason="",
        requirements=requirements,
        claims=claims,
        evidence=list(getattr(prior, "evidence", []) or []),
        artifacts=list(getattr(prior, "artifacts", []) or []),
        decisions=decisions,
        actions=actions,
        progress=str(getattr(prior, "progress", "") or ""),
        phase=str(payload.get("phase") or ""),
        next_action=str(payload.get("next_action") or ""),
        dependencies=list(getattr(prior, "dependencies", []) or []),
        risks=list(getattr(prior, "risks", []) or []),
        checkpoint=getattr(prior, "checkpoint", None),
        confidence=float(getattr(prior, "confidence", 0.5) or 0.5),
        open_questions=open_questions,
        conflicts=list(getattr(prior, "conflicts", []) or []),
        metadata=metadata,
    )


def task_state_to_engine_dict(state: Any) -> dict[str, Any]:
    """Project a committed TaskState back into the engine's state document."""
    get = (lambda k, d=None: state.get(k, d)) if isinstance(state, Mapping) else (
        lambda k, d=None: getattr(state, k, d)
    )

    constraints = [
        str(getattr(r, "text", "") or "")
        for r in (get("requirements") or [])
        if getattr(r, "pinned", False) or getattr(r, "kind", "") == "constraint"
    ]
    facts = [
        str(getattr(c, "text", "") or "")
        for c in (get("claims") or [])
        if getattr(c, "claim_type", "") == "fact" and getattr(c, "status", "") in ("accepted", "verified")
    ]
    assumptions = [
        str(getattr(c, "text", "") or "")
        for c in (get("claims") or [])
        if getattr(c, "claim_type", "") == "assumption"
    ]
    questions = [str(q) for q in (get("open_questions") or [])]
    decisions = [
        {"decision": str(getattr(d, "text", "") or ""), "rationale": str(getattr(d, "rationale", "") or "")}
        for d in (get("decisions") or [])
    ]
    actions = [
        {
            "id": str(getattr(a, "id", "") or ""),
            "tool_name": str(getattr(a, "tool_name", "") or ""),
            "args_digest": str(getattr(a, "args_digest", "") or ""),
            "status": str(getattr(a, "status", "") or "intended"),
            "error": str(getattr(a, "error", "") or ""),
            "evidence_id": str(getattr(a, "output_evidence_id", "") or ""),
        }
        for a in (get("actions") or [])
    ]
    metadata = get("metadata") or {}

    return {
        "task_id": str(get("task_id") or ""),
        "version": int(get("version") or 0),
        "objective": str(get("objective_current") or get("objective_original") or ""),
        "constraints": [c for c in constraints if c],
        "questions": questions,
        "facts": [f for f in facts if f],
        "assumptions": [a for a in assumptions if a],
        "decisions": decisions,
        "actions": actions,
        "next_action": str(get("next_action") or ""),
        "phase": str(get("phase") or ""),
        "mode": str((metadata or {}).get("mode") or "adaptive"),
    }


class EngineStateBridge:
    """state_provider / state_sink pair backed by SemanticStateManager."""

    def __init__(self, manager: Any, *, session_id: str = "", task_id: str = "") -> None:
        self._manager = manager
        self._session_id = session_id
        self._task_id = task_id
        self._task: Any = None
        self._version = 0
        self.errors = 0
        self.last_error = ""

    # -- engine hooks ------------------------------------------------------
    def provider(self) -> dict[str, Any] | None:
        try:
            state = self._task or self._manager.current()
            if state is None and self._task_id:
                state = self._manager.load(self._task_id)
            if state is None:
                state = self._newest_task()
            if state is None:
                return None
            self._task = state
            self._version = int(getattr(state, "version", 0) or 0)
            return task_state_to_engine_dict(state)
        except Exception:
            self.errors += 1
            return None

    def _newest_task(self) -> Any:
        """Resume the newest task, preferring this engine's own session."""
        try:
            rows = self._manager.list_tasks(limit=10) or []
        except Exception:
            return None
        pick = None
        for row in rows:
            sid = row.get("origin_session_id") if isinstance(row, Mapping) else getattr(row, "origin_session_id", "")
            if self._session_id and sid == self._session_id:
                pick = row
                break
        if pick is None and rows:
            pick = rows[0]
        if pick is None:
            return None
        tid = pick.get("task_id") if isinstance(pick, Mapping) else getattr(pick, "task_id", "")
        return self._manager.load(tid) if tid else None

    def sink(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Commit one turn. Returns the store's identity so the engine can adopt it."""
        result: dict[str, Any] = {}
        try:
            objective = str(payload.get("objective") or "")
            if self._task is None:
                self._task = self._manager.load_or_create(
                    session_id=self._session_id,
                    objective=objective or "untitled task",
                    explicit_task_id=self._task_id or str(payload.get("task_id") or ""),
                )
                self._version = int(getattr(self._task, "version", 0) or 0)
            # The store's task id is authoritative: the engine derives its own id
            # from the session, and a mismatch would make every later commit look
            # like a conflict against a task that does not exist.
            committed_id = str(getattr(self._task, "task_id", "") or "")
            if committed_id and str(payload.get("task_id") or "") != committed_id:
                payload = {**payload, "task_id": committed_id}
            state = engine_dict_to_task_state(
                payload, version=self._version + 1, prior=self._task
            )
            outcome = self._manager.save(
                kind="turn",
                reason="context engine turn",
                state=state,
                expected_version=self._version,
            )
            committed = getattr(outcome, "committed", True)
            if committed:
                self._version = int(getattr(outcome, "version", self._version + 1) or self._version + 1)
                state.version = self._version
                self._task = state
            else:
                current = self._manager.current()
                if current is not None:
                    self._task = current
                    self._version = int(getattr(current, "version", self._version) or self._version)
            result = {
                "task_id": str(getattr(self._task, "task_id", "") or ""),
                "version": self._version,
                "committed": committed,
            }
        except Exception as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            result = {"error": self.last_error}
        return result
