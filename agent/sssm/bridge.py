"""Bridge between the context engine's live state and the versioned SSSM store.

The engine (agent/sssm/engine.py) keeps a small in-memory state document that is
injected into each request.  The store (agent/sssm/store.py) keeps the durable,
hash-chained history that the CLI, handoff and verification operate on.  Without
this module the two never meet: the engine would work but `hermes sssm status`
would always be empty, and every restart would lose the state.

Design rules:
  * the engine stays the source of truth for turn-level detail;
  * a tool boundary commits a transition (``action_start`` then ``action_observe``),
    and a turn without boundaries commits once (``per_turn`` granularity);
  * every candidate state passes ``StateTransitionEngine.validate`` *before*
    ``manager.save``: an invalid state is never persisted and the previous
    version stays authoritative;
  * every observed tool result gets a real ``EvidenceRef`` row, linked from the
    action that produced it;
  * on start-up the store is verified/recovered and the newest committed version
    is projected back into the engine; on shutdown the store is drained and closed;
  * any failure here is swallowed by the caller - SSSM must never break a turn.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Mapping

from agent.sssm.schema import (
    ActionRecord,
    Claim,
    Decision,
    EvidenceRef,
    Requirement,
    TaskState,
)
from agent.sssm.transition import (
    StateTransitionEngine,
    build_transition,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ACTION_BOUNDARIES",
    "EngineStateBridge",
    "engine_dict_to_task_state",
    "task_state_to_engine_dict",
]

#: Payload keys that mark an action boundary instead of a whole turn.
ACTION_BOUNDARIES: tuple[str, ...] = ("action_start", "action_observe")

#: Commits between retention passes.  ``per_action`` granularity writes two
#: versions per tool call, so a long session would otherwise grow forever.
#: Pruning is cheap (one DELETE) and never touches the head, the checkpoint or
#: quarantined rows, so it runs inline on the commit thread.
PRUNE_EVERY_COMMITS = 64


def _rid(prefix: str, text: str) -> str:
    """Stable id so re-committing the same text does not mint new rows."""
    digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _evidence_refs(payload: Mapping[str, Any]) -> list[EvidenceRef]:
    """EvidenceRef rows carried by the engine's action records (NEW-7)."""
    refs: list[EvidenceRef] = []
    seen: set[str] = set()
    for item in payload.get("actions") or []:
        if not isinstance(item, Mapping):
            continue
        raw = item.get("evidence")
        if not isinstance(raw, Mapping):
            continue
        ref_id = str(raw.get("id") or "").strip()
        locator = str(raw.get("locator") or "").strip()
        if not ref_id or not locator or ref_id in seen:
            continue
        seen.add(ref_id)
        refs.append(
            EvidenceRef(
                id=ref_id,
                kind=str(raw.get("kind") or "tool_output"),
                locator=locator,
                session_id=str(raw.get("session_id") or ""),
                message_row_id=raw.get("message_row_id")
                if isinstance(raw.get("message_row_id"), int)
                else None,
                tool_call_id=str(raw.get("tool_call_id") or ""),
                path=str(raw.get("path") or ""),
                sha256=str(raw.get("sha256") or ""),
                captured_at=str(raw.get("captured_at") or ""),
                source_quality=float(raw.get("source_quality") or 0.5),
                resolver_hint=str(raw.get("resolver_hint") or ""),
            )
        )
    return refs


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
                # NEW-5: "open" is not a REQUIREMENT_STATUS member, and every
                # renderer filters on status == "active" - so a pinned constraint
                # written with any other value silently disappears.
                status="active",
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

    evidence = list(getattr(prior, "evidence", []) or [])
    known_evidence = {str(getattr(ref, "id", "") or "") for ref in evidence}
    for ref in _evidence_refs(payload):
        if ref.id not in known_evidence:
            evidence.append(ref)
            known_evidence.add(ref.id)

    actions: list[ActionRecord] = []
    for item in payload.get("actions") or []:
        if not isinstance(item, Mapping) or not item.get("id"):
            continue
        raw_evidence = item.get("evidence") if isinstance(item.get("evidence"), Mapping) else {}
        evidence_id = str(item.get("evidence_id") or (raw_evidence or {}).get("id") or "")
        actions.append(
            ActionRecord(
                id=str(item.get("id")),
                intent=str(item.get("intent") or item.get("tool_name") or ""),
                tool_name=str(item.get("tool_name") or ""),
                args_digest=str(item.get("args_digest") or ""),
                status=str(item.get("status") or "intended"),
                error=str(item.get("error") or ""),
                output_evidence_id=evidence_id,
                intended_version=version,
                started_at=str(item.get("started_at") or ""),
                ended_at=str(item.get("ended_at") or ""),
            )
        )

    open_questions = [str(q) for q in (payload.get("questions") or []) if str(q).strip()]
    metadata: dict[str, Any] = {"mode": str(payload.get("mode") or "adaptive"), "source": "context_engine"}
    # The pending proposal + the message it refers to are what make a short reply resolvable
    # after compaction/restart. They ride in metadata because TaskState has no slot for them
    # and a schema change would invalidate every stored version.
    proposal = payload.get("pending_proposal")
    if isinstance(proposal, Mapping) and proposal:
        metadata["pending_proposal"] = dict(proposal)
    last_message = str(payload.get("last_assistant_message") or "")
    if last_message:
        metadata["last_assistant_message"] = last_message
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
        evidence=evidence,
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
        {
            # "text" is what SssmState.render prints; "decision" is what older
            # callers and the persisted payload use. Emit both so a restart does
            # not blank the decision text.
            "text": str(getattr(d, "text", "") or ""),
            "decision": str(getattr(d, "text", "") or ""),
            "rationale": str(getattr(d, "rationale", "") or ""),
        }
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
        "pending_proposal": (
            dict((metadata or {}).get("pending_proposal"))
            if isinstance((metadata or {}).get("pending_proposal"), Mapping)
            else {}
        ),
        "last_assistant_message": str((metadata or {}).get("last_assistant_message") or ""),
        "phase": str(get("phase") or ""),
        "mode": str((metadata or {}).get("mode") or "adaptive"),
    }


class EngineStateBridge:
    """state_provider / state_sink pair backed by SemanticStateManager."""

    def __init__(
        self,
        manager: Any,
        *,
        session_id: str = "",
        task_id: str = "",
        commit_granularity: str = "per_action",
    ) -> None:
        self._manager = manager
        self._session_id = session_id
        self._task_id = task_id
        self._task: Any = None
        self._version = 0
        self.commit_granularity = "per_turn" if str(commit_granularity) == "per_turn" else "per_action"
        self.errors = 0
        self.last_error = ""
        self.last_violations: list[str] = []
        self.store_status: dict[str, Any] = {"checked": False, "ok": None, "action": "not_checked"}
        self.closed = False
        # retention: bounded version history (see _maybe_prune)
        self._prune_every = PRUNE_EVERY_COMMITS
        self._commits = 0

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
        tid = self._candidate_task_id()
        if not tid:
            return None
        try:
            return self._manager.load(tid)
        except Exception:  # a corrupt chain raises here; recovery reports it
            logger.debug("sssm: newest task %r could not be loaded", tid, exc_info=True)
            return None

    def _candidate_task_id(self) -> str:
        """The task this bridge resumes, resolved without loading its state."""
        if self._task_id:
            return self._task_id
        if self._task is not None:
            return str(getattr(self._task, "task_id", "") or "")
        try:
            rows = self._manager.list_tasks(limit=10) or []
        except Exception:
            return ""
        if not rows:
            return ""
        for row in rows:
            sid = row.get("origin_session_id") if isinstance(row, Mapping) else getattr(row, "origin_session_id", "")
            if self._session_id and sid == self._session_id:
                return str(row.get("task_id") if isinstance(row, Mapping) else getattr(row, "task_id", ""))
        pick = rows[0]
        return str(pick.get("task_id") if isinstance(pick, Mapping) else getattr(pick, "task_id", ""))

    # -- session lifecycle (D-19) -----------------------------------------
    def open_session(self) -> dict[str, Any]:
        """Verify the chain and recover a broken task before the engine reads it.

        A corrupt store must be *reported*, not silently presented as an empty
        engine: the outcome is kept on ``store_status`` for ``get_status``.
        """
        status: dict[str, Any] = {
            "checked": True,
            "ok": None,
            "action": "unknown",
            "task_id": "",
            "notes": [],
            "error": "",
        }
        if self.closed and not self._reopen():
            status["action"] = "error"
            status["ok"] = False
            status["error"] = "store_could_not_be_reopened"
            self.store_status = status
            return status
        try:
            task_id = self._task_id or self._candidate_task_id()
            if not task_id:
                # Nothing has been created for this session yet: nothing to verify.
                status["action"] = "empty"
                status["ok"] = True
                self.store_status = status
                return status
            report = self._manager.recover(task_id)
            status["action"] = str(getattr(report, "action", "") or "unknown")
            status["task_id"] = str(getattr(report, "task_id", "") or task_id)
            status["notes"] = list(getattr(report, "notes", []) or [])
            status["ok"] = bool(getattr(report, "ok", status["action"] == "ok"))
            status["broken_at"] = getattr(report, "broken_at", None)
            payload = getattr(report, "state", None)
            if payload is not None:
                # Recovery returns the *payload* it committed; re-read it as a
                # TaskState so later commits can diff against a real object.
                recovered = None
                try:
                    recovered = self._manager.load(status["task_id"] or task_id)
                except Exception:
                    recovered = None
                if recovered is not None:
                    self._task = recovered
                    self._version = int(getattr(recovered, "version", 0) or 0)
            if not status["ok"]:
                logger.warning(
                    "sssm: store verification reported %r for task %r (%s)",
                    status["action"],
                    status["task_id"],
                    ",".join(str(n) for n in status["notes"]) or "no notes",
                )
        except Exception as exc:
            status["action"] = "error"
            status["ok"] = False
            status["error"] = f"{type(exc).__name__}: {exc}"
            self.errors += 1
            self.last_error = status["error"]
            logger.warning("sssm: store verification failed", exc_info=True)
        self.store_status = status
        return status

    def close_session(self) -> dict[str, Any]:
        """Drain and close the store; never raises out of session end."""
        status = {"closed": False, "error": ""}
        if self.closed:
            status["closed"] = True
            return status
        try:
            self._manager.close()
            status["closed"] = True
            self.closed = True
            self.store_status["closed"] = True
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
            self.errors += 1
            self.store_status["closed"] = False
            logger.warning("sssm: closing the store failed", exc_info=True)
        return status

    def open(self) -> None:
        """Re-open after a close (a restarted session reuses this bridge)."""
        self.closed = False
        self.store_status.clear()
        self.store_status.update({"checked": False, "ok": None, "action": "not_checked"})

    def _reopen(self) -> bool:
        """Replace the closed store with a fresh handle on the same database.

        A session boundary closes the store (D-19); the next session in the same
        process (/new, gateway session switch) must get a usable handle back or
        every later commit would be refused.
        """
        try:
            from agent.sssm.manager import SemanticStateManager
            from agent.sssm.store import SSSMStore

            store = getattr(self._manager, "store", None)
            db_path = str(getattr(store, "db_path", "") or "")
            if not db_path:
                return False
            fresh = SSSMStore(db_path)
            fresh.apply_schema()
            self._manager = SemanticStateManager(
                fresh,
                getattr(self._manager, "config", None),
                memory_store=getattr(self._manager, "memory_store", None),
                project=getattr(self._manager, "project", ""),
            )
            self.open()
            return True
        except Exception:
            self.errors += 1
            logger.warning("sssm: could not reopen the store", exc_info=True)
            return False

    # -- committing --------------------------------------------------------
    def sink(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Commit one boundary or one turn; returns the store's identity."""
        try:
            boundary = str(payload.get("boundary") or "").strip().lower()
            if boundary in ACTION_BOUNDARIES:
                result = self._commit_action(boundary, payload)
            else:
                result = self._commit_state(payload, kind="turn", reason="context engine turn")
            if isinstance(result, Mapping) and result.get("committed"):
                self._maybe_prune()
            return result
        except Exception as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {"error": self.last_error}

    def _maybe_prune(self) -> None:
        """Apply the configured retention policy to this task's history.

        Called from :meth:`sink` on successful commits.  The store deletes only
        versions older than ``current - keep_versions`` and always preserves the
        head, the checkpoint version and quarantined rows; a pruned history is
        legal and ``hermes sssm verify`` reports it as ``pruned_prefix``.
        """
        self._commits += 1
        every = max(1, int(self._prune_every or PRUNE_EVERY_COMMITS))
        if self._commits % every:
            return
        task_id = str(getattr(self._task, "task_id", "") or "")
        store = getattr(self._manager, "store", None)
        prune = getattr(store, "prune_versions", None)
        if not task_id or not callable(prune):
            return
        try:
            keep = int(self._manager._cfg("keep_versions", 200))  # type: ignore[attr-defined]
        except Exception:
            keep = 200
        try:
            removed = int(prune(task_id, keep=max(50, keep)) or 0)
            if removed:
                logger.debug("sssm: pruned %s version(s) from task %s", removed, task_id)
        except Exception:
            logger.warning("sssm: retention pass failed for %s", task_id, exc_info=True)

    def _ensure_task(self, payload: Mapping[str, Any]) -> Any:
        if self._task is not None and not hasattr(self._task, "version"):
            # never diff against a raw payload dict
            try:
                self._task = self._manager.load(str(self._task.get("task_id") or ""))
            except Exception:
                self._task = None
        if self._task is None:
            self._task = self._manager.load_or_create(
                session_id=self._session_id,
                objective=str(payload.get("objective") or "") or "untitled task",
                explicit_task_id=self._task_id or str(payload.get("task_id") or ""),
            )
            self._version = int(getattr(self._task, "version", 0) or 0)
        return self._task

    def _commit_state(self, payload: Mapping[str, Any], *, kind: str, reason: str,
                      _retry: bool = True) -> dict[str, Any]:
        task = self._ensure_task(payload)
        # The store's task id is authoritative: the engine derives its own id
        # from the session, and a mismatch would make every later commit look
        # like a conflict against a task that does not exist.
        committed_id = str(getattr(task, "task_id", "") or "")
        if committed_id and str(payload.get("task_id") or "") != committed_id:
            payload = {**payload, "task_id": committed_id}
        state = engine_dict_to_task_state(payload, version=self._version + 1, prior=task)
        result = self._save_candidate(
            state,
            kind=kind,
            reason=reason,
            transition=None,
        )
        if _retry and self._should_retry(result):
            return self._commit_state(payload, kind=kind, reason=reason, _retry=False)
        return result

    def _should_retry(self, result: Mapping[str, Any]) -> bool:
        """A refused CAS commit is retried once at the store's head version.

        Validation refusals carry ``error`` and are never retried. A version conflict happens
        when another writer advanced the task (a resumed session, a second surface); the
        bridge's cached head is then stale and every later commit conflicts forever unless it
        re-reads the authoritative row first.
        """
        if result.get("committed") or result.get("error"):
            return False
        return self._resync_task()

    def _resync_task(self) -> bool:
        task_id = str(getattr(self._task, "task_id", "") or "")
        if not task_id:
            return False
        try:
            fresh = self._manager.load(task_id)
        except Exception:  # a failed reload is reported, not raised
            self.errors += 1
            logger.warning("sssm: could not reload the task after a refused commit", exc_info=True)
            return False
        if fresh is None:
            return False
        self._task = fresh
        self._version = int(getattr(fresh, "version", 0) or 0)
        logger.debug("sssm: re-derived the commit at store version %s", self._version)
        return True

    def _commit_action(self, boundary: str, payload: Mapping[str, Any],
                       _retry: bool = True) -> dict[str, Any]:
        """One tool call: ``action_start`` at intent, ``action_observe`` at result."""
        task = self._ensure_task(payload)
        committed_id = str(getattr(task, "task_id", "") or "")
        if committed_id and str(payload.get("task_id") or "") != committed_id:
            payload = {**payload, "task_id": committed_id}

        raw_action = payload.get("action")
        action: Mapping[str, Any] = raw_action if isinstance(raw_action, Mapping) else {}
        candidate = engine_dict_to_task_state(payload, version=self._version + 1, prior=task)
        if not str(candidate.next_action or "").strip() and boundary == "action_observe":
            # execution transitions require an explicit next action; propose the
            # deterministic successor instead of leaving the field empty.
            candidate.next_action = _proposed_next_action(action)

        action_id = str(action.get("id") or "")
        evidence_id = str(action.get("evidence_id") or "")
        if not evidence_id and isinstance(action.get("evidence"), Mapping):
            evidence_id = str((action.get("evidence") or {}).get("id") or "")
        payload_body: dict[str, Any] = {
            "action_id": action_id,
            "tool_name": str(action.get("tool_name") or ""),
            "args_digest": str(action.get("args_digest") or ""),
            "status": str(action.get("status") or ""),
            "exit_code": action.get("exit_code"),
            "error": str(action.get("error") or ""),
            "evidence_id": evidence_id,
            "output_evidence_id": evidence_id,
            "next_action": str(candidate.next_action or ""),
            "action": {
                "id": action_id,
                "intent": str(action.get("intent") or action.get("tool_name") or ""),
                "tool_name": str(action.get("tool_name") or ""),
                "args_digest": str(action.get("args_digest") or ""),
                "status": "intended" if boundary == "action_start" else str(action.get("status") or ""),
                "error": str(action.get("error") or ""),
                "output_evidence_id": evidence_id,
            },
        }
        transition = build_transition(
            kind=boundary,
            payload=payload_body,
            task_id=committed_id,
            base_version=self._version,
            version=self._version + 1,
            actor="agent",
            reason=f"tool boundary: {action.get('tool_name') or action_id}",
        )
        result = self._save_candidate(
            candidate,
            kind=boundary,
            reason=f"tool boundary: {action.get('tool_name') or action_id}",
            transition=transition,
        )
        if _retry and self._should_retry(result):
            return self._commit_action(boundary, payload, _retry=False)
        return result

    def _save_candidate(
        self,
        state: TaskState,
        *,
        kind: str,
        reason: str,
        transition: Any,
    ) -> dict[str, Any]:
        """Validate, then commit. An invalid candidate is never persisted."""
        violations: list[str] = []
        if transition is not None:
            violations = StateTransitionEngine().validate(
                self._task, transition, candidate=state
            )
        else:
            violations = self._validate_document(state)
        if violations:
            self.errors += 1
            self.last_violations = list(violations)
            self.last_error = "validation_refused: " + ",".join(violations)
            logger.warning(
                "sssm: refused to persist %s for task %r: %s",
                kind,
                getattr(state, "task_id", ""),
                ",".join(violations),
            )
            return {
                "task_id": str(getattr(self._task, "task_id", "") or ""),
                "version": self._version,
                "committed": False,
                "violations": list(violations),
                "error": self.last_error,
            }

        outcome = self._manager.save(
            kind=kind,
            reason=reason,
            state=state,
            expected_version=self._version,
        )
        committed = bool(getattr(outcome, "committed", True))
        if committed:
            self.last_violations = []
            self._version = int(getattr(outcome, "version", self._version + 1) or self._version + 1)
            state.version = self._version
            self._task = state
        else:
            current = self._manager.current()
            if current is not None:
                self._task = current
                self._version = int(getattr(current, "version", self._version) or self._version)
        return {
            "task_id": str(getattr(self._task, "task_id", "") or ""),
            "version": self._version,
            "committed": committed,
        }

    def _validate_document(self, state: TaskState) -> list[str]:
        """Whole-turn commits have no delta; validate the document invariants."""
        transition = build_transition(
            kind="progress",
            payload={"phase": str(getattr(state, "phase", "") or "")},
            task_id=str(getattr(state, "task_id", "") or ""),
            base_version=self._version,
            version=self._version + 1,
            actor="agent",
        )
        return StateTransitionEngine().validate(self._task, transition, candidate=state)


def _proposed_next_action(action: Mapping[str, Any]) -> str:
    status = str(action.get("status") or "")
    if status == "observed_failure":
        return "inspect the failure before retrying"
    return "continue from the observed result"
