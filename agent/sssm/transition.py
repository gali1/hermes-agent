"""Pure state-transition engine for the semantic state space memory (SSSM).

Invariants enforced here (spec §5.5):

* :meth:`StateTransitionEngine.apply` never mutates its input. It validates a
  deep copy and returns the successor, or raises :class:`ValidationError`.
* A claim that contradicts an existing claim about the *same subject* becomes an
  explicit :class:`Conflict` and **both** claims are kept. A same-id claim with
  different text is never written over an existing one.
* Requirements are additive: ``merge`` never drops one, and retiring a pinned
  requirement requires the ``user`` or ``handoff`` actor.

The module is stdlib-only and has no I/O. Entities are exchanged with the rest
of the package as :class:`Transition` payloads, whose keys are documented on
:data:`TRANSITION_KINDS`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import logging
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from agent.sssm.schema import (
    ACTION_STATUS,
    ARTIFACT_KINDS,
    CLAIM_TYPES,
    EVIDENCE_KINDS,
    REQUIREMENT_KINDS,
    REQUIREMENT_STATUS,
    STATE_FORMAT_VERSION,
    ActionRecord,
    ArtifactRef,
    Claim,
    Checkpoint,
    Conflict,
    Decision,
    Dependency,
    EvidenceRef,
    Requirement,
    Risk,
    TaskState,
    Transition,
    canonical_json,
)

logger = logging.getLogger(__name__)

__all__ = [
    "TRANSITION_KINDS",
    "EXECUTION_KINDS",
    "ValidationError",
    "StateTransitionEngine",
    "apply",
    "validate",
    "detect_conflicts",
    "merge",
    "transition_kind",
    "build_transition",
    "transition_payload",
]

#: Every legal transition kind. Payload keys per kind are documented inline.
TRANSITION_KINDS: tuple[str, ...] = (
    "create",              # task_id, objective_original, objective_current, project
    "objective_change",    # objective_current, reason  (objective_original is immutable)
    "requirement_add",     # requirement
    "requirement_retire",  # requirement_id, reason
    "claim_add",           # claim
    "claim_promote",       # claim_id, to_type, evidence_ids
    "claim_refute",        # claim_id, evidence_ids, reason
    "decision_add",        # decision
    "action_intend",       # action
    "action_start",        # action  (contract v1 §2 spelling of action_intend)
    "action_observe",      # action_id, status, exit_code, error, output_evidence_id
    "artifact_add",        # artifact
    "evidence_add",        # evidence
    "conflict_open",       # claim_a_id, claim_b_id, description
    "conflict_resolve",    # conflict_id, resolution
    "progress",            # progress, phase
    "next_action",         # next_action
    "dependency_add",      # dependency
    "risk_add",            # risk
    "checkpoint",          # reason
    "handoff_import",      # state
    "compaction",          # note
)

#: Kinds that execute something; afterward the state must say what happens next.
#: Recording evidence/artifacts is a knowledge transition, not execution.
EXECUTION_KINDS: tuple[str, ...] = (
    "action_intend",
    "action_observe",
)

CLAIM_TYPES_LOCAL: tuple[str, ...] = (
    "fact",
    "assumption",
    "hypothesis",
    "question",
    "conflict",
)

_PRIVILEGED_ACTORS: tuple[str, ...] = ("user", "handoff")
_NO_DOWNGRADE_STATUSES: tuple[str, ...] = ("intended", "unknown", "cancelled", "skipped")
_OBSERVED_STATUSES: tuple[str, ...] = ("observed_success", "observed_failure")
_DEAD_CLAIM_STATUSES: tuple[str, ...] = ("refuted", "superseded", "resolved")

# Tokens that carry polarity rather than subject. Two claims that differ only in
# these share a subject by construction.
_POLARITY_TOKENS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "cannot", "can't", "cant", "won't", "wont",
        "isn't", "isnt", "aren't", "arent", "doesn't", "doesnt", "didn't",
        "didnt", "don't", "dont", "none", "nothing", "without", "nor", "but",
        "removed", "stopped", "dropped", "disabled", "deprecated", "reverted",
        "enabled", "enable", "disable", "allowed", "denied", "add", "remove",
        "added", "include", "exclude", "start", "stop", "started", "on", "off",
        "true", "false", "always", "support", "unsupported", "prefer", "avoid",
        "instead", "rather", "than", "switched", "moved", "away",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "this", "that", "these", "those", "with", "from", "into", "onto",
        "over", "under", "about", "after", "before", "while", "when", "where",
        "which", "what", "whose", "there", "here", "then", "than", "they",
        "them", "their", "them", "and", "for", "are", "was", "were", "has",
        "have", "had", "been", "being", "will", "would", "should", "could",
        "must", "may", "might", "can", "does", "did", "doing", "done", "its",
        "it's", "our", "ours", "your", "yours", "also", "only", "very", "just",
        "still", "such", "same", "other", "more", "most", "less", "least",
    }
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _digest(*parts: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(list(parts)).encode("utf-8")).hexdigest()[:length]


def _stable_id(prefix: str, *parts: Any) -> str:
    """Deterministic id, so re-deriving the same fact is idempotent."""
    return f"{prefix}_{_digest(*parts)}"


def _first_attr(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _as_mapping(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    return {}


def transition_payload(t: Transition) -> dict:
    """Return the transition's structured payload as a plain dict.

    The schema module is written in parallel; accept the common attribute names
    so the engine does not depend on one private spelling.
    """
    for name in ("payload", "data", "body", "changes", "delta", "detail", "fields"):
        value = getattr(t, name, None)
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def transition_kind(t: Transition) -> str:
    payload = transition_payload(t)
    kind = getattr(t, "kind", None) or payload.get("kind") or ""
    return str(kind)


def _transition_version(t: Transition) -> int | None:
    value = _first_attr(t, ("version", "to_version", "next_version", "new_version"))
    return None if value is None else int(value)


def _transition_base_version(t: Transition) -> int | None:
    value = _first_attr(
        t, ("base_version", "expected_version", "from_version", "prev_version", "parent_version")
    )
    return None if value is None else int(value)


def _transition_actor(t: Transition) -> str:
    return str(_first_attr(t, ("actor",), "") or "")


def _transition_reason(t: Transition) -> str:
    return str(_first_attr(t, ("reason",), "") or "")


def transition_id(t: Transition) -> str:
    return str(_first_attr(t, ("id", "transition_id"), "") or "")


def build_transition(
    *,
    kind: str,
    payload: Mapping[str, Any] | None = None,
    version: int | None = None,
    base_version: int | None = None,
    task_id: str = "",
    actor: str = "agent",
    reason: str = "",
    created_at: str = "",
    transition_id_value: str = "",
) -> Transition:
    """Construct a :class:`Transition` against whichever field names the schema uses."""
    body = dict(payload or {})
    data: dict[str, Any] = {
        "id": transition_id_value or _stable_id("tr", kind, base_version, version, body),
        "task_id": task_id,
        "kind": kind,
        "base_version": base_version,
        "version": version,
        "payload": body,
        "actor": actor,
        "reason": reason,
        "created_at": created_at or _utc_now(),
    }

    names = {f.name for f in dataclasses.fields(Transition)}
    kwargs: dict[str, Any] = {k: v for k, v in data.items() if k in names}

    if "payload" not in names:
        for alias in ("data", "body", "changes", "delta", "detail", "fields"):
            if alias in names:
                kwargs[alias] = body
                break
    if "base_version" not in names:
        for alias in ("expected_version", "from_version", "prev_version", "parent_version"):
            if alias in names:
                kwargs[alias] = base_version
                break
    if "version" not in names:
        for alias in ("to_version", "next_version", "new_version"):
            if alias in names:
                kwargs[alias] = version
                break
    if "id" not in names:
        for alias in ("transition_id",):
            if alias in names:
                kwargs[alias] = data["id"]
                break

    try:
        return Transition(**kwargs)
    except TypeError as exc:  # pragma: no cover - schema contract drift
        raise TypeError(f"cannot build Transition for schema {Transition!r}: {exc}") from exc


def _construct(cls: type, value: Any, label: str) -> Any:
    """Coerce a dict (or pass through an instance) into ``cls``."""
    if value is None:
        raise ValidationError("payload_invalid", f"{label} is missing")
    if isinstance(value, cls):
        return copy.deepcopy(value)
    data = _as_mapping(value)
    if not data:
        raise ValidationError("payload_invalid", f"{label} must be a mapping or {cls.__name__}")
    init_fields = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - init_fields)
    if unknown:
        logger.debug("dropping unknown %s fields: %s", label, unknown)
    try:
        return cls(**{k: v for k, v in data.items() if k in init_fields})
    except (TypeError, ValueError) as exc:
        raise ValidationError("payload_invalid", f"{label}: {exc}") from exc


def _payload_entity(payload: Mapping[str, Any], key: str, cls: type) -> Any:
    """Accept either ``{"claim": {...}}`` or a flat entity payload."""
    if key in payload:
        return _construct(cls, payload[key], key)
    return _construct(cls, payload, key)


def _payload_entities(payload: Mapping[str, Any], keys: Sequence[str], cls: type) -> list[Any]:
    out: list[Any] = []
    for key in keys:
        raw = payload.get(key)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            out.extend(_construct(cls, item, key) for item in raw)
        else:
            out.append(_construct(cls, raw, key))
    return out


def _claim_subject(text: str) -> frozenset[str]:
    """Subject signature: content tokens with polarity and filler removed."""
    tokens = {
        token
        for token in "".join(ch.lower() if (ch.isalnum() or ch == "'") else " " for ch in text).split()
        if len(token) >= 3
        and not token.isdigit()
        and token not in _STOPWORDS
        and token not in _POLARITY_TOKENS
    }
    if not tokens:
        tokens = {t for t in text.lower().split() if t}
    return frozenset(tokens)


def _explicit_subject(claim: Claim) -> str:
    for name in ("subject", "topic"):
        value = getattr(claim, name, None)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return ""


def _same_subject(a: Claim, b: Claim) -> bool:
    """Two claims share a subject when they talk about the same thing."""
    explicit_a, explicit_b = _explicit_subject(a), _explicit_subject(b)
    if explicit_a and explicit_b:
        return explicit_a == explicit_b
    left, right = _claim_subject(a.text), _claim_subject(b.text)
    if not left or not right:
        return False
    shared = left & right
    if not shared:
        return False
    union = left | right
    return len(shared) / len(union) >= 0.34 or len(shared) / min(len(left), len(right)) >= 0.6


def _local_polarity_verdict(new_text: str, old_text: str) -> tuple[str, float]:
    """Fallback text-level polarity check when agent.memory.contradiction is absent."""
    left, right = _claim_subject(new_text), _claim_subject(old_text)
    if not left or not right:
        return "unrelated", 0.0
    shared = left & right
    if len(shared) / max(len(left | right), 1) < 0.34:
        return "unrelated", 0.0
    left_neg = any(token in _POLARITY_TOKENS for token in new_text.lower().split())
    right_neg = any(token in _POLARITY_TOKENS for token in old_text.lower().split())
    if left_neg != right_neg:
        return "contradiction", 0.6
    return "unrelated", 0.0


def _classify_pair(new_text: str, old_text: str) -> tuple[str, float]:
    """Delegate polarity detection to the memory subsystem when importable."""
    try:
        from agent.memory.contradiction import classify_pair  # local import: optional seam

        return classify_pair(new_text, old_text)
    except Exception:  # pragma: no cover - memory subsystem unavailable
        return _local_polarity_verdict(new_text, old_text)


def _is_live_claim(claim: Claim) -> bool:
    return claim.claim_type not in ("conflict",) and claim.status not in _DEAD_CLAIM_STATUSES


def _state_hash(state: TaskState) -> str:
    hasher = getattr(state, "hash", None)
    if callable(hasher):
        try:
            return str(hasher())
        except Exception:  # pragma: no cover - schema drift
            pass
    return hashlib.sha256(canonical_json(state.to_payload()).encode("utf-8")).hexdigest()


def _evidence_ids(base: TaskState, payload: Mapping[str, Any]) -> set[str]:
    """Evidence ids that the successor state can actually point at."""
    known = {ref.id for ref in base.evidence}
    for ref in _payload_entities(payload, ("evidence", "evidence_refs"), EvidenceRef):
        known.add(ref.id)
    for raw in payload.get("evidence_ids", []) or []:
        known.add(str(raw))
    return known


def _claim_evidence_ids(claim: Claim, payload: Mapping[str, Any]) -> list[str]:
    ids = [str(i) for i in (claim.evidence_ids or [])]
    for raw in payload.get("evidence_ids", []) or []:
        text = str(raw)
        if text not in ids:
            ids.append(text)
    return ids


def _find_claim(claims: Iterable[Claim], claim_id: str) -> Claim | None:
    for claim in claims:
        if claim.id == claim_id:
            return claim
    return None


def _find_requirement(requirements: Iterable[Requirement], req_id: str) -> Requirement | None:
    for req in requirements:
        if req.id == req_id:
            return req
    return None


def _find_action(actions: Iterable[ActionRecord], action_id: str) -> ActionRecord | None:
    for action in actions:
        if action.id == action_id:
            return action
    return None


def _find_conflict(conflicts: Iterable[Conflict], conflict_id: str) -> Conflict | None:
    for conflict in conflicts:
        if conflict.id == conflict_id:
            return conflict
    return None


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class ValidationError(ValueError):
    """A transition that would corrupt state. ``code`` is the machine contract."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ValidationError({self.code!r}, {self.detail!r})"


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
class StateTransitionEngine:
    """Validate, apply, merge and migrate semantic state transitions."""

    def __init__(self, config: Any = None) -> None:
        self.config = config

    # -- validation -------------------------------------------------------
    def validate(self, base: TaskState, t: Transition, *, candidate: TaskState | None = None) -> list[str]:
        """Return violation codes; ``[]`` means the transition is applicable.

        ``candidate`` is optional: when supplied, the *resulting* state document is
        checked as well (enum membership, monotonic version, non-empty objective),
        so a caller that materialises a state before saving can refuse it with the
        same call that validated the transition that produced it.
        """
        if base is None:
            return ["payload_invalid"]
        kind = transition_kind(t)
        if kind not in TRANSITION_KINDS:
            return ["unknown_kind"]

        payload = transition_payload(t)
        violations: list[str] = []

        task_id = str(_first_attr(t, ("task_id",), "") or "")
        if task_id and task_id != base.task_id:
            violations.append("task_mismatch")

        base_version = _transition_base_version(t)
        version = _transition_version(t)
        if base_version is None or version is None:
            violations.append("version_monotonic")
        elif base_version != base.version or version != base_version + 1:
            violations.append("version_monotonic")

        handler = getattr(self, f"_validate_{kind}", None)
        if handler is not None:
            violations.extend(handler(base, payload, t))

        if kind in EXECUTION_KINDS:
            next_action = payload.get("next_action", base.next_action)
            if not (isinstance(next_action, str) and next_action.strip()):
                violations.append("next_action_explicit")

        if candidate is not None:
            violations.extend(self._validate_candidate(base, t, candidate))

        # Preserve order, drop duplicates.
        return list(dict.fromkeys(violations))

    # -- whole-document checks --------------------------------------------
    def _validate_candidate(self, base: TaskState, t: Transition, candidate: TaskState) -> list[str]:
        """Invariants the *state to be persisted* must satisfy, not the delta."""
        violations: list[str] = []
        if not isinstance(candidate, TaskState):
            return ["candidate_invalid"]
        if not str(candidate.task_id or "").strip():
            violations.append("candidate_task_id")
        elif str(candidate.task_id) != str(base.task_id or ""):
            violations.append("candidate_task_id")
        if int(candidate.version or 0) != int(base.version or 0) + 1:
            violations.append("candidate_version")
        if not str(candidate.objective_current or candidate.objective_original or "").strip():
            violations.append("candidate_objective")

        for req in candidate.requirements or []:
            if not str(getattr(req, "id", "") or "").strip() or not str(getattr(req, "text", "") or "").strip():
                violations.append("candidate_requirement_invalid")
                break
            if str(getattr(req, "kind", "") or "") not in REQUIREMENT_KINDS:
                violations.append("candidate_requirement_kind")
            if str(getattr(req, "status", "") or "") not in REQUIREMENT_STATUS:
                violations.append("candidate_requirement_status")
        for action in candidate.actions or []:
            if not str(getattr(action, "id", "") or "").strip():
                violations.append("candidate_action_invalid")
                break
            if str(getattr(action, "status", "") or "") not in ACTION_STATUS:
                violations.append("candidate_action_status")
        for claim in candidate.claims or []:
            if str(getattr(claim, "claim_type", "") or "") not in CLAIM_TYPES:
                violations.append("candidate_claim_type")
                break
        for ref in candidate.evidence or []:
            if str(getattr(ref, "kind", "") or "") not in EVIDENCE_KINDS or not str(
                getattr(ref, "locator", "") or ""
            ).strip():
                violations.append("candidate_evidence_invalid")
                break
        for artifact in candidate.artifacts or []:
            if str(getattr(artifact, "kind", "") or "") not in ARTIFACT_KINDS or not str(
                getattr(artifact, "locator", "") or ""
            ).strip():
                violations.append("candidate_artifact_invalid")
                break
        return violations

    def _validate_objective_change(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        violations: list[str] = []
        original = payload.get("objective_original", payload.get("original"))
        if original is not None and str(original) != base.objective_original:
            violations.append("objective_immutable")
        current = payload.get("objective_current", payload.get("objective"))
        if current is None or not str(current).strip():
            violations.append("payload_invalid")
        return violations

    def _validate_requirement_add(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        try:
            req = _payload_entity(payload, "requirement", Requirement)
        except ValidationError:
            return ["payload_invalid"]
        if not req.text.strip():
            return ["payload_invalid"]
        violations: list[str] = []
        if str(req.kind or "") not in REQUIREMENT_KINDS:
            violations.append("payload_invalid")
        # NEW-5: a status outside REQUIREMENT_STATUS makes every renderer drop the
        # requirement silently, so it must never reach the store.
        if str(req.status or "") not in REQUIREMENT_STATUS:
            violations.append("requirement_status_invalid")
        return violations

    def _validate_requirement_retire(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        req_id = str(payload.get("requirement_id", payload.get("id", "")) or "")
        req = _find_requirement(base.requirements, req_id)
        if req is None:
            return ["payload_invalid"]
        if req.pinned and _transition_actor(t) not in _PRIVILEGED_ACTORS:
            return ["pinned_never_removed"]
        return []

    def _validate_claim_add(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        try:
            claim = _payload_entity(payload, "claim", Claim)
        except ValidationError as exc:
            return [exc.code]

        violations: list[str] = []
        if claim.claim_type not in CLAIM_TYPES_LOCAL:
            violations.append("payload_invalid")
        violations.extend(self._claim_evidence_rules(base, claim, payload))
        if claim.claim_type == "question" and claim.status in ("confirmed", "resolved"):
            ids = _claim_evidence_ids(claim, payload)
            if not ids:
                violations.append("question_stays_open")
        return violations

    def _claim_evidence_rules(self, base: TaskState, claim: Claim, payload: dict) -> list[str]:
        violations: list[str] = []
        ids = _claim_evidence_ids(claim, payload)
        resolvable = _evidence_ids(base, payload)
        if claim.claim_type == "fact":
            if not ids:
                violations.append("fact_requires_evidence")
            elif not any(i in resolvable or i.startswith("file:") for i in ids):
                violations.append("fact_requires_evidence")
        return violations

    def _validate_claim_promote(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        claim_id = str(payload.get("claim_id", payload.get("id", "")) or "")
        claim = _find_claim(base.claims, claim_id)
        if claim is None:
            return ["payload_invalid"]

        to_type = str(payload.get("to_type", payload.get("claim_type", "")) or "")
        if to_type not in CLAIM_TYPES_LOCAL:
            return ["payload_invalid"]

        violations: list[str] = []
        resolvable = _evidence_ids(base, payload)
        new_ids = [str(i) for i in payload.get("evidence_ids", []) or []]
        attachable = [i for i in new_ids if i in resolvable]

        if to_type == "fact":
            existing = [i for i in (claim.evidence_ids or []) if i in resolvable]
            if not existing and not attachable:
                violations.append("fact_requires_evidence")
            if claim.claim_type == "assumption":
                fresh = [i for i in attachable if i not in (claim.evidence_ids or [])]
                if not fresh:
                    violations.append("assumption_not_fact")

        if claim.claim_type == "question" and to_type != "question":
            if not attachable:
                violations.append("question_stays_open")
        return violations

    def _validate_claim_refute(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        claim_id = str(payload.get("claim_id", payload.get("id", "")) or "")
        if _find_claim(base.claims, claim_id) is None:
            return ["payload_invalid"]
        return []

    def _validate_action_intend(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        try:
            action = _payload_entity(payload, "action", ActionRecord)
        except ValidationError:
            return ["payload_invalid"]
        if not action.intent.strip():
            return ["payload_invalid"]
        if action.status != "intended":
            # an intent transition must never record a completed action
            return ["payload_invalid"]
        return []

    def _validate_action_start(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        return self._validate_action_intend(base, payload, t)

    def _validate_action_observe(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        status = str(payload.get("status", "") or "")
        evidence_id = str(payload.get("output_evidence_id", "") or "")
        error = str(payload.get("error", "") or "")
        if status not in _OBSERVED_STATUSES or not (evidence_id or error):
            return ["action_needs_observation"]

        action_id = str(payload.get("action_id", "") or "")
        if not action_id:
            action = payload.get("action") or {}
            action_id = str(_as_mapping(action).get("id", "") or "")
        action = _find_action(base.actions, action_id) if action_id else None
        if action is not None and action.status == "observed_success" and status in _NO_DOWNGRADE_STATUSES:
            return ["no_status_downgrade"]
        return []

    def _validate_artifact_add(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        try:
            artifact = _payload_entity(payload, "artifact", ArtifactRef)
        except ValidationError:
            return ["payload_invalid"]
        if not artifact.locator.strip():
            return ["payload_invalid"]
        return []

    def _validate_evidence_add(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        try:
            ref = _payload_entity(payload, "evidence", EvidenceRef)
        except ValidationError:
            return ["payload_invalid"]
        if not ref.locator.strip():
            return ["payload_invalid"]
        return []

    def _validate_conflict_open(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        a_id, b_id = self._conflict_pair(base, payload)
        if not a_id or not b_id or a_id == b_id:
            return ["conflict_needs_two"]
        return []

    def _validate_conflict_resolve(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        conflict_id = str(payload.get("conflict_id", payload.get("id", "")) or "")
        if _find_conflict(base.conflicts, conflict_id) is None:
            return ["payload_invalid"]
        if not str(payload.get("resolution", "") or "").strip():
            return ["payload_invalid"]
        return []

    def _validate_checkpoint(self, base: TaskState, payload: dict, t: Transition) -> list[str]:
        return []

    def _conflict_pair(self, base: TaskState, payload: dict) -> tuple[str, str]:
        a_id = str(payload.get("claim_a_id", payload.get("a_id", "")) or "")
        b_id = str(payload.get("claim_b_id", payload.get("b_id", "")) or "")
        if a_id and b_id:
            return a_id, b_id
        conflict = payload.get("conflict")
        if conflict is not None:
            data = _as_mapping(conflict)
            return str(data.get("claim_a_id", "") or ""), str(data.get("claim_b_id", "") or "")
        return a_id, b_id

    # -- application ------------------------------------------------------
    def apply(self, base: TaskState, t: Transition) -> TaskState:
        """Return the validated successor of ``base``; ``base`` is never touched."""
        if base is None:
            raise ValidationError("payload_invalid", "base state is missing")
        violations = self.validate(base, t)
        if violations:
            raise ValidationError(violations[0], ", ".join(violations))

        kind = transition_kind(t)
        payload = transition_payload(t)
        version = int(_transition_version(t) or 0)
        now = _utc_now()

        state = copy.deepcopy(base)
        state.task_id = base.task_id
        state.version = version
        state.updated_at = now
        try:
            state.schema_version = STATE_FORMAT_VERSION
        except Exception:  # pragma: no cover - frozen schema
            pass

        handler = getattr(self, f"_apply_{kind}", None)
        if handler is None:  # pragma: no cover - guarded by validate()
            raise ValidationError("unknown_kind", f"no handler for {kind!r}")
        handler(state, base, payload, t, version, now)

        if kind in EXECUTION_KINDS and not state.next_action.strip():
            state.next_action = str(payload.get("next_action", "") or "")

        state.updated_at = now
        return state

    # each _apply_* mutates the already-copied successor only
    def _apply_create(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        objective = str(p.get("objective_original", p.get("objective", s.objective_original)) or "")
        if objective:
            s.objective_original = objective
        current = str(p.get("objective_current", p.get("objective", s.objective_current)) or "")
        s.objective_current = current or s.objective_current or objective
        if p.get("project"):
            s.project = str(p["project"])
        if not s.created_at:
            s.created_at = str(p.get("created_at", now) or now)

    def _apply_objective_change(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        s.objective_current = str(p.get("objective_current", p.get("objective", "")) or "")
        reason = str(p.get("reason", "") or "") or _transition_reason(t)
        s.objective_change_reason = reason

    def _apply_requirement_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        req = _payload_entity(p, "requirement", Requirement)
        existing = _find_requirement(s.requirements, req.id)
        if existing is not None:
            if existing.text == req.text:
                return  # idempotent: same requirement re-derived
            # never overwrite: keep both, the newer one under a derived id
            req = dataclasses.replace(req, id=f"{req.id}__{_digest(req.text, v, length=8)}")
        req.status = req.status or "active"
        req.introduced_version = req.introduced_version or v
        s.requirements.append(req)

    def _apply_requirement_retire(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        req_id = str(p.get("requirement_id", p.get("id", "")) or "")
        req = _find_requirement(s.requirements, req_id)
        if req is None:  # pragma: no cover - guarded by validate()
            raise ValidationError("payload_invalid", f"requirement {req_id!r} not found")
        req.status = "retired"
        req.retired_version = v

    def _apply_claim_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        claim = _payload_entity(p, "claim", Claim)
        claim.introduced_version = claim.introduced_version or v
        claim.updated_version = v

        existing = _find_claim(s.claims, claim.id)
        if existing is not None and existing.text == claim.text:
            return  # idempotent re-observation of the same claim
        if existing is not None:
            # Same id, different text: never a silent overwrite.
            clash_id = f"{claim.id}__{_digest(claim.text, v, length=8)}"
            self._record_conflict(
                s,
                existing,
                claim,
                claim_id_override=clash_id,
                description=(
                    f"claim {claim.id!r} re-issued with different text; "
                    f"existing claim kept ({existing.text!r})"
                ),
            )
            return

        conflicts = self.detect_conflicts(s, claim)
        for conflict in conflicts:
            counterpart = _find_claim(s.claims, conflict.claim_b_id)
            if counterpart is not None and conflict.claim_a_id not in counterpart.contradicts:
                counterpart.contradicts.append(conflict.claim_a_id)
            if conflict.claim_b_id not in claim.contradicts:
                claim.contradicts.append(conflict.claim_b_id)
            if _find_conflict(s.conflicts, conflict.id) is None:
                s.conflicts.append(conflict)
        s.claims.append(claim)

    def _record_conflict(
        self,
        s: TaskState,
        old: Claim,
        new: Claim,
        *,
        claim_id_override: str = "",
        description: str = "",
    ) -> Conflict:
        new_claim = new if not claim_id_override else dataclasses.replace(new, id=claim_id_override)
        conflict = Conflict(
            id=_stable_id("cf", old.id, new_claim.id, description),
            claim_a_id=old.id,
            claim_b_id=new_claim.id,
            description=description or self._conflict_description(old, new),
            status="open",
        )
        if conflict.claim_b_id not in old.contradicts:
            old.contradicts.append(conflict.claim_b_id)
        if conflict.claim_a_id not in new_claim.contradicts:
            new_claim.contradicts.append(conflict.claim_a_id)
        new_claim.status = "open"
        s.claims.append(new_claim)
        if _find_conflict(s.conflicts, conflict.id) is None:
            s.conflicts.append(conflict)
        return conflict

    def _conflict_description(self, old: Claim, new: Claim) -> str:
        return f"contradicting claims about the same subject: {old.text!r} vs {new.text!r}"

    def _apply_claim_promote(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        claim_id = str(p.get("claim_id", p.get("id", "")) or "")
        claim = _find_claim(s.claims, claim_id)
        if claim is None:  # pragma: no cover
            raise ValidationError("payload_invalid", f"claim {claim_id!r} not found")
        to_type = str(p.get("to_type", p.get("claim_type", "")) or "")
        for evidence_id in p.get("evidence_ids", []) or []:
            text = str(evidence_id)
            if text not in claim.evidence_ids:
                claim.evidence_ids.append(text)
        claim.claim_type = to_type
        if to_type == "fact" and claim.status == "open":
            claim.status = "confirmed"
        claim.updated_version = v

    def _apply_claim_refute(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        claim_id = str(p.get("claim_id", p.get("id", "")) or "")
        claim = _find_claim(s.claims, claim_id)
        if claim is None:  # pragma: no cover
            raise ValidationError("payload_invalid", f"claim {claim_id!r} not found")
        claim.status = "refuted"
        for evidence_id in p.get("evidence_ids", []) or []:
            text = str(evidence_id)
            if text not in claim.evidence_ids:
                claim.evidence_ids.append(text)
        claim.updated_version = v

    def _apply_decision_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        decision = _payload_entity(p, "decision", Decision)
        if any(d.id == decision.id for d in s.decisions):
            return
        decision.introduced_version = decision.introduced_version or v
        s.decisions.append(decision)

    def _apply_action_intend(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        action = _payload_entity(p, "action", ActionRecord)
        existing = _find_action(s.actions, action.id)
        if existing is not None:
            return  # already intended; never re-open an observed action
        action.status = "intended"
        action.intended_version = action.intended_version or v
        action.observed_version = None
        if not action.started_at:
            action.started_at = str(p.get("started_at", now) or now)
        s.actions.append(action)

    def _apply_action_start(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        self._apply_action_intend(s, base, p, t, v, now)

    def _apply_action_observe(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        status = str(p.get("status", "") or "")
        action_id = str(p.get("action_id", "") or "")
        if not action_id:
            action_id = str(_as_mapping(p.get("action")).get("id", "") or "")

        action = _find_action(s.actions, action_id)
        if action is None:
            # Observation without a recorded intent can happen when the transcript
            # slice starts mid-turn; record it rather than losing the observation.
            action = ActionRecord(id=action_id or _stable_id("act", p, v), intent=str(p.get("intent", "") or ""))
            s.actions.append(action)

        action.status = status
        action.tool_name = str(p.get("tool_name", action.tool_name) or action.tool_name)
        if p.get("exit_code") is not None:
            action.exit_code = int(p["exit_code"])
        action.error = str(p.get("error", "") or "")
        action.output_evidence_id = str(
            p.get("output_evidence_id", action.output_evidence_id) or action.output_evidence_id
        )
        action.observed_version = v
        action.ended_at = str(p.get("ended_at", now) or now)

    def _apply_artifact_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        artifact = _payload_entity(p, "artifact", ArtifactRef)
        for existing in s.artifacts:
            if existing.id == artifact.id:
                return
            if existing.locator == artifact.locator and (existing.version or "") == (artifact.version or ""):
                return
        s.artifacts.append(artifact)

    def _apply_evidence_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        ref = _payload_entity(p, "evidence", EvidenceRef)
        if not ref.captured_at:
            ref.captured_at = now
        existing = next((e for e in s.evidence if e.id == ref.id), None)
        if existing is not None:
            if existing.locator == ref.locator and existing.sha256 == ref.sha256:
                return
            ref = dataclasses.replace(ref, id=f"{ref.id}__{_digest(ref.locator, ref.sha256, v, length=8)}")
        s.evidence.append(ref)

    def _apply_conflict_open(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        a_id, b_id = self._conflict_pair(base, p)
        if not a_id or not b_id:
            raise ValidationError("conflict_needs_two", "both claims are required")
        for claim_id in (a_id, b_id):
            claim = _find_claim(s.claims, claim_id)
            if claim is None:
                raise ValidationError("conflict_needs_two", f"claim {claim_id!r} not found")
        description = str(p.get("description", "") or f"conflict between {a_id} and {b_id}")
        conflict = _find_conflict(s.conflicts, str(p.get("conflict_id", "") or ""))
        if conflict is None:
            conflict = Conflict(
                id=str(p.get("conflict_id", "") or _stable_id("cf", a_id, b_id, description)),
                claim_a_id=a_id,
                claim_b_id=b_id,
                description=description,
                status="open",
            )
            s.conflicts.append(conflict)
        else:
            conflict.status = "open"
            conflict.description = description or conflict.description
        for claim_id, other in ((a_id, b_id), (b_id, a_id)):
            claim = _find_claim(s.claims, claim_id)
            if claim is not None and other not in claim.contradicts:
                claim.contradicts.append(other)

    def _apply_conflict_resolve(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        conflict_id = str(p.get("conflict_id", p.get("id", "")) or "")
        conflict = _find_conflict(s.conflicts, conflict_id)
        if conflict is None:  # pragma: no cover
            raise ValidationError("payload_invalid", f"conflict {conflict_id!r} not found")
        conflict.status = "resolved"
        conflict.resolution = str(p.get("resolution", "") or "")
        conflict.resolved_version = v

    def _apply_progress(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        if "progress" in p:
            s.progress = str(p.get("progress", "") or "")
        if "phase" in p:
            s.phase = str(p.get("phase", "") or "")

    def _apply_next_action(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        s.next_action = str(p.get("next_action", "") or "")

    def _apply_dependency_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        dependency = _payload_entity(p, "dependency", Dependency)
        if any(d.id == dependency.id for d in s.dependencies):
            return
        s.dependencies.append(dependency)

    def _apply_risk_add(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        risk = _payload_entity(p, "risk", Risk)
        if any(r.id == risk.id for r in s.risks):
            return
        s.risks.append(risk)

    def _apply_checkpoint(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        digest = _state_hash(s)
        s.checkpoint = Checkpoint(
            version=v,
            created_at=now,
            reason=str(p.get("reason", "") or "") or _transition_reason(t),
            payload_hash=digest,
        )

    def _apply_handoff_import(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        raw = p.get("state", p.get("payload"))
        if isinstance(raw, TaskState):
            remote = raw
        elif isinstance(raw, Mapping):
            remote = TaskState.from_payload(dict(raw))
        else:  # pragma: no cover - guarded by validate
            raise ValidationError("payload_invalid", "handoff_import needs a state payload")

        merged, notes = self.merge(base, remote)
        for field in ("requirements", "claims", "evidence", "artifacts", "decisions",
                      "actions", "dependencies", "risks"):
            setattr(s, field, getattr(merged, field))
        s.conflicts = merged.conflicts
        for question in merged.open_questions:
            if question not in s.open_questions:
                s.open_questions.append(question)
        if merged.next_action and not s.next_action:
            s.next_action = merged.next_action
        if notes:
            s.metadata["handoff_merge_notes"] = notes

    def _apply_compaction(self, s: TaskState, base: TaskState, p: dict, t: Transition, v: int, now: str) -> None:
        note = str(p.get("note", "") or "") or _transition_reason(t)
        if note:
            s.metadata["last_compaction"] = note
        s.metadata["compactions"] = int(s.metadata.get("compactions", 0)) + 1

    # -- conflict detection ----------------------------------------------
    def detect_conflicts(self, state: TaskState, claim: Claim) -> list[Conflict]:
        """Conflicts between ``claim`` and live claims already in ``state``.

        Delegates the text-level polarity decision to
        ``agent.memory.contradiction``; this engine never resolves a conflict.
        """
        conflicts: list[Conflict] = []
        for existing in state.claims:
            if existing.id == claim.id:
                continue
            if not _is_live_claim(existing) or not _is_live_claim(claim):
                continue
            if not _same_subject(existing, claim):
                continue
            verdict, confidence = _classify_pair(claim.text, existing.text)
            if verdict not in ("contradiction", "candidate"):
                continue
            description = self._conflict_description(existing, claim)
            if verdict == "candidate":
                description += f" (candidate, confidence {confidence:.2f})"
            conflicts.append(
                Conflict(
                    id=_stable_id("cf", existing.id, claim.id, description),
                    claim_a_id=claim.id,
                    claim_b_id=existing.id,
                    description=description,
                    status="open",
                )
            )
        return conflicts

    # -- merge -----------------------------------------------------------
    def merge(self, local: TaskState, remote: TaskState) -> tuple[TaskState, list[str]]:
        """Union ``remote`` into ``local`` without dropping anything.

        Same-id claims with different text keep both and open a ``Conflict``;
        requirements are never discarded.
        """
        if local is None:
            raise ValidationError("payload_invalid", "local state is missing")
        if remote is None:
            return copy.deepcopy(local), []

        merged = copy.deepcopy(local)
        notes: list[str] = []

        # requirements — additive, pinned ones always survive
        local_req_ids = {r.id for r in merged.requirements}
        for req in remote.requirements:
            if req.id not in local_req_ids:
                merged.requirements.append(copy.deepcopy(req))
                local_req_ids.add(req.id)
                continue
            current = _find_requirement(merged.requirements, req.id)
            if current is not None and current.text != req.text:
                clone = dataclasses.replace(req, id=f"{req.id}__{_digest(req.text, length=8)}")
                merged.requirements.append(clone)
                local_req_ids.add(clone.id)
                notes.append(f"requirement {req.id!r} re-added under {clone.id!r} (text differs)")

        # claims — same id, different text ⇒ both kept + Conflict
        local_claim_ids = {c.id for c in merged.claims}
        for claim in remote.claims:
            clone = copy.deepcopy(claim)
            if clone.id not in local_claim_ids:
                merged.claims.append(clone)
                local_claim_ids.add(clone.id)
                continue
            current = _find_claim(merged.claims, clone.id)
            if current is None or current.text == clone.text:
                continue
            clash_id = f"{clone.id}__{_digest(clone.text, length=8)}"
            clone.id = clash_id
            merged.claims.append(clone)
            local_claim_ids.add(clash_id)
            conflict = Conflict(
                id=_stable_id("cf", current.id, clash_id, clone.text),
                claim_a_id=current.id,
                claim_b_id=clash_id,
                description=self._conflict_description(current, clone),
                status="open",
            )
            merged.conflicts.append(conflict)
            current.contradicts.append(clash_id)
            clone.contradicts.append(current.id)
            notes.append(f"claim {claim.id!r} diverged: conflict {conflict.id!r} opened")

        # plain unions
        for field, key in (
            ("evidence", lambda x: x.id),
            ("artifacts", lambda x: x.id),
            ("decisions", lambda x: x.id),
            ("actions", lambda x: x.id),
            ("dependencies", lambda x: x.id),
            ("risks", lambda x: x.id),
            ("conflicts", lambda x: x.id),
        ):
            target = getattr(merged, field)
            seen = {key(item) for item in target}
            for item in getattr(remote, field):
                if key(item) in seen:
                    continue
                target.append(copy.deepcopy(item))
                seen.add(key(item))

        for question in remote.open_questions:
            if question not in merged.open_questions:
                merged.open_questions.append(question)

        if not merged.objective_current and remote.objective_current:
            merged.objective_current = remote.objective_current
        elif (
            merged.objective_current
            and remote.objective_current
            and merged.objective_current != remote.objective_current
        ):
            notes.append("objective_current diverged; local objective kept")

        if not merged.next_action and remote.next_action:
            merged.next_action = remote.next_action
        if remote.phase and not merged.phase:
            merged.phase = remote.phase

        merged.version = max(local.version, remote.version) + 1
        merged.updated_at = _utc_now()
        return merged, notes

    # -- migration -------------------------------------------------------
    def migrate(self, payload: dict) -> dict:
        """Upgrade an older payload; refuse a newer one instead of guessing."""
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be a mapping")
        out = copy.deepcopy(dict(payload))

        raw_version = out.get("schema_version", 0)
        try:
            schema_version = int(raw_version)
        except (TypeError, ValueError):
            schema_version = 0

        if schema_version > STATE_FORMAT_VERSION:
            raise ValueError(
                f"schema_too_new: payload schema_version {schema_version} > {STATE_FORMAT_VERSION}"
            )

        if schema_version < STATE_FORMAT_VERSION:
            # v0 → v1: pre-versioned documents only had the flat fields.
            out.setdefault("task_id", "")
            out.setdefault("version", 0)
            out.setdefault("schema_version", STATE_FORMAT_VERSION)
            for field in ("requirements", "claims", "evidence", "artifacts", "decisions",
                          "actions", "dependencies", "risks", "open_questions", "conflicts"):
                out.setdefault(field, [])
            out.setdefault("metadata", {})
            out["schema_version"] = STATE_FORMAT_VERSION
            logger.debug("migrated sssm payload schema_version %s → %s", schema_version, STATE_FORMAT_VERSION)

        return out


# --------------------------------------------------------------------------- #
# module-level pure functions (spec §5.5)
# --------------------------------------------------------------------------- #
def validate(state: TaskState, transition: Transition) -> list[str]:
    """Violation codes for ``transition`` against ``state`` (``[]`` == valid)."""
    return StateTransitionEngine().validate(state, transition)


def apply(state: TaskState, transition: Transition) -> TaskState:
    """Pure ``apply``: return a new state; never mutate ``state``."""
    return StateTransitionEngine().apply(state, transition)


def detect_conflicts(state: TaskState, claim: Claim) -> list[Conflict]:
    """Conflicts the claim would open against ``state``."""
    return StateTransitionEngine().detect_conflicts(state, claim)


def merge(local: TaskState, remote: TaskState) -> tuple[TaskState, list[str]]:
    """Union two states without dropping requirements or claims."""
    return StateTransitionEngine().merge(local, remote)
