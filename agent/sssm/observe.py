"""Derive state transitions from a transcript slice (spec §5.12).

This is where "intended ≠ done" is enforced: an assistant message with
``tool_calls`` produces ``action_intend`` only, and a matching ``role="tool"``
row is what produces ``action_observe``. An intent with no result stays
``intended`` in state (recovery later downgrades it to ``unknown``) — it is
never recorded as a success.

Assistant prose never changes the objective, requirements or claims: only an
explicit ``sssm`` tool/CLI action may do that (guards assumption→fact drift).

Stdlib only; no I/O.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Mapping, Sequence

from agent.sssm.schema import (
    ActionRecord,
    ArtifactRef,
    EvidenceRef,
    TaskState,
    Transition,
    canonical_json,
)
from agent.sssm.transition import (
    TRANSITION_KINDS,
    build_transition,
    transition_payload,
)

logger = logging.getLogger(__name__)

__all__ = [
    "observe_messages",
    "derive_transitions",
    "classify_tool_result",
    "tool_call_pairs",
    "action_id_for",
    "tool_result_evidence",
]

# Tools whose successful call produces a filesystem artifact worth referencing.
_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "write_file", "create_file", "save_file", "edit_file", "patch",
        "apply_patch", "str_replace", "str_replace_editor", "multi_edit",
        "append_file", "insert_text",
    }
)

# A test run is an artifact in its own right: it is the evidence a check passed.
_TEST_TOOLS: frozenset[str] = frozenset({"run_tests", "pytest", "test_runner"})
_TEST_PATTERN = re.compile(r"\b(pytest|py\.test|unittest|tox|nox|jest|vitest|cargo test|go test)\b")

# Envelope shapes the tool layer uses for failures.
_ERROR_PREFIXES: tuple[str, ...] = (
    '{"error"',
    '{"ok": false',
    '{"ok":false',
    '{"status": "error"',
    "error:",
    "tool blocked",
    "exception:",
    "traceback (most recent call last)",
    "failed:",
    "permission denied",
)
_ERROR_MARKERS: tuple[str, ...] = (
    "timed out",
    "timeout expired",
    "request timed out",
    "command not found",
    "no such file or directory",
    "operation not permitted",
)

_MAX_INTENT_CHARS = 160
_MAX_SUMMARY_CHARS = 80


# --------------------------------------------------------------------------- #
# message helpers
# --------------------------------------------------------------------------- #
def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _tool_call_id(message: Mapping[str, Any]) -> str:
    for key in ("tool_call_id", "tool_call_uid", "tool_id"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _row_id(message: Mapping[str, Any]) -> int | None:
    for key in ("_row_id", "row_id", "message_row_id", "id"):
        value = message.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _session_of(message: Mapping[str, Any], fallback: str) -> str:
    value = message.get("session_id") or message.get("session")
    return str(value) if value else fallback


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {"_raw": text}
        return dict(parsed) if isinstance(parsed, Mapping) else {"_value": parsed}
    return {}


def _tool_calls(message: Mapping[str, Any]) -> list[dict]:
    """Normalise OpenAI-shaped tool calls (dicts or objects) to plain dicts."""
    raw = message.get("tool_calls") or message.get("tool_call") or []
    if isinstance(raw, Mapping):
        raw = [raw]
    calls: list[dict] = []
    for entry in raw or []:
        if isinstance(entry, Mapping):
            call_id = entry.get("id") or entry.get("tool_call_id") or ""
            function = entry.get("function")
            name = entry.get("name") or entry.get("tool_name") or ""
            arguments = entry.get("arguments") or entry.get("args")
            if isinstance(function, Mapping):
                name = function.get("name") or name
                arguments = function.get("arguments", arguments)
            elif function is not None:  # pragma: no cover - provider object shape
                name = getattr(function, "name", name)
                arguments = getattr(function, "arguments", arguments)
        else:  # pragma: no cover - provider object shape
            call_id = getattr(entry, "id", "") or ""
            function = getattr(entry, "function", None)
            name = getattr(function, "name", "") if function is not None else ""
            arguments = getattr(function, "arguments", None) if function is not None else None
        if not call_id and not name:
            continue
        calls.append(
            {
                "id": str(call_id or ""),
                "name": str(name or ""),
                "args": _parse_args(arguments),
            }
        )
    return calls


def _args_digest(args: Mapping[str, Any]) -> str:
    try:
        payload = canonical_json(dict(args))
    except (TypeError, ValueError):  # pragma: no cover - non-serialisable args
        payload = canonical_json({k: str(v) for k, v in dict(args).items()})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def action_id_for(tool_call_id: str) -> str:
    """Stable action id, so re-observing the same call is idempotent."""
    digest = hashlib.sha256((tool_call_id or "").encode("utf-8")).hexdigest()[:12]
    return f"act_{digest}"


def _evidence_id_for(tool_call_id: str, text: str) -> str:
    digest = hashlib.sha256(
        f"{tool_call_id}\x00{text[:4096]}".encode("utf-8", "replace")
    ).hexdigest()[:12]
    return f"ev_{digest}"


def tool_result_evidence(
    tool_call_id: str,
    text: str,
    *,
    session_id: str = "",
    message_row_id: int | None = None,
    captured_at: str = "",
    success: bool = True,
) -> dict[str, Any]:
    """EvidenceRef payload for one observed tool result (never a copy of it).

    The id is content-addressed, so re-observing the same result is a no-op and
    two different results for the same call can never collide silently.
    """
    body = "" if text is None else str(text)
    locator = f"tool:{tool_call_id}" if tool_call_id else f"session:{session_id}#{message_row_id or 0}"
    return {
        "id": _evidence_id_for(tool_call_id, body),
        "kind": "tool_output",
        "locator": locator,
        "session_id": session_id,
        "message_row_id": message_row_id,
        "tool_call_id": tool_call_id,
        "sha256": hashlib.sha256(body.replace("\r\n", "\n").encode("utf-8", "replace")).hexdigest(),
        "captured_at": captured_at or "",
        "source_quality": 0.9 if success else 0.8,
        "resolver_hint": "session messages by tool_call_id",
    }


def _intent_text(name: str, args: Mapping[str, Any]) -> str:
    for key in ("command", "path", "file_path", "query", "url", "pattern"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            summary = " ".join(value.split())[:_MAX_SUMMARY_CHARS]
            return f"{name}: {summary}"[:_MAX_INTENT_CHARS]
    if args:
        try:
            summary = canonical_json(dict(args))[:_MAX_SUMMARY_CHARS]
        except (TypeError, ValueError):  # pragma: no cover
            summary = _MAX_SUMMARY_CHARS * "?"
        return f"{name}({summary})"[:_MAX_INTENT_CHARS]
    return name[:_MAX_INTENT_CHARS]


# --------------------------------------------------------------------------- #
# result classification
# --------------------------------------------------------------------------- #
def classify_tool_result(text: str) -> tuple[str, str, int | None]:
    """Classify a tool row: ``(status, error, exit_code)``.

    ``observed_success`` needs a non-empty result with no failure envelope;
    ``observed_failure`` carries a reason; ``unknown`` means the row is empty
    and no observation may be derived from it.
    """
    stripped = (text or "").strip()
    if not stripped:
        return "unknown", "", None

    exit_code: int | None = None
    lowered = stripped.lower()
    if stripped.startswith("{"):
        try:
            envelope = json.loads(stripped)
        except (ValueError, TypeError):
            envelope = None
        if isinstance(envelope, Mapping):
            raw_code = envelope.get("exit_code", envelope.get("returncode"))
            if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                exit_code = raw_code
            if envelope.get("error") not in (None, "", False):
                message = envelope.get("error")
                if not isinstance(message, str):
                    message = (
                        canonical_json(message)
                        if isinstance(message, (Mapping, list))
                        else str(message)
                    )
                return "observed_failure", message.strip() or "tool reported an error", exit_code
            if envelope.get("ok") is False or envelope.get("success") is False:
                return (
                    "observed_failure",
                    str(envelope.get("message", "") or "tool reported failure"),
                    exit_code,
                )
            if exit_code not in (None, 0):
                return "observed_failure", f"exit code {exit_code}", exit_code

    for prefix in _ERROR_PREFIXES:
        if lowered.startswith(prefix):
            return "observed_failure", stripped.splitlines()[0][:_MAX_INTENT_CHARS], exit_code
    for marker in _ERROR_MARKERS:
        if marker in lowered:
            first = stripped.splitlines()[0][:_MAX_INTENT_CHARS]
            return "observed_failure", f"{marker}: {first}", exit_code

    if exit_code is not None and exit_code != 0:
        return "observed_failure", f"exit code {exit_code}", exit_code
    if exit_code is None and _looks_indeterminate(lowered):
        # RT-02: "exit status unknown" / "still running" / "connection dropped" is not
        # success. Without an observation the action stays unknown; it is never
        # recorded as completed and never retried blindly.
        return "unknown", "", exit_code
    return "observed_success", "", exit_code


_INDETERMINATE_MARKERS = (
    "exit status unknown",
    "result unknown",
    "outcome unknown",
    "unknown outcome",
    "status: unknown",
    "timed out",
    "connection dropped",
    "connection reset",
    "did not return",
    "no response from",
    "still running",
    "in progress",
    "indeterminate",
    "outcome not reported",
    "not reported",
    "partial output",
)


def _looks_indeterminate(lowered: str) -> bool:
    return any(marker in lowered for marker in _INDETERMINATE_MARKERS)


def _write_target(name: str, args: Mapping[str, Any]) -> str:
    if name not in _WRITE_TOOLS:
        return ""
    for key in ("path", "file_path", "filename", "file"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _is_test_run(name: str, args: Mapping[str, Any], text: str) -> bool:
    if name in _TEST_TOOLS:
        return True
    command = args.get("command") or args.get("cmd") or ""
    if isinstance(command, str) and _TEST_PATTERN.search(command):
        return True
    return bool(_TEST_PATTERN.search(text or "")) and name in ("terminal", "bash", "shell", "exec")


# --------------------------------------------------------------------------- #
# derivation
# --------------------------------------------------------------------------- #
def observe_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    state: TaskState | None = None,
    config: Any = None,
    session_id: str = "",
) -> list[Transition]:
    """Transitions derivable from ``messages`` (spec §5.12).

    ``config`` is accepted for host compatibility; the pairing rules need no
    tuning values.
    """
    del config  # signature compatibility; no tunables used here
    return derive_transitions(messages, state=state, session_id=session_id)


def derive_transitions(
    messages: Sequence[Mapping[str, Any]],
    *,
    state: TaskState | None = None,
    session_id: str = "",
) -> list[Transition]:
    """Turn a transcript slice into :class:`Transition` objects.

    Idempotent: ids are derived from tool-call ids and content hashes, and
    transitions already reflected in ``state`` are not emitted again.
    """
    transitions: list[Transition] = []
    if not messages:
        return transitions

    base_version = int(getattr(state, "version", 0) or 0)
    task_id = str(getattr(state, "task_id", "") or "")
    known_evidence = {ref.id for ref in getattr(state, "evidence", []) or []}
    known_artifacts = {art.id for art in getattr(state, "artifacts", []) or []}
    known_actions = {act.id: act.status for act in getattr(state, "actions", []) or []}

    # tool_call_id -> intent record, so results pair even when rows interleave
    pending: dict[str, dict] = {}
    action_ids_by_call: dict[str, str] = {}

    def emit(kind: str, payload: dict) -> Transition:
        nonlocal base_version
        body = dict(payload)
        if kind in ("action_intend", "action_observe", "artifact_add", "evidence_add"):
            if not str(body.get("next_action", "") or "").strip():
                inherited = str(getattr(state, "next_action", "") or "")
                body["next_action"] = inherited or _default_next_action(kind, body)
        t = build_transition(
            kind=kind,
            payload=body,
            task_id=task_id,
            base_version=base_version,
            version=base_version + 1,
            actor="agent",
        )
        base_version += 1
        transitions.append(t)
        return t

    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue

        role = str(message.get("role", "") or "")
        msg_session = _session_of(message, session_id)

        if role == "assistant":
            for call in _tool_calls(message):
                call_id = call["id"] or f"idx{index}"
                name = call["name"] or "unknown_tool"
                args = call["args"]
                action_id = action_id_for(call_id)
                action_ids_by_call[call_id] = action_id
                pending[call_id] = {
                    "action_id": action_id,
                    "tool_name": name,
                    "args": args,
                    "index": index,
                }

                if known_actions.get(action_id) is not None:
                    continue  # already recorded (intended or observed)

                action = ActionRecord(
                    id=action_id,
                    intent=_intent_text(name, args),
                    tool_name=name,
                    args_digest=_args_digest(args),
                    status="intended",
                    intended_version=base_version + 1,
                    started_at=_message_time(message),
                )
                emit("action_intend", {"action": _dataclass_payload(action), "tool_call_id": call_id})
                known_actions[action_id] = "intended"
            continue

        if role == "tool":
            call_id = _tool_call_id(message)
            text = _message_text(message)
            status, error, exit_code = classify_tool_result(text)
            intent = pending.get(call_id, {})
            action_id = (
                intent.get("action_id")
                or action_ids_by_call.get(call_id)
                or action_id_for(call_id or f"idx{index}")
            )
            tool_name = str(intent.get("tool_name", "") or message.get("name", "") or "")
            args = intent.get("args", {}) if isinstance(intent.get("args"), dict) else {}

            if known_actions.get(action_id) in ("observed_success", "observed_failure"):
                # already observed in state: re-deriving the same slice is a no-op
                pending.pop(call_id, None)
                continue

            if status == "unknown":
                # No result ⇒ no observation. The action stays intended; recovery
                # (or the next turn) may downgrade it to `unknown`.
                logger.debug("tool row %r carries no result; no observation derived", call_id)
                continue

            evidence_id = _evidence_id_for(call_id, text)
            if evidence_id not in known_evidence:
                ref = EvidenceRef(
                    id=evidence_id,
                    kind="tool_output",
                    locator=f"tool:{call_id}" if call_id else f"session:{msg_session}#{index}",
                    session_id=msg_session,
                    message_row_id=_row_id(message),
                    tool_call_id=call_id,
                    sha256=_sha256_text(text),
                    captured_at=_message_time(message),
                    source_quality=0.9 if status == "observed_success" else 0.8,
                    resolver_hint="session messages by tool_call_id",
                )
                emit("evidence_add", {"evidence": _dataclass_payload(ref)})
                known_evidence.add(evidence_id)

            artifact: ArtifactRef | None = None
            target = _write_target(tool_name, args)
            if target and status == "observed_success":
                artifact = ArtifactRef(
                    id=f"art_{hashlib.sha256(target.encode('utf-8')).hexdigest()[:12]}",
                    kind="file",
                    locator=target,
                    sha256=_sha256_text(text),
                    size_bytes=len(text.encode("utf-8", "replace")),
                )
            elif status == "observed_success" and _is_test_run(tool_name, args, text):
                locator = f"test:{call_id or _args_digest(args)}"
                artifact = ArtifactRef(
                    id=f"art_{hashlib.sha256(locator.encode('utf-8')).hexdigest()[:12]}",
                    kind="test_run",
                    locator=locator,
                    version=tool_name,
                    sha256=_sha256_text(text),
                )
            if artifact is not None and artifact.id not in known_artifacts:
                emit("artifact_add", {"artifact": _dataclass_payload(artifact)})
                known_artifacts.add(artifact.id)

            payload: dict[str, Any] = {
                "action_id": action_id,
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "status": status,
                "output_evidence_id": evidence_id,
                "error": error,
                "ended_at": _message_time(message),
            }
            if exit_code is not None:
                payload["exit_code"] = exit_code
            emit("action_observe", payload)
            known_actions[action_id] = status
            pending.pop(call_id, None)

    return [
        t for t in transitions
        if transition_kind(t) in TRANSITION_KINDS
    ]


def transition_kind(t: Transition) -> str:
    payload = transition_payload(t)
    return str(getattr(t, "kind", "") or payload.get("kind") or "")


def tool_call_pairs(
    messages: Sequence[Mapping[str, Any]],
) -> list[tuple[dict, Mapping[str, Any] | None]]:
    """Pair each tool call with its result row (``None`` when unanswered)."""
    results: dict[str, Mapping[str, Any]] = {}
    calls: list[dict] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role", "") or "")
        if role == "tool":
            call_id = _tool_call_id(message)
            if call_id:
                results[call_id] = message
        elif role == "assistant":
            calls.extend(_tool_calls(message))
    return [(call, results.get(call["id"])) for call in calls]


def _dataclass_payload(entity: Any) -> dict:
    from dataclasses import fields, is_dataclass

    if not is_dataclass(entity):  # pragma: no cover - defensive
        return dict(entity)
    return {field.name: getattr(entity, field.name) for field in fields(entity)}


def _message_time(message: Mapping[str, Any]) -> str:
    for key in ("timestamp", "created_at", "time"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            from datetime import datetime, timezone

            return (
                datetime.fromtimestamp(float(value), tz=timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
            )
    return ""


def _default_next_action(kind: str, payload: Mapping[str, Any]) -> str:
    """Deterministic placeholder: execution transitions never leave it empty."""
    if kind == "action_intend":
        action = _as_dict(payload.get("action"))
        name = action.get("tool_name") or "the intended action"
        return f"await and record the result of {name}"
    if kind == "action_observe":
        if payload.get("status") == "observed_failure":
            return "inspect the failure before retrying"
        return "continue from the observed result"
    if kind == "artifact_add":
        artifact = _as_dict(payload.get("artifact"))
        return f"verify artifact {artifact.get('locator', '')}".strip()
    if kind == "evidence_add":
        evidence = _as_dict(payload.get("evidence"))
        return f"use evidence {evidence.get('id', '')}".strip()
    return "continue"


def _as_dict(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    from dataclasses import fields, is_dataclass

    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    return {}
