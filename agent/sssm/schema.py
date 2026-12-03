"""State document for the Semantic State Space Memory (SSSM).

Every Appendix-C field group is a ``slots`` dataclass; :class:`TaskState` is the
versioned document itself.  Serialisation is canonical by construction:
:func:`canonical_json` sorts keys and uses compact separators, and
:func:`payload_hash` is the sha256 of that canonical form — the same digest the
store uses for its hash chain.

The module is stdlib-only and performs no I/O.
"""

from __future__ import annotations

import hashlib
import json
import logging
import types
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)

STATE_FORMAT_VERSION = 1

CLAIM_TYPES: tuple[str, ...] = ("fact", "assumption", "hypothesis", "question", "conflict")
ACTION_STATUS: tuple[str, ...] = (
    "intended",
    "observed_success",
    "observed_failure",
    "unknown",
    "cancelled",
    "skipped",
)
EVIDENCE_KINDS: tuple[str, ...] = (
    "session_message",
    "tool_output",
    "file",
    "test_run",
    "document",
    "url",
    "approval",
    "repo_change",
)
REQUIREMENT_KINDS: tuple[str, ...] = (
    "user_requirement",
    "constraint",
    "preference",
    "preservation",
)
REQUIREMENT_STATUS: tuple[str, ...] = ("active", "retired", "superseded")
CLAIM_STATUS: tuple[str, ...] = ("open", "confirmed", "refuted", "superseded", "resolved")
CONFLICT_STATUS: tuple[str, ...] = ("open", "resolved", "superseded")
ARTIFACT_KINDS: tuple[str, ...] = ("file", "repo_change", "test_run", "document", "url")
RISK_SEVERITIES: tuple[str, ...] = ("low", "medium", "high", "critical")
TRANSITION_ACTORS: tuple[str, ...] = ("agent", "user", "system", "handoff")

_HINTS: dict[type, dict[str, Any]] = {}


# --------------------------------------------------------------------------- #
# canonical JSON + hashing
# --------------------------------------------------------------------------- #
def _canonical_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        return _as_dict(obj)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda item: str(item))
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def normalize_newlines(obj: Any) -> Any:
    """Return a copy with every ``\\r\\n`` / lone ``\\r`` in strings coerced to ``\\n``.

    Two instances that see the same logical payload must hash identically; text
    captured on Windows (``\\r\\n``) and on POSIX (``\\n``) is the same document,
    so line endings are normalised *before* the sha256, not after.
    """
    if isinstance(obj, str):
        return obj.replace("\r\n", "\n").replace("\r", "\n") if "\r" in obj else obj
    if isinstance(obj, Mapping):
        return {key: normalize_newlines(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize_newlines(item) for item in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        # Serialised through ``_canonical_default`` otherwise; normalise its
        # nested strings the same way the raw mapping would be.
        return normalize_newlines(_as_dict(obj))
    return obj


def canonical_json(obj: Any) -> str:
    """Return deterministic JSON: sorted keys, compact separators, UTF-8 text.

    Line endings inside strings are normalised to ``\\n`` first so the digest is
    independent of the platform that produced the text (D-12).
    """
    return json.dumps(
        normalize_newlines(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_canonical_default,
    )


def payload_hash(payload: Any) -> str:
    """``sha256(canonical_json(payload))`` as lowercase hex."""
    if is_dataclass(payload) and not isinstance(payload, type):
        digest = getattr(payload, "hash", None)
        if callable(digest):
            return str(digest())
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _as_dict(obj: Any) -> Any:
    """Recursively convert dataclasses/containers into plain JSON-ready values."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _as_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(key): _as_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_as_dict(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        return [_as_dict(item) for item in sorted(obj, key=lambda item: str(item))]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    return obj


# --------------------------------------------------------------------------- #
# shape coercion (tolerant loading)
# --------------------------------------------------------------------------- #
def _is_union(origin: Any) -> bool:
    return origin is Union or origin is types.UnionType


def _hints(cls: type) -> dict[str, Any]:
    cached = _HINTS.get(cls)
    if cached is not None:
        return cached
    try:
        resolved = get_type_hints(cls, globalns=globals())
    except Exception:  # noqa: BLE001 - fall back to raw annotations
        resolved = {f.name: f.type for f in fields(cls)}
    _HINTS[cls] = resolved
    return resolved


def _zero_value(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is not None:
        if _is_union(origin):
            return None
        if origin in (list, set, frozenset):
            return []
        if origin is tuple:
            return ()
        if origin is dict:
            return {}
        return None
    if tp is bool:
        return False
    if tp is int:
        return 0
    if tp is float:
        return 0.0
    if tp is str:
        return ""
    if tp is dict:
        return {}
    if tp in (list, tuple, set):
        return []
    return None


def _coerce_value(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if _is_union(origin):
        candidates = [arg for arg in get_args(tp) if arg is not type(None)]
        for candidate in candidates:
            try:
                return _coerce_value(candidate, value)
            except (TypeError, ValueError):
                continue
        return value
    if origin in (list, set, frozenset, tuple):
        if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
            return _zero_value(tp)
        element = get_args(tp)[0] if get_args(tp) else Any
        items: list[Any] = []
        for item in value:
            if item is None:
                continue
            try:
                items.append(_coerce_value(element, item))
            except (TypeError, ValueError):
                continue
        if origin is tuple:
            return tuple(items)
        if origin in (set, frozenset):
            return set(items)
        return items
    if origin is dict or tp is dict:
        if isinstance(value, Mapping):
            args = get_args(tp)
            if len(args) == 2 and args[0] is str:
                return {str(key): _coerce_value(args[1], val) for key, val in value.items()}
            return dict(value)
        return {}
    if isinstance(tp, type) and is_dataclass(tp):
        if isinstance(value, tp):
            return value
        if isinstance(value, Mapping):
            return tp.from_dict(value)  # type: ignore[attr-defined]
        raise TypeError(f"cannot build {tp.__name__} from {type(value).__name__}")
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            token = value.strip().lower()
            if token in ("1", "true", "yes", "on"):
                return True
            if token in ("0", "false", "no", "off", ""):
                return False
        return bool(value)
    if tp is int:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, str):
            return int(round(float(value.strip())))
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return value if isinstance(value, str) else str(value)
    return value


def _from_mapping(cls: type, payload: Mapping[str, Any]) -> Any:
    hints = _hints(cls)
    kwargs: dict[str, Any] = {}
    for spec in fields(cls):
        if not spec.init:
            continue
        tp = hints.get(spec.name, spec.type)
        if spec.name in payload:
            try:
                kwargs[spec.name] = _coerce_value(tp, payload[spec.name])
            except (TypeError, ValueError):
                if spec.default is MISSING and spec.default_factory is MISSING:
                    kwargs[spec.name] = _zero_value(tp)
        elif spec.default is MISSING and spec.default_factory is MISSING:
            kwargs[spec.name] = _zero_value(tp)
    return cls(**kwargs)


class _Record:
    """Shared (de)serialisation for the Appendix-C entities."""

    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return _as_dict(self)

    def to_payload(self) -> dict[str, Any]:
        return _as_dict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Any:
        if not isinstance(payload, Mapping):
            raise TypeError(f"{cls.__name__}.from_dict expects a mapping")
        return _from_mapping(cls, payload)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> Any:
        return cls.from_dict(payload)


# --------------------------------------------------------------------------- #
# Appendix-C entities
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class EvidenceRef(_Record):
    """Pointer to the real thing, never a copy of it."""

    id: str
    kind: str  # EVIDENCE_KINDS
    locator: str  # session:<sid>#<row> | tool:<call_id> | file:<path> | commit:<sha>
    session_id: str = ""
    message_row_id: int | None = None
    tool_call_id: str = ""
    path: str = ""
    line_start: int | None = None
    line_end: int | None = None
    sha256: str = ""
    captured_at: str = ""  # ISO-8601 UTC
    source_quality: float = 0.5
    missing: bool = False
    resolver_hint: str = ""


@dataclass(slots=True)
class Requirement(_Record):
    """user_requirement | constraint | preference | preservation."""

    id: str
    kind: str
    text: str
    exact: bool = True
    pinned: bool = True
    source_evidence_id: str = ""
    status: str = "active"  # active | retired | superseded
    introduced_version: int = 0
    retired_version: int | None = None


@dataclass(slots=True)
class Claim(_Record):
    """fact | assumption | hypothesis | question | conflict."""

    id: str
    claim_type: str
    text: str
    confidence: float = 0.5
    status: str = "open"  # open | confirmed | refuted | superseded | resolved
    pinned: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    contradicts: list[str] = field(default_factory=list)
    introduced_version: int = 0
    updated_version: int = 0


@dataclass(slots=True)
class Decision(_Record):
    id: str
    text: str
    rationale: str
    alternatives_rejected: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    introduced_version: int = 0


@dataclass(slots=True)
class ActionRecord(_Record):
    """An action is ``intended`` until the transcript shows what happened."""

    id: str
    intent: str
    tool_name: str = ""
    args_digest: str = ""
    status: str = "intended"  # ACTION_STATUS
    exit_code: int | None = None
    error: str = ""
    output_evidence_id: str = ""
    intended_version: int = 0
    observed_version: int | None = None
    started_at: str = ""
    ended_at: str = ""


@dataclass(slots=True)
class ArtifactRef(_Record):
    id: str
    kind: str  # file | repo_change | test_run | document | url
    locator: str
    version: str = ""
    sha256: str = ""
    size_bytes: int = 0


@dataclass(slots=True)
class Conflict(_Record):
    id: str
    claim_a_id: str
    claim_b_id: str
    description: str
    status: str = "open"  # open | resolved | superseded
    resolution: str = ""
    resolved_version: int | None = None


@dataclass(slots=True)
class Dependency(_Record):
    id: str
    text: str
    status: str = "open"
    blocking: bool = True


@dataclass(slots=True)
class Risk(_Record):
    id: str
    text: str
    severity: str = "medium"
    mitigated: bool = False


@dataclass(slots=True)
class Checkpoint(_Record):
    version: int
    created_at: str
    reason: str = ""
    payload_hash: str = ""


@dataclass(slots=True)
class Transition(_Record):
    """A single, validated mutation of the state document.

    ``base_version`` is the version the transition was computed against and
    ``version`` the version it produces; the transition engine enforces
    ``version == base_version + 1``.
    """

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    base_version: int = 0
    version: int = 0
    actor: str = "agent"  # agent | user | system | handoff
    reason: str = ""
    id: str = ""
    created_at: str = ""


# --------------------------------------------------------------------------- #
# the state document
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class TaskState(_Record):
    """The versioned SSSM state document (Appendix C, 22 field groups)."""

    # identity
    task_id: str
    version: int
    schema_version: int = STATE_FORMAT_VERSION
    project: str = ""
    created_at: str = ""
    updated_at: str = ""
    # objective
    objective_original: str = ""  # IMMUTABLE
    objective_current: str = ""
    objective_change_reason: str = ""
    # requirements
    requirements: list[Requirement] = field(default_factory=list)
    # knowledge
    claims: list[Claim] = field(default_factory=list)
    # evidence & artifacts
    evidence: list[EvidenceRef] = field(default_factory=list)
    artifacts: list[ArtifactRef] = field(default_factory=list)
    # decisions & execution
    decisions: list[Decision] = field(default_factory=list)
    actions: list[ActionRecord] = field(default_factory=list)
    progress: str = ""
    phase: str = ""
    next_action: str = ""
    # risk
    dependencies: list[Dependency] = field(default_factory=list)
    risks: list[Risk] = field(default_factory=list)
    # recovery
    checkpoint: Checkpoint | None = None
    confidence: float = 0.5
    # bookkeeping
    open_questions: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- serialisation ---------------------------------------------------- #
    def to_payload(self) -> dict[str, Any]:
        """Canonical dict in field-definition (stable) order."""
        payload = _as_dict(self)
        payload["schema_version"] = int(self.schema_version or STATE_FORMAT_VERSION)
        return payload

    def to_dict(self) -> dict[str, Any]:
        return self.to_payload()

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TaskState":
        """Tolerant load; migrates older ``schema_version`` values."""
        if not isinstance(payload, Mapping):
            raise TypeError("TaskState.from_payload expects a mapping")
        schema_version = payload.get("schema_version", STATE_FORMAT_VERSION)
        try:
            schema_version = int(schema_version)
        except (TypeError, ValueError):
            schema_version = STATE_FORMAT_VERSION
        if schema_version > STATE_FORMAT_VERSION:
            raise ValueError(
                f"unsupported TaskState schema_version {schema_version} "
                f"(this build understands <= {STATE_FORMAT_VERSION})"
            )
        state = _from_mapping(cls, payload)
        state.schema_version = STATE_FORMAT_VERSION
        if not state.objective_current and state.objective_original:
            state.objective_current = state.objective_original
        return state

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskState":
        return cls.from_payload(payload)

    def hash(self) -> str:
        """``sha256(canonical_json(self.to_payload()))``."""
        return hashlib.sha256(canonical_json(self.to_payload()).encode("utf-8")).hexdigest()

    # -- projections ------------------------------------------------------ #
    def pinned_requirements(self) -> list[Requirement]:
        return [item for item in self.requirements if item.pinned and item.status == "active"]

    def facts(self) -> list[Claim]:
        return [claim for claim in self.claims if claim.claim_type == "fact"]

    def requirements_of(self, kind: str) -> list[Requirement]:
        return [item for item in self.requirements if item.kind == kind]

    def open_claims(self) -> list[Claim]:
        return [claim for claim in self.claims if claim.status == "open"]

    def pending_actions(self) -> list[ActionRecord]:
        return [action for action in self.actions if action.status == "intended"]
