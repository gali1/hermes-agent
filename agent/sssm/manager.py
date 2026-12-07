"""SemanticStateManager: task identity and lifecycle on top of :class:`SSSMStore`.

Every mutation goes through a CAS commit; there is no public "set field" API on
the state.  A ``MemoryStore`` may be supplied for the durable-memory mirror --
it is optional and a mirror failure never fails a commit.
"""

from __future__ import annotations

import inspect
import json
import os
import secrets
import subprocess
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Mapping, Sequence

from . import integrity
from .store import (
    MAX_STATE_BYTES,
    SCHEMA_VERSION,
    CorruptionError,
    SSSMStore,
    canonical_json,
    payload_hash,
    utcnow,
)

__all__ = ["CommitOutcome", "SemanticStateManager", "normalise_project_key", "project_key"]

_STATE_COLLECTIONS = (
    "requirements",
    "claims",
    "decisions",
    "actions",
    "evidence",
    "artifacts",
    "conflicts",
)

_SCALARS = ("objective_current", "objective_change_reason", "progress", "phase", "next_action", "confidence")


@dataclass
class CommitOutcome:
    committed: bool
    version: int
    state: Any = None
    conflict: bool = False
    degraded: bool = False
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.committed

    def as_dict(self) -> dict:
        return {
            "committed": self.committed,
            "version": self.version,
            "conflict": self.conflict,
            "degraded": self.degraded,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# schema.py bridge (optional: manager works on plain payload dicts too)
# ---------------------------------------------------------------------------


def _schema_module() -> Any:
    try:
        from . import schema as _schema  # noqa: WPS433 - optional dependency

        return _schema
    except Exception:  # noqa: BLE001 - absence is expected while modules land
        return None


def _verify_bundle_chain(bundle: dict) -> None:
    """RT-03: reject a bundle whose recorded version chain does not verify.

    Exports carry per-version payload hashes and parent links. An impostor can
    recompute them, so this is not a signature — but it catches tampering that
    leaves the chain internally inconsistent, and stops a bundle whose hashes were
    edited or dropped from being treated as authoritative.
    """
    versions = bundle.get("versions")
    if not isinstance(versions, list) or not versions:
        return
    previous: str | None = None
    try:
        ordered = sorted(versions, key=lambda entry: int(entry.get("version") or 0))
    except (TypeError, ValueError, AttributeError):
        raise ValueError("import_invalid: malformed versions list")
    for entry in ordered:
        if not isinstance(entry, dict):
            raise ValueError("import_invalid: malformed versions list")
        payload = entry.get("payload")
        recorded = entry.get("payload_hash")
        if recorded:
            if not isinstance(payload, dict) or payload_hash(payload) != recorded:
                raise ValueError(
                    "import_invalid: forged version payload_hash at v%s" % entry.get("version")
                )
        parent = entry.get("parent_hash")
        if parent and previous and parent != previous:
            raise ValueError(
                "import_invalid: broken parent_hash chain at v%s" % entry.get("version")
            )
        previous = recorded or previous


def _to_payload(state: Any) -> dict:
    if isinstance(state, Mapping):
        return {key: value for key, value in state.items()}
    to_payload = getattr(state, "to_payload", None)
    if callable(to_payload):
        return dict(to_payload())
    if is_dataclass(state) and not isinstance(state, type):
        return asdict(state)
    raise TypeError(f"cannot convert {type(state).__name__} to a state payload")


def _from_payload(payload: Mapping[str, Any]) -> Any:
    module = _schema_module()
    if module is not None:
        cls = getattr(module, "TaskState", None)
        if cls is not None:
            try:
                return cls.from_payload(payload)
            except Exception:  # noqa: BLE001 - fall back to the raw payload
                pass
    return payload


def _state_version(state: Any) -> int:
    if isinstance(state, Mapping):
        return int(state.get("version") or 0)
    return int(getattr(state, "version", 0) or 0)


def _state_task_id(state: Any) -> str:
    if isinstance(state, Mapping):
        return str(state.get("task_id") or "")
    return str(getattr(state, "task_id", "") or "")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _sha12(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _now() -> str:
    return utcnow()


# ---------------------------------------------------------------------------
# project identity (contract §1)
# ---------------------------------------------------------------------------


def _normalise_path(text: Any) -> str:
    """Lowercased, forward-slashed, no trailing slash -- the project_key shape."""
    raw = str(text or "").strip().replace("\\", "/")
    if not raw:
        return ""
    normalised = os.path.normpath(raw).replace("\\", "/")
    if len(normalised) > 1:
        stripped = normalised.rstrip("/")
        # keep a drive root spelled "c:/" rather than degrading it to "c:"
        normalised = f"{stripped}/" if len(stripped) == 2 and stripped.endswith(":") else stripped
    return normalised.lower()


def normalise_project_key(value: Any) -> str:
    """Coerce any caller-supplied project key into its comparable form."""
    return _normalise_path(value)


def _msys_to_native(path: str) -> str:
    """Translate git-for-windows "/c/Users/x" output into "C:/Users/x"."""
    if os.name != "nt" or not path.startswith("/") or path.startswith("//"):
        return path
    drive, _, rest = path[1:].partition("/")
    if len(drive) == 1 and drive.isalpha():
        return f"{drive.upper()}:/{rest}" if rest else f"{drive.upper()}:/"
    return path


def _git_toplevel(path: str) -> str:
    """``git rev-parse --show-toplevel`` for ``path``; "" when not a work tree."""
    try:
        completed = subprocess.run(
            ["git", "-C", path, "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return _msys_to_native(str(completed.stdout or "").strip())


def _derive_project_key(path: str = "", *, strategy: str = "git_root") -> str:
    chosen = str(strategy or "git_root").strip().lower()
    if chosen == "none":
        return ""
    base = str(path or "") or os.getcwd()
    try:
        base = os.path.realpath(os.path.expanduser(base))
    except OSError:  # pragma: no cover - defensive only
        base = os.path.abspath(base)
    if not os.path.isdir(base):
        parent = os.path.dirname(base)
        if parent:
            base = parent
    if chosen != "cwd":
        root = _git_toplevel(base)
        if root:
            base = root
    return _normalise_path(base)


def project_key(path: str = "", *, strategy: str = "git_root") -> str:
    """Normalised project identity for ``path`` (contract §1).

    The key is the git work-tree root when ``path`` sits inside one, otherwise
    the directory itself; it is lowercased, forward-slashed and carries no
    trailing slash, so the same checkout always yields the same key regardless
    of how the caller spelled the path.  ``strategy="cwd"`` skips the git probe
    and ``strategy="none"`` returns "" (project identity disabled).  This is a
    *breadcrumb*, never task identity: two sessions in one checkout share it.
    """
    return _derive_project_key(path, strategy=strategy)


def _row_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """Task-row metadata as a dict, tolerating TEXT, mapping or garbage."""
    raw = row.get("metadata")
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, (str, bytes)) and raw:
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return {str(k): v for k, v in decoded.items()} if isinstance(decoded, Mapping) else {}
    return {}


def _row_project(row: Mapping[str, Any]) -> str:
    """project_key from the dedicated column when W3 added it, else the legacy one."""
    dedicated = row.get("project_key")
    if dedicated:
        return normalise_project_key(dedicated)
    return normalise_project_key(row.get("project") or "")


def _row_user(row: Mapping[str, Any], *, fold: bool = True) -> str:
    dedicated = row.get("user_key")
    if dedicated:
        text = str(dedicated)
    else:
        text = str(_row_metadata(row).get("user_key") or "")
    text = text.strip()
    return text.casefold() if fold else text


def _mint_task_id() -> str:
    """12 lowercase hex chars, minted once per task and never derived from a session."""
    return secrets.token_hex(6)


def _task_row(
    *,
    task_id: str,
    project: str,
    session_id: str,
    objective: str,
    user_key: str,
    now: str,
) -> dict[str, Any]:
    title = (objective or "").strip().splitlines()[0][:160] if objective else ""
    return {
        "task_id": task_id,
        # legacy column plus the W3 columns; an older store ignores the extras.
        "project": project,
        "project_key": project,
        "user_key": user_key,
        "origin_session_id": session_id,
        "title": title,
        "objective_original": objective or "",
        "status": "active",
        "created_at": now,
        "updated_at": now,
        "current_version": 0,
        "checkpoint_version": 0,
        "metadata": {
            "created_by": "sssm.manager",
            "session_id": session_id,
            "project_key": project,
            "user_key": user_key,
        },
    }


def _initial_payload(
    *,
    task_id: str,
    project: str,
    session_id: str,
    objective: str,
    user_key: str,
    now: str,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "version": 1,
        "schema_version": 1,
        "project": project,
        "created_at": now,
        "updated_at": now,
        "objective_original": objective or "",
        "objective_current": objective or "",
        "objective_change_reason": "",
        "requirements": [],
        "claims": [],
        "evidence": [],
        "artifacts": [],
        "decisions": [],
        "actions": [],
        "progress": "",
        "phase": "start",
        "next_action": "",
        "dependencies": [],
        "risks": [],
        "checkpoint": None,
        "confidence": 0.5,
        "open_questions": [],
        "conflicts": [],
        "metadata": {
            "origin_session_id": session_id,
            "project_key": project,
            "user_key": user_key,
        },
    }


class SemanticStateManager:
    """Create/load/commit/rollback/export/import a task's semantic state."""

    def __init__(
        self,
        store: SSSMStore,
        config: Any = None,
        *,
        memory_store: Any = None,
        session_db: Any = None,
        project: str = "",
    ) -> None:
        self.store = store
        self.config = config
        self.memory_store = memory_store
        self.session_db = session_db
        self.project = project or ""
        self._current_task_id: str = ""
        self._current_state: Any = None
        self._mirrored: set[str] = set()
        self.mirror_notes: list[str] = []

    # -- config -----------------------------------------------------------

    def _cfg(self, name: str, default: Any) -> Any:
        if self.config is None:
            return default
        if isinstance(self.config, Mapping):
            return self.config.get(name, default)
        return getattr(self.config, name, default)

    def _retry_max(self) -> int:
        try:
            return max(0, int(self._cfg("retry_max", 3)))
        except (TypeError, ValueError):
            return 3

    def _verify_on_read(self) -> bool:
        return bool(self._cfg("verify_on_read", True))

    def _max_state_bytes(self) -> int:
        try:
            return max(1024, int(self._cfg("max_state_bytes", MAX_STATE_BYTES)))
        except (TypeError, ValueError):
            return MAX_STATE_BYTES

    # -- identity ---------------------------------------------------------

    def task_key(self, *, session_id: str, project: str = "", explicit_task_id: str = "") -> str:
        """Legacy session-derived key. Kept for ``load_or_create`` compatibility.

        New code should use :meth:`resolve_task`: identity belongs to the task,
        not to the conversation that happened to create it.
        """
        anchor = explicit_task_id or session_id or "anonymous"
        scope = project or self.project or ""
        return _sha12(f"{scope}|{anchor}")

    @staticmethod
    def project_key(path: str = "", *, strategy: str = "git_root") -> str:
        """Normalised git root (or cwd) for ``path`` -- see :func:`project_key`."""
        return _derive_project_key(path, strategy=strategy)

    def _active_rows(self, limit: int = 500) -> list[dict]:
        """Every ACTIVE task row, newest activity first, project/user resolved."""
        try:
            rows = self.store.list_tasks(status="active", limit=max(1, int(limit))) or []
        except TypeError:  # an older store without ``status=``
            rows = self.store.read_sql(
                "SELECT * FROM sssm_tasks WHERE status = 'active' "
                "ORDER BY updated_at DESC LIMIT ?",
                (max(1, int(limit)),),
            )
        out = [dict(row) for row in rows]
        out.sort(
            key=lambda row: (str(row.get("updated_at") or ""), str(row.get("created_at") or "")),
            reverse=True,
        )
        return out

    def _record_resume(self, row: Mapping[str, Any], session_id: str) -> None:
        """Note *which* conversation resumed a task; never used to find one again.

        Bookkeeping only: ``updated_at`` is preserved so resuming cannot reorder
        the "newest active" ranking for anyone else, and a failure here must
        never fail resolution.
        """
        session = str(session_id or "").strip()
        if not session:
            return
        meta = _row_metadata(row)
        if str(meta.get("last_session_id") or "") == session:
            return
        previous = [str(s) for s in (meta.get("resume_sessions") or []) if str(s)]
        previous = [s for s in previous if s != session][-9:]
        meta["last_session_id"] = session
        meta["resume_sessions"] = previous + [session]
        try:
            self.store.upsert_task(
                {
                    "task_id": row.get("task_id"),
                    "project": row.get("project") or "",
                    "project_key": row.get("project_key") or row.get("project") or "",
                    "user_key": _row_user(row, fold=False),
                    "origin_session_id": row.get("origin_session_id") or "",
                    "title": row.get("title") or "",
                    "objective_original": row.get("objective_original") or "",
                    "status": row.get("status") or "active",
                    "created_at": row.get("created_at") or "",
                    "updated_at": row.get("updated_at") or "",
                    "current_version": row.get("current_version") or 0,
                    "checkpoint_version": row.get("checkpoint_version") or 0,
                    "metadata": meta,
                }
            )
        except Exception:  # noqa: BLE001 - breadcrumb, never a failure path
            return

    def resolve_task(
        self,
        project_key: str = "",
        user_key: str = "",
        explicit_task_id: str = "",
        *,
        session_id: str = "",
        objective: str = "",
    ) -> Any:
        """Pick the task a conversation belongs to (contract §1), creating one if needed.

        Resolution order, first hit wins:

        1. ``explicit_task_id`` -- always wins, even across users/projects.
        2. newest ACTIVE task with this ``project_key`` *and* this ``user_key``.
        3. newest ACTIVE task with this ``project_key`` that carries no user
           (legacy rows) -- a project never silently hands a task to another
           user, so a conflicting user is skipped.
        4. newest ACTIVE task with this ``user_key`` that carries no project --
           only when the caller has no project, or the task has none, so a task
           cannot follow a user into an unrelated checkout.
        5. mint a new task (12 lowercase hex chars) owned by this project/user.

        ``session_id`` is *recorded* (``origin_session_id`` for the creator,
        ``resume_sessions`` for later resumers) and is never part of the search.
        ``objective`` is only used when a task is created; an existing objective
        is never overwritten.
        """
        want_project = normalise_project_key(project_key)
        want_user = str(user_key or "").strip().casefold()

        explicit = str(explicit_task_id or "").strip()
        if explicit:
            row = self.store.get_task(explicit)
            if row is not None:
                state = self.load(explicit)
                if state is not None:
                    self._record_resume(row, session_id)
                    return state

        rows = self._active_rows()
        pick: Mapping[str, Any] | None = None
        if want_project and want_user:
            pick = next(
                (
                    row
                    for row in rows
                    if _row_project(row) == want_project and _row_user(row) == want_user
                ),
                None,
            )
        if pick is None and want_project:
            pick = next(
                (
                    row
                    for row in rows
                    if _row_project(row) == want_project and (not want_user or not _row_user(row))
                ),
                None,
            )
        if pick is None and want_user:
            pick = next(
                (
                    row
                    for row in rows
                    if _row_user(row) == want_user and (not want_project or not _row_project(row))
                ),
                None,
            )
        if pick is not None:
            state = self.load(str(pick.get("task_id") or ""))
            if state is not None:
                self._record_resume(pick, session_id)
                return state

        return self._create_task(
            session_id=session_id,
            objective=objective,
            project=want_project,
            user_key=str(user_key or "").strip(),
        )

    def _create_task(
        self,
        *,
        session_id: str,
        objective: str,
        project: str,
        user_key: str,
    ) -> Any:
        """Mint a brand-new task and commit its first version."""
        task_id = _mint_task_id()
        now = _now()
        self.store.upsert_task(
            _task_row(
                task_id=task_id,
                project=project,
                session_id=session_id,
                objective=objective,
                user_key=user_key,
                now=now,
            )
        )
        payload = _initial_payload(
            task_id=task_id,
            project=project,
            session_id=session_id,
            objective=objective,
            user_key=user_key,
            now=now,
        )
        result = self.store.commit_state(
            task_id=task_id,
            expected_version=0,
            payload=payload,
            kind="create",
            reason="task created",
            actor="system",
        )
        if not result.committed:
            refreshed = self.load(task_id)
            if refreshed is not None:
                return refreshed
            raise RuntimeError(f"task_create_failed:{result.reason}")
        return self.load(task_id)

    def list_active(
        self,
        project_key: str | None = None,
        user_key: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """ACTIVE tasks, newest first, optionally narrowed by project and user.

        Returns lightweight rows (``task_id``/``project_key``/``user_key``/...)
        rather than states; read a state with :meth:`load`.  A task counts as
        active only while ``status == "active"``.
        """
        want_project = normalise_project_key(project_key) if project_key else ""
        want_user = str(user_key or "").strip().casefold()
        try:
            count = max(1, int(limit))
        except (TypeError, ValueError):
            count = 10
        out: list[dict] = []
        for row in self._active_rows():
            if str(row.get("status") or "") != "active":
                continue
            if want_project and _row_project(row) != want_project:
                continue
            if want_user and _row_user(row) != want_user:
                continue
            out.append(
                {
                    "task_id": str(row.get("task_id") or ""),
                    "project_key": _row_project(row),
                    "user_key": _row_user(row, fold=False),
                    "status": str(row.get("status") or ""),
                    "title": str(row.get("title") or ""),
                    "origin_session_id": str(row.get("origin_session_id") or ""),
                    "updated_at": str(row.get("updated_at") or ""),
                    "current_version": int(row.get("current_version") or 0),
                }
            )
            if len(out) >= count:
                break
        return out

    # -- lifecycle --------------------------------------------------------

    def load_or_create(
        self,
        *,
        session_id: str,
        objective: str,
        project: str = "",
        explicit_task_id: str = "",
    ) -> Any:
        """Idempotent for a task key; an existing objective is never overwritten."""
        key = self.task_key(
            session_id=session_id,
            project=project or self.project,
            explicit_task_id=explicit_task_id,
        )
        existing = self.load(key)
        if existing is not None:
            return existing

        now = _now()
        scope = project or self.project or ""
        self.store.upsert_task(
            _task_row(
                task_id=key,
                project=scope,
                session_id=session_id,
                objective=objective,
                user_key="",
                now=now,
            )
        )
        payload = _initial_payload(
            task_id=key,
            project=scope,
            session_id=session_id,
            objective=objective,
            user_key="",
            now=now,
        )
        result = self.store.commit_state(
            task_id=key,
            expected_version=0,
            payload=payload,
            kind="create",
            reason="task created",
            actor="system",
        )
        if not result.committed:
            # another writer created it between our read and write: adopt theirs
            refreshed = self.load(key)
            if refreshed is not None:
                return refreshed
            raise RuntimeError(f"task_create_failed:{result.reason}")
        self._current_task_id = key
        self.load(key)
        return self._current_state

    def load(self, task_id: str) -> Any | None:
        task = self.store.get_task(task_id)
        if task is None:
            return None
        if self._verify_on_read():
            ok, broken = integrity.verify_chain(self.store, task_id)
            if not ok:
                raise CorruptionError(task_id, broken or 0, "hash chain broken")
        payload = self.store.read_state(task_id)
        if payload is None:
            return None
        state = _from_payload(payload)
        self._current_task_id = task_id
        self._current_state = state
        return state

    def current(self) -> Any | None:
        return self._current_state

    @property
    def task_id(self) -> str:
        return self._current_task_id

    @property
    def state(self) -> Any | None:
        return self._current_state

    def _require_state(self, task_id: str | None = None) -> Any:
        if task_id and task_id != self._current_task_id:
            state = self.load(task_id)
            if state is None:
                raise ValueError(f"unknown task: {task_id}")
        if self._current_state is None:
            raise ValueError("no task loaded")
        return self._current_state

    # -- commit -----------------------------------------------------------

    def _normalized(self, payload: Mapping[str, Any]) -> dict[str, list]:
        out: dict[str, Any] = {}
        for key in _STATE_COLLECTIONS:
            value = payload.get(key) or []
            out[key] = list(value)
        links = payload.get("links")
        if links:
            out["links"] = list(links)
        mode = payload.get("mode")
        if mode:
            out["mode_state"] = payload.get("mode_state") or {"mode": str(mode)}
        return out

    def save(
        self,
        *,
        kind: str,
        reason: str = "",
        actor: str = "agent",
        state: Any = None,
        expected_version: int | None = None,
    ) -> CommitOutcome:
        state = state if state is not None else self._require_state()
        payload = _to_payload(state)
        task_id = _state_task_id(payload) or self._current_task_id
        if not task_id:
            raise ValueError("state has no task_id")
        stated = int(payload.get("version") or 0)
        # expected_version is the version the caller read; when omitted the
        # payload's own version is the base (the common save() path).
        expected = stated if expected_version is None else int(expected_version)
        payload["task_id"] = task_id
        payload["updated_at"] = _now()
        result = self.store.commit_state(
            task_id=task_id,
            expected_version=expected,
            payload=payload,
            kind=kind,
            reason=reason,
            actor=actor,
            normalized=self._normalized(payload),
        )
        notes: list[str] = []
        if result.committed:
            integrity.remember_verified(self.store, task_id, result.version, result.payload_hash)
            fresh = self.store.read_state(task_id, result.version)
            if fresh is not None:
                state = _from_payload(fresh)
                self._current_task_id = task_id
                self._current_state = state
            try:
                self.mirror(state)
            except Exception as exc:  # noqa: BLE001 - mirror is best-effort
                notes.append(f"mirror_failed:{type(exc).__name__}")
            notes.extend(self.mirror_notes)
            return CommitOutcome(True, result.version, state, False, False, notes)
        if result.conflict:
            notes.append("version_conflict")
        elif result.reason:
            notes.append(result.reason)
        return CommitOutcome(False, expected, state, result.conflict, False, notes)

    def commit(self, *, kind: str, reason: str = "", actor: str = "agent") -> CommitOutcome:
        return self.save(kind=kind, reason=reason, actor=actor)

    def commit_transition(self, transition: Any) -> CommitOutcome:
        """Apply a transition and CAS-commit it, retrying on version conflict."""
        kind = str(_get(transition, "kind", "") or "progress")
        reason = str(_get(transition, "reason", "") or "")
        actor = str(_get(transition, "actor", "agent") or "agent")
        explicit = _get(transition, "payload", None) or _get(transition, "state", None)
        if explicit is not None:
            probe = explicit.to_payload() if hasattr(explicit, "to_payload") else dict(explicit)
            required = {"task_id", "objective_original", "objective_current", "version"}
            if not required.issubset(set(probe or {})):
                # RT-06: a fragment used to overwrite the whole document. Apply it to
                # the current state instead, so objective/requirements survive.
                try:
                    from .transition import StateTransitionEngine  # noqa: WPS433

                    engine = StateTransitionEngine(self.config)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError("transition_requires_state: cannot apply a fragment") from exc
                tid = str(_get(transition, "task_id", "") or "")
                current = self.load(tid) if tid else self.current()
                if current is None:
                    raise ValueError("transition_requires_state: no base state to apply onto")
                try:
                    applied = engine.apply(current, transition)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"transition_invalid: {exc}") from exc
                return self.save(
                    kind=kind,
                    reason=reason or "transition",
                    actor=actor,
                    state=applied,
                    expected_version=int(getattr(current, "version", 0) or 0),
                )
        engine = None
        if explicit is None:
            try:
                from .transition import StateTransitionEngine  # noqa: WPS433

                engine = StateTransitionEngine(self.config)
            except Exception:  # noqa: BLE001 - transition.py is optional here
                raise ValueError(
                    "transition_requires_payload: pass a Transition carrying the new state"
                ) from None

        attempts = self._retry_max() + 1
        notes: list[str] = []
        outcome: CommitOutcome | None = None
        for attempt in range(attempts):
            base_version: int
            if engine is not None:
                base = self.load(self._current_task_id) or self._current_state
                base_obj = _from_payload(base) if isinstance(base, Mapping) else base
                base_version = int(getattr(base_obj, "version", 0) or 0)
                candidate = engine.apply(base_obj, transition)
                new_state = _to_payload(candidate)
            else:
                new_state = explicit
                base_version = int(_get(transition, "base_version", 0) or 0)
                if base_version <= 0:
                    base_version = int(_to_payload(new_state).get("version") or 0)
            outcome = self.save(kind=kind, reason=reason, actor=actor, state=new_state,
                                expected_version=base_version)
            if outcome.committed or not outcome.conflict:
                outcome.notes.extend(notes)
                return outcome
            notes.append(f"cas_retry:{attempt + 1}")
            try:
                self.load(self._current_task_id)
            except CorruptionError:
                break
        assert outcome is not None
        outcome.notes.extend(notes + ["retries_exhausted"])
        return outcome

    def checkpoint(self, *, reason: str = "") -> CommitOutcome:
        return self.save(kind="checkpoint", reason=reason or "checkpoint", actor="system")

    def rollback(self, task_id: str, to_version: int, *, actor: str = "user") -> Any:
        """Restore an earlier payload as a *new* version (history is never rewritten)."""
        target = self.store.read_state(task_id, int(to_version), verify=True)
        if target is None:
            raise ValueError(f"unknown version {to_version} for task {task_id}")
        attempts = self._retry_max() + 1
        last: Any = None
        for _ in range(attempts):
            task = self.store.get_task(task_id)
            if task is None:
                raise ValueError(f"unknown task: {task_id}")
            current = int(task["current_version"])
            payload = dict(target)
            payload["version"] = current + 1
            payload["updated_at"] = _now()
            result = self.store.commit_state(
                task_id=task_id,
                expected_version=current,
                payload=payload,
                kind="rollback",
                reason=f"rollback to v{int(to_version)}",
                actor=actor,
                normalized=self._normalized(payload),
            )
            if result.committed:
                fresh = self.store.read_state(task_id, result.version)
                state = _from_payload(fresh) if fresh is not None else payload
                self._current_task_id = task_id
                self._current_state = state
                return state
            last = result
        raise RuntimeError(f"rollback_conflict:{getattr(last, 'reason', 'unknown')}")

    # -- inspection -------------------------------------------------------

    def verify(self, task_id: str | None = None) -> dict:
        return integrity.verify_task(self.store, task_id or self._current_task_id)

    def recover(self, task_id: str | None = None) -> integrity.RecoveryReport:
        key = task_id or self._current_task_id
        report = integrity.recover(self.store, key, config=self.config)
        if report.state is not None:
            self._current_task_id = key
            self._current_state = _from_payload(report.state)
        return report

    def compare(self, task_id: str, v_a: int, v_b: int) -> dict:
        a = self.store.read_state(task_id, int(v_a), verify=True)
        b = self.store.read_state(task_id, int(v_b), verify=True)
        if a is None or b is None:
            raise ValueError("unknown version in compare")

        diff: dict[str, Any] = {
            "task_id": task_id,
            "v_a": int(v_a),
            "v_b": int(v_b),
            "added": {},
            "removed": {},
            "changed": {},
            "scalars": {},
        }
        for key in _STATE_COLLECTIONS:
            left = {str(_get(i, "id")): i for i in (a.get(key) or [])}
            right = {str(_get(i, "id")): i for i in (b.get(key) or [])}
            added = sorted(set(right) - set(left))
            removed = sorted(set(left) - set(right))
            changed = sorted(
                k
                for k in set(left) & set(right)
                if canonical_json(_as_plain(left[k])) != canonical_json(_as_plain(right[k]))
            )
            if added or removed or changed:
                diff["added"][key] = added
                diff["removed"][key] = removed
                diff["changed"][key] = changed
        for key in _SCALARS:
            if canonical_json(_as_plain(a.get(key))) != canonical_json(_as_plain(b.get(key))):
                diff["scalars"][key] = {"a": a.get(key), "b": b.get(key)}
        return diff

    def list_tasks(self, *, project: str | None = None, limit: int = 50) -> list[dict]:
        return self.store.list_tasks(project=project, limit=limit)

    def history(self, task_id: str | None = None, *, limit: int = 50) -> list[dict]:
        return self.store.history(task_id or self._current_task_id, limit=limit)

    # -- export / import --------------------------------------------------

    def export_state(self, task_id: str, path: str) -> dict:
        task = self.store.get_task(task_id)
        if task is None:
            raise ValueError(f"unknown task: {task_id}")
        payload = self.store.read_state(task_id, verify=True)
        if payload is None:
            raise ValueError(f"task has no state: {task_id}")
        bundle = {
            "format": "sssm.state",
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "version": int(task["current_version"]),
            "exported_at": _now(),
            "payload_hash": payload_hash(payload),
            "payload": payload,
            "chain": self.store.list_versions(task_id, limit=1000, include_payload=False),
        }
        blob = canonical_json(bundle)
        if len(blob.encode("utf-8")) > self._max_state_bytes():
            raise ValueError("export_oversize")
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(bundle, ensure_ascii=False, indent=2, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return {
            "path": path,
            "task_id": task_id,
            "version": int(task["current_version"]),
            "bytes": len(blob.encode("utf-8")),
            "payload_hash": bundle["payload_hash"],
        }

    def import_state(self, path: str, *, replace: bool = False, actor: str = "handoff") -> dict:
        with open(path, "r", encoding="utf-8") as fh:
            bundle = json.load(fh)
        payload = bundle.get("payload") or bundle.get("state")
        if not isinstance(payload, dict):
            raise ValueError("import_invalid: no payload")
        task_id = str(bundle.get("task_id") or payload.get("task_id") or "")
        if not task_id:
            raise ValueError("import_invalid: no task_id")
        recorded = bundle.get("payload_hash")
        if recorded and payload_hash(payload) != recorded:
            raise ValueError("import_invalid: payload_hash mismatch")
        _verify_bundle_chain(bundle)

        existing = self.store.get_task(task_id)
        if existing and int(existing["current_version"]) > 0:
            if not replace:
                return {
                    "imported": False,
                    "reason": "task_exists",
                    "task_id": task_id,
                    "version": int(existing["current_version"]),
                }
            if str(payload.get("objective_original") or "") != str(existing.get("objective_original") or ""):
                # RT-03: an import may not rewrite the immutable objective of a task
                # that already exists, and it may not silently drop its history.
                raise ValueError("import_invalid: objective_rewrite")
            bundle_note = ""
        else:
            bundle_note = ""
            now = _now()
            self.store.upsert_task(
                {
                    "task_id": task_id,
                    "project": str(payload.get("project") or self.project),
                    "origin_session_id": "",
                    "title": str(payload.get("objective_original") or "")[:160],
                    "objective_original": str(payload.get("objective_original") or ""),
                    "status": "active",
                    "created_at": str(payload.get("created_at") or now),
                    "updated_at": now,
                    "current_version": 0,
                    "checkpoint_version": 0,
                    "metadata": {"imported_from": os.path.basename(path)},
                }
            )

        notes: list[str] = []
        if bundle_note:
            notes.append(bundle_note)
        outcome: CommitOutcome | None = None
        for _ in range(self._retry_max() + 1):
            task = self.store.get_task(task_id) or {}
            current = int(task.get("current_version") or 0)
            candidate = dict(payload)
            candidate["task_id"] = task_id
            candidate["version"] = current + 1
            candidate["updated_at"] = _now()
            result = self.store.commit_state(
                task_id=task_id,
                expected_version=current,
                payload=candidate,
                kind="handoff_import",
                reason=f"import from {os.path.basename(path)}",
                actor=actor,
                normalized=self._normalized(candidate),
            )
            if result.committed:
                fresh = self.store.read_state(task_id, result.version)
                state = _from_payload(fresh) if fresh is not None else candidate
                self._current_task_id = task_id
                self._current_state = state
                try:
                    self.mirror(state)
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"mirror_failed:{type(exc).__name__}")
                return {
                    "imported": True,
                    "task_id": task_id,
                    "version": result.version,
                    "replaced": bool(existing),
                    "notes": notes + self.mirror_notes,
                }
            if not result.conflict:
                outcome = CommitOutcome(False, current, None, False, False, [result.reason])
                break
            notes.append("cas_retry")
        reason = outcome.notes[0] if outcome else "import_conflicted"
        return {"imported": False, "reason": reason, "task_id": task_id, "notes": notes}

    # -- durable-memory bridge -------------------------------------------

    def _mirror_items(self, payload: Mapping[str, Any]) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for claim in payload.get("claims") or []:
            if str(_get(claim, "claim_type", "")) != "fact":
                continue
            text = str(_get(claim, "text", "") or "").strip()
            if text:
                items.append((f"fact:{_get(claim, 'id', '')}", text))
        for decision in payload.get("decisions") or []:
            text = str(_get(decision, "text", "") or "").strip()
            rationale = str(_get(decision, "rationale", "") or "").strip()
            if text:
                items.append(
                    (
                        f"decision:{_get(decision, 'id', '')}",
                        f"Decision: {text}" + (f" (rationale: {rationale})" if rationale else ""),
                    )
                )
        return items

    def mirror(self, state: Any) -> int:
        """Mirror new/changed facts+decisions into an optional MemoryStore.

        Best-effort by contract: failures are collected on ``self.mirror_notes``
        and never bubble up.  Returns the number of entries written.
        """
        self.mirror_notes = []
        if self.memory_store is None:
            return 0
        store_fn = getattr(self.memory_store, "store", None)
        if not callable(store_fn):
            self.mirror_notes.append("memory_store_has_no_store()")
            return 0
        payload = _to_payload(state)
        task_id = str(payload.get("task_id") or self._current_task_id)
        scope = str(self._cfg("mirror_scope", "task"))
        project = str(payload.get("project") or self.project or "")

        try:
            params = inspect.signature(store_fn).parameters
            accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):  # builtins / C callables
            params = {}
            accepts_kwargs = False

        written = 0
        for key, text in self._mirror_items(payload):
            fingerprint = _sha12(f"{task_id}|{key}|{text}")
            if fingerprint in self._mirrored:
                continue
            kwargs: dict[str, Any] = {}
            if accepts_kwargs or "scope" in params:
                kwargs["scope"] = scope
            if accepts_kwargs or "project" in params:
                kwargs["project"] = project
            if accepts_kwargs or "tags" in params:
                kwargs["tags"] = ["sssm", task_id]
            if accepts_kwargs or "metadata" in params:
                kwargs["metadata"] = {"sssm_task": task_id, "sssm_key": key}
            try:
                if kwargs:
                    try:
                        store_fn(text, **kwargs)
                    except TypeError:
                        store_fn(text)
                else:
                    store_fn(text)
            except Exception as exc:  # noqa: BLE001 - never fail the commit
                self.mirror_notes.append(f"mirror_error:{type(exc).__name__}")
                continue
            self._mirrored.add(fingerprint)
            written += 1
        return written

    # -- misc -------------------------------------------------------------

    def close(self) -> None:
        self.store.close()


def _as_plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _as_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_plain(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _as_plain(asdict(value))
    return value
