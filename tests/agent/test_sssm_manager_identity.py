"""D-8: task identity lives above the session.

The defect was that a task was found by the conversation that created it
(``session_id``) and, when that failed, by "newest task of any session".  These
tests pin the replacement contract: identity is ``project_key`` + ``user_key``,
an explicit id always wins, and a session id is recorded but never searched.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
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


def _manager(tmp: Path):
    store_mod = _mod("agent.sssm.store")
    manager_mod = _mod("agent.sssm.manager")
    store = store_mod.SSSMStore(str(tmp / "sssm.db"))
    store.open()
    return manager_mod.SemanticStateManager(store), store


def _set_row(store, task_id: str, **overrides) -> dict:
    """Rewrite a task row (status/updated_at) without touching its state."""
    row = dict(store.get_task(task_id))
    row.update(overrides)
    store.upsert_task(row)
    return dict(store.get_task(task_id))


# ---------------------------------------------------------------------------
# project_key
# ---------------------------------------------------------------------------


def test_project_key_is_lowercased_forward_slashed_and_unslashed(tmp_path: Path):
    manager_mod = _mod("agent.sssm.manager")
    spelled_directly = manager_mod.project_key(str(tmp_path), strategy="cwd")
    spelled_oddly = manager_mod.project_key(str(tmp_path) + "/", strategy="cwd")
    spelled_backslashed = manager_mod.project_key(str(tmp_path) + "\\", strategy="cwd")

    assert spelled_directly == spelled_oddly == spelled_backslashed
    assert spelled_directly == spelled_directly.lower()
    assert "\\" not in spelled_directly
    assert not spelled_directly.endswith("/")
    assert spelled_directly.endswith(tmp_path.name.lower())


def test_project_key_prefers_git_root_over_the_subdirectory(tmp_path: Path):
    if shutil.which("git") is None:  # pragma: no cover - git is present on this host
        return
    manager_mod = _mod("agent.sssm.manager")
    repo = tmp_path / "Repo Root"
    nested = repo / "agent" / "sssm"
    nested.mkdir(parents=True)
    init = subprocess.run(
        ["git", "init", "-q", str(repo)], capture_output=True, text=True, check=False
    )
    if init.returncode != 0:  # pragma: no cover - environment without usable git
        return

    assert manager_mod.project_key(str(nested)) == manager_mod.project_key(str(repo))
    assert manager_mod.project_key(str(nested), strategy="cwd") != manager_mod.project_key(str(repo))


def test_project_key_none_strategy_disables_identity(tmp_path: Path):
    manager_mod = _mod("agent.sssm.manager")
    assert manager_mod.project_key(str(tmp_path), strategy="none") == ""


# ---------------------------------------------------------------------------
# resolve_task
# ---------------------------------------------------------------------------


def test_new_session_with_same_project_resumes_the_task(tmp_path: Path):
    manager, store = _manager(tmp_path)
    first = manager.resolve_task(
        "c:/work/alpha", "alice", session_id="sess-1", objective="ship D-8"
    )
    assert re.fullmatch(r"[0-9a-f]{12}", first.task_id)

    second = manager.resolve_task("c:/work/alpha", "alice", session_id="sess-2")
    assert second.task_id == first.task_id
    assert second.objective_current == "ship D-8"  # never overwritten
    assert second.version == 1

    row = store.get_task(first.task_id)
    assert row["origin_session_id"] == "sess-1"
    metadata = json.loads(row["metadata"])
    assert "sess-2" in metadata["resume_sessions"]
    assert metadata["user_key"] == "alice"


def test_a_different_project_does_not_resume_the_task(tmp_path: Path):
    manager, store = _manager(tmp_path)
    alpha = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="alpha work")

    beta = manager.resolve_task("c:/work/beta", "alice", session_id="s2", objective="beta work")

    assert beta.task_id != alpha.task_id
    assert beta.objective_current == "beta work"
    assert store.get_task(alpha.task_id)["project"] == "c:/work/alpha"
    assert [row["task_id"] for row in manager.list_active("c:/work/alpha")] == [alpha.task_id]


def test_another_user_in_the_same_project_does_not_resume(tmp_path: Path):
    manager, _ = _manager(tmp_path)
    mine = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="alice work")

    theirs = manager.resolve_task("c:/work/alpha", "bob", session_id="s2", objective="bob work")

    assert theirs.task_id != mine.task_id
    assert theirs.objective_current == "bob work"


def test_explicit_task_id_wins_over_project_and_user(tmp_path: Path):
    manager, _ = _manager(tmp_path)
    manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="alpha")
    other = manager.resolve_task("c:/work/beta", "bob", session_id="s2", objective="beta")

    picked = manager.resolve_task(
        "c:/work/alpha", "alice", explicit_task_id=other.task_id, session_id="s3"
    )

    assert picked.task_id == other.task_id
    assert picked.objective_current == "beta"


def test_an_unknown_explicit_task_id_falls_through_to_resolution(tmp_path: Path):
    manager, _ = _manager(tmp_path)
    real = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="alpha")

    picked = manager.resolve_task(
        "c:/work/alpha", "alice", explicit_task_id="ffffffffffff", session_id="s2"
    )

    assert picked.task_id == real.task_id


def test_session_id_is_recorded_but_never_used_to_find_a_task(tmp_path: Path):
    manager, _ = _manager(tmp_path)
    known = manager.resolve_task("c:/work/alpha", "alice", session_id="sess-1", objective="alpha")

    # Same session, but no project and no user: the old code would have resumed
    # by session (or by "newest task of any session").  Rule 5 must mint anew.
    fresh = manager.resolve_task("", "", session_id="sess-1")

    assert fresh.task_id != known.task_id
    assert len(manager.list_active()) == 2


def test_newest_active_task_wins_before_creation(tmp_path: Path):
    manager, store = _manager(tmp_path)
    older = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="older")
    _set_row(store, older.task_id, status="paused")
    newer = manager.resolve_task("c:/work/alpha", "alice", session_id="s2", objective="newer")

    _set_row(store, older.task_id, status="active", updated_at="2026-01-01T00:00:00Z")
    _set_row(store, newer.task_id, status="active", updated_at="2026-06-01T00:00:00Z")
    picked = manager.resolve_task("c:/work/alpha", "alice", session_id="s3")

    assert picked.task_id == newer.task_id
    assert picked.task_id != older.task_id


def test_archived_tasks_are_not_active(tmp_path: Path):
    manager, store = _manager(tmp_path)
    done = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="done")
    _set_row(store, done.task_id, status="archived")

    assert manager.list_active() == []
    replacement = manager.resolve_task("c:/work/alpha", "alice", session_id="s2", objective="next")
    assert replacement.task_id != done.task_id


def test_list_active_filters_and_limits(tmp_path: Path):
    manager, store = _manager(tmp_path)
    one = manager.resolve_task("c:/work/alpha", "alice", session_id="s1", objective="one")
    _set_row(store, one.task_id, status="paused")
    two = manager.resolve_task("c:/work/alpha", "alice", session_id="s2", objective="two")
    three = manager.resolve_task("c:/work/beta", "bob", session_id="s3", objective="three")
    _set_row(store, one.task_id, status="active")
    _set_row(store, one.task_id, updated_at="2026-01-01T00:00:00Z")
    _set_row(store, two.task_id, updated_at="2026-02-01T00:00:00Z")
    _set_row(store, three.task_id, updated_at="2026-03-01T00:00:00Z")

    assert [row["task_id"] for row in manager.list_active()] == [
        three.task_id,
        two.task_id,
        one.task_id,
    ]
    assert [row["task_id"] for row in manager.list_active("c:/work/alpha")] == [
        two.task_id,
        one.task_id,
    ]
    assert [row["task_id"] for row in manager.list_active("c:/work/alpha", "alice", limit=1)] == [
        two.task_id
    ]
    assert manager.list_active("c:/nowhere") == []
    assert all(row["status"] == "active" for row in manager.list_active())


# ---------------------------------------------------------------------------
# legacy surface must keep working
# ---------------------------------------------------------------------------


def test_load_or_create_keeps_its_session_scoped_semantics(tmp_path: Path):
    manager, _ = _manager(tmp_path)
    first = manager.load_or_create(session_id="legacy-1", objective="legacy task")
    again = manager.load_or_create(session_id="legacy-1", objective="legacy task")
    elsewhere = manager.load_or_create(session_id="legacy-2", objective="other")

    assert first.task_id == again.task_id
    assert elsewhere.task_id != first.task_id
    assert first.objective_current == "legacy task"
