"""O-3 / O-4: cleanup only at a true session boundary, and the never-remove rules."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from agent import skill_artifacts as sa


def _home(tmp_path, monkeypatch, *, enabled: bool = True, **extra) -> Path:
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    section = {"enabled": enabled, **extra}
    (home / "config.yaml").write_text(
        "skills:\n  session_cleanup:\n" + "".join(
            f"    {key}: {json.dumps(value)}\n" for key, value in section.items()),
        encoding="utf-8")
    sa.reset_cache()
    sa.set_keep_all(False)
    return home


def _create(session_id: str, path: Path, *, skill: str = "demo") -> dict:
    """Write *path* the way write_file does: stat before, record after."""
    with sa.session_scope(session_id):
        sa.mark_skill_active(skill)
        handle = sa.begin_write(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("generated\n", encoding="utf-8")
        entry = sa.record_write(handle)
    assert entry is not None, "file should have been tracked"
    return entry


# ---------------------------------------------------------------- O-3
def test_o3_per_turn_session_end_cleans_nothing(tmp_path, monkeypatch):
    """on_session_end fires every turn: it must never trigger cleanup."""
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "scratch.py"
    _create("sess-turn", target)

    from hermes_cli.lifecycle import invoke_hook

    invoke_hook("on_session_end", session_id="sess-turn", turn_id="t1", completed=True)
    invoke_hook("on_session_end", session_id="sess-turn", turn_id="t2", completed=True)
    assert target.exists(), "a turn boundary must not clean skill artifacts"

    # The real boundary does clean.
    invoke_hook("on_session_finalize", session_id="sess-turn", platform="cli", reason="exit")
    assert not target.exists()


def test_o3_session_finalize_is_idempotent(tmp_path, monkeypatch):
    """Gateway expiry / CLI exit can both fire: the second pass must move nothing more."""
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "once.py"
    _create("sess-once", target)

    from hermes_cli.lifecycle import finalize_session

    finalize_session(session_id="sess-once", platform="cli", reason="exit")
    assert not target.exists()
    second = sa.cleanup_session("sess-once", reason="again")
    assert second["moved"] == 0
    assert second["status"] in ("noop", "cleaned", "deferred")


def test_o3_session_reset_cleans_the_ending_session(tmp_path, monkeypatch):
    """/new fires on_session_reset with the OLD session id; that session's files go."""
    _home(tmp_path, monkeypatch)
    old_target = tmp_path / "project" / "old.py"
    _create("sess-old", old_target)

    from hermes_cli.lifecycle import invoke_hook

    invoke_hook("on_session_reset", session_id="sess-new", old_session_id="sess-old",
                reason="new_session", platform="cli")
    assert not old_target.exists()


def test_o3_reset_never_touches_the_new_session(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    new_target = tmp_path / "project" / "new.py"
    _create("sess-newer", new_target)

    from hermes_cli.lifecycle import invoke_hook

    invoke_hook("on_session_reset", session_id="sess-newer", old_session_id="sess-gone",
                reason="new_session")
    assert new_target.exists()


def test_o3_concurrent_sessions_do_not_touch_each_other(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    first = tmp_path / "project" / "first.py"
    second = tmp_path / "project" / "second.py"
    _create("sess-a", first, skill="skill-a")
    _create("sess-b", second, skill="skill-b")

    sa.cleanup_session("sess-a")
    assert not first.exists()
    assert second.exists()


# ---------------------------------------------------------------- O-4
def test_o4_pre_existing_file_is_never_tracked(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    existing = tmp_path / "project" / "user_file.py"
    existing.parent.mkdir(parents=True)
    existing.write_text("user content\n", encoding="utf-8")

    with sa.session_scope("sess-existing"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(existing)          # stat: it already existed
        existing.write_text("user content + edit\n", encoding="utf-8")
        assert sa.record_write(handle) is None

    result = sa.cleanup_session("sess-existing")
    assert existing.exists()
    assert existing.read_text(encoding="utf-8") == "user content + edit\n"
    assert result["moved"] == 0


def test_o4_modified_file_is_kept_by_hash(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "edited.py"
    _create("sess-hash", target)
    target.write_text("user edited this after creation\n", encoding="utf-8")

    result = sa.cleanup_session("sess-hash")
    assert target.exists()
    assert any(item["reason"] == "hash-mismatch" for item in result["skipped"])


def test_o4_delivered_file_is_kept(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "report.pdf"
    _create("sess-delivered", target)

    with sa.session_scope("sess-delivered"):
        assert sa.record_delivered([target]) == 1

    result = sa.cleanup_session("sess-delivered")
    assert target.exists()
    assert any(item["reason"] == "delivered" for item in result["skipped"])


def test_o4_keep_marker_keeps_everything(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "kept.py"
    _create("sess-keep", target)
    with sa.session_scope("sess-keep"):
        assert sa.mark_keep()

    result = sa.cleanup_session("sess-keep")
    assert result["status"] == "kept"
    assert target.exists()


def test_o4_keep_all_flag_keeps_everything(tmp_path, monkeypatch):
    """``--keep-skill-artifacts`` (process latch) suppresses cleanup entirely."""
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "flagkept.py"
    _create("sess-keepall", target)
    sa.set_keep_all(True)
    try:
        result = sa.cleanup_session("sess-keepall")
    finally:
        sa.set_keep_all(False)
    assert result["status"] == "kept"
    assert target.exists()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True, text=True, timeout=60)


def test_o4_git_tracked_file_is_kept(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    tracked = repo / "tracked.py"
    tracked.write_text("committed\n", encoding="utf-8")
    _git(repo, "add", "tracked.py")
    _git(repo, "commit", "-q", "-m", "add tracked")

    with sa.session_scope("sess-git"):
        sa.mark_skill_active("demo")
        assert sa.record_created_file(tracked) is not None

    result = sa.cleanup_session("sess-git")
    assert tracked.exists()
    assert any(item["reason"] == "git-tracked" for item in result["skipped"])


def test_o4_protected_paths_config_is_respected(tmp_path, monkeypatch):
    work = tmp_path / "safe-zone"
    work.mkdir()
    _home(tmp_path, monkeypatch, protected_paths=[str(work)])
    target = work / "generated.py"
    _create("sess-protected", target)

    result = sa.cleanup_session("sess-protected")
    assert target.exists()
    assert any(item["reason"] == "protected-path" for item in result["skipped"])


def test_o4_skills_directory_is_never_touched(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    skill_file = home / "skills" / "demo" / "generated.py"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("skill content\n", encoding="utf-8")

    with sa.session_scope("sess-skills"):
        sa.mark_skill_active("demo")
        assert sa.record_created_file(skill_file) is not None

    result = sa.cleanup_session("sess-skills")
    assert skill_file.exists()
    assert result["moved"] == 0


def test_o4_workspace_with_delivered_file_keeps_that_file(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    workspace = sa.workspace_for_session("sess-ws-delivered")
    workspace.mkdir(parents=True)
    delivered = workspace / "chart.png"
    delivered.write_text("png", encoding="utf-8")
    scratch = workspace / "tmp.bin"
    scratch.write_text("tmp", encoding="utf-8")

    with sa.session_scope("sess-ws-delivered"):
        sa.mark_skill_active("demo")
        sa.scan_workspace()
        sa.record_delivered([delivered])

    sa.cleanup_session("sess-ws-delivered")
    assert delivered.exists()
    assert not scratch.exists()
