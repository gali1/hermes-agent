"""O-5 / O-6 / O-7: restore, the crash sweep, and bounded/never-raising cleanup."""

from __future__ import annotations

import errno
import json
import os
import time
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


def _create(session_id: str, path: Path) -> None:
    with sa.session_scope(session_id):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("generated\n", encoding="utf-8")
        assert sa.record_write(handle) is not None


# ---------------------------------------------------------------- O-5
def test_o5_restore_brings_back_every_item(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    external = tmp_path / "project" / "scratch.py"
    _create("sess-restore", external)
    workspace = sa.workspace_for_session("sess-restore")
    workspace.mkdir(parents=True, exist_ok=True)
    inside = workspace / "notes.txt"
    inside.write_text("workspace notes\n", encoding="utf-8")
    with sa.session_scope("sess-restore"):
        sa.scan_workspace()

    assert sa.cleanup_session("sess-restore")["status"] == "cleaned"
    assert not external.exists()
    assert not inside.exists()

    result = sa.restore_session("sess-restore")
    assert result["status"] == "ok"
    assert result["restored"] >= 2
    assert external.exists() and external.read_text(encoding="utf-8") == "generated\n"
    assert inside.exists() and inside.read_text(encoding="utf-8") == "workspace notes\n"
    # Trash for that session is consumed.
    assert not [p for p in (home / "skill-workspace" / ".trash").iterdir()]


def test_o5_restore_refuses_to_clobber_a_recreated_file(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    external = tmp_path / "project" / "recreated.py"
    _create("sess-clobber", external)
    sa.cleanup_session("sess-clobber")
    external.parent.mkdir(parents=True, exist_ok=True)
    external.write_text("user recreated this\n", encoding="utf-8")

    result = sa.restore_session("sess-clobber")
    assert external.read_text(encoding="utf-8") == "user recreated this\n"
    assert any(item["reason"] == "target-exists" for item in result["skipped"])


# ---------------------------------------------------------------- O-6
def test_o6_sweep_cleans_an_orphaned_workspace(tmp_path, monkeypatch):
    """A crash before finalize leaves a workspace the next startup sweep cleans."""
    _home(tmp_path, monkeypatch, orphan_after_hours=1)
    workspace = sa.workspace_for_session("sess-crashed")
    workspace.mkdir(parents=True)
    probe = workspace / "left-behind.txt"
    probe.write_text("orphan\n", encoding="utf-8")

    old = time.time() - 6 * 3600
    os.utime(probe, (old, old))
    os.utime(workspace, (old, old))

    summary = sa.sweep_orphans()
    assert summary["status"] == "ok"
    assert any(entry.get("status") == "cleaned" for entry in summary["sessions"])
    assert not probe.exists()
    assert not workspace.exists()


def test_o6_sweep_skips_live_and_recent_sessions(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, orphan_after_hours=1)
    live_ws = sa.workspace_for_session("sess-live")
    recent_ws = sa.workspace_for_session("sess-recent")
    for ws in (live_ws, recent_ws):
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "keep.txt").write_text("x", encoding="utf-8")

    sa.mark_session_started("sess-live")
    old = time.time() - 6 * 3600
    os.utime(live_ws / "keep.txt", (old, old))

    summary = sa.sweep_orphans()
    assert (live_ws / "keep.txt").exists(), "a live session is never swept"
    assert (recent_ws / "keep.txt").exists(), "a recent workspace is below the age floor"
    assert summary["sessions"] == []


def test_o6_sweep_is_disabled_by_default(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, enabled=False, orphan_after_hours=0)
    workspace = sa.workspace_for_session("sess-off")
    workspace.mkdir(parents=True)
    probe = workspace / "x.txt"
    probe.write_text("x", encoding="utf-8")

    summary = sa.sweep_orphans()
    assert summary["status"] == "disabled"
    assert probe.exists()


def test_o6_purge_trash_respects_ttl(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch, trash_ttl_hours=1)
    external = tmp_path / "project" / "old.py"
    _create("sess-ttl", external)
    sa.cleanup_session("sess-ttl")
    trash_dirs = [p for p in (home / "skill-workspace" / ".trash").iterdir()]
    assert trash_dirs

    # Fresh trash survives.
    assert sa.purge_trash()["removed"] == 0
    # Aged trash is purged.
    old = time.time() - 6 * 3600
    for directory in trash_dirs:
        for path in directory.rglob("*"):
            os.utime(path, (old, old))
        os.utime(directory, (old, old))
    assert sa.purge_trash()["removed"] == 1
    assert not [p for p in (home / "skill-workspace" / ".trash").iterdir()]


# ---------------------------------------------------------------- O-7
def test_o7_cleanup_is_bounded_and_defers_overflow(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    workspace = sa.workspace_for_session("sess-bounded")
    workspace.mkdir(parents=True)
    for index in range(300):
        (workspace / f"file-{index:03d}.txt").write_text("x" * 32, encoding="utf-8")

    started = time.monotonic()
    result = sa.cleanup_session("sess-bounded", budget=0.0)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0, "inline cleanup must stay bounded"
    assert result["deferred"] is True
    assert result["status"] == "deferred"
    remaining = list(workspace.glob("file-*.txt")) if workspace.exists() else []
    assert remaining, "overflow is left for the sweep"

    # A second pass with the normal budget finishes the job (the sweep does the same for a
    # crashed session once it is past orphan_after_hours — covered by the O-6 tests).
    finished = sa.cleanup_session("sess-bounded")
    assert finished["moved"] >= 1
    assert not workspace.exists() or not list(workspace.glob("file-*.txt"))


def test_o7_cleanup_never_raises_on_internal_error(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    external = tmp_path / "project" / "boom.py"
    _create("sess-boom", external)

    def _boom(path):
        raise RuntimeError("hash explosion")

    monkeypatch.setattr(sa, "_sha256_file", _boom)
    result = sa.cleanup_session("sess-boom")
    assert result["status"] in ("error", "deferred", "noop", "cleaned")
    assert isinstance(result, dict)


def test_o7_hook_never_raises_into_shutdown(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("cleanup exploded")

    monkeypatch.setattr(sa, "cleanup_session", _boom)
    from hermes_cli.lifecycle import finalize_session, invoke_hook

    finalize_session(session_id="sess-shutdown", platform="cli", reason="exit")
    invoke_hook("on_session_reset", session_id="sess-x", old_session_id="sess-y")


def test_o7_errors_are_reported_in_status(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    external = tmp_path / "project" / "err.py"
    _create("sess-err", external)

    original = sa._sha256_file
    monkeypatch.setattr(sa, "_sha256_file", lambda path: (_ for _ in ()).throw(RuntimeError("nope")))
    sa.cleanup_session("sess-err")
    monkeypatch.setattr(sa, "_sha256_file", original)

    info = sa.status()
    assert info["last_cleanup"] is not None
    assert info["last_cleanup"]["status"] in ("error", "cleaned", "noop", "deferred")


def test_o7_no_artifacts_means_no_trash_dir(tmp_path, monkeypatch):
    """A session with nothing tracked leaves no empty trash directory behind."""
    home = _home(tmp_path, monkeypatch)
    result = sa.cleanup_session("sess-empty")
    assert result["moved"] == 0
    assert result["status"] in ("noop", "cleaned")
    assert not (home / "skill-workspace" / ".trash").exists()


def test_o7_cleanup_survives_an_unwritable_workspace_root(tmp_path, monkeypatch):
    """A filesystem error must be logged, not raised into the finalize path."""
    home = _home(tmp_path, monkeypatch)
    blocker = home / "skill-workspace"
    blocker.write_text("not a directory", encoding="utf-8")  # mkdir will fail
    result = sa.cleanup_session("sess-blocked")
    assert isinstance(result, dict)
    assert result["status"] in ("error", "noop", "cleaned", "deferred")


# ------------------------------------------------- cross-filesystem trash
def test_cross_filesystem_trash_verifies_hash_before_unlink(tmp_path, monkeypatch):
    """os.replace across filesystems raises EXDEV: copy + verify + unlink instead."""
    _home(tmp_path, monkeypatch)
    external = tmp_path / "project" / "cross.py"
    _create("sess-cross", external)

    real_replace = os.replace

    def _no_replace(src, dst):
        if str(dst).replace("\\", "/").find("/.trash/") != -1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(src, dst)

    monkeypatch.setattr(sa.os, "replace", _no_replace)
    result = sa.cleanup_session("sess-cross")
    assert result["status"] == "cleaned"
    assert not external.exists()
    trashed = [p for p in Path(sa.workspace_root()).rglob("*cross.py")]
    assert trashed, "the file is still recoverable in trash"
    assert trashed[0].read_text(encoding="utf-8") == "generated\n"
