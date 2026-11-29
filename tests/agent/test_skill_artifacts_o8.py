"""O-8: symlinks and '..' can never make cleanup touch anything outside the allowed roots."""

from __future__ import annotations

import json
import os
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


def _write_manifest(session_id: str, entries: list[dict]) -> Path:
    ws = sa.workspace_for_session(session_id)
    ws.mkdir(parents=True, exist_ok=True)
    path = ws / sa.MANIFEST_NAME
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    return ws


def _symlink_or_skip(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(str(target), str(link), target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:  # Windows without developer mode
        pytest.skip(f"symlinks unavailable: {exc}")


def test_o8_session_id_traversal_stays_inside_the_root(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()

    for hostile in ("../../outside", "..\\..\\outside", "/etc", "C:/Windows", ".."):
        ws = sa.workspace_for_session(hostile)
        if ws is None:
            continue
        root = (home / "skill-workspace").resolve()
        assert str(ws.resolve()).startswith(str(root)), f"{hostile!r} escaped the workspace root"


def test_o8_manifest_traversal_entry_is_refused(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("do not delete", encoding="utf-8")

    hostile_path = str(tmp_path / "project" / ".." / ".." / "outside" / "secret.txt")
    _write_manifest("sess-dotdot", [{
        "path": hostile_path, "session": "sess-dotdot", "skill": "demo",
        "created_at": "2026-01-01T00:00:00+00:00", "size": 12,
        "sha256": sa._sha256_file(secret), "pre_existed": False, "kind": "file",
    }])

    result = sa.cleanup_session("sess-dotdot")
    assert secret.exists()
    assert result["moved"] == 0
    assert result["skipped"], "the traversal entry must be refused with a reason"


def test_o8_symlinked_parent_is_refused(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    victim = real_dir / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    link_dir = tmp_path / "project"
    link_dir.mkdir()
    _symlink_or_skip(real_dir, link_dir / "linked", directory=True)

    via_link = link_dir / "linked" / "victim.txt"
    _write_manifest("sess-link", [{
        "path": str(via_link), "session": "sess-link", "skill": "demo",
        "created_at": "2026-01-01T00:00:00+00:00", "size": 7,
        "sha256": sa._sha256_file(victim), "pre_existed": False, "kind": "file",
    }])

    result = sa.cleanup_session("sess-link")
    assert victim.exists(), "a symlinked parent must never be followed"
    assert result["moved"] == 0


def test_o8_symlink_inside_workspace_does_not_delete_its_target(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "precious.txt"
    target.write_text("precious", encoding="utf-8")

    ws = sa.workspace_for_session("sess-ws-link")
    ws.mkdir(parents=True)
    link = ws / "shortcut.txt"
    _symlink_or_skip(target, link)

    result = sa.cleanup_session("sess-ws-link")
    assert target.exists(), "the symlink target is never touched"
    assert target.read_text(encoding="utf-8") == "precious"
    assert not link.exists(), "the link itself is moved, not followed"
    assert result["moved"] >= 1


def test_o8_workspace_symlinked_root_is_not_walked(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("keep", encoding="utf-8")

    root = home / "skill-workspace"
    root.mkdir(parents=True)
    _symlink_or_skip(outside, root / "sess-linked", directory=True)

    result = sa.cleanup_session("sess-linked")
    assert victim.exists()
    assert result["moved"] == 0


def test_o8_delivered_marker_cannot_be_forged_by_a_dotdot_path(tmp_path, monkeypatch):
    """A '..' path that resolves to a real file is still refused before any action."""
    _home(tmp_path, monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    victim = project / "victim.txt"
    victim.write_text("keep", encoding="utf-8")

    hostile = str(project / "sub" / ".." / "victim.txt")
    _write_manifest("sess-forged", [{
        "path": hostile, "session": "sess-forged", "skill": "demo",
        "created_at": "2026-01-01T00:00:00+00:00", "size": 4,
        "sha256": sa._sha256_file(victim), "pre_existed": False, "kind": "file",
    }])
    sa.cleanup_session("sess-forged")
    assert victim.exists()
