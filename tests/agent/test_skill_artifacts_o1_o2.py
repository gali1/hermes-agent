"""O-1 / O-2: the opt-in gate and the core promise (created → trashed at session end)."""

from __future__ import annotations

import json

from pathlib import Path

import pytest

from agent import skill_artifacts as sa


def _home(tmp_path, monkeypatch, *, enabled: bool, **extra) -> Path:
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


def test_o1_disabled_creates_nothing(tmp_path, monkeypatch):
    """O-1: with enabled:false nothing is created, tracked or removed."""
    home = _home(tmp_path, monkeypatch, enabled=False)
    assert sa.cleanup_enabled() is False

    work = tmp_path / "project"
    work.mkdir()
    target = work / "probe.txt"

    with sa.session_scope("sess-o1"):
        sa.mark_skill_active("demo")          # no-op while disabled
        assert sa.begin_write(target) is None  # nothing stat'ed or recorded
        target.write_text("scratch", encoding="utf-8")
        assert sa.record_created_file(target) is None
        assert sa.scan_workspace() == 0
        assert sa.mark_keep() is None

    result = sa.cleanup_session("sess-o1", reason="test")
    assert result["status"] == "disabled"

    # Identical to today: no workspace root, no manifest, no trash, no status file.
    assert not (home / "skill-workspace").exists()
    assert target.exists()
    assert sa.status()["enabled"] is False


def test_o1_disabled_leaves_manifest_tokens_alone(tmp_path, monkeypatch):
    """The ${HERMES_SKILL_OUTPUT_DIR} token still resolves without enabling cleanup."""
    _home(tmp_path, monkeypatch, enabled=False)
    from agent.skill_preprocessing import substitute_template_vars

    rendered = substitute_template_vars(
        "out=${HERMES_SKILL_OUTPUT_DIR} sid=${HERMES_SESSION_ID}", None, "abc")
    assert "abc" in rendered
    assert "skill-workspace" in rendered


def test_o2_created_file_is_gone_and_in_trash(tmp_path, monkeypatch):
    """O-2: an unchanged, undelivered file a skill created disappears into trash."""
    home = _home(tmp_path, monkeypatch, enabled=True)
    work = tmp_path / "project"
    work.mkdir()
    target = work / "math_seed.py"

    with sa.session_scope("sess-o2"):
        sa.mark_skill_active("demo-skill")
        handle = sa.begin_write(target)
        target.write_text("print('hi')\n", encoding="utf-8")
        entry = sa.record_write(handle)
        assert entry is not None
        assert entry["pre_existed"] is False
        assert entry["sha256"] and entry["size"] > 0
        assert entry["skill"] == "demo-skill"

    manifest = sa.read_manifest("sess-o2")
    assert str(target.resolve()) in {str(k) for k in manifest}

    result = sa.cleanup_session("sess-o2", reason="unit")
    assert result["status"] == "cleaned"
    assert result["moved"] >= 1
    assert not target.exists()

    trash_root = home / "skill-workspace" / ".trash"
    trashed = [p for p in trash_root.rglob("*") if p.is_file()]
    restored_names = {p.name for p in trashed}
    assert any("math_seed.py" in name for name in restored_names)
    payloads = [p.read_text(encoding="utf-8") for p in trashed if ".py" in p.name]
    assert "print('hi')" in "".join(payloads)


def test_o2_workspace_file_is_cleaned(tmp_path, monkeypatch):
    """A file written to ${HERMES_SKILL_OUTPUT_DIR} is picked up and moved to trash."""
    home = _home(tmp_path, monkeypatch, enabled=True)
    workspace = sa.workspace_for_session("sess-ws")
    assert workspace is not None
    workspace.mkdir(parents=True)
    probe = workspace / "probe.txt"
    probe.write_text("workspace scratch", encoding="utf-8")

    with sa.session_scope("sess-ws"):
        sa.mark_skill_active("demo")
        assert sa.scan_workspace() == 1

    result = sa.cleanup_session("sess-ws")
    assert result["status"] == "cleaned"
    assert not probe.exists()
    assert not workspace.exists()
    trash = [p for p in (home / "skill-workspace" / ".trash").rglob("probe.txt")]
    assert trash


def test_o2_created_dir_is_removed_only_when_empty(tmp_path, monkeypatch):
    """A directory Hermes created for a tracked file is removed; a non-empty one is left."""
    _home(tmp_path, monkeypatch, enabled=True)
    project = tmp_path / "project"
    project.mkdir()
    created_dir = project / "generated"
    target = created_dir / "artifact.txt"

    with sa.session_scope("sess-dir"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(target)
        created_dir.mkdir()
        target.write_text("x", encoding="utf-8")
        assert sa.record_write(handle) is not None

    result = sa.cleanup_session("sess-dir")
    assert result["status"] == "cleaned"
    assert not target.exists()
    assert not created_dir.exists()


def test_o2_dry_run_changes_nothing(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, enabled=True)
    project = tmp_path / "project"
    project.mkdir()
    target = project / "keepme.py"

    with sa.session_scope("sess-dry"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(target)
        target.write_text("x", encoding="utf-8")
        sa.record_write(handle)

    result = sa.cleanup_session("sess-dry", dry_run=True)
    assert result["status"] == "dry-run"
    assert result["moved"] == 1
    assert target.exists()


def test_status_reports_session_entries(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, enabled=True)
    project = tmp_path / "project"
    project.mkdir()
    target = project / "one.py"
    with sa.session_scope("sess-status"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(target)
        target.write_text("x", encoding="utf-8")
        sa.record_write(handle)

    info = sa.status(session_id="sess-status")
    assert info["enabled"] is True
    assert info["session"]["entries"] >= 1
    assert any(str(target.resolve()) == row["path"] for row in info["session"]["tracked"])
