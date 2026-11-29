"""Tool integration: write_file / patch record created files; terminal snapshots record outputs."""

from __future__ import annotations

import hashlib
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
    # The tools resolve their own cwd/env caches; keep the session id in the env too so a
    # worker thread that cannot see the ContextVar still resolves the same session.
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-tools")
    return home


TASK = "skill-artifacts-tools-test"


class _FakeWriteResult:
    """Minimal stand-in for ShellFileOperations' result object."""

    def __init__(self, path: Path, content: str):
        self.path = path
        self.content = content
        self._content_sha256 = None
        # ``PatchResult._writes`` shape: (path, read_sha, written_sha) per written file.
        self._writes = ((str(path), "", hashlib.sha256(content.encode("utf-8")).hexdigest()),)

    def to_dict(self):
        return {"success": True, "path": str(self.path), "bytes": len(self.content.encode("utf-8"))}


class _FakeFileOps:
    """Writes to disk without the shell-session/SessionDB machinery the real ops layer builds."""

    def __init__(self):
        self.written: list[Path] = []

    def write_file(self, path, content):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self.written.append(target)
        return _FakeWriteResult(target, content)

    def patch_v4a(self, patch):
        added: list[Path] = []
        current: Path | None = None
        lines: list[str] = []
        for raw in str(patch).splitlines():
            if raw.startswith("*** Add File:"):
                current = Path(raw.split(":", 1)[1].strip())
                lines = []
            elif raw.startswith("*** ") and current is not None:
                current.parent.mkdir(parents=True, exist_ok=True)
                current.write_text("\n".join(lines) + "\n", encoding="utf-8")
                added.append(current)
                current = None
            elif current is not None and raw.startswith("+"):
                lines.append(raw[1:])
        if current is not None:
            current.parent.mkdir(parents=True, exist_ok=True)
            current.write_text("\n".join(lines) + "\n", encoding="utf-8")
            added.append(current)
        result = _FakeWriteResult(added[0] if added else Path("."), "")
        result._writes = tuple(
            (str(p), "", hashlib.sha256(p.read_bytes()).hexdigest()) for p in added)
        return result


@pytest.fixture
def fake_ops(monkeypatch):
    from tools import file_tools

    ops = _FakeFileOps()
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
    return ops


def test_write_file_records_a_created_file(tmp_path, monkeypatch, fake_ops):
    _home(tmp_path, monkeypatch)
    from tools.file_tools import write_file_tool

    target = tmp_path / "project" / "created.py"
    with sa.session_scope("sess-tools"):
        sa.mark_skill_active("demo")
        result = json.loads(write_file_tool(
            str(target), "print('x')\n", task_id=TASK, session_id="sess-tools"))
    assert result.get("error") is None, result

    manifest = sa.read_manifest("sess-tools")
    assert str(target.resolve()) in manifest
    entry = manifest[str(target.resolve())]
    assert entry["pre_existed"] is False
    assert entry["skill"] == "demo"

    sa.cleanup_session("sess-tools")
    assert not target.exists()


def test_write_file_does_not_record_an_existing_file(tmp_path, monkeypatch, fake_ops):
    _home(tmp_path, monkeypatch)
    from tools.file_tools import write_file_tool

    target = tmp_path / "project" / "existing.py"
    target.parent.mkdir(parents=True)
    target.write_text("original\n", encoding="utf-8")

    with sa.session_scope("sess-tools"):
        sa.mark_skill_active("demo")
        # The stale-overwrite guard may refuse (the task never read this file); whatever the
        # outcome, a pre-existing file must never enter the manifest.
        write_file_tool(str(target), "replaced\n", task_id=TASK, session_id="sess-tools")
    assert str(target.resolve()) not in sa.read_manifest("sess-tools")

    sa.cleanup_session("sess-tools")
    assert target.exists()


def test_patch_v4a_add_file_records_a_created_file(tmp_path, monkeypatch, fake_ops):
    _home(tmp_path, monkeypatch)
    from tools.file_tools import patch_tool

    target = tmp_path / "project" / "added.py"
    target.parent.mkdir(parents=True)
    patch = (
        "*** Begin Patch\n"
        f"*** Add File: {target}\n"
        "+print('added')\n"
        "*** End Patch\n"
    )
    with sa.session_scope("sess-tools"):
        sa.mark_skill_active("demo")
        result = json.loads(patch_tool(mode="patch", patch=patch, task_id=TASK,
                                       session_id="sess-tools"))
    assert not result.get("error"), result

    manifest = sa.read_manifest("sess-tools")
    assert str(target.resolve()) in manifest


def test_terminal_snapshot_records_new_files_in_temp(tmp_path, monkeypatch):
    """The before/after listing records files a command created in cwd / a named temp dir."""
    _home(tmp_path, monkeypatch)
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    with sa.session_scope("sess-tools"):
        sa.mark_skill_active("demo")
        snapshot = sa.begin_process_output_snapshot([str(workdir)])
        assert snapshot is not None
        created = workdir / "from_terminal.txt"
        created.write_text("hi", encoding="utf-8")
        recorded = sa.end_process_output_snapshot(snapshot)

    assert str(created.resolve()) in {str(Path(p).resolve()) for p in recorded}
    assert str(created.resolve()) in sa.read_manifest("sess-tools")


def test_terminal_snapshot_is_inert_without_an_active_skill(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    with sa.session_scope("sess-tools"):
        assert sa.begin_process_output_snapshot([str(workdir)]) is None


def test_terminal_snapshot_is_inert_when_disabled(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, enabled=False)
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    with sa.session_scope("sess-tools"):
        sa.mark_skill_active("demo")
        assert sa.begin_process_output_snapshot([str(workdir)]) is None
        assert sa.end_process_output_snapshot(None) == []


def test_command_scan_dirs_picks_temp_paths_only(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    temp_dir = Path(os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp")
    if not temp_dir.is_dir():
        pytest.skip("no temp dir")
    command = f"echo hi > {temp_dir / 'hermes-probe.txt'}"
    dirs = sa.command_scan_dirs(command)
    assert dirs, "the temp path named in the command should be scanned"
    assert all(os.path.isdir(d) for d in dirs)
    assert sa.command_scan_dirs("echo project/out.txt") == []


def test_execute_code_child_env_carries_the_workspace(tmp_path, monkeypatch):
    """``_build_child_env`` (execute_code kernels) carries HERMES_SKILL_OUTPUT_DIR."""
    _home(tmp_path, monkeypatch)
    from tools.code_execution_env import _build_child_env

    with sa.session_scope("sess-tools"):
        env = _build_child_env(rpc_endpoint="tcp://127.0.0.1:1", rpc_token="tok",
                               tmpdir=str(tmp_path), child_python=os.sys.executable)
    assert env["HERMES_SKILL_OUTPUT_DIR"] == str(sa.workspace_for_session("sess-tools"))
