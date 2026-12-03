"""O-9: nothing existing was removed — registry, hooks, config keys, templates, CLI surface.

Plus the integration points: ``HERMES_SKILL_OUTPUT_DIR`` in child envs, the ``hermes skills
cleanup`` CLI actions, the doctor section and the slash-command registry entry.
"""

from __future__ import annotations

import argparse
import json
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


# ---------------------------------------------------------------- O-9
def test_o9_legacy_template_tokens_still_resolve():
    from agent.skill_preprocessing import substitute_template_vars

    skill_dir = Path("/tmp/skill")
    rendered = substitute_template_vars(
        "dir=${HERMES_SKILL_DIR} sid=${HERMES_SESSION_ID} out=${HERMES_SKILL_OUTPUT_DIR}",
        skill_dir, "sid-1")
    assert str(skill_dir) in rendered
    assert "sid-1" in rendered
    assert "${HERMES_SKILL_DIR}" not in rendered


def test_o9_plugin_hooks_are_all_still_valid():
    from hermes_cli.plugins import VALID_HOOKS

    for hook in ("on_session_start", "on_session_end", "on_session_finalize", "on_session_reset",
                 "pre_tool_call", "post_tool_call", "transform_tool_result", "pre_llm_call"):
        assert hook in VALID_HOOKS


def test_o9_existing_skill_config_keys_survive():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    skills = DEFAULT_CONFIG["skills"]
    for key in ("external_dirs", "create_dir", "project_discovery", "trusted_project_dirs",
                "auto_load", "template_vars", "inline_shell", "inline_shell_timeout",
                "guard_agent_created", "tier1_advisory", "write_approval", "ledger",
                "ledger_max_bytes"):
        assert key in skills, f"skills.{key} disappeared"
    cleanup = skills["session_cleanup"]
    assert cleanup["enabled"] is False
    assert cleanup["mode"] == "trash"
    assert cleanup["trash_ttl_hours"] == 24
    assert cleanup["orphan_after_hours"] == 12
    assert cleanup["track_outside_workspace"] is True
    assert cleanup["protected_paths"] == []


def test_o9_slash_registry_keeps_existing_commands():
    from hermes_cli.commands import resolve_command

    for name in ("new", "skills", "compress", "rollback", "stop", "help", "model", "bundles"):
        assert resolve_command(name) is not None, f"/{name} disappeared"
    assert resolve_command("keep-artifacts") is not None
    assert resolve_command("keep-artifacts").cli_only is True


def test_o9_top_level_flags_still_parse():
    from hermes_cli._parser import build_top_level_parser

    parser, _subparsers, _chat = build_top_level_parser()
    ns = parser.parse_args(["--keep-skill-artifacts", "--yolo", "-c"])
    assert ns.keep_skill_artifacts is True
    assert ns.yolo is True
    legacy = parser.parse_args(["--yolo", "--pass-session-id"])
    assert getattr(legacy, "keep_skill_artifacts", False) is False


def test_o9_skills_cleanup_cli_parses():
    from hermes_cli.subcommands.skills import build_skills_parser

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_skills_parser(subparsers, cmd_skills=lambda args: None)

    status = parser.parse_args(["skills", "cleanup", "status", "--json"])
    assert status.skills_action == "cleanup" and status.cleanup_action == "status"
    assert status.json is True

    run = parser.parse_args(["skills", "cleanup", "run", "--session", "abc", "--dry-run"])
    assert run.cleanup_action == "run" and run.session == "abc" and run.dry_run is True

    restore = parser.parse_args(["skills", "cleanup", "restore", "abc"])
    assert restore.session_id == "abc"

    purge = parser.parse_args(["skills", "cleanup", "purge-trash"])
    assert purge.cleanup_action == "purge-trash"


# ------------------------------------------------------- integration points
def test_skill_output_dir_is_exported_to_child_env(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    from tools.environments.local import _finalize_child_env

    with sa.session_scope("sess-env"):
        env = _finalize_child_env({"PATH": "/usr/bin"})
    assert env["HERMES_SKILL_OUTPUT_DIR"] == str(sa.workspace_for_session("sess-env"))

    with sa.session_scope(None):
        monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
        monkeypatch.delenv("HERMES_SKILL_OUTPUT_DIR", raising=False)
        env = _finalize_child_env({"PATH": "/usr/bin"})
    assert "HERMES_SKILL_OUTPUT_DIR" not in env


def test_workspace_dir_is_stable_for_a_session(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    expected = home / "skill-workspace" / "sess-stable"
    assert sa.workspace_for_session("sess-stable") == expected
    assert sa.skill_output_dir("sess-stable") == str(expected)


def test_cli_status_json_reports_state(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    from hermes_cli.skills_cleanup_cli import skills_cleanup_command

    args = argparse.Namespace(cleanup_action="status", json=True, session=None)
    assert skills_cleanup_command(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["enabled"] is True
    assert "workspace_root" in payload


def test_cli_run_dry_run_and_restore(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    from hermes_cli.skills_cleanup_cli import skills_cleanup_command

    target = tmp_path / "project" / "cli.py"
    with sa.session_scope("sess-cli-run"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
        sa.record_write(handle)

    dry = argparse.Namespace(cleanup_action="run", json=True, session="sess-cli-run", dry_run=True)
    assert skills_cleanup_command(dry) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry-run"
    assert target.exists()

    real = argparse.Namespace(cleanup_action="run", json=True, session="sess-cli-run", dry_run=False)
    assert skills_cleanup_command(real) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "cleaned"
    assert not target.exists()

    restore = argparse.Namespace(cleanup_action="restore", json=True, session=None,
                                 session_id="sess-cli-run")
    assert skills_cleanup_command(restore) == 0
    assert json.loads(capsys.readouterr().out)["restored"] >= 1
    assert target.exists()

    purge = argparse.Namespace(cleanup_action="purge-trash", json=True)
    assert skills_cleanup_command(purge) == 0


def test_cli_status_when_disabled(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch, enabled=False)
    from hermes_cli.skills_cleanup_cli import skills_cleanup_command

    args = argparse.Namespace(cleanup_action="status", json=False, session=None)
    assert skills_cleanup_command(args) == 0
    assert "disabled" in capsys.readouterr().out.lower()


def test_doctor_section_runs(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    from hermes_cli.doctor_state import _check_skill_cleanup

    # The doctor framework wraps checks with @doctor_check: they take the fix flag and
    # return a Finding, so the two-argument call this test used no longer applies here.
    _check_skill_cleanup(False)
    out = capsys.readouterr().out
    assert "Skill artifact cleanup enabled" in out


def test_doctor_section_reports_last_cleanup(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    target = tmp_path / "project" / "doc.py"
    with sa.session_scope("sess-doctor"):
        sa.mark_skill_active("demo")
        handle = sa.begin_write(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
        sa.record_write(handle)
    sa.cleanup_session("sess-doctor")

    from hermes_cli.doctor_state import _check_skill_cleanup

    _check_skill_cleanup(False)
    assert "Last skill cleanup cleaned" in capsys.readouterr().out


def test_doctor_section_is_registered():
    from hermes_cli.doctor import DOCTOR_CHECKS
    from hermes_cli.doctor_state import _check_skill_cleanup

    assert ("Skill Artifacts", _check_skill_cleanup) in DOCTOR_CHECKS


def test_keep_artifacts_slash_handler_exists():
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    assert callable(getattr(CLICommandsMixin, "_handle_keep_artifacts_command", None))


def test_lifecycle_registers_core_cleanup_on_boundaries_only():
    from hermes_cli import lifecycle

    assert lifecycle._SKILL_ARTIFACT_HOOKS == frozenset({"on_session_finalize", "on_session_reset"})
    assert "on_session_end" not in lifecycle._SKILL_ARTIFACT_HOOKS
