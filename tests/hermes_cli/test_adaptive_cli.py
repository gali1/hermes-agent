"""Tests for ``hermes skills adaptive`` (Phase 16.11 CLI surface).

Everything runs against an isolated Hermes home (context-local override, so no
process-wide env mutation) and touches no network.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from hermes_cli.subcommands import skills_adaptive as cli

SUBCASES = {
    "status": ["status"],
    "explain": ["explain", "anything at all"],
    "why-not": ["why-not", "some-skill"],
    "report": ["report"],
    "pin": ["pin", "some-skill"],
    "boost": ["boost", "some-skill", "--turns", "5"],
    "exclude": ["exclude", "some-skill"],
    "include": ["include", "some-skill"],
    "reset-learning": ["reset-learning", "--yes"],
    "export": ["export"],
    "mode": ["mode", "auto"],
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path):
    """A fresh Hermes home for one test, via the context-local override."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    path = tmp_path / "home"
    path.mkdir(parents=True, exist_ok=True)
    token = set_hermes_home_override(path)
    _reset_caches()
    try:
        yield path
    finally:
        reset_hermes_home_override(token)
        _reset_caches()


def _reset_caches() -> None:
    from agent.adaptive_skills import catalog as ad_catalog
    from agent.adaptive_skills import config as ad_config

    ad_config.reload_config()
    ad_catalog.reset_cache()


def write_config(home: Path, body: str = "") -> Path:
    path = home / "config.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    _reset_caches()
    return path


def write_skill(home: Path, name: str, *, category: str = "general") -> Path:
    skill_dir = home / "skills" / category / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    path = skill_dir / "SKILL.md"
    path.write_text(
        "---\n"
        f"name: {name}\n"
        f"description: helps with {name} work\n"
        "tags: [testing]\n"
        "---\n\nBody text.\n",
        encoding="utf-8",
    )
    from agent.adaptive_skills import catalog as ad_catalog

    ad_catalog.reset_cache()
    return path


def db_path(home: Path) -> Path:
    return home / "skills" / ".adaptive.db"


def run_cli(argv, capsys):
    """Parse ``argv`` through the real parser, then dispatch (returns code/out/err)."""
    parser = cli.build_standalone_parser()
    args = parser.parse_args(list(argv))
    code = cli.run_skills_adaptive_command(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def raw_config(home: Path) -> dict:
    import hermes_yaml as yaml

    path = home / "config.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# ---------------------------------------------------------------------------
# Parser reachability
# ---------------------------------------------------------------------------


def test_every_subcommand_is_reachable():
    parser = cli.build_standalone_parser()
    for expected, argv in SUBCASES.items():
        args = parser.parse_args(argv)
        assert args.adaptive_command == expected, expected
        assert hasattr(args, "func"), expected


def test_bare_adaptive_defaults_to_status():
    parser = cli.build_standalone_parser()
    args = parser.parse_args([])
    assert getattr(args, "adaptive_command", None) is None
    assert hasattr(args, "func")


def test_help_lists_every_subcommand():
    parser = cli.build_standalone_parser()
    text = parser.format_help()
    for name in SUBCASES:
        assert name in text


def test_cli_shape_under_skills_subparsers():
    """The shape ``hermes skils adaptive <cmd>`` will have once main.py wires it."""
    import argparse

    parser = argparse.ArgumentParser(prog="hermes")
    skills_subparsers = parser.add_subparsers(dest="skills_action")
    cli.build_skills_adaptive_parser(skills_subparsers, cmd_skills_adaptive=lambda a: 0)
    args = parser.parse_args(["adaptive", "report", "--json"])
    assert args.skills_action == "adaptive"
    assert args.adaptive_command == "report"
    assert args.json is True


def test_json_flag_on_every_leaf():
    parser = cli.build_standalone_parser()
    for name, argv in SUBCASES.items():
        args = parser.parse_args(list(argv) + ["--json"])
        assert args.json is True, name


# ---------------------------------------------------------------------------
# mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["off", "always", "auto", "semi"])
def test_mode_accepts_the_four_modes(home, capsys, mode):
    write_config(home, "display:\n  skin: default\n")
    code, out, err = run_cli(["mode", mode], capsys)
    assert code == 0, err
    assert f"skills.adaptive.mode = {mode}" in out

    from agent.adaptive_skills.config import load_config

    assert load_config().mode == mode
    stored = raw_config(home).get("skills", {}).get("adaptive", {}).get("mode")
    if mode == "off":
        # off is the schema default, so the config writer may omit the key entirely.
        assert stored in (None, "off", False)
    else:
        assert stored == mode


def test_mode_rejects_turbo(home, capsys):
    write_config(home, "display:\n  skin: default\n")
    before = (home / "config.yaml").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        parser = cli.build_standalone_parser()
        parser.parse_args(["mode", "turbo"])
    assert excinfo.value.code == 2
    assert (home / "config.yaml").read_text(encoding="utf-8") == before


def test_mode_rejects_unknown_mode_at_handler(home, capsys):
    """A mode reaching the handler (slash path) is refused with exit 2, not written."""
    import argparse

    write_config(home, "display:\n  skin: default\n")
    args = argparse.Namespace(adaptive_command="mode", mode="turbo", json=False)
    assert cli.run_skills_adaptive_command(args) == 2
    err = capsys.readouterr().err
    assert "unknown mode" in err
    assert "skills" not in (raw_config(home) or {})


def test_mode_preserves_comments(home, capsys):
    write_config(home, "# operator note: do not lose me\nmodel:\n  default: x\n")
    code, _out, err = run_cli(["mode", "auto"], capsys)
    assert code == 0, err
    text = (home / "config.yaml").read_text(encoding="utf-8")
    assert "# operator note: do not lose me" in text
    assert raw_config(home)["model"]["default"] == "x"
    assert raw_config(home)["skills"]["adaptive"]["mode"] == "auto"


def test_mode_json(home, capsys):
    write_config(home, "")
    code, out, _err = run_cli(["mode", "semi", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["mode"] == "semi"
    assert payload["changed"] is True
    assert payload["config_path"].endswith("config.yaml")


# ---------------------------------------------------------------------------
# unknown skill
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [
    ["why-not", "no-such-skill"],
    ["pin", "no-such-skill"],
    ["boost", "no-such-skill"],
    ["exclude", "no-such-skill"],
    ["include", "no-such-skill"],
])
def test_unknown_skill_exits_2(home, capsys, argv):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, _out, err = run_cli(argv, capsys)
    assert code == 2
    assert "unknown skill" in err


def test_why_not_known_skill_is_zero(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, out, err = run_cli(["why-not", "known-skill"], capsys)
    assert code == 0, err
    assert "known-skill" in out
    assert "no adaptive database yet" in out


# ---------------------------------------------------------------------------
# report on an empty store
# ---------------------------------------------------------------------------


def test_report_on_empty_store_says_sample_too_small(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n    shadow_tasks: 30\n")
    code, out, err = run_cli(["report"], capsys)
    assert code == 0, err
    assert "sample is too small" in out
    assert "0 with the skill / 0 without" in out
    assert not db_path(home).exists()


def test_report_json_on_empty_store(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    code, out, _err = run_cli(["report", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["sample_too_small"] is True
    assert payload["with_trials"] == 0
    assert payload["without_trials"] == 0
    assert payload["tasks_scored"] == 0


# ---------------------------------------------------------------------------
# mode off writes nothing
# ---------------------------------------------------------------------------


def test_mode_off_creates_no_database(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: off\n")
    write_skill(home, "known-skill")
    assert not db_path(home).exists()

    for argv in (["status"], ["report"], ["explain", "known-skill"],
                 ["pin", "known-skill"], ["boost", "known-skill"],
                 ["exclude", "known-skill"], ["include", "known-skill"],
                 ["mode", "off"]):
        code, _out, _err = run_cli(argv, capsys)
        assert code == 0, argv
        assert not db_path(home).exists(), f"{argv} created the adaptive database"


def test_mode_off_override_is_reported_not_recorded(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: off\n")
    write_skill(home, "known-skill")
    code, out, _err = run_cli(["pin", "known-skill", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["recorded"] is False
    assert payload["reason"] == "mode_off"
    assert not db_path(home).exists()


# ---------------------------------------------------------------------------
# status / explain / export without a store
# ---------------------------------------------------------------------------


def test_status_json_off(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: off\n")
    write_skill(home, "known-skill")
    code, out, _err = run_cli(["status", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["mode"] == "off"
    assert payload["enabled"] is False
    assert payload["database_present"] is False
    assert payload["catalog"]["skills"] == 1
    assert not db_path(home).exists()


def test_explain_skill_without_store(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, out, err = run_cli(["explain", "known-skill"], capsys)
    assert code == 0, err
    assert "skill: known-skill" in out
    assert "no adaptive database yet" in out
    assert not db_path(home).exists()


def test_explain_turn_is_a_dry_run(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, out, err = run_cli(["explain", "restart the plex service on the esxi host"], capsys)
    assert code == 0, err
    assert "dry run" in out
    assert "category" in out
    assert not db_path(home).exists()


def test_explain_unknown_single_word_exits_2(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, _out, err = run_cli(["explain", "known-skll"], capsys)
    assert code == 2
    assert "unknown skill" in err
    assert "known-skill" in err  # suggestion


def test_explain_turn_when_mode_off(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: off\n")
    code, out, _err = run_cli(["explain", "anything at all"], capsys)
    assert code == 0
    assert "mode is off" in out


def test_export_without_store_is_json(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    code, out, _err = run_cli(["export"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["mode"] == "auto"
    assert "skills" in payload and "counts" in payload


def test_export_to_file(home, capsys, tmp_path):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    target = tmp_path / "state" / "adaptive.json"
    code, out, _err = run_cli(["export", "--out", str(target)], capsys)
    assert code == 0
    assert "exported adaptive state" in out
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["mode"] == "auto"


def test_export_keeps_token_budgets_visible(home, capsys):
    """Token budgets are capacities, not credentials: redaction must not hide them."""
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n    max_injected_tokens: 4000\n")
    code, out, _err = run_cli(["export"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["config"]["max_injected_tokens"] == 4000
    assert payload["config"]["penalties"]["token_cost"] == 12


# ---------------------------------------------------------------------------
# overrides with the controller enabled
# ---------------------------------------------------------------------------


def test_pin_records_override(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, out, err = run_cli(["pin", "known-skill"], capsys)
    assert code == 0, err
    assert "pinned" in out
    assert db_path(home).exists()

    from agent.adaptive_skills.store import open_store

    store = open_store(db_path(home))
    try:
        assert store is not None
        assert store.overrides()["known-skill"]["action"] == "pin"
    finally:
        store.close()


def test_boost_records_turns_and_include_clears(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    code, out, err = run_cli(["boost", "known-skill", "--turns", "5"], capsys)
    assert code == 0, err
    assert "boosted" in out

    from agent.adaptive_skills.store import open_store

    store = open_store(db_path(home))
    try:
        override = store.overrides()["known-skill"]
        assert override["action"] == "boost"
        assert override["turns"] == 5
    finally:
        store.close()

    code, out, err = run_cli(["include", "known-skill"], capsys)
    assert code == 0, err
    assert "override cleared" in out

    store = open_store(db_path(home))
    try:
        assert "known-skill" not in store.overrides()
    finally:
        store.close()


def test_exclude_shows_up_in_status(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    write_skill(home, "known-skill")
    assert run_cli(["exclude", "known-skill"], capsys)[0] == 0
    code, out, _err = run_cli(["status"], capsys)
    assert code == 0
    assert "known-skill=exclude" in out


def test_reset_learning_on_empty_store(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    code, out, _err = run_cli(["reset-learning", "--yes"], capsys)
    assert code == 0
    assert "nothing to reset" in out
    assert not db_path(home).exists()


# ---------------------------------------------------------------------------
# slash helper
# ---------------------------------------------------------------------------


def test_slash_adaptive_runs_status(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: off\n")
    code = cli.slash_adaptive("/skills adaptive status")
    out = capsys.readouterr().out
    assert code == 0
    assert "Adaptive skills" in out


def test_slash_adaptive_rejects_unknown_mode(home, capsys):
    write_config(home, "skills:\n  adaptive:\n    mode: auto\n")
    before = (home / "config.yaml").read_text(encoding="utf-8")
    code = cli.slash_adaptive("mode turbo")
    assert code == 2
    assert (home / "config.yaml").read_text(encoding="utf-8") == before
