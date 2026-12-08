"""``/model-routing`` in the classic CLI — the user-visible path, not the handler.

The command was registered (``/help``, tab-completion, Telegram menu) with no CLI handler at
all, so typing it fell through to "Unknown command". These tests drive ``process_command`` on a
real ``HermesCLI`` object with a piped stdin, which is what the user does, and assert on what
was printed and what landed in ``config.yaml``.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

import cli  # imported before any fixture changes HERMES_HOME (hermes_bootstrap reads the install root)

CONFIG = (
    "model:\n"
    "  default: model-a\n"
    "  provider: prov\n"
    "providers:\n"
    "  prov:\n"
    "    models:\n"
    "      - model-a\n"
    "      - model-b\n"
    "smart_model_routing:\n"
    "  enabled: false\n"
    "  models:\n"
    "    - model-a\n"
    "    - model-b\n"
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_cli.config as cfg

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    (home / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return home


@pytest.fixture
def cli_obj(home, monkeypatch):
    """A real HermesCLI with the attributes process_command touches, and a piped stdin."""

    def _make():
        instance = cli.HermesCLI.__new__(cli.HermesCLI)
        instance.config = {}
        instance.console = None  # type: ignore[assignment] — _cprint never touches it
        instance.agent = None
        instance.conversation_history = []
        instance.session_id = "sess-routing-test"
        instance._app = None
        instance._slash_metrics_surface = None
        instance._pending_resume_sessions = None
        return instance

    from hermes_cli import cli_model_switch_mixin as mixin

    # The handler asks the mixin module's ``sys`` for the tty state; patching that reference
    # leaves the real streams alone, so pytest's capture keeps working.
    monkeypatch.setattr(mixin, "sys", types.SimpleNamespace(
        stdin=types.SimpleNamespace(isatty=lambda: False),
        stdout=types.SimpleNamespace(isatty=lambda: False)))
    return _make


def _config_text(home) -> str:
    return (home / "config.yaml").read_text(encoding="utf-8")


def test_the_cli_has_the_handler_the_registry_promises():
    import cli

    for spelling in ("model-routing", "model_routing"):
        assert cli.HermesCLI._slash_handler(spelling) == ("_handle_model_routing_command", True)


def test_bare_invocation_without_a_tty_prints_the_block_and_usage_and_never_blocks(
        cli_obj, home, capsys, monkeypatch):
    from hermes_cli import cli_model_switch_mixin as mixin

    def _must_not_open(*_a, **_k):
        raise AssertionError("the TTY menu must not open on piped input")

    monkeypatch.setattr(mixin._RoutingMenu, "run", _must_not_open)
    assert cli_obj().process_command("/model-routing") is True
    out = capsys.readouterr().out
    assert "enabled: false" in out
    assert "selected models (2" in out and "model-a" in out and "model-b" in out
    assert "Usage:" in out and "/model-routing on confirm" in out
    assert _config_text(home) == CONFIG  # read-only


def test_on_previews_and_writes_nothing_until_confirm(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing on") is True
    preview = capsys.readouterr().out
    assert "Enabling routing changes the model on every turn." in preview
    assert "on confirm" in preview
    assert _config_text(home) == CONFIG, "`on` must preview only"

    assert cli_obj().process_command("/model-routing on confirm") is True
    saved = capsys.readouterr().out
    assert "✅ Saved smart_model_routing (changed: enabled)" in saved
    assert "enabled: true" in saved  # the block read back from disk, not the block we hoped for
    assert "enabled: true" in _config_text(home)


def test_off_applies_immediately_and_prints_the_read_back(cli_obj, home, capsys):
    (home / "config.yaml").write_text(CONFIG.replace("  enabled: false", "  enabled: true"),
                                      encoding="utf-8")
    assert cli_obj().process_command("/model-routing off") is True
    out = capsys.readouterr().out
    assert "✅ Saved smart_model_routing (changed: enabled)" in out
    assert "enabled: false" in out
    assert "enabled: false" in _config_text(home)


def test_disable_alias_is_the_same_safe_direction(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing disable") is True
    assert "enabled: false" in _config_text(home)
    assert cli_obj().process_command("/model-routing single") is True
    assert "enabled: false" in _config_text(home)


def test_unknown_option_names_the_grammar(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing frobnicate") is True
    out = capsys.readouterr().out
    assert "Unknown option 'frobnicate'" in out and "Usage:" in out
    assert _config_text(home) == CONFIG


# ---------------------------------------------------------------------------
# The TTY menu — built and inspected without a terminal
# ---------------------------------------------------------------------------

def test_the_tty_menu_offers_the_gateway_rows_with_the_current_state_marked():
    from prompt_toolkit import Application
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.output import DummyOutput

    from hermes_cli import cli_model_switch_mixin as mixin

    cfg = {"model": {"default": "model-a", "provider": "prov"}}
    disabled = {"enabled": False, "models": ["model-a", "model-b"]}
    menu = mixin._RoutingMenu(mixin._routing_menu_header(cfg, disabled),
                               mixin._routing_menu_rows(disabled))
    app = menu.build_app(input=DummyInput(), output=DummyOutput())
    assert isinstance(app, Application)
    assert [label for _action, label, _marker in menu.rows] == [
        "Enable routing", "Disable routing", "Change models", "Close"]
    assert [(action, marker) for action, _label, marker in menu.rows] == [
        ("enable", " "), ("disable", "●"), ("change_models", " "), ("cancel", " ")]
    assert menu.selected == 1, "the cursor starts on the row that describes the current state"

    text = "".join(str(fragment[1]) for fragment in menu.fragments())
    assert "model-a  ← current" in text and "model-b" in text  # the pool, current flagged
    assert "Choose an action" in text


def test_tty_bare_invocation_opens_the_menu_and_enable_still_needs_the_confirm_row(
        cli_obj, home, capsys, monkeypatch):
    from hermes_cli import cli_model_switch_mixin as mixin

    monkeypatch.setattr(mixin, "sys", types.SimpleNamespace(
        stdin=types.SimpleNamespace(isatty=lambda: True),
        stdout=types.SimpleNamespace(isatty=lambda: True)))

    actions = iter(["enable", "cancel"])
    monkeypatch.setattr(mixin._RoutingMenu, "run", lambda self: next(actions))

    assert cli_obj().process_command("/model-routing") is True
    out = capsys.readouterr().out
    assert "Enabling routing changes the model on every turn." in out
    assert "Cancelled — nothing changed." in out
    assert _config_text(home) == CONFIG, "cancelling the confirm row writes nothing"

    actions = iter(["enable", "confirm"])
    monkeypatch.setattr(mixin._RoutingMenu, "run", lambda self: next(actions))
    assert cli_obj().process_command("/model-routing") is True
    out = capsys.readouterr().out
    assert "✅ Saved smart_model_routing (changed: enabled)" in out
    assert "enabled: true" in _config_text(home)


def test_tty_disable_row_applies_without_a_second_step(cli_obj, home, capsys, monkeypatch):
    from hermes_cli import cli_model_switch_mixin as mixin

    (home / "config.yaml").write_text(CONFIG.replace("  enabled: false", "  enabled: true"),
                                      encoding="utf-8")
    monkeypatch.setattr(mixin, "sys", types.SimpleNamespace(
        stdin=types.SimpleNamespace(isatty=lambda: True),
        stdout=types.SimpleNamespace(isatty=lambda: True)))
    monkeypatch.setattr(mixin._RoutingMenu, "run", lambda self: "disable")

    assert cli_obj().process_command("/model-routing") is True
    assert "enabled: false" in capsys.readouterr().out
    assert "enabled: false" in _config_text(home)


def test_the_cli_uses_the_shared_renderer_instead_of_a_fork():
    import inspect

    from hermes_cli import cli_model_switch_mixin as mixin

    source = inspect.getsource(mixin)
    assert "def _render_routing" not in source, "one renderer lives in hermes_cli.subcommands.model"
    assert "from hermes_cli.subcommands.model import _render_routing" in source


def test_a_skill_that_extends_a_command_name_names_the_command(cli_obj):
    """``/model-routing-operations`` is a skill; say so instead of looking like a sub-command."""
    instance = cli_obj()
    assert instance._skill_shadows_command("model-routing-operations") == (
        "ℹ️ /model-routing-operations is a skill; the command is /model-routing."
    )
    # A skill that shares no prefix with a registered command is left alone.
    assert instance._skill_shadows_command("unrelated-skill-name") is None
    # The command itself is dispatched, never treated as a shadowing skill.
    assert instance._skill_shadows_command("model-routing") is None


# ---------------------------------------------------------------------------
# /model-routing configure — the in-depth surface
# ---------------------------------------------------------------------------

def test_configure_without_arguments_prints_the_numbered_walkthrough(
        cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing configure") is True
    out = capsys.readouterr().out
    assert "Smart model routing — current configuration" in out
    for label in ("1. enabled", "strategy", "stability threshold", "cost optimization",
                  "mid-session cost switch", "preferred models only", "selected models",
                  "declared reliability", "candidate source", "catalog"):
        assert label in out
    assert "model-a" in out and "model-b" in out
    assert "/model-routing configure models add" in out
    assert _config_text(home) == CONFIG, "the walkthrough is read-only"


def test_configure_sets_one_setting_and_prints_the_read_back(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing configure strategy quality") is True
    out = capsys.readouterr().out
    assert "✅ Saved smart_model_routing (changed: strategy)" in out
    assert "strategy: quality" in _config_text(home)
    assert "2. strategy" in out and "quality" in out


def test_configure_dry_run_writes_nothing(cli_obj, home, capsys):
    assert cli_obj().process_command(
        "/model-routing configure --strategy quality --dry-run") is True
    out = capsys.readouterr().out
    assert "dry run" in out and "config.yaml unchanged" in out
    assert "strategy: quality" not in _config_text(home)


def test_configure_json_writes_the_config_then_reports_the_saved_block(
        cli_obj, home, capsys):
    assert cli_obj().process_command(
        "/model-routing configure strategy quality --json") is True
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["dry_run"] is False, "json is a report, not an implicit dry run"
    assert payload["ok"] is True
    assert payload["changes"] == {"strategy": "quality"}
    assert payload["block"]["strategy"] == "quality"
    assert payload["warnings"] == []
    assert "strategy: quality" in _config_text(home), "the file must actually change"


def test_configure_json_dry_run_still_writes_nothing(cli_obj, home, capsys):
    assert cli_obj().process_command(
        "/model-routing configure strategy quality --json --dry-run") is True
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["dry_run"] is True
    assert payload["block"]["strategy"] == "quality"
    assert _config_text(home) == CONFIG, "--json --dry-run must stay read-only"


def test_configure_json_write_failure_reports_not_saved(cli_obj, home, capsys, monkeypatch):
    from hermes_cli.subcommands import model as model_cmd

    def _boom(_changes):
        raise OSError("disk full")

    # The handler imports ``write_routing_config`` from this module at call time.
    monkeypatch.setattr(model_cmd, "write_routing_config", _boom)

    assert cli_obj().process_command(
        "/model-routing configure strategy quality --json") is True
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is False
    assert payload["ok"] is False
    assert "disk full" in payload["error"]
    assert _config_text(home) == CONFIG


def test_configure_adds_and_removes_models(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing configure models add model-c") is True
    capsys.readouterr()
    assert "- model-c" in _config_text(home)

    assert cli_obj().process_command("/model-routing configure models remove model-c") is True
    capsys.readouterr()
    assert "- model-c" not in _config_text(home)
    assert "- model-a" in _config_text(home) and "- model-b" in _config_text(home)


def test_configure_sets_booleans_and_declared_reliability(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing configure cost off") is True
    capsys.readouterr()
    assert "cost_optimization: false" in _config_text(home)

    assert cli_obj().process_command(
        "/model-routing configure reliability model-a=0.9,model-b=0.8") is True
    capsys.readouterr()
    text = _config_text(home)
    assert "model-a: 0.9" in text and "model-b: 0.8" in text

    assert cli_obj().process_command("/model-routing configure reliability clear") is True
    capsys.readouterr()
    assert "reliability" not in _config_text(home) or "model-a: 0.9" not in _config_text(home)


def test_configure_rejects_bad_values_and_writes_nothing(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing configure strategy vibes") is True
    out = capsys.readouterr().out
    assert "strategy must be one of" in out and "nothing written" in out
    assert _config_text(home) == CONFIG

    assert cli_obj().process_command("/model-routing configure threshold 2") is True
    out = capsys.readouterr().out
    assert "between 0 and 1" in out and "nothing written" in out
    assert _config_text(home) == CONFIG


def test_usage_lists_configure_with_examples(cli_obj, home, capsys):
    assert cli_obj().process_command("/model-routing status") is True
    out = capsys.readouterr().out
    assert "/model-routing configure" in out
    assert "configure models add" in out
    assert "reliability" in out
