"""/reasoning-dynamic: registry registration, CLI dispatch and the session/global write.

Companion to tests/agent/test_reasoning_dynamic.py (the pure resolver); this file proves the
command is declared, reachable from the CLI, and that ``--global`` is the only path that writes
``agent.reasoning_dynamic``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import cli
from hermes_cli.cli_commands_mixin import CLICommandsMixin
from hermes_cli.commands import resolve_command


def _stub(mode="manual", agent=None):
    return SimpleNamespace(reasoning_dynamic=mode, agent=agent)


def test_command_is_registered_with_the_expected_surface():
    cmd = resolve_command("reasoning-dynamic")
    assert cmd is not None
    assert cmd.name == "reasoning-dynamic"
    assert cmd.description == "Enable or disable dynamic reasoning"
    assert cmd.args_hint == "[enable|disable] [--global]"


def test_cli_dispatch_table_resolves_the_handler():
    handler = cli.HermesCLI._slash_handler("reasoning-dynamic")
    assert handler is not None
    assert handler[0] == "_handle_reasoning_dynamic_command"


def test_enable_is_session_scoped_without_global():
    stub = _stub()
    with patch.dict(cli.CLI_CONFIG, {"agent": {"reasoning_dynamic": "manual"}}), \
            patch("cli.save_config_value") as save_config, patch("cli._cprint"):
        CLICommandsMixin._handle_reasoning_dynamic_command(stub, "/reasoning-dynamic enable")
    save_config.assert_not_called()
    assert stub.reasoning_dynamic == "auto"


def test_enable_global_persists_the_canonical_key():
    stub = _stub()
    config = {"agent": {"reasoning_dynamic": "manual"}}
    with patch.dict(cli.CLI_CONFIG, config), \
            patch("cli.save_config_value", return_value=True) as save_config, patch("cli._cprint"):
        CLICommandsMixin._handle_reasoning_dynamic_command(stub, "/reasoning-dynamic enable --global")
    save_config.assert_called_once_with("agent.reasoning_dynamic", "auto")
    assert stub.reasoning_dynamic == "auto"
    assert config["agent"]["reasoning_dynamic"] == "auto"


def test_disable_sets_manual_and_updates_the_live_agent():
    live = SimpleNamespace(reasoning_dynamic="auto")
    stub = _stub(mode="auto", agent=live)
    with patch.dict(cli.CLI_CONFIG, {"agent": {}}), patch("cli._cprint"):
        CLICommandsMixin._handle_reasoning_dynamic_command(stub, "/reasoning-dynamic disable")
    assert stub.reasoning_dynamic == "manual"
    assert live.reasoning_dynamic == "manual"  # the next turn's seeder reads this


def test_status_reports_without_writing():
    stub = _stub(mode="auto")
    with patch.dict(cli.CLI_CONFIG, {"agent": {"reasoning_dynamic": "manual"}}), \
            patch("cli.save_config_value") as save_config, patch("cli._cprint") as cprint:
        CLICommandsMixin._handle_reasoning_dynamic_command(stub, "/reasoning-dynamic status")
    save_config.assert_not_called()
    assert stub.reasoning_dynamic == "auto"
    assert cprint.called


def test_unknown_argument_is_refused():
    stub = _stub()
    with patch.dict(cli.CLI_CONFIG, {"agent": {}}), \
            patch("cli.save_config_value") as save_config, patch("cli._cprint"):
        CLICommandsMixin._handle_reasoning_dynamic_command(stub, "/reasoning-dynamic maybe")
    save_config.assert_not_called()
    assert stub.reasoning_dynamic == "manual"
