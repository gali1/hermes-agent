"""The routing command must be discoverable and reachable under its canonical name.

Telegram's command menu accepts only ``[a-z0-9_]``, so the menu registers ``model_routing``
(sanitized from ``model-routing``) while users type ``/model-routing``. The registry normalizes
``_`` to ``-`` before lookup, so both spellings reach one command WITHOUT a declared alias —
the earlier redundant ``aliases=("model_routing",)`` is gone, and this file pins that.
"""

from __future__ import annotations

from hermes_cli.commands import COMMAND_REGISTRY, resolve_command
from hermes_cli.commands_platforms import telegram_bot_commands

import cli  # imported here, before any fixture rewires HERMES_HOME (hermes_bootstrap reads the install root)


def test_the_canonical_spelling_resolves_to_the_routing_command():
    cmd = resolve_command("model-routing")
    assert cmd is not None
    assert cmd.name == "model-routing"
    assert cmd.description


def test_model_routing_is_no_longer_a_declared_alias():
    """The alias was redundant: normalization already maps ``_`` onto ``-`` at lookup time."""
    cmd = resolve_command("model-routing")
    assert "model_routing" not in cmd.aliases
    assert not [defn.name for defn in COMMAND_REGISTRY if "model_routing" in defn.aliases]


def test_underscore_spelling_still_dispatches_through_name_normalization():
    """Telegram can only send ``_``; folding it onto ``-`` must keep the command reachable."""
    cmd = resolve_command("model_routing")
    assert cmd is not None and cmd.name == "model-routing"
    handler = cli.HermesCLI._slash_handler(cmd.name)
    assert handler is not None and handler[0] == "_handle_model_routing_command"


def test_model_is_unaffected():
    cmd = resolve_command("model")
    assert cmd is not None and cmd.name == "model"


def test_telegram_menu_offers_the_underscore_form():
    """The menu is the only way a user discovers it without knowing the name."""
    names = [name for name, _desc in telegram_bot_commands()]
    assert "model_routing" in names
    assert "model" in names


def test_menu_description_is_not_empty():
    descriptions = dict(telegram_bot_commands())
    assert descriptions["model_routing"].strip()


# ---------------------------------------------------------------------------
# The registry↔surface contract
# ---------------------------------------------------------------------------
# ``cli.py`` diverts only ``gateway_only`` commands; a def that sets neither flag but has no
# handler in this process falls through to "Unknown command" — which is how ``/model-routing``
# shipped advertised in ``/help``, in tab-completion and in the Telegram menu while the CLI
# could not run it. Asserting that ``resolve_command`` finds a name (all the old tests did) is
# satisfied by the declaration alone; this test is not.

def test_every_command_available_on_the_cli_has_a_cli_handler():
    """No declaration alone satisfies this: a name must reach *something* that answers it.

    The contract is checked on the canonical name because ``process_command`` resolves the
    typed name before looking for a handler, so aliases are covered by their canonical row.
    Three documented exits are accepted, each naming where the name *is* answered:

    * ``gateway_cli_commands.REFUSED`` — a named refusal the CLI prints itself;
    * ``commands.RETIRED_COMMANDS`` — ``cli.py`` prints ``retired_command_notice`` for it
      (``/sessions`` -> ``/resume``, ``/codex-runtime`` -> ``/model --runtime``);
    * ``gateway_only`` — deliberately messaging-only, diverted with ``messaging_only_line``.
    """
    from hermes_cli.commands import retired_command_notice
    from hermes_cli.gateway_cli_commands import REFUSED

    missing = []
    for definition in COMMAND_REGISTRY:
        if definition.gateway_only:
            continue
        if cli.HermesCLI._slash_handler(definition.name) is not None:
            continue
        if definition.name in REFUSED or retired_command_notice(definition.name):
            continue
        missing.append(definition.name)
    assert not missing, (
        "registered for the CLI but nothing answers it (no HermesCLI handler, no REFUSED entry, "
        f"no retired-command notice): {missing}")
