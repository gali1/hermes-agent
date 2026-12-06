"""Copy for a slash command the CLI cannot run: says nothing was sent and why, or suggests a near-miss."""

from __future__ import annotations

import difflib
from collections.abc import Iterable

from agent.i18n import t


def unknown_command_lines(typed: str, known: Iterable[str]) -> tuple[str, str]:
    """(lead line, pointer line) for a slash token with no handler.

    ``known`` holds names WITH the leading slash (``hermes_cli.commands.COMMANDS`` keys plus skill
    commands). A close match (typo) becomes ``Did you mean /model?``; prefix expansion already ran
    before this, so only fuzzy matches are considered here.
    """
    base = typed.split()[0] if typed.split() else typed
    names = list(known)
    # The token the user typed is itself in ``known`` whenever a registered command has no handler
    # on this surface (``/model-routing`` before the CLI grew one), so difflib returned it as the
    # closest match and the "Did you mean" line suggested exactly what was just rejected. A token
    # that IS registered did not arrive here by being mistyped — its nearest neighbour is a prefix
    # of its own name (``/model-routing`` -> ``/model``), not a correction — so offer no guess and
    # let the missing handler be the message. This fixes every handler-less declaration at once.
    candidates = [] if base in names else [c for c in names if c != base]
    close = difflib.get_close_matches(base, candidates, n=1, cutoff=0.6) if candidates else []
    hint = " " + t("cli.command.did_you_mean_one", suggestion=close[0]) if close else ""
    return (t("cli.command.unknown_nothing_sent", command=base, hint=hint), t("cli.command.type_help"))


def messaging_only_line(name: str) -> str:
    """A registry command whose only handler is the messaging gateway's (``gateway_only``): it is a
    real command, so name where it runs instead of fuzzy-suggesting a different one (``/pause`` was
    answered "Did you mean /paste?") or prefix-expanding into one (``/platform`` ran ``/platforms``)."""
    return t("cli.command.messaging_only", command=f"/{name}")
