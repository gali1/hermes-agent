"""Tests for the `hermes integrity` CLI surface (parser + handlers).

The guard itself is owned by ``agent/integrity`` and tested elsewhere; these
tests pin the CLI contract: every subcommand parses, dispatch reaches the right
handler, output is secret-free, and exit codes are honest.
"""

from __future__ import annotations

import argparse

import pytest

from hermes_cli.subcommands import integrity as integrity_cli


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    integrity_cli.build_integrity_parser(subparsers, cmd_integrity=lambda args: 0)
    return parser


@pytest.mark.parametrize(
    "argv, expected_sub",
    [
        (["status"], "status"),
        (["self-test"], "self-test"),
        (["ledger"], "ledger"),
        (["ledger", "--last", "5"], "ledger"),
        (["explain", "42"], "explain"),
        (["cards"], "cards"),
        (["cards", "--id", "service.restart"], "cards"),
    ],
)
def test_integrity_subcommands_parse(argv, expected_sub):
    args = _parser().parse_args(["integrity", *argv])
    assert args.integrity_command == expected_sub
    assert args.func is not None


def test_integrity_bare_defaults_to_status_dispatch(monkeypatch, capsys):
    calls = []

    import agent.integrity as guard

    def fake_status():
        calls.append(True)
        return {
            "mode": "enforce", "enabled": True, "lockdown": False,
            "lockdown_reason": "", "cards": 5, "card_failures": [],
            "ledger_path": "/tmp/ledger.db", "ledger_available": True,
            "ledger_counts": {"decisions": 3}, "scope": {"effects": [], "targets": []},
            "recalled_records": [],
        }

    monkeypatch.setattr(guard, "status", fake_status)
    args = _parser().parse_args(["integrity"])
    assert integrity_cli.run_integrity_command(args) == 0
    out = capsys.readouterr().out
    assert "mode          : enforce" in out
    assert calls == [True]


def test_redaction_hides_secret_values():
    payload = {"api_key": "sk-live-123", "note": "token=abc123", "nested": [{"password": "hunter2"}]}
    redacted = integrity_cli._redact(payload)
    text = str(redacted)
    assert "sk-live-123" not in text
    assert "abc123" not in text
    assert "hunter2" not in text
    assert redacted["api_key"] == "<redacted>"
