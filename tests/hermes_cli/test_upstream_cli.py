"""Tests for the `hermes upstream` (RUSIE) CLI surface.

The engine is owned by ``agent/upstream`` and tested there; these tests pin the
Phase 17.13 CLI contract: every subcommand parses, dispatch reaches the handler,
unknown candidate/batch ids exit 2, ``integrate`` cannot run unless the operator
gate is open and the candidate is Ready, output is secret-free, and the module
contains no remote-write path.
"""

from __future__ import annotations

import argparse
import json

import pytest

from hermes_cli.subcommands import upstream as upstream_cli


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture
def no_git_repo(tmp_path, monkeypatch):
    """Point every handler at a directory that is not a git repository."""
    repo = tmp_path / "not-a-repo"
    repo.mkdir()
    monkeypatch.setattr(upstream_cli, "_repo_root", lambda args: repo)
    return repo


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    upstream_cli.build_upstream_parser(subparsers, cmd_upstream=lambda args: 0)
    return parser


def _run(argv, *, config=None):
    parser = _parser()
    args = parser.parse_args(["upstream", *argv])
    if config is not None:
        original = upstream_cli._load_config_dict
        upstream_cli._load_config_dict = lambda: config
        try:
            return upstream_cli.run_upstream_command(args)
        finally:
            upstream_cli._load_config_dict = original
    return upstream_cli.run_upstream_command(args)


def _seed() -> None:
    from agent.upstream.ledger import (
        STATE_CLASSIFIED,
        STATE_READY,
        STATE_REJECTED,
        Ledger,
    )

    with Ledger() as ledger:
        ledger.upsert_candidate(
            {
                "id": "cand-ready-1",
                "repo": "NousResearch/hermes-agent",
                "origin_type": "commit",
                "origin_ref": "a" * 40,
                "title": "Add widget cache with token=abcd1234",
                "summary": "Deterministic cache for widgets.",
                "category": "performance",
                "eligibility": "eligible",
                "rank": 0.72,
                "benefit": 0.7,
                "risk": 0.1,
                "files": ["agent/widgets.py"],
                "lines_changed": 42,
            },
            state=STATE_READY,
            reason="all gates passed",
        )
        ledger.upsert_candidate(
            {
                "id": "cand-classified-1",
                "repo": "NousResearch/hermes-agent",
                "origin_type": "pr",
                "origin_ref": "123",
                "title": "Refactor the widget layer",
                "category": "refactor",
                "eligibility": "conditional",
                "rank": 0.05,
                "benefit": 0.2,
                "risk": 0.6,
            },
            state=STATE_CLASSIFIED,
            reason="rank below threshold",
        )
        ledger.upsert_candidate(
            {
                "id": "cand-rejected-1",
                "repo": "NousResearch/hermes-agent",
                "origin_type": "issue",
                "origin_ref": "77",
                "title": "Rewrite the world",
            },
            state=STATE_REJECTED,
            reason="architecture change",
        )


# ---------------------------------------------------------------------------
# Parser reachability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], None),
        (["status"], "status"),
        (["status", "--json"], "status"),
        (["scan"], "scan"),
        (["scan", "--full"], "scan"),
        (["backlog"], "backlog"),
        (["backlog", "--state", "Ready"], "backlog"),
        (["show", "cand-ready-1"], "show"),
        (["explain", "cand-ready-1"], "explain"),
        (["integrate"], "integrate"),
        (["integrate", "--batch", "3"], "integrate"),
        (["integrate", "--candidate", "cand-ready-1"], "integrate"),
        (["verify", "1"], "verify"),
        (["defer", "cand-ready-1", "--reason", "needs architecture review"], "defer"),
        (["reject", "cand-ready-1", "--reason", "duplicate"], "reject"),
        (["reopen", "cand-rejected-1"], "reopen"),
        (["export"], "export"),
        (["config"], "config"),
        (["config", "--json"], "config"),
    ],
)
def test_every_subcommand_parses(argv, expected):
    args = _parser().parse_args(["upstream", *argv])
    assert args.upstream_command == expected
    assert args.func is not None


def test_repo_option_parses_before_and_after_subcommand(tmp_path):
    before = _parser().parse_args(["upstream", "--repo", str(tmp_path), "status"])
    after = _parser().parse_args(["upstream", "status", "--repo", str(tmp_path)])
    assert str(tmp_path) in (before.repo, after.repo)


def test_defer_requires_a_reason():
    with pytest.raises(SystemExit):
        _parser().parse_args(["upstream", "defer", "cand-ready-1"])


# ---------------------------------------------------------------------------
# Exit codes for unknown ids
# ---------------------------------------------------------------------------


def test_show_unknown_candidate_exits_2(hermes_home, capsys):
    _seed()
    assert _run(["show", "does-not-exist"]) == 2
    assert "no candidate matching" in capsys.readouterr().err


def test_explain_unknown_candidate_exits_2(hermes_home):
    _seed()
    assert _run(["explain", "does-not-exist"]) == 2


def test_defer_unknown_candidate_exits_2(hermes_home):
    _seed()
    assert _run(["defer", "does-not-exist", "--reason", "later"]) == 2


def test_verify_unknown_batch_exits_2(hermes_home):
    _seed()
    assert _run(["verify", "99"]) == 2


def test_reopen_unknown_candidate_exits_2(hermes_home):
    _seed()
    assert _run(["reopen", "nope"]) == 2


def test_backlog_unknown_state_exits_2(hermes_home):
    _seed()
    assert _run(["backlog", "--state", "Sideways"]) == 2


def test_show_prefix_resolves(hermes_home, capsys):
    _seed()
    assert _run(["show", "cand-ready"]) == 0
    assert "cand-ready-1" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# integrate refuses without the operator gate
# ---------------------------------------------------------------------------


def test_integrate_refuses_when_auto_integrate_false(hermes_home, capsys):
    _seed()
    assert _run(["integrate", "--candidate", "cand-ready-1"],
                config={"upstream": {"auto_integrate": False}}) == 1
    out = capsys.readouterr().out
    assert "refusing to integrate" in out
    assert "auto_integrate" in out
    assert "operator-gated" in out


def test_integrate_refuses_non_ready_candidate_even_when_gate_open(hermes_home, capsys):
    _seed()
    assert _run(["integrate", "--candidate", "cand-classified-1"],
                config={"upstream": {"auto_integrate": True}}) == 1
    out = capsys.readouterr().out
    assert "requires Ready" in out
    assert "Classified" in out


def test_integrate_refuses_unknown_candidate_with_exit_2(hermes_home):
    _seed()
    assert _run(["integrate", "--candidate", "ghost"],
                config={"upstream": {"auto_integrate": True}}) == 2


def test_integrate_refuses_unknown_batch_with_exit_2(hermes_home):
    _seed()
    assert _run(["integrate", "--batch", "42"],
                config={"upstream": {"auto_integrate": True}}) == 2


def test_integrate_refuses_when_no_ready_candidates(hermes_home, capsys):
    from agent.upstream.ledger import Ledger

    with Ledger() as ledger:
        ledger.upsert_candidate(
            {"id": "only-classified", "repo": "o/r", "origin_ref": "x",
             "title": "nothing"}, state="Classified", reason="low rank")
    assert _run(["integrate"], config={"upstream": {"auto_integrate": True}}) == 1
    assert "no Ready candidates" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def test_redaction_removes_token_assignments():
    payload = {"api_key": "sk-live-1", "note": "token=abcd1234",
               "nested": [{"password": "hunter2"}]}
    text = str(upstream_cli._redact(payload))
    assert "sk-live-1" not in text
    assert "abcd1234" not in text
    assert "hunter2" not in text
    assert upstream_cli._redact(payload)["api_key"] == "<redacted>"


def test_show_does_not_print_a_token(hermes_home, capsys):
    _seed()
    assert _run(["show", "cand-ready-1"]) == 0
    out = capsys.readouterr().out
    assert "abcd1234" not in out
    assert "<redacted>" in out
    assert "Add widget cache" in out


def test_show_json_does_not_print_a_token(hermes_home, capsys):
    _seed()
    assert _run(["show", "cand-ready-1", "--json"]) == 0
    out = capsys.readouterr().out
    assert "abcd1234" not in out
    json.loads(out)  # still valid JSON


def test_status_redacts_a_secret_shaped_config_value(hermes_home, capsys):
    payload = {"upstream": {"repositories": ["token=plainsecret"]}}
    assert _run(["status", "--json"], config=payload) == 0
    out = capsys.readouterr().out
    assert "plainsecret" not in out


# ---------------------------------------------------------------------------
# Backlog / config / status / transitions / export
# ---------------------------------------------------------------------------


def test_backlog_lists_one_line_per_candidate(hermes_home, capsys):
    _seed()
    assert _run(["backlog"]) == 0
    out = capsys.readouterr().out
    assert "cand-ready-1" in out
    assert "cand-classified-1" in out
    assert "cand-rejected-1" in out
    assert "all gates passed" in out


def test_backlog_state_filter(hermes_home, capsys):
    _seed()
    assert _run(["backlog", "--state", "ready"]) == 0
    out = capsys.readouterr().out
    assert "cand-ready-1" in out
    assert "cand-classified-1" not in out


def test_config_shows_defaults_without_config_file(hermes_home, capsys):
    assert _run(["config"]) == 0
    out = capsys.readouterr().out
    assert "auto_integrate" in out
    assert "false" in out
    assert "[default]" in out


def test_status_runs_and_reports_ledger_and_counts(hermes_home, no_git_repo, capsys):
    _seed()
    assert _run(["status"]) == 0
    out = capsys.readouterr().out
    assert "Upstream (RUSIE) status" in out
    assert "rusie.db" in out
    assert "cand-ready-1" not in out  # counts only, not rows
    assert "Ready=1" in out


def test_defer_then_reopen_preserves_history(hermes_home, capsys):
    from agent.upstream.ledger import STATE_DEFERRED, STATE_DISCOVERED, Ledger

    _seed()
    assert _run(["defer", "cand-ready-1", "--reason", "needs design work"]) == 0
    with Ledger() as ledger:
        assert ledger.get_candidate("cand-ready-1").state == STATE_DEFERRED
    assert _run(["reopen", "cand-ready-1"]) == 0
    with Ledger() as ledger:
        cand = ledger.get_candidate("cand-ready-1")
        assert cand.state == STATE_DISCOVERED
        events = ledger.candidate_events("cand-ready-1")
        assert [e["to_state"] for e in events][-2:] == [STATE_DEFERRED, STATE_DISCOVERED]


def test_reject_records_reason(hermes_home):
    from agent.upstream.ledger import STATE_REJECTED, Ledger

    _seed()
    assert _run(["reject", "cand-ready-1", "--reason", "duplicate of #12"]) == 0
    with Ledger() as ledger:
        cand = ledger.get_candidate("cand-ready-1")
        assert cand.state == STATE_REJECTED
        assert cand.state_reason == "duplicate of #12"


def test_export_writes_the_folder_layout(hermes_home, no_git_repo, tmp_path, capsys):
    _seed()
    target = tmp_path / "export"
    assert _run(["export", "--out", str(target)]) == 0
    assert (target / "README.txt").is_file()
    index = json.loads((target / "index.json").read_text(encoding="utf-8"))
    assert index["counts"]["ready"] == 1
    assert index["counts"]["rejected"] == 1
    assert (target / "ready" / "cand-ready-1.json").is_file()
    assert (target / "rejected" / "cand-rejected-1.json").is_file()
    record = json.loads((target / "ready" / "cand-ready-1.json").read_text(encoding="utf-8"))
    assert record["candidate"]["state"] == "Ready"
    assert "events" in record and "decisions" in record
    out = capsys.readouterr().out
    assert "nothing was applied" in out.lower()


def test_export_defaults_under_hermes_home(hermes_home, no_git_repo):
    _seed()
    assert _run(["export"]) == 0
    exports = list((hermes_home / "upstream" / "exports").iterdir())
    assert len(exports) == 1
    assert (exports[0] / "index.json").is_file()


def test_scan_boundary_is_printed_in_full(capsys):
    from agent.upstream.scanner import ScanReport

    report = ScanReport(
        repo="NousResearch/hermes-agent", remote="upstream", branch="main",
        from_sha="a" * 40, to_sha="b" * 40, cursor="b" * 40,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:01:00+00:00",
        commits=3, features=1, candidates=2, api_304=1, api_skipped="none")
    upstream_cli._print_scan_report(report, False)
    out = capsys.readouterr().out
    for token in ("repository=NousResearch/hermes-agent", "branch=main",
                  f"from={'a' * 40}", f"to={'b' * 40}", f"cursor={'b' * 40}",
                  "2026-01-01T00:01:00+00:00", "unavailable", "commits"):
        assert token in out


def test_scan_failure_exits_1_without_a_usable_source(tmp_path, hermes_home, monkeypatch, capsys):
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is required for this test")
    repo = tmp_path / "empty-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setattr(upstream_cli, "_repo_root", lambda args: repo)
    assert _run(["scan"]) == 1
    combined = capsys.readouterr()
    assert "scan failed" in combined.out + combined.err


# ---------------------------------------------------------------------------
# No remote-write path
# ---------------------------------------------------------------------------


def test_module_has_no_remote_write_path():
    source = upstream_cli.__file__
    text = open(source, "r", encoding="utf-8").read().lower()
    for marker in ("git push", "gh pr create", "hermes update", "subprocess"):
        assert marker not in text, f"forbidden remote-write marker in module: {marker!r}"


def test_handlers_never_call_git_push_or_update(monkeypatch, hermes_home, no_git_repo):
    """Dispatch every handler with a stubbed package runner and assert no write argv."""
    import agent.upstream.sources as sources_mod

    seen = []

    def fake_runner(argv, cwd, stdin_text, env, timeout):
        seen.append(list(argv))
        return sources_mod.Result(0, "", "")

    monkeypatch.setattr(sources_mod, "_default_runner", fake_runner)
    _seed()
    for argv in (["status"], ["backlog"], ["config"], ["export"],
                 ["integrate", "--candidate", "cand-ready-1"]):
        _run(argv, config={"upstream": {"auto_integrate": False}})
    flat = " ".join(" ".join(map(str, argv)) for argv in seen).lower()
    assert "push" not in flat
    assert "update" not in flat
