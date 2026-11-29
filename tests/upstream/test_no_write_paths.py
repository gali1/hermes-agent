"""RUSIE must have no write path: static scan + runtime spy on every subprocess."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest


PACKAGE = Path(__file__).resolve().parents[2] / "agent" / "upstream"
FORBIDDEN_COMMANDS = ("push", "hermes update", "pr create")
FORBIDDEN_EXACT = {"push", "update"}
RUNNERS = {"run", "execute", "Popen", "check_output", "check_call", "call", "system"}


def package_sources():
    return sorted(PACKAGE.glob("*.py"))


def test_scanner_refuses_a_request_that_names_a_write(ledger, tmp_path):
    from agent.upstream.scanner import Scanner
    from agent.upstream.sources import Source, WriteOperationRefused

    scanner = Scanner(ledger, tmp_path,
                      source=Source("upstream", "NousResearch/hermes-agent", "main"),
                      transport=None)
    for request in ("scan then push to main", "gh pr create for the fix",
                    "merge into main when green", "force-push the fork"):
        with pytest.raises(WriteOperationRefused):
            scanner.assert_read_only(request)
    scanner.assert_read_only("scan repos/NousResearch/hermes-agent/pulls")


def test_package_has_sources():
    assert package_sources(), "agent/upstream must exist"


def test_no_source_line_invokes_a_forbidden_command():
    offenders = []
    for path in package_sources():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            lowered = line.lower()
            if any(marker in lowered for marker in ("git push", "gh pr create",
                                                    "hermes update")):
                if re.search(r"\b(?:run|execute|Popen|check_output|check_call|system|call)"
                             r"\s*\(", line):
                    offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, offenders


def test_no_constant_push_argument_is_passed_to_a_runner():
    offenders = []
    for path in package_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "attr", None) or getattr(func, "id", None)
            if name not in RUNNERS:
                continue
            for arg in node.args:
                values = []
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    values = [arg.value]
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    values = [el.value for el in arg.elts
                              if isinstance(el, ast.Constant) and isinstance(el.value, str)]
                for value in values:
                    normalised = value.strip().lower()
                    if normalised in FORBIDDEN_EXACT:
                        offenders.append(f"{path.name}:{node.lineno}: {value!r}")
                    if normalised in ("hermes update", "gh pr create", "git push"):
                        offenders.append(f"{path.name}:{node.lineno}: {value!r}")
    assert not offenders, offenders


def test_package_never_imports_hermes_update():
    for path in package_sources():
        text = path.read_text(encoding="utf-8")
        assert "update_cmd" not in text or "hermes_cli.update_cmd_git" in text, path.name
        assert "from hermes_cli.update_cmd import" not in text


def test_only_audited_modules_touch_subprocess():
    for path in package_sources():
        text = path.read_text(encoding="utf-8")
        if "import subprocess" in text:
            assert path.name in ("sources.py", "integrate.py", "verify.py"), path.name


def test_scanner_refuses_push_and_hermes_update_at_runtime(ledger, tmp_path):
    from agent.upstream.scanner import Scanner
    from agent.upstream.sources import Git, Source, WriteOperationRefused

    scanner = Scanner(ledger, tmp_path,
                      source=Source("upstream", "NousResearch/hermes-agent", "main"),
                      transport=None)
    with pytest.raises(WriteOperationRefused):
        scanner.execute(["git", "push", "origin", "main"])
    with pytest.raises(WriteOperationRefused):
        scanner.execute(["hermes", "update"])
    with pytest.raises(WriteOperationRefused):
        Git(tmp_path).run("push", check=False, allow_write=True)


def test_full_scan_and_batch_never_spawn_a_write(monkeypatch, bundle, ledger):
    """Spy on the process runner for a real scan + real batch integration."""
    from agent.upstream import integrate as integ
    from agent.upstream import scanner as scan_mod, sources
    from agent.upstream.features import group_commits, persist_groups
    from agent.upstream.sources import Git, Result

    real_runner = sources._default_runner
    seen = []

    def spy(argv, cwd, stdin_text, env, timeout):
        seen.append([str(a) for a in argv])
        return real_runner(argv, cwd, stdin_text, env, timeout)

    monkeypatch.setattr(sources, "_default_runner", spy)

    bundle.commit("agent/widgets/loader.py", "X = 1\n", "feat: widget (#601)",
                  extra_files={"tests/test_widget.py": "def test(): assert True\n"})
    git = Git(bundle.local)
    source = sources.resolve_source(git, remote="upstream")
    scanner = scan_mod.Scanner(ledger, bundle.local, source=source, git=git, transport=None)
    scanner.scan()

    group = group_commits([
        {"sha": git.out("log", "-1", "--format=%H", "upstream/main"),
         "subject": "feat: widget (#601)", "body": "", "author": "Upstream Dev",
         "date": "2026-11-20T00:00:00Z",
         "files": ["agent/widgets/loader.py", "tests/test_widget.py"]}], repo=source.repo)[0]
    fid = persist_groups(ledger, [group])[0]
    cid = f"cand:{fid}"
    ledger.set_state(cid, "Ready", reason="test", actor="test")

    integrator = integ.Integrator(ledger, bundle.local,
                                  command_runner=lambda *a, **k: Result(0, "", ""))
    integrator.integrate_batch(candidate_ids=[cid], run_tests=False)

    assert seen, "the spy must observe the git commands"
    forbidden = [argv for argv in seen
                 if any(str(token).lower() in ("push",) for token in argv[1:2])
                 or argv[:2] == ["hermes", "update"]]
    assert forbidden == []
    for argv in seen:
        assert argv[0] in ("git", "python", "python3", "gh", "pytest") or \
            "python" in argv[0].lower()


def test_ledger_path_is_the_single_sqlite_file():
    from agent.upstream.ledger import default_path

    path = default_path()
    assert path.name == "rusie.db" and path.parent.name == "upstream"
