"""Dependency closure and the Blocked (dependency) → Ready transition."""

from __future__ import annotations

from pathlib import Path

from agent.upstream import deps
from agent.upstream.ledger import STATE_BLOCKED, STATE_INTEGRATED, STATE_READY
from agent.upstream.sources import Git

REPO = "NousResearch/hermes-agent"


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_python_imports_walks_ast(tmp_path):
    path = write(tmp_path, "mod.py",
                 "import os\nimport yaml\nfrom agent.upstream import ledger\n"
                 "from . import sibling\n")
    # Order is not part of the contract (the walker returns a deterministic sorted
    # list); membership is.
    assert deps.python_imports(path) == sorted(
        ["agent.upstream", "os", "yaml", ".sibling"])


def test_static_closure_separates_external_from_local(tmp_path):
    write(tmp_path, "agent/__init__.py", "")
    write(tmp_path, "tools/__init__.py", "")
    write(tmp_path, "feature.py", "import yaml\nimport agent.thing\nimport tools.registry\n")
    report = deps.static_closure(tmp_path, ["feature.py"])
    assert "yaml" in report.external_imports
    assert "agent" not in report.external_imports
    assert "tools" not in report.external_imports


def test_symbol_defined_and_callers(tmp_path):
    write(tmp_path, "agent/loader.py",
          "def load_widget(path):\n    return path\n\n"
          "def use():\n    return load_widget('x')\n")
    write(tmp_path, "agent/caller.py", "from agent.loader import load_widget\n"
                                       "load_widget('y')\n")
    assert deps.symbol_defined(tmp_path, "load_widget")
    assert not deps.symbol_defined(tmp_path, "missing_widget")
    callers = deps.find_callers(tmp_path, "load_widget", exclude=["agent/loader.py"])
    assert callers and callers[0].startswith("agent/caller.py:")


def test_config_keys_and_package_names_from_diff():
    diff = (
        "--- a/hermes_cli/config_defaults.py\n"
        "+++ b/hermes_cli/config_defaults.py\n"
        "+    \"upstream.mode\": \"off\",\n"
        "+    \"upstream.interval_hours\": 6,\n"
        "-    \"old.key\": 1,\n"
    )
    assert deps.config_keys_added(diff) == ["upstream.mode", "upstream.interval_hours"]
    packages = deps.package_names_added(
        '--- a/pyproject.toml\n+++ b/pyproject.toml\n+"httpx>=0.27",\n+"tomli"\n')
    assert "httpx" in packages


def test_analyze_flags_migrations_packages_and_entrypoints(bundle):
    bundle.commit("hermes_cli/config_defaults.py",
                  'DEFAULTS = {\n    "upstream.mode": "off",\n}\n',
                  "feat: add upstream config (#101)",
                  extra_files={
                      "pyproject.toml": "[project]\nname = \"hermes\"\n"
                                        "dependencies = [\n    \"httpx>=0.27\",\n]\n",
                      "toolsets.py": "TOOLSETS = {}\n",
                      "hermes_state_schema.py": "SCHEMA_VERSION = 4\n",
                      "tests/test_upstream_config.py": "def test(): pass\n",
                  })
    bundle.fetch()
    git = Git(bundle.local)
    files = deps.changed_files(git, "HEAD", "upstream/main")
    report = deps.analyze(git, repo_root=bundle.local, files=files,
                          base_ref="HEAD", head_ref="upstream/main")
    assert "upstream.mode" in report.config_keys
    assert "hermes_state_schema.py" in report.migrations
    assert "httpx" in report.packages
    assert "toolsets.py" in report.entry_points
    assert any(t.startswith("tests/") for t in report.tests)
    assert report.closed


def test_missing_prerequisite_blocks_and_is_reported(ledger):
    ledger.upsert_candidate({"id": "cand-a", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "needs B",
                             "requires": ["cand-b"]})
    ledger.upsert_candidate({"id": "cand-b", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "b" * 40, "title": "prerequisite B"})
    report = deps.analyze(Git(Path(".")), repo_root=Path("."), files=[],
                          prerequisites=["cand-b"], ledger=ledger)
    assert report.blocked and report.blocked_by == ["cand-b"]
    assert deps.apply_to_candidate(ledger, "cand-a", report) == STATE_BLOCKED
    assert ledger.get_candidate("cand-a").state == STATE_BLOCKED
    assert "missing prerequisite" in ledger.get_candidate("cand-a").state_reason


def test_blocked_candidate_is_unblocked_when_prerequisite_integrates(bundle, ledger):
    git = Git(bundle.local)
    sha = bundle.commit("agent/widget.py", "W = 1\n", "feat: widget")
    bundle.fetch()
    ledger.upsert_candidate({"id": "cand-b", "repo": REPO, "origin_type": "feature",
                             "origin_ref": sha, "title": "widget"})
    ledger.upsert_candidate({"id": "cand-a", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "uses widget",
                             "requires": ["cand-b"]},
                            state=STATE_BLOCKED)
    assert deps.recheck_blocked(ledger, git) == []
    ledger.set_state("cand-b", STATE_INTEGRATED, reason="applied")
    promoted = deps.recheck_blocked(ledger, git)
    assert promoted == ["cand-a"]
    assert ledger.get_candidate("cand-a").state == STATE_READY
    decisions = [d for d in ledger.decisions("cand-a") if d["gate"] == "dependency"]
    assert decisions[-1]["decision"] == "pass"


def test_prerequisite_present_by_commit_in_head(bundle, ledger):
    git = Git(bundle.local)
    sha = git.rev("HEAD")
    assert deps.prerequisite_present(ledger, git, sha)
    assert not deps.prerequisite_present(ledger, git, "f" * 40)


def test_missing_symbol_is_not_closed(tmp_path):
    write(tmp_path, "agent/x.py", "import yaml\n")
    report = deps.analyze(Git(tmp_path), repo_root=tmp_path, files=["agent/x.py"],
                          symbols=["nonexistent_helper"], ledger=None)
    assert report.missing_symbols == ["nonexistent_helper"]
    assert report.closed is False
