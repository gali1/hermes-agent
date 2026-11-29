"""Local comparison: already-present detection, ownership, user-file inventory."""

from __future__ import annotations

from pathlib import Path

from agent.upstream import compare as cmp
from agent.upstream.features import group_commits
from agent.upstream.sources import Git

REPO = "NousResearch/hermes-agent"


def collect(bundle, *shas):
    git = Git(bundle.local)
    commits = []
    for sha in shas:
        raw = git.out("log", "-1", "--format=%H%x00%an%x00%aI%x00%s%x00%b", sha)
        parts = raw.split("\x00")
        files = git.out("diff-tree", "--no-commit-id", "--name-only", "-r", sha).splitlines()
        commits.append({"sha": parts[0], "author": parts[1], "date": parts[2],
                        "subject": parts[3], "body": parts[4] if len(parts) > 4 else "",
                        "files": files})
    return group_commits(commits, repo=REPO)[0]


def test_missing_when_nothing_local_matches(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                        "feat: add widget loader (#101)")
    bundle.fetch()
    group = collect(bundle, sha)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.MISSING
    assert result.needs_integration


def test_present_and_equivalent_by_patch_id(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                        "feat: add widget loader (#101)")
    bundle.fetch()
    # The same change, re-authored locally with a different message.
    bundle.commit_local("agent/widgets/loader.py", "def load():\n    return []\n",
                        "salvage: loader from upstream")
    group = collect(bundle, sha)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.EQUIVALENT
    assert result.matched_members == [sha]


def test_present_and_equivalent_by_provenance_trailer(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                        "feat: add widget loader (#101)")
    bundle.fetch()
    bundle.commit_local("agent/notes.md", "note\n",
                        "integrated widget loader\n\n"
                        f"Upstream-Commit: {sha}\nRUSIE-Candidate: cand-1\n"
                        "RUSIE-Batch: 001")
    group = collect(bundle, sha)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.EQUIVALENT
    assert result.evidence["trailers"]
    assert cmp.trailer_lookup(Git(bundle.local), sha)
    assert cmp.trailer_lookup(Git(bundle.local), "f" * 40) == []


def test_partially_implemented_when_only_one_commit_is_present(bundle, ledger):
    first = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                          "feat: add widget loader (#101)")
    second = bundle.commit("agent/widgets/loader.py", "def load():\n    return [1]\n",
                           "fix: loader returns items (#101)")
    bundle.fetch()
    bundle.commit_local("agent/widgets/loader.py", "def load():\n    return []\n",
                        "salvage: first half")
    group = collect(bundle, first, second)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.PARTIAL
    assert result.matched_members == [first]
    assert result.missing_members == [second]


def test_superseded_when_upstream_reverted_it(bundle, ledger):
    first = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                          "feat: add widget loader (#101)")
    revert = bundle.commit("agent/widgets/loader.py", "def load():\n    return None\n",
                           'Revert "feat: add widget loader (#101)"')
    bundle.fetch()
    group = collect(bundle, first, revert)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.SUPERSEDED


def test_ownership_classes_from_git_log(bundle, ledger):
    git = Git(bundle.local)
    base = cmp.merge_base(git, "HEAD", "upstream/main")
    bundle.commit_local("agent/core.py", "def core():\n    return 99\n",
                        "custom: local core behaviour")
    bundle.commit_local("agent/custom_widget.py", "CUSTOM = True\n", "custom: widget")
    bundle.commit_local("agent/integrated.py", "X = 1\n",
                        "integrated: upstream thing\n\nUpstream-Commit: " + "a" * 40)

    assert cmp.ownership(git, "agent/core.py", merge_base=base) == cmp.MODIFIED_UPSTREAM
    assert cmp.ownership(git, "agent/custom_widget.py", merge_base=base) == cmp.CUSTOM
    assert cmp.ownership(git, "agent/integrated.py", merge_base=base) == cmp.INTEGRATED
    assert cmp.ownership(git, "README.md", merge_base=base) == cmp.ORIGINAL_UPSTREAM
    assert cmp.ownership_for_config("pyproject.toml") == cmp.LOCAL_CONFIG


def test_inventory_sees_untracked_and_ignored_user_files(bundle):
    write = bundle.local / ".gitignore"
    write.write_text("*.secret\n", encoding="utf-8")
    (bundle.local / "notes.txt").write_text("user notes\n", encoding="utf-8")
    (bundle.local / "creds.secret").write_text("do not delete\n", encoding="utf-8")
    inv = cmp.inventory(Git(bundle.local))
    assert "notes.txt" in inv.untracked
    assert "creds.secret" in inv.ignored
    assert "notes.txt" in inv.user_owned and "creds.secret" in inv.user_owned
    assert inv.as_dict()["user_owned_count"] >= 2


def test_conflicting_when_feature_touches_custom_local_code(bundle, ledger):
    (bundle.local / "agent").mkdir(exist_ok=True)
    bundle.commit_local("agent/custom_widget.py", "LOCAL = 'mine'\n", "custom: my widget")
    sha = bundle.commit("agent/custom_widget.py", "UPSTREAM = 'theirs'\n",
                        "feat: rework custom widget (#101)")
    bundle.fetch()
    group = collect(bundle, sha)
    result = cmp.compare(ledger, Git(bundle.local), group, upstream_ref="upstream/main",
                         repo_root=bundle.local)
    assert result.state == cmp.CONFLICTING
    assert result.ownership["agent/custom_widget.py"] == cmp.CUSTOM
    assert result.needs_review


def test_compare_to_state_mapping():
    from agent.upstream import ledger as L

    assert cmp.compare_to_state(cmp.Comparison(cmp.EQUIVALENT, "")) == L.STATE_ALREADY_PRESENT
    assert cmp.compare_to_state(cmp.Comparison(cmp.MISSING, "")) == L.STATE_CLASSIFIED
    assert cmp.compare_to_state(cmp.Comparison(cmp.CONFLICTING, "")) == L.STATE_NEEDS_REVIEW
    assert cmp.compare_to_state(cmp.Comparison(cmp.SUPERSEDED, "")) == L.STATE_SUPERSEDED


def test_patch_id_is_stable_across_rebases(bundle):
    git = Git(bundle.local)
    sha = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                        "feat: add widget loader (#101)")
    bundle.fetch()
    first = cmp.compute_patch_id(git, sha)
    assert first and len(first) >= 16
    # Re-author the same diff locally: different commit, same patch-id.
    bundle.commit_local("agent/widgets/loader.py", "def load():\n    return []\n",
                        "different message")
    local_sha = git.rev("HEAD")
    assert cmp.compute_patch_id(git, local_sha) == first
