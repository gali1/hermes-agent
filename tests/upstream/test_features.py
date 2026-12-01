"""Feature-first grouping: PR / issue / follow-up / revert / path overlap."""

from __future__ import annotations

from agent.upstream.features import (
    FeatureGroup,
    group_commits,
    is_fixup,
    persist_groups,
    revert_target,
)

REPO = "NousResearch/hermes-agent"


def commit(marker: str, subject: str, *, body: str = "", files=(), date="2026-11-01T00:00:00Z",
           symbols=()) -> dict:
    return {"sha": marker * 40, "subject": subject, "body": body, "files": list(files),
            "symbols": list(symbols), "date": date, "author": "Upstream Dev"}


def a_f_example():
    return [
        commit("a", "feat: add widget loader (#101)", body="Fixes #7",
               files=["agent/widget.py"], date="2026-11-01T00:00:00Z"),
        commit("b", "fix: widget loader follow-up", body="follow-up to #101",
               files=["agent/widget.py"], date="2026-11-02T00:00:00Z"),
        commit("c", "fix: widget edge case (#101)", files=["agent/widget.py"],
               date="2026-11-03T00:00:00Z"),
        commit("d", 'Revert "feat: add widget loader (#101)"',
               body=f"This reverts commit {'b' * 40}.",
               files=["agent/widget.py"], date="2026-11-04T00:00:00Z"),
        commit("e", "fixup! feat: add widget loader (#101)", files=["agent/widget.py"],
               date="2026-11-05T00:00:00Z"),
        commit("f", "chore: widget formatting", files=["agent/widget.py"],
               date="2026-11-06T00:00:00Z"),
    ]


def test_a_to_f_become_one_feature():
    groups = group_commits(a_f_example(), repo=REPO)
    assert len(groups) == 1
    group = groups[0]
    assert len(group.members) == 6
    assert group.origin.sha == "a" * 40
    assert group.issues == [7]
    assert group.prs == [101]
    assert "same-pr#101" in group.join_reasons
    assert any(r.startswith("follow-up-to-pr#101") for r in group.join_reasons)
    assert "fixup" in group.join_reasons
    assert any(r.startswith("path-overlap") for r in group.join_reasons)
    assert group.confirmed is False, "path-overlap must wait for Role 3 confirmation"


def test_revert_removes_the_member_from_the_series():
    groups = group_commits(a_f_example(), repo=REPO)
    group = groups[0]
    assert "b" * 40 in group.reverted_shas
    assert "b" * 40 not in [m.sha for m in group.effective_members]
    revert_member = [m for m in group.members if m.sha == "d" * 40][0]
    assert revert_member.role == "revert"


def test_follow_up_joins_an_existing_group():
    groups = group_commits([
        commit("a", "feat: add widget loader (#101)", files=["agent/widget.py"]),
        commit("b", "fix: loader typo", body="follow-up to #101",
               files=["agent/other.py"], date="2026-11-02T00:00:00Z"),
    ], repo=REPO)
    assert len(groups) == 1
    assert [m.sha[0] for m in groups[0].members] == ["a", "b"]
    assert [m.role for m in groups[0].members] == ["member", "follow_up"]


def test_fixup_joins_by_subject():
    groups = group_commits([
        commit("a", "feat: add widget loader", files=["agent/widget.py"]),
        commit("b", "fixup! feat: add widget loader", files=["agent/widget.py"],
               date="2026-11-02T00:00:00Z"),
    ], repo=REPO)
    assert len(groups) == 1
    assert groups[0].members[1].role == "fixup"


def test_unrelated_commits_stay_separate():
    groups = group_commits([
        commit("a", "feat: add widget loader (#101)", files=["agent/widget.py"]),
        commit("b", "docs: rewrite readme", files=["README.md"],
               date="2026-11-02T00:00:00Z"),
    ], repo=REPO)
    assert len(groups) == 2


def test_path_overlap_outside_30_days_does_not_join():
    groups = group_commits([
        commit("a", "feat: add widget loader (#101)", files=["agent/widget.py"],
               date="2026-01-01T00:00:00Z"),
        commit("b", "chore: widget formatting", files=["agent/widget.py"],
               date="2026-03-01T00:00:00Z"),
    ], repo=REPO)
    assert len(groups) == 2


def test_symbol_overlap_joins_within_the_window():
    groups = group_commits([
        commit("a", "feat: add widget loader (#101)", files=["agent/widget.py"],
               symbols=["load_widget"], date="2026-11-01T00:00:00Z"),
        commit("b", "refactor: internal rename", files=["agent/loader_impl.py"],
               symbols=["load_widget"], date="2026-11-05T00:00:00Z"),
    ], repo=REPO)
    assert len(groups) == 1


def test_fully_reverted_feature_is_marked():
    groups = group_commits([
        commit("a", "feat: add widget loader (#101)", files=["agent/widget.py"]),
        commit("b", 'Revert "feat: add widget loader (#101)"',
               body=f"This reverts commit {'a' * 40}.",
               files=["agent/widget.py"], date="2026-11-02T00:00:00Z"),
    ], repo=REPO)
    assert groups[0].fully_reverted is True
    assert groups[0].effective_members == []


def test_persist_groups_is_idempotent(ledger):
    groups = group_commits(a_f_example(), repo=REPO)
    first = persist_groups(ledger, groups)
    second = persist_groups(ledger, groups)
    assert first == second
    assert len(ledger.list_candidates()) == 1
    feature = ledger.get_feature(first[0])
    assert len(feature["members"]) == 6
    assert ledger.get_feature(first[0])["merged_pr"] == "#101"


def test_revert_target_parsing():
    assert revert_target('Revert "feat: x (#12)"', "This reverts commit abcdef123456.") == {
        "title": "feat: x (#12)", "sha": "abcdef123456", "pr": 12}
    assert revert_target("feat: x") is None
    assert is_fixup("squash! feat: x") and not is_fixup("feat: fixup")
