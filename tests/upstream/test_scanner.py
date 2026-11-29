"""Scanner: pagination, ETag short-circuit, rate limits, cursors, refusal."""

from __future__ import annotations

import json

import pytest

from agent.upstream.ledger import STATE_DISCOVERED, Ledger
from agent.upstream.scanner import (
    ApiError,
    HttpResponse,
    RateLimited,
    Scanner,
    build_url,
    parse_gh_headers,
    parse_link_header,
)
from agent.upstream.sources import Git, Source, WriteOperationRefused

from .fixtures_gh import PagedTransport, RateLimitThenOk, ScriptedTransport, bulk_pulls

REPO = "NousResearch/hermes-agent"


def make_scanner(ledger, tmp_path, transport, **kwargs):
    source = Source(remote="upstream", repo=REPO, default_branch="main",
                    url="https://github.com/NousResearch/hermes-agent.git")
    return Scanner(ledger, tmp_path, source=source, transport=transport, **kwargs)


def test_link_header_parsing():
    header = ('<https://api.github.com/x?page=2>; rel="next", '
              '<https://api.github.com/x?page=9>; rel="last"')
    assert parse_link_header(header) == {
        "next": "https://api.github.com/x?page=2",
        "last": "https://api.github.com/x?page=9",
    }


def test_build_url_keeps_per_page_and_page():
    assert build_url("repos/o/r/pulls", {"per_page": 100, "page": 2}) == \
        "repos/o/r/pulls?per_page=100&page=2"


def test_parse_gh_headers_handles_crlf():
    raw = 'HTTP/2.0 304 Not Modified\r\nETag: W/"x"\r\n\r\n'
    response = parse_gh_headers(raw)
    assert response.status == 304
    assert response.header("etag") == 'W/"x"'


def test_parse_gh_headers_reads_status_and_body():
    raw = ("HTTP/2.0 200 OK\nETag: W/\"abc\"\nX-RateLimit-Remaining: 4999\n\n"
           '[{"number": 1}]')
    response = parse_gh_headers(raw)
    assert response.status == 200
    assert response.header("etag") == 'W/"abc"'
    assert response.json() == [{"number": 1}]


def test_pagination_walks_three_pages(ledger, tmp_path):
    transport = PagedTransport(bulk_pulls(250))
    scanner = make_scanner(ledger, tmp_path, transport)
    result = scanner.paginate(f"repos/{REPO}/pulls", kind="pulls")

    assert result.status == 200
    assert result.pages == 3
    assert len(result.items) == 250
    assert [str(c.params.get("page", 1)) for c in transport.calls] == ["1", "2", "3"]
    assert all(str(c.params["per_page"]) == "100" for c in transport.calls)
    cursor = ledger.get_cursor(REPO + "@upstream", "pulls")
    assert cursor["last_page"] == 3
    assert cursor["etag"] == 'W/"page-1"'


def test_etag_304_short_circuits_the_second_scan(ledger, tmp_path):
    transport = PagedTransport(bulk_pulls(120))
    first = make_scanner(ledger, tmp_path, transport)
    one = first.paginate(f"repos/{REPO}/pulls", kind="pulls")
    assert one.pages == 2 and len(one.items) == 120

    second = make_scanner(ledger, tmp_path, transport)
    two = second.paginate(f"repos/{REPO}/pulls", kind="pulls")
    assert two.not_modified and two.cached
    assert two.items == []
    assert transport.calls[-1].headers.get("If-None-Match") == 'W/"page-1"'
    assert len(transport.calls) == 3  # two pages, then one 304


def test_rate_limit_backs_off_then_succeeds(ledger, tmp_path):
    sleeps = []
    transport = RateLimitThenOk(bulk_pulls(3), failures=1, retry_after="2")
    scanner = make_scanner(ledger, tmp_path, transport, sleep=sleeps.append)
    result = scanner.paginate(f"repos/{REPO}/pulls", kind="pulls")
    assert len(result.items) == 3
    assert sleeps == [2.0]
    assert scanner.backoffs == [2.0]
    assert len(transport.calls) == 2


def test_rate_limit_exhaustion_raises(ledger, tmp_path):
    sleeps = []
    transport = RateLimitThenOk(bulk_pulls(1), failures=5, status=429)
    scanner = make_scanner(ledger, tmp_path, transport, max_retries=2,
                           sleep=sleeps.append)
    with pytest.raises(RateLimited):
        scanner.paginate(f"repos/{REPO}/pulls", kind="pulls")
    assert sleeps == [1.0, 2.0]


def test_git_push_is_refused_before_any_subprocess(tmp_path):
    git = Git(tmp_path)
    with pytest.raises(WriteOperationRefused):
        git.run("push", "origin", "main", allow_write=True)


def test_scanner_refuses_write_operations(ledger, tmp_path):
    scanner = make_scanner(ledger, tmp_path, PagedTransport([]))
    with pytest.raises(WriteOperationRefused):
        scanner.execute(["git", "push", "origin", "main"])
    with pytest.raises(WriteOperationRefused):
        scanner.execute(["gh", "pr", "create", "--title", "x"])
    with pytest.raises(WriteOperationRefused):
        scanner.execute(["hermes", "update"])


def test_gh_api_write_methods_are_refused(ledger, tmp_path):
    from agent.upstream.sources import audit_gh_argv

    for argv in (["gh", "api", "--method", "POST", "repos/o/r/issues"],
                 ["gh", "api", "-f", "title=x", "repos/o/r/issues"],
                 ["gh", "api", "--method=DELETE", "repos/o/r"]):
        with pytest.raises(WriteOperationRefused):
            audit_gh_argv(argv)
    audit_gh_argv(["gh", "api", "-i", "repos/o/r/pulls?per_page=100"])


def test_scan_creates_features_and_is_idempotent(bundle, ledger):
    bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                  "feat: add widget loader (#101)", extra_files={
                      "tests/test_widget_loader.py": "def test_load():\n    assert True\n"})
    bundle.commit("agent/widgets/loader.py", "def load():\n    return [1]\n",
                  "fix: widget loader returns items (#101)")
    bundle.commit("docs/widgets.md", "# Widgets\n", "docs: describe widgets")

    from agent.upstream import sources

    git = Git(bundle.local)
    source = sources.resolve_source(git, remote="upstream")
    scanner = Scanner(ledger, bundle.local, source=source, git=git,
                      transport=PagedTransport([]))
    report = scanner.scan()

    assert report.commits >= 4
    assert report.features >= 2
    assert report.to_sha == git.rev("upstream/main")
    boundary = report.boundary()
    assert boundary["repository"] == REPO
    assert boundary["branch"] == "main"
    assert boundary["to_sha"] == report.to_sha
    assert boundary["api_cursor"] == report.to_sha

    candidates_after_first = len(ledger.list_candidates())
    assert candidates_after_first >= 2

    scanner.scan()
    assert len(ledger.list_candidates()) == candidates_after_first
    assert ledger.get_cursor(source.source_key, "commits")["last_sha"] == report.to_sha


def test_pull_requests_use_since_and_per_page(ledger, tmp_path):
    transport = PagedTransport([])
    scanner = make_scanner(ledger, tmp_path, transport)
    scanner.pull_requests(since="2026-11-01T00:00:00Z")
    call = transport.calls[0]
    assert call.params["per_page"] == 100
    assert call.params["state"] == "closed"
    assert call.params["since"] == "2026-11-01T00:00:00Z"


def test_no_transport_means_api_is_skipped(bundle, ledger):
    from agent.upstream import sources

    git = Git(bundle.local)
    source = sources.resolve_source(git, remote="upstream")
    scanner = Scanner(ledger, bundle.local, source=source, git=git, transport=None)
    report = scanner.scan()
    assert "api disabled" in report.api_skipped
    assert report.candidates >= 1
