"""Recorded ``gh api`` payloads and scripted transports. No network."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from agent.upstream.scanner import HttpResponse, build_url, parse_link_header


def pr(number: int, title: str, body: str = "", *, merged: bool = True,
       labels: Sequence[str] = (), reviews: Sequence[Mapping[str, Any]] = (),
       user: str = "contributor") -> Dict[str, Any]:
    return {
        "number": number,
        "title": title,
        "body": body,
        "state": "closed",
        "merged": merged,
        "merged_at": "2026-11-17T10:00:00Z" if merged else None,
        "created_at": "2026-11-16T09:00:00Z",
        "updated_at": "2026-11-17T10:00:00Z",
        "html_url": f"https://github.com/NousResearch/hermes-agent/pull/{number}",
        "user": {"login": user},
        "labels": [{"name": label} for label in labels],
        "reviews": [dict(r) for r in reviews],
    }


def issue(number: int, title: str, body: str = "", *, state: str = "closed",
          user: str = "reporter") -> Dict[str, Any]:
    return {
        "number": number,
        "title": title,
        "body": body,
        "state": state,
        "created_at": "2026-11-15T08:00:00Z",
        "html_url": f"https://github.com/NousResearch/hermes-agent/issues/{number}",
        "user": {"login": user},
    }


#: The canonical scenario: PR #101 closes issue #7 and adds a widget loader.
PULL_101 = pr(101, "Add widget loader", "Fixes #7\n\nLoads widgets lazily.",
              labels=["enhancement"],
              reviews=[{"state": "APPROVED", "author_association": "MEMBER"}])
ISSUE_7 = issue(7, "Widget loader missing", "Loading widgets is O(n^2).")
PULL_102 = pr(102, "Fix widget loader empty file", "Follow-up to #101")
ISSUE_9 = issue(9, "Crash on empty widget file", "Closes nothing yet.", state="open")


def bulk_pulls(count: int = 250) -> List[Dict[str, Any]]:
    return [pr(1000 + n, f"Change {n}") for n in range(count)]


@dataclass
class Call:
    url: str
    params: Dict[str, Any]
    headers: Dict[str, str]


@dataclass
class PagedTransport:
    """Serves ``items`` page by page with ``Link`` headers and ETag/304 support."""

    items: List[Any]
    per_page: int = 100
    etag: Optional[str] = 'W/"page-1"'
    calls: List[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.calls = []

    def get(self, path: str, params: Optional[Mapping[str, Any]] = None,
            headers: Optional[Mapping[str, str]] = None) -> HttpResponse:
        params = dict(params or {})
        headers = dict(headers or {})
        self.calls.append(Call(url=build_url(path, params), params=params,
                               headers=headers))
        page = int(params.get("page", 1))
        if self.etag and headers.get("If-None-Match") == self.etag and page == 1:
            return HttpResponse(status=304, headers={"etag": self.etag}, body="")
        per_page = int(params.get("per_page", self.per_page))
        start = (page - 1) * per_page
        chunk = self.items[start:start + per_page]
        response_headers = {"etag": self.etag} if self.etag and page == 1 else {}
        if start + per_page < len(self.items):
            nxt = (f"https://api.github.com/{path}?per_page={per_page}"
                   f"&page={page + 1}")
            response_headers["link"] = f'<{nxt}>; rel="next"'
        return HttpResponse(status=200, headers=response_headers,
                            body=json.dumps(chunk))


@dataclass
class ScriptedTransport:
    """Return the scripted responses in order; records every call."""

    responses: List[HttpResponse]
    calls: List[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.calls = []

    def get(self, path: str, params: Optional[Mapping[str, Any]] = None,
            headers: Optional[Mapping[str, str]] = None) -> HttpResponse:
        params = dict(params or {})
        self.calls.append(Call(url=build_url(path, params), params=params,
                               headers=dict(headers or {})))
        if not self.responses:
            raise AssertionError(f"unexpected gh api call: {build_url(path, params)}")
        return self.responses.pop(0)


@dataclass
class RateLimitThenOk:
    """First ``failures`` calls answer 403 with a zero remaining budget."""

    items: List[Any]
    failures: int = 1
    status: int = 403
    retry_after: Optional[str] = None
    calls: List[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.calls = []
        self._left = self.failures

    def get(self, path: str, params: Optional[Mapping[str, Any]] = None,
            headers: Optional[Mapping[str, str]] = None) -> HttpResponse:
        params = dict(params or {})
        self.calls.append(Call(url=build_url(path, params), params=params,
                               headers=dict(headers or {})))
        if self._left > 0:
            self._left -= 1
            response_headers = {"x-ratelimit-remaining": "0"}
            if self.retry_after:
                response_headers["retry-after"] = self.retry_after
            return HttpResponse(status=self.status, headers=response_headers,
                                body='{"message": "API rate limit exceeded"}')
        return HttpResponse(status=200, headers={"etag": 'W/"ok"'},
                            body=json.dumps(self.items))
