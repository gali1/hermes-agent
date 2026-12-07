"""Thin, fail-open hooks for the cache-stability guard.

The request path and the usage-accounting path call these two functions. They
import the guard lazily and swallow every error, so a cache-stability problem can
never break a turn.
"""

from __future__ import annotations

from typing import Any


def before_request(agent: Any, messages: Any, tools: Any = None) -> None:
    """Fingerprint the outgoing request prefix (no-op on any failure)."""
    try:
        from agent.cache_stability.guard import get_guard

        get_guard(agent).before_request(agent, messages, tools)
    except Exception:
        pass


def after_response(agent: Any, usage: Any) -> None:
    """Classify the response's cache behaviour (no-op on any failure)."""
    try:
        from agent.cache_stability.guard import get_guard

        get_guard(agent).after_response(agent, usage)
    except Exception:
        pass
