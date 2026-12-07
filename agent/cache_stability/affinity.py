"""Conversation-affinity helpers for the cache-stability guard.

The affinity key pins a conversation to one upstream backend; a rotation means
the provider's prompt cache no longer follows the conversation. Both helpers are
fail-open.
"""

from __future__ import annotations


def stable_affinity(agent, session_id=None) -> str:
    """Resolve and remember the conversation's affinity key ("" when unknown)."""
    try:
        from agent.opencode_affinity import resolve_affinity_key

        key = resolve_affinity_key(session_id or getattr(agent, "session_id", None))
        if key:
            agent._cache_stability_affinity = key
        return key or ""
    except Exception:
        return ""


def note_affinity(agent, key: str) -> str | None:
    """Record ``key`` and report a rotation when it changed (else None)."""
    try:
        prev = getattr(agent, "_cache_stability_affinity", None)
        agent._cache_stability_affinity = key
        if prev and key and prev != key:
            return "affinity_rotation"
        return None
    except Exception:
        return None
