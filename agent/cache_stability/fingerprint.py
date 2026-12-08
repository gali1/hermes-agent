"""Stable-prefix fingerprints for the cache-stability guard.

Each request is reduced to a small set of hashed components that must stay
byte-identical for the provider's prompt cache to hit. Comparing consecutive
fingerprints tells the guard *why* a prefix broke.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

#: Optional native accelerator; set ``HERMES_NATIVE=0`` to force hashlib.
_NATIVE = os.environ.get("HERMES_NATIVE", "1") != "0"
try:
    if not _NATIVE:
        raise ImportError
    from hermes_native import blake2b_hex as _native_blake2b_hex
except Exception:  # pragma: no cover - optional accelerator
    _native_blake2b_hex = None

_PRIORITY = (
    ("model", "model_switch"),
    ("system_stable", "system_prompt_rebuild"),
    ("system_context", "system_prompt_rebuild"),
    ("tools", "toolset_change"),
    ("skills", "skills_change"),
    ("history_head", "history_rewrite"),
    ("elision_marker", "sssm_elision_shift"),
    ("affinity", "affinity_rotation"),
)


def _hash(text: str) -> str:
    if _native_blake2b_hex is not None:
        try:
            return _native_blake2b_hex(text)
        except Exception:  # pragma: no cover - accelerator fallback
            pass
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


@dataclass(frozen=True)
class StablePrefixFingerprint:
    digest: str
    components: dict[str, str]

    @classmethod
    def from_agent(
        cls, agent, messages=None, tools=None
    ) -> StablePrefixFingerprint:
        try:
            components: dict[str, str] = {}
            try:
                cached = getattr(agent, "_cached_system_prompt", None)
                if not isinstance(cached, str) or not cached:
                    cached = getattr(agent, "_cached_system_prompt_static", None)
                if isinstance(cached, str) and cached:
                    components["system_stable"] = _hash(cached)
            except Exception:
                pass
            try:
                effective_tools = (
                    tools if tools is not None else (getattr(agent, "tools", None) or [])
                )
                payload = json.dumps(
                    effective_tools,
                    sort_keys=True,
                    default=str,
                    separators=(",", ":"),
                )
                components["tools"] = _hash(payload)
            except Exception:
                pass
            try:
                from agent.cache_stability.affinity import stable_affinity

                components["affinity"] = _hash(stable_affinity(agent))
            except Exception:
                pass
            try:
                components["model"] = _hash(
                    f"{agent.provider}|{agent.model}|{getattr(agent, 'api_mode', '')}"
                )
            except Exception:
                pass
            try:
                cached_skills = getattr(agent, "_cached_skills_prompt", None)
                if isinstance(cached_skills, str):
                    components["skills"] = _hash(cached_skills)
            except Exception:
                pass
            try:
                _msgs = list(messages or [])
                components["history_head"] = _hash(
                    json.dumps(
                        _msgs[:6], sort_keys=True, default=str, separators=(",", ":")
                    )
                )
                components["elision_marker"] = _hash(
                    next(
                        (
                            m["content"]
                            for m in _msgs
                            if isinstance(m, dict)
                            and isinstance(m.get("content"), str)
                            and m["content"].startswith("[sssm:elided")
                        ),
                        "",
                    )
                )
            except Exception:
                pass
            digest = _hash(
                json.dumps(components, sort_keys=True, separators=(",", ":"))
            )
            return cls(digest=digest, components=components)
        except Exception:
            return cls(digest="", components={})


def diff(
    prev: StablePrefixFingerprint | None,
    cur: StablePrefixFingerprint | None,
) -> str:
    """Return the cause of the first differing component (never raises)."""
    try:
        if prev is None or cur is None:
            return "none"
        before = prev.components or {}
        after = cur.components or {}
        for key, cause in _PRIORITY:
            old = before.get(key)
            new = after.get(key)
            if old is None or new is None:
                continue
            if old != new:
                return cause
        return "none"
    except Exception:
        return "none"
