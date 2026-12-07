"""Configuration for the cache-stability guard.

Reads the optional ``cache.stability`` block from the live agent config and
overrides it with ``HERMES_CACHE_STABILITY*`` env vars. Defaults are observe-only
and cheap, so the guard can ship on by default without changing behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheStabilityConfig:
    enabled: bool = True
    record_breaks: bool = True
    warn_below: float = 0.5
    guard_mode: str = "observe"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_config(agent=None) -> CacheStabilityConfig:
    """Return the effective cache-stability config (never raises)."""
    block: dict = {}
    try:
        cfg = getattr(agent, "config", None)
        if isinstance(cfg, dict):
            cache = cfg.get("cache")
            if isinstance(cache, dict):
                stability = cache.get("stability")
                if isinstance(stability, dict):
                    block = stability
    except Exception:
        block = {}
    try:
        warn_below = float(block.get("warn_below", 0.5) or 0.5)
    except (TypeError, ValueError):
        warn_below = 0.5
    return CacheStabilityConfig(
        enabled=_env_bool("HERMES_CACHE_STABILITY", bool(block.get("enabled", True))),
        record_breaks=_env_bool(
            "HERMES_CACHE_STABILITY_RECORD", bool(block.get("record_breaks", True))
        ),
        warn_below=warn_below,
        guard_mode=str(block.get("guard_mode", "observe") or "observe").strip().lower(),
    )
