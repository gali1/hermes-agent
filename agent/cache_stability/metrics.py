"""Honest cache-hit metrics for the cache-stability guard.

Separates a genuinely warm prefix from a cold window after a deliberate reset
and from a provider that simply reported no cache reads, so the UI never labels
a cold turn as a cache regression.
"""

from __future__ import annotations

from dataclasses import dataclass

COLD_MIN_TURNS = 3


@dataclass(frozen=True)
class CacheMetric:
    pct: float | None
    lifetime_pct: float | None
    regime: str  # "warm" | "cold_window" | "cache_off" | "no_data"
    turns: int
    label: str


def _pct(read: int, prompt: int) -> float | None:
    try:
        if prompt <= 0 or read <= 0:
            return None
        return max(0.0, min(100.0, 100.0 * read / prompt))
    except Exception:
        return None


def _label(pct: float | None, lifetime_pct: float | None, regime: str, turns: int) -> str:
    if pct is None and lifetime_pct is None:
        return ""
    session = f" · {lifetime_pct:.0f}% session" if lifetime_pct is not None else ""
    if regime == "cache_off":
        return "cache off" + session
    if regime == "cold_window" and pct is not None:
        return f"{pct:.1f}% (cold, {turns}t)" + session
    if pct is None:
        return session.removeprefix(" · ")
    base = f"{pct:.1f}%"
    if lifetime_pct is not None and abs(lifetime_pct - pct) >= 3:
        return base + session
    return base


def compute(
    *,
    delta_prompt: int,
    delta_read: int,
    lifetime_prompt: int,
    lifetime_read: int,
    baseline_reset: str | None = None,
    turns_since_reset: int = 0,
    warn_below: float = 0.5,
) -> CacheMetric:
    """Classify this turn's cache behaviour (never raises)."""
    try:
        pct = _pct(delta_read, delta_prompt)
        lifetime_pct = _pct(lifetime_read, lifetime_prompt)
        turns = int(turns_since_reset or 0)
        if delta_prompt <= 0:
            regime = "no_data"
        elif baseline_reset in ("model_switch", "compression") and turns < COLD_MIN_TURNS:
            regime = "cold_window"
        elif delta_read == 0:
            regime = "cache_off"
        else:
            regime = "warm"
        label = _label(pct, lifetime_pct, regime, turns)
        return CacheMetric(
            pct=pct,
            lifetime_pct=lifetime_pct,
            regime=regime,
            turns=turns,
            label=label,
        )
    except Exception:
        return CacheMetric(
            pct=None,
            lifetime_pct=None,
            regime="no_data",
            turns=0,
            label="",
        )
