"""Configuration for the Adaptive Skill Intelligence Layer (Release 2, Phase 16).

Everything lives under ``skills.adaptive`` in ``config.yaml``.  Defaults are
deliberately inert: ``mode: off`` means the controller is never constructed and
``.adaptive.db`` is never opened (16.1 rule 1).

No module here reads conversation content; ``load_config`` only reads config.
"""

from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MODES = ("off", "always", "auto", "semi")
LEVELS = ("Dormant", "Passive", "Prepared", "Ready", "Active", "Intensive", "Critical")

#: Score band edges per activation level (16.4).  A score of exactly the upper
#: bound of a band stays in that band; ``100`` is Critical.
LEVEL_BANDS = (
    ("Dormant", 0, 9),
    ("Passive", 10, 24),
    ("Prepared", 25, 39),
    ("Ready", 40, 59),
    ("Active", 60, 74),
    ("Intensive", 75, 89),
    ("Critical", 90, 100),
)

DEFAULTS: Dict[str, Any] = {
    "mode": "off",
    "profile": "universal",
    "max_active": 4,
    "max_injected_tokens": 6000,
    "shadow_tasks": 30,
    "parallel": True,
    "learning": None,          # None -> derived from mode (semi: on, else off)
    "max_retries": 2,
    "weights": {
        "task_relevance": 25,
        "predicted_improvement": 20,
        "historical_effectiveness": 15,
        "task_complexity": 15,
        "coactivation": 10,
        "effort_savings": 10,
        "continuity": 5,
    },
    "penalties": {
        "token_cost": 12,
        "overlap": 15,
        "conflict": 10,
        "coordination": 8,
    },
    "hysteresis": {
        "enter_active": 60,
        "drop_below_ready": 45,
        "drop_turns": 2,
        "min_dwell": 2,
    },
    "promotion": {
        "min_observations": 10,
        "min_sessions": 3,
        "min_days": 3,
        "min_confidence": 0.80,
        "half_life_days": 14.0,
        "demotion_window": 10,
        "group_min_categories": 2,
    },
    # Contexts that run the controller in Passive only (16.5).
    "contexts": {
        "cli": "full",
        "tui": "full",
        "gateway": "full",
        "api": "full",
        "cron": "passive",
        "subagent": "passive",
        "curator": "passive",
    },
}


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class AdaptiveConfig:
    """Immutable view of ``skills.adaptive`` with defaults applied."""

    raw: Dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))

    # -- scalar accessors --------------------------------------------------
    @property
    def mode(self) -> str:
        mode = str(self.raw.get("mode") or "off").strip().lower()
        return mode if mode in MODES else "off"

    @property
    def profile(self) -> str:
        return str(self.raw.get("profile") or "universal")

    @property
    def max_active(self) -> int:
        return max(1, int(self.raw.get("max_active") or 4))

    @property
    def max_injected_tokens(self) -> int:
        return max(0, int(self.raw.get("max_injected_tokens") or 0))

    @property
    def shadow_tasks(self) -> int:
        return max(0, int(self.raw.get("shadow_tasks") or 0))

    @property
    def parallel(self) -> bool:
        return bool(self.raw.get("parallel", True))

    @property
    def max_retries(self) -> int:
        return max(0, int(self.raw.get("max_retries") or 0))

    @property
    def learning(self) -> bool:
        explicit = self.raw.get("learning")
        if explicit is not None:
            return bool(explicit)
        return self.mode == "semi"

    @property
    def weights(self) -> Dict[str, float]:
        return {k: float(v) for k, v in (self.raw.get("weights") or {}).items()}

    @property
    def penalties(self) -> Dict[str, float]:
        return {k: float(v) for k, v in (self.raw.get("penalties") or {}).items()}

    @property
    def hysteresis(self) -> Dict[str, float]:
        return {k: float(v) for k, v in (self.raw.get("hysteresis") or {}).items()}

    @property
    def promotion(self) -> Dict[str, float]:
        return {k: float(v) for k, v in (self.raw.get("promotion") or {}).items()}

    def context_mode(self, context: str) -> str:
        """``full`` or ``passive`` for a run context (cron/subagent/curator by default)."""
        table = self.raw.get("contexts") or {}
        value = str(table.get(str(context or "cli"), "full")).strip().lower()
        return "passive" if value == "passive" else "full"

    def is_off(self) -> bool:
        return self.mode == "off"


_CACHE: Dict[str, Any] = {"key": None, "config": None}
_CACHE_LOCK = threading.Lock()


def _config_path() -> Optional[Path]:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "config.yaml"
    except Exception:  # health: allow BLE001 -- optional subsystem must degrade to off, never alter a turn
        return None


def _signature(path: Optional[Path]):
    if path is None:
        return None
    try:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (str(path), None, None)


#: Process-level overrides set by the ``--adaptive-skills-*`` run flags. Never
#: persisted; cleared when the process exits, so a run flag cannot change the
#: user's saved configuration behind their back.
_RUNTIME: Dict[str, Any] = {}


def set_runtime_overrides(**values: Any) -> None:
    """Apply run-scoped overrides (``debug``, ``parallel``, ``learning``, …)."""
    for key, value in values.items():
        if value is not None:
            _RUNTIME[key] = value


def runtime_overrides() -> Dict[str, Any]:
    return dict(_RUNTIME)


def clear_runtime_overrides() -> None:
    _RUNTIME.clear()


def load_config(path: Optional[Path | str] = None, *, reload: bool = False) -> AdaptiveConfig:
    """Merged config from ``skills.adaptive``; cheap and cached by file signature."""
    explicit = Path(path) if path else None
    target = explicit or _config_path()
    signature = _signature(target)
    with _CACHE_LOCK:
        if not reload and _CACHE["key"] == signature and _CACHE["config"] is not None:
            return _CACHE["config"]
    section: Dict[str, Any] = {}
    if target is not None and target.exists():
        try:
            import ruamel.yaml

            yaml = ruamel.yaml.YAML(typ="safe")
            with open(target, "r", encoding="utf-8-sig") as handle:
                raw = yaml.load(handle) or {}
            skills = raw.get("skills") if isinstance(raw, dict) else None
            if isinstance(skills, dict) and isinstance(skills.get("adaptive"), dict):
                section = dict(skills["adaptive"])
        except Exception:
            logger.debug("adaptive skills config unreadable; using defaults", exc_info=True)
    merged = _deep_merge(DEFAULTS, section)
    if _RUNTIME:
        merged = _deep_merge(merged, dict(_RUNTIME))
    config = AdaptiveConfig(raw=merged)
    with _CACHE_LOCK:
        _CACHE["key"] = signature
        _CACHE["config"] = config
    return config


def reload_config() -> None:
    with _CACHE_LOCK:
        _CACHE["key"] = None
        _CACHE["config"] = None


_BAND_EDGES = (10.0, 25.0, 40.0, 60.0, 75.0, 90.0)


def level_for_score(score: float) -> str:
    """Map a 0–100 score to its activation level (16.4 band table), float-safe."""
    value = max(0.0, min(100.0, float(score)))
    for name, edge in zip(LEVELS, _BAND_EDGES):
        if value < edge:
            return name
    return "Critical"


def level_rank(level: str) -> int:
    try:
        return LEVELS.index(str(level))
    except ValueError:
        return 0
