"""``memory.sssm`` configuration: defaults, parsing, validation, runtime overrides.

Source of truth (highest first, spec §7.1):

1. runtime overrides (:func:`set_runtime_overrides`, never persisted),
2. an explicit ``section`` mapping (the host's ``_agent_cfg["memory"]["sssm"]``),
3. ``$HERMES_HOME/config.yaml`` → ``memory.sssm`` (read only when no explicit
   section is supplied; cached on ``(path, mtime_ns, size)``),
4. :data:`DEFAULTS`.

The module is stdlib-only, performs no I/O at import time and never raises out
of :func:`validate_section` / :func:`load_config` for bad input: invalid values
are replaced by defaults and reported as warnings (logged once per message).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Operating modes (spec §5.1, App. E).  ``adaptive`` is the default.
MODES: tuple[str, ...] = (
    "adaptive",
    "single_action",
    "threshold",
    "full_history",
    "selective_reading",
    "hybrid",
)

#: Enablement is staged in exactly one place: R7 flips this constant to ``True``
#: after the live verification pass, which makes the shipped default match the
#: finished feature without touching ``DEFAULTS`` or any code path.  Until then it
#: stays ``False`` so a fresh checkout changes no prompt bytes and creates no DB.
SSSM_ENABLED_STAGED_DEFAULT: bool = False

#: Safe defaults.  ``enabled`` is False so a fresh checkout changes no prompt
#: bytes and creates no database until the user opts in.
DEFAULTS: dict[str, Any] = {
    "enabled": SSSM_ENABLED_STAGED_DEFAULT,
    "mode": "adaptive",
    "data_dir": "sssm",
    "db_filename": "sssm.db",
    # budget / compaction
    # Read by modes.compute_budget (threshold_fraction, preflight_fraction,
    # min_headroom_tokens, output_reserve_*) and context_builder
    # (keep_last_messages, protect_first_n); the runtime in runtime.py feeds
    # this config to both. Each is proven live in tests/agent/test_sssm_modes.py.
    "threshold_fraction": 0.60,
    "preflight_fraction": 0.90,
    "output_reserve_fraction": 0.15,
    "output_reserve_max_tokens": 32768,
    "min_headroom_tokens": 4096,
    "min_turns_between_compactions": 1,
    "max_compactions_per_turn": 4,
    "keep_last_messages": 6,
    "protect_first_n": 3,
    "state_block_budget_chars": 2600,
    # integrity
    "verify_on_read": True,
    "verify_on_write": True,
    "retry_max": 3,
    "backoff_ms": (50, 150, 450),
    "busy_timeout_ms": 5000,
    # retention
    "keep_versions": 200,
    "archive_after_days": 90,
    "max_state_bytes": 262144,
    # retrieval
    "evidence_max_results": 8,
    "evidence_budget_chars": 3000,
    "evidence_max_excerpt_chars": 2000,
    "selective_read_max_inline_bytes": 32768,
    "selective_read_window_chars": 6000,
    "retrieval_expand_rounds": 3,
    # integration
    #: Redact secrets in `hermes sssm export` output (keys always; this also
    #: runs the free-text pass).  False = key-name redaction only.
    "export_redaction": True,
    "mirror_to_memory_store": True,
    "mirror_scope": "task",
    "handoff_max_bytes": 32768,
    # transition / task-resolution behaviour (contract v2 §2, §1)
    "commit_granularity": "per_action",
    "project_key_strategy": "git_root",
    "background_mode": "passive",
    "export_redaction": True,
    "debug": False,
    "log_level": "warning",
}

BOOL_KEYS: tuple[str, ...] = (
    "enabled",
    "verify_on_read",
    "verify_on_write",
    "export_redaction",
    "mirror_to_memory_store",
    "export_redaction",
    "debug",
)
STR_KEYS: tuple[str, ...] = ("mode", "data_dir", "db_filename", "mirror_scope", "log_level")

#: Closed value sets for the enumerated string keys.
ENUM_KEYS: dict[str, tuple[str, ...]] = {
    "commit_granularity": ("per_action", "per_turn"),
    "project_key_strategy": ("git_root", "cwd", "none"),
    "background_mode": ("passive", "active"),
}

#: (low, high) inclusive integer clamps.  Values outside the range are clamped;
#: non-numeric values fall back to ``DEFAULTS``.
INT_CLAMPS: dict[str, tuple[int, int]] = {
    "output_reserve_max_tokens": (256, 1_048_576),
    "min_headroom_tokens": (256, 262_144),
    "min_turns_between_compactions": (0, 1000),
    "max_compactions_per_turn": (1, 20),
    "keep_last_messages": (2, 40),
    "protect_first_n": (0, 20),
    "state_block_budget_chars": (600, 12_000),
    "retry_max": (0, 5),
    "busy_timeout_ms": (0, 600_000),
    "keep_versions": (50, 5000),
    "archive_after_days": (0, 3650),
    "max_state_bytes": (1024, 64 * 1024 * 1024),
    "evidence_max_results": (1, 50),
    "evidence_budget_chars": (200, 20_000),
    "evidence_max_excerpt_chars": (100, 20_000),
    "selective_read_max_inline_bytes": (4096, 1_048_576),
    "selective_read_window_chars": (500, 50_000),
    "retrieval_expand_rounds": (0, 10),
    "handoff_max_bytes": (1024, 4 * 1024 * 1024),
}

#: (low, high) inclusive float clamps.
FLOAT_CLAMPS: dict[str, tuple[float, float]] = {
    "threshold_fraction": (0.30, 0.90),
    "preflight_fraction": (0.50, 0.99),
    "output_reserve_fraction": (0.02, 0.40),
}

LOG_LEVELS = ("debug", "info", "warning", "error", "critical")

_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f", ""}

_LOCK = threading.RLock()
_RUNTIME_OVERRIDES: dict[str, Any] = {}

_LOGGED: set[str] = set()

#: path -> ((mtime_ns, size), parsed ``memory.sssm`` section)
_FILE_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


# --------------------------------------------------------------------------- #
# public dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SSSMConfig:
    """Immutable, validated view of the ``memory.sssm`` section."""

    enabled: bool
    mode: str
    data_dir: str
    db_filename: str
    # budget / compaction
    threshold_fraction: float
    preflight_fraction: float
    output_reserve_fraction: float
    output_reserve_max_tokens: int
    min_headroom_tokens: int
    min_turns_between_compactions: int
    max_compactions_per_turn: int
    keep_last_messages: int
    protect_first_n: int
    state_block_budget_chars: int
    # integrity
    verify_on_read: bool
    verify_on_write: bool
    retry_max: int
    backoff_ms: tuple[int, ...]
    busy_timeout_ms: int
    # retention
    keep_versions: int
    archive_after_days: int
    max_state_bytes: int
    # retrieval
    evidence_max_results: int
    evidence_budget_chars: int
    evidence_max_excerpt_chars: int
    selective_read_max_inline_bytes: int
    selective_read_window_chars: int
    retrieval_expand_rounds: int
    # integration
    export_redaction: bool
    mirror_to_memory_store: bool
    mirror_scope: str
    handoff_max_bytes: int
    # transition / task-resolution behaviour
    commit_granularity: str
    project_key_strategy: str
    background_mode: str
    export_redaction: bool
    debug: bool
    log_level: str
    #: every key that was supplied (known and unknown), for diagnostics
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    # -- helpers ---------------------------------------------------------- #
    def to_dict(self) -> dict[str, Any]:
        """Return the validated values (``raw`` excluded)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "raw"}

    def db_path(self, hermes_home: str | os.PathLike[str] | None = None) -> Path:
        """Absolute path of the SSSM database for ``hermes_home``."""
        return resolve_hermes_home(hermes_home) / self.data_dir / self.db_filename

    @classmethod
    def disabled(cls) -> "SSSMConfig":
        """A fully-default config with ``enabled=False`` (kill switch, §7.5)."""
        values, _warnings = _coerce_section(dict(DEFAULTS, enabled=False))
        return cls(**_config_values(values), raw={"enabled": False})


# --------------------------------------------------------------------------- #
# runtime overrides (CLI ``--sssm-mode`` etc.; never persisted)
# --------------------------------------------------------------------------- #
def set_runtime_overrides(**values: Any) -> None:
    """Set process-local overrides.  ``None`` clears an individual key."""
    if not values:
        return
    with _LOCK:
        for key, value in values.items():
            if key not in DEFAULTS:
                _log_once(f"ignoring runtime override for unknown key {key!r}", level=logging.DEBUG)
                continue
            if value is None:
                _RUNTIME_OVERRIDES.pop(key, None)
            else:
                _RUNTIME_OVERRIDES[key] = value


def clear_runtime_overrides() -> None:
    """Drop every runtime override."""
    with _LOCK:
        _RUNTIME_OVERRIDES.clear()


def _snapshot_overrides() -> dict[str, Any]:
    with _LOCK:
        return dict(_RUNTIME_OVERRIDES)


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def load_config(
    hermes_home: str | os.PathLike[str] | None = None,
    *,
    section: Mapping[str, Any] | None = None,
    reload: bool = False,
) -> SSSMConfig:
    """Build the effective :class:`SSSMConfig`.

    ``section`` takes precedence over ``config.yaml`` (which is only read when
    ``section`` is not given); runtime overrides beat both.  When the resolved
    ``enabled`` is false, a disabled config built from :data:`DEFAULTS` is
    returned so every code path stays inert regardless of other keys.
    """
    overrides = _snapshot_overrides()

    merged: dict[str, Any] = dict(DEFAULTS)
    if section is None:
        merged.update(_read_file_section(hermes_home, reload=reload))
    elif isinstance(section, Mapping):
        merged.update(section)
    else:
        _log_once(
            f"explicit section is not a mapping ({type(section).__name__}); ignored",
            level=logging.WARNING,
        )
    merged.update(overrides)

    values, warnings = _coerce_section(merged)
    for warning in warnings:
        _log_once(warning, level=logging.WARNING)

    if not values["enabled"]:
        return SSSMConfig.disabled()
    return SSSMConfig(**_config_values(values), raw=merged)


def validate_section(raw: Mapping[str, Any]) -> list[str]:
    """Coerce/validate a raw ``memory.sssm`` mapping without raising.

    Returns the list of human-readable warnings (``[]`` == clean).  Unknown keys
    are kept in the config's ``raw`` mapping and ignored, not reported here.
    """
    if raw is None:
        return []
    if not isinstance(raw, Mapping):
        message = f"memory.sssm must be a mapping, got {type(raw).__name__}; using defaults"
        _log_once(message, level=logging.WARNING)
        return [message]
    _values, warnings = _coerce_section(raw)
    for warning in warnings:
        _log_once(warning, level=logging.WARNING)
    return warnings


def resolve_hermes_home(hermes_home: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the Hermes home directory (argument > ``$HERMES_HOME`` > default)."""
    if hermes_home is not None:
        return Path(hermes_home).expanduser()
    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env).expanduser()
    local_appdata = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_appdata:
        return Path(local_appdata) / "hermes"
    return Path.home() / ".hermes"


# --------------------------------------------------------------------------- #
# validation / coercion
# --------------------------------------------------------------------------- #
def _config_values(values: Mapping[str, Any]) -> dict[str, Any]:
    return {f.name: values[f.name] for f in fields(SSSMConfig) if f.name != "raw"}


def _coerce_section(raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return ``(validated values, warnings)`` for a raw section mapping."""
    warnings: list[str] = []
    out: dict[str, Any] = dict(DEFAULTS)

    for key in BOOL_KEYS:
        if key in raw and raw[key] is not None:
            out[key] = _coerce_bool(key, raw[key], warnings)

    if raw.get("mode") is not None:
        mode = raw["mode"]
        if isinstance(mode, str) and mode.strip().lower() in MODES:
            out["mode"] = mode.strip().lower()
        else:
            warnings.append(f"mode={mode!r} is not one of {MODES}; using 'adaptive'")
            out["mode"] = "adaptive"

    for key in ("data_dir", "db_filename"):
        if raw.get(key) is not None:
            out[key] = _coerce_safe_relpath(key, raw[key], warnings)

    if raw.get("mirror_scope") is not None:
        scope = raw["mirror_scope"]
        if isinstance(scope, str) and scope.strip():
            out["mirror_scope"] = scope.strip()
        else:
            warnings.append(f"mirror_scope={scope!r} is not a non-empty string; using 'task'")

    if raw.get("log_level") is not None:
        level = raw["log_level"]
        if isinstance(level, str) and level.strip().lower() in LOG_LEVELS:
            out["log_level"] = level.strip().lower()
        else:
            warnings.append(f"log_level={level!r} is not one of {LOG_LEVELS}; using 'warning'")

    for key, allowed in ENUM_KEYS.items():
        if raw.get(key) is None:
            continue
        value = raw[key]
        token = value.strip().lower() if isinstance(value, str) else ""
        if token in allowed:
            out[key] = token
        else:
            warnings.append(
                f"{key}={value!r} is not one of {allowed}; using {DEFAULTS[key]!r}"
            )
            out[key] = DEFAULTS[key]

    for key, (low, high) in FLOAT_CLAMPS.items():
        if raw.get(key) is not None:
            out[key] = _coerce_float(key, raw[key], low, high, warnings)

    for key, (low, high) in INT_CLAMPS.items():
        if raw.get(key) is not None:
            out[key] = _coerce_int(key, raw[key], low, high, warnings)

    if raw.get("backoff_ms") is not None:
        out["backoff_ms"] = _coerce_backoff(raw["backoff_ms"], warnings)

    unknown = sorted(str(k) for k in raw if k not in DEFAULTS)
    if unknown:
        _log_once(
            "ignoring unknown keys (preserved in .raw): " + ", ".join(unknown),
            level=logging.DEBUG,
        )
    return out, warnings


def _coerce_bool(key: str, value: Any, warnings: list[str]) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE:
            return True
        if token in _FALSE:
            return False
    default = bool(DEFAULTS[key])
    warnings.append(f"{key}={value!r} is not a boolean; using {default!r}")
    return default


def _coerce_int(
    key: str, value: Any, low: int, high: int, warnings: list[str]
) -> int:
    default = int(DEFAULTS[key])
    number: int | None = None
    if isinstance(value, bool):
        number = int(value)
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float):
        number = int(round(value))
    elif isinstance(value, str) and value.strip():
        try:
            number = int(round(float(value.strip())))
        except ValueError:
            number = None
    if number is None:
        warnings.append(f"{key}={value!r} is not an integer; using {default}")
        return default
    clamped = max(low, min(high, number))
    if clamped != number:
        warnings.append(f"{key}={number} is outside [{low}, {high}]; clamped to {clamped}")
    return clamped


def _coerce_float(
    key: str, value: Any, low: float, high: float, warnings: list[str]
) -> float:
    default = float(DEFAULTS[key])
    number: float | None = None
    if isinstance(value, bool):
        number = float(value)
    elif isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            number = float(value.strip())
        except ValueError:
            number = None
    if number is None or number != number:  # NaN-safe
        warnings.append(f"{key}={value!r} is not a number; using {default}")
        return default
    clamped = max(low, min(high, number))
    if clamped != number:
        warnings.append(f"{key}={number} is outside [{low}, {high}]; clamped to {clamped}")
    return clamped


def _coerce_backoff(value: Any, warnings: list[str]) -> tuple[int, ...]:
    """Accept a list/tuple of millisecond delays or a scalar base (§7.2)."""
    if isinstance(value, (list, tuple)):
        delays: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float, str)):
                warnings.append(f"backoff_ms contains {item!r}; ignoring that entry")
                continue
            try:
                milliseconds = int(round(float(item)))
            except (TypeError, ValueError):
                warnings.append(f"backoff_ms contains {item!r}; ignoring that entry")
                continue
            delays.append(max(1, min(60_000, milliseconds)))
        if not delays:
            warnings.append("backoff_ms is empty; using (50, 150, 450)")
            return tuple(int(v) for v in DEFAULTS["backoff_ms"])
        return tuple(delays)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        base = max(1, min(60_000, int(round(float(value)))))
        return (base, base * 3, base * 9)

    if isinstance(value, str) and value.strip():
        try:
            base = max(1, min(60_000, int(round(float(value.strip())))))
        except ValueError:
            warnings.append(f"backoff_ms={value!r} is not a number; using (50, 150, 450)")
            return tuple(int(v) for v in DEFAULTS["backoff_ms"])
        return (base, base * 3, base * 9)

    warnings.append(f"backoff_ms={value!r} is not a delay list; using (50, 150, 450)")
    return tuple(int(v) for v in DEFAULTS["backoff_ms"])


def _coerce_safe_relpath(key: str, value: Any, warnings: list[str]) -> str:
    """Keep ``data_dir``/``db_filename`` relative and traversal-free."""
    default = str(DEFAULTS[key])
    if not isinstance(value, str) or not value.strip():
        warnings.append(f"{key}={value!r} is not a non-empty string; using {default!r}")
        return default
    text = value.strip().replace("\\", "/")
    candidate = Path(text)
    if candidate.is_absolute() or text.startswith(("/", "~")) or ".." in candidate.parts:
        warnings.append(f"{key}={value!r} must be a relative, traversal-free path; using {default!r}")
        return default
    while text.startswith("./"):
        text = text[2:]
    return text or default


def _log_once(message: str, *, level: int = logging.WARNING) -> None:
    with _LOCK:
        if message in _LOGGED:
            return
        _LOGGED.add(message)
    logger.log(level, "memory.sssm: %s", message)


# --------------------------------------------------------------------------- #
# config.yaml reading (cached; YAML parsed with stdlib only)
# --------------------------------------------------------------------------- #
def _read_file_section(
    hermes_home: str | os.PathLike[str] | None = None, *, reload: bool = False
) -> dict[str, Any]:
    path = resolve_hermes_home(hermes_home) / "config.yaml"
    key = str(path)
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}

    with _LOCK:
        cached = _FILE_CACHE.get(key)
        if cached is not None and not reload and cached[0] == signature:
            return dict(cached[1])

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        _log_once(f"could not read {path}: {exc}", level=logging.DEBUG)
        return {}

    document = _load_yaml(text)
    section: dict[str, Any] = {}
    if isinstance(document, Mapping):
        memory = document.get("memory")
        if isinstance(memory, Mapping):
            candidate = memory.get("sssm")
            if isinstance(candidate, Mapping):
                section = {str(k): v for k, v in candidate.items()}
            elif candidate is not None:
                _log_once(
                    f"{path}: memory.sssm is not a mapping; using defaults",
                    level=logging.WARNING,
                )
    elif document is not None:
        _log_once(f"{path}: top level is not a mapping; using defaults", level=logging.DEBUG)

    with _LOCK:
        _FILE_CACHE[key] = (signature, dict(section))
    return section


def _load_yaml(text: str) -> Any:
    """Parse YAML, preferring the repo's shared loader when it is importable."""
    loader = None
    try:  # pragma: no cover - depends on the host install
        from hermes_yaml import safe_load as loader  # type: ignore[assignment]
    except Exception:  # noqa: BLE001 - any import failure means "fall back"
        loader = None
    if loader is not None:
        try:
            document = loader(text)
            if isinstance(document, Mapping):
                return document
        except Exception:  # noqa: BLE001 - malformed file: try the subset parser
            logger.debug("hermes_yaml failed on config.yaml; using subset parser", exc_info=True)
    try:
        return _parse_yaml_subset(text)
    except Exception:  # noqa: BLE001 - never let config parsing break a turn
        logger.debug("subset YAML parse failed", exc_info=True)
        return None


# -- minimal YAML subset: block mappings, block scalars, flow values -------- #
_KEY_RE = re.compile(r"^([^\s:#][^:]*?)\s*:\s*(.*)$")
_INT_RE = re.compile(r"^[-+]?\d+$")
_FLOAT_RE = re.compile(r"^[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?$")


def _parse_yaml_subset(text: str) -> Any:
    lines = text.splitlines()
    value, _index = _parse_block(lines, 0, 0)
    return value if value is not None else {}


def _next_meaningful(lines: list[str], index: int) -> int:
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped and not stripped.startswith("#") and stripped not in ("---", "..."):
            return index
        index += 1
    return -1


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _parse_block(lines: list[str], index: int, indent: int) -> tuple[Any, int]:
    start = _next_meaningful(lines, index)
    if start < 0:
        return None, len(lines)
    if lines[start].strip().startswith("-"):
        return _parse_list(lines, start, _indent_of(lines[start]))
    return _parse_map(lines, start, _indent_of(lines[start]))


def _parse_map(lines: list[str], index: int, indent: int) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while True:
        row = _next_meaningful(lines, index)
        if row < 0:
            return result, len(lines)
        line = lines[row]
        if _indent_of(line) < indent or line.strip().startswith("-"):
            return result, row
        if _indent_of(line) > indent:  # stray continuation line
            index = row + 1
            continue
        match = _KEY_RE.match(_strip_comment(line.strip()))
        if not match:
            index = row + 1
            continue
        key = match.group(1).strip().strip("'\"")
        rest = match.group(2).strip()
        if rest:
            result[key] = _parse_scalar(rest)
            index = row + 1
            continue
        child = _next_meaningful(lines, row + 1)
        if child >= 0 and _indent_of(lines[child]) > indent:
            value, index = _parse_block(lines, child, _indent_of(lines[child]))
            result[key] = value
        else:
            result[key] = None
            index = row + 1


def _parse_list(lines: list[str], index: int, indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    while True:
        row = _next_meaningful(lines, index)
        if row < 0:
            return items, len(lines)
        line = lines[row]
        if _indent_of(line) != indent or not line.strip().startswith("-"):
            return items, row
        body = _strip_comment(line.strip()[1:].strip())
        if not body:
            child = _next_meaningful(lines, row + 1)
            if child >= 0 and _indent_of(lines[child]) > indent:
                value, index = _parse_block(lines, child, _indent_of(lines[child]))
                items.append(value)
            else:
                items.append(None)
                index = row + 1
            continue
        items.append(_parse_scalar(body))
        index = row + 1


def _strip_comment(value: str) -> str:
    out: list[str] = []
    quote = ""
    depth = 0
    for char in value:
        if quote:
            out.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            out.append(char)
            continue
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth = max(0, depth - 1)
        if char == "#" and depth == 0:
            break
        out.append(char)
    return "".join(out).strip()


def _split_top_level(value: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quote = ""
    depth = 0
    for char in value:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar(text: str) -> Any:
    value = text.strip()
    if not value:
        return None
    if value[0] in "\"'" and value[-1:] == value[0] and len(value) >= 2:
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("null", "~", "none"):
        return None
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        return [_parse_scalar(part) for part in _split_top_level(body)] if body else []
    if value.startswith("{") and value.endswith("}"):
        body = value[1:-1].strip()
        mapping: dict[str, Any] = {}
        for part in _split_top_level(body):
            match = _KEY_RE.match(part)
            if match:
                mapping[match.group(1).strip().strip("'\"")] = _parse_scalar(match.group(2))
        return mapping
    if _INT_RE.match(value):
        try:
            return int(value)
        except ValueError:
            return value
    if _FLOAT_RE.match(value) and any(ch in value for ch in ".eE"):
        try:
            return float(value)
        except ValueError:
            return value
    return value
