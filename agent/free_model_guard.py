"""Free-tier model quota guard.

Problem it solves: a free model (`*-free`) can stop answering mid-task when its daily
allowance runs out, and routing would happily pick it again on the very next turn. This
module watches for that, switches to a paid model the operator named, and refuses to
re-select the exhausted free model until the window rolls over.

Design rules:
  * One state file, one event log, no second config store. Config lives in the existing
    ``smart_model_routing.free_guard`` block.
  * Detection is evidence-based: the provider's own failure classification
    (rate_limit / billing / upstream_rate_limit), never a guess from a slow response.
  * Exhaustion is scoped to a WINDOW (a date that rolls at ``reset_hour``), so the ban
    lifts by itself the next day. Nothing has to be cleaned up by hand.
  * Every decision is written down: switches and usage land in an append-only JSONL log,
    because "why did it move off the free model at 14:20" must be answerable later.
  * Failures here never break a turn: every entry point swallows its own exceptions.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DEFAULT_RESET_HOUR = 0
_FREE_SUFFIXES = ("-free", ":free", "_free")
# Free tiers whose model name carries no canonical suffix. ``big-pickle`` is
# OpenCode Zen's free alias; treating it as paid sends the rescue straight back
# into the allowance that just ran out.
_KNOWN_FREE_ALIASES = frozenset({"big-pickle"})
_FREE_LIST_KEYS = ("free_models", "free_tier_models", "free_list")
# ``model_entitlement`` is what the classifier returns for a free-tier 429
# (``free_tier_limit=True``); treating it as a quota reason makes the mid-turn
# rescue switch to the paid fallback instead of re-selecting the exhausted model.
_QUOTA_REASONS = frozenset(
    {"rate_limit", "billing", "upstream_rate_limit", "model_entitlement"}
)


# --------------------------------------------------------------------------- config
def guard_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The ``smart_model_routing.free_guard`` block.

    Accepts either the whole config or the ``smart_model_routing`` block itself, because
    callers hold both: ``explain_routing`` is handed the routing block, the CLI holds the full
    file. Getting this wrong silently fell through to the live config file, so an explicit
    ``free_guard: {enabled: false}`` was ignored and the guard acted anyway.
    """
    def _block_from(source: dict[str, Any]) -> dict[str, Any]:
        block = source.get("free_guard")
        if isinstance(block, dict):
            return block
        if block is not None:
            return {}
        # No ``free_guard`` key: on by default. The target is resolved at switch time
        # (explicit ``fallback`` -> configured primary model -> first paid routing model),
        # so an unset fallback never resolves to a free-ish alias like ``big-pickle``.
        return {"enabled": True}

    if isinstance(config, dict):
        nested = config.get("smart_model_routing")
        if isinstance(nested, dict):
            return _block_from(nested)
        if any(key in config for key in ("models", "free_guard", "preferred_models_only",
                                         "strategy", "enabled")):
            return _block_from(config)
        return {}
    try:
        from hermes_cli.config import load_config
        routing = (load_config() or {}).get("smart_model_routing")
        if isinstance(routing, dict):
            return _block_from(routing)
    except Exception:
        pass
    return {}


def guard_enabled(cfg: Optional[dict[str, Any]] = None) -> bool:
    block = guard_config(cfg)
    return bool(block.get("enabled", True))


def reset_hour(cfg: Optional[dict[str, Any]] = None) -> int:
    try:
        hour = int(guard_config(cfg).get("reset_hour", DEFAULT_RESET_HOUR))
    except (TypeError, ValueError):
        return DEFAULT_RESET_HOUR
    return hour if 0 <= hour <= 23 else DEFAULT_RESET_HOUR


def configured_fallback(cfg: Optional[dict[str, Any]] = None) -> str:
    return str(guard_config(cfg).get("fallback") or "").strip()


def _model_key(name: Any) -> str:
    """Comparison key for a model name: lowercase, provider prefix removed."""
    text = str(name or "").strip().lower()
    return text.rsplit("/", 1)[-1] if "/" in text else text


def _config_free_names(cfg: Optional[dict[str, Any]]) -> set[str]:
    """Free names the config itself declares (routing/free_guard lists and model rows).

    An operator or provider sync can publish a free list beside ``models``; when it is
    present it is authoritative even for aliases whose name has no ``-free`` suffix.
    """
    names: set[str] = set()
    if not isinstance(cfg, dict):
        return names

    def _add(value: Any) -> None:
        if isinstance(value, dict):
            value = value.get("name") or value.get("model")
        text = _model_key(value)
        if text:
            names.add(text)

    def _scan(block: Optional[dict[str, Any]]) -> None:
        if not isinstance(block, dict):
            return
        for key in _FREE_LIST_KEYS:
            values = block.get(key)
            if isinstance(values, (list, tuple, set, frozenset)):
                for value in values:
                    _add(value)
        free_guard = block.get("free_guard")
        if isinstance(free_guard, dict):
            for key in _FREE_LIST_KEYS:
                values = free_guard.get(key)
                if isinstance(values, (list, tuple, set, frozenset)):
                    for value in values:
                        _add(value)
        models = block.get("models")
        if isinstance(models, (list, tuple)):
            for entry in models:
                if not isinstance(entry, dict):
                    continue
                marked = (entry.get("free") is True or entry.get("is_free") is True
                          or str(entry.get("tier") or "").strip().lower() == "free"
                          or str(entry.get("billing_mode") or "").strip().lower() == "free")
                if marked:
                    _add(entry)

    _scan(cfg.get("smart_model_routing"))
    _scan(cfg)
    return names


def _is_known_free(name: Any, cfg: Optional[dict[str, Any]] = None,
                   agent: Any = None) -> bool:
    """True when *name* is a free tier by suffix, known alias, config list, or provider data.

    Kept separate from :func:`is_free_model` so the public suffix contract does not change.
    """
    text = str(name or "").strip()
    if not text:
        return False
    if is_free_model(text):
        return True
    key = _model_key(text)
    if key in _KNOWN_FREE_ALIASES or key in _config_free_names(cfg):
        return True
    base_url = str(getattr(agent, "base_url", "") or "").strip() if agent is not None else ""
    if base_url:
        try:
            from agent.credits_tracker import is_free_tier_model
            if is_free_tier_model(text, base_url):
                return True
        except Exception:
            pass
    return False


def _configured_paid_candidates(cfg: Optional[dict[str, Any]]) -> list[str]:
    """Configured fallback/credential candidates in preference order."""
    found: list[str] = []
    if not isinstance(cfg, dict):
        return found

    def _add(value: Any) -> None:
        if isinstance(value, dict):
            value = value.get("model") or value.get("name") or value.get("default")
        text = str(value or "").strip()
        if text and text not in found:
            found.append(text)

    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict):
        _add(model_cfg.get("default"))
        _add(model_cfg.get("fallback"))
    fallback = cfg.get("fallback_model")
    if isinstance(fallback, (list, tuple)):
        for entry in fallback:
            _add(entry)
    else:
        _add(fallback)
    routing = cfg.get("smart_model_routing")
    if isinstance(routing, dict):
        models = routing.get("models")
        if isinstance(models, (list, tuple)):
            for entry in models:
                _add(entry)
        free_guard = routing.get("free_guard")
        if isinstance(free_guard, dict):
            _add(free_guard.get("fallback"))
    return found


def _first_paid(models: Sequence[Any], cfg: Optional[dict[str, Any]] = None) -> str:
    for entry in models:
        name = entry.get("name") if isinstance(entry, dict) else entry
        name = str(name or "").strip()
        if name and not _is_known_free(name, cfg):
            return name
    return ""


def _primary_paid_name(agent: Any = None) -> str:
    """The configured primary model when it is not a free tier (the safest paid target).

    Falls back to other configured candidates (``model.fallback`` / ``fallback_model`` /
    routing pool) when the primary itself is free-ish, so an alias like ``big-pickle`` can
    never be handed back as the "paid" rescue target.
    """
    try:
        cfg = getattr(agent, "config", None)
        if not isinstance(cfg, dict):
            from hermes_cli.config import load_config
            cfg = load_config() or {}
        default = str((cfg.get("model") or {}).get("default") or "").strip()
        if isinstance((cfg.get("model") or {}).get("default"), dict):
            raw = (cfg.get("model") or {}).get("default")
            default = str(raw.get("model") or raw.get("default") or "").strip()
        current = str(getattr(agent, "model", "") or "").strip()
        if (default and not _is_known_free(default, cfg, agent)
                and not is_exhausted(default, cfg)):
            return default
        for candidate in _configured_paid_candidates(cfg):
            if not candidate or candidate == default or candidate == current:
                continue
            if (_is_known_free(candidate, cfg, agent)
                    or is_exhausted(candidate, cfg)):
                continue
            return candidate
    except Exception:
        pass
    return ""


# --------------------------------------------------------------------------- identity
def is_free_model(name: Any) -> bool:
    """True when the name marks the model as a free tier.

    Naming, not price: a paid model can be priced at zero in a stale catalog, but the
    ``-free`` suffix is what the provider's free tier is actually called.
    """
    text = str(name or "").strip().lower()
    return bool(text) and any(text.endswith(sfx) for sfx in _FREE_SUFFIXES)


# --------------------------------------------------------------------------- state
def _state_dir() -> Path:
    base = os.environ.get("HERMES_STATE_DIR")
    root = Path(base) if base else Path.home() / ".hermes" / "state"
    return root


def state_path() -> Path:
    return _state_dir() / "free_model_guard.json"


def events_path() -> Path:
    return _state_dir() / "free_model_guard_events.jsonl"


def window_key(now: Optional[datetime] = None, hour: Optional[int] = None) -> str:
    """The quota window a moment belongs to: the local date, rolled at *hour*.

    A provider reset at 02:00 means 01:30 belongs to the previous day's window, so the
    exhausted flag does not lift seven minutes before the allowance actually resets.
    """
    moment = now or datetime.now()
    boundary = int(DEFAULT_RESET_HOUR if hour is None else hour)
    return (moment - timedelta(hours=boundary)).strftime("%Y-%m-%d")


def window_end(now: Optional[datetime] = None, hour: Optional[int] = None) -> str:
    """ISO timestamp when the current window ends (next reset boundary)."""
    moment = now or datetime.now()
    boundary = int(DEFAULT_RESET_HOUR if hour is None else hour)
    start = moment - timedelta(hours=boundary)
    end = datetime(start.year, start.month, start.day) + timedelta(days=1, hours=boundary)
    return end.isoformat(timespec="seconds")


def _read_state() -> dict[str, Any]:
    try:
        with open(state_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(state: dict[str, Any]) -> None:
    path = state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        logger.debug("free-model guard: state write failed", exc_info=True)


def _event(kind: str, **fields: Any) -> None:
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "event": kind}
    record.update({k: v for k, v in fields.items() if v is not None})
    try:
        path = events_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        logger.debug("free-model guard: event append failed", exc_info=True)


def _current(state: dict[str, Any], cfg: Optional[dict[str, Any]]) -> dict[str, Any]:
    """State for the live window; rolls the exhausted flags when the window changes."""
    key = window_key(hour=reset_hour(cfg))
    if state.get("window") != key:
        # A new window clears every exhausted flag: the allowance was reset by the provider,
        # so carrying a ban forward would strand the operator on a paid model for no reason.
        state["window"] = key
        state["models"] = {}
    if not isinstance(state.get("models"), dict):
        state["models"] = {}
    # The provider's exact reset can arrive before the local window boundary; lift those
    # bans as soon as the recorded timestamp passes instead of holding them to midnight.
    for entry in state["models"].values():
        if isinstance(entry, dict) and _entry_expired(entry):
            for flag in ("exhausted_at", "reason", "until", "reset_at"):
                entry.pop(flag, None)
    return state


# --------------------------------------------------------------------------- API
def record_usage(model: Any, provider: Any, tokens: int = 0,
                 cfg: Optional[dict[str, Any]] = None) -> None:
    """Count a completed request (and its tokens) against the model's window."""
    name = str(model or "").strip()
    if not name:
        return
    try:
        state = _current(_read_state(), cfg)
        entry = state["models"].setdefault(name, {})
        entry["provider"] = str(provider or entry.get("provider") or "")
        entry["requests"] = int(entry.get("requests") or 0) + 1
        entry["tokens"] = int(entry.get("tokens") or 0) + max(0, int(tokens or 0))
        entry["last_used"] = datetime.now(UTC).isoformat(timespec="seconds")
        _write_state(state)
        _event("usage", model=name, provider=provider, tokens=int(tokens or 0),
               requests=entry["requests"])
    except Exception:
        logger.debug("free-model guard: usage record failed", exc_info=True)


def _entry_expired(entry: Any, now: Optional[float] = None) -> bool:
    """True when an entry's recorded reset has passed (exact epoch, else its ISO deadline)."""
    if not isinstance(entry, dict):
        return False
    moment = time.time() if now is None else now
    reset_at = entry.get("reset_at")
    if isinstance(reset_at, (int, float)):
        return float(reset_at) <= moment
    until = entry.get("until")
    if until:
        try:
            return datetime.fromisoformat(str(until)).timestamp() <= moment
        except (TypeError, ValueError, OSError, OverflowError):
            return False
    return False


def is_exhausted(model: Any, cfg: Optional[dict[str, Any]] = None) -> bool:
    name = str(model or "").strip()
    if not name:
        return False
    try:
        state = _current(_read_state(), cfg)
        entry = state["models"].get(name)
        if not isinstance(entry, dict) or not entry.get("exhausted_at"):
            return False
        return not _entry_expired(entry)
    except Exception:
        return False


def mark_exhausted(model: Any, provider: Any, reason: str,
                   cfg: Optional[dict[str, Any]] = None, *,
                   free_tier: bool = False, until: Any = None) -> bool:
    """Ban a FREE model until the window rolls. Returns True when this call set the flag.

    Paid models are deliberately out of scope: their rate limits are transient and the
    existing cooldown/failover machinery already handles them. Only a free tier has a
    daily allowance that is genuinely gone until the reset. ``free_tier=True`` lets the
    caller ban a model the provider declared free-tier even if its name lacks ``-free``.
    ``until`` is the provider's exact reset epoch (from ``retry-after`` / the 429 body);
    when present it wins over the local window boundary so the ban lifts on time.
    """
    name = str(model or "").strip()
    if not name or not (free_tier or is_free_model(name)):
        return False
    try:
        state = _current(_read_state(), cfg)
        entry = state["models"].setdefault(name, {})
        already = bool(entry.get("exhausted_at"))
        entry["provider"] = str(provider or entry.get("provider") or "")
        entry["exhausted_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        entry["reason"] = str(reason or "quota")
        entry["until"] = window_end(hour=reset_hour(cfg))
        entry.pop("reset_at", None)
        if until is not None:
            try:
                epoch = float(until)
                entry["reset_at"] = epoch
                entry["until"] = datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")
            except (TypeError, ValueError, OSError, OverflowError):
                entry.pop("reset_at", None)
        _write_state(state)
        if not already:
            _event("exhausted", model=name, provider=provider, reason=reason,
                   until=entry["until"])
            logger.warning("free model %s exhausted (%s); blocked until %s",
                           name, reason, entry["until"])
        return not already
    except Exception:
        logger.debug("free-model guard: mark exhausted failed", exc_info=True)
        return False


def exhausted_models(cfg: Optional[dict[str, Any]] = None) -> list[str]:
    try:
        state = _current(_read_state(), cfg)
        return sorted(n for n, e in state["models"].items()
                      if isinstance(e, dict) and e.get("exhausted_at"))
    except Exception:
        return []


def reset_exhaustion(provider: Any = None, cfg: Optional[dict[str, Any]] = None) -> int:
    """Clear exhausted flags so a manual reset can unblock a free model immediately.

    ``provider`` limits the clear to entries recorded for that provider (the CLI passes
    the provider being reset); ``None`` clears every entry. Returns how many models were
    unblocked. A no-op for an already-clean window.
    """
    provider_name = str(provider or "").strip().lower()
    try:
        state = _current(_read_state(), cfg)
        count = 0
        for name, entry in list(state.get("models", {}).items()):
            if not isinstance(entry, dict) or not entry.get("exhausted_at"):
                continue
            if provider_name and str(entry.get("provider") or "").strip().lower() != provider_name:
                continue
            for key in ("exhausted_at", "reason", "until", "reset_at"):
                entry.pop(key, None)
            count += 1
            _event("reset", model=name, provider=entry.get("provider"))
        if count:
            _write_state(state)
        return count
    except Exception:
        logger.debug("free-model guard: reset failed", exc_info=True)
        return 0


def filter_exhausted(options: Sequence[Any],
                     cfg: Optional[dict[str, Any]] = None) -> tuple[list[Any], list[str]]:
    """Drop exhausted free models from a candidate pool; return (kept, dropped names)."""
    if not guard_enabled(cfg):
        return list(options), []
    blocked = set(exhausted_models(cfg))
    if not blocked:
        return list(options), []
    kept, dropped = [], []
    for opt in options:
        name = str(getattr(opt, "name", "") or "")
        if name in blocked:
            dropped.append(name)
        else:
            kept.append(opt)
    return kept, dropped


def switch_off_exhausted(agent: Any, reason: Any = None, reset_at: Any = None) -> bool:
    """Mid-turn rescue: the current (free) model just failed — move to the paid fallback.

    Called from the failover path with the provider's classification, so it never fires on
    a slow response. ``reset_at`` is the provider's exact reset epoch, carried onto the ban
    so the model comes back on time rather than at the local window boundary. Returns True
    when it actually moved the agent.
    """
    cfg: Optional[dict[str, Any]] = None
    try:
        name = str(getattr(agent, "model", "") or "").strip()
        provider = str(getattr(agent, "provider", "") or "").strip()
        # The provider's free-tier 429 is authoritative even when the model name lacks
        # the ``-free`` suffix (e.g. ``big-pickle``); the error handler sets this flag.
        # A model already recorded as exhausted by this guard is free-tier by construction,
        # so the turn-start preflight can rescue non-suffix names too.
        free_tier = (is_free_model(name)
                     or bool(getattr(agent, "_free_tier_limit_active", False))
                     or is_exhausted(name, cfg))
        try:
            agent._free_tier_limit_active = False
        except Exception:
            pass
        if not free_tier or not guard_enabled(cfg):
            return False
        reason_text = getattr(reason, "value", reason)
        reason_text = str(reason_text or "").strip().lower()
        if reason_text not in _QUOTA_REASONS:
            return False
        # Prefer the operator's explicit fallback, then the configured primary model
        # (never a free-ish alias like ``big-pickle``), then the first paid routing model.
        target = (configured_fallback(cfg) or _primary_paid_name(agent)
                  or _first_paid(_load_routing_models(), getattr(agent, "config", None)))
        if not target or target == name:
            # No paid target configured: record the exhaustion so routing stops choosing the
            # free model, but let the normal fallback chain decide what happens next.
            mark_exhausted(name, provider, reason_text, cfg, free_tier=free_tier,
                           until=reset_at)
            return False
        mark_exhausted(name, provider, reason_text, cfg, free_tier=free_tier, until=reset_at)
        from agent.agent_runtime_helpers import switch_model
        switch_model(agent, target, provider or None)
        _event("switch", model=target, provider=provider, reason=reason_text,
               **{"from": name})
        logger.warning("free model %s hit its limit (%s); switched to %s",
                       name, reason_text, target)
        return True
    except Exception:
        logger.debug("free-model guard: mid-turn switch failed", exc_info=True)
        return False


def preflight(agent: Any, cfg: Optional[dict[str, Any]] = None) -> bool:
    """Turn-start rescue for a model already known to be exhausted.

    The mid-turn hook can only fire after the provider's 429, so the next turn re-attempted a
    benched free model and waited out a request that could only fail. Leaving it before the
    turn's first request keeps the flow natural: the query runs on the accessible model from
    its first token, and the status rail names the model actually answering.
    """
    try:
        name = str(getattr(agent, "model", "") or "").strip()
        if not name or not guard_enabled(cfg):
            return False
        if not (is_exhausted(name, cfg)
                or bool(getattr(agent, "_free_tier_limit_active", False))):
            return False
        if not switch_off_exhausted(
                agent, "model_entitlement", reset_at=_stored_reset_at(name, cfg)):
            return False
        target = str(getattr(agent, "model", "") or "").strip()
        entry = _current(_read_state(), cfg).get("models", {}).get(name, {})
        epoch = entry.get("reset_at") if isinstance(entry, dict) else None
        if isinstance(epoch, (int, float)):
            until = datetime.fromtimestamp(float(epoch)).astimezone().isoformat(timespec="minutes")
        else:
            until = entry.get("until") if isinstance(entry, dict) else None
            until = until or window_end(hour=reset_hour(cfg))
        try:
            agent._pending_fallback_notice = (
                f"⚡ {name} is out of free allowance until {until}; continuing on {target} "
                f"via {getattr(agent, 'provider', '') or 'the primary provider'}."
            )
        except Exception:
            pass
        return True
    except Exception:
        logger.debug("free-model guard: preflight failed", exc_info=True)
        return False


def _stored_reset_at(model: Any, cfg: Optional[dict[str, Any]] = None) -> Optional[float]:
    """The exact reset epoch already recorded for *model*, else its ISO deadline as an epoch."""
    try:
        entry = _current(_read_state(), cfg).get("models", {}).get(str(model or "").strip(), {})
        if not isinstance(entry, dict):
            return None
        value = entry.get("reset_at")
        if isinstance(value, (int, float)):
            return float(value)
        until = entry.get("until")
        if until:
            try:
                return datetime.fromisoformat(str(until)).timestamp()
            except (TypeError, ValueError, OSError, OverflowError):
                return None
    except Exception:
        pass
    return None


def _load_routing_models() -> list[Any]:
    try:
        from hermes_cli.config import load_config
        routing = (load_config() or {}).get("smart_model_routing")
        if isinstance(routing, dict):
            models = routing.get("models")
            return list(models) if isinstance(models, (list, tuple)) else []
    except Exception:
        pass
    return []


def status(cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Everything the CLI needs to explain the guard, computed fresh from disk."""
    state = _current(_read_state(), cfg)
    models = {n: e for n, e in (state.get("models") or {}).items() if isinstance(e, dict)}
    return {
        "enabled": guard_enabled(cfg),
        "window": state.get("window") or window_key(hour=reset_hour(cfg)),
        "resets_at": window_end(hour=reset_hour(cfg)),
        "fallback": configured_fallback(cfg) or _primary_paid_name(),
        "exhausted": sorted(n for n, e in models.items() if e.get("exhausted_at")),
        "usage": {n: {"requests": int(e.get("requests") or 0),
                      "tokens": int(e.get("tokens") or 0),
                      "last_used": e.get("last_used"),
                      "exhausted_at": e.get("exhausted_at"),
                      "until": e.get("until"),
                      "reset_at": e.get("reset_at")}
                  for n, e in sorted(models.items())},
        "events_path": str(events_path()),
    }
