"""Per-request cache-stability guard.

Observe-first and fail-open: fingerprints the outgoing prefix, records why it
broke, and flags a provider-side cache regression from usage deltas.
"""

from __future__ import annotations


def _record(cause: str, agent) -> None:
    try:
        from hermes_cli.observability.shared_metrics_efficiency import (
            record_cache_break,
        )

        record_cache_break(agent, cause)
    except Exception:
        pass


class CacheStabilityGuard:
    def before_request(self, agent, messages, tools=None) -> None:
        try:
            from agent.cache_stability.config import load_config
            from agent.cache_stability.fingerprint import (
                StablePrefixFingerprint,
                diff,
            )

            cfg = load_config(agent)
            if not cfg.enabled:
                return
            fp = StablePrefixFingerprint.from_agent(agent, messages, tools)
            cause = diff(getattr(self, "_prev_fp", None), fp)
            if cause != "none":
                if cfg.record_breaks:
                    _record(cause, agent)
                agent._cache_stability_last_break = cause
                if cfg.guard_mode == "enforce":
                    try:
                        emit = getattr(agent, "_buffer_diagnostic_status", None)
                        if callable(emit):
                            emit(f"cache prefix broke: {cause}")
                    except Exception:
                        pass
            else:
                agent._cache_stability_last_break = "none"
            try:
                from agent.cache_stability.affinity import (
                    note_affinity,
                    stable_affinity,
                )

                key = stable_affinity(agent)
                rot = note_affinity(agent, key)
                if rot and cfg.record_breaks:
                    _record(rot, agent)
            except Exception:
                pass
            self._prev_fp = fp
        except Exception:
            pass

    def after_response(self, agent, usage) -> None:
        try:
            from agent.cache_stability.config import load_config

            cfg = load_config(agent)
            if not cfg.enabled:
                return
            read = int(getattr(usage, "cache_read_tokens", 0) or 0)
            prompt = getattr(usage, "prompt_tokens", None)
            if prompt is None:
                prompt = (
                    int(getattr(usage, "input_tokens", 0) or 0)
                    + read
                    + int(getattr(usage, "cache_write_tokens", 0) or 0)
                )
            prompt = int(prompt or 0)
            prev = getattr(self, "_prev_usage", None)
            if (
                prev is not None
                and prompt > prev[0]
                and read == 0
                and getattr(agent, "_cache_stability_last_break", "none") == "none"
            ):
                if cfg.record_breaks:
                    _record("provider_cache_regression", agent)
                agent._cache_stability_regime = "provider_cache_regression"
            self._prev_usage = (prompt, read)
        except Exception:
            pass


def get_guard(agent) -> CacheStabilityGuard:
    """Return the agent's guard, creating and attaching one when absent."""
    guard = getattr(agent, "_cache_stability_guard", None)
    if guard is None:
        guard = CacheStabilityGuard()
        try:
            agent._cache_stability_guard = guard
        except Exception:
            pass
    return guard
