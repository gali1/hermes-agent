"""Hermes lifecycle dispatch for first-party observers and plugins."""

from __future__ import annotations

import logging
from typing import Any, List

logger = logging.getLogger(__name__)


def _observe(hook_name: str, **kwargs: Any) -> None:
    try:
        from hermes_cli.observability import observe_lifecycle

        observe_lifecycle(hook_name, **kwargs)
    except Exception:
        logger.warning("Built-in observability hook failed", exc_info=True)


def _plugin_hooks(hook_name: str, **kwargs: Any) -> List[Any]:
    from hermes_cli import plugins

    return plugins.invoke_hook(hook_name, **kwargs)


# Core (not plugin) cleanup of skill-generated files at a true session boundary. Deliberately
# NOT on ``on_session_end``, which fires at the end of every turn.
_SKILL_ARTIFACT_HOOKS = frozenset({"on_session_finalize", "on_session_reset"})


def _skill_artifacts_cleanup(hook_name: str, **kwargs: Any) -> None:
    """Run session skill-artifact cleanup; bounded and never raises into the boundary."""
    try:
        from agent.skill_artifacts import cleanup_for_hook

        cleanup_for_hook(hook_name, **kwargs)
    except Exception:
        logger.warning("Skill artifact cleanup failed for %s", hook_name, exc_info=True)


def invoke_hook(hook_name: str, **kwargs: Any) -> List[Any]:
    """Notify first-party observers, then invoke compatibility plugin hooks."""
    _observe(hook_name, **kwargs)
    results = _plugin_hooks(hook_name, **kwargs)
    if hook_name in _SKILL_ARTIFACT_HOOKS:
        _skill_artifacts_cleanup(hook_name, **kwargs)
    return results


async def ainvoke_hook(hook_name: str, **kwargs: Any) -> List[Any]:
    """:func:`invoke_hook` for callers on an event loop: same observers-then-plugins
    composition, with ``async def`` plugin callbacks awaited on that loop."""
    _observe(hook_name, **kwargs)
    from hermes_cli import plugins

    results = await plugins.ainvoke_hook(hook_name, **kwargs)
    if hook_name in _SKILL_ARTIFACT_HOOKS:
        _skill_artifacts_cleanup(hook_name, **kwargs)
    return results


def has_hook(hook_name: str) -> bool:
    """Return whether a first-party observer or plugin consumes a hook."""
    try:
        from hermes_cli.observability import handles_hook

        if handles_hook(hook_name):
            return True
    except Exception:
        logger.warning("Unable to inspect built-in observability hooks", exc_info=True)

    from hermes_cli import plugins

    return plugins.has_hook(hook_name)


def finalize_session(**kwargs: Any) -> List[Any]:
    """Notify observers and hard-close one core-owned Relay conversation."""
    _observe("on_session_finalize", **kwargs)

    session_id = str(kwargs.get("session_id") or "")
    if session_id:
        try:
            from agent import relay_runtime

            relay_runtime.SESSION_COORDINATOR.finalize_conversation(
                profile_key=relay_runtime.current_profile_key(),
                session_id=session_id,
            )
        except Exception:
            logger.warning("Core Relay session finalization failed", exc_info=True)

    results = _plugin_hooks("on_session_finalize", **kwargs)
    _skill_artifacts_cleanup("on_session_finalize", **kwargs)
    return results
