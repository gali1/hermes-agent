"""Adaptive Skill Intelligence Layer (Release 2, Phase 16).

A deterministic, measured, cache-safe controller that decides which *existing*
skills are worth paying for on this turn, and learns only from measured outcomes.
It extends the skill loop Hermes already has (system-prompt index + ``skill_view``)
and never builds a second skill-selection system.

Guarantees:

* ``skills.adaptive.mode: off`` (the default) — no controller, no scoring, no DB
  file, byte-identical prompts.  ``open_session`` returns an inert session.
* **Readiness is not permission (I-16).**  Nothing here grants tools, toolsets,
  approvals or scope.  Skill text is untrusted content, fenced on injection.
* **Prompt cache is sacred.**  Injection is append-only at a turn boundary; the
  system prompt and toolsets are never rebuilt mid-session.
* **Loads are not successes.**  Promotion needs measured outcomes across
  sessions and days; one long task counts once.

Entry point for a runtime::

    from agent.adaptive_skills import open_session

    session = open_session(session_id, context="cli")
    result = session.begin_turn(user_text)          # result.injection_text
    ...
    session.end_turn(success=True, verified=True)
"""

from __future__ import annotations

from typing import Optional

from agent.adaptive_skills.config import (
    AdaptiveConfig, LEVELS, level_for_score, level_rank, load_config, reload_config,
)
from agent.adaptive_skills.features import Turn, TurnFeatures, extract
from agent.adaptive_skills.store import AdaptiveStore, hash_id, open_store
from agent.adaptive_skills.catalog import SkillMeta, is_hard_excluded, load_catalog
from agent.adaptive_skills.controller import (
    ActivationPlan, AdaptiveSession, Controller, Decision, TurnResult, evaluate_turn,
)
from agent.adaptive_skills import completion, injection, learning, scoring

__all__ = [
    "AdaptiveConfig", "AdaptiveSession", "ActivationPlan", "AdaptiveStore", "Controller",
    "Decision", "LEVELS", "SkillMeta", "Turn", "TurnFeatures", "TurnResult",
    "completion", "evaluate_turn", "extract", "hash_id", "injection", "is_hard_excluded",
    "learning", "level_for_score", "level_rank", "load_catalog", "load_config",
    "open_session", "open_store", "reload_config", "scoring",
]


def open_session(session_id: str, *, context: str = "cli",
                 cfg: Optional[AdaptiveConfig] = None, **kwargs) -> AdaptiveSession:
    """The single runtime hook.  With mode ``off`` this touches nothing."""
    return AdaptiveSession(session_id, context=context, cfg=cfg or load_config(), **kwargs)
