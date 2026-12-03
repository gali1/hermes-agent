"""Defaults for the session-end cleanup of skill-generated files.

Kept in a sibling module so ``hermes_cli/config_defaults.py`` (a pure-data leaf that is already
over its line cap) grows by two lines instead of twenty. Imported by that module as
``SESSION_CLEANUP_DEFAULTS`` and mirrored by ``agent/skill_artifacts.DEFAULTS`` (the runtime
fallback when a config file predates the key).

Config shape (user-facing docs):

    skills:
      session_cleanup:
        enabled: false            # default off = identical to today; the rollout sets true per instance
        mode: trash               # trash | delete (delete still verifies hashes; trash is recommended)
        trash_ttl_hours: 24
        orphan_after_hours: 12
        track_outside_workspace: true
        protected_paths: []       # extra roots never touched, besides ~/Documents, ~/Desktop,
                                  # ~/Downloads and every skills directory

``enabled: false`` means nothing is created, tracked or removed: skills keep their per-session
workspace path (``${HERMES_SKILL_OUTPUT_DIR}``) but files written there simply stay on disk,
exactly as today.
"""

from __future__ import annotations

SESSION_CLEANUP_DEFAULTS: dict = {
    "enabled": False,
    "mode": "trash",
    "trash_ttl_hours": 24,
    "orphan_after_hours": 12,
    "track_outside_workspace": True,
    "protected_paths": [],
}
