"""RUSIE — Ragna Upstream Intelligence & Selective Integration Engine (Release 3).

Feature-first, evidence-driven, worktree-isolated integration of upstream work.
The package is deliberately split so that the deterministic parts (git, patch-ids,
schema, ledger) never depend on a model:

* :mod:`agent.upstream.sources` — remotes, identity, audited read-only git/gh access;
* :mod:`agent.upstream.scanner` — incremental fetch + paginated gh api with ETags;
* :mod:`agent.upstream.history` — force-push/rewrite and deleted-ref detection;
* :mod:`agent.upstream.features` — grouping commits into feature histories;
* :mod:`agent.upstream.evidence` — fenced, untrusted issue/PR intelligence;
* :mod:`agent.upstream.classify` — eligibility and ranking;
* :mod:`agent.upstream.compare` — local state and ownership classes;
* :mod:`agent.upstream.deps` — dependency closure and Blocked (dependency);
* :mod:`agent.upstream.reconstruct` / ``integrate`` / ``verify`` — patch series,
  batches in worktrees, independent verification;
* :mod:`agent.upstream.ledger` — ``<hermes home>/upstream/rusie.db``;
* :mod:`agent.upstream.controller` — how much work is worth doing.

RUSIE never calls ``hermes update`` and never pushes.
"""

from __future__ import annotations

__version__ = "1.0.0"
PACKAGE = "agent.upstream"

from .ledger import (  # noqa: E402,F401
    DEFAULT_LEASE_SECONDS,
    GATES,
    SCHEMA_VERSION,
    STATE_ALREADY_PRESENT,
    STATE_BLOCKED,
    STATE_CLASSIFIED,
    STATE_DEFERRED,
    STATE_DISCOVERED,
    STATE_IN_PROGRESS,
    STATE_INTEGRATED,
    STATE_NEEDS_REVIEW,
    STATE_READY,
    STATE_REJECTED,
    STATE_SUPERSEDED,
    STATE_UNVERIFIED,
    STATE_VERIFIED,
    STATES,
    Candidate,
    InvalidState,
    Ledger,
    LedgerError,
    default_path,
)

__all__ = [
    "__version__",
    "Candidate",
    "DEFAULT_LEASE_SECONDS",
    "GATES",
    "InvalidState",
    "Ledger",
    "LedgerError",
    "SCHEMA_VERSION",
    "STATES",
    "STATE_ALREADY_PRESENT",
    "STATE_BLOCKED",
    "STATE_CLASSIFIED",
    "STATE_DEFERRED",
    "STATE_DISCOVERED",
    "STATE_IN_PROGRESS",
    "STATE_INTEGRATED",
    "STATE_NEEDS_REVIEW",
    "STATE_READY",
    "STATE_REJECTED",
    "STATE_SUPERSEDED",
    "STATE_UNVERIFIED",
    "STATE_VERIFIED",
    "default_path",
]
