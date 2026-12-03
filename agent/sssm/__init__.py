"""Semantic State Space Memory (SSSM) — public package surface.

Importing :mod:`agent.sssm` must stay cheap: nothing but this module is imported
until a public name is actually touched.  Every name in :data:`__all__` resolves
through :pep:`562` module ``__getattr__`` to its owning module, so
``hermes --help``, cron paths and subagents that merely import the package pay
no cost for SQLite, the engine or the transition machinery.

Public surface (spec §4, module manifest):

    SSSMConfig, load_config              -> agent.sssm.config
    STATE_FORMAT_VERSION                 -> agent.sssm.schema
    SemanticStateManager                 -> agent.sssm.manager
    StateTransitionEngine                -> agent.sssm.transition
    ContextCompactionEngine              -> agent.sssm.compaction
    SssmContextEngine, build_engine      -> agent.sssm.engine
    SSSMStore                            -> agent.sssm.store
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "SSSMConfig",
    "load_config",
    "SemanticStateManager",
    "StateTransitionEngine",
    "ContextCompactionEngine",
    "CompactionError",
    "SssmContextEngine",
    "build_engine",
    "SSSMStore",
    "STATE_FORMAT_VERSION",
]

#: name -> (module relative to this package, attribute name)
_LAZY: dict[str, tuple[str, str]] = {
    "SSSMConfig": (".config", "SSSMConfig"),
    "load_config": (".config", "load_config"),
    "STATE_FORMAT_VERSION": (".schema", "STATE_FORMAT_VERSION"),
    "SemanticStateManager": (".manager", "SemanticStateManager"),
    "StateTransitionEngine": (".transition", "StateTransitionEngine"),
    "ContextCompactionEngine": (".compaction", "ContextCompactionEngine"),
    "CompactionError": (".compaction", "CompactionError"),
    "SssmContextEngine": (".engine", "SssmContextEngine"),
    "build_engine": (".engine", "build_engine"),
    "SSSMStore": (".store", "SSSMStore"),
}

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    """Resolve a public name lazily (PEP 562)."""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    try:
        module = importlib.import_module(module_name, __name__)
    except ImportError as exc:  # pragma: no cover - only in a partial install
        raise AttributeError(
            f"{name!r} is unavailable: {module_name!r} could not be imported ({exc})"
        ) from exc
    value = getattr(module, attr_name)
    globals()[name] = value  # cache: later lookups skip the import machinery
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
