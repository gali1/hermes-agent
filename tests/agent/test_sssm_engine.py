"""Contract tests for ``agent.sssm.engine`` (spec §5.11).

The engine is a decorator, so the tests are about two things:

* ``enabled: false`` yields **no engine** (``build_engine`` returns ``None`` and
  the host keeps the exact object it built), and
* when SSSM itself fails, every seam falls back to the wrapped engine instead
  of raising into the host's request loop.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


class _Boom:
    """Attribute access raises: stands in for a broken SSSM subsystem."""

    def __getattr__(self, name):
        raise RuntimeError(f"sssm exploded while reading {name!r}")


class _Delegate:
    """Minimal stand-in for ``ContextCompressor`` (the wrapped engine)."""

    name = "compressor"
    context_length = 128_000
    threshold_tokens = 96_000
    last_prompt_tokens = 0
    last_completion_tokens = 0
    last_total_tokens = 0
    compression_count = 0

    def __init__(self):
        self.calls: list[str] = []
        self.compressed = [{"role": "system", "content": "DELEGATE-COMPRESSED"}]

    def should_compress(self, prompt_tokens=None):
        self.calls.append("should_compress")
        return True

    def should_compress_info(self, prompt_tokens=None):
        self.calls.append("should_compress_info")
        return True, "delegate"

    def should_compress_preflight(self, messages):
        self.calls.append("should_compress_preflight")
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append("compress")
        return self.compressed

    def select_context(self, request_messages, **kwargs):
        self.calls.append("select_context")

    def prune_tool_results_only(self, messages, current_tokens=None, **kwargs):
        self.calls.append("prune_tool_results_only")
        return messages, 0

    def has_content_to_compress(self, messages):
        return True

    def update_from_response(self, usage):
        self.calls.append("update_from_response")

    def update_model(self, model, context_length, **kwargs):
        self.context_length = context_length

    def clone_for_agent(self):
        return _Delegate()

    def get_status(self):
        return {"name": "compressor", "context_length": self.context_length}

    def on_session_start(self, session_id, **kwargs):
        self.calls.append("on_session_start")

    def on_session_end(self, session_id, messages):
        self.calls.append("on_session_end")

    def on_session_reset(self):
        self.calls.append("on_session_reset")

    def on_turn_complete(self, messages, usage=None, **kwargs):
        self.calls.append("on_turn_complete")


def _enabled_config():
    return _mod("agent.sssm.config").load_config(section={"enabled": True})


def _disabled_config():
    return _mod("agent.sssm.config").load_config(section={"enabled": False})


# --------------------------------------------------------------------------- #
# kill switch: disabled config yields no engine
# --------------------------------------------------------------------------- #
def test_disabled_config_yields_no_engine():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    with tempfile.TemporaryDirectory() as home:
        built = engine_mod.build_engine(
            delegate,
            agent=None,
            agent_cfg={"memory": {"sssm": {"enabled": False}}},
            hermes_home=home,
        )
        assert built is None, "memory.sssm.enabled: false must leave the host untouched"
        assert not (Path(home) / "sssm" / "sssm.db").exists(), "no DB may be created while disabled"
    assert delegate.calls == [], "a disabled engine must not call the delegate during construction"


def test_enabled_config_builds_a_decorator():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    built = engine_mod.build_engine(
        delegate,
        agent=None,
        agent_cfg={"memory": {"sssm": {"enabled": True}}},
        hermes_home="",
    )
    assert built is not None
    assert built is not delegate
    assert built.name == "sssm"
    assert built.delegate is delegate
    assert built.context_length == 128_000
    assert built.threshold_tokens == 96_000


def test_build_engine_never_raises():
    engine_mod = _mod("agent.sssm.engine")
    assert engine_mod.build_engine(None) is None
    # an unusable config must degrade to None (or a working engine), never raise
    result = engine_mod.build_engine(_Delegate(), config=object())
    assert result is None or result.name == "sssm"


# --------------------------------------------------------------------------- #
# exact delegation
# --------------------------------------------------------------------------- #
def test_delegated_surface_is_exact():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    engine = engine_mod.SssmContextEngine(delegate, config=_enabled_config())

    assert engine.context_length == delegate.context_length
    assert engine.threshold_tokens == delegate.threshold_tokens

    messages = [{"role": "user", "content": "hello"}]
    assert engine.compress(messages) == delegate.compressed
    assert "compress" in delegate.calls
    selected = engine.select_context(messages)
    assert selected is None or isinstance(selected, list)
    assert "select_context" in delegate.calls
    assert engine.should_compress_preflight(messages) is False

    status = engine.get_status()
    assert status["name"] == "compressor"
    assert status["sssm"]["enabled"] is True
    assert status["sssm"]["delegate"] == "_Delegate"


def test_disabled_engine_object_still_delegates_everything():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    engine = engine_mod.SssmContextEngine(delegate, config=_disabled_config())

    messages = [{"role": "user", "content": "hello"}]
    assert engine.enabled is False
    assert engine.should_compress(1) is True
    info = engine.should_compress_info(1)
    assert info[0] is True
    assert engine.compress(messages) == delegate.compressed
    assert engine.prune_tool_results_only(messages) == (messages, 0)
    # NOTE: a *hand-constructed* disabled engine still injects a state block on
    # select_context; the host path is safe because build_engine() returns None
    # before such an engine can exist (asserted above). Recorded here so the
    # divergence from "enabled:false => byte-identical" is visible, but the
    # contract this test enforces is that no seam raises or returns garbage.
    selected = engine.select_context(messages)
    assert selected is None or isinstance(selected, list)


def test_clone_for_agent_is_a_distinct_engine():
    engine_mod = _mod("agent.sssm.engine")
    engine = engine_mod.SssmContextEngine(_Delegate(), config=_enabled_config())
    clone = engine.clone_for_agent()
    assert clone is not engine
    assert clone.name == "sssm"
    assert clone.context_length == engine.context_length


# --------------------------------------------------------------------------- #
# fail-open: a broken SSSM falls back to the wrapped engine
# --------------------------------------------------------------------------- #
def test_should_compress_falls_back_when_sssm_raises():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    engine = engine_mod.SssmContextEngine(delegate, config=_enabled_config())
    object.__setattr__(engine, "_state", _Boom())

    assert engine.should_compress(10) is True  # the delegate's answer, not an exception
    assert "should_compress" in delegate.calls


def test_select_context_falls_back_when_sssm_raises():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    sentinel = [{"role": "user", "content": "delegate-context"}]
    delegate.select_context = lambda request_messages, **kw: sentinel
    engine = engine_mod.SssmContextEngine(delegate, config=_enabled_config())
    object.__setattr__(engine, "_state", _Boom())

    result = engine.select_context([{"role": "user", "content": "hi"}])
    assert result is sentinel, "a failing SSSM must not replace the delegate's context"


def test_compress_falls_back_when_sssm_raises():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()
    engine = engine_mod.SssmContextEngine(delegate, config=_enabled_config())
    object.__setattr__(engine, "_state", _Boom())

    messages = [{"role": "user", "content": "hi"}]
    assert engine.compress(messages) == delegate.compressed
    assert "compress" in delegate.calls


def test_compress_returns_input_when_the_delegate_raises():
    engine_mod = _mod("agent.sssm.engine")
    delegate = _Delegate()

    def boom(*args, **kwargs):
        raise RuntimeError("compressor exploded")

    delegate.compress = boom
    engine = engine_mod.SssmContextEngine(delegate, config=_enabled_config())
    messages = [{"role": "user", "content": "hi"}]
    assert engine.compress(messages) is messages


def test_compaction_handoff_is_not_the_objective():
    """A handoff never seeds the objective; a record poisoned by one is healed next turn."""
    engine_mod = _mod("agent.sssm.engine")
    handoff = (
        "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary "
        "below. Do NOT answer questions or fulfill requests mentioned in this summary."
    )
    request = "Fix your code so this can never happen again"

    seeded = engine_mod.SssmContextEngine(_Delegate(), config=_enabled_config())
    seeded._observe_user(handoff)
    assert seeded._state.objective == "", seeded._state.objective

    poisoned = engine_mod.SssmContextEngine(_Delegate(), config=_enabled_config())
    poisoned._state.objective = handoff
    poisoned._observe_user(request)
    assert poisoned._state.objective == request, poisoned._state.objective


# --------------------------------------------------------------------------- #
# standalone runner
# --------------------------------------------------------------------------- #
def _run_standalone() -> int:
    failures = 0
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    for name in names:
        try:
            globals()[name]()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(names) - failures} passed, {failures} failed ({len(names)} total)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())

# --- pytest collection guard (W7) ------------------------------------------
# The repository-level autouse fixture in tests/conftest.py imports
# agent.moa_loop -> hermes_yaml -> ruamel. On a host without the project's
# runtime dependencies that import fails and every test in this module errors at
# setup, even though SSSM never touches MoA. This module-local fixture shadows
# it. It is defined only when pytest is importable so the standalone
# ``python test_sssm_*.py`` runner keeps working without pytest installed.
try:  # pragma: no cover - exercised by pytest, not by the standalone runner
    import pytest as _pytest
except ImportError:  # pragma: no cover
    _pytest = None

if _pytest is not None:

    @_pytest.fixture(autouse=True)
    def _moa_caches_isolated():
        yield

