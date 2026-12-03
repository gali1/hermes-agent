"""Stdlib-only builders for the SSSM long-horizon / long-input / stress harnesses.

The harnesses run offline: a fake context-engine delegate, a synthetic
transcript and a temp Hermes home. No provider, no network, no project
dependencies beyond the repository itself.

Design rules encoded here (Directive 10.3-10.5):

* every step is a real turn (user -> assistant tool call -> tool result), so
  the engine observes the same shapes the host produces;
* every tool call id is unique, so a repeated step is detectable;
* ``interrupt`` rebuilds the engine through ``build_engine`` exactly like a new
  inference instance does, rather than mutating private state.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.sssm.config import DEFAULTS, SSSMConfig  # noqa: E402
from agent.sssm.engine import build_engine  # noqa: E402
from agent.sssm.store import SSSMStore  # noqa: E402

__all__ = [
    "Agent",
    "Delegate",
    "db_file",
    "filler_lines",
    "iter_messages",
    "make_engine",
    "open_store",
    "record_decision",
    "record_pin",
    "record_question",
    "sssm_config",
    "step_turn",
    "text_turn",
    "trace_steps",
    "unique_token",
    "write_sources",
]


class Delegate:
    """Minimal context-engine delegate: never compresses, never injects."""

    context_length = 200_000
    threshold_tokens = 120_000
    model = "test-model"

    def select_context(self, messages, **kw):
        return list(messages)

    def should_compress(self, *a, **kw):
        return False

    def compress(self, messages, **kw):
        return list(messages)

    def on_turn_complete(self, *a, **kw):
        return None

    def on_session_start(self, *a, **kw):
        return None

    def on_session_end(self, *a, **kw):
        return None

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, name, args, **kw):
        return ""


class Agent:
    def __init__(self, home: Path | str, session_id: str = "sess-harness") -> None:
        self.session_id = session_id
        self.hermes_home = str(home)
        self.model = "test-model"


def sssm_config(**overrides: Any) -> SSSMConfig:
    values = {**DEFAULTS, "enabled": True}
    values.update(overrides)
    return SSSMConfig(**values)


def make_engine(
    home: Path | str,
    *,
    session_id: str = "sess-harness",
    delegate: Any = None,
    **config_overrides: Any,
) -> tuple[Any, Agent]:
    """Build an engine plus its agent identity; asserts the engine is live."""
    agent = Agent(home, session_id=session_id)
    engine = build_engine(
        delegate or Delegate(),
        sssm_config(**config_overrides),
        agent=agent,
        hermes_home=str(home),
    )
    assert engine is not None, "SSSM engine did not build (disabled or failed)"
    return engine, agent


def step_turn(step: int, *, note: str = "", tool: str = "run_step") -> list[dict[str, Any]]:
    """One synthetic tool-using turn with a unique call id per step."""
    call_id = f"call-{step:03d}"
    args = json.dumps({"step": step, "note": note}, sort_keys=True)
    return [
        {"role": "user", "content": f"step {step}: {note or 'continue the task'}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool, "arguments": args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": f"ok step {step}"},
    ]


def text_turn(step: int, text: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": f"step {step}: {text}"},
        {"role": "assistant", "content": f"done {step}"},
    ]


def trace_steps(
    engine: Any,
    start: int,
    stop: int,
    *,
    note: str = "",
) -> None:
    """Feed sequential turns [start, stop) into the engine."""
    for step in range(start, stop):
        engine.on_turn_complete(step_turn(step, note=note))


def _tool(engine: Any, action: str, **args: Any) -> dict[str, Any]:
    raw = engine.handle_tool_call("sssm", {"action": action, **args})
    try:
        return json.loads(raw)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return {"error": f"non-json tool result: {raw!r}"}


def record_decision(engine: Any, text: str, rationale: str = "") -> dict[str, Any]:
    return _tool(engine, "decide", text=text, rationale=rationale)


def record_question(engine: Any, text: str) -> dict[str, Any]:
    return _tool(engine, "note", text=text, claim_type="question")


def record_pin(engine: Any, text: str) -> dict[str, Any]:
    return _tool(engine, "pin", text=text)


def open_store(home: Path | str) -> SSSMStore:
    dbs = sorted(Path(home).rglob("sssm.db"))
    assert dbs, f"no sssm.db under {home}"
    store = SSSMStore(str(dbs[0]))
    store.apply_schema()
    return store


def db_file(home: Path | str) -> Path:
    dbs = sorted(Path(home).rglob("sssm.db"))
    assert dbs, f"no sssm.db under {home}"
    return dbs[0]


def write_sources(root: Path, files: dict[str, str]) -> dict[str, Path]:
    """Write synthetic source files, returning name -> path."""
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written[name] = path
    return written


def filler_lines(count: int, prefix: str = "filler") -> list[str]:
    return [f"{prefix} line {i:05d} " + ("z" * 60) for i in range(count)]


def unique_token(seed: str) -> str:
    """An identifier-shaped token that no filler line contains."""
    return f"ZQ{seed.upper().replace('-', '')}7731"


def iter_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(m) for m in messages]
