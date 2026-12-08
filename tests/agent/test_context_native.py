"""Parity tests for the native context-measurement acceleration.

``agent/sssm/context_builder.py`` may route ``estimate_tokens``,
``_content_text`` and ``_elision_marker_text`` through ``hermes_native``.  These
tests force both the native and the pure-Python branch in-process and assert
they return identical values for empty, ASCII, emoji, combining, surrogate,
marker-shape and ``str()`` coercion cases.  No store or live DB is opened.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

hermes_native = pytest.importorskip("hermes_native")
cb = importlib.import_module("agent.sssm.context_builder")

_NATIVE_HOOKS = {
    "_native_estimate_tokens": "estimate_tokens",
    "_native_content_text": "content_text",
    "_native_elision_marker": "elision_marker",
    "_native_estimate_message_tokens": "estimate_message_tokens",
}


def _set_hooks(monkeypatch, native: bool) -> None:
    for attribute, function in _NATIVE_HOOKS.items():
        monkeypatch.setattr(
            cb, attribute, getattr(hermes_native, function) if native else None
        )


def _both(monkeypatch, function, *args, **kwargs):
    _set_hooks(monkeypatch, False)
    python = function(*args, **kwargs)
    _set_hooks(monkeypatch, True)
    native = function(*args, **kwargs)
    return python, native


def _assert_parity(monkeypatch, function, *args, **kwargs):
    python, native = _both(monkeypatch, function, *args, **kwargs)
    assert native == python
    assert type(native) is type(python)
    return native


TEXTS = [
    "",
    "plain ascii text",
    "🙂 emoji 🙂",
    "e\u0301 combining",
    "日本語のテキストです",
    "a\ud800b",
]


@pytest.mark.parametrize("text", TEXTS)
def test_estimate_tokens_parity(monkeypatch, text):
    _assert_parity(monkeypatch, cb.estimate_tokens, text)


@pytest.mark.parametrize("value", ["", "abcd", "abcde", 0, 1, 123, b"abc", None])
def test_estimate_tokens_coercion_parity(monkeypatch, value):
    _assert_parity(monkeypatch, cb.estimate_tokens, value)


@pytest.mark.parametrize("text", TEXTS)
def test_content_text_parity(monkeypatch, text):
    _assert_parity(monkeypatch, cb._content_text, text)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        ["a", "b"],
        ("a", "b"),
        [],
        (),
        ["a", {"text": "b"}, {"type": "image"}, {"text": "x", "type": "image"}],
        [{"type": "image", "text": 5}, {"type": "video"}],
        5,
        3.5,
        b"abc",
        True,
        {"a": 1},
        {"text": "z"},
    ],
)
def test_content_text_shapes_parity(monkeypatch, content):
    _assert_parity(monkeypatch, cb._content_text, content)


def test_content_text_lone_surrogate_falls_back(monkeypatch):
    python, native = _both(monkeypatch, cb._content_text, "a\ud800b")
    assert native == python == "a\ud800b"


@pytest.mark.parametrize("text", TEXTS)
def test_message_tokens_parity(monkeypatch, text):
    message = {
        "role": "user",
        "content": [{"type": "text", "text": text}, {"type": "image"}],
        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": text}}],
    }
    _assert_parity(monkeypatch, cb.estimate_message_tokens, message)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "system", "content": ""}],
        [
            {"role": "user", "content": "🙂"},
            {"role": "assistant", "content": "e\u0301"},
            {"role": "tool", "content": None},
        ],
    ],
)
def test_messages_tokens_parity(monkeypatch, messages):
    _assert_parity(monkeypatch, cb.estimate_messages_tokens, messages)


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("turns", [0, 1, 2])
@pytest.mark.parametrize(
    "evidence_ids",
    [
        (),
        ("e1",),
        tuple(f"e{i}" for i in range(8)),
        tuple(f"e{i}" for i in range(9)),
        (1, None, 3.5, True),
    ],
    ids=["none", "one", "eight", "nine", "nonstr"],
)
def test_elision_marker_parity(monkeypatch, count, turns, evidence_ids):
    marker = _assert_parity(
        monkeypatch,
        cb._elision_marker_text,
        count,
        turns=turns,
        evidence_ids=evidence_ids,
    )
    if turns == 0:
        assert "turn" not in marker
    if count == 1:
        assert "1 earlier message" in marker
        assert "1 earlier messages" not in marker
    else:
        assert f"{count} earlier messages" in marker


def test_elision_marker_nine_ids_capped(monkeypatch):
    ids = tuple(f"e{i}" for i in range(9))
    marker = _assert_parity(
        monkeypatch, cb._elision_marker_text, 3, turns=2, evidence_ids=ids
    )
    assert "e7" in marker
    assert "e8" not in marker


class _Coerced:
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return self.value


def test_elision_marker_str_coercion_parity(monkeypatch):
    ids = (_Coerced("alpha"), 7, None, 2.5)
    marker = _assert_parity(
        monkeypatch, cb._elision_marker_text, 4, turns=0, evidence_ids=ids
    )
    assert "alpha, 7, None, 2.5" in marker


@pytest.mark.parametrize("enabled", ["1", "0"])
def test_import_opt_out_controls_hooks(enabled):
    code = (
        "import agent.sssm.context_builder as c; "
        "print('NONE' if c._native_estimate_tokens is None else 'NATIVE')"
    )
    env = dict(os.environ, HERMES_NATIVE=enabled)
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ("NATIVE" if enabled == "1" else "NONE")


MESSAGE_CASES = [
    ("role-only", {"role": "assistant"}),
    ("role-and-empty-content", {"role": "user", "content": None}),
    ("content-string", {"role": "user", "content": "plain ascii text"}),
    ("content-list", {"role": "user", "content": ["a", "b"]}),
    (
        "content-multimodal",
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image"},
                "tail",
            ],
        },
    ),
    ("tool-calls-absent", {"role": "assistant", "content": "no calls"}),
    (
        "tool-calls-present",
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
    ),
    (
        "nested-tool-calls",
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {
                        "name": "g",
                        "arguments": "{\"a\": {\"b\": [1, 2, 3]}}",
                        "meta": {"nested": {"deep": True}},
                    },
                }
            ],
        },
    ),
    (
        "unicode",
        {
            "role": "user",
            "content": "\u65e5\u672c\u8a9e \ud83d\ude42",
            "tool_calls": [{"function": {"arguments": "\u65e5\u672c\u8a9e"}}],
        },
    ),
]


@pytest.mark.parametrize(
    "message",
    [case for _, case in MESSAGE_CASES],
    ids=[name for name, _ in MESSAGE_CASES],
)
def test_message_tokens_shape_parity(monkeypatch, message):
    _assert_parity(monkeypatch, cb.estimate_message_tokens, message)


@pytest.mark.parametrize(
    "message",
    ["raw string message", b"bytes", 7, None, ["not", "a", "mapping"]],
    ids=["str", "bytes", "int", "none", "list"],
)
def test_message_tokens_non_mapping_fallback(monkeypatch, message):
    _assert_parity(monkeypatch, cb.estimate_message_tokens, message)


def test_message_tokens_native_error_falls_back(monkeypatch):
    message = {"role": "user", "content": "fallback", "tool_calls": [{"id": "c"}]}
    _set_hooks(monkeypatch, False)
    expected = cb.estimate_message_tokens(message)

    def _boom(*args, **kwargs):
        raise RuntimeError("native failure")

    monkeypatch.setattr(cb, "_native_estimate_message_tokens", _boom)
    assert cb.estimate_message_tokens(message) == expected


MESSAGE_PROBE = {
    "role": "assistant",
    "content": "\u65e5\u672c\u8a9e \ud83d\ude42",
    "tool_calls": [{"function": {"name": "f", "arguments": "{\"x\": 1}"}}],
}


def test_native_message_tokens_matches_env_off():
    code = (
        "import json; "
        "import agent.sssm.context_builder as c; "
        f"m = json.loads({json.dumps(MESSAGE_PROBE)!r}); "
        "print(c.estimate_message_tokens(m))"
    )
    values = {}
    for mode in ("1", "0"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(_REPO_ROOT),
            env=dict(os.environ, HERMES_NATIVE=mode),
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0, out.stderr
        values[mode] = out.stdout.strip()
    assert values["1"] == values["0"]
