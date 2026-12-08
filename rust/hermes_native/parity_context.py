"""Parity checks for the Rust context-measurement helpers.

Always validates the pure-Python reference in ``agent/sssm/context_builder.py``.
When ``hermes_native`` is importable and ``HERMES_NATIVE`` is not ``"0"``, the
native ``estimate_tokens`` / ``elision_marker`` / ``content_text`` results are
compared against that reference.  When native is disabled or unavailable the
script prints ``native=disabled`` and still exercises the Python reference, so
``HERMES_NATIVE=0`` is a real code path rather than a no-op.

Run from the repo root with the project venv::

    .venv/Scripts/python.exe rust/hermes_native/parity_context.py

The Python module is only *read*; no SSSM state is touched.
"""

import os

from agent.sssm import context_builder as c


def _load_native():
    """Return the native module, or ``None`` when disabled/unavailable."""
    if os.environ.get("HERMES_NATIVE") == "0":
        return None
    try:
        import hermes_native as native
    except Exception:
        return None
    return native


def _force_python_reference():
    """Neutralise optional accelerators so ``c`` stays the pure-Python reference."""
    for name in (
        "_native_estimate_tokens",
        "_native_content_text",
        "_native_elision_marker",
    ):
        if hasattr(c, name):
            setattr(c, name, None)


_force_python_reference()
n = _load_native()


TOKEN_TEXTS = [
    "",
    "a",
    "abc",
    "abcd",
    "abcde",
    "hello world",
    "h\u00e9llo",
    "\u4f60\u597d\u4e16\u754c",
    "\U0001f642",
    "\U0001f642" * 3,
    "a" * 17,
    "line1\nline2\nline3\n",
    "  ",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059",
    "e\u0301",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
]

MARKER_CASES = [
    (1, 0, []),
    (2, 0, []),
    (0, 1, []),
    (1, 1, []),
    (2, 3, []),
    (5, 2, ["ev1"]),
    (5, 2, ["ev1", "ev2"]),
    (10, 4, [f"e{i}" for i in range(10)]),
    (3, 1, ["\u65e5\u672c", "x"]),
    (7, 0, ["a" * 50]),
    (2, 2, ["", "id2"]),
    (1, 1, [str(i) for i in range(12)]),
]

CONTENT_VALUES = [
    None,
    "",
    "plain",
    123,
    1.5,
    True,
    ["a", "b"],
    ("a", "b"),
    ["a", {"text": "b"}, {"text": "c", "type": "image"}],
    [{"type": "image"}],
    [{"text": "x", "type": "image"}, "y"],
    [{"text": None, "type": "image"}],
    [{"text": 123, "type": "image"}],
    [{"other": 1}, "z"],
    [["nested"], "z"],
    [],
    {"text": "hi"},
    {"type": "image"},
    {"text": "a", "type": "image"},
    {"foo": "bar"},
    [{"text": "a"}, {"text": "b"}],
    ["", ""],
    ["\u4f60\u597d", {"text": "\u4e16\u754c"}],
]


def main():
    checks = 0
    for text in TOKEN_TEXTS:
        expected = c.estimate_tokens(text)
        # Pure-Python reference: ceil(chars / 4), and zero only for empty text.
        assert expected == (0 if not text else (len(str(text)) + 3) // 4), repr(text)
        if n is not None:
            assert n.estimate_tokens(text) == expected, repr(text)
        checks += 1
    expected = c.estimate_tokens(None)
    assert expected == 0
    if n is not None:
        assert n.estimate_tokens(None) == expected
    checks += 1

    for count, turns, ids in MARKER_CASES:
        expected = c._elision_marker_text(count, turns=turns, evidence_ids=ids)
        if n is not None:
            assert n.elision_marker(count, turns, ids) == expected, (count, turns, ids)
        checks += 1

    # Also exercise keyword/default call shapes.
    expected = c._elision_marker_text(3)
    if n is not None:
        assert n.elision_marker(3) == expected
    checks += 1
    expected = c._elision_marker_text(3, evidence_ids=["a"])
    if n is not None:
        assert n.elision_marker(3, evidence_ids=["a"]) == expected
    checks += 1

    for value in CONTENT_VALUES:
        expected = c._content_text(value)
        if n is not None:
            actual = n.content_text(value)
            assert actual == expected, (value, actual, expected)
        checks += 1

    # Ordering check: evidence ids are capped, not reordered.
    ids = [f"id-{i}" for i in range(20)]
    expected = c._elision_marker_text(9, turns=2, evidence_ids=ids)
    if n is not None:
        assert n.elision_marker(9, 2, ids) == expected
    checks += 1

    state = "on" if n is not None else "disabled"
    print(f"CONTEXT PARITY OK (native={state}): {checks} checks")


if __name__ == "__main__":
    main()
