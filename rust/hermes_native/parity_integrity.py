"""Parity checks for the Rust SSSM integrity helpers.

Always validates the pure-Python reference in ``agent/sssm/schema.py`` and
``agent/sssm/integrity.py``.  When ``hermes_native`` is importable and
``HERMES_NATIVE`` is not ``"0"``, the native ``payload_hash`` / ``verify_chain``
results are compared against that reference.  When native is disabled or
unavailable the script prints ``native=disabled`` and still exercises the Python
reference, so ``HERMES_NATIVE=0`` changes behaviour instead of being a no-op.

Run from the repo root with the project venv::

    .venv/Scripts/python.exe rust/hermes_native/parity_integrity.py

The Python reference is only *read*; no live ``sssm.db`` is touched.
"""

import json
import os

from agent.sssm import integrity, payload_codec
from agent.sssm.schema import canonical_json, payload_hash as py_payload_hash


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
    """Neutralise optional accelerators so the reference stays pure Python."""
    for module, names in (
        (integrity, ("_native_payload_hash",)),
        (
            payload_codec,
            ("_native_encode", "_native_decode", "_native_bytes_saved"),
        ),
    ):
        for name in names:
            if hasattr(module, name):
                setattr(module, name, None)


_force_python_reference()
n = _load_native()


def ref_canonical(text):
    return canonical_json(json.loads(text))


def ref_payload_hash(text):
    return py_payload_hash(json.loads(text))


def make_row(version, parent_hash, payload, quarantined=0):
    return {
        "version": version,
        "parent_hash": parent_hash,
        "payload": canonical_json(payload),
        "payload_hash": py_payload_hash(payload),
        "quarantined": quarantined,
    }


def obj(version):
    return {"version": version, "schema_version": 1, "objective": "obj-%d" % version}


def main():
    payloads = [
        {"version": 1, "schema_version": 1, "objective": "hello"},
        {"b": 2, "a": 1, "nested": {"z": True, "y": None, "x": [1, 2, 3]}},
        {"text": "h\u00e9llo \u4e16\u754c \U0001f680", "emoji": "\U0001f600"},
        {"text": "line1\r\nline2\rline3\n"},
        {"f": 1.5, "g": -2.25, "h": 0.1},
        {"t": True, "f": False, "n": None},
        {},
        {"Z": 1, "a": 2, "A": 3, "z": 4},
        {"s": "quote\" backslash\\ tab\t newline\n unicode\u00e9"},
        {"mixed": [1, "two", 3.0, False, None, {"k": "v"}]},
    ]

    checks = 0
    for payload in payloads:
        # Feed deliberately unsorted text: the native side must canonicalise it.
        text = json.dumps(payload, ensure_ascii=False)
        ref_json = ref_canonical(text)
        ref_hash = ref_payload_hash(text)
        # Reference self-consistency: canonical JSON is idempotent (and its
        # newline normalisation removes \r) and the payload hash is a stable
        # 64-char blake2b digest.
        assert canonical_json(json.loads(ref_json)) == ref_json, payload
        assert "\r" not in ref_json, payload
        assert len(ref_hash) == 64 and ref_hash == py_payload_hash(payload), payload
        if n is not None:
            assert n.canonical_json(text) == ref_json, payload
            assert n.payload_hash(text) == ref_hash, payload
        checks += 2

    r1 = make_row(1, None, obj(1))
    r2 = make_row(2, r1["payload_hash"], obj(2))
    r3 = make_row(3, r2["payload_hash"], obj(3))

    q_bad = dict(r2, payload_hash="0" * 64, quarantined=1)
    r3b = make_row(3, r1["payload_hash"], obj(3))

    r5 = make_row(5, "deadbeef", obj(5))
    r6 = make_row(6, r5["payload_hash"], obj(6))

    cases = {
        "valid": [r1, r2, r3],
        "bad_hash": [r1, dict(r2, payload_hash="0" * 64), r3],
        "bad_parent": [r1, r2, dict(r3, parent_hash="f" * 64)],
        "bad_genesis": [dict(r1, parent_hash="a" * 64), r2, r3],
        "quarantined": [r1, q_bad, r3b],
        "pruned": [r5, r6],
    }

    for name, rows in cases.items():
        good, broken = integrity._walk(rows)
        # Reference sanity: a verifying chain is reported in version order and a
        # broken chain reports the first offending version.
        if broken is None:
            assert [int(row["version"]) for row in good] == [
                int(row["version"]) for row in rows if not int(row.get("quarantined") or 0)
            ], (name, good)
        else:
            assert [int(row["version"]) for row in good] == [
                int(row["version"])
                for row in rows
                if int(row["version"]) < broken and not int(row.get("quarantined") or 0)
            ], (name, good, broken)
        if n is not None:
            result = json.loads(n.verify_chain(json.dumps(rows)))
            assert result["ok"] == (broken is None), (name, result, broken)
            if broken is None:
                assert result["checked"] == len(good), (name, result, len(good))
            else:
                assert result["version"] == broken, (name, result, broken)
        checks += 1

    state = "on" if n is not None else "disabled"
    print(f"INTEGRITY PARITY OK (native={state}): {checks} checks")


if __name__ == "__main__":
    main()
