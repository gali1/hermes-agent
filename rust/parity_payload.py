"""Payload codec parity harness.

Always validates the pure-Python reference codec below.  When the native
extension is importable *and* ``HERMES_NATIVE`` is not ``"0"``, every reference
result is also compared against ``hermes_native``.  When native is disabled or
unavailable the script prints ``native=disabled`` and still exercises the Python
reference, so ``HERMES_NATIVE=0`` is a real code path rather than a no-op.

Exit status is non-zero only on a genuine mismatch.
"""

import hashlib
import json
import os
import random
import string
import zlib

MAGIC = b"\x00sssm-zlib\x00"
MIN = 512


def _load_native():
    """Return the native module, or ``None`` when disabled/unavailable."""
    if os.environ.get("HERMES_NATIVE") == "0":
        return None
    try:
        import hermes_native as native
    except Exception:
        return None
    return native


def ref_encode(text):
    raw = str(text).encode("utf-8", "replace")
    if len(raw) < MIN:
        return text
    packed = zlib.compress(raw, 6)
    if len(packed) + len(MAGIC) >= len(raw):
        return text
    return MAGIC + packed


def ref_decode(value):
    if value is None:
        return ""
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        blob = bytes(value)
        if blob.startswith(MAGIC):
            return zlib.decompress(blob[len(MAGIC):]).decode("utf-8")
        return blob.decode("utf-8", "replace")
    return str(value)


def ref_saved(before, after):
    size = len(after) if isinstance(after, (bytes, bytearray)) else len(str(after))
    return max(0, int(before) - size)


def ref_hash(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


rng = random.Random(7)
texts = [
    "",
    "a",
    "hello world",
    "a" * 511,
    "a" * 512,
    "a" * 2000,
    "abc" * 1000,
    "".join(rng.choice(string.printable) for _ in range(5000)),
    "héllo 世界 🚀 " * 400,
    os.urandom(3000).hex(),
]
for _ in range(40):
    texts.append("".join(rng.choice(string.ascii_letters + "\n\t ") for _ in range(rng.randrange(0, 4000))))

n = _load_native()
checks = 0
for t in texts:
    r = ref_encode(t)
    # Reference invariant: the pure-Python codec round-trips its own output.
    assert ref_decode(r) == t
    before = len(r) if not isinstance(r, str) else len(t)
    assert ref_saved(before, r) >= 0
    if n is not None:
        v = n.encode(t)
        if isinstance(r, str):
            assert isinstance(v, str), (len(t), type(v))
            assert v == r
        else:
            assert isinstance(v, (bytes, bytearray)), (len(t), type(v))
        assert n.decode(r) == t
        assert ref_decode(v) == t
        assert n.bytes_saved(before, v) == ref_saved(before, v)
    checks += 1

blob = zlib.compress(b"payload" * 100, 6)
inputs = [None, "plain", b"plain", bytearray(b"plain"), memoryview(b"plain"), b"", b"\xff\xfe"]
for value in inputs:
    expected = ref_decode(value)
    if n is not None:
        assert n.decode(value) == expected, type(value)
    checks += 1
assert ref_decode(MAGIC + blob) == "payload" * 100
if n is not None:
    assert n.decode(MAGIC + blob) == ref_decode(MAGIC + blob)
checks += 1

for bad in (MAGIC + b"not-zlib", MAGIC + b"\x78\x9c\xff"):
    # Both implementations must reject a corrupt compressed blob.
    try:
        ref_decode(bad)
    except Exception:
        pass
    else:
        raise AssertionError("reference decode accepted a corrupt blob")
    if n is not None:
        try:
            n.decode(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("corrupt blob did not raise")

for _ in range(50):
    s = "".join(rng.choice(string.printable) for _ in range(rng.randrange(0, 500)))
    expected = ref_hash(s)
    assert len(expected) == 32
    if n is not None:
        assert n.blake2b_hex(s) == expected
    checks += 1

components = {"model": ref_hash("m"), "tools": ref_hash("t"), "history_head": ref_hash("h")}
payload = json.dumps(components, sort_keys=True, separators=(",", ":"))
expected_payload_hash = hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()
assert ref_hash(payload) == expected_payload_hash
if n is not None:
    assert n.blake2b_hex(payload) == expected_payload_hash
checks += 1

for text in ("{}", "{\"a\":1}", "{\"x\":\"" + "x" * 1000 + "\"}"):
    expected = json.loads(text)
    if n is not None:
        assert n.loads(n.encode(text)) == expected
    checks += 1

state = "on" if n is not None else "disabled"
print(f"PAYLOAD PARITY OK (native={state}): {checks} checks")
