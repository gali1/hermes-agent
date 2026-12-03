"""Contract tests for ``agent.sssm.retrieval`` (spec §5.9, §11.4).

Focused on the two hard rules:

* selective reading of a large source is **bounded** (never more than 8000
  characters, never the whole file), and
* an absent token returns no hits — a gap is reported, never filled with a
  guess — while an exact identifier in an indexed source is found.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

HARD_CAP = 8000


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


def _retriever(home: str):
    retrieval = _mod("agent.sssm.retrieval")
    return retrieval.EvidenceRetriever(hermes_home=home, allowed_roots=[home])


def _big_file(root: Path, chars: int = 300_000) -> Path:
    path = root / "huge.log"
    head = "HEAD-MARKER line one\n"
    middle = "MIDDLE-MARKER appears here\n"
    tail = "TAIL-MARKER is the last useful line\n"
    filler = ("x" * 79 + "\n")
    body = [head]
    written = len(head)
    while written < chars // 2:
        body.append(filler)
        written += len(filler)
    body.append(middle)
    written += len(middle)
    while written < chars:
        body.append(filler)
        written += len(filler)
    body.append(tail)
    path.write_text("".join(body), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# selective reading
# --------------------------------------------------------------------------- #
def test_selective_read_never_exceeds_8000_chars():
    with tempfile.TemporaryDirectory() as home:
        root = Path(home)
        path = _big_file(root)
        size = path.stat().st_size
        assert size > 200_000

        text = _retriever(home).selective_read(path)
        assert isinstance(text, str) and text
        assert len(text) <= HARD_CAP, f"selective read returned {len(text)} chars"
        assert len(text) < size, "the whole file must never be inlined"


def test_selective_read_clamps_an_oversized_window_request():
    with tempfile.TemporaryDirectory() as home:
        path = _big_file(Path(home))
        text = _retriever(home).selective_read(path, chars=10_000_000)
        assert len(text) <= HARD_CAP

        shifted = _retriever(home).selective_read(path, start=150_000, chars=10_000_000)
        assert len(shifted) <= HARD_CAP
        assert shifted != text, "a window starting elsewhere must return different text"


def test_small_file_is_returned_intact():
    with tempfile.TemporaryDirectory() as home:
        path = Path(home) / "small.md"
        path.write_text("# title\nthe exact small body\n", encoding="utf-8")
        text = _retriever(home).selective_read(path)
        assert "the exact small body" in text
        assert len(text) <= HARD_CAP


def test_read_window_is_bounded_too():
    with tempfile.TemporaryDirectory() as home:
        path = _big_file(Path(home))
        window = _retriever(home).read_window(path)
        text = getattr(window, "text", window)
        assert len(text) <= HARD_CAP


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #
def test_exact_identifier_is_found_in_an_indexed_source():
    with tempfile.TemporaryDirectory() as home:
        path = Path(home) / "notes.md"
        path.write_text(
            "config key memory.sssm.enabled controls the kill switch\n"
            "the migration hash is DEADBEEFCAFE1234\n",
            encoding="utf-8",
        )
        retriever = _retriever(home)
        retriever.index_file(path)

        hits = retriever.search("DEADBEEFCAFE1234")
        assert hits, "an indexed exact identifier must be retrievable"
        top = hits[0]
        assert "DEADBEEFCAFE1234" in (top.snippet + path.read_text(encoding="utf-8"))
        assert getattr(top, "kind", "") == "file"


def test_missing_token_returns_a_gap_not_a_guess():
    with tempfile.TemporaryDirectory() as home:
        path = Path(home) / "notes.md"
        path.write_text("nothing matches here\n", encoding="utf-8")
        retriever = _retriever(home)
        retriever.index_file(path)

        assert retriever.search("qzxwv-qxjz") == []
        assert retriever.search("absenttoken") == []
        assert retriever.search("") == []


def test_paths_outside_the_allowed_roots_are_refused():
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as elsewhere:
        outside = Path(elsewhere) / "secret.txt"
        outside.write_text("not yours\n", encoding="utf-8")
        retriever = _retriever(home)
        try:
            retriever.selective_read(outside)
        except Exception as exc:
            assert exc.__class__.__name__ in {
                "PathNotAllowed",
                "PermissionError",
                "ValueError",
                "FileNotFoundError",
            }, exc
        else:  # pragma: no cover - the contract is refusal
            raise AssertionError("a path outside the allowed roots must not be read")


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
