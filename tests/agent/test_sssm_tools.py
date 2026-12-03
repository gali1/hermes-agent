"""Contract tests for the SSSM tool surface (:mod:`agent.sssm.tools`).

NEW-8: ``tools.py`` was imported by nothing.  It is now the single surface the
context engine registers, so its two entry points are pinned here:

* ``get_tool_schemas(config=None)`` — three schemas, fresh copies, config
  tolerant;
* ``handle_tool_call(name, args, *, hermes_home=None)`` — bounded output,
  per-home index, path refusal, no invented content.

The engine call-site itself is engine.py (W1): these tests only prove the
surface it will call.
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
NAMES = ("sssm_read", "sssm_search", "sssm_state")


def _tools():
    from agent.sssm import tools
    return tools


def _home_with_doc(text: str, name: str = "notes.md"):
    """Temp home + indexed file, indexed through the surface's own retriever."""
    tools = _tools()
    tools.reset_default_retriever()
    home = tempfile.mkdtemp(prefix="sssm-tools-")
    path = Path(home) / name
    path.write_text(text, encoding="utf-8")
    retriever = tools.retriever_for_home(home)
    retriever.index_file(path)
    return home, path, retriever


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
def test_get_tool_schemas_returns_the_three_tools():
    tools = _tools()
    schemas = tools.get_tool_schemas()
    assert isinstance(schemas, list) and len(schemas) == 3
    assert tuple(schema["name"] for schema in schemas) == NAMES
    for schema in schemas:
        assert schema["description"].strip()
        assert schema["parameters"]["type"] == "object"
        assert "additionalProperties" in schema["parameters"]


def test_get_tool_schemas_accepts_config_and_does_not_leak_mutations():
    tools = _tools()
    schemas = tools.get_tool_schemas(config={"selective_read_window_chars": 1234})
    read = next(schema for schema in schemas if schema["name"] == "sssm_read")
    assert "1234" in read["parameters"]["properties"]["chars"]["description"]

    # The caller (agent_init dedupes by name and appends) may mutate its copy.
    read["parameters"]["properties"]["chars"]["maximum"] = 1
    fresh = tools.get_tool_schemas()
    read_again = next(schema for schema in fresh if schema["name"] == "sssm_read")
    assert read_again["parameters"]["properties"]["chars"]["maximum"] == HARD_CAP

    # Unusable config values fall back instead of raising at registration.
    for bad in (None, {}, {"selective_read_window_chars": "not-a-number"}, object()):
        assert len(tools.get_tool_schemas(config=bad)) == 3


def test_tool_names_are_the_registered_names():
    tools = _tools()
    assert tools.TOOL_NAMES == NAMES
    assert set(tools.TOOL_SCHEMAS_BY_NAME) == set(NAMES)


# --------------------------------------------------------------------------- #
# read
# --------------------------------------------------------------------------- #
def test_read_returns_a_bounded_window_for_the_agents_own_home():
    body = "".join(f"line {i:05d} " + "y" * 60 + "\n" for i in range(3000))
    home, path, _ = _home_with_doc(body + "the tail marker TAILWIND-42\n")
    assert path.stat().st_size > 100_000

    out = _tools().handle_tool_call(
        "sssm_read", {"path": str(path), "chars": 10_000_000}, hermes_home=home
    )
    assert len(out) <= HARD_CAP, f"read returned {len(out)} chars"
    assert out.startswith("[sssm file:")
    assert "next: --start" in out.splitlines()[0]


def test_read_around_lands_on_the_requested_line():
    body = "".join(f"line {i:05d} " + "y" * 60 + "\n" for i in range(2000))
    home, path, _ = _home_with_doc(body[: len(body) // 2] + "anchor ANCHOR-7 line\n" + body[len(body) // 2:])
    line = path.read_text(encoding="utf-8").splitlines().index("anchor ANCHOR-7 line") + 1

    out = _tools().handle_tool_call(
        "sssm_read", {"path": str(path), "around": line}, hermes_home=home
    )
    assert "ANCHOR-7" in out
    assert len(out) <= HARD_CAP
    assert "chars " in out.splitlines()[0]


def test_read_refuses_paths_outside_the_home():
    home, _, _ = _home_with_doc("inside\n")
    with tempfile.TemporaryDirectory() as elsewhere:
        outside = Path(elsewhere) / "secret.txt"
        outside.write_text("not yours\n", encoding="utf-8")
        out = _tools().handle_tool_call(
            "sssm_read", {"path": str(outside)}, hermes_home=home
        )
    assert out.startswith("REFUSED"), out
    assert "not yours" not in out


def test_read_requires_a_path_and_reports_a_missing_file():
    home, _, _ = _home_with_doc("inside\n")
    tools = _tools()
    assert tools.handle_tool_call("sssm_read", {}, hermes_home=home).startswith("ERROR")
    missing = tools.handle_tool_call(
        "sssm_read", {"path": "nope.txt"}, hermes_home=home
    )
    assert missing.startswith("ERROR") and "nope.txt" in missing


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def test_search_finds_an_exact_identifier_with_provenance():
    home, path, _ = _home_with_doc(
        "first line\nmigration hash DEADBEEFCAFE1234 recorded\nlast line\n"
    )
    out = _tools().handle_tool_call(
        "sssm_search", {"query": "DEADBEEFCAFE1234"}, hermes_home=home
    )
    assert "hits=1" in out
    assert "exact" in out
    assert "sha256:" in out, out
    assert "DEADBEEFCAFE1234" in out


def test_search_reports_a_gap_without_naming_a_source():
    home, path, _ = _home_with_doc("only this line exists\n")
    out = _tools().handle_tool_call(
        "sssm_search", {"query": "ZZQX-NOT-THERE-991"}, hermes_home=home
    )
    assert "hits=0" in out
    assert "no matches" in out
    assert path.name not in out


def test_search_rejects_an_empty_query_and_a_bad_kind():
    home, _, _ = _home_with_doc("something\n")
    tools = _tools()
    assert tools.handle_tool_call("sssm_search", {"query": "   "}, hermes_home=home).startswith("ERROR")
    assert tools.handle_tool_call("sssm_search", {"query": "x", "kind": "sql"}, hermes_home=home).startswith("ERROR")


def test_search_expansion_stays_bounded():
    body = "\n".join(f"token_{i:04d} references helper_{i:04d} in module_{i:04d}" for i in range(400))
    home, path, _ = _home_with_doc(body + "\n")
    out = _tools().handle_tool_call(
        "sssm_search", {"query": "token_0100", "expand": True, "rounds": 3},
        hermes_home=home,
    )
    assert "[sssm expansion" in out
    assert len(out) <= HARD_CAP


# --------------------------------------------------------------------------- #
# state / dispatch
# --------------------------------------------------------------------------- #
def test_state_reports_the_index_for_that_home():
    home, path, _ = _home_with_doc("indexed body\n")
    out = _tools().handle_tool_call("sssm_state", {}, hermes_home=home)
    assert "indexed_files: 1" in out
    assert str(Path(home)) in out
    assert "hard cap 8000" in out


def test_unknown_tool_and_non_dict_args_do_not_raise():
    tools = _tools()
    home, _, _ = _home_with_doc("x\n")
    unknown = tools.handle_tool_call("sssm_nope", {}, hermes_home=home)
    assert unknown.startswith("ERROR") and "sssm_nope" in unknown
    # Non-mapping args are treated as empty, never as a crash.
    assert tools.handle_tool_call("sssm_read", None, hermes_home=home).startswith("ERROR")
    assert tools.handle_tool_call("", {}, hermes_home=home).startswith("ERROR")


def test_every_reply_is_capped():
    tools = _tools()
    home, path, _ = _home_with_doc("hit MARKER-1 here\n" * 500)
    for name, args in (
        ("sssm_search", {"query": "MARKER-1", "limit": 50}),
        ("sssm_state", {}),
        ("sssm_read", {"path": str(path), "chars": HARD_CAP}),
    ):
        out = tools.handle_tool_call(name, args, hermes_home=home)
        assert isinstance(out, str) and out
        assert len(out) <= HARD_CAP, f"{name} returned {len(out)} chars"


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
