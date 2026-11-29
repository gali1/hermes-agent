"""Mechanical superset gate for the capability inventory.

Loads the checked-in baseline (``scripts/capability_inventory_baseline.json``), re-runs
``scripts/capability_inventory.py`` against a throwaway HERMES_HOME, and fails when any
capability that existed in the baseline has DISAPPEARED. New items are allowed — the gate
is deliberately one-directional: the preservation contract says nothing that exists may
vanish, not that nothing may be added.

Runs the inventory in a subprocess for two reasons: the collector imports the CLI, the tool
registry and the plugin manager (global state this test must not poison), and every section
is already defensive, so a broken subsystem shows up as data instead of an import error.

Fast and offline by design: pytest node-id collection is skipped (``--no-pytest``), no
section touches the network, and the whole test is one ~5 s subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "scripts" / "capability_inventory_baseline.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "capability_inventory.py"
RUN_TIMEOUT_S = 120

# Sections that MUST exist. A section silently dropped from the collector is itself a
# capability loss, and an item-level diff alone would not notice it.
REQUIRED_SECTIONS = (
    "cli_tree",
    "slash_commands",
    "config_keys",
    "tools",
    "toolsets",
    "skills",
    "plugins",
    "memory_providers",
    "state_db",
)
OPTIONAL_SECTIONS = ("pytest_nodes",)


def _load_baseline() -> dict:
    if not BASELINE_PATH.is_file():
        pytest.fail(
            f"missing baseline {BASELINE_PATH.name}; regenerate it with:\n"
            f"  python scripts/capability_inventory.py --out {BASELINE_PATH.relative_to(REPO_ROOT).as_posix()}"
        )
    try:
        return json.loads(BASELINE_PATH.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        pytest.fail(f"baseline {BASELINE_PATH} is not valid JSON: {exc}")


_BASELINE = _load_baseline()
_SECTION_IDS = sorted(_BASELINE.get("sections", {}))


@pytest.fixture(scope="module")
def inventory(tmp_path_factory) -> dict:
    """Run the collector once per module against an empty, isolated HERMES_HOME."""
    workdir = tmp_path_factory.mktemp("capability_inventory")
    home = workdir / "home"
    home.mkdir()
    out = workdir / "inventory.json"

    env = dict(os.environ)
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Keep a stray user config or plugin from leaking into the gate.
    env.pop("HERMES_PROFILE", None)

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--out", str(out), "--no-pytest", "--quiet"],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        pytest.fail(
            f"capability_inventory.py exited {proc.returncode}\n"
            f"stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}"
        )
    if not out.is_file():
        pytest.fail(f"capability_inventory.py wrote no JSON (stderr: {proc.stderr[-2000:]})")
    return json.loads(out.read_text(encoding="utf-8-sig"))


def test_baseline_has_required_sections():
    missing = [name for name in REQUIRED_SECTIONS if name not in _BASELINE.get("sections", {})]
    assert not missing, (
        f"baseline is missing required section(s) {missing}; regenerate it: "
        f"python scripts/capability_inventory.py --out scripts/capability_inventory_baseline.json"
    )
    for name in REQUIRED_SECTIONS:
        section = _BASELINE["sections"][name]
        assert section.get("items"), f"baseline section {name!r} has no items — the collector regressed"
        assert "items" in section, f"baseline section {name!r} has no items list"


def test_current_run_covers_required_sections(inventory):
    missing = [name for name in REQUIRED_SECTIONS if name not in inventory.get("sections", {})]
    assert not missing, f"the collector stopped emitting section(s) {missing}"
    for name in REQUIRED_SECTIONS:
        section = inventory["sections"][name]
        assert "items" in section, f"current section {name!r} carries no items list"
        assert not section.get("error"), f"current section {name!r} failed: {section.get('error')}"


@pytest.mark.parametrize("section_name", _SECTION_IDS)
def test_no_capability_disappears(section_name, inventory):
    """Every baseline item must still exist; additions are fine."""
    baseline_section = _BASELINE["sections"][section_name]
    baseline_items = set(baseline_section.get("items") or [])
    if not baseline_items:
        pytest.skip(f"baseline section {section_name!r} is empty")

    current_section = inventory.get("sections", {}).get(section_name)
    assert current_section is not None, (
        f"section {section_name!r} vanished from the inventory "
        f"(baseline had {len(baseline_items)} items)"
    )
    if current_section.get("skipped"):
        pytest.skip(f"section {section_name!r} skipped in this run: {current_section['skipped']}")
    assert not current_section.get("error"), (
        f"section {section_name!r} failed to collect, so preservation cannot be proven: "
        f"{current_section.get('error')}"
    )

    current_items = set(current_section.get("items") or [])
    disappeared = sorted(baseline_items - current_items)
    assert not disappeared, (
        f"{len(disappeared)} {section_name} item(s) disappeared:\n  "
        + "\n  ".join(disappeared[:60])
        + (f"\n  …and {len(disappeared) - 60} more" if len(disappeared) > 60 else "")
        + f"\n\nIf the removal is intentional, regenerate the baseline:\n"
        f"  python scripts/capability_inventory.py --out {BASELINE_PATH.relative_to(REPO_ROOT).as_posix()}"
    )


def test_inventory_is_sorted_and_deduplicated(inventory):
    """The file must stay diff-friendly: sorted, unique items per section."""
    for name, section in inventory["sections"].items():
        items = section.get("items") or []
        assert items == sorted(items), f"section {name!r} items are not sorted"
        assert len(items) == len(set(items)), f"section {name!r} has duplicate items"


def test_section_errors_are_reported_not_swallowed(inventory):
    """A failed section must surface in the top-level ``errors`` map."""
    reported = inventory.get("errors", {})
    for name, section in inventory["sections"].items():
        if section.get("error"):
            assert name in reported, f"section {name!r} failed but is absent from errors"


def _load_collector():
    import importlib.util

    spec = importlib.util.spec_from_file_location("capability_inventory_script", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_section_failure_is_recorded_and_run_continues(tmp_path, monkeypatch):
    """Robustness contract: one broken subsystem degrades to data, never an exception."""
    module = _load_collector()

    def boom(_sec, _ctx):
        raise RuntimeError("synthetic section failure")

    def ok_b(_sec, _ctx):
        _sec.add("probe:b")

    def ok_a(_sec, _ctx):
        _sec.add("probe:a", "probe:a", "")  # duplicates and blanks must collapse

    monkeypatch.setattr(module, "SECTIONS", [("boom", boom), ("ok_b", ok_b), ("ok_a", ok_a)])
    data = module.build_inventory(module.Context(tmp_path, with_pytest=False, pytest_timeout=5, quiet=True))

    assert "synthetic section failure" in data["sections"]["boom"]["error"]
    assert data["sections"]["boom"]["items"] == []
    assert data["sections"]["ok_b"]["items"] == ["probe:b"]
    assert data["sections"]["ok_a"]["items"] == ["probe:a"]
    assert data["errors"] == {"boom": data["sections"]["boom"]["error"]}
    assert data["totals"] == {"ok_b": 1, "ok_a": 1}

