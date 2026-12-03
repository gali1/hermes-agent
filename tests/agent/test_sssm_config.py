"""Contract tests for ``agent.sssm.config`` (spec §5.1, §7).

Covers: the opt-in default, the six modes, every documented default, the
clamps, unknown-key tolerance, garbage input (never raises), yaml discovery,
runtime overrides, and the kill switch.

Runnable two ways::

    python3 tests/agent/test_sssm_config.py     # plain asserts
    python3 -m pytest tests/agent/test_sssm_config.py -q
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:  # standalone execution from the repo root
    sys.path.insert(0, str(_REPO_ROOT))


def _mod(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - reported as a test failure
        raise AssertionError(f"{name} is not importable yet: {exc}") from exc


def _enabled_section(**overrides):
    section = {"enabled": True}
    section.update(overrides)
    return section


# --------------------------------------------------------------------------- #
# defaults / opt-in
# --------------------------------------------------------------------------- #
def test_default_is_disabled_opt_in():
    config = _mod("agent.sssm.config")
    with tempfile.TemporaryDirectory() as home:
        cfg = config.load_config(hermes_home=home)
    assert cfg.enabled is False, "SSSM must be opt-in (enabled: false by default)"
    assert cfg.mode == "adaptive"


def test_six_modes_are_exact():
    config = _mod("agent.sssm.config")
    assert tuple(config.MODES) == (
        "adaptive",
        "single_action",
        "threshold",
        "full_history",
        "selective_reading",
        "hybrid",
    )
    assert len(config.MODES) == 6


def test_documented_defaults():
    config = _mod("agent.sssm.config")
    cfg = config.load_config(section=_enabled_section())
    expected = {
        "mode": "adaptive",
        "data_dir": "sssm",
        "db_filename": "sssm.db",
        "threshold_fraction": 0.60,
        "preflight_fraction": 0.90,
        "output_reserve_fraction": 0.15,
        "output_reserve_max_tokens": 32768,
        "min_headroom_tokens": 4096,
        "min_turns_between_compactions": 1,
        "max_compactions_per_turn": 4,
        "keep_last_messages": 6,
        "protect_first_n": 3,
        "state_block_budget_chars": 2600,
        "verify_on_read": True,
        "verify_on_write": True,
        "retry_max": 3,
        "busy_timeout_ms": 5000,
        "keep_versions": 200,
        "archive_after_days": 90,
        "max_state_bytes": 262144,
        "evidence_max_results": 8,
        "evidence_budget_chars": 3000,
        "evidence_max_excerpt_chars": 2000,
        "selective_read_max_inline_bytes": 32768,
        "selective_read_window_chars": 6000,
        "retrieval_expand_rounds": 3,
        "mirror_to_memory_store": True,
        "mirror_scope": "task",
        "handoff_max_bytes": 32768,
        "debug": False,
        "log_level": "warning",
    }
    for key, want in expected.items():
        got = getattr(cfg, key)
        assert got == want, f"{key}: expected {want!r}, got {got!r}"
    assert tuple(cfg.backoff_ms) == (50, 150, 450)


def test_section_overrides_and_disabled_is_false():
    config = _mod("agent.sssm.config")
    cfg = config.load_config(section=_enabled_section(mode="threshold", keep_last_messages=9))
    assert cfg.enabled is True
    assert cfg.mode == "threshold"
    assert cfg.keep_last_messages == 9
    assert config.load_config(section={"enabled": False}).enabled is False


# --------------------------------------------------------------------------- #
# clamps + invalid values
# --------------------------------------------------------------------------- #
def test_numeric_clamps():
    config = _mod("agent.sssm.config")

    high = config.load_config(
        section=_enabled_section(
            threshold_fraction=5.0,
            preflight_fraction=9.0,
            keep_last_messages=10_000,
            state_block_budget_chars=999_999,
            retry_max=99,
            keep_versions=1,
            selective_read_max_inline_bytes=1,
        )
    )
    assert high.threshold_fraction == 0.90
    assert high.preflight_fraction == 0.99
    assert high.keep_last_messages == 40
    assert high.state_block_budget_chars == 12000
    assert high.retry_max == 5
    assert high.keep_versions == 50
    assert high.selective_read_max_inline_bytes == 4096

    low = config.load_config(
        section=_enabled_section(
            threshold_fraction=0.0,
            preflight_fraction=0.0,
            keep_last_messages=0,
            state_block_budget_chars=1,
        )
    )
    assert low.threshold_fraction == 0.30
    assert low.preflight_fraction == 0.50
    assert low.keep_last_messages == 2
    assert low.state_block_budget_chars == 600


def test_unknown_mode_falls_back_to_adaptive():
    config = _mod("agent.sssm.config")
    cfg = config.load_config(section=_enabled_section(mode="turbo"))
    assert cfg.mode == "adaptive"
    warnings = config.validate_section({"mode": "turbo"})
    assert isinstance(warnings, list) and warnings
    assert any("mode" in str(w).lower() for w in warnings)


def test_validate_section_never_raises_on_garbage():
    config = _mod("agent.sssm.config")
    assert config.validate_section(None) == []
    assert isinstance(config.validate_section({}), list)
    assert isinstance(config.validate_section({"threshold_fraction": "abc"}), list)
    assert isinstance(config.validate_section({"keep_last_messages": "many"}), list)
    # numeric-looking strings are coerced, not crashed on
    cfg = config.load_config(section=_enabled_section(keep_last_messages="9"))
    assert cfg.keep_last_messages == 9


def test_unknown_keys_are_tolerated_and_preserved():
    config = _mod("agent.sssm.config")
    assert config.validate_section({"totally_unknown_key": 1}) == []
    cfg = config.load_config(section=_enabled_section(totally_unknown_key="kept"))
    assert cfg.enabled is True
    assert getattr(cfg, "totally_unknown_key", None) is None
    assert dict(getattr(cfg, "raw", {}) or {})["totally_unknown_key"] == "kept"


# --------------------------------------------------------------------------- #
# config.yaml discovery + garbage files
# --------------------------------------------------------------------------- #
def test_reads_memory_sssm_block_from_config_yaml():
    config = _mod("agent.sssm.config")
    with tempfile.TemporaryDirectory() as home:
        Path(home, "config.yaml").write_text(
            "memory:\n"
            "  sssm:\n"
            "    enabled: true\n"
            "    mode: threshold\n"
            "    keep_last_messages: 9\n"
            "model_catalog:\n"
            "  enabled: true\n",
            encoding="utf-8",
        )
        cfg = config.load_config(hermes_home=home, reload=True)
    assert cfg.enabled is True
    assert cfg.mode == "threshold"
    assert cfg.keep_last_messages == 9


def test_garbage_config_file_does_not_raise():
    config = _mod("agent.sssm.config")
    with tempfile.TemporaryDirectory() as home:
        Path(home, "config.yaml").write_text(
            "memory:\n  sssm:\n    enabled: [unclosed\n\t bad-indent: :\n", encoding="utf-8"
        )
        cfg = config.load_config(hermes_home=home, reload=True)
    assert cfg.enabled in (True, False)  # a config object, not an exception


# --------------------------------------------------------------------------- #
# runtime overrides
# --------------------------------------------------------------------------- #
def test_runtime_overrides_beat_section_and_clear():
    config = _mod("agent.sssm.config")
    try:
        config.set_runtime_overrides(mode="full_history")
        cfg = config.load_config(section=_enabled_section(mode="threshold"))
        assert cfg.mode == "full_history"
    finally:
        config.clear_runtime_overrides()
    cfg = config.load_config(section=_enabled_section(mode="threshold"))
    assert cfg.mode == "threshold"


# --------------------------------------------------------------------------- #
# contract v2 keys
# --------------------------------------------------------------------------- #
def test_contract_v2_keys_default_and_parse():
    config = _mod("agent.sssm.config")
    default = config.load_config(section=_enabled_section())
    assert default.commit_granularity == "per_action"
    assert default.project_key_strategy == "git_root"
    assert default.background_mode == "passive"
    assert default.export_redaction is True

    parsed = config.load_config(
        section=_enabled_section(
            commit_granularity="per_turn",
            project_key_strategy="cwd",
            background_mode="active",
            export_redaction=False,
        )
    )
    assert parsed.commit_granularity == "per_turn"
    assert parsed.project_key_strategy == "cwd"
    assert parsed.background_mode == "active"
    assert parsed.export_redaction is False
    # The new keys travel with to_dict(), so the host can render the effective config.
    rendered = parsed.to_dict()
    assert rendered["commit_granularity"] == "per_turn"
    assert rendered["commit_granularity"] in ("per_action", "per_turn")


def test_invalid_contract_v2_values_fall_back_and_warn():
    config = _mod("agent.sssm.config")
    warnings = config.validate_section(
        {
            "enabled": True,
            "commit_granularity": "per_commit",
            "project_key_strategy": "workspace",
            "background_mode": "always",
            "export_redaction": "definitely-maybe",
        }
    )
    joined = " | ".join(warnings)
    for key in ("commit_granularity", "project_key_strategy", "background_mode", "export_redaction"):
        assert key in joined, (key, warnings)

    cfg = config.load_config(
        section=_enabled_section(
            commit_granularity="per_commit",
            project_key_strategy="workspace",
            background_mode="always",
        )
    )
    assert cfg.commit_granularity == "per_action"
    assert cfg.project_key_strategy == "git_root"
    assert cfg.background_mode == "passive"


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
