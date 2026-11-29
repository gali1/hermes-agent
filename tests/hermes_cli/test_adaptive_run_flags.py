"""The ``--adaptive-skills*`` run flags must ACT, CONFIRM and EXIT.

Regression for the reported defect: `hermes --adaptive-skills auto` parsed the flag,
did nothing with it, printed nothing, and fell through into a chat session. A flag that
is advertised in `--help` but never read is worse than no flag — it looks like a
setting change that silently did not happen.

Two layers:
* behavioural — the real CLI is driven as a subprocess and must print a confirmation
  and exit 0 without starting a session;
* static — every advertised flag name must appear in the code that consumes it, so the
  whole class (mirrored elsewhere) cannot come back.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO / "hermes_cli" / "main.py"
PARSER = REPO / "hermes_cli" / "_parser.py"

FLAGS = (
    "adaptive_skills",
    "adaptive_skills_profile",
    "adaptive_skills_debug",
    "adaptive_skills_report",
    "adaptive_skills_no_parallel",
    "adaptive_skills_max_active",
    "adaptive_skills_learning",
    "adaptive_skills_reset_learning",
    "adaptive_skills_show_state",
)


def _run(argv, home):
    env = {**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(REPO)}
    env.pop("HERMES_INTERACTIVE", None)
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", *argv],
                          cwd=str(REPO), capture_output=True, text=True, timeout=120, env=env)


def test_every_advertised_flag_is_consumed():
    """Static guard: a parser flag with no reader is the defect being fixed."""
    source = MAIN.read_text(encoding="utf-8")
    missing = [name for name in FLAGS if name not in source]
    assert not missing, f"parsed but never read in main.py: {missing}"


def test_parser_still_advertises_every_flag():
    source = PARSER.read_text(encoding="utf-8")
    for cli in ("--adaptive-skills", "--adaptive-skills-profile", "--adaptive-skills-debug",
                "--adaptive-skills-report", "--adaptive-skills-no-parallel",
                "--adaptive-skills-max-active", "--adaptive-skills-learning",
                "--adaptive-skills-reset-learning", "--adaptive-skills-show-state"):
        assert cli in source, cli


def test_mode_flag_persists_confirms_and_does_not_launch(tmp_path):
    home = tmp_path
    (home / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    proc = _run(["--adaptive-skills", "semi"], home)
    assert proc.returncode == 0, proc.stderr[-800:]
    out = proc.stdout + proc.stderr
    assert "skills.adaptive.mode = semi" in out
    assert "Traceback" not in out
    # it must not have started a session: no chat banner, no TUI
    assert "Welcome to Hermes" not in out
    saved = (home / "config.yaml").read_text(encoding="utf-8")
    assert "semi" in saved


def test_mode_flag_reports_the_previous_value(tmp_path):
    (tmp_path / "config.yaml").write_text("skills:\n  adaptive:\n    mode: off\n", encoding="utf-8")
    proc = _run(["--adaptive-skills", "auto"], tmp_path)
    out = proc.stdout + proc.stderr
    assert "skills.adaptive.mode = auto (was off)" in out


def test_show_state_exits_without_a_session(tmp_path):
    (tmp_path / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    proc = _run(["--adaptive-skills-show-state"], tmp_path)
    assert proc.returncode == 0
    out = proc.stdout + proc.stderr
    assert "Adaptive skills" in out
    assert "Welcome to Hermes" not in out


def test_max_active_rejects_nonsense(tmp_path):
    (tmp_path / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    proc = _run(["--adaptive-skills-max-active", "0"], tmp_path)
    assert proc.returncode == 2
    assert "must be >= 1" in (proc.stdout + proc.stderr)


def test_kept_artifacts_flag_is_consumed():
    """The other new inherited flag: it must have a reader too (skipped on branches
    that do not carry the cleanup feature)."""
    if "--keep-skill-artifacts" not in PARSER.read_text(encoding="utf-8"):
        pytest.skip("cleanup feature not present on this branch")
    assert "--keep-skill-artifacts" in PARSER.read_text(encoding="utf-8")
    readers = [p for p in REPO.rglob("*.py") if "keep_skill_artifacts" in p.read_text(encoding="utf-8", errors="ignore")]
    assert readers, "no module reads keep_skill_artifacts"


def test_audit_has_no_silent_mutating_surface():
    """Every `hermes skills|upstream|integrity` mutating action must print something."""
    for module in ("hermes_cli/subcommands/skills_adaptive.py",
                   "hermes_cli/subcommands/skills_cleanup_cli.py",
                   "hermes_cli/subcommands/upstream.py",
                   "hermes_cli/subcommands/integrity.py"):
        path = REPO / module
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        assert re.search(r"\bprint\(", text), f"{module} prints nothing at all"


def test_reset_learning_flag_routes_to_reset_not_status(tmp_path):
    """Regression: the flag dispatch used the wrong Namespace key and printed status."""
    (tmp_path / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    proc = _run(["--adaptive-skills-reset-learning"], tmp_path)
    out = (proc.stdout + proc.stderr).lower()
    assert proc.returncode == 0
    assert "reset" in out or "adaptive database" in out
    assert "shadow window" not in out, "printed status instead of running the reset"


def test_runtime_flags_never_touch_the_config_file(tmp_path):
    """--adaptive-skills-debug/no-parallel/learning are run-scoped, never persisted."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model:\n  default: x\n", encoding="utf-8")
    before = cfg.read_text(encoding="utf-8")
    from agent.adaptive_skills.config import clear_runtime_overrides, load_config, reload_config, set_runtime_overrides
    reload_config()
    set_runtime_overrides(parallel=False, learning=True, debug=True)
    try:
        cfg_obj = load_config()
        assert cfg_obj.parallel is False
        assert cfg_obj.learning is True
        assert cfg.read_text(encoding="utf-8") == before, "a run flag wrote the config"
    finally:
        clear_runtime_overrides()
        reload_config()
