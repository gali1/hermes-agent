"""Shared fixtures: fake skills + a config file in the (already isolated) HERMES_HOME."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Dict, Iterable, Optional

import pytest

from agent.adaptive_skills import catalog, config


def write_config(adaptive: Optional[Dict] = None) -> Path:
    """Write ``skills.adaptive`` into the sandbox HERMES_HOME/config.yaml."""
    from hermes_constants import get_hermes_home
    import hermes_yaml as yaml

    home = Path(get_hermes_home())
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.yaml"
    payload = {"skills": {"adaptive": adaptive or {}}}
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    config.reload_config()
    return path


def write_skill(name: str, *, description: str, body: str = "Body.", tags: Iterable[str] = (),
                category: str = "general", related: Iterable[str] = (),
                frontmatter_extra: Optional[Dict] = None) -> Path:
    """A fake installed skill under ``<HERMES_HOME>/skills/<category>/<name>/SKILL.md``."""
    from hermes_constants import get_hermes_home

    skill_dir = Path(get_hermes_home()) / "skills" / category / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    lines = ["---", f"name: {name}", f"description: {description}"]
    if tags:
        lines.append("tags: [" + ", ".join(str(t) for t in tags) + "]")
    if related:
        lines.append("related_skills: [" + ", ".join(str(r) for r in related) + "]")
    for key, value in (frontmatter_extra or {}).items():
        lines.append(f"{key}: {value}")
    lines += ["---", "", textwrap.dedent(body).strip(), ""]
    path = skill_dir / "SKILL.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _clean_adaptive_caches():
    config.reload_config()
    catalog.reset_cache()
    yield
    config.reload_config()
    catalog.reset_cache()


@pytest.fixture
def adaptive_home():
    write_config({"mode": "auto", "shadow_tasks": 0})
    return Path(__import__("hermes_constants").get_hermes_home())
