#!/usr/bin/env python3
"""Mechanical capability inventory for Hermes Agent (preservation gate).

Writes ONE sorted JSON file describing every capability the install exposes, so a
superset check can prove that nothing which existed has disappeared:

  1. cli_tree           argparse subcommand paths, option strings and parser aliases
  2. slash_commands     CommandDef name + aliases from hermes_cli/commands.py
  3. config_keys        flattened DEFAULT_CONFIG keys (+ their defaults, as metadata)
  4. tools              tool names + top-level schema parameter names (registry)
  5. toolsets           TOOLSETS names + their tool/include membership (toolsets.py)
  6. skills             skill names + source tier (bundled + live catalog)
  7. plugins            discovered plugin names + every hook name plugins.py dispatches
  8. memory_providers   providers under plugins/memory/ (bundled + user + entry points)
  9. state_db           state.db table + column names, read from a .backup copy
 10. sssm               memory.sssm keys, `hermes sssm` subcommands + the `sssm` tool
 11. pytest_nodes       pytest node ids via --collect-only (opt-in; it is slow)

Design rules (the "preservation contract"):

* Every section is wrapped in try/except: a broken subsystem records its error in the
  JSON (``sections.<name>.error``) and the run still completes. The script never
  raises for a section failure and never starts a server.
* Only the *names* of capabilities are items; descriptions, versions and defaults are
  recorded as metadata so cosmetic edits do not move the gate.
* Items are sorted and deduplicated, so two runs on the same tree produce byte-identical
  JSON apart from the timestamp and per-section durations.
* HERMES_HOME must point at an isolated home (the caller's). When it is unset the
  script creates a throwaway temp home instead of ever reading the live profile.

Usage:
    python scripts/capability_inventory.py --out scripts/capability_inventory_baseline.json
    python scripts/capability_inventory.py --with-pytest      # ~4 min, ~60k node ids
    python scripts/capability_inventory.py --no-pytest        # default: skipped

Exit codes: 0 always (inventory is data, not a verdict); 2 on an unusable interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _err(exc: BaseException) -> str:
    """One-line, bounded error string (the JSON must stay readable)."""
    text = f"{type(exc).__name__}: {exc}"
    line = [ln.strip() for ln in traceback.format_exc().splitlines() if ln.strip()]
    if line:
        text = f"{text} | at {' <- '.join(line[-2:])}" if len(line) >= 2 else f"{text} | {line[-1]}"
    return text[:600]


def _json_scalar(value: Any, limit: int = 160) -> Any:
    """A stable, small representation of a config default."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)
    except Exception:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        text = repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _flatten_defaults(node: Any, prefix: str = "") -> Iterable[Tuple[str, Any]]:
    """Yield ``(dotted_key, default)``. Empty containers stay a leaf so the key survives."""
    if isinstance(node, dict) and node:
        for key, value in node.items():
            yield from _flatten_defaults(value, f"{prefix}{key}.")
        return
    yield prefix.rstrip("."), node


class Section:
    """One inventory section: items + metadata + error, never an exception."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.items: List[str] = []
        self.meta: Dict[str, Any] = {}
        self.error: str | None = None
        self.skipped: str | None = None
        self.started = time.time()

    def add(self, *items: str) -> None:
        self.items.extend(i for i in items if i)

    def finish(self) -> Dict[str, Any]:
        self.items = sorted(set(self.items))
        out: Dict[str, Any] = {
            "count": len(self.items),
            "items": self.items,
            "duration_ms": int((time.time() - self.started) * 1000),
        }
        if self.error:
            out["error"] = self.error
        if self.skipped:
            out["skipped"] = self.skipped
        if self.meta:
            out["meta"] = self.meta
        return out


# --------------------------------------------------------------------------------------
# 1. argparse CLI tree
# --------------------------------------------------------------------------------------


def _walk_parser(parser: argparse.ArgumentParser, path: str, sec: Section) -> None:
    sec.add(f"cmd:{path}")
    for action in getattr(parser, "_actions", ()):
        for option in getattr(action, "option_strings", ()):
            sec.add(f"opt:{path} {option}")
        if isinstance(action, argparse._SubParsersAction):
            name_map = getattr(action, "_name_parser_map", {}) or {}
            for name, sub in sorted(name_map.items()):
                _walk_parser(sub, f"{path} {name}", sec)


def collect_cli_tree(sec: Section, ctx: "Context") -> None:
    """Full tree from the real builder, so plugin/optional subcommands are included."""
    sys.path.insert(0, str(REPO_ROOT))
    from hermes_cli.main import _build_cli_parser  # noqa: PLC0415 — deferred: heavy import

    parser, _subparsers = _build_cli_parser()
    _walk_parser(parser, "hermes", sec)
    sec.meta["root_prog"] = parser.prog

    # Flags consumed before argparse (`--profile`/`-p`) never appear as parser actions.
    try:
        from hermes_cli._parser import PRE_ARGPARSE_INHERITED_FLAGS  # noqa: PLC0415

        for flag, takes_value in PRE_ARGPARSE_INHERITED_FLAGS:
            sec.add(f"pre-argparse-flag:hermes {flag}" + (" <value>" if takes_value else ""))
    except Exception as exc:  # noqa: BLE001  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        sec.meta["pre_argparse_error"] = _err(exc)


# --------------------------------------------------------------------------------------
# 2. slash-command registry
# --------------------------------------------------------------------------------------


def collect_slash_commands(sec: Section, ctx: "Context") -> None:
    from hermes_cli.commands import COMMAND_REGISTRY  # noqa: PLC0415

    for cmd in COMMAND_REGISTRY:
        sec.add(f"command:{cmd.name}")
        for alias in getattr(cmd, "aliases", ()) or ():
            sec.add(f"command-alias:{alias}")
    sec.meta["command_count"] = len(COMMAND_REGISTRY)


# --------------------------------------------------------------------------------------
# 3. config defaults
# --------------------------------------------------------------------------------------


def collect_config_keys(sec: Section, ctx: "Context") -> None:
    from hermes_cli.config_defaults import DEFAULT_CONFIG  # noqa: PLC0415

    defaults: Dict[str, Any] = {}
    for key, value in _flatten_defaults(DEFAULT_CONFIG):
        sec.add(f"config:{key}")
        defaults[key] = _json_scalar(value)
    # `memory.sssm` is documented and read from config.yaml but is NOT in DEFAULT_CONFIG
    # (it is default-off), so it is flattened from its own public defaults block.
    try:
        from agent.sssm.config import DEFAULTS as _SSSM_DEFAULTS  # noqa: PLC0415

        for key in sorted(_SSSM_DEFAULTS):
            sec.add(f"config:memory.sssm.{key}")
            defaults[f"memory.sssm.{key}"] = _json_scalar(_SSSM_DEFAULTS[key])
    except Exception as exc:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        sec.meta["sssm_error"] = _err(exc)
    sec.meta["defaults"] = defaults


# --------------------------------------------------------------------------------------
# 4. tools (registry)
# --------------------------------------------------------------------------------------


def collect_tools(sec: Section, ctx: "Context") -> None:
    import model_tools  # noqa: PLC0415

    modules = model_tools.discover_builtin_tools()
    from tools.registry import registry  # noqa: PLC0415

    names = sorted(registry.get_all_tool_names())
    for name in names:
        sec.add(f"tool:{name}")
        try:
            schema = registry.get_schema(name) or {}
        except Exception:  # a single bad schema must not lose the tool name  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
            schema = {}
        params = ((schema.get("parameters") or {}).get("properties") or {}) if isinstance(schema, dict) else {}
        for param in sorted(params):
            sec.add(f"tool-param:{name}.{param}")
    sec.meta["modules_imported"] = len(modules)


# --------------------------------------------------------------------------------------
# 5. toolsets (static membership)
# --------------------------------------------------------------------------------------


def collect_toolsets(sec: Section, ctx: "Context") -> None:
    import toolsets  # noqa: PLC0415

    for name, spec in sorted(toolsets.TOOLSETS.items()):
        sec.add(f"toolset:{name}")
        if not isinstance(spec, dict):
            continue
        for tool in spec.get("tools", ()) or ():
            sec.add(f"toolset-tool:{name}:{tool}")
        for included in spec.get("includes", ()) or ():
            sec.add(f"toolset-include:{name}:{included}")
    sec.meta["toolset_count"] = len(toolsets.TOOLSETS)


# --------------------------------------------------------------------------------------
# 6. skills (bundled + live catalog, with tier)
# --------------------------------------------------------------------------------------


def _skill_name(skill_md: Path) -> str:
    """Declared ``name:`` from frontmatter, else the skill directory name."""
    try:
        from tools.skills_tool import _parse_frontmatter  # noqa: PLC0415

        text = skill_md.read_text(encoding="utf-8-sig", errors="replace")[:4000]
        frontmatter, _body = _parse_frontmatter(text)
        name = str(frontmatter.get("name") or "").strip()
        if name:
            return name[:120]
    except Exception:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying  # health: allow S110 -- best-effort section; record the error and keep inventorying
        pass
    return skill_md.parent.name


def collect_skills(sec: Section, ctx: "Context") -> None:
    tiers: Dict[str, str] = {}

    # Live catalog first: the active profile's view (project > local > create_dir > external).
    try:
        from tools.skills_tool import _skill_catalog  # noqa: PLC0415

        tier_names = {0: "project", 1: "local", 2: "create_dir", 3: "external"}
        for entry in _skill_catalog(include_hidden=True):
            name = str(entry.get("load_name") or entry.get("name") or "").strip()
            if not name:
                continue
            sec.add(f"skill:{name}")
            tier = entry.get("tier")
            tiers.setdefault(name, tier_names.get(tier, str(tier)) if isinstance(tier, int) else str(tier))
    except Exception as exc:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        sec.meta["catalog_error"] = _err(exc)

    # Bundled sources shipped in the repo (the install copies these into HERMES_HOME/skills).
    try:
        from agent.skill_utils import iter_skill_index_files  # noqa: PLC0415
        from hermes_constants import get_bundled_skills_dir  # noqa: PLC0415

        bundled = Path(get_bundled_skills_dir(REPO_ROOT / "skills"))
        if bundled.is_dir():
            for skill_md in iter_skill_index_files(bundled, "SKILL.md"):
                name = _skill_name(skill_md)
                if not name:
                    continue
                sec.add(f"skill:{name}")
                tiers.setdefault(name, "bundled")
            sec.meta["bundled_dir"] = str(bundled)
    except Exception as exc:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        sec.meta["bundled_error"] = _err(exc)

    sec.meta["tiers"] = dict(sorted(tiers.items()))


# --------------------------------------------------------------------------------------
# 7. plugins + hooks
# --------------------------------------------------------------------------------------


def collect_plugins(sec: Section, ctx: "Context") -> None:
    import hermes_cli.plugins as plugins_mod  # noqa: PLC0415

    for hook in sorted(plugins_mod.VALID_HOOKS):
        sec.add(f"hook:{hook}")

    plugins_mod.discover_plugins(force=True)
    manager = plugins_mod.get_plugin_manager()
    infos = manager.list_plugins()
    for info in infos:
        name = str(info.get("name") or "").strip()
        if name:
            sec.add(f"plugin:{name}")
        key = str(info.get("key") or "").strip()
        if key:
            sec.add(f"plugin-key:{key}")
    for hook in sorted(getattr(manager, "_hooks", {}) or {}):
        sec.add(f"hook:{hook}")
    sec.meta["plugins_seen"] = len(infos)
    sec.meta["valid_hooks"] = len(plugins_mod.VALID_HOOKS)


# --------------------------------------------------------------------------------------
# 8. memory providers
# --------------------------------------------------------------------------------------


def collect_memory_providers(sec: Section, ctx: "Context") -> None:
    from plugins.memory import discover_memory_providers  # noqa: PLC0415

    providers = discover_memory_providers()
    for name, _description, bundled in providers:
        sec.add(f"memory-provider:{name}")
        if bundled:
            sec.add(f"memory-provider-bundled:{name}")


# --------------------------------------------------------------------------------------
# 9. state.db schema (read-only, via a .backup copy)
# --------------------------------------------------------------------------------------


def _schema_from_sqlite(conn: sqlite3.Connection) -> Tuple[List[str], Dict[str, List[str]]]:
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    columns: Dict[str, List[str]] = {}
    for table in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        columns[table] = [row[1] for row in conn.execute(f"PRAGMA table_info({quoted})").fetchall()]
    return tables, columns


def collect_state_db(sec: Section, ctx: "Context") -> None:
    db_path = Path(ctx.hermes_home) / "state.db"
    with tempfile.TemporaryDirectory(prefix="hermes-inv-db-") as tmp:
        copy_path = Path(tmp) / "state.db"
        if db_path.is_file():
            # sqlite3's backup API on a read-only source: the live file is never written.
            uri = "file:" + db_path.as_posix() + "?mode=ro"
            src = sqlite3.connect(uri, uri=True, timeout=5)
            try:
                dst = sqlite3.connect(str(copy_path))
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()
            source = "backup"
        else:
            # No state.db in this home: build the canonical fresh schema in a temp DB.
            from hermes_state_common import SCHEMA_SQL  # noqa: PLC0415

            conn = sqlite3.connect(str(copy_path))
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()
            source = "schema_sql"

        conn = sqlite3.connect(str(copy_path))
        try:
            tables, columns = _schema_from_sqlite(conn)
        finally:
            conn.close()

    for table in tables:
        sec.add(f"table:{table}")
        for column in columns.get(table, ()):
            sec.add(f"column:{table}.{column}")
    sec.meta["source"] = source
    sec.meta["tables"] = len(tables)


# --------------------------------------------------------------------------------------
# 10. pytest node ids (opt-in)
# --------------------------------------------------------------------------------------


def collect_pytest_nodes(sec: Section, ctx: "Context") -> None:
    if not ctx.with_pytest:
        sec.skipped = (
            "not requested (pass --with-pytest); a full collect is ~4 min and yields ~60k node ids"
        )
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HERMES_HOME"] = str(ctx.hermes_home)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=ctx.pytest_timeout,
        encoding="utf-8",
        errors="replace",
    )
    nodes = [line.strip() for line in (proc.stdout or "").splitlines() if "::" in line and not line.startswith("ERROR")]
    sec.add(*[f"pytest:{node}" for node in nodes])
    failures = [line.strip() for line in (proc.stdout or "").splitlines() if line.startswith("ERROR ")]
    sec.meta.update(
        {
            "exit_code": proc.returncode,
            "node_count": len(nodes),
            "collection_errors": len(failures),
            "stderr_tail": (proc.stderr or "").strip().splitlines()[-3:],
        }
    )
    if proc.returncode not in (0, 1) and not nodes:
        sec.error = f"pytest --collect-only exited {proc.returncode} without node ids"


# --------------------------------------------------------------------------------------
# 10. SSSM surface (memory.sssm keys, `hermes sssm` subcommands, the `sssm` tool)
# --------------------------------------------------------------------------------------


def collect_sssm(sec: Section, ctx: "Context") -> None:
    """SSSM's own inventory: it lives outside DEFAULT_CONFIG and the tool registry.

    The keys come from ``agent.sssm.config.DEFAULTS`` (the public defaults block), the
    subcommands from the real ``build_sssm_parser`` (so a deleted subcommand moves the
    gate), and the tool from ``agent.sssm.engine.TOOL_SCHEMA`` (the engine exposes it
    per-agent, so the global tool registry never sees it).
    """
    from agent.sssm.config import DEFAULTS as _SSSM_DEFAULTS  # noqa: PLC0415

    defaults: Dict[str, Any] = {}
    for key in sorted(_SSSM_DEFAULTS):
        sec.add(f"config:memory.sssm.{key}")
        defaults[f"memory.sssm.{key}"] = _json_scalar(_SSSM_DEFAULTS[key])
    sec.meta["defaults"] = defaults

    from hermes_cli.subcommands.sssm import build_sssm_parser  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_sssm_parser(subparsers)
    sssm_parser = subparsers.choices.get("sssm") if hasattr(subparsers, "choices") else None
    if sssm_parser is None:
        sec.error = "build_sssm_parser did not register an `sssm` subparser"
        return
    _walk_parser(sssm_parser, "hermes sssm", sec)

    try:
        from agent.sssm.engine import TOOL_SCHEMA  # noqa: PLC0415

        function = TOOL_SCHEMA.get("function") if isinstance(TOOL_SCHEMA, dict) else None
        name = str((function or {}).get("name") or "").strip()
        if name:
            sec.add(f"tool:{name}")
            params = ((function or {}).get("parameters") or {}).get("properties") or {}
            for param in sorted(params):
                sec.add(f"tool-param:{name}.{param}")
    except Exception as exc:  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
        sec.meta["tool_error"] = _err(exc)


# --------------------------------------------------------------------------------------
# orchestrations
# --------------------------------------------------------------------------------------


class Context:
    def __init__(self, hermes_home: Path, with_pytest: bool, pytest_timeout: int, quiet: bool = False) -> None:
        self.hermes_home = hermes_home
        self.with_pytest = with_pytest
        self.pytest_timeout = pytest_timeout
        self.quiet = quiet


SECTIONS: List[Tuple[str, Any]] = [
    ("cli_tree", collect_cli_tree),
    ("slash_commands", collect_slash_commands),
    ("config_keys", collect_config_keys),
    ("tools", collect_tools),
    ("toolsets", collect_toolsets),
    ("skills", collect_skills),
    ("plugins", collect_plugins),
    ("memory_providers", collect_memory_providers),
    ("state_db", collect_state_db),
    ("sssm", collect_sssm),
    ("pytest_nodes", collect_pytest_nodes),
]


def build_inventory(ctx: Context) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generator": "scripts/capability_inventory.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hermes_home": str(ctx.hermes_home),
        "python": platform.python_version(),
        "platform": sys.platform,
        "sections": {},
    }
    for name, fn in SECTIONS:
        sec = Section(name)
        try:
            fn(sec, ctx)
        except Exception as exc:  # noqa: BLE001 — the whole point: never crash  # health: allow BLE001 -- best-effort section; record the error and keep inventorying
            sec.error = _err(exc)
        out["sections"][name] = sec.finish()
        status = sec.error and "ERROR" or (sec.skipped and "skipped") or f"{len(sec.items)} items"
        if not ctx.quiet:
            print(f"[capability_inventory] {name:<18} {status}", file=sys.stderr)
    out["errors"] = {
        name: body["error"] for name, body in out["sections"].items() if body.get("error")
    }
    out["totals"] = {
        name: body["count"]
        for name, body in out["sections"].items()
        if not body.get("skipped") and not body.get("error")
    }
    return out


def _merge_inventory(previous: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    """Union a fresh run into a previous inventory without ever dropping an item.

    A section that errored or was skipped in this run (a host missing one optional
    dependency) keeps the previous body verbatim; every other section is the union of
    old and new items.  This is what makes a baseline refresh safe on a partial
    install: the gate can only grow.
    """
    merged = dict(current)
    old_sections = previous.get("sections") or {}
    new_sections = dict(current.get("sections") or {})
    carried: List[str] = []
    for name, old_body in old_sections.items():
        if not isinstance(old_body, dict):
            continue
        new_body = new_sections.get(name)
        if not isinstance(new_body, dict) or new_body.get("error") or new_body.get("skipped"):
            new_sections[name] = old_body
            carried.append(name)
            continue
        items = sorted(set(old_body.get("items") or []) | set(new_body.get("items") or []))
        new_body = dict(new_body, items=items, count=len(items))
        new_sections[name] = new_body
    merged["sections"] = new_sections
    merged["errors"] = {
        name: body["error"] for name, body in new_sections.items() if isinstance(body, dict) and body.get("error")
    }
    merged["totals"] = {
        name: body["count"]
        for name, body in new_sections.items()
        if isinstance(body, dict) and not body.get("skipped") and not body.get("error")
    }
    merged["merged_from"] = {
        "previous_generated_at_utc": previous.get("generated_at_utc"),
        "sections_carried_forward": sorted(carried),
    }
    return merged


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the mechanical capability inventory (preservation gate).")
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "scripts" / "capability_inventory_baseline.json"),
        help="JSON file to write (default: scripts/capability_inventory_baseline.json)",
    )
    ap.add_argument(
        "--hermes-home",
        default=os.environ.get("HERMES_HOME", ""),
        help="Isolated HERMES_HOME to inventory (default: $HERMES_HOME, else a throwaway temp home)",
    )
    ap.add_argument(
        "--with-pytest",
        dest="with_pytest",
        action="store_true",
        help="Collect pytest node ids (slow: ~4 min on the full suite)",
    )
    ap.add_argument("--no-pytest", dest="with_pytest", action="store_false", help="Skip pytest collection (default)")
    ap.set_defaults(with_pytest=False)
    ap.add_argument("--pytest-timeout", type=int, default=600, help="Seconds allowed for pytest --collect-only")
    ap.add_argument("--quiet", action="store_true", help="Suppress the per-section progress lines")
    ap.add_argument(
        "--merge",
        action="store_true",
        help="Union into the existing --out file instead of replacing it (keeps sections this host cannot measure)",
    )
    args = ap.parse_args(argv)

    if args.hermes_home:
        home = Path(args.hermes_home).expanduser().resolve()
        home.mkdir(parents=True, exist_ok=True)
    else:
        home = Path(tempfile.mkdtemp(prefix="hermes-inv-home-")).resolve()
        print(f"[capability_inventory] HERMES_HOME unset; using throwaway home {home}", file=sys.stderr)

    # Pin the environment: everything Hermes imports resolves its home from this variable, so a
    # missing --hermes-home must never let the collector read the operator's live profile.
    os.environ["HERMES_HOME"] = str(home)
    sys.path.insert(0, str(REPO_ROOT))
    if not args.quiet:
        print(f"[capability_inventory] repo={REPO_ROOT} home={home}", file=sys.stderr)

    ctx = Context(home, with_pytest=args.with_pytest, pytest_timeout=args.pytest_timeout, quiet=args.quiet)
    data = build_inventory(ctx)

    out_path = Path(args.out).expanduser().resolve()
    if args.merge and out_path.is_file():
        try:
            previous = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[capability_inventory] --merge ignored, previous baseline unreadable: {exc}", file=sys.stderr)
            previous = None
        if isinstance(previous, dict):
            data = _merge_inventory(previous, data)
    _write_json(out_path, data)

    totals = data.get("totals", {})
    print(
        f"[capability_inventory] wrote {out_path} "
        f"({sum(totals.values())} items across {len(totals)} sections; errors: {len(data.get('errors', {}))})"
    )
    for name, body in data["sections"].items():
        if body.get("error"):
            print(f"[capability_inventory] !! {name}: {body['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
