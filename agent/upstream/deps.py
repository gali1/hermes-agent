"""Dependency closure (spec 17.7).

Before a candidate can be approved we need its complete boundary: imports, callers,
config keys, migrations, package pins, entry points, tests — and whether the
prerequisites exist locally. Following the graph until it closes is what turns
"cherry-pick failed" into "Blocked (dependency), linked to the candidate that
unblocks it".
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .sources import Git

MIGRATION_FILES = ("hermes_state_schema.py", "hermes_state_common.py",
                   "hermes_state_dbfile.py")
PACKAGE_FILES = ("pyproject.toml", "uv.lock", "package.json", "package-lock.json",
                 "setup.py", "requirements.txt")
ENTRYPOINT_FILES = ("toolsets.py", "tools/registry.py", "hermes_cli/commands.py",
                    "hermes_cli/main.py", "pyproject.toml", "setup.py")
CONFIG_FILE = "hermes_cli/config_defaults.py"

_STDLIB_HINT = frozenset({
    "os", "sys", "re", "json", "time", "datetime", "pathlib", "typing", "dataclasses",
    "collections", "itertools", "functools", "hashlib", "subprocess", "threading",
    "sqlite3", "asyncio", "logging", "shutil", "tempfile", "uuid", "math", "random",
    "base64", "csv", "io", "socket", "ssl", "struct", "unittest", "argparse", "ast",
    "contextlib", "traceback", "warnings", "weakref", "copy", "enum", "glob", "queue",
})


@dataclass
class DependencyReport:
    imports: List[str] = field(default_factory=list)
    external_imports: List[str] = field(default_factory=list)
    local_missing_modules: List[str] = field(default_factory=list)
    callers: Dict[str, List[str]] = field(default_factory=dict)
    missing_symbols: List[str] = field(default_factory=list)
    config_keys: List[str] = field(default_factory=list)
    migrations: List[str] = field(default_factory=list)
    packages: List[str] = field(default_factory=list)
    entry_points: List[str] = field(default_factory=list)
    tests: List[str] = field(default_factory=list)
    prerequisites_missing: List[str] = field(default_factory=list)
    blocked_by: List[str] = field(default_factory=list)
    closed: bool = True

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_by)

    @property
    def needs_migration_analysis(self) -> bool:
        return bool(self.migrations)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "imports": list(self.imports), "external_imports": list(self.external_imports),
            "local_missing_modules": list(self.local_missing_modules),
            "callers": {k: list(v) for k, v in self.callers.items()},
            "missing_symbols": list(self.missing_symbols),
            "config_keys": list(self.config_keys), "migrations": list(self.migrations),
            "packages": list(self.packages), "entry_points": list(self.entry_points),
            "tests": list(self.tests),
            "prerequisites_missing": list(self.prerequisites_missing),
            "blocked_by": list(self.blocked_by), "closed": self.closed,
        }


def python_imports(path: Path) -> List[str]:
    """All modules imported by one Python file (``import x`` and ``from y import z``)."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, SyntaxError):
        return []
    mods: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # Relative import: record the module tail only; resolution needs context.
                prefix = "." * node.level
                if node.module:
                    mods.append(prefix + node.module)
                else:
                    mods.extend(prefix + alias.name for alias in node.names)
            elif node.module:
                mods.append(node.module)
    return sorted(set(mods))


def top_level_modules(repo_root: Path) -> Set[str]:
    root = Path(repo_root)
    mods = {p.stem for p in root.glob("*.py")}
    for child in root.iterdir():
        if child.is_dir() and (child / "__init__.py").exists():
            mods.add(child.name)
    for sub in ("agent", "tools", "hermes_cli", "plugins"):
        base = root / sub
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir():
                    mods.add(f"{sub}.{child.name}")
    return mods


def symbol_defined(repo_root: Path, symbol: str, *, limit_files: int = 4000) -> bool:
    pattern = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(symbol)}\b",
                         re.MULTILINE)
    root = Path(repo_root)
    for i, path in enumerate(root.rglob("*.py")):
        if i > limit_files:
            break
        if any(part in (".git", "node_modules", ".venv", "venv", "__pycache__")
               for part in path.parts):
            continue
        try:
            if pattern.search(path.read_text(encoding="utf-8-sig", errors="replace")):
                return True
        except OSError:
            continue
    return False


def find_callers(repo_root: Path, symbol: str, *, exclude: Sequence[str] = (),
                 limit: int = 50) -> List[str]:
    """Grep-equivalent for ``symbol(`` call sites, minus the file that defines it."""
    pattern = re.compile(rf"\b{re.escape(symbol)}\s*\(")
    root = Path(repo_root)
    hits: List[str] = []
    excluded = {str(e).replace("\\", "/") for e in exclude}
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in excluded or any(part in (".git", "node_modules", "__pycache__")
                                  for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line) and not line.lstrip().startswith(("def ", "class ")):
                hits.append(f"{rel}:{lineno}")
                break
        if len(hits) >= limit:
            break
    return hits


def config_keys_added(diff_text: str) -> List[str]:
    """New config keys from a ``hermes_cli/config_defaults.py`` diff."""
    keys: List[str] = []
    for line in (diff_text or "").splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        for match in re.finditer(r'["\']([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)["\']\s*:',
                                 line):
            if match.group(1) not in keys:
                keys.append(match.group(1))
    return keys


def package_names_added(diff_text: str) -> List[str]:
    names: List[str] = []
    for line in (diff_text or "").splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        m = re.match(r'\+\s*"?([A-Za-z0-9][A-Za-z0-9._-]{1,40})"?\s*(?:[=<>!~^]|",|")', line)
        if m:
            name = m.group(1).lower()
            if name not in names and name not in ("name", "version", "python"):
                names.append(name)
    return names


def changed_files(git: Git, base: str, head: str) -> List[str]:
    out = git.run("diff", "--name-only", f"{base}..{head}", check=False)
    return [f for f in out.stdout.splitlines() if f.strip()]


def file_diff(git: Git, base: str, head: str, path: str) -> str:
    return git.run("diff", f"{base}..{head}", "--", path, check=False).stdout


def static_closure(repo_root: Path, files: Sequence[str]) -> DependencyReport:
    """Filesystem-only part of the closure: imports and missing local modules."""
    report = DependencyReport()
    local = top_level_modules(repo_root)
    for rel in files:
        if not str(rel).endswith(".py"):
            continue
        path = Path(repo_root) / rel
        if not path.exists():
            continue
        for mod in python_imports(path):
            if mod not in report.imports:
                report.imports.append(mod)
            root_mod = mod.lstrip(".").split(".")[0]
            if mod.startswith("."):
                continue
            if root_mod in _STDLIB_HINT:
                continue
            if root_mod in local or "." in mod and mod.split(".")[0] in local:
                continue
            if root_mod not in report.external_imports:
                report.external_imports.append(root_mod)
    return report


def analyze(git: Git, *, repo_root: Path, files: Sequence[str], symbols: Sequence[str] = (),
            base_ref: str = "HEAD", head_ref: str = "upstream/main",
            prerequisites: Sequence[str] = (), ledger=None,
            known_present: Optional[Set[str]] = None) -> DependencyReport:
    """Full closure for one feature: imports, callers, config, migrations, packages."""
    report = static_closure(repo_root, files)
    files = [str(f) for f in files]

    for sym in symbols:
        if not symbol_defined(repo_root, sym):
            report.missing_symbols.append(sym)
        report.callers[sym] = find_callers(repo_root, sym, exclude=files)

    if CONFIG_FILE in files:
        report.config_keys = config_keys_added(file_diff(git, base_ref, head_ref, CONFIG_FILE))
    for path in files:
        if any(path.endswith(name) for name in MIGRATION_FILES):
            if path not in report.migrations:
                report.migrations.append(path)
        if path in PACKAGE_FILES:
            diff = file_diff(git, base_ref, head_ref, path)
            names = package_names_added(diff)
            report.packages.extend(n for n in names if n not in report.packages)
        if path in ENTRYPOINT_FILES and path not in report.entry_points:
            report.entry_points.append(path)
        if path.startswith("tests/") or "/tests/" in path:
            report.tests.append(path)

    present = known_present if known_present is not None else set()
    for ref in prerequisites:
        if ref in present or prerequisite_present(ledger, git, ref):
            continue
        report.prerequisites_missing.append(ref)
    report.blocked_by = list(report.prerequisites_missing)
    report.closed = not report.blocked_by and not report.missing_symbols
    return report


def prerequisite_present(ledger, git: Optional[Git], ref: str) -> bool:
    """A prerequisite is present if its candidate is integrated or its commit is in HEAD."""
    if ledger is not None:
        cand = ledger.find_candidate(ref)
        if cand is not None:
            return cand.state in ("Integrated", "Verified", "Already present")
    if git is not None and git.rev(ref) and git.run(
            "merge-base", "--is-ancestor", ref, "HEAD", check=False).returncode == 0:
        return True
    return False


def apply_to_candidate(ledger, candidate_id: str, report: DependencyReport,
                       *, actor: str = "deps") -> str:
    """Persist the boundary and move the candidate to Ready or Blocked (dependency)."""
    from .ledger import STATE_BLOCKED, STATE_READY

    state = STATE_BLOCKED if report.blocked else STATE_READY
    reason = ("missing prerequisite: " + ", ".join(report.blocked_by) if report.blocked
              else "dependency closure complete")
    ledger.set_state(candidate_id, state, reason=reason, actor=actor)
    ledger.record_decision(candidate_id, "dependency",
                           "fail" if report.blocked else "pass", reason=reason,
                           payload=report.as_dict())
    return state


def recheck_blocked(ledger, git: Optional[Git] = None) -> List[str]:
    """Re-evaluate Blocked candidates; returns the ids that became Ready."""
    from .ledger import STATE_BLOCKED, STATE_READY

    promoted: List[str] = []
    for cand in ledger.list_candidates(state=STATE_BLOCKED):
        if not cand.requires:
            continue
        if all(prerequisite_present(ledger, git, ref) for ref in cand.requires):
            ledger.set_state(cand.id, STATE_READY,
                             reason="prerequisites now integrated", actor="deps")
            ledger.record_decision(cand.id, "dependency", "pass",
                                   reason="unblocked: " + ", ".join(cand.requires))
            promoted.append(cand.id)
    return promoted


def unmet_requires(ledger, candidate) -> List[str]:
    return [ref for ref in candidate.requires if not prerequisite_present(ledger, None, ref)]
