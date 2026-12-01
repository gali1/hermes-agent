"""``hermes upstream`` subcommand parser and handlers (RUSIE, Phase 17.13).

RUSIE (Ragna Upstream Intelligence & Selective Integration Engine) lives in
``agent/upstream``.  This module is only its operator surface: the parser follows
``hermes_cli/subcommands/integrity.py`` (builder here, handler dependency-injected
by ``main``), and every handler imports the package lazily so ``hermes`` starts
without paying for it.

The surface is read-only except for three deliberate exceptions, all local:

* ``integrate`` writes a batch worktree, and only when ``upstream.auto_integrate``
  is true *and* every selected candidate is ``Ready``; otherwise it refuses and
  says why;
* ``defer`` / ``reject`` / ``reopen`` append a candidate state event (nothing is
  ever deleted);
* ``export`` writes the proposed folder layout under the Hermes home.

There is no path from this module to a remote write: no push, no pull request, no
``hermes`` self-update.  ``agent.upstream.sources`` enforces that below this layer
and the tests pin it here.

Output is plain ASCII text by default; ``--json`` emits the same data as a sorted
JSON object.  Values whose key looks like a secret, and text that embeds
``token=...``-style assignments, are redacted before rendering.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from hermes_cli.subcommands._shared import add_json_flag

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_DESCRIPTION = (
    "RUSIE: feature-first, evidence-driven integration of upstream Hermes work. "
    "Scans configured repositories, classifies and ranks candidates, keeps a "
    "backlog ledger, reconstructs feature patch series, and verifies batches in "
    "isolated worktrees. It never writes to a remote and never runs the updater."
)


def build_upstream_parser(subparsers, *, cmd_upstream) -> None:
    """Attach the ``upstream`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "upstream",
        help="RUSIE: scan, triage, and integrate upstream Hermes work",
        description=_DESCRIPTION)
    parser.add_argument(
        "--repo", default=None, metavar="PATH",
        help="Repository root to inspect (default: this Hermes checkout)")
    sub = parser.add_subparsers(dest="upstream_command", metavar="<subcommand>")

    def _common(p: argparse.ArgumentParser, *, json_help: str) -> None:
        # SUPPRESS so `hermes upstream --repo X status` keeps the parent value.
        p.add_argument("--repo", default=argparse.SUPPRESS, metavar="PATH",
                       help="Repository root to inspect (default: this checkout)")
        add_json_flag(p, json_help)

    status_parser = sub.add_parser(
        "status", help="Show configured sources, remotes, ledger, and state counts",
        description="Configured repositories, the git remotes RUSIE can see, each "
                    "source's default branch, the ledger path, and how many candidates "
                    "sit in each state, plus the last scan boundary.")
    _common(status_parser, json_help="Emit machine-readable JSON instead of text")
    status_parser.set_defaults(func=cmd_upstream)

    scan_parser = sub.add_parser(
        "scan", help="Run an incremental read-only scan and print the exact boundary",
        description="Fetch the configured remotes (read-only) and persist what is new "
                    "since the stored cursor. Prints the exact claim the scan is allowed "
                    "to make: repository, branch, from-SHA, to-SHA, cursor, and time.")
    scan_parser.add_argument(
        "--full", action="store_true",
        help="Ignore the stored cursor and scan the whole branch (default: incremental)")
    scan_parser.add_argument(
        "--no-classify", action="store_true",
        help="Skip the follow-up classification pass over Discovered candidates")
    scan_parser.add_argument(
        "--classify-limit", type=int, default=500, metavar="N",
        help="Maximum candidates to classify in this pass (default: 500)")
    _common(scan_parser, json_help="Emit machine-readable JSON instead of text")
    scan_parser.set_defaults(func=cmd_upstream)

    backlog_parser = sub.add_parser(
        "backlog", help="List candidates, one line each: id, state, reason",
        description="The ledger is the backlog: every discovered candidate with its "
                    "current state and the one-line reason recorded for that state.")
    backlog_parser.add_argument(
        "--state", default=None, metavar="STATE",
        help="Only show one state (e.g. Ready, Classified, Blocked, Deferred)")
    _common(backlog_parser, json_help="Emit machine-readable JSON instead of text")
    backlog_parser.set_defaults(func=cmd_upstream)

    show_parser = sub.add_parser(
        "show", help="Show one candidate record",
        description="The stored candidate row: origin, state, classification, ranking, "
                    "files, prerequisites, and ownership. Accepts an exact id or an "
                    "unambiguous prefix.")
    show_parser.add_argument("candidate", metavar="<candidate>",
                             help="Candidate id (or an unambiguous prefix)")
    _common(show_parser, json_help="Emit machine-readable JSON instead of text")
    show_parser.set_defaults(func=cmd_upstream)

    explain_parser = sub.add_parser(
        "explain", help="Explain how a candidate was classified, ranked, or blocked",
        description="The classification reason and rank, every recorded gate decision, "
                    "the evidence attached to the candidate, unmet prerequisites, and "
                    "the state-event history.")
    explain_parser.add_argument("candidate", metavar="<candidate>",
                                help="Candidate id (or an unambiguous prefix)")
    _common(explain_parser, json_help="Emit machine-readable JSON instead of text")
    explain_parser.set_defaults(func=cmd_upstream)

    integrate_parser = sub.add_parser(
        "integrate", help="Integrate Ready candidates into a batch worktree (guarded)",
        description="Refuses unless upstream.auto_integrate is true in config.yaml and "
                    "every selected candidate is Ready. When allowed it builds a local "
                    "batch worktree and runs the batch checks; it never contacts a "
                    "remote.")
    integrate_parser.add_argument("--batch", type=int, default=None, metavar="N",
                                  help="Integrate a specific planned batch number")
    integrate_parser.add_argument("--candidate", default=None, metavar="ID",
                                  help="Integrate exactly one candidate")
    integrate_parser.add_argument("--no-tests", action="store_true",
                                  help="Skip the batch test command (checks still run)")
    _common(integrate_parser, json_help="Emit machine-readable JSON instead of text")
    integrate_parser.set_defaults(func=cmd_upstream)

    verify_parser = sub.add_parser(
        "verify", help="Run the independent verifier for a batch",
        description="Verify an integrated batch from its worktree diff: authorship and "
                    "provenance trailers, zero capability removal, in-scope files, and "
                    "the batch test command. Independent of the integration context.")
    verify_parser.add_argument("batch", type=int, metavar="<batch>",
                               help="Batch number shown by integrate/status")
    verify_parser.add_argument("--test", action="append", default=None, metavar="CMD",
                               help="Test command to run (repeatable; default: detected)")
    _common(verify_parser, json_help="Emit machine-readable JSON instead of text")
    verify_parser.set_defaults(func=cmd_upstream)

    defer_parser = sub.add_parser(
        "defer", help="Defer a candidate with a reason (never deletes)",
        description="Record an architecture/no-go decision: the candidate keeps its "
                    "history and moves to 'Deferred (architecture/breaking)'.")
    defer_parser.add_argument("candidate", metavar="<id>", help="Candidate id")
    defer_parser.add_argument("--reason", required=True, metavar="TEXT",
                              help="Why it is deferred (recorded verbatim)")
    _common(defer_parser, json_help="Emit machine-readable JSON instead of text")
    defer_parser.set_defaults(func=cmd_upstream)

    reject_parser = sub.add_parser(
        "reject", help="Reject a candidate with a reason (never deletes)",
        description="Record a no-go decision. The candidate row and every state event "
                    "stay in the ledger; it simply stops collecting new work.")
    reject_parser.add_argument("candidate", metavar="<id>", help="Candidate id")
    reject_parser.add_argument("--reason", required=True, metavar="TEXT",
                               help="Why it is rejected (recorded verbatim)")
    _common(reject_parser, json_help="Emit machine-readable JSON instead of text")
    reject_parser.set_defaults(func=cmd_upstream)

    reopen_parser = sub.add_parser(
        "reopen", help="Return a deferred or rejected candidate to the pipeline",
        description="Move a candidate back to 'Discovered' so the next scan/classify "
                    "pass re-evaluates it. History is preserved.")
    reopen_parser.add_argument("candidate", metavar="<id>", help="Candidate id")
    reopen_parser.add_argument("--reason", default="reopened by operator",
                               metavar="TEXT", help="Why it is reopened")
    _common(reopen_parser, json_help="Emit machine-readable JSON instead of text")
    reopen_parser.set_defaults(func=cmd_upstream)

    export_parser = sub.add_parser(
        "export", help="Write the proposed folder layout on demand",
        description="Materialise the current proposal as folders of candidate records "
                    "(ready/review/blocked/deferred/rejected/in-progress) plus the "
                    "patch series proposed for ready candidates. Nothing is applied.")
    export_parser.add_argument("--out", default=None, metavar="DIR",
                               help="Target directory (default: <hermes home>/upstream/"
                                    "exports/<UTC timestamp>)")
    _common(export_parser, json_help="Emit machine-readable JSON instead of text")
    export_parser.set_defaults(func=cmd_upstream)

    config_parser = sub.add_parser(
        "config", help="Show the effective upstream.* configuration",
        description="Every upstream.* key with its effective value, marking whether it "
                    "came from config.yaml or from the built-in default.")
    _common(config_parser, json_help="Emit machine-readable JSON instead of text")
    config_parser.set_defaults(func=cmd_upstream)

    parser.set_defaults(func=cmd_upstream)


# ---------------------------------------------------------------------------
# Redaction helpers (same shape as `hermes integrity`)
# ---------------------------------------------------------------------------

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|apikey|authorization|cookie|credential|"
    r"private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_TEXT_RE = re.compile(
    r"(?i)\b(pass(?:word|wd)?|token|secret|api[_-]?key|authorization)(\s*[=:]\s*)(\S+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+\S+")

_REDACTED = "<redacted>"


def _redact(value: Any) -> Any:
    """Recursively replace secret-looking values so output is safe to paste."""
    if isinstance(value, dict):
        return {
            str(key): (_REDACTED if _SECRET_KEY_RE.search(str(key)) else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return _scrub_text(value)
    return value


def _scrub_text(text: str) -> str:
    out = _SECRET_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", text or "")
    return _BEARER_RE.sub(lambda m: f"{m.group(1)} {_REDACTED}", out)


def _emit_json(payload: Any) -> int:
    print(json.dumps(_redact(payload), indent=2, sort_keys=True, default=str))
    return 0


def _clip(value: Any, width: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= width else text[: max(0, width - 1)] + "~"


def _err(message: str) -> None:
    print(_scrub_text(message), file=sys.stderr)


# ---------------------------------------------------------------------------
# Configuration and ledger access
# ---------------------------------------------------------------------------


def _load_config_dict() -> Dict[str, Any]:
    """Load config.yaml defensively; any failure degrades to built-in defaults."""
    try:
        from hermes_cli.config import load_config

        loaded = load_config() or {}
        if isinstance(loaded, dict):
            return loaded
    except Exception:  # health: allow BLE001 -- a broken config must not break `status`
        pass
    return {}


def _config():
    """Return the effective ``upstream.*`` configuration with defaults applied."""
    from agent.upstream.controller import UpstreamConfig

    try:
        return UpstreamConfig.from_mapping(_load_config_dict())
    except Exception:  # health: allow BLE001 -- bad types in config.yaml fall back to defaults
        return UpstreamConfig()


@contextmanager
def _ledger_ctx() -> Iterator[Any]:
    from agent.upstream.ledger import Ledger

    ledger = Ledger()
    try:
        yield ledger
    finally:
        try:
            ledger.close()
        except Exception:  # health: allow BLE001 -- close must never mask the real error
            pass


def _ledger_path() -> Path:
    from agent.upstream.ledger import default_path

    return default_path()


def _repo_root(args) -> Path:
    raw = getattr(args, "repo", None)
    if raw:
        return Path(str(raw)).expanduser()
    try:
        # hermes_cli/subcommands/upstream.py -> repository root
        return Path(__file__).resolve().parents[2]
    except Exception:  # pragma: no cover - defensive  # health: allow BLE001
        return Path.cwd()


def _git(args, *, timeout: float = 20.0):
    from agent.upstream.sources import Git

    return Git(_repo_root(args), timeout=timeout)


# ---------------------------------------------------------------------------
# Candidate lookup / state normalisation
# ---------------------------------------------------------------------------

_STATE_ALIASES = {
    "discovered": "Discovered",
    "classified": "Classified",
    "already-present": "Already present",
    "already_present": "Already present",
    "present": "Already present",
    "ready": "Ready",
    "in-progress": "In progress",
    "in_progress": "In progress",
    "inprogress": "In progress",
    "integrated": "Integrated",
    "verified": "Verified",
    "blocked": "Blocked (dependency)",
    "dependency": "Blocked (dependency)",
    "review": "Needs review",
    "needs-review": "Needs review",
    "needs_review": "Needs review",
    "deferred": "Deferred (architecture/breaking)",
    "rejected": "Rejected",
    "superseded": "Superseded",
    "unverified": "Unverified",
}


def _normalise_state(raw: Optional[str]) -> Optional[str]:
    from agent.upstream.ledger import STATES

    if not raw:
        return None
    text = str(raw).strip()
    for state in STATES:
        if state.lower() == text.lower():
            return state
    return _STATE_ALIASES.get(text.lower().replace(" ", "-")) or _STATE_ALIASES.get(text.lower())


def _resolve_candidate(ledger, token: str) -> Tuple[Optional[Any], str]:
    """Resolve an exact id or an unambiguous prefix/substring."""
    needle = (token or "").strip()
    if not needle:
        return None, "empty candidate id"
    exact = ledger.find_candidate(needle)
    if exact is not None:
        return exact, ""
    lowered = needle.lower()
    matches = [c for c in ledger.list_candidates()
               if c.id.lower().startswith(lowered) or lowered in c.id.lower()]
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        return None, ("ambiguous candidate id: " +
                      ", ".join(c.id for c in matches[:6]) +
                      (" ..." if len(matches) > 6 else ""))
    return None, f"no candidate matching {needle!r}"


def _candidate_dict(cand) -> Dict[str, Any]:
    return {
        "id": cand.id,
        "repo": cand.repo,
        "origin": f"{cand.repo}#{cand.origin_ref}",
        "origin_type": cand.origin_type,
        "origin_ref": cand.origin_ref,
        "title": cand.title,
        "summary": cand.summary,
        "state": cand.state,
        "state_reason": cand.state_reason or "",
        "category": cand.category,
        "eligibility": cand.eligibility,
        "rank": cand.rank,
        "benefit": cand.benefit,
        "risk": cand.risk,
        "security": bool(cand.security),
        "evidence_strength": cand.evidence_strength,
        "feature_id": cand.feature_id,
        "requires": list(cand.requires or ()),
        "files": list(cand.files or ()),
        "lines_changed": cand.lines_changed,
        "owner": cand.owner,
        "lease_until": cand.lease_until,
        "closed": bool(cand.closed),
    }


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _remote_head(git, remote: str) -> str:
    """Default branch of ``remote`` from local refs only (no network)."""
    result = git.run("symbolic-ref", "--quiet", "--short",
                     f"refs/remotes/{remote}/HEAD", check=False)
    if result.returncode == 0 and result.stdout.strip():
        shown = result.stdout.strip()
        return shown.split("/", 1)[1] if "/" in shown else shown
    return ""


def _sources_info(root: Path, cfg) -> Dict[str, Any]:
    from agent.upstream.sources import parse_repo_slug, remotes as list_remotes

    info: Dict[str, Any] = {"repository_root": str(root), "git_repository": False,
                            "remotes": [], "sources": []}
    if not root.is_dir():
        return info
    git = _git_for(root)
    if not git.is_repo():
        return info
    info["git_repository"] = True
    remote_map = list_remotes(git)
    info["remotes"] = sorted(remote_map)

    configured: List[str] = []
    for entry in list(cfg.repositories or ()):
        if entry and entry not in configured:
            configured.append(str(entry))
    if not configured and cfg.remote:
        # No repositories configured: scan the conventional `upstream` remote.
        configured.append(str(cfg.remote))

    for entry in configured:
        record = {"configured": _scrub_text(entry), "remote": "", "repo": "", "url": "",
                  "default_branch": "", "present": False}
        if entry in remote_map:
            record["remote"] = entry
        else:
            for name, url in remote_map.items():
                if parse_repo_slug(url) == entry:
                    record["remote"] = name
                    break
        if record["remote"]:
            url = remote_map.get(record["remote"], "")
            record["url"] = _scrub_text(url)
            record["repo"] = _scrub_text(parse_repo_slug(url) or "")
            record["default_branch"] = _remote_head(git, record["remote"])
            record["present"] = True
        elif "/" in entry:
            record["repo"] = _scrub_text(entry)
            record["url"] = _scrub_text(f"https://github.com/{entry}.git")
        else:
            record["remote"] = entry
        info["sources"].append(record)
    return info


def _git_for(root: Path, *, timeout: float = 20.0):
    from agent.upstream.sources import Git

    return Git(Path(root), timeout=timeout)


def _cmd_status(args) -> int:
    cfg = _config()
    root = _repo_root(args)
    counts: Dict[str, int] = {}
    stats: Dict[str, Any] = {}
    boundary: Optional[Dict[str, Any]] = None
    ledger_error = ""
    try:
        with _ledger_ctx() as ledger:
            counts = ledger.count_by_state()
            stats = ledger.stats()
            raw_boundary = ledger.get_meta("scan_boundary")
            boundary = raw_boundary if isinstance(raw_boundary, dict) else None
    except Exception as exc:  # health: allow BLE001 -- status must still report what it can
        ledger_error = f"{type(exc).__name__}: {exc}"

    source_info = _sources_info(root, cfg)
    payload = {
        "config": cfg.as_dict(),
        "enabled": cfg.enabled,
        "sources": source_info,
        "ledger": {
            "path": str(_ledger_path()),
            "available": not ledger_error,
            "error": ledger_error,
            "counts": counts,
            "stats": stats,
        },
        "last_scan": boundary,
    }
    if getattr(args, "json", False):
        return _emit_json(payload)

    print("Upstream (RUSIE) status")
    print(f"  mode            : {cfg.mode} ({'enabled' if cfg.enabled else 'disabled'})")
    print(f"  auto_integrate  : {'yes' if cfg.auto_integrate else 'no'}")
    print(f"  interval        : {cfg.interval_hours} h")
    print(f"  max agents      : {cfg.max_agents}")
    print(f"  batch limits    : {cfg.batch_max_features} feature(s), "
          f"{cfg.batch_max_lines} line(s)")
    print(f"  repo root       : {root}")
    remotes = source_info.get("remotes") or []
    print(f"  git remotes     : {', '.join(remotes) if remotes else '(none)'}")
    print(f"  ledger          : {_ledger_path()} "
          f"({'available' if not ledger_error else 'unavailable'})")
    if ledger_error:
        print(f"  ledger error    : {_scrub_text(_clip(ledger_error, 120))}")
    if counts:
        print("  candidates      : " + ", ".join(f"{k}={counts[k]}" for k in sorted(counts)))
    else:
        print("  candidates      : (none)")
    features = stats.get("features")
    if features is not None:
        print(f"  feature groups  : {features}")
    for source in source_info.get("sources") or []:
        state = "present" if source.get("present") else "missing"
        branch = source.get("default_branch") or "unknown"
        print(f"  source          : {source.get('configured')} -> "
              f"remote {source.get('remote') or '-'} "
              f"[{source.get('repo') or 'unresolved'}] ({branch}) {state}")
    if boundary:
        print(f"  last scan       : {boundary.get('repository')} "
              f"{boundary.get('branch')} "
              f"{_clip(boundary.get('from_sha'), 12)}..{_clip(boundary.get('to_sha'), 12)} "
              f"at {boundary.get('time')}")
    else:
        print("  last scan       : (none recorded)")
    return 1 if ledger_error else 0


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


def _cmd_scan(args) -> int:
    from agent.upstream.scanner import GhCliTransport, Scanner
    from agent.upstream.sources import gh_available, list_sources

    cfg = _config()
    root = _repo_root(args)
    full = bool(getattr(args, "full", False))
    if not root.is_dir():
        _err(f"repository root does not exist: {root}")
        return 1
    git = _git_for(root)
    if not git.is_repo():
        _err(f"not a git repository: {root}")
        return 1

    configured = [str(r) for r in (cfg.repositories or ()) if r] or [str(cfg.remote)]
    try:
        sources = list_sources(git, configured=configured)
    except Exception as exc:  # health: allow BLE001 -- git failure is reported, not raised
        _err(f"scan failed: {type(exc).__name__}: {exc}")
        return 1
    if not sources:
        _err("scan failed: no configured source resolves to a git remote "
             f"(configured: {', '.join(configured)}); add an 'upstream' remote first")
        return 1

    transport = GhCliTransport(cwd=root) if gh_available() else None
    reports: List[Dict[str, Any]] = []
    failures = 0
    for source in sources:
        try:
            with _ledger_ctx() as ledger:
                scanner = Scanner(ledger, root, source=source, git=git,
                                  transport=transport)
                report = scanner.scan(full=full, include_api=transport is not None)
                reports.append(report.as_dict())
                _print_scan_report(report, transport is not None)
        except Exception as exc:  # health: allow BLE001 -- one source failure must not kill the run
            failures += 1
            print(f"scan failed for {source.repo}@{source.remote}: "
                  f"{type(exc).__name__}: {_scrub_text(_clip(exc, 200))}")

    # Phase 17.5: classify + rank what the scan discovered, so the backlog carries
    # category/eligibility/rank instead of a wall of `Discovered`. Bounded and
    # read-only on the repo; a classification failure never fails the scan.
    classified = 0
    if reports and not getattr(args, "no_classify", False):
        try:
            classified = _classify_pass(int(getattr(args, "classify_limit", 500) or 500))
            print(f"  classified      : {classified} candidate(s) in this pass")
        except Exception as exc:  # health: allow BLE001 -- classification is best-effort
            print(f"  classified      : skipped ({type(exc).__name__}: {_scrub_text(_clip(exc, 120))})")

    if getattr(args, "json", False):
        _emit_json({"reports": reports, "failures": failures, "classified": classified})
    return 0 if reports and not failures else 1


def _classify_pass(limit: int = 500) -> int:
    """Classify Discovered candidates in place (category, eligibility, rank)."""
    from agent.upstream.classify import apply_classification, classify

    done = 0
    with _ledger_ctx() as ledger:
        pending = [c for c in ledger.list_candidates(state="Discovered") if not c.category]
        for cand in pending[:max(0, limit)]:
            classification = classify(
                subjects=[cand.title or ""],
                files=list(cand.files or ()),
                lines=int(cand.lines_changed or 0),
                evidence_strength=float(cand.evidence_strength or 0.0),
            )
            apply_classification(ledger, cand.id, classification, actor="scan")
            done += 1
    return done


def _print_scan_report(report, api_enabled: bool) -> None:
    boundary = report.boundary()
    print(f"Scan {report.repo}@{report.remote}")
    print(f"  boundary        : repository={boundary['repository']} "
          f"branch={boundary['branch']} from={boundary['from_sha'] or '-'} "
          f"to={boundary['to_sha'] or '-'} cursor={boundary['api_cursor'] or '-'} "
          f"at {boundary['time']}")
    print(f"  commits         : {report.commits} ({report.features} feature group(s), "
          f"{report.candidates} candidate(s) in ledger)")
    print(f"  history         : {report.rewrites} rewrite(s), "
          f"{report.deletions} deleted ref(s)")
    api = "enabled" if api_enabled else "unavailable (gh CLI not installed)"
    print(f"  github api      : {api}, {report.api_calls} call(s), "
          f"{report.api_304} not-modified")
    if report.api_skipped:
        print(f"  api note        : {_scrub_text(_clip(report.api_skipped, 140))}")
    if report.backoffs:
        print(f"  backoffs        : {len(report.backoffs)} "
              f"(max {max(report.backoffs):.0f}s)")


# ---------------------------------------------------------------------------
# backlog / show / explain
# ---------------------------------------------------------------------------


def _cmd_backlog(args) -> int:
    from agent.upstream.ledger import STATES

    raw_state = getattr(args, "state", None)
    state = _normalise_state(raw_state) if raw_state else None
    if raw_state and state is None:
        _err(f"unknown state {raw_state!r}; expected one of: {', '.join(STATES)}")
        return 2
    with _ledger_ctx() as ledger:
        rows = ledger.backlog(state)
    if getattr(args, "json", False):
        return _emit_json({"state": state, "candidates": rows})

    scope = f" (state={state})" if state else ""
    print(f"Upstream backlog: {len(rows)} candidate(s){scope}")
    if not rows:
        print("  (none)")
        return 0
    for row in rows:
        rank = row.get("rank")
        rank_text = f"{rank:.2f}" if isinstance(rank, (int, float)) else "-"
        reason = row.get("reason") or row.get("title") or ""
        print(f"  {_clip(row.get('id'), 46):<46}  {_clip(row.get('state'), 30):<30}  "
              f"rank={rank_text:<5}  {_clip(reason, 80)}")
    return 0


def _cmd_show(args) -> int:
    token = str(getattr(args, "candidate", "") or "")
    with _ledger_ctx() as ledger:
        cand, problem = _resolve_candidate(ledger, token)
        if cand is None:
            _err(problem)
            return 2
        record = _candidate_dict(cand)
        events = ledger.candidate_events(cand.id)
        decisions = ledger.decisions(cand.id)
        evidence = ledger.evidence_for(candidate_id=cand.id)
    if getattr(args, "json", False):
        return _emit_json({"candidate": record, "events": events,
                           "decisions": decisions,
                           "evidence": [{k: e.get(k) for k in
                                         ("id", "kind", "source", "title", "trust")}
                                        for e in evidence]})

    print(f"Candidate {cand.id}")
    print(f"  origin          : {cand.repo}#{cand.origin_ref} ({cand.origin_type})")
    print(f"  title           : {_scrub_text(_clip(cand.title, 140))}")
    if cand.summary:
        print(f"  summary         : {_scrub_text(_clip(cand.summary, 200))}")
    print(f"  state           : {cand.state}")
    if cand.state_reason:
        print(f"  state reason    : {_scrub_text(_clip(cand.state_reason, 160))}")
    print(f"  category        : {cand.category or '-'}")
    eligibility = cand.eligibility or "-"
    rank = f"{cand.rank:.4f}" if isinstance(cand.rank, (int, float)) else "-"
    print(f"  eligibility     : {eligibility} (rank {rank})")
    benefit = f"{cand.benefit:.3f}" if isinstance(cand.benefit, (int, float)) else "-"
    risk = f"{cand.risk:.3f}" if isinstance(cand.risk, (int, float)) else "-"
    print(f"  benefit/risk    : {benefit} / {risk}  "
          f"security={'yes' if cand.security else 'no'}")
    print(f"  feature         : {cand.feature_id or '-'}")
    print(f"  files           : {len(cand.files or ())} file(s), "
          f"{cand.lines_changed} line(s) changed")
    print(f"  requires        : {', '.join(cand.requires or ()) or '-'}")
    owner = cand.owner or "-"
    print(f"  owner           : {owner}")
    print(f"  closed upstream : {'yes' if cand.closed else 'no'}")
    print(f"  events          : {len(events)}; gate decisions: {len(decisions)}; "
          f"evidence: {len(evidence)}")
    return 0


def _cmd_explain(args) -> int:
    from agent.upstream.deps import unmet_requires

    token = str(getattr(args, "candidate", "") or "")
    with _ledger_ctx() as ledger:
        cand, problem = _resolve_candidate(ledger, token)
        if cand is None:
            _err(problem)
            return 2
        decisions = ledger.decisions(cand.id)
        events = ledger.candidate_events(cand.id)
        evidence = ledger.evidence_for(candidate_id=cand.id)
        if not evidence and cand.feature_id:
            evidence = ledger.evidence_for(feature_id=cand.feature_id)
        try:
            unmet = unmet_requires(ledger, cand)
        except Exception:  # health: allow BLE001 -- explanation must not fail on a lookup
            unmet = []
        record = _candidate_dict(cand)

    if getattr(args, "json", False):
        return _emit_json({
            "candidate": record, "decisions": decisions, "events": events,
            "unmet_requires": list(unmet),
            "evidence": [{k: e.get(k) for k in
                          ("id", "kind", "source", "title", "trust", "body_hash")}
                         for e in evidence],
        })

    print(f"Why {cand.id} is {cand.state}")
    print(f"  origin          : {cand.repo}#{cand.origin_ref} ({cand.origin_type})")
    print(f"  classification  : category={cand.category or '-'} "
          f"eligibility={cand.eligibility or '-'} "
          f"rank={cand.rank if cand.rank is not None else '-'}")
    print(f"  state reason    : {_scrub_text(_clip(cand.state_reason, 200))}")
    if decisions:
        print("  gates           :")
        for item in decisions:
            print(f"    - {item.get('gate')}: {item.get('decision')} "
                  f"{_scrub_text(_clip(item.get('reason'), 140))}")
    else:
        print("  gates           : (no decisions recorded yet)")
    if unmet:
        print("  blocked by      : " + ", ".join(unmet) +
              " (prerequisite candidate not Integrated/Verified/Already present)")
    elif cand.requires:
        print("  blocked by      : none (all prerequisites satisfied)")
    evidence_note = "untrusted upstream text" if evidence else "none attached"
    print(f"  evidence        : {len(evidence)} item(s), {evidence_note}")
    for item in evidence[:5]:
        print(f"    - {item.get('kind')} {item.get('source') or '-'} "
              f"{_scrub_text(_clip(item.get('title'), 90))}")
    if events:
        print("  history         :")
        for event in events:
            print(f"    - {str(event.get('ts'))[:19]} "
                  f"{event.get('from_state') or '-'} -> {event.get('to_state')} "
                  f"({_scrub_text(_clip(event.get('reason'), 100))})")
    return 0


# ---------------------------------------------------------------------------
# integrate
# ---------------------------------------------------------------------------


def _integrate_refusal(cfg, reasons: Sequence[str]) -> int:
    print("refusing to integrate: " + "; ".join(reasons))
    if not cfg.auto_integrate:
        print("  upstream.auto_integrate is false in config.yaml; integration is "
              "operator-gated. Set upstream.auto_integrate: true to allow a batch.")
    print("  the ledger is unchanged; use `hermes upstream backlog --state Ready`")
    return 1


def _cmd_integrate(args) -> int:
    from agent.upstream.integrate import Integrator
    from agent.upstream.ledger import STATE_READY

    cfg = _config()
    batch = getattr(args, "batch", None)
    candidate_id = getattr(args, "candidate", None)
    if batch is not None and candidate_id:
        _err("pass either --batch or --candidate, not both")
        return 2

    with _ledger_ctx() as ledger:
        ids: List[str] = []
        number: Optional[int] = batch
        reasons: List[str] = []

        if candidate_id:
            cand, problem = _resolve_candidate(ledger, candidate_id)
            if cand is None:
                _err(problem)
                return 2
            if cand.state != STATE_READY:
                reasons.append(f"candidate {cand.id} is {cand.state!r}; integrate "
                               f"requires Ready")
            ids = [cand.id]
        elif batch is not None:
            record = ledger.get_batch(batch)
            if record is None:
                _err(f"unknown batch {batch}")
                return 2
            ids = [str(item.get("candidate_id")) for item in (record.get("items") or [])]
            if not ids:
                ids = [str(feature) for feature in (record.get("features") or [])]
            if not ids:
                reasons.append(f"batch {batch} has no recorded candidates")
            for cid in ids:
                cand = ledger.find_candidate(cid)
                if cand is None:
                    reasons.append(f"batch {batch} references unknown candidate {cid}")
                elif cand.state != STATE_READY:
                    reasons.append(f"candidate {cid} is {cand.state!r}; integrate "
                                   f"requires Ready")
        else:
            ready = ledger.list_candidates(state=STATE_READY)
            ids = [cand.id for cand in ready]
            if not ids:
                reasons.append("no Ready candidates in the ledger")

        if not cfg.auto_integrate:
            reasons.insert(0, "upstream.auto_integrate is false (operator gate is closed)")
        if reasons:
            return _integrate_refusal(cfg, reasons)

        try:
            integrator = Integrator(ledger, _repo_root(args),
                                    max_features=cfg.batch_max_features,
                                    max_lines=cfg.batch_max_lines)
            report = integrator.integrate_batch(
                number=number, candidate_ids=ids,
                run_tests=not bool(getattr(args, "no_tests", False)))
        except Exception as exc:  # health: allow BLE001 -- report, do not traceback
            _err(f"integration failed: {type(exc).__name__}: "
                 f"{_scrub_text(_clip(exc, 240))}")
            return 1

        payload = report.as_dict()

    if getattr(args, "json", False):
        return _emit_json(payload)

    print(f"Batch {payload['number']} on {payload['branch']} [{payload['state']}]")
    if payload.get("worktree"):
        print(f"  worktree        : {payload['worktree']}")
    for label in ("integrated", "needs_review", "blocked", "superseded", "skipped"):
        values = payload.get(label) or []
        if values:
            print(f"  {label:<15} : {', '.join(values)}")
    print(f"  files           : {len(payload.get('files') or [])} file(s), "
          f"{payload.get('lines_changed', 0)} line(s)")
    if payload.get("removals"):
        print(f"  removals        : {', '.join(payload['removals'])} (must be empty)")
    tests = payload.get("tests") or {}
    if tests:
        verdict = "passed" if tests.get("passed") else (
            "not run" if not tests.get("ran") else "failed")
        print(f"  tests           : {verdict} "
              f"{_scrub_text(_clip(tests.get('reason') or '', 120))}")
    print("  nothing was sent to a remote")
    return 0 if payload.get("state") in ("integrated", "verified") else 1


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def _cmd_verify(args) -> int:
    from agent.upstream.sources import batch_worktree
    from agent.upstream.verify import verify_batch

    number = int(getattr(args, "batch", 0) or 0)
    with _ledger_ctx() as ledger:
        record = ledger.get_batch(number)
        if record is None:
            _err(f"unknown batch {number}")
            return 2
        worktree = Path(record.get("worktree") or batch_worktree(_repo_root(args), number))
        if not worktree.is_dir():
            _err(f"batch {number} worktree is missing: {worktree}")
            print("  integrate the batch first; verification reads its worktree diff")
            return 1
        commands = [str(cmd).split() for cmd in (getattr(args, "test", None) or [])]
        try:
            result = verify_batch(ledger, number, worktree=worktree,
                                  base_ref=record.get("base_ref") or "HEAD",
                                  test_commands=commands or None)
        except Exception as exc:  # health: allow BLE001 -- report, do not traceback
            _err(f"verification failed to run: {type(exc).__name__}: "
                 f"{_scrub_text(_clip(exc, 240))}")
            return 1
        payload = result.as_dict()

    if getattr(args, "json", False):
        _emit_json({"batch": number, "worktree": str(worktree), **payload})
        return 0 if result.verified else 1

    print(f"Verification of batch {number}: {payload['state']}")
    print(f"  worktree        : {worktree}")
    if payload.get("diffstat"):
        print(f"  diffstat        : {payload['diffstat']}")
    for check in payload.get("checks") or []:
        print(f"  {check.get('status'):<8} {check.get('name')}: "
              f"{_scrub_text(_clip(check.get('detail'), 140))}")
    for reason in payload.get("reasons") or []:
        print(f"  reason          : {_scrub_text(_clip(reason, 160))}")
    return 0 if result.verified else 1


# ---------------------------------------------------------------------------
# defer / reject / reopen
# ---------------------------------------------------------------------------


def _transition(args, target_state: str, *, actor: str) -> int:
    token = str(getattr(args, "candidate", "") or "")
    reason = str(getattr(args, "reason", "") or "").strip()
    with _ledger_ctx() as ledger:
        cand, problem = _resolve_candidate(ledger, token)
        if cand is None:
            _err(problem)
            return 2
        previous = cand.state
        if previous == target_state and target_state != "Discovered":
            print(f"candidate {cand.id} is already {previous}; no change")
            return 0
        try:
            updated = ledger.set_state(cand.id, target_state,
                                       reason=reason or "state changed by operator",
                                       actor=actor)
        except Exception as exc:  # health: allow BLE001 -- report, do not traceback
            _err(f"state change failed: {type(exc).__name__}: "
                 f"{_scrub_text(_clip(exc, 200))}")
            return 1
    if getattr(args, "json", False):
        return _emit_json({"candidate": _candidate_dict(updated),
                           "from_state": previous, "to_state": target_state})
    print(f"candidate {cand.id}: {previous} -> {target_state}")
    if reason:
        print(f"  reason          : {_scrub_text(_clip(reason, 160))}")
    print("  history preserved; nothing was deleted")
    return 0


def _cmd_defer(args) -> int:
    from agent.upstream.ledger import STATE_DEFERRED

    return _transition(args, STATE_DEFERRED, actor="operator")


def _cmd_reject(args) -> int:
    from agent.upstream.ledger import STATE_REJECTED

    return _transition(args, STATE_REJECTED, actor="operator")


def _cmd_reopen(args) -> int:
    from agent.upstream.ledger import STATE_DISCOVERED

    return _transition(args, STATE_DISCOVERED, actor="operator")


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

_EXPORT_BUCKETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("ready", ("Ready",)),
    ("review", ("Needs review",)),
    ("blocked", ("Blocked (dependency)",)),
    ("deferred", ("Deferred (architecture/breaking)",)),
    ("rejected", ("Rejected",)),
    ("in-progress", ("In progress",)),
    ("integrated", ("Integrated", "Verified")),
)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")
    return cleaned[:80] or "candidate"


def _export_readme(stamp: str, ledger_path: Path, counts: Dict[str, Any]) -> str:
    lines = [
        "RUSIE proposal export",
        "",
        f"generated_at: {stamp}",
        f"ledger: {ledger_path}",
        "",
        "Folders:",
    ]
    for folder, _states in _EXPORT_BUCKETS:
        lines.append(f"  {folder}/  candidate records whose state falls in this bucket")
    lines += [
        "  patches/  proposed patch series per ready candidate (NNNN-<sha>.patch)",
        "  index.json  machine-readable inventory of everything written here",
        "",
        "Each candidate file is the ledger record plus its state events and gate",
        "decisions. Patch files are git format-patch output in apply order.",
        "Nothing in this export has been applied, committed, or sent to a remote.",
        "",
        "Counts: " + ", ".join(f"{k}={counts[k]}" for k in sorted(counts)),
        "",
    ]
    return "\n".join(lines)


def _cmd_export(args) -> int:
    from hermes_constants import get_hermes_home

    from agent.upstream.ledger import default_path
    from agent.upstream.reconstruct import build_series, materialize
    from agent.upstream.sources import Git

    root = _repo_root(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = getattr(args, "out", None)
    base = Path(str(out)).expanduser() if out else (
        Path(get_hermes_home()) / "upstream" / "exports" / stamp)
    base.mkdir(parents=True, exist_ok=True)

    state_to_folder = {}
    for folder, states in _EXPORT_BUCKETS:
        state_to_folder.update({state: folder for state in states})

    git = None
    git_error = ""
    try:
        candidate_git = Git(root, timeout=60.0)
        if candidate_git.is_repo():
            git = candidate_git
    except Exception as exc:  # health: allow BLE001 -- export still writes records
        git_error = f"{type(exc).__name__}: {exc}"

    index: Dict[str, Any] = {
        "generated_at": stamp, "ledger": str(default_path()),
        "repository_root": str(root), "layout": {f: list(s) for f, s in _EXPORT_BUCKETS},
        "candidates": [], "patches": [], "notes": [],
        "counts": {},
    }
    if git_error:
        index["notes"].append(f"git unavailable for patch export: {git_error}")

    written = 0
    counts: Dict[str, int] = {}
    with _ledger_ctx() as ledger:
        for folder, _states in _EXPORT_BUCKETS:
            (base / folder).mkdir(parents=True, exist_ok=True)
        for cand in ledger.list_candidates():
            folder = state_to_folder.get(cand.state)
            if folder is None:
                folder = "review"
            record = _candidate_dict(cand)
            payload = {"candidate": record,
                       "events": ledger.candidate_events(cand.id),
                       "decisions": ledger.decisions(cand.id)}
            target = base / folder / f"{_safe_name(cand.id)}.json"
            target.write_text(json.dumps(_redact(payload), indent=2, sort_keys=True,
                                         default=str), encoding="utf-8")
            counts[folder] = counts.get(folder, 0) + 1
            index["candidates"].append({"id": cand.id, "state": cand.state,
                                        "folder": folder,
                                        "file": target.relative_to(base).as_posix()})
            written += 1

        (base / "patches").mkdir(parents=True, exist_ok=True)
        for cand in ledger.list_candidates(state="Ready"):
            if git is None or not cand.feature_id:
                continue
            group = ledger.get_feature(cand.feature_id)
            if not group:
                index["notes"].append(f"no feature group for {cand.id}; patch series skipped")
                continue
            members = []
            for member in group.get("members") or []:
                members.append({
                    "sha": member.get("commit_sha") or member.get("sha") or "",
                    "subject": member.get("subject") or "",
                    "role": member.get("role") or "member",
                    "author": member.get("author") or "",
                    "date": member.get("committed_at") or member.get("date") or "",
                    "files": list(member.get("files") or []),
                })
            normalized = {"id": group.get("id"), "repo": group.get("repo"),
                          "members": members}
            try:
                series = build_series(git, normalized, candidate_id=cand.id,
                                      batch_number=0)
                paths = materialize(series, base / "patches" / _safe_name(cand.id))
            except Exception as exc:  # health: allow BLE001 -- one bad series must not stop export
                index["notes"].append(f"patch series for {cand.id} skipped: "
                                      f"{type(exc).__name__}: {exc}")
                continue
            for path in paths:
                index["patches"].append({"candidate_id": cand.id,
                                         "file": path.relative_to(base).as_posix()})

        index["counts"] = counts

    (base / "index.json").write_text(
        json.dumps(_redact(index), indent=2, sort_keys=True, default=str), encoding="utf-8")
    (base / "README.txt").write_text(
        _export_readme(stamp, default_path(), counts), encoding="utf-8")

    if getattr(args, "json", False):
        return _emit_json({"directory": str(base), "written": written,
                           "counts": counts, "patches": len(index["patches"]),
                           "notes": index["notes"]})
    print(f"Exported {written} candidate record(s) to {base}")
    for folder, _states in _EXPORT_BUCKETS:
        print(f"  {folder:<12} : {counts.get(folder, 0)}")
    print(f"  patches      : {len(index['patches'])} file(s)")
    print(f"  index        : {base / 'index.json'}")
    for note in index["notes"]:
        print(f"  note         : {_scrub_text(_clip(note, 140))}")
    print("  nothing was applied, committed, or sent to a remote")
    return 0


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def _cmd_config(args) -> int:
    from hermes_cli.config import get_config_path

    cfg = _config()
    raw = _load_config_dict().get("upstream")
    explicit = set(raw) if isinstance(raw, dict) else set()
    effective = cfg.as_dict()
    try:
        config_path = str(get_config_path())
    except Exception:  # health: allow BLE001 -- path is informational only
        config_path = "(unknown)"

    if getattr(args, "json", False):
        return _emit_json({
            "source": {"path": config_path, "explicit_keys": sorted(explicit)},
            "upstream": effective,
        })

    print(f"Upstream config: {config_path}")
    for key in sorted(effective):
        value = effective[key]
        origin = "set" if key in explicit else "default"
        print(f"  {key:<20}: {json.dumps(value, default=str)}  [{origin}]")
    return 0


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def run_upstream_command(args) -> int:
    """Run ``hermes upstream <subcommand>``; returns a process exit code."""
    sub = getattr(args, "upstream_command", None)
    handlers = {
        "status": _cmd_status,
        "scan": _cmd_scan,
        "backlog": _cmd_backlog,
        "show": _cmd_show,
        "explain": _cmd_explain,
        "integrate": _cmd_integrate,
        "verify": _cmd_verify,
        "defer": _cmd_defer,
        "reject": _cmd_reject,
        "reopen": _cmd_reopen,
        "export": _cmd_export,
        "config": _cmd_config,
    }
    if sub is None:
        sub = "status"  # bare `hermes upstream` behaves like `status`
    handler = handlers.get(str(sub))
    if handler is None:
        print(f"unknown upstream subcommand: {sub}", file=sys.stderr)
        return 2
    try:
        return int(handler(args) or 0)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except SystemExit:
        raise
    except Exception as exc:  # health: allow BLE001 -- CLI must exit 1, not traceback
        print(f"upstream {sub} failed: {type(exc).__name__}: "
              f"{_scrub_text(_clip(exc, 240))}", file=sys.stderr)
        return 1


__all__ = ["build_upstream_parser", "run_upstream_command"]
