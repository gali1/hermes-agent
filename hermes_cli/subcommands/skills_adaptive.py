"""``hermes skills adaptive`` subcommand parser and handlers (Phase 16.11).

The adaptive skill controller (``agent/adaptive_skills``) decides which installed
skills are worth their tokens on a turn, and learns only from measured outcomes.
This module is its operator surface: inspect what it knows, find out why a skill
was or was not *considered*, correct it by hand (pin / boost / exclude / include),
reset what it learned, export the state, and set the mode.

The parser follows ``hermes_cli/subcommands/integrity.py``: builder here, handler
dependency-injected by ``main`` (or by ``hermes_cli/subcommands/skills.py``, which
owns the parent ``skills`` subparsers), handlers import ``agent.adaptive_skills``
lazily inside each command.

Rules this surface obeys:

* **``mode: off`` writes nothing.**  No store is opened and ``.adaptive.db`` is
  never created; commands that would record an override report "not recorded"
  instead.  Reads are allowed only against a database that already exists.
* **Mode changes go through the config API.**  ``mode <m>`` round-trips
  ``config.yaml`` with the comment-preserving writer in ``hermes_cli.config``;
  the file is never hand-edited or hand-parsed here.
* **Learned history is not permission.**  Nothing here grants tools, approvals or
  scope, and nothing installs, edits or deletes a skill.
* Output is plain ASCII; ``--json`` emits the same data as a sorted JSON object
  with secret-shaped keys redacted.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from hermes_cli.subcommands._shared import add_json_flag

#: Modes accepted by ``hermes skills adaptive mode`` (16.5).
MODES: Tuple[str, ...] = ("off", "always", "auto", "semi")

OK = 0
FAIL = 1
UNKNOWN = 2

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|apikey|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
# Capacities and costs are numbers, not credentials: do not mask "budget tokens" counts.
_CAPACITY_KEY_RE = re.compile(r"tokens?$|token[_-](?:cost|budget|count)$", re.IGNORECASE)
_SECRET_TEXT_RE = re.compile(
    r"(?i)\b(pass(?:word|wd)?|token|secret|api[_-]?key|authorization)(\s*[=:]\s*)(\S+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+\S+")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_adaptive_commands(container, *, cmd_skills_adaptive: Callable) -> None:
    """Attach every adaptive subcommand to a ``subparsers`` action.

    Shared by the CLI builder (under ``hermes skills``) and the slash/standalone
    builder (where the subcommands sit at the root), so both surfaces cannot drift.
    """
    status_parser = container.add_parser(
        "status", help="Show mode, database, catalog and override state",
        description="Effective mode, whether learning is on, where the adaptive database "
                    "lives (and whether it exists yet), how many skills are installed, "
                    "how many tasks were scored, and which overrides are recorded.")
    add_json_flag(status_parser, "Emit machine-readable JSON instead of text")
    status_parser.set_defaults(func=cmd_skills_adaptive)

    explain_parser = container.add_parser(
        "explain", help="Explain a skill's measured history, or dry-run a turn",
        description="Pass an installed skill name to see everything the controller knows "
                    "about it (history, promotion gate, override) without writing anything. "
                    "A single word that matches no installed skill is an unknown skill "
                    "(exit 2); text with spaces is treated as a turn and scored as a dry "
                    "run: no database write, no injection.")
    explain_parser.add_argument(
        "target", metavar="<turn-or-skill>",
        help="Installed skill name, or a multi-word user turn to score as a dry run")
    explain_parser.add_argument(
        "--top", type=int, default=8, metavar="N",
        help="When scoring a turn, how many decisions to show (default: 8)")
    add_json_flag(explain_parser, "Emit machine-readable JSON instead of text")
    explain_parser.set_defaults(func=cmd_skills_adaptive)

    why_not_parser = container.add_parser(
        "why-not", help="Show why a skill cannot be selected right now",
        description="Every reason the controller has for leaving an installed skill out: "
                    "hard exclusion, user override, untrusted source cap, no measured "
                    "outcomes, failed promotion gate, negative decayed contribution, or a "
                    "token budget it cannot fit.")
    why_not_parser.add_argument("skill", metavar="<skill>", help="Installed skill name")
    add_json_flag(why_not_parser, "Emit machine-readable JSON instead of text")
    why_not_parser.set_defaults(func=cmd_skills_adaptive)

    report_parser = container.add_parser(
        "report", help="Compare measured outcomes against the shadow baseline",
        description="Paired success rate with vs without the skill from the shadow window, "
                    "the one-sided confidence, and a plain statement when the sample is too "
                    "small to conclude anything. Reads only; never writes.")
    add_json_flag(report_parser, "Emit machine-readable JSON instead of text")
    report_parser.set_defaults(func=cmd_skills_adaptive)

    pin_parser = container.add_parser(
        "pin", help="Keep a skill active whenever the controller runs",
        description="Record a pin override: the skill is scored at least Active and is not "
                    "dropped by hysteresis. It still obeys the token budget, the untrusted "
                    "cap and hard exclusions. Requires mode other than off.")
    pin_parser.add_argument("skill", metavar="<skill>", help="Installed skill name")
    add_json_flag(pin_parser, "Emit machine-readable JSON instead of text")
    pin_parser.set_defaults(func=cmd_skills_adaptive)

    boost_parser = container.add_parser(
        "boost", help="Raise a skill's score floor for the next N turns",
        description="Record a boost override: the skill's score is lifted to the Active "
                    "threshold so relevance alone can carry it. The turn count is stored "
                    "with the override; the override stays until `include <skill>` clears it.")
    boost_parser.add_argument("skill", metavar="<skill>", help="Installed skill name")
    boost_parser.add_argument(
        "--turns", type=int, default=3, metavar="N",
        help="Turns to record the boost for (default: 3)")
    add_json_flag(boost_parser, "Emit machine-readable JSON instead of text")
    boost_parser.set_defaults(func=cmd_skills_adaptive)

    exclude_parser = container.add_parser(
        "exclude", help="Never adaptively select a skill (explicit loading still works)",
        description="Record an exclude override. The skill scores Dormant for adaptive "
                    "selection; `skill_view` and explicit loading are unaffected.")
    exclude_parser.add_argument("skill", metavar="<skill>", help="Installed skill name")
    add_json_flag(exclude_parser, "Emit machine-readable JSON instead of text")
    exclude_parser.set_defaults(func=cmd_skills_adaptive)

    include_parser = container.add_parser(
        "include", help="Clear a pin/boost/exclude override",
        description="Remove any override recorded for the skill so the controller scores it "
                    "normally again.")
    include_parser.add_argument("skill", metavar="<skill>", help="Installed skill name")
    add_json_flag(include_parser, "Emit machine-readable JSON instead of text")
    include_parser.set_defaults(func=cmd_skills_adaptive)

    reset_parser = container.add_parser(
        "reset-learning", help="Back up and clear everything the controller learned",
        description="Copy `.adaptive.db` next to itself, then delete activations, outcomes, "
                    "coactivation edges, promotions and metrics. Overrides and mode state "
                    "survive.")
    reset_parser.add_argument(
        "--yes", "-y", action="store_true", help="Skip the confirmation prompt")
    add_json_flag(reset_parser, "Emit machine-readable JSON instead of text")
    reset_parser.set_defaults(func=cmd_skills_adaptive)

    export_parser = container.add_parser(
        "export", help="Export the adaptive state as JSON",
        description="Mode, counts, overrides, promotions and per-skill measured stats as one "
                    "JSON object (stdout, or --out PATH). Contains no conversation text.")
    export_parser.add_argument(
        "--out", default=None, metavar="PATH",
        help="Write the JSON to PATH instead of stdout (use - for stdout)")
    add_json_flag(export_parser, "Emit machine-readable JSON (the export is always JSON)")
    export_parser.set_defaults(func=cmd_skills_adaptive)

    mode_parser = container.add_parser(
        "mode", help="Set skills.adaptive.mode in config.yaml",
        description="Persist the controller mode. off: nothing runs and no database is "
                    "created. always: score every turn, pre-warm promoted/pinned skills. "
                    "auto: score every turn, escalate on turn features only. semi: auto plus "
                    "learning and promotion.")
    mode_parser.add_argument(
        "mode", metavar="<mode>", choices=list(MODES),
        help="off | always | auto | semi")
    add_json_flag(mode_parser, "Emit machine-readable JSON instead of text")
    mode_parser.set_defaults(func=cmd_skills_adaptive)


def build_skills_adaptive_parser(subparsers, *, cmd_skills_adaptive: Callable):
    """Attach ``hermes skills adaptive`` to the ``skills`` subparsers.

    ``subparsers`` is the action created by ``hermes_cli/subcommands/skills.py``
    (``dest="skills_action"``); the returned parser is the ``adaptive`` one.
    """
    adaptive_parser = subparsers.add_parser(
        "adaptive", help="Inspect and control the adaptive skill controller",
        description="Operator surface for the adaptive skill layer (Phase 16): which skills "
                    "the controller considers, why it skipped one, what it measured against "
                    "the shadow baseline, and mode/override control. `off` (the default) runs "
                    "nothing and writes nothing.")
    adaptive_subparsers = adaptive_parser.add_subparsers(
        dest="adaptive_command", metavar="<subcommand>")
    _add_adaptive_commands(adaptive_subparsers, cmd_skills_adaptive=cmd_skills_adaptive)
    # Bare `hermes skills adaptive` behaves like `status`.
    adaptive_parser.set_defaults(func=cmd_skills_adaptive)
    return adaptive_parser


def build_standalone_parser(prog: str = "hermes skills adaptive"):
    """Root parser whose direct subcommands are the adaptive ones (slash surface)."""

    def _noop(_args) -> int:  # pragma: no cover - replaced by run_skills_adaptive_command
        return OK

    import argparse

    root = argparse.ArgumentParser(
        prog=prog, add_help=True,
        description="Inspect and control the adaptive skill controller")
    subparsers = root.add_subparsers(dest="adaptive_command", metavar="<subcommand>")
    _add_adaptive_commands(subparsers, cmd_skills_adaptive=_noop)
    root.set_defaults(func=_noop)  # bare `/skills adaptive` behaves like status
    return root


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _redact(value: Any) -> Any:
    """Recursively replace secret-looking values so output is safe to paste."""
    if isinstance(value, dict):
        return {
            str(key): ("<redacted>" if _is_secret_key(str(key)) else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return _scrub_text(value)
    return value


def _is_secret_key(key: str) -> bool:
    if not _SECRET_KEY_RE.search(key):
        return False
    return not _CAPACITY_KEY_RE.search(key)


def _scrub_text(text: str) -> str:
    out = _SECRET_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text or "")
    return _BEARER_RE.sub(lambda m: f"{m.group(1)} <redacted>", out)


def _emit_json(payload: Any) -> int:
    print(json.dumps(_redact(payload), indent=2, sort_keys=True, default=str))
    return OK


def _clip(value: Any, width: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= width else text[: max(0, width - 1)] + "~"


def _pct(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.0f}%" if whole else "-"


# ---------------------------------------------------------------------------
# Lazy access to the adaptive package
# ---------------------------------------------------------------------------


def _load_cfg():
    from agent.adaptive_skills.config import load_config

    return load_config()


def _config_path() -> Path:
    from hermes_cli.config import get_config_path

    return Path(get_config_path())


def _db_path() -> Path:
    from agent.adaptive_skills.store import default_path

    return Path(default_path())


@contextmanager
def _store(*, create: bool) -> Iterator[Optional[Any]]:
    """Open the adaptive store, or yield ``None``.

    ``create=False`` is the read/off path: a missing file yields ``None`` and is
    never created, so ``mode: off`` cannot leave a ``.adaptive.db`` behind.
    """
    path = _db_path()
    if not create and not path.exists():
        yield None
        return
    from agent.adaptive_skills.store import open_store

    store = open_store(path)
    try:
        yield store
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001 - closing a best-effort cache must not fail a command
                pass


def _catalog() -> List[Any]:
    from agent.adaptive_skills.catalog import load_catalog

    return load_catalog()


def _find_skill(name: str, catalog: Optional[Sequence[Any]] = None) -> Optional[Any]:
    """Exact, then case-insensitive match against installed skill names."""
    token = str(name or "").strip()
    if not token:
        return None
    items = list(catalog) if catalog is not None else _catalog()
    for meta in items:
        if meta.name == token:
            return meta
    lowered = token.lower()
    for meta in items:
        if meta.name.lower() == lowered:
            return meta
    return None


def _suggest(name: str, catalog: Sequence[Any]) -> str:
    names = [meta.name for meta in catalog]
    close = difflib.get_close_matches(str(name or ""), names, n=3, cutoff=0.6)
    return f" (did you mean: {', '.join(close)}?)" if close else ""


def _unknown_skill(name: str, catalog: Sequence[Any], *, json_out: bool) -> int:
    message = f"unknown skill: {name}{_suggest(name, catalog)}"
    if json_out:
        _emit_json({"error": "unknown_skill", "skill": name, "message": message,
                    "installed": len(catalog)})
    else:
        print(message, file=sys.stderr)
        print(f"  {len(catalog)} skill(s) installed; `hermes skills list` shows them",
              file=sys.stderr)
    return UNKNOWN


def _stats(store: Optional[Any], name: str, cfg) -> Any:
    from agent.adaptive_skills.scoring import SkillStats

    if store is None:
        return SkillStats()
    from agent.adaptive_skills.learning import stats_for

    try:
        return stats_for(
            store, name, half_life_days=float(cfg.promotion.get("half_life_days", 14.0)))
    except Exception:  # noqa: BLE001 - a stats read failure must not fail the command
        return SkillStats()


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _cmd_status(args) -> int:
    from agent.adaptive_skills.catalog import is_hard_excluded

    cfg = _load_cfg()
    catalog = _catalog()
    db_path = _db_path()
    present = db_path.exists()
    counts: Dict[str, int] = {}
    overrides: Dict[str, Dict[str, Any]] = {}
    promotions: List[Dict[str, Any]] = []
    with _store(create=False) as store:
        if store is not None:
            try:
                counts = {
                    "activations": store.count("activations"),
                    "outcomes": store.count("outcomes"),
                    "promotions": store.count("promotions"),
                    "tasks": store.task_count(),
                }
                overrides = store.overrides()
                promotions = [
                    {"skill": str(row["skill"] or ""), "action": str(row["action"] or ""),
                     "confidence": round(float(row["confidence"] or 0.0), 3),
                     "reason": _clip(row["reason"], 120)}
                    for row in store.query(
                        "SELECT skill, action, confidence, reason FROM promotions"
                        " ORDER BY created DESC LIMIT 5")
                ]
            except Exception:  # noqa: BLE001 - status must render even on a broken file
                counts = counts or {}

    untrusted = sum(1 for meta in catalog if getattr(meta, "untrusted", False))
    excluded = sum(1 for meta in catalog if is_hard_excluded(meta))
    shadow_window = cfg.shadow_tasks
    scored = int(counts.get("tasks") or 0)
    data = {
        "mode": cfg.mode,
        "enabled": not cfg.is_off(),
        "learning": cfg.learning,
        "config_path": str(_config_path()),
        "database": str(db_path),
        "database_present": present,
        "shadow_tasks": shadow_window,
        "shadow_remaining": max(0, shadow_window - scored),
        "max_active": cfg.max_active,
        "max_injected_tokens": cfg.max_injected_tokens,
        "catalog": {"skills": len(catalog), "untrusted": untrusted,
                    "hard_excluded": excluded},
        "counts": counts,
        "overrides": overrides,
        "recent_promotions": promotions,
    }
    if getattr(args, "json", False):
        return _emit_json(data)

    print("Adaptive skills")
    print(f"  mode           : {cfg.mode} ({'enabled' if not cfg.is_off() else 'disabled'})")
    print(f"  learning       : {'on' if cfg.learning else 'off'}")
    print(f"  config         : {_config_path()}")
    print(f"  database       : {db_path} "
          f"({'present' if present else 'absent (nothing scored yet)'})")
    print(f"  catalog        : {len(catalog)} skill(s), {untrusted} untrusted, "
          f"{excluded} hard-excluded")
    if present:
        print(f"  shadow window  : {shadow_window} task(s); {scored} scored, "
              f"{max(0, shadow_window - scored)} to go")
        print(f"  rows           : activations={counts.get('activations', 0)} "
              f"outcomes={counts.get('outcomes', 0)} "
              f"promotions={counts.get('promotions', 0)}")
        if overrides:
            print("  overrides      : " + ", ".join(
                f"{name}={data['action']}"
                + (f"/{data['turns']}t" if data.get("turns") else "")
                for name, data in sorted(overrides.items())))
        else:
            print("  overrides      : (none)")
        for row in promotions:
            print(f"  last promotion : {row['skill']} {row['action']} "
                  f"({row['confidence']:.2f}) {_clip(row['reason'], 60)}")
    else:
        print("  shadow window  : " + (
            f"{shadow_window} task(s); none scored yet" if shadow_window
            else "off (shadow baseline disabled)"))
        print("  rows           : (no database)")
    if cfg.is_off():
        print("  note           : mode off runs nothing and writes nothing; "
              "`hermes skills adaptive mode auto` enables it")
    return OK


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


def _skill_explain(meta, cfg, store) -> Dict[str, Any]:
    from agent.adaptive_skills.catalog import is_hard_excluded
    from agent.adaptive_skills.learning import evaluate_promotion

    stats = _stats(store, meta.name, cfg)
    override = {}
    promotion: Dict[str, Any] = {}
    if store is not None:
        try:
            override = store.overrides().get(meta.name, {})
        except Exception:  # noqa: BLE001 - optional read
            override = {}
        try:
            promotion = evaluate_promotion(store, meta.name, cfg).as_dict()
        except Exception:  # noqa: BLE001 - optional read
            promotion = {}
    data = {
        "skill": meta.name,
        "category": meta.category,
        "source": meta.source,
        "trust": meta.trust,
        "untrusted": bool(meta.untrusted),
        "hard_excluded": bool(is_hard_excluded(meta)),
        "body_tokens": int(meta.body_tokens or 0),
        "tags": list(meta.tags),
        "stats": stats.as_dict(),
        "override": override,
        "promotion": promotion,
        "enter_active_score": float(cfg.hysteresis.get("enter_active", 60)),
    }
    if store is None:
        data["history"] = "no database"
    return data


def _print_skill_explain(data: Dict[str, Any]) -> None:
    print(f"skill: {data['skill']}")
    print(f"  category        : {data['category']}")
    print(f"  source          : {data['source']} ({data['trust']})")
    print(f"  body tokens     : {data['body_tokens']}")
    if data["tags"]:
        print(f"  tags            : {', '.join(data['tags'])}")
    if data["hard_excluded"]:
        print("  adaptive        : never - hard exclusion (jailbreak/safety-bypass family)")
    stats = data["stats"]
    if data.get("history") == "no database":
        print("  history         : (no adaptive database yet)")
    else:
        print(f"  activations     : {stats.get('activations', 0)} "
              f"({stats.get('injected', 0)} injected)")
        print(f"  outcomes        : {stats.get('with_trials', 0)} with / "
              f"{stats.get('without_trials', 0)} without (baseline)")
        print(f"  contribution    : {stats.get('contribution', 0.0):+.3f} (decayed)")
    if data["override"]:
        print(f"  override        : {data['override'].get('action')}"
              + (f" for {data['override'].get('turns')} turn(s)"
                 if data["override"].get("turns") else ""))
    promotion = data.get("promotion") or {}
    if promotion:
        if promotion.get("eligible"):
            print(f"  promotion       : eligible (confidence {promotion.get('confidence', 0):.2f})")
        else:
            reasons = promotion.get("reasons") or ["not eligible"]
            print("  promotion       : not eligible - " + "; ".join(str(r) for r in reasons))
    print(f"  selection       : needs score >= {data['enter_active_score']:.0f} (Active) "
          f"and ~{data['body_tokens']} tokens of session budget")


def _turn_explain(text: str, top: int, cfg, catalog) -> Dict[str, Any]:
    """Score turn text with no store and no history: a dry run that writes nothing."""
    from agent.adaptive_skills.config import AdaptiveConfig
    from agent.adaptive_skills.controller import Controller
    from agent.adaptive_skills.features import Turn

    if cfg.is_off():
        return {"mode": "off", "disabled": True, "text": text, "decisions": []}
    dry_cfg = AdaptiveConfig(raw={**cfg.raw, "shadow_tasks": 0})
    controller = Controller(dry_cfg, store=None, catalog=catalog)
    plan = controller.evaluate(Turn(text=text, session_id="cli:explain", context="cli"))
    data = plan.to_dict()
    data["text"] = text
    data["dry_run"] = True
    decisions = data.get("decisions") or []
    decisions.sort(key=lambda item: (-float(item.get("score") or 0.0), item.get("skill") or ""))
    data["decisions"] = decisions[: max(1, int(top))]
    return data


def _cmd_explain(args) -> int:
    token = str(getattr(args, "target", "") or "").strip()
    cfg = _load_cfg()
    catalog = _catalog()
    meta = _find_skill(token, catalog)
    json_out = bool(getattr(args, "json", False))

    if meta is not None:
        with _store(create=False) as store:
            data = _skill_explain(meta, cfg, store)
        if json_out:
            return _emit_json({"mode": "skill", "skill": data})
        _print_skill_explain(data)
        return OK

    if not token:
        print("usage: hermes skills adaptive explain <turn-or-skill>", file=sys.stderr)
        return UNKNOWN
    if len(token.split()) == 1:
        # A single word is a skill name, not a turn: fail loudly on a typo instead of
        # silently scoring "continution-until-completion" as turn text.
        return _unknown_skill(token, catalog, json_out=json_out)

    data = _turn_explain(token, getattr(args, "top", 8), cfg, catalog)
    if json_out:
        return _emit_json({"mode": "turn", "plan": data})
    if data.get("disabled"):
        print("adaptive mode is off: nothing is scored")
        print("  run `hermes skills adaptive mode auto` to enable the controller")
        return OK
    features = data.get("features") or {}
    print(f"dry run (no writes): {_clip(token, 70)}")
    print(f"  category        : {data.get('category')}")
    print(f"  complexity      : {features.get('complexity')} "
          f"(steps={features.get('step_markers')}, targets={features.get('targets')})")
    print(f"  budget          : {data.get('budget_tokens')} tokens, "
          f"max {cfg.max_active} active skill(s)")
    decisions = data.get("decisions") or []
    if not decisions:
        print("  decisions       : (none - the catalog is empty)")
        return OK
    print(f"  {'skill':<42} {'score':>6}  {'level':<10} reason")
    for item in decisions:
        reason = item.get("reason") or "below Ready: relevance-only score"
        print(f"  {_clip(item.get('skill'), 42):<42} {float(item.get('score') or 0.0):>6.1f}  "
              f"{str(item.get('level')):<10} {_clip(reason, 60)}")
    print("  (history-free: with no measured outcomes a skill cannot reach Active)")
    return OK


# ---------------------------------------------------------------------------
# why-not
# ---------------------------------------------------------------------------


def _why_not(meta, cfg, store) -> List[str]:
    from agent.adaptive_skills.catalog import is_hard_excluded
    from agent.adaptive_skills.learning import evaluate_demotion, evaluate_promotion

    reasons: List[str] = []

    def add(text: str) -> None:
        clean = " ".join(str(text or "").split())
        if clean and clean.lower() not in {item.lower() for item in reasons}:
            reasons.append(clean)

    if is_hard_excluded(meta):
        add("hard exclusion: jailbreak/safety-bypass family is never adaptively "
            "selected, promoted or pre-warmed (explicit loading still works)")
    override = {}
    if store is not None:
        try:
            override = store.overrides().get(meta.name, {})
        except Exception:  # noqa: BLE001 - optional read
            override = {}
    action = str(override.get("action") or "")
    if action == "exclude":
        add("user excluded it (`hermes skills adaptive include` clears this)")
    if meta.untrusted:
        add(f"untrusted source ({meta.source}): capped at Ready, never auto-injected")
    if store is None:
        add("no adaptive database yet: nothing has been measured for any skill")
        return reasons
    stats = _stats(store, meta.name, cfg)
    if stats.with_trials == 0:
        add("no measured outcomes with this skill: frequency alone never promotes")
    if stats.without_trials == 0:
        add("no baseline (without) observations, so no improvement can be claimed")
    verdict = evaluate_promotion(store, meta.name, cfg)
    for reason in verdict.reasons:
        text = str(reason)
        # The gate repeats the two facts above in its own words; keep one copy.
        if text.startswith(("no outcome observations", "no baseline (without) observations",
                            "no category where")):
            continue
        add(text)
    demotion = evaluate_demotion(store, meta.name, cfg, override=action or None)
    if demotion.demote:
        add(f"demotion: {'; '.join(demotion.reasons)}")
    budget = cfg.max_injected_tokens
    if meta.body_tokens > budget:
        add(f"body ~{meta.body_tokens} tokens exceeds the session budget ({budget})")
    if action in ("pin", "boost"):
        add(f"user override {action} raises its floor, but history and budget still apply")
    return reasons


def _cmd_why_not(args) -> int:
    name = str(getattr(args, "skill", "") or "").strip()
    cfg = _load_cfg()
    catalog = _catalog()
    meta = _find_skill(name, catalog)
    json_out = bool(getattr(args, "json", False))
    if meta is None:
        return _unknown_skill(name, catalog, json_out=json_out)
    with _store(create=False) as store:
        reasons = _why_not(meta, cfg, store)
        stats = _stats(store, meta.name, cfg).as_dict()
    if json_out:
        return _emit_json({"skill": meta.name, "mode": cfg.mode, "reasons": reasons,
                           "stats": stats})
    print(f"{meta.name}: {len(reasons)} reason(s) it is not being injected")
    print(f"  mode            : {cfg.mode}")
    for reason in reasons:
        print(f"  - {_clip(reason, 110)}")
    if not reasons:
        print("  (no blocker found: it is eligible on history, trust and budget)")
    print(f"  enter Active at : {float(cfg.hysteresis.get('enter_active', 60)):.0f}")
    return OK


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _shadow_report(cfg, store) -> Dict[str, Any]:
    from agent.adaptive_skills.learning import one_sided_confidence

    promotion = cfg.promotion
    min_obs = int(promotion.get("min_observations", 10))
    min_sessions = int(promotion.get("min_sessions", 3))
    min_days = int(promotion.get("min_days", 3))
    min_conf = float(promotion.get("min_confidence", 0.80))

    window = cfg.shadow_tasks
    tasks = 0
    rows: List[Any] = []
    shadow_scored = 0
    if store is not None:
        try:
            tasks = store.task_count()
            shadow_scored = int(
                (store.query("SELECT COUNT(*) AS n FROM activations WHERE shadow=1")[0]["n"])
                or 0)
            rows = store.query(
                "SELECT baseline, success, session_hash, task_id, created FROM outcomes"
                " WHERE success IS NOT NULL")
        except Exception:  # noqa: BLE001 - report must render on a damaged file
            rows = []
    with_rows = [r for r in rows if not int(r["baseline"] or 0)]
    without_rows = [r for r in rows if int(r["baseline"] or 0)]
    with_success = sum(1 for r in with_rows if int(r["success"] or 0) == 1)
    without_success = sum(1 for r in without_rows if int(r["success"] or 0) == 1)
    sessions = len({str(r["session_hash"] or "") for r in with_rows
                    if str(r["session_hash"] or "")}) + len(
        {str(r["session_hash"] or "") for r in without_rows if str(r["session_hash"] or "")})
    confidence = one_sided_confidence(
        with_success, len(with_rows), without_success, len(without_rows))
    paired = min(len(with_rows), len(without_rows))
    small = paired < min_obs or len(with_rows) < min_obs or len(without_rows) < min_obs
    return {
        "mode": cfg.mode,
        "shadow_tasks": window,
        "tasks_scored": tasks,
        "shadow_remaining": max(0, window - tasks),
        "shadow_activations": shadow_scored,
        "with_trials": len(with_rows),
        "with_success": with_success,
        "without_trials": len(without_rows),
        "without_success": without_success,
        "with_rate": round(with_success / len(with_rows), 4) if with_rows else None,
        "without_rate": round(without_success / len(without_rows), 4) if without_rows else None,
        "confidence": round(confidence, 4),
        "paired": paired,
        "sessions": sessions,
        "min_observations": min_obs,
        "min_sessions": min_sessions,
        "min_days": min_days,
        "min_confidence": min_conf,
        "sample_too_small": small,
    }


def _cmd_report(args) -> int:
    cfg = _load_cfg()
    with _store(create=False) as store:
        data = _shadow_report(cfg, store)
    json_out = bool(getattr(args, "json", False))
    if json_out:
        return _emit_json(data)

    print("Adaptive skills report (shadow baseline)")
    print(f"  mode             : {data['mode']}")
    if data["shadow_tasks"]:
        print(f"  shadow window    : {data['shadow_tasks']} task(s); "
              f"{data['tasks_scored']} scored, {data['shadow_remaining']} to go")
    else:
        print("  shadow window    : off (shadow_tasks: 0) - injecting from the start")
    print(f"  shadow rows      : {data['shadow_activations']} activation(s) scored, not injected")
    print(f"  observations     : {data['with_trials']} with the skill / "
          f"{data['without_trials']} without (baseline)")
    print(f"  success rate     : with {_pct(data['with_success'], data['with_trials'])} "
          f"({data['with_success']}/{data['with_trials']}) vs without "
          f"{_pct(data['without_success'], data['without_trials'])} "
          f"({data['without_success']}/{data['without_trials']})")
    print(f"  one-sided conf.  : {data['confidence']:.2f} "
          f"(promotion needs {data['min_confidence']:.2f})")
    if data["sample_too_small"]:
        print(f"  sample is too small: {data['paired']} paired observation(s), "
              f"need {data['min_observations']} with at least {data['min_sessions']} "
              f"sessions on {data['min_days']} days. No conclusion yet - do not read "
              "these rates as a win or a loss.")
    else:
        print(f"  sample is large enough to compare ({data['paired']} paired observations); "
              f"promotion also needs {data['min_sessions']} sessions on "
              f"{data['min_days']} days.")
    return OK


# ---------------------------------------------------------------------------
# overrides: pin / boost / exclude / include
# ---------------------------------------------------------------------------


def _override(args, *, action: str) -> int:
    name = str(getattr(args, "skill", "") or "").strip()
    cfg = _load_cfg()
    catalog = _catalog()
    json_out = bool(getattr(args, "json", False))
    meta = _find_skill(name, catalog)
    if meta is None:
        return _unknown_skill(name, catalog, json_out=json_out)

    turns = int(getattr(args, "turns", 0) or 0) if action == "boost" else 0
    if cfg.is_off():
        message = ("adaptive mode is off: overrides are not recorded and no database is "
                   "created. Run `hermes skills adaptive mode auto` first.")
        if json_out:
            return _emit_json({"skill": meta.name, "action": action, "recorded": False,
                               "reason": "mode_off", "message": message})
        print(message)
        return OK

    with _store(create=True) as store:
        if store is None:
            message = "adaptive database unavailable; nothing was recorded"
            if json_out:
                return _emit_json({"skill": meta.name, "action": action,
                                   "recorded": False, "reason": "store_unavailable"})
            print(message, file=sys.stderr)
            return FAIL
        try:
            if action == "include":
                store.clear_override(meta.name)
            else:
                store.set_override(meta.name, action, turns)
            store.drain()
            recorded = store.overrides().get(meta.name) if action != "include" else None
        except Exception as exc:  # noqa: BLE001 - report, never traceback at the CLI
            if json_out:
                return _emit_json({"skill": meta.name, "action": action,
                                   "recorded": False, "reason": "write_failed"})
            print(f"could not record override: {exc}", file=sys.stderr)
            return FAIL

    if json_out:
        return _emit_json({"skill": meta.name, "action": action, "recorded": True,
                           "override": recorded, "turns": turns})
    if action == "include":
        print(f"{meta.name}: override cleared - scored normally from now on")
    elif action == "exclude":
        print(f"{meta.name}: excluded from adaptive selection "
              "(explicit loading still works)")
    elif action == "pin":
        print(f"{meta.name}: pinned - kept Active whenever the controller runs")
    else:
        print(f"{meta.name}: boosted to the Active floor")
        print(f"  note: {turns} turn(s) recorded; the override stays until "
              f"`hermes skills adaptive include {meta.name}`")
    return OK


def _cmd_pin(args) -> int:
    return _override(args, action="pin")


def _cmd_boost(args) -> int:
    return _override(args, action="boost")


def _cmd_exclude(args) -> int:
    return _override(args, action="exclude")


def _cmd_include(args) -> int:
    return _override(args, action="include")


# ---------------------------------------------------------------------------
# reset-learning / export / mode
# ---------------------------------------------------------------------------


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _cmd_reset(args) -> int:
    from agent.adaptive_skills.learning import reset_learning

    json_out = bool(getattr(args, "json", False))
    if not _confirm("Reset everything the controller learned?", bool(getattr(args, "yes", False))):
        print("aborted: pass --yes to reset learned data (a backup is always written first)")
        return FAIL
    with _store(create=False) as store:
        if store is None:
            if json_out:
                return _emit_json({"reset": False, "reason": "no_database"})
            print("no adaptive database yet: nothing to reset")
            return OK
        result = reset_learning(store, backup=True)
    if json_out:
        return _emit_json(result)
    if not result.get("reset"):
        print(f"reset refused: {result.get('reason')}", file=sys.stderr)
        return FAIL
    print(f"learned data cleared (backup: {result.get('backup') or 'none'}); "
          f"kept: {', '.join(result.get('kept') or [])}")
    return OK


def _export_payload(cfg, store, catalog) -> Dict[str, Any]:
    from agent.adaptive_skills.learning import evaluate_promotion

    skills: List[Dict[str, Any]] = []
    overrides: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    promotions: List[Dict[str, Any]] = []
    names: List[str] = []
    if store is not None:
        try:
            overrides = store.overrides()
            counts = {
                "activations": store.count("activations"),
                "outcomes": store.count("outcomes"),
                "promotions": store.count("promotions"),
                "tasks": store.task_count(),
            }
            names = sorted({str(row["skill"]) for row in
                            store.query("SELECT DISTINCT skill FROM outcomes WHERE skill<>''")}
                           | {str(row["skill"]) for row in
                              store.query("SELECT DISTINCT skill FROM activations WHERE skill<>''")}
                           | set(overrides))
            promotions = [
                {"skill": str(row["skill"] or ""), "kind": str(row["kind"] or ""),
                 "action": str(row["action"] or ""),
                 "confidence": round(float(row["confidence"] or 0.0), 4),
                 "reason": _clip(row["reason"], 160)}
                for row in store.query(
                    "SELECT skill, kind, action, confidence, reason FROM promotions"
                    " ORDER BY created DESC LIMIT 200")
            ]
        except Exception:  # noqa: BLE001 - export degrades to what it could read
            pass
    for name in names:
        meta = _find_skill(name, catalog)
        skill: Dict[str, Any] = {"name": name, "stats": _stats(store, name, cfg).as_dict()}
        if meta is not None:
            skill.update({"category": meta.category, "source": meta.source,
                          "trust": meta.trust, "body_tokens": int(meta.body_tokens or 0)})
        if store is not None:
            try:
                skill["promotion"] = evaluate_promotion(store, name, cfg).as_dict()
            except Exception:  # noqa: BLE001 - optional read
                pass
        if name in overrides:
            skill["override"] = overrides[name]
        skills.append(skill)
    return {
        "generated_by": "hermes skills adaptive export",
        "mode": cfg.mode,
        "learning": cfg.learning,
        "config": cfg.raw,
        "counts": counts,
        "catalog": {"installed": len(catalog)},
        "overrides": overrides,
        "promotions": promotions,
        "skills": skills,
    }


def _cmd_export(args) -> int:
    cfg = _load_cfg()
    catalog = _catalog()
    with _store(create=False) as store:
        payload = _export_payload(cfg, store, catalog)
    text = json.dumps(_redact(payload), indent=2, sort_keys=True, default=str)
    out = getattr(args, "out", None)
    if out and str(out) != "-":
        target = Path(str(out)).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"could not write {target}: {exc}", file=sys.stderr)
            return FAIL
        print(f"exported adaptive state to {target}")
        return OK
    print(text)
    return OK


def _persist_mode(mode: str) -> Path:
    """Write ``skills.adaptive.mode`` through the comment-preserving config writer."""
    from hermes_cli.config import get_config_path, read_raw_config, save_config

    raw = read_raw_config() or {}
    skills = raw.get("skills")
    if not isinstance(skills, dict):
        skills = {}
        raw["skills"] = skills
    adaptive = skills.get("adaptive")
    if not isinstance(adaptive, dict):
        adaptive = {}
        skills["adaptive"] = adaptive
    adaptive["mode"] = mode
    save_config(raw)
    from agent.adaptive_skills.config import reload_config

    reload_config()
    return Path(get_config_path())


def _cmd_mode(args) -> int:
    mode = str(getattr(args, "mode", "") or "").strip().lower()
    json_out = bool(getattr(args, "json", False))
    if mode not in MODES:
        message = f"unknown mode: {mode or '(none)'} (choose from {', '.join(MODES)})"
        if json_out:
            _emit_json({"error": "unknown_mode", "mode": mode, "message": message})
        else:
            print(message, file=sys.stderr)
        return UNKNOWN

    previous = _load_cfg().mode
    try:
        path = _persist_mode(mode)
    except Exception as exc:  # noqa: BLE001 - report the failure, keep the exit code honest
        print(f"could not save skills.adaptive.mode: {exc}", file=sys.stderr)
        return FAIL
    # Verify through the runtime's own reader: `off` is the schema default, so the
    # writer is allowed to omit it instead of storing a redundant key.
    from agent.adaptive_skills.config import load_config as load_adaptive_config

    stored = load_adaptive_config().mode
    if stored != mode:
        print(f"warning: config reports mode {stored!r} after writing {mode!r}",
              file=sys.stderr)
        return FAIL

    if json_out:
        return _emit_json({"mode": mode, "previous": previous, "config_path": str(path),
                           "changed": previous != mode})
    suffix = "" if previous == mode else f" (was {previous})"
    print(f"skills.adaptive.mode = {mode}{suffix}")
    print(f"  saved to {path}")
    if mode == "off":
        print("  off: the controller is not constructed and no .adaptive.db is created")
    return OK


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_HANDLERS: Dict[str, Callable[[Any], int]] = {
    "status": _cmd_status,
    "explain": _cmd_explain,
    "why-not": _cmd_why_not,
    "report": _cmd_report,
    "pin": _cmd_pin,
    "boost": _cmd_boost,
    "exclude": _cmd_exclude,
    "include": _cmd_include,
    "reset-learning": _cmd_reset,
    "export": _cmd_export,
    "mode": _cmd_mode,
}


def run_skills_adaptive_command(args) -> int:
    """Run ``hermes skills adaptive <subcommand>``; returns a process exit code."""
    sub = getattr(args, "adaptive_command", None)
    if sub is None:
        sub = "status"  # bare `hermes skills adaptive` behaves like `status`
    handler = _HANDLERS.get(str(sub))
    if handler is None:
        print(f"unknown adaptive subcommand: {sub}", file=sys.stderr)
        return UNKNOWN
    return int(handler(args) or OK)


def slash_adaptive(text: str) -> int:
    """``/skills adaptive ...`` entry point for a chat surface.

    Callers register it as ``_SLASH_ACTIONS["adaptive"]`` in
    ``hermes_cli/skills_hub.py`` with the signature used by
    ``handle_skills_slash``::

        lambda args, console: slash_adaptive(" ".join(args))
    """
    try:
        tokens = str(text or "").split()
    except Exception:  # noqa: BLE001 - never fail a chat surface on a parse error
        tokens = []
    while tokens and tokens[0].lower() in ("/skills", "adaptive"):
        tokens = tokens[1:]  # accept "/skills adaptive ...", "adaptive ..." or bare "..."
    parser = build_standalone_parser()
    try:
        parsed = parser.parse_args(tokens)
    except SystemExit:
        return UNKNOWN
    parsed.func = run_skills_adaptive_command
    return run_skills_adaptive_command(parsed)


__all__ = [
    "MODES",
    "build_skills_adaptive_parser",
    "build_standalone_parser",
    "run_skills_adaptive_command",
    "slash_adaptive",
]
