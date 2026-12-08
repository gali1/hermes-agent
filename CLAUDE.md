# Hermes Agent — Claude Instructions

Router, not a manual. Full detail lives in `AGENTS.md` (root hub + per-area files that auto-load).
Read the nearest `AGENTS.md` before editing in that directory.

## Commands
- Activate dev env: `source ./activate` (PowerShell: `./activate.ps1`)
- All blocking lint/CI checks: `python scripts/check` (or `just check`)
- Tests: `scripts/run_tests.sh [paths]` (never bare `pytest`)
- List dev tasks: `just`
- Rust native build: see `rust/COORDINATION.md`; use PowerShell, not cmd.

## Architecture
- Core entry: `run_agent.py` (facade) → `agent/turn_*.py`; tools in `model_tools.py`,
  `tools/registry.py`, `toolsets.py`; CLI in `cli.py` + `hermes_cli/`.
- Capability lives at the edges (plugins/skills/CLI), not in the core. Core is a narrow waist.
- Prompt caching is sacred: never mutate past context mid-conversation except via compression.
- Paths via `get_hermes_home()` / `display_hermes_home()`; never hardcode `~/.hermes`.
- Find code by topic with `search_files` in `<stem>/` and `<stem>_*.py`, not the facade.

## Quality
- Add behavior-contract tests; prove red on base before green.
- Run `scripts/check` and the targeted tests before claiming done. Never claim unverified results.
- No defensive clutter, no dead flags, no `try/except: pass` around code that cannot fail.
- Keep changes scoped; follow existing patterns and dependencies.

## Constraints
- User state: `~/.hermes/config.yaml` (settings), `.env` (secrets only), `logs/`.
- Preserve paid/free provider and model-routing paths — do not alter billing or tier routing
  without explicit approval.
- Back up any `*.db` (and WAL/SHM) before touching it; never edit a live `sssm.db`.
- This worker: no git writes (no commit/push/reset/stash); read-only `git status/diff` is fine.
- No gateway/service restarts; no pip/cargo installs outside an assigned task.

## Response Style
- Concise technical answers; bullets over paragraphs.
- Report files changed, commands run, results, and blockers.
- Cite paths with line numbers (`file:line`) for code references.
