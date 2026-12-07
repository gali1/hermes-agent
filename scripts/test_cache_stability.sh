#!/usr/bin/env bash
# Pytest-free runner for the cache-stability / free-model changes.
# The tests use stdlib unittest, so this works on any Python 3.11+ checkout
# without installing pytest or the rest of the dev extras.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

python3 tests/agent/test_cache_stability.py
python3 tests/agent/test_cache_stability_hooks.py
python3 tests/hermes_cli/test_status_bar_cache_regime.py
