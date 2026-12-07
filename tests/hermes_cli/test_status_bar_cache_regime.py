"""Regime-aware cache label tests for the status bar.

The label pairs the windowed cache-hit percentage with the session-lifetime ratio so a
cold window right after a model switch/compression is not mistaken for a bad session.

Stdlib ``unittest`` so it runs without pytest:
    PYTHONPATH=. python3 tests/hermes_cli/test_status_bar_cache_regime.py
"""

import unittest

from hermes_cli.cli_status_bar_mixin import _build_cache_label


class BuildCacheLabelTests(unittest.TestCase):
    def test_regimes(self):
        self.assertEqual(
            _build_cache_label(20.5, 97.0, "cold_window", 2),
            "20.5% (cold, 2t) · 97% session",
        )
        self.assertEqual(
            _build_cache_label(0, 97.0, "cache_off", 0),
            "cache off · 97% session",
        )
        self.assertEqual(_build_cache_label(97.4, 97.4, "warm", 10), "97.4%")
        self.assertEqual(_build_cache_label(None, None, "no_data", 0), "")


if __name__ == "__main__":
    unittest.main()
