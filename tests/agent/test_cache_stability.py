"""Contract tests for the cache-stability guard (agent/cache_stability/).

These are fast, self-contained tests driven by a ``SimpleNamespace`` fake agent.
They pin the public contracts of metrics, fingerprint, affinity, guard and config
without touching any production source.

Stdlib ``unittest`` so they run without pytest:
    PYTHONPATH=. python3 tests/agent/test_cache_stability.py
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent.cache_stability import affinity, config, fingerprint, guard, metrics


def _agent(**overrides):
    base = dict(
        provider="opencode-zen",
        model="deepseek-v4.1-flash",
        api_mode="chat_completions",
        session_id="s1",
        tools=[],
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class MetricsTests(unittest.TestCase):
    def test_cold_window_after_reset(self):
        metric = metrics.compute(
            delta_prompt=1000,
            delta_read=205,
            lifetime_prompt=100000,
            lifetime_read=97000,
            baseline_reset="model_switch",
            turns_since_reset=2,
        )
        self.assertEqual(metric.regime, "cold_window")
        self.assertAlmostEqual(metric.pct, 20.5, places=6)
        self.assertIn("(cold, 2t)", metric.label)
        self.assertIn("97% session", metric.label)

    def test_cache_off_when_no_reads(self):
        metric = metrics.compute(
            delta_prompt=1000,
            delta_read=0,
            lifetime_prompt=1000,
            lifetime_read=500,
        )
        self.assertEqual(metric.regime, "cache_off")

    def test_warm_when_reads_high(self):
        metric = metrics.compute(
            delta_prompt=1000,
            delta_read=970,
            lifetime_prompt=1000,
            lifetime_read=970,
        )
        self.assertEqual(metric.regime, "warm")

    def test_no_data_when_nothing_observed(self):
        metric = metrics.compute(
            delta_prompt=0,
            delta_read=0,
            lifetime_prompt=0,
            lifetime_read=0,
        )
        self.assertEqual(metric.regime, "no_data")
        self.assertEqual(metric.label, "")


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.agent = _agent()

    def test_stable_for_unchanged_agent(self):
        prev = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        cur = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        self.assertEqual(fingerprint.diff(prev, cur), "none")
        self.assertEqual(prev.digest, cur.digest)
        self.assertIsInstance(prev.components, dict)

    def test_detects_model_switch(self):
        prev = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        self.agent.model = "deepseek-v4.1-other"
        cur = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        self.assertEqual(fingerprint.diff(prev, cur), "model_switch")

    def test_detects_toolset_change(self):
        self.agent.tools = [{"name": "read"}, {"name": "write"}]
        prev = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        self.agent.tools = [{"name": "write"}, {"name": "read"}]
        cur = fingerprint.StablePrefixFingerprint.from_agent(self.agent)
        self.assertEqual(fingerprint.diff(prev, cur), "toolset_change")


class AffinityTests(unittest.TestCase):
    def setUp(self):
        self.agent = _agent()

    def test_stable_key_then_rotation(self):
        self.assertIsNone(affinity.note_affinity(self.agent, "key-a"))
        self.assertIsNone(affinity.note_affinity(self.agent, "key-a"))
        self.assertEqual(affinity.note_affinity(self.agent, "key-b"), "affinity_rotation")

    def test_stable_affinity_returns_string(self):
        self.assertIsInstance(
            affinity.stable_affinity(self.agent, session_id="s1"), str
        )


class GuardAndConfigTests(unittest.TestCase):
    def setUp(self):
        self.agent = _agent()

    def test_guard_is_fail_open(self):
        g = guard.get_guard(self.agent)
        usage = SimpleNamespace(
            cache_read_tokens=0,
            input_tokens=10,
            cache_write_tokens=0,
            prompt_tokens=10,
        )
        g.before_request(self.agent, [], [])
        g.after_response(self.agent, usage)

    def test_config_types(self):
        cfg = config.load_config(self.agent)
        self.assertIsInstance(cfg.enabled, bool)
        self.assertIsInstance(cfg.record_breaks, bool)
        self.assertIsInstance(cfg.warn_below, float)
        self.assertIsInstance(cfg.guard_mode, str)

    def test_enforce_mode_emits_diagnostic_on_break(self):
        agent = _agent(config={"cache": {"stability": {"guard_mode": "enforce"}}})
        notes = []
        agent._buffer_diagnostic_status = notes.append
        g = guard.get_guard(agent)
        g.before_request(agent, [], [])
        agent.model = "deepseek-v4.1-other"
        g.before_request(agent, [], [])
        self.assertTrue(any("model_switch" in note for note in notes), notes)


if __name__ == "__main__":
    unittest.main()
