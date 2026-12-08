"""Dependency-light checks for the cache-stability hooks and metric contract.

Stdlib ``unittest`` so they run without pytest:
    PYTHONPATH=. python3 tests/agent/test_cache_stability_hooks.py
"""

import unittest

from hermes_cli.observability.shared_metrics_contract import CACHE_BREAK_CAUSES


class CacheBreakCausesTests(unittest.TestCase):
    def test_include_new_members(self):
        expected = {
            "affinity_rotation",
            "skills_change",
            "context_files_change",
            "provider_cache_regression",
            "history_rewrite",
            "sssm_elision_shift",
        }
        self.assertLessEqual(expected, CACHE_BREAK_CAUSES)


class HookFailOpenTests(unittest.TestCase):
    def _dummy(self):
        return type(
            "Dummy",
            (),
            {
                "provider": "test",
                "model": "test-model",
                "api_mode": "chat_completions",
                "session_id": "session-1",
                "tools": [],
            },
        )()

    def test_before_request_hook_is_fail_open(self):
        from agent.cache_stability.integration import before_request

        before_request(self._dummy(), [], [])

    def test_after_response_hook_is_fail_open(self):
        from agent.cache_stability.integration import after_response

        usage = type(
            "U",
            (),
            {
                "cache_read_tokens": 0,
                "input_tokens": 10,
                "cache_write_tokens": 0,
                "prompt_tokens": 10,
            },
        )()
        after_response(self._dummy(), usage)


if __name__ == "__main__":
    unittest.main()
