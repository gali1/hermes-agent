"""OpenCode's free-tier 429 is a per-model free allowance, not a spent paid balance.

It must classify as a model-scoped entitlement carrying ``free_tier_limit`` (so failover can move
on without retrying), and the credential pool must bench only the refused model — never the whole
credential, which is what surfaced "Free usage limit reached" on every route regardless of time of
day.
"""

from types import SimpleNamespace

import httpx
import openai

from agent.credential_pool_model_cooldowns import (
    FAILURE_REASON_FREE_TIER,
    CredentialPoolModelCooldownMixin,
    pool_failure_reason,
)
from agent.error_classifier import FailoverReason, classify_api_error

BASE = "https://opencode.ai/zen/v1"
MODEL = "deepseek-v4.1-flash-free"
MESSAGE = (
    "Free usage limit reached. Free models work in OpenCode (https://opencode.ai); "
    "subscribe to OpenCode Go to keep going: https://opencode.ai/go"
)
BODY = {"type": "error", "error": {"type": "FreeUsageLimitError", "message": MESSAGE}}


def _error():
    request = httpx.Request("POST", f"{BASE}/chat/completions")
    response = httpx.Response(429, json=BODY, request=request)
    return openai.RateLimitError(MESSAGE, response=response, body=BODY)


def test_free_tier_429_is_a_model_scoped_entitlement():
    classified = classify_api_error(_error(), provider="opencode-zen", model=MODEL, base_url=BASE)
    assert classified.reason is FailoverReason.model_entitlement
    assert classified.retryable is False
    assert classified.error_context.get("free_tier_limit") is True
    assert classified.should_fallback is True
    assert classified.error_context.get("quota_exhausted") is not True


def test_free_tier_429_does_not_read_as_billing():
    classified = classify_api_error(_error(), provider="opencode-zen", model=MODEL, base_url=BASE)
    assert classified.reason is not FailoverReason.billing
    assert pool_failure_reason(classified.reason, classified.error_context, classified.billing_unverified) == (
        FAILURE_REASON_FREE_TIER
    )


def test_pool_benches_only_the_free_model():
    pool = SimpleNamespace(provider="opencode-zen")
    assert CredentialPoolModelCooldownMixin._is_model_scoped_failure(
        pool, 429, MODEL, FAILURE_REASON_FREE_TIER, {"free_tier_limit": True}
    ) is True


def test_plain_opencode_429_stays_credential_wide():
    # No free-tier marker: an ordinary opencode-zen 429 keeps its existing credential-wide bench.
    pool = SimpleNamespace(provider="opencode-zen")
    assert CredentialPoolModelCooldownMixin._is_model_scoped_failure(
        pool, 429, MODEL, FailoverReason.rate_limit.value, {}
    ) is False


def test_pool_context_carries_the_free_tier_marker():
    from agent.turn_recovery import _pool_error_context

    classified = SimpleNamespace(error_context={"free_tier_limit": True})
    assert _pool_error_context(None, classified, {}) == {"free_tier_limit": True}
