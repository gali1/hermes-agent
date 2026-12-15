"""The CLI's own gateway verbs must be authorizable, not permanently dead.

``hermes gateway restart`` is service/high, so the guard requires a fresh observation of
the same target and a card whose preconditions hold. Before this the status output parsed
to no facts and no card described the CLI's own verbs, so every gateway control call was
denied however often the target was observed.
"""

from __future__ import annotations

import pytest

from agent.integrity import evaluate_call, record_result
from agent.integrity.authorization import reset_scope, set_turn_scope
from agent.integrity.observations import STORE as OBS, parse_facts
from agent.integrity.procedures import registry

RUNNING = (
    "\u2713 Scheduled Task registered: Hermes_Gateway\n"
    "  Status: Ready\n"
    "\u2713 Gateway process running (PID: 23272)\n"
)
DOWN = "\u2717 No gateway process detected\n"


@pytest.fixture(autouse=True)
def _clean():
    reset_scope()
    OBS.clear()
    yield
    reset_scope()
    OBS.clear()


def test_status_output_yields_the_service_facts():
    facts = parse_facts(RUNNING)
    assert facts["unit.exists"] is True
    assert facts["unit.active"] is True
    assert parse_facts(DOWN)["unit.active"] is False


def test_gateway_card_routes_to_the_cli_verbs():
    card = registry().find(
        "service", {"op": "service_control", "unit": "hermes-gateway"},
        {"unit": "hermes-gateway"},
    )
    assert card is not None
    assert card.id == "cli.gateway.control", card.id
    assert "hermes gateway status" in card.observe[0]["run"]
    assert card.apply.startswith("hermes gateway")


def test_restart_denied_until_observed_then_allowed_in_scope():
    set_turn_scope("restart the gateway")
    first = evaluate_call("terminal", {"command": "hermes gateway restart"})
    assert first.allowed is False
    assert first.reason == "no_observation", first.message

    record_result("terminal", {"command": "hermes gateway status"}, RUNNING)

    second = evaluate_call("terminal", {"command": "hermes gateway restart"})
    assert second.allowed is True, second.message


def test_the_cli_verb_in_the_users_own_words_authorizes_the_service_family():
    """Users name the command, not the prose: "hermes gateway restart" must seed `service`.

    The prose form ("restart the gateway") already matched; the verb form did not, so a
    turn that literally authorized ``hermes gateway restart`` derived only network.route
    and the guard denied the restart as out of scope however often it was asked for.
    """
    from agent.integrity.authorization import derive_scope

    for text in ("do it: hermes gateway restart",
                 "hermes gateway restart",
                 "please run hermes gateway start"):
        assert "service" in derive_scope(text).effects, (text, derive_scope(text).effects)

    set_turn_scope("do it: hermes gateway restart")
    record_result("terminal", {"command": "hermes gateway status"}, RUNNING)
    verdict = evaluate_call("terminal", {"command": "hermes gateway restart"})
    assert verdict.allowed is True, verdict.message


def test_an_unrelated_turn_does_not_authorize_it():
    set_turn_scope("Restart the nginx service on the build host")
    OBS.record({"unit": "hermes-gateway"}, RUNNING)
    verdict = evaluate_call("terminal", {"command": "hermes gateway restart"})
    assert verdict.allowed is False, verdict.message


def test_a_turn_that_names_the_gateway_with_other_targets_authorizes_it():
    """The user says "gateway", never "hermes-gateway"; other names in the same
    message (a chat platform, a person) must not turn that into out-of-scope."""
    from agent.integrity.authorization import derive_scope

    text = (
        "this came from talking with Ragna on Telegram and Ragna lost scope. "
        "Fix this, continue till done. Allowed to restart gateway if need be."
    )
    scope = derive_scope(text)
    assert "service" in scope.effects, scope.to_dict()
    assert scope.allows("service", {"unit": "hermes-gateway"}), scope.to_dict()

    set_turn_scope(text)
    record_result("terminal", {"command": "hermes gateway status"}, RUNNING)
    verdict = evaluate_call("terminal", {"command": "hermes gateway restart"})
    assert verdict.allowed is True, verdict.message
