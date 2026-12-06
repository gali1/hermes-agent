"""Exactly one reachable ``/model-routing`` handler — and it is the paged one.

Defect F (``model-routing-command-defects`` §8): the gateway carried two complete
implementations. ``GatewayModelCommandsMixin`` (gateway/slash_commands_model.py) sits
before ``GatewayBusySessionMixin`` (gateway/run_busy.py) in ``GatewayRunner``'s base list,
so the older, pool-less handler won every dispatch with no error, warning or test — and
answered "Change models" with "per-route overrides are not editable here yet".

The old pair is renamed ``*_legacy`` (kept for reference, unreachable). These tests pin the
winner through the *dispatch tables* the gateway actually reads (not just the class
attribute), and prove the reachable handler offers pool editing — the button picker on a
button platform, the numbered page with ``add``/``remove`` on a text-only one.

Every write goes to a scratch ``HERMES_HOME`` (``tmp_path``); the real ``~/.hermes`` is never
touched (``tests/home_io_guard.py`` enforces it).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

ROUTED_CONFIG = """\
model:
  default: openai/gpt-5-mini
  provider: openrouter
smart_model_routing:
  models:
    - openai/gpt-5-mini
    - openai/gpt-5-nano
    - anthropic/claude-haiku
"""


@pytest.fixture
def routing_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(ROUTED_CONFIG, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "1")
    return home


def _event(text: str, *, user_id: str = "1", chat_id: str = "2") -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM, user_id=user_id, chat_id=chat_id, user_name="tester",
    )
    return MessageEvent(text=text, source=source)


class _ButtonAdapter:
    """Adapter type exposing both pickers — the capability gate the handler checks."""

    def __init__(self):
        self.choice_calls: list = []
        self.multi_calls: list = []

    async def send_choice_picker(self, **kwargs):
        self.choice_calls.append(kwargs)
        return SendResult(success=True, message_id="m1")

    async def send_multi_select_picker(self, **kwargs):
        self.multi_calls.append(kwargs)
        return SendResult(success=True, message_id="m2")


class _TextOnlyAdapter:
    """No picker methods at all — the text-only platform shape."""


def _make_runner(adapter=None):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner._delivery_adapter_for = lambda source: adapter
    runner._reply_metadata = lambda event: {}
    return runner


# --------------------------------------------------------------- the winner


def test_the_reachable_handler_is_the_paged_run_busy_one():
    """Defect F's assertion, made robust: module + qualname, not a brittle line number."""
    from gateway.run_busy import GatewayBusySessionMixin

    handler = gateway_run.GatewayRunner._handle_model_routing_command

    assert handler.__module__ == "gateway.run_busy"
    assert handler.__qualname__ == "GatewayBusySessionMixin._handle_model_routing_command"
    assert handler is GatewayBusySessionMixin._handle_model_routing_command

    # The MRO ordering that produced the defect is still the ordering; the rename is what
    # makes it harmless, so a re-added plain name would be caught by the next assertion.
    bases = [c.__name__ for c in gateway_run.GatewayRunner.__mro__]
    assert bases.index("GatewaySlashCommandsMixin") < bases.index("GatewayBusySessionMixin")


def test_the_legacy_pair_is_renamed_out_of_the_dispatch_name():
    from gateway.slash_commands_model import GatewayModelCommandsMixin

    assert "_handle_model_routing_command" not in GatewayModelCommandsMixin.__dict__
    assert hasattr(GatewayModelCommandsMixin, "_handle_model_routing_command_legacy")
    assert "_ROUTING_ACTIONS" not in GatewayModelCommandsMixin.__dict__
    assert hasattr(GatewayModelCommandsMixin, "_ROUTING_ACTIONS_LEGACY")


def test_both_dispatch_tables_point_at_the_live_handler():
    """Busy and idle dispatch resolve ``getattr(self, ...)`` — the exact seam that broke."""
    runner = _make_runner()
    live = gateway_run.GatewayRunner._handle_model_routing_command

    for table in (runner._gateway_plain_command_handlers(), runner._gateway_idle_command_handlers()):
        assert "model-routing" in table
        for name in ("model-routing", "model_routing"):
            if name not in table:  # busy dispatch lists only the hyphenated form
                continue
            bound = table[name]
            assert bound.__func__ is live, name
            assert bound.__self__ is runner, name
    # The idle table carries the underscore alias the Telegram menu registers.
    assert "model_routing" in runner._gateway_idle_command_handlers()


# ------------------------------------------------- the reachable pool-editing path


@pytest.mark.asyncio
async def test_models_action_sends_the_paged_picker_not_the_refusal(routing_home):
    """A button platform's "Change models" tap must open the model picker, not prose."""
    adapter = _ButtonAdapter()
    runner = _make_runner(adapter)

    assert await runner._handle_model_routing_command(_event("/model-routing")) is None
    menu = adapter.choice_calls[0]
    assert "🧭 Model routing" in menu["title"]

    reply = await menu["on_choice_selected"]("2", "3")

    assert reply is not None
    assert adapter.multi_calls, "Change models must send the toggle/paged model picker"
    picker = adapter.multi_calls[0]
    offered = [o["value"] for o in picker["options"]]
    assert "anthropic/claude-haiku" in offered
    assert picker["selected"]  # the current pool arrives pre-ticked, so it can be removed
    assert "not editable here yet" not in reply


@pytest.mark.asyncio
async def test_text_only_models_page_offers_add_and_remove(routing_home):
    """Without buttons the same step is a numbered page that names the editing verbs."""
    runner = _make_runner(_TextOnlyAdapter())

    menu = await runner._handle_model_routing_command(_event("/model-routing"))
    assert "1 Enable routing" in (menu or "")

    page = await runner._handle_model_routing_command(_event("/model-routing 3")) or ""
    assert "openai/gpt-5-mini" in page
    assert "add <model>" in page and "remove <model>" in page
    assert "Reply /model-routing 1,3" in page
    assert "not editable here yet" not in page


@pytest.mark.asyncio
async def test_add_verbs_stage_a_pool_change(routing_home):
    """The verb the paged flow advertises actually stages a change-set (no write yet)."""
    runner = _make_runner(_TextOnlyAdapter())
    before = (routing_home / "config.yaml").read_bytes()

    out = await runner._handle_model_routing_command(_event("/model-routing add openai/gpt-4o")) or ""

    assert "Added: openai/gpt-4o" in out
    assert "confirm" in out.lower()
    assert (routing_home / "config.yaml").read_bytes() == before  # staged, not saved


@pytest.mark.asyncio
async def test_unauthorized_invocation_is_refused(routing_home):
    runner = _make_runner(_TextOnlyAdapter())
    runner._is_user_authorized = lambda source, **kwargs: False

    out = await runner._handle_model_routing_command(_event("/model-routing")) or ""

    assert "🔒" in out
    assert "not editable here yet" not in out


# ------------------------------------------------------- wire format (index callbacks)


def _real_telegram_keyboard(monkeypatch, choices, chat_id="67890"):
    """Build the keyboard the real Telegram adapter would send for *choices*."""
    import plugins.platforms.telegram.adapter as tg

    captured = {}

    class _Button:
        def __init__(self, text, callback_data=None):
            self.text, self.callback_data = text, callback_data

    class _Markup:
        def __init__(self, rows):
            self.inline_keyboard = rows

    monkeypatch.setattr(tg, "InlineKeyboardButton", _Button)
    monkeypatch.setattr(tg, "InlineKeyboardMarkup", _Markup)

    fake = object.__new__(tg.TelegramAdapter)
    fake._reply_to_mode = None
    fake._choice_picker_state = {}
    fake.format_message = lambda text: text

    async def _send_prompt(_name, _chat_id, _metadata, build, **_kwargs):
        captured["text"], captured["keyboard"], remember = build()
        remember(SimpleNamespace(message_id=1))
        return SendResult(success=True, message_id="1")

    fake._send_prompt = _send_prompt

    async def _on_choice(_chat_id, _value):
        return ""

    import asyncio

    asyncio.run(fake.send_choice_picker(
        chat_id=chat_id, title="t", choices=choices, session_key="sk",
        on_choice_selected=_on_choice, metadata=None))
    return captured["keyboard"]


def test_live_menu_payloads_stay_index_only(monkeypatch, routing_home):
    """The wire carries ``cp:<index>`` — no action name, no model name, under 64 bytes."""
    import asyncio

    adapter = _ButtonAdapter()
    runner = _make_runner(adapter)
    asyncio.run(runner._handle_model_routing_command(_event("/model-routing")))

    choices = adapter.choice_calls[0]["choices"]
    keyboard = _real_telegram_keyboard(monkeypatch, choices)
    payloads = [b.callback_data for row in keyboard.inline_keyboard for b in row]

    assert payloads == [f"cp:{i}" for i in range(len(choices))]
    assert all(len(p.encode("utf-8")) <= 64 for p in payloads)
