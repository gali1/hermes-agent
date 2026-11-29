"""Shift+Enter inserts a newline on the native Windows console instead of submitting.

Root cause (Windows only): prompt_toolkit never sees bytes from the Windows console.
``Win32Input`` reads ``KEY_EVENT_RECORD`` structs through ``ReadConsoleInputW`` and
``ConsoleInputReader._event_to_key_presses`` maps them by CHARACTER
(``self.mappings[b"\\r"] -> Keys.ControlM``), consulting ``SHIFT_PRESSED`` only for a
fixed list of navigation keys. Enter is not in that list, so Shift+Enter and Enter
produced the identical single ``KeyPress(Keys.ControlM)`` and the composer submitted
the prompt. Ctrl+Enter only worked because prompt_toolkit special-cases the Ctrl+J
record into ``[Escape, ControlM]`` — exactly the tuple Alt+Enter produces.

``install_win32_shift_enter_newline`` (called from cli's startup patch block) rewrites a
Shift-modified Enter to that same ``(Escape, ControlM)`` tuple, which the composer's
existing ``kb.add('escape', 'enter')`` binding turns into ``\\n``.

The record-level tests are Windows-only because prompt_toolkit's win32 input backend
needs the real ctypes structs. The predicate, registration and binding tests run on
every platform so Linux/macOS cannot regress silently.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

# ``cli`` first: it runs hermes_bootstrap and pins the import path the way the CLI
# does. Importing a hermes_cli submodule before it makes the bootstrap take its
# repair path, which touches the real HERMES_HOME (tripped by tests/home_io_guard).
import cli  # noqa: F401

from hermes_cli.pt_input_extras import (
    WIN32_LEFT_ALT_PRESSED,
    WIN32_LEFT_CTRL_PRESSED,
    WIN32_RIGHT_ALT_PRESSED,
    WIN32_RIGHT_CTRL_PRESSED,
    WIN32_SHIFT_PRESSED,
    win32_shift_enter_is_newline,
)

windows_only = pytest.mark.skipif(
    sys.platform != "win32",
    reason="prompt_toolkit's win32 input backend and KEY_EVENT_RECORD only exist on Windows",
)


# ---------------------------------------------------------------------------
# Predicate: which control-key states count as "Shift+Enter"
# ---------------------------------------------------------------------------


def test_shift_alone_is_a_newline():
    assert win32_shift_enter_is_newline(WIN32_SHIFT_PRESSED) is True


def test_shift_plus_lock_bits_is_still_a_newline():
    """CapsLock (0x0080) / NumLock (0x0020) ride along in ControlKeyState."""
    assert win32_shift_enter_is_newline(WIN32_SHIFT_PRESSED | 0x0080 | 0x0020) is True


def test_plain_enter_is_not_rewritten():
    assert win32_shift_enter_is_newline(0) is False


def test_ctrl_shift_enter_is_left_to_the_existing_ctrl_path():
    """Ctrl+Enter already arrives as [Escape, ControlM]; rewriting again would add a line."""
    for ctrl in (WIN32_LEFT_CTRL_PRESSED, WIN32_RIGHT_CTRL_PRESSED):
        assert win32_shift_enter_is_newline(WIN32_SHIFT_PRESSED | ctrl) is False


def test_alt_shift_enter_is_left_to_the_existing_alt_path():
    assert win32_shift_enter_is_newline(WIN32_SHIFT_PRESSED | WIN32_LEFT_ALT_PRESSED) is False


def test_altgr_shift_enter_does_not_block_the_rewrite():
    """Right Alt is AltGr (types characters), not a meta modifier."""
    assert win32_shift_enter_is_newline(WIN32_SHIFT_PRESSED | WIN32_RIGHT_ALT_PRESSED) is True


# ---------------------------------------------------------------------------
# Registration: the patch is installed by importing cli, and is idempotent
# ---------------------------------------------------------------------------


@windows_only
def test_startup_patches_both_windows_readers():
    import cli  # noqa: F401  — importing cli runs the startup patch block
    from prompt_toolkit.input.win32 import ConsoleInputReader, Vt100ConsoleInputReader

    assert getattr(ConsoleInputReader._event_to_key_presses, "_hermes_shift_enter_newline", False)
    assert getattr(Vt100ConsoleInputReader._get_keys, "_hermes_shift_enter_newline", False)


@windows_only
def test_install_is_idempotent():
    import cli  # noqa: F401
    from hermes_cli.pt_input_extras import install_win32_shift_enter_newline

    assert install_win32_shift_enter_newline() == 0


# ---------------------------------------------------------------------------
# Console reader: KEY_EVENT_RECORD → KeyPress
# ---------------------------------------------------------------------------


def _key_event(*, u_char="\r", control_key_state=0, virtual_key=13, key_down=1):
    from prompt_toolkit.win32_types import KEY_EVENT_RECORD

    ev = KEY_EVENT_RECORD()
    ev.KeyDown = key_down
    ev.RepeatCount = 1
    ev.VirtualKeyCode = virtual_key
    ev.VirtualScanCode = 0
    ev.uChar.UnicodeChar = u_char
    ev.ControlKeyState = control_key_state
    return ev


@windows_only
def test_shift_enter_record_becomes_the_alt_enter_tuple():
    import cli  # noqa: F401
    from prompt_toolkit.input.win32 import ConsoleInputReader
    from prompt_toolkit.keys import Keys

    reader = object.__new__(ConsoleInputReader)
    presses = ConsoleInputReader._event_to_key_presses(
        reader, _key_event(control_key_state=WIN32_SHIFT_PRESSED)
    )

    assert [p.key for p in presses] == [Keys.Escape, Keys.ControlM], (
        "Shift+Enter must decode to the same tuple Alt+Enter produces, so the "
        "composer's ('escape', 'enter') newline binding owns it"
    )


@windows_only
def test_plain_enter_record_still_decodes_to_a_bare_control_m():
    import cli  # noqa: F401
    from prompt_toolkit.input.win32 import ConsoleInputReader
    from prompt_toolkit.keys import Keys

    reader = object.__new__(ConsoleInputReader)
    presses = ConsoleInputReader._event_to_key_presses(reader, _key_event())

    assert [p.key for p in presses] == [Keys.ControlM]


@windows_only
def test_other_shifted_keys_are_untouched():
    """Shift+A must stay 'A' — only Enter is rewritten."""
    import cli  # noqa: F401
    from prompt_toolkit.input.win32 import ConsoleInputReader

    reader = object.__new__(ConsoleInputReader)
    presses = ConsoleInputReader._event_to_key_presses(
        reader, _key_event(u_char="A", virtual_key=65, control_key_state=WIN32_SHIFT_PRESSED)
    )

    assert [(p.key, p.data) for p in presses] == [("A", "A")]


# ---------------------------------------------------------------------------
# VT100-mode console reader: the same record re-encoded as bytes
# ---------------------------------------------------------------------------


@windows_only
def test_vt100_console_reader_emits_esc_cr_for_shift_enter():
    import cli  # noqa: F401
    from prompt_toolkit.input.win32 import Vt100ConsoleInputReader
    from ctypes.wintypes import DWORD
    from prompt_toolkit.win32_types import INPUT_RECORD

    reader = object.__new__(Vt100ConsoleInputReader)
    records = (INPUT_RECORD * 1)()
    records[0].EventType = 1  # KEY_EVENT
    records[0].Event.KeyEvent.KeyDown = 1
    records[0].Event.KeyEvent.RepeatCount = 1
    records[0].Event.KeyEvent.VirtualKeyCode = 13
    records[0].Event.KeyEvent.uChar.UnicodeChar = "\r"
    records[0].Event.KeyEvent.ControlKeyState = WIN32_SHIFT_PRESSED

    read = DWORD(1)
    assert list(reader._get_keys(read, records)) == ["\x1b\r"]

    records[0].Event.KeyEvent.ControlKeyState = 0
    assert list(reader._get_keys(read, records)) == ["\r"]


# ---------------------------------------------------------------------------
# Composer binding: the tuple really inserts '\n' and does not submit
# ---------------------------------------------------------------------------


def _shell():
    """A real HermesCLI with the composer built, agent startup deferred."""
    from cli import HermesCLI

    cli = HermesCLI(model="fixture", provider="openai-compat", api_key="fixture",
                    base_url="http://127.0.0.1:1/v1")
    cli._tui_init_run_state()
    return cli


def test_escape_enter_binding_inserts_a_newline(monkeypatch):
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.keys import Keys
    from types import SimpleNamespace

    shell = _shell()
    handlers = {}
    for binding in shell._tui_build_key_bindings().bindings:
        name = getattr(binding.handler, "__func__", binding.handler).__name__
        handlers.setdefault(binding.keys, []).append(name)

    # "enter" is parsed to Keys.ControlM; several modal/palette bindings stack on it, but
    # the composer's submit handler must still own the unfiltered Enter press.
    assert "_tui_handle_enter" in handlers[(Keys.ControlM,)], "Enter must still submit"
    assert handlers[(Keys.Escape, Keys.ControlM)] == ["_tui_insert_newline"], (
        "Shift+Enter decodes to (Escape, ControlM); that binding must insert, not submit"
    )

    buf = Buffer()
    buf.insert_text("first line")
    shell._tui_insert_newline(SimpleNamespace(current_buffer=buf))
    assert buf.text == "first line\n"


def test_shift_enter_keystroke_is_inserted_and_nothing_is_submitted(monkeypatch):
    """Feed the real Application the bytes a Shift+Enter reports as (\x1b\r)."""
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.output import DummyOutput

    shell = _shell()
    editor = shell._tui_build_input_area()
    submitted = []
    shell._tui_handle_enter = lambda event: submitted.append(event)

    async def run():
        with create_pipe_input() as pipe:
            app = Application(
                layout=Layout(editor),
                key_bindings=shell._tui_build_key_bindings(),
                input=pipe,
                output=DummyOutput(),
            )
            painted = asyncio.Event()
            app.after_render += lambda _: painted.set()
            task = asyncio.create_task(app.run_async())
            await asyncio.wait_for(painted.wait(), 5)
            try:
                pipe.send_text("\x1b\r")
                painted.clear()
                await asyncio.wait_for(painted.wait(), 5)
                assert editor.buffer.text == "\n", "Shift+Enter must insert, not submit"
                assert submitted == [], "the submit handler must not run for Shift+Enter"
            finally:
                app.exit()
                await task

    asyncio.run(run())
