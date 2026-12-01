"""A new session's up-arrow history must not show prompts from earlier sessions.

The bug: every session shared one ``.hermes_history`` file, so up-arrow cycled everything ever
typed. These tests exercise the real path helper and a real prompt_toolkit FileHistory round-trip.
"""

from prompt_toolkit.history import FileHistory

from hermes_cli.cli_init_mixin import session_history_path


def test_each_session_gets_its_own_history_file(tmp_path):
    a = session_history_path(tmp_path, "20261201-aaaa")
    b = session_history_path(tmp_path, "20261201-bbbb")
    assert a != b
    assert a.parent == tmp_path and b.parent == tmp_path
    assert a.name.startswith(".hermes_history.")


def test_resuming_a_session_reuses_its_own_file(tmp_path):
    assert session_history_path(tmp_path, "same-id") == session_history_path(tmp_path, "same-id")


def test_a_session_id_cannot_escape_the_home_directory(tmp_path):
    p = session_history_path(tmp_path, "../../etc/passwd")
    assert p.parent == tmp_path, p
    assert "/" not in p.name and "\\" not in p.name, p


def test_no_session_id_falls_back_to_the_shared_file(tmp_path):
    assert session_history_path(tmp_path, None) == tmp_path / ".hermes_history"
    assert session_history_path(tmp_path, "") == tmp_path / ".hermes_history"


def test_histories_are_isolated_in_a_real_file_history(tmp_path):
    """Entries written by one session are invisible to the other."""
    pa = session_history_path(tmp_path, "session-a")
    pb = session_history_path(tmp_path, "session-b")

    for path, line in ((pa, "query from A"), (pb, "query from B")):
        FileHistory(str(path)).append_string(line)

    assert list(FileHistory(str(pa)).load_history_strings()) == ["query from A"]
    assert list(FileHistory(str(pb)).load_history_strings()) == ["query from B"]
