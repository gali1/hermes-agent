"""Pasted images get the same treatment as pasted text.

A collapsed text paste lands in ``~/.hermes/pastes/`` behind a
``[Pasted text #n: N lines → path]`` placeholder. These tests pin the image half of that
contract: the bytes are staged in the same directory (never re-encoded when the source is a
file), the placeholder names the local path, and the path round-trips back out of the text
so the turn carries the image.

No clipboard is touched — ``hermes_cli.clipboard`` is patched at the seam.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from unittest.mock import patch

import pytest

from cli import HermesCLI
from hermes_cli import clipboard, paste_image

# Both branches implemented this feature independently, under different module and helper
# names (``hermes_cli.paste_capture`` vs ``hermes_cli.paste_image``). The merged
# implementation lives in ``paste_image`` — every production path (cli_stream_mixin,
# cli_terminal_mixin) imports it — so the older names are aliased here and both branches'
# cases exercise the one module.
stage_image_file = paste_image.stage_path
capture_clipboard_image = paste_image.capture_clipboard
image_placeholder = paste_image.placeholder
image_refs = paste_image.refs
image_dimensions = paste_image.dimensions
describe_image = paste_image.describe
remember_paste = paste_image.remember
load_index = paste_image.load_index
PASTE_IMAGE_REF_RE = paste_image.REF_RE


# ── fixtures: minimal real containers ───────────────────────────────────


def _png(width: int = 3, height: int = 2, colour: bytes = b"\xff\x00\x00") -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + colour * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _jpeg(width: int = 640, height: int = 480, app1_pad: int = 200_000,
          app1_bytes: int | None = None) -> bytes:
    """JPEG whose frame header sits behind a large EXIF region — the fixed-4KB-read trap.

    APP1 segments cap at 64 KiB (2-byte length), so a multi-MB EXIF block is a *run* of
    them; the parser must walk every segment to reach SOF0. ``app1_bytes`` is the
    older spelling of the same knob, kept because callers use both.
    """
    out = b"\xff\xd8"
    remaining = app1_pad if app1_bytes is None else app1_bytes
    while remaining > 0:
        take = min(remaining, 60_000)
        payload = b"\x00" * take
        out += b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
        remaining -= take
    frame = struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\x00"
    return out + b"\xff\xc0" + struct.pack(">H", len(frame) + 2) + frame + b"\xff\xd9"


def _gif(width: int = 12, height: int = 7) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00"


def _bmp(width: int = 20, height: int = 10) -> bytes:
    return b"BM" + b"\x00" * 16 + struct.pack("<ii", width, height)


def _webp(width: int = 300, height: int = 200) -> bytes:
    head = b"RIFF" + struct.pack("<I", 22) + b"WEBP" + b"VP8X" + struct.pack("<I", 10)
    head += b"\x00" + b"\x00\x00\x00"
    head += (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return head


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def pastes(tmp_path) -> Path:
    directory = tmp_path / "pastes"
    directory.mkdir()
    return directory


# ── format / dimension sniffing ──────────────────────────────────────────


def test_png_dimensions_come_from_the_container_header(tmp_path):
    src = tmp_path / "shot.png"
    src.write_bytes(_png(37, 11))
    assert image_dimensions(src) == (37, 11)
    assert describe_image(src) == "37x11 PNG"


def test_jpeg_dimensions_survive_a_large_exif_segment(tmp_path):
    """Regression: the frame header sits *behind* a multi-megabyte APP1 in real photos, so
    the segment walk must stream instead of giving up inside a fixed read window."""
    src = tmp_path / "photo.jpg"
    src.write_bytes(_jpeg(5000, 3215, app1_bytes=60_000))
    assert image_dimensions(src) == (5000, 3215)
    assert describe_image(src) == "5000x3215 JPEG"


def test_non_image_reports_no_dimensions(tmp_path):
    src = tmp_path / "notes.txt"
    src.write_text("hello")
    assert image_dimensions(src) is None
    assert describe_image(src) == "TXT"


# ── staging into the paste directory ─────────────────────────────────────


def test_stage_image_file_copies_bytes_and_names_like_a_text_paste(tmp_path):
    src = tmp_path / "source image ü.png"
    src.write_bytes(_png(64, 48))
    staged = stage_image_file(src, tmp_path / "pastes", 3)

    assert staged.read_bytes() == src.read_bytes()          # byte-identical, no re-encode
    assert staged.parent.name == "pastes"
    assert staged.name.startswith("paste_3_")
    assert staged.suffix == ".png"
    assert src.exists()                                       # source is untouched


def test_stage_image_file_preserves_a_jpeg_suffix(tmp_path):
    src = tmp_path / "photo.jpeg"
    src.write_bytes(_jpeg(120, 90))
    staged = stage_image_file(src, tmp_path / "pastes", 1)
    assert staged.suffix == ".jpeg"
    assert staged.stat().st_size == src.stat().st_size


def test_stage_image_file_rejects_a_non_image(tmp_path):
    src = tmp_path / "fake.png"
    src.write_bytes(b"this is not a png")
    with pytest.raises(ValueError):
        stage_image_file(src, tmp_path / "pastes", 1)
    assert not (tmp_path / "pastes").exists()


def test_stage_image_file_rejects_a_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        stage_image_file(tmp_path / "nope.png", tmp_path / "pastes", 1)


# ── placeholder contract ─────────────────────────────────────────────────


def test_placeholder_names_the_staged_path_and_round_trips(tmp_path):
    staged = stage_image_file(_write(tmp_path / "a b.png", _png(8, 8)), tmp_path / "pastes", 7)
    placeholder = image_placeholder(7, staged)

    assert placeholder == f"[Pasted image #7: 8x8 PNG \u2192 {staged}]"
    assert image_refs("look: " + placeholder) == [staged]
    # The text-paste placeholder regex must never swallow an image reference.
    assert PASTE_IMAGE_REF_RE.findall(placeholder) == [("7", str(staged))]


def test_placeholder_records_the_origin_of_a_copied_file(tmp_path):
    src = _write(tmp_path / "from share.jpg", _jpeg(20, 10))
    staged = stage_image_file(src, tmp_path / "pastes", 2)
    placeholder = image_placeholder(2, staged, origin=src)

    assert "(copied from " in placeholder
    assert image_refs(placeholder) == [staged]


def test_image_refs_ignores_text_pastes_and_dedupes(tmp_path):
    staged = stage_image_file(_write(tmp_path / "a.png", _png(4, 4)), tmp_path / "pastes", 1)
    text_placeholder = f"[Pasted text #1: 3 lines \u2192 {tmp_path / 'note.txt'}]"
    image = image_placeholder(2, staged)
    assert image_refs(text_placeholder) == []
    assert image_refs(f"{image} and again {image}") == [staged]


# ── clipboard capture ────────────────────────────────────────────────────


def test_capture_prefers_a_clipboard_image_file(tmp_path):
    src = _write(tmp_path / "copied.jpg", _jpeg(30, 20))
    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[src]), \
         patch("hermes_cli.clipboard.save_clipboard_image") as bitmap:
        staged, origin = capture_clipboard_image(tmp_path / "pastes", 5)

    assert origin == src
    assert staged.read_bytes() == src.read_bytes()
    bitmap.assert_not_called()  # a file copy is byte-exact — no bitmap round-trip


def test_capture_falls_back_to_a_clipboard_bitmap(tmp_path):
    def fake_save(dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_png(320, 240))
        return True

    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[]), \
         patch("hermes_cli.clipboard.save_clipboard_image", side_effect=fake_save):
        staged, origin = capture_clipboard_image(tmp_path / "pastes", 4)

    assert origin is None
    assert (staged.suffix, image_dimensions(staged)) == (".png", (320, 240))


def test_capture_renames_a_mislabelled_payload(tmp_path):
    """Windows file-drop extraction always writes ``.png`` even for JPEG bytes."""
    def fake_save(dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_jpeg(40, 30))
        return True

    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[]), \
         patch("hermes_cli.clipboard.save_clipboard_image", side_effect=fake_save):
        staged, _origin = capture_clipboard_image(tmp_path / "pastes", 6)

    assert staged.suffix == ".jpg"
    assert image_dimensions(staged) == (40, 30)


def test_capture_returns_none_when_the_clipboard_has_no_image(tmp_path):
    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[]), \
         patch("hermes_cli.clipboard.save_clipboard_image", return_value=False):
        assert capture_clipboard_image(tmp_path / "pastes", 9) is None


# ── CLI wiring ───────────────────────────────────────────────────────────


def test_paste_command_receives_its_argument():
    """``/paste <path>`` needs the raw command, i.e. the dispatch entry passes cmd_original."""
    assert HermesCLI._SLASH_DISPATCH["paste"] == ("_handle_paste_command", True)


def test_resolve_paste_image_refs_attaches_staged_images(tmp_path):
    staged = stage_image_file(_write(tmp_path / "a.png", _png(5, 5)), tmp_path / "pastes", 1)
    text = "here it is " + image_placeholder(1, staged)

    got = HermesCLI._resolve_paste_image_refs(object(), text, [])
    assert got == [staged]

    # Already attached by the paste gesture → never attached twice.
    assert HermesCLI._resolve_paste_image_refs(object(), text, [staged]) == [staged]


def test_resolve_paste_image_refs_skips_paths_that_vanished(tmp_path):
    gone = tmp_path / "pastes" / "paste_1_000000.png"
    text = image_placeholder(1, gone)
    assert HermesCLI._resolve_paste_image_refs(object(), text, []) == []


# ── hostile file names, repeat pastes, and the index fallback ────────────


def test_reference_survives_brackets_in_the_source_name(tmp_path):
    """A `]` in the copied file's name used to truncate the reference: the tail stopped at the
    bracket and the image vanished at submit time."""
    src = _write(tmp_path / "bracket ]name.png", _png(16, 8))
    paste_dir = tmp_path / "pastes"
    staged = stage_image_file(src, paste_dir, 11)
    placeholder = image_placeholder(11, staged, origin=src)

    assert "]" not in placeholder.split("\u2192")[0]        # origin part is escaped for display
    assert image_refs(placeholder, paste_dir) == [staged]


def test_reference_survives_an_arrow_in_the_source_name(tmp_path):
    """U+2192 inside a file name used to split the tail at the wrong arrow."""
    src = _write(tmp_path / "arrow \u2192 in name.png", _png(9, 6))
    paste_dir = tmp_path / "pastes"
    staged = stage_image_file(src, paste_dir, 12)
    placeholder = image_placeholder(12, staged, origin=src)

    assert image_refs(placeholder, paste_dir) == [staged]


def test_literal_path_wins_over_the_index(tmp_path):
    """A recalled older prompt must keep its own image even though counters restart per session."""
    paste_dir = tmp_path / "pastes"
    first = stage_image_file(_write(tmp_path / "a.png", _png(4, 4)), paste_dir, 1)
    second = stage_image_file(_write(tmp_path / "b.png", _png(5, 5)), paste_dir, 1)  # same counter, new session
    assert first != second
    assert image_refs(image_placeholder(1, first), paste_dir) == [first]


def test_the_same_bytes_are_staged_once(tmp_path):
    """Pasting the same screenshot twice produced two identical files and two copies to the model."""
    paste_dir = tmp_path / "pastes"
    src = _write(tmp_path / "shot.png", _png(20, 10))
    one = stage_image_file(src, paste_dir, 21)
    two = stage_image_file(src, paste_dir, 22)

    assert one == two
    assert sorted(p.name for p in paste_dir.glob("*.png")) == [one.name]


def test_corrupt_clipboard_bitmap_is_rejected(tmp_path):
    """The bitmap branch used to trust the extractor: junk bytes became a broken attachment."""
    def fake_save(dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not an image at all")
        return True

    paste_dir = tmp_path / "pastes"
    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[]), \
         patch("hermes_cli.clipboard.save_clipboard_image", side_effect=fake_save):
        assert capture_clipboard_image(paste_dir, 31) is None

    assert not list(paste_dir.glob("*.png"))


def test_index_drops_entries_whose_file_vanished(tmp_path):
    paste_dir = tmp_path / "pastes"
    staged = stage_image_file(_write(tmp_path / "a.png", _png(3, 3)), paste_dir, 41)
    assert [e["id"] for e in load_index(paste_dir)] == [41]

    staged.unlink()
    assert load_index(paste_dir) == []


def test_remember_paste_keeps_the_latest_entry_per_counter(tmp_path):
    paste_dir = tmp_path / "pastes"
    first = _write(tmp_path / "a.png", _png(3, 3))
    second = _write(tmp_path / "b.png", _png(4, 4))
    remember_paste(paste_dir, 7, first)
    remember_paste(paste_dir, 7, second)

    entries = load_index(paste_dir)
    assert len(entries) == 1 and Path(entries[0]["path"]) == second


def test_resolve_drops_an_attachment_that_no_longer_exists(tmp_path):
    gone = tmp_path / "pastes" / "paste_9_000000.png"
    assert HermesCLI._resolve_paste_image_refs(object(), "no refs here", [gone]) == []


def test_a_staged_paste_advances_the_attachment_badge_once(tmp_path):
    """The badge numbers from _image_counter, so a staged paste used to read "Image #0" under a
    "#1" reference; a re-paste of the same file must not bump it again."""
    src = _write(tmp_path / "shot.png", _png(12, 7))
    fake = HermesCLI.__new__(HermesCLI)
    fake._attached_images = []
    fake._tui_paste_counter = 0
    fake._image_counter = 0

    with patch("hermes_cli.clipboard.clipboard_image_files", return_value=[src]), \
         patch("hermes_cli.cli_terminal_mixin.get_hermes_home", return_value=tmp_path):
        first = fake._capture_paste_image()
        second = fake._capture_paste_image()

    assert first and second
    assert first[0] == second[0]                      # dedupe reused the file
    assert len(fake._attached_images) == 1
    assert fake._image_counter == 1                   # one badge, not zero and not two


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


# ── staging ─────────────────────────────────────────────────────────────


def test_stage_copies_bytes_exactly(pastes, tmp_path):
    src = tmp_path / "shot.png"
    src.write_bytes(_png(4, 5))
    staged = paste_image.stage_path(src, pastes, 1)
    assert staged.parent == pastes
    assert staged.suffix == ".png"
    assert staged.read_bytes() == src.read_bytes()
    assert _sha(staged) == _sha(src)
    assert "[Pasted image #" in paste_image.placeholder(1, staged, origin=src)


def test_stage_rejects_non_image(pastes, tmp_path):
    src = tmp_path / "notes.png"  # lies about being an image
    src.write_text("definitely not an image")
    with pytest.raises(ValueError):
        paste_image.stage_path(src, pastes, 1)


def test_stage_rejects_missing_source(pastes, tmp_path):
    with pytest.raises(FileNotFoundError):
        paste_image.stage_path(tmp_path / "nope.png", pastes, 1)


def test_counter_restart_never_overwrites(pastes, tmp_path):
    """Two CLI sessions, same counter, same second: the second paste gets _2."""
    src_a, src_b = tmp_path / "a.png", tmp_path / "b.png"
    src_a.write_bytes(_png(1, 1, b"\x00\x00\xff"))
    src_b.write_bytes(_png(2, 2, b"\x00\xff\x00"))
    first = paste_image.stage_path(src_a, pastes, 1)
    second = paste_image.stage_path(src_b, pastes, 1)
    assert first != second
    assert second.exists() and first.exists()
    assert src_a.read_bytes() in first.read_bytes()
    assert src_b.read_bytes() in second.read_bytes()


def test_repaste_reuses_the_same_file(pastes, tmp_path):
    src = tmp_path / "shot.png"
    src.write_bytes(_png(8, 8))
    first = paste_image.stage_path(src, pastes, 1)
    second = paste_image.stage_path(src, pastes, 2)
    assert first == second
    assert len([p for p in pastes.iterdir() if p.suffix == ".png"]) == 1


def test_settle_suffix_fixes_a_lying_name(pastes, tmp_path):
    src = tmp_path / "photo.png"  # JPEG bytes under a .png name
    src.write_bytes(_jpeg(100, 50, app1_pad=1024))
    staged = paste_image.stage_path(src, pastes, 1)
    assert staged.suffix == ".jpg"
    assert paste_image.sniff_format(staged)[0] == "JPEG"


# ── dimensions (header parsing, not Pillow) ────────────────────────────


@pytest.mark.parametrize("builder,dims,name", [
    (_png, (3, 2), "PNG"),
    (_gif, (12, 7), "GIF"),
    (_bmp, (20, 10), "BMP"),
    (_webp, (300, 200), "WEBP"),
])


def test_dimensions_from_headers(tmp_path, builder, dims, name):
    src = tmp_path / f"x.{name.lower()}"
    src.write_bytes(builder())
    assert paste_image.dimensions(src) == dims
    assert paste_image.sniff_format(src)[0] == name
    assert paste_image.describe(src) == f"{dims[0]}x{dims[1]} {name}"


def test_jpeg_dimensions_behind_large_exif(tmp_path):
    src = tmp_path / "big.jpg"
    src.write_bytes(_jpeg(1920, 1080, app1_pad=300_000))
    assert paste_image.dimensions(src) == (1920, 1080)


def test_dimensions_of_junk_is_none(tmp_path):
    src = tmp_path / "junk.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\ntruncated")
    assert paste_image.sniff_format(src)[0] == "PNG"
    assert paste_image.dimensions(src) is None


# ── reference round-trip, including hostile names ──────────────────────


def test_placeholder_shape(pastes, tmp_path):
    src = tmp_path / "shot.png"
    src.write_bytes(_png(1280, 720))
    staged = paste_image.stage_path(src, pastes, 3)
    text = paste_image.placeholder(3, staged, origin=src)
    assert text.startswith("[Pasted image #3: 1280x720 PNG (copied from ")
    assert text.endswith(f") \u2192 {staged}]")


def test_hostile_source_name_still_resolves(pastes, tmp_path):
    """A file legally named 'x ] y → z.png' must not break the reference."""
    src = tmp_path / "x ] y \u2192 z.png"
    src.write_bytes(_png(5, 5))
    staged = paste_image.stage_path(src, pastes, 7)
    text = paste_image.placeholder(7, staged, origin=src)
    assert "]" not in text.split("(copied from ", 1)[1].split(") \u2192 ", 1)[0]
    assert paste_image.refs(text, pastes) == [staged]


def test_refs_falls_back_to_index_when_reference_is_unreadable(pastes, tmp_path):
    """A name containing ']' can truncate the readable part; the sidecar still resolves it."""
    src = tmp_path / "odd ] name.png"
    src.write_bytes(_png(5, 5))
    staged = paste_image.stage_path(src, pastes, 4)
    broken = "[Pasted image #4: 5x5 PNG \u2192 ] truncated by the bracket"
    assert paste_image.refs(broken, pastes) == [staged]


def test_refs_ignores_text_paste_placeholders(pastes, tmp_path):
    text = "[Pasted text #1: 3 lines \u2192 /tmp/paste_1_120000.txt]"
    assert paste_image.refs(text, pastes) == []


def test_refs_dedupes_repeated_reference(pastes, tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(_png())
    staged = paste_image.stage_path(src, pastes, 1)
    ref = paste_image.placeholder(1, staged)
    assert paste_image.refs(f"{ref} and again {ref}", pastes) == [staged]


def test_refs_drops_vanished_file(pastes, tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(_png())
    staged = paste_image.stage_path(src, pastes, 1)
    ref = paste_image.placeholder(1, staged)
    staged.unlink()
    assert paste_image.refs(ref, pastes) == []


# ── clipboard: file drop and bitmap ────────────────────────────────────


def test_clipboard_file_wins_over_bitmap(pastes, tmp_path, monkeypatch):
    src = tmp_path / "copied.jpg"
    src.write_bytes(_jpeg(40, 30, app1_pad=512))
    monkeypatch.setattr(clipboard, "clipboard_image_files", lambda: [src])
    called = []
    monkeypatch.setattr(clipboard, "save_clipboard_image", lambda dest: called.append(dest) or False)
    staged, origin = paste_image.capture_clipboard(pastes, 1)
    assert origin == src
    assert staged.read_bytes() == src.read_bytes()
    assert called == []


def test_bitmap_extraction_is_staged_and_validated(pastes, monkeypatch):
    def fake_save(dest):
        dest.write_bytes(_png(640, 400))
        return True

    monkeypatch.setattr(clipboard, "clipboard_image_files", lambda: [])
    monkeypatch.setattr(clipboard, "save_clipboard_image", fake_save)
    staged, origin = paste_image.capture_clipboard(pastes, 2)
    assert origin is None
    assert staged.suffix == ".png"
    assert paste_image.dimensions(staged) == (640, 400)
    assert "(copied from" not in paste_image.placeholder(2, staged)


def test_bitmap_junk_is_rejected(pastes, monkeypatch):
    def fake_save(dest):
        dest.write_bytes(b"a partial write, no container magic at all")
        return True

    monkeypatch.setattr(clipboard, "clipboard_image_files", lambda: [])
    monkeypatch.setattr(clipboard, "save_clipboard_image", fake_save)
    assert paste_image.capture_clipboard(pastes, 3) is None
    assert not [p for p in pastes.iterdir() if p.name.startswith("paste_")]


def test_no_clipboard_image(pastes, monkeypatch):
    monkeypatch.setattr(clipboard, "clipboard_image_files", lambda: [])
    monkeypatch.setattr(clipboard, "save_clipboard_image", lambda dest: False)
    assert paste_image.capture_clipboard(pastes, 4) is None


def test_uri_list_parsing(tmp_path):
    shot = tmp_path / "my shot.png"
    shot.write_bytes(_png())
    payload = "# comment\r\n" + shot.as_uri() + "\r\nfile:///does/not/exist.png\r\n"
    assert clipboard._parse_uri_list(payload) == [shot]


def test_uri_list_ignores_non_images(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("x")
    assert clipboard._parse_uri_list(doc.as_uri()) == []


# ── sidecar index ──────────────────────────────────────────────────────


def test_index_is_fail_open(pastes, tmp_path):
    (pastes / paste_image.INDEX_NAME).write_text("{not json")
    assert paste_image.load_index(pastes) == []
    src = tmp_path / "a.png"
    src.write_bytes(_png())
    staged = paste_image.stage_path(src, pastes, 1)
    assert json.loads((pastes / paste_image.INDEX_NAME).read_text())["entries"][0]["path"] == str(staged)


def test_index_prunes_vanished_entries(pastes, tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(_png())
    staged = paste_image.stage_path(src, pastes, 1)
    staged.unlink()
    assert paste_image.load_index(pastes) == []


# ── CLI wiring: /paste <path> and submit-time resolution ───────────────


class _Buf:
    def __init__(self):
        self.text = ""
        self.cursor_position = 0

    def insert_text(self, text):
        self.text = self.text[: self.cursor_position] + text + self.text[self.cursor_position:]
        self.cursor_position += len(text)


class _App:
    is_running = True

    def __init__(self):
        self.current_buffer = _Buf()
        self.invalidated = 0

    def invalidate(self):
        self.invalidated += 1


def _shell(monkeypatch, pastes):
    from hermes_cli.cli_commands_session_tools import CLICommandsSessionToolsMixin
    from hermes_cli.cli_terminal_mixin import CLITerminalMixin

    class Shell(CLICommandsSessionToolsMixin, CLITerminalMixin):
        def __init__(self):
            self._attached_images = []
            self._tui_paste_counter = 0
            self._image_counter = 0
            self._app = _App()

    monkeypatch.setattr(paste_image, "paste_dir", lambda: pastes)
    return Shell()


def test_paste_command_path_stages_and_inserts_reference(monkeypatch, pastes, tmp_path, capsys):
    src = tmp_path / "screen shot.png"
    src.write_bytes(_png(800, 600))
    shell = _shell(monkeypatch, pastes)
    shell._handle_paste_command(f'/paste "{src}"')
    buf_text = shell._app.current_buffer.text
    assert buf_text.startswith("[Pasted image #1: 800x600 PNG (copied from ")
    staged = paste_image.refs(buf_text, pastes)
    assert len(staged) == 1
    assert _sha(staged[0]) == _sha(src)
    assert shell._app.invalidated == 1


def test_paste_command_without_image(monkeypatch, pastes, capsys):
    shell = _shell(monkeypatch, pastes)
    monkeypatch.setattr(clipboard, "has_clipboard_image", lambda: False)
    monkeypatch.setattr(clipboard, "clipboard_image_files", lambda: [])
    shell._handle_paste_command("/paste")
    assert shell._app.current_buffer.text == ""


def test_paste_command_missing_path(monkeypatch, pastes, capsys):
    shell = _shell(monkeypatch, pastes)
    shell._handle_paste_command("/paste /no/such/image.png")
    assert shell._app.current_buffer.text == ""


def test_resolver_attaches_staged_and_dedupes(monkeypatch, pastes, tmp_path):
    from hermes_cli.cli_stream_mixin import CLIStreamMixin

    src = tmp_path / "a.png"
    src.write_bytes(_png())
    staged = paste_image.stage_path(src, pastes, 1)
    monkeypatch.setattr(paste_image, "paste_dir", lambda: pastes)

    class Shell(CLIStreamMixin):
        pass

    shell = Shell()
    ref = paste_image.placeholder(1, staged)
    # The gesture already attached it; submit must not attach a second copy.
    assert shell._resolve_paste_image_refs(ref, [staged]) == [staged]
    assert shell._resolve_paste_image_refs(ref, []) == [staged]


def test_resolver_drops_vanished_attachment(monkeypatch, pastes, tmp_path):
    from hermes_cli.cli_stream_mixin import CLIStreamMixin

    gone = tmp_path / "gone.png"
    gone.write_bytes(_png())
    gone.unlink()  # deleted between the gesture and the submit

    class Shell(CLIStreamMixin):
        pass

    assert Shell()._resolve_paste_image_refs("hello", [gone]) == []


def test_text_paste_expansion_untouched(monkeypatch, tmp_path):
    """A text placeholder still expands to contents and never becomes an image."""
    from hermes_cli.cli_stream_mixin import CLIStreamMixin

    paste_file = tmp_path / "paste_1_120000.txt"
    paste_file.write_text("line one\nline two\n", encoding="utf-8")

    class Shell(CLIStreamMixin):
        pass

    shell = Shell()
    text = f"see [Pasted text #1: 2 lines \u2192 {paste_file}]"
    assert shell._expand_paste_references(text) == "see line one\nline two\n"
    assert shell._resolve_paste_image_refs(text, []) == []
