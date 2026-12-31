"""Windows と Mac で違うところ"""

import os
import subprocess
import sys
import unicodedata

import pytest

from filmscan135.app import sidecar, strips
from filmscan135.imaging import contact_sheet
from filmscan135.imaging.loader import list_images
from filmscan135.imaging.names import frame_name, split_name

mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="Mac だけの動作")


def test_files_made_by_mac_are_not_photos(tmp_path):
    """USBメモリなどに Mac で写真を写すと、._ の付いた付属のファイルもできる"""
    for name in ("IMG_1.HEIC", "._IMG_1.HEIC", "_IMG_2.jpg"):
        (tmp_path / name).write_bytes(b"x")
    assert {p.name for p in list_images(tmp_path)} == {"IMG_1.HEIC", "_IMG_2.jpg"}


@pytest.mark.parametrize("photo", ["IMG_1.HEIC", "a|b.jpg", "a|2.jpg", "|.png"])
def test_photo_names_with_a_bar(photo):
    """Mac では、| をファイル名に使える"""
    assert split_name(photo) == (photo, None)
    assert split_name(frame_name(photo, 2)) == (photo, 2)


def test_broken_settings_do_not_replace_another_file(tmp_path):
    """os.rename は、Windows では同じ名前があると失敗し、Mac では上書きする"""
    kept = []
    for i in range(3):
        (tmp_path / "x.json").write_text(str(i), "utf-8")
        kept.append(sidecar._set_aside(tmp_path / "x.json"))
    assert len(set(kept)) == 3 and [p.read_text("utf-8") for p in kept] == ["0", "1", "2"]


def test_is_running():
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert strips._is_running(child.pid) and strips._is_running(os.getpid())
    finally:
        child.communicate(b"\n", timeout=30)
    assert not strips._is_running(child.pid)
    assert not strips._is_running(10**30)


def test_decomposed_names_are_drawn_as_usual():
    """Mac のファイル名では、「が」が2文字に分かれていることがある"""
    font = contact_sheet._font(24)
    name = "がぎぐ_1"
    assert contact_sheet._fit(unicodedata.normalize("NFD", name), font, 1000) == name


@mac_only
def test_japanese_font_is_found():
    assert contact_sheet._font(24).getname()[0].startswith("Hiragino")


@mac_only
def test_data_folder(local_data):
    from filmscan135.app.paths import local_data as real
    assert real() == local_data and local_data.parts[-3:] == ("Library", "Application Support", "filmscan135")


@mac_only
def test_start_error_is_passed_as_is(monkeypatch):
    """引用符や改行のある文言を、スクリプトに埋め込まない"""
    import filmscan135.__main__ as m

    calls = []
    monkeypatch.setattr(m.subprocess, "run", lambda args, **_: calls.append(args))
    text = 'ImportError: "a" \\ \'b\'\n次の行'
    m._tell(text)
    assert calls[0][0] == "/usr/bin/osascript" and calls[0][-1] == text
