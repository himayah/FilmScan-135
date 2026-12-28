"""保存(設計書8.2、11.1)"""

import io
import os

import numpy as np
import pytest
from PIL import Image, ImageCms

from filmscan135.core.exceptions import SaveError
from filmscan135.core.models import RollSettings
from filmscan135.imaging import saver
from filmscan135.imaging.saver import gray_profile, save, taken_at

RAMP = np.tile(np.linspace(0, 1, 512, dtype=np.float32), (64, 1))
TAKEN = "2026:12:20 10:11:12"


@pytest.fixture
def src(tmp_path):
    """撮影日時のほかに、位置と機種名を持つ写真"""
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = "メーカー", "機種"
    ex.get_ifd(0x8769)[0x9003] = TAKEN
    ex.get_ifd(0x8825).update({1: "N", 2: (35.0, 40.0, 0.0)})
    p = tmp_path / "写真 フォルダ" / "元の写真.jpg"
    p.parent.mkdir()
    Image.new("RGB", (32, 32)).save(p, exif=ex)
    with Image.open(p) as im:
        assert im.getexif().get_ifd(0x8825)  # この試験が、位置情報のある写真を作れていること
    return p


def settings(fmt="jpeg", conflict="suffix", **k):
    return RollSettings(output_format=fmt, on_conflict=conflict, **k)


def leftovers(folder):
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.parametrize("fmt, ext, mode", [("jpeg", "jpg", "L"), ("tiff", "tif", "I;16")])
def test_formats(src, fmt, ext, mode):
    dst = src.parent / "positive" / f"日本語 名前_positive.{ext}"  # フォルダは、なければ作る
    assert save(RAMP, src, dst, settings(fmt)) == dst
    assert leftovers(dst.parent) == [dst.name]
    with Image.open(dst) as im:
        x = np.asarray(im)
        assert im.mode == mode
        assert ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"]))).strip() \
            == "Gray sRGB TRC"
        ex = im.getexif()
        assert ex[0x0132] == TAKEN
        assert fmt == "tiff" or ex.get_ifd(0x8769)[0x9003] == TAKEN
        assert not ex.get_ifd(0x8825)
        assert 0x010F not in ex and 0x0110 not in ex
        if fmt == "tiff":
            assert im.info["compression"] == "tiff_adobe_deflate"
    top = 255 if fmt == "jpeg" else 65535
    assert np.abs(x[32] / top - RAMP[32]).max() < (0.01 if fmt == "jpeg" else 1e-4)
    assert "機種".encode() not in dst.read_bytes()


def test_8bit_tiff(src):
    p = save(RAMP, src, src.parent / "a.tif", settings("tiff", tiff_bit_depth=8))
    with Image.open(p) as im:
        assert im.mode == "L"


def test_profile_keeps_srgb_values():
    im = Image.fromarray(np.arange(256, dtype=np.uint8)[None])
    gray = ImageCms.ImageCmsProfile(io.BytesIO(gray_profile()))
    rgb = ImageCms.profileToProfile(im, gray, ImageCms.createProfile("sRGB"), outputMode="RGB")
    assert np.abs(np.asarray(rgb)[0].astype(int) - np.arange(256)[:, None]).max() <= 1


def test_photo_without_a_date(tmp_path):
    p = tmp_path / "a.png"
    Image.new("L", (8, 8)).save(p)
    assert taken_at(p) is None
    out = save(RAMP, p, tmp_path / "b.jpg", settings())
    with Image.open(out) as im:
        assert not im.getexif()
    p.write_bytes(b"broken")
    assert taken_at(p) is None  # 日時が読めないだけで、書き出しを止めない


def test_date_with_padding(tmp_path):
    """文字列の終わりの0や空白が付いた日時。そのまま写さない"""
    for value, wanted in ((TAKEN + " ", TAKEN), ("    ", None)):
        ex = Image.Exif()
        ex.get_ifd(0x8769)[0x9003] = value
        p = tmp_path / "a.jpg"
        Image.new("L", (8, 8)).save(p, exif=ex)
        assert taken_at(p) == wanted


def test_conflicts(src):
    dst = src.parent / "a_positive.jpg"
    dst.write_bytes(b"old")
    assert save(RAMP, src, dst, settings(conflict="skip")) is None
    assert dst.read_bytes() == b"old"
    assert save(RAMP, src, dst, settings()).name == "a_positive_2.jpg"
    assert save(RAMP, src, dst, settings()).name == "a_positive_3.jpg"
    assert dst.read_bytes() == b"old"
    assert save(RAMP, src, dst, settings(conflict="overwrite")) == dst
    assert dst.read_bytes() != b"old"
    with pytest.raises(ValueError):
        save(RAMP, src, dst, settings(conflict="?"))


@pytest.mark.parametrize("fmt", ["jpeg", "tiff"])
@pytest.mark.parametrize("where", ["書き込み", "置き換え"])
def test_interrupted_write_leaves_the_old_file(src, monkeypatch, where, fmt):
    folder = src.parent / "out"
    folder.mkdir()
    dst = folder / "a"
    dst.write_bytes(b"old")

    def fail(*args, **kwargs):
        if where == "書き込み":
            args[1].write_bytes(b"half")  # 途中まで書いて、容量が尽きた
        raise OSError(28, "容量不足")

    monkeypatch.setattr(*((Image.Image, "save") if where == "書き込み" else (saver.os, "replace")), fail)
    with pytest.raises(SaveError):
        save(RAMP, src, dst, settings(fmt, "overwrite"))
    assert leftovers(folder) == ["a"] and dst.read_bytes() == b"old"


def test_cancel_before_replacing(src):
    folder = src.parent / "out"
    assert save(RAMP, src, folder / "a.jpg", settings(), cancelled=lambda: True) is None
    assert leftovers(folder) == []


def test_cannot_write(src):
    with pytest.raises(SaveError):  # ファイルの下には、フォルダを作れない
        save(RAMP, src, src / "sub" / "a.jpg", settings())
    assert os.path.getsize(src) > 0
