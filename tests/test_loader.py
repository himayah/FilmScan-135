"""読み込み(設計書4.1、11.1の「入力形式」)"""

import cv2
import numpy as np
import pillow_heif
import pytest
from PIL import Image, ImageCms

from filmscan135.core.exceptions import ImageLoadError
from filmscan135.imaging.constants import LUMA_P3, LUMA_SRGB
from filmscan135.imaging.loader import encoded_gray, load_image, load_rgb

RAMP16 = np.tile(np.linspace(2000, 60000, 150).astype(np.uint16), (100, 1))


def srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def renamed_icc(name: bytes) -> bytes:
    """sRGB のプロファイルの説明だけを、同じ長さで書き換えたもの"""
    icc = srgb_icc()
    for old in (b"sRGB", "sRGB".encode("utf-16-be")):
        icc = icc.replace(old, name if len(old) == 4 else name.decode().encode("utf-16-be"))
    return icc


@pytest.mark.parametrize("ext", ["tif", "png"])
def test_16bit_gray_is_not_white(tmp_path, ext):
    p = tmp_path / f"g.{ext}"
    Image.fromarray(RAMP16).save(p)
    rgb = load_rgb(p)
    assert rgb.dtype == np.uint8 and rgb.shape == (100, 150, 3)
    assert np.array_equal(rgb[..., 0], RAMP16 >> 8)


@pytest.mark.parametrize("ext", ["tif", "png"])
def test_16bit_color(tmp_path, ext):
    p = tmp_path / f"c.{ext}"
    cv2.imencode(f".{ext}", np.dstack([RAMP16] * 3))[1].tofile(p)
    assert np.abs(load_rgb(p)[..., 0].astype(int) - (RAMP16 >> 8)).max() <= 1


CORNER = {1: "左上", 3: "右下", 6: "右上", 8: "左下"}


def _white_corner(rgb):
    at = {"左上": rgb[5, 5], "右上": rgb[5, -6], "左下": rgb[-6, 5], "右下": rgb[-6, -6]}
    return [k for k, v in at.items() if v[0] > 127]


@pytest.mark.parametrize("orientation", CORNER)
@pytest.mark.parametrize("ext", ["jpg", "png", "tif"])
def test_exif_orientation(tmp_path, ext, orientation):
    a = np.zeros((100, 200, 3), np.uint8)
    a[:50, :100] = 255
    ex = Image.Exif()
    ex[0x0112] = orientation
    p = tmp_path / f"o.{ext}"
    Image.fromarray(a).save(p, exif=ex)
    rgb = load_rgb(p)
    assert rgb.shape[:2] == ((200, 100) if orientation in (6, 8) else (100, 200))
    assert _white_corner(rgb) == [CORNER[orientation]]


def test_heic_uses_orientation_of_library(tmp_path):
    a = np.zeros((128, 256, 3), np.uint8)
    a[:64, :128] = 255
    p = tmp_path / "写真.HEIC"  # 日本語と大文字の拡張子
    pillow_heif.from_pillow(Image.fromarray(a)).save(p, quality=95)
    rgb, luma = load_image(p)
    assert rgb.shape == pillow_heif.open_heif(str(p)).size[::-1] + (3,)
    assert _white_corner(rgb) == ["左上"]
    assert luma == LUMA_SRGB


def test_heic_with_odd_width(tmp_path):
    """行の後ろに詰め物が入る幅でも、斜めに崩れない"""
    a = np.zeros((90, 131, 3), np.uint8)
    a[:, 60:] = 200
    p = tmp_path / "a.heic"
    pillow_heif.from_pillow(Image.fromarray(a)).save(p, quality=95)
    rgb = load_rgb(p)
    assert rgb.shape == (90, 131, 3)
    assert rgb[:, :50].max() < 60 and rgb[:, 70:].min() > 140


@pytest.mark.parametrize("mode", ["L", "LA", "1", "RGBA", "P", "CMYK"])
def test_other_modes(tmp_path, mode):
    p = tmp_path / ("a.tif" if mode == "CMYK" else "a.png")
    im = Image.new("RGB", (40, 30), (204, 204, 204))  # 204は、減色しても変わらない値
    im.convert(mode).save(p)
    rgb, luma = load_image(p)
    assert rgb.shape == (30, 40, 3) and rgb.dtype == np.uint8 and luma == LUMA_SRGB
    if mode != "1":
        assert np.abs(rgb.astype(int) - 204).max() <= 3


def test_icc_profiles(tmp_path):
    im = Image.new("RGB", (40, 30), (180, 90, 60))

    def load(icc):
        im.save(tmp_path / "i.png", icc_profile=icc)
        rgb, luma = load_image(tmp_path / "i.png")
        return rgb[0, 0].tolist(), luma

    assert load(None) == ([180, 90, 60], LUMA_SRGB)
    assert load(srgb_icc()) == ([180, 90, 60], LUMA_SRGB)
    value, luma = load(renamed_icc(b"ABCD"))  # sRGB へ変換される(中身は同じなので、値はほぼ変わらない)
    assert np.abs(np.array(value) - [180, 90, 60]).max() <= 2 and luma == LUMA_SRGB


def test_gray_with_icc(tmp_path):
    """グレー画像のプロファイルは使わない。使うと、色の変換でエラーになる"""
    p = tmp_path / "g.jpg"
    Image.fromarray((RAMP16 >> 8).astype(np.uint8)).save(p, icc_profile=renamed_icc(b"ABCD"), quality=95)
    rgb, luma = load_image(p)
    assert rgb[50, 0, 0] < 20 and rgb[50, -1, 0] > 220 and luma == LUMA_SRGB


def test_japanese_path(tmp_path):
    d = tmp_path / "現像 2026年"
    d.mkdir()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(d / "一枚目.png")
    assert load_rgb(d / "一枚目.png")[0, 0].tolist() == [10, 20, 30]


@pytest.mark.parametrize("name", ["a.jpg", "a.heic", "a.png", "a.tif"])
def test_broken_file(tmp_path, name):
    (tmp_path / name).write_bytes(b"this is not an image")
    with pytest.raises(ImageLoadError) as e:
        load_image(tmp_path / name)
    assert name in str(e.value)
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "ない.jpg")


def test_truncated_jpeg(tmp_path):
    p = tmp_path / "t.jpg"
    noise = np.random.default_rng(0).integers(0, 256, (300, 400, 3), np.uint8)
    Image.fromarray(noise).save(p)
    p.write_bytes(p.read_bytes()[:20000])
    with pytest.raises(ImageLoadError):
        load_image(p)


def test_encoded_gray():
    """検出に使うのは符号化グレー(線形輝度ではない)"""
    rgb = np.array([[[200, 100, 50]]], np.uint8)
    assert encoded_gray(rgb)[0, 0] == round(0.299 * 200 + 0.587 * 100 + 0.114 * 50)


def test_p3_coefficients_are_normalized():
    assert sum(LUMA_P3) == pytest.approx(1, abs=2e-4) and sum(LUMA_SRGB) == pytest.approx(1, abs=2e-4)
