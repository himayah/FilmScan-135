"""画像の読み込み(設計書4.1)。"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageCms, ImageOps

from ..core.exceptions import ImageLoadError
from .constants import LUMA_P3, LUMA_SRGB

HEIF_SUFFIXES = (".heic", ".heif")
SUFFIXES = (*HEIF_SUFFIXES, ".jpg", ".jpeg", ".png", ".tif", ".tiff")

Luma = tuple[float, float, float]

log = logging.getLogger(__name__)
_EXIF_IFD, _FOCAL_35MM = 0x8769, 0xA405  # EXIF の番号


def natural_key(name: str) -> list:
    """自然順(IMG_9 の次が IMG_10)。大文字と小文字は区別しない"""
    return [(0, int(x), "") if x.isdecimal() else (1, 0, x) for x in re.split(r"(\d+)", name.casefold())]


def list_images(folder: Path) -> list[Path]:
    """フォルダの直下にある写真。サブフォルダは見ない(1章)"""
    # ._ で始まるのは、Mac が USBメモリなどに作る付属のファイル。拡張子は写真と同じでも、画像ではない
    files = [p for p in Path(folder).iterdir()
             if p.suffix.lower() in SUFFIXES and not p.name.startswith("._") and p.is_file()]
    return sorted(files, key=lambda p: (natural_key(p.name), p.name))


def load_image(path: Path) -> tuple[np.ndarray, Luma]:
    """8bit RGB の配列と、線形輝度を求めるときの係数を返す。読めなければ ImageLoadError。"""
    path = Path(path)
    try:
        im, icc = _open_heif(path) if path.suffix.lower() in HEIF_SUFFIXES else _open_other(path)
        return _to_rgb(im, icc)
    except Exception as ex:  # 壊れたファイルでは、ライブラリからさまざまな例外が出る
        raise ImageLoadError(f"{path.name}: {type(ex).__name__}: {ex}") from ex


def load_rgb(path: Path) -> np.ndarray:
    return load_image(path)[0]


def focal_35mm(path: Path) -> float | None:
    """焦点距離を35mm判に換算した値 [mm](EXIF)。記録がないか、読めなければ None"""
    path = Path(path)
    try:
        if path.suffix.lower() in HEIF_SUFFIXES:
            exif = Image.Exif()
            exif.load(pillow_heif.open_heif(str(path)).info.get("exif") or b"")
            found = exif.get_ifd(_EXIF_IFD)
        else:
            with Image.open(path) as im:
                found = im.getexif().get_ifd(_EXIF_IFD)  # TIFF では、ファイルを閉じると読めない
        value = float(found.get(_FOCAL_35MM) or 0)
    except Exception as ex:  # 壊れた記録では、ライブラリからさまざまな例外が出る。なくても処理できる
        log.warning("%s 焦点距離を読めない: %s: %s", path.name, type(ex).__name__, ex)
        return None
    return value if 8 <= value <= 300 else None


def encoded_gray(rgb: np.ndarray) -> np.ndarray:
    """符号化グレー。送り穴と枠の検出に使う。濃度と階調には使わない(4.1)"""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _open_heif(path: Path) -> tuple[Image.Image, bytes | None]:
    # 向きは、ライブラリが返したまま使う。回転済みの画像を返すことがあり、足すと二重になる
    h = pillow_heif.open_heif(str(path), convert_hdr_to_8bit=True)
    return Image.frombytes(h.mode, h.size, h.data, "raw", h.mode, h.stride), h.info.get("icc_profile")


def _open_other(path: Path) -> tuple[Image.Image, bytes | None]:
    with Image.open(path) as src:
        icc = src.info.get("icc_profile")
        im = ImageOps.exif_transpose(src)
        im.load()
    if im.mode.startswith("I"):  # 16bitグレー。convert("RGB") だけでは255で切られ、真っ白になる
        im = Image.fromarray(np.clip(np.asarray(im).astype(np.int64) >> 8, 0, 255).astype(np.uint8))
    if im.mode in ("1", "L", "LA"):  # グレーのプロファイルは RGB の変換に使えない
        icc = None
    return im, icc


def _to_rgb(im: Image.Image, icc: bytes | None) -> tuple[np.ndarray, Luma]:
    im = im.convert("RGB")
    if icc:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        name = ImageCms.getProfileDescription(profile)
        if "Display P3" in name:
            return np.asarray(im), LUMA_P3
        # CMYK などのプロファイルも、RGB に直した後では使えない
        if "sRGB" not in name and profile.profile.xcolor_space.strip() == "RGB":
            im = ImageCms.profileToProfile(im, profile, ImageCms.createProfile("sRGB"))
    return np.asarray(im), LUMA_SRGB
