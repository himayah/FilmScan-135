"""ポジ画像の保存(設計書8.2)。"""

from __future__ import annotations

import logging
import os
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image

from ..core.exceptions import SaveError
from ..core.models import RollSettings
from .loader import HEIF_SUFFIXES

log = logging.getLogger(__name__)

EXTENSIONS = {"jpeg": ".jpg", "tiff": ".tif"}
ON_CONFLICT = ("suffix", "overwrite", "skip")

_EXIF_IFD, _DATE_TAKEN, _DATE_TIME = 0x8769, 0x9003, 0x0132


def gray_profile() -> bytes:
    """sRGB と同じ階調曲線の、グレースケール用ICCプロファイル(v2)"""
    x = np.arange(1024) / 1023
    y = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    name = b"Gray sRGB TRC\0"
    white = [round(v * 65536) for v in (0.9642, 1.0, 0.8249)]  # D50
    tags = [
        (b"desc", b"desc" + bytes(4) + struct.pack(">I", len(name)) + name + bytes(78)),
        (b"wtpt", b"XYZ " + bytes(4) + struct.pack(">3i", *white)),
        (b"kTRC", b"curv" + bytes(4) + struct.pack(">I", len(y)) + np.round(y * 65535).astype(">u2").tobytes()),
        (b"cprt", b"text" + bytes(4) + b"CC0\0"),
    ]
    offset = 128 + 4 + 12 * len(tags)
    table, body = struct.pack(">I", len(tags)), b""
    for key, data in tags:
        data += bytes(-len(data) % 4)
        table += key + struct.pack(">2I", offset + len(body), len(data))
        body += data
    header = struct.pack(
        ">I4sI4s4s4s6H4sI4s4s4s8sI3i",
        offset + len(body), bytes(4), 0x02100000, b"mntr", b"GRAY", b"XYZ ", 2026, 1, 1, 0, 0, 0,
        b"acsp", 0, bytes(4), bytes(4), bytes(4), bytes(8), 0, *white,
    ) + bytes(48)
    return header + table + body


def taken_at(path: Path) -> str | None:
    """元の写真の撮影日時。ほかの情報(位置、機種名など)は読み出さない。なければ None"""
    path = Path(path)
    try:
        exif = Image.Exif()
        if path.suffix.lower() in HEIF_SUFFIXES:
            exif.load(pillow_heif.open_heif(str(path)).info.get("exif") or b"")
            value = exif.get_ifd(_EXIF_IFD).get(_DATE_TAKEN)
        else:
            with Image.open(path) as im:
                exif = im.getexif()
                value = exif.get_ifd(_EXIF_IFD).get(_DATE_TAKEN)
    except Exception as ex:  # 日時が読めないだけで、書き出しを止めない
        log.warning("%s 撮影日時を読めない: %s: %s", path.name, type(ex).__name__, ex)
        return None
    value = value.strip("\0 ") if isinstance(value, str) else ""
    return value or None


def destination(dst: Path, on_conflict: str) -> Path | None:
    """同じ名前のファイルがあるときの、実際の保存先。None=スキップ"""
    if on_conflict not in ON_CONFLICT:
        raise ValueError(f"on_conflict: {on_conflict}")
    if on_conflict == "overwrite" or not dst.exists():
        return dst
    if on_conflict == "skip":
        return None
    n = 2
    while (p := dst.with_name(f"{dst.stem}_{n}{dst.suffix}")).exists():
        n += 1
    return p


def save(img: np.ndarray, src: Path, dst: Path, r: RollSettings, cancelled=lambda: False) -> Path | None:
    """0〜1 のポジを保存し、保存したパスを返す。None=スキップ、または中止。

    一時ファイルに書いてから置き換えるので、途中で止まっても壊れた画像は残らない。
    cancelled は、置き換える直前にもう一度調べる
    """
    if r.output_format not in EXTENSIONS:
        raise ValueError(f"output_format: {r.output_format}")
    exif = Image.Exif()
    if taken := taken_at(src):
        exif[_DATE_TIME] = taken
        if r.output_format == "jpeg":  # TIFF では、Pillow がこちらを書かない
            exif.get_ifd(_EXIF_IFD)[_DATE_TAKEN] = taken
    common = dict(icc_profile=gray_profile(), exif=exif)
    x = np.clip(img, 0, 1)

    def write(part: Path) -> None:
        if r.output_format == "jpeg":
            Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(part, "JPEG", quality=r.jpeg_quality, **common)
        else:
            kind, top = (np.uint16, 65535) if r.tiff_bit_depth == 16 else (np.uint8, 255)
            Image.fromarray((x * top + 0.5).astype(kind)).save(part, "TIFF", compression="tiff_adobe_deflate", **common)

    return _replace(dst, r.on_conflict, write, cancelled)


def save_sheet(img: np.ndarray, dst: Path, on_conflict: str, quality: int) -> Path | None:
    """8bitのコンタクトシートを、JPEGで保存する"""
    return _replace(dst, on_conflict, lambda part: Image.fromarray(img).save(part, "JPEG", quality=quality,
                                                                            icc_profile=gray_profile()))


def _replace(dst: Path, on_conflict: str, write: Callable[[Path], None], cancelled=lambda: False) -> Path | None:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        target = destination(dst, on_conflict)
        if target is None:
            return None
        part = target.with_name(target.name + ".part")
        try:
            write(part)
            if cancelled():
                return None
            os.replace(part, target)
            return target
        finally:
            part.unlink(missing_ok=True)
    except OSError as ex:
        raise SaveError(f"{dst}: {type(ex).__name__}: {ex}") from ex
