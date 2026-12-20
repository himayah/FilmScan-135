"""loader.pyとheif_support.pyが共有する型・ユーティリティ（循環import回避のため分離）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

# EXIF Orientationタグ(0x0112)の値ごとの変換（PIL.ImageOps.exif_transpose()と同じ定義）。
# (フリップ軸, 90度回転の回数(反時計回り))。フリップは回転の前に適用する。
_EXIF_ORIENTATION_TRANSFORMS = {
    1: (None, 0),
    2: (1, 0),  # 左右反転
    3: (None, 2),  # 180度回転
    4: (0, 0),  # 上下反転
    5: (0, 1),  # 上下反転 + 反時計回りに90度
    6: (None, 3),  # 時計回りに90度 = 反時計回りに270度
    7: (1, 1),  # 左右反転 + 反時計回りに90度
    8: (None, 1),  # 反時計回りに90度
}

#: ビット深度ごとの最大値（詳細設計書 5.1.2節の正規化で用いる）。
BIT_DEPTH_MAX_VALUE = {8: 255, 10: 1023, 12: 4095, 16: 65535}


@dataclass(frozen=True)
class LoadedImage:
    pixels: np.ndarray  # shape=(H, W, C)。dtype=float32、値域[0,1]（5.1.2節）
    bit_depth: int  # 元ファイルのビット深度(8, 10, 12, 16のいずれか)
    color_space: str
    icc_profile: Optional[bytes]
    has_hdr_gain_map: bool
    source_path: Path
    file_size_bytes: int
    file_mtime: float


def normalize_to_float01(pixels: np.ndarray, bit_depth: int) -> np.ndarray:
    """5.1.2節：整数型画素配列をfloat32・値域[0,1]へ正規化する。"""
    max_value = BIT_DEPTH_MAX_VALUE.get(bit_depth)
    if max_value is None:
        # 未知のビット深度は配列自体のdtype上限から推定する。
        if np.issubdtype(pixels.dtype, np.integer):
            max_value = float(np.iinfo(pixels.dtype).max)
        else:
            max_value = 1.0
    return pixels.astype(np.float32) / np.float32(max_value)


def apply_exif_orientation(array: np.ndarray, exif_bytes: Optional[bytes]) -> np.ndarray:
    """Pillowの``ImageOps.exif_transpose()``が使えない（PillowがImageとして正しく表現
    できない高ビット深度配列等の）場合に、numpy配列へ直接EXIF方向補正を適用する。
    heif_support.pyとloader.pyの双方で用いるため共通化する。"""
    if not exif_bytes:
        return array

    exif = Image.Exif()
    try:
        exif.load(exif_bytes)
    except Exception:  # noqa: BLE001
        return array

    orientation = exif.get(0x0112, 1)
    flip_axis, rotations = _EXIF_ORIENTATION_TRANSFORMS.get(orientation, (None, 0))

    if flip_axis is not None:
        array = np.flip(array, axis=flip_axis)
    if rotations:
        array = np.rot90(array, k=rotations)

    return np.ascontiguousarray(array)
