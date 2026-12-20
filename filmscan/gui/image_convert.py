"""float32[0,1]のnumpy配列をQt表示用に変換するヘルパー（GUI層専用のユーティリティ）。"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage, QPixmap


def pixels_to_qpixmap(pixels: np.ndarray) -> QPixmap:
    """pixelsはfloat32・値域[0,1]・shape=(H, W, 3)のRGB配列であることを前提とする。"""
    array_u8 = np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)
    array_u8 = np.ascontiguousarray(array_u8)
    h, w, _ = array_u8.shape
    image = QImage(array_u8.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    # QImageはarray_u8のバッファを参照しているだけなので、コピーして寿命を独立させる。
    return QPixmap.fromImage(image.copy())
