"""コンタクトシート: 書き出したコマを1枚に並べた画像(設計書8.3)。"""

from __future__ import annotations

import sys
import unicodedata
from collections.abc import Sequence
from functools import cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLUMNS = 6  # 36枚撮りが 6×6 になる
LONG_SIDE = 480  # 1コマの長辺 [px]。どのコマも同じにして、縦位置のコマだけが小さくならないようにする
_MARGIN, _GAP = 48, 28
_TITLE, _NAME = 40, 24  # 文字の大きさ
_TITLE_ROOM, _NAME_ROOM = 72, 38  # 文字のための高さ
_INK = 40
_FONTS = ("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",) if sys.platform == "darwin" else (
    "YuGothM.ttc", "meiryo.ttc", "msgothic.ttc")  # 日本語のファイル名を書ける、Mac と Windows の書体


def thumbnail(img: np.ndarray) -> np.ndarray:
    """0〜1 のポジを縮めた、8bitの画像"""
    h, w = img.shape
    k = LONG_SIDE / max(h, w)
    size = max(1, round(w * k)), max(1, round(h * k))
    small = cv2.resize(np.ascontiguousarray(img), size, interpolation=cv2.INTER_AREA)
    return (np.clip(small, 0, 1) * 255 + 0.5).astype(np.uint8)


def draw(title: str, frames: Sequence[tuple[str, np.ndarray]]) -> np.ndarray:
    """(名前, thumbnail の画像) を順に並べた、8bitの画像。行の高さは、その行でいちばん高いコマに合わせる"""
    columns = min(COLUMNS, len(frames))
    cell = max(x.shape[1] for _, x in frames)
    rows = [frames[i:i + columns] for i in range(0, len(frames), columns)]
    heights = [max(x.shape[0] for _, x in r) for r in rows]
    width = 2 * _MARGIN + columns * (cell + _GAP) - _GAP
    sheet = Image.new("L", (width, 2 * _MARGIN + _TITLE_ROOM + sum(heights) + len(rows) * (_NAME_ROOM + _GAP) - _GAP), 255)
    pen = ImageDraw.Draw(sheet)
    pen.text((_MARGIN, _MARGIN), _fit(title, _font(_TITLE), width - 2 * _MARGIN), _INK, _font(_TITLE))
    bottom = _MARGIN + _TITLE_ROOM
    for r, height in zip(rows, heights):
        bottom += height
        for i, (name, x) in enumerate(r):
            left = _MARGIN + i * (cell + _GAP)
            sheet.paste(Image.fromarray(x), (left + (cell - x.shape[1]) // 2, bottom - x.shape[0]))
            pen.text((left + cell / 2, bottom + 6), _fit(name, _font(_NAME), cell), _INK, _font(_NAME), anchor="ma")
        bottom += _NAME_ROOM + _GAP
    return np.asarray(sheet)


@cache
def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _fit(text: str, font: ImageFont.FreeTypeFont, width: float) -> str:
    """入りきらなければ、前を省く。写真のファイル名は、終わりの方の番号で見分けるため"""
    text = unicodedata.normalize("NFC", text)  # Mac のファイル名では、「が」が「か」と濁点に分かれていることがある
    if font.getlength(text) <= width:
        return text
    while text and font.getlength("…" + text) > width:
        text = text[1:]
    return "…" + text
