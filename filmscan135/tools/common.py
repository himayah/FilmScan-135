"""annotate.py と overlay.py の共通部分。アプリ本体からは使わない。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from filmscan135.imaging.loader import SUFFIXES

EDGES = "LRTB"
TRUTH_NAME = "正解.json"
FONTS = ("YuGothM.ttc", "meiryo.ttc", "msgothic.ttc")


class TruthError(Exception):
    pass


def image_files(folder: Path) -> list[Path]:
    """フォルダの直下の写真。サブフォルダは見ない"""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)


def load_truth(path: Path) -> dict[str, dict]:
    """ファイル名 → {"size": [幅, 高さ], "L": [x, y] または null, ...}。位置は元画像の画素。

    null は「読めない」。4辺がそろっていない項目は、記録の途中
    """
    if not Path(path).exists():
        return {}
    try:
        frames = json.loads(Path(path).read_text("utf8"))["frames"]
        for name, f in frames.items():
            w, h = f["size"]
            for k in EDGES:
                if f.get(k) is not None:
                    x, y = f[k]
                    if not (0 <= x < w and 0 <= y < h):
                        raise ValueError(f"{name} の {k} が写真の外")
    except (ValueError, KeyError, TypeError, AttributeError) as ex:
        raise TruthError(f"{path} を読めません: {type(ex).__name__}: {ex}") from ex
    return frames


def save_truth(path: Path, frames: dict[str, dict]) -> None:
    text = json.dumps({"schema_version": 1, "app": "filmscan135-annotate", "frames": frames},
                      ensure_ascii=False, indent=1)
    part = Path(f"{path}.part")
    part.write_text(text, "utf8")
    os.replace(part, path)


def draw_text(bgr: np.ndarray, xy: tuple[int, int], text: str, size: int = 20,
              color: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """日本語の文字を黒い縁取りで描いた画像を返す(OpenCV は日本語を描けない)。color は RGB"""
    for name in FONTS:
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size)
    im = Image.fromarray(bgr[..., ::-1])
    ImageDraw.Draw(im).multiline_text(xy, text, color, font, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)[..., ::-1].copy()
