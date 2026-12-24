"""四辺の正解を、目で見て記録する(設計書11.3)。

    python tools/annotate.py 写真のフォルダ [--out 正解.json] [--redo IMG_0001.HEIC ...]

送り穴だけを使って傾きを直した帯を表示する。検出した枠は出さない(正解が検出結果に引きずられるため)。
辺ごとに、だいたいの位置をクリックして拡大し、縁の上をもう一度クリックする。縁の線の上ならどこでもよい。
1コマ終わるごとに保存し、次に起動したときは続きから始まる。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from common import EDGES, TRUTH_NAME, TruthError, draw_text, image_files, load_truth, save_truth

from filmscan135.core.exceptions import FilmScanError
from filmscan135.core.models import FilmMap
from filmscan135.imaging.lattice import film_to_px, fit_lattice, px_to_film, resample
from filmscan135.imaging.loader import encoded_gray, load_rgb
from filmscan135.imaging.strip import V0, V1, u_range

WINDOW = "annotate"
HEADER = 64  # 説明を書く、上の帯の高さ [px]
ZOOM_MM = (8.0, 5.0)  # 拡大して見せる範囲
NAMES = {"L": "左の辺", "R": "右の辺", "T": "上の辺", "B": "下の辺"}
MARK, CURSOR = (255, 200, 0), (0, 220, 255)  # BGR
KEY_ESC, KEYS_ENTER = 27, (13, 10, 32)


@dataclass(frozen=True)
class View:
    """表示している範囲。フィルム座標 [mm] と窓の画素を対応させる"""

    u0: float
    v0: float
    ppm: float
    size: tuple[int, int]  # 幅、高さ。説明の帯は含まない

    def to_film(self, x: float, y: float) -> tuple[float, float]:
        return self.u0 + (x + 0.5) / self.ppm, self.v0 + (y - HEADER + 0.5) / self.ppm

    def to_window(self, u: float, v: float) -> tuple[int, int]:
        return round((u - self.u0) * self.ppm - 0.5), round((v - self.v0) * self.ppm - 0.5) + HEADER

    def contains(self, x: float, y: float) -> bool:
        return 0 <= x < self.size[0] and HEADER <= y < HEADER + self.size[1]


class Annotator:
    """1コマ分の状態。窓には触らない"""

    def __init__(self, gray: np.ndarray, m: FilmMap, window: tuple[int, int] = (1400, 860)):
        self.gray, self.map, self.window = gray, m, window
        self.marks: dict[str, tuple[float, float] | None] = {}  # 元画像の画素。None=読めない
        u0, u1 = u_range(m, gray.shape)
        ppm = min(window[0] / (u1 - u0), window[1] / (V1 - V0))
        self.overview = View(u0, V0, ppm, (round((u1 - u0) * ppm), round((V1 - V0) * ppm)))
        self.view = self.overview
        self._picture: np.ndarray | None = None  # 全体の画像。作るのに時間がかかるので、使い回す
        self._base: np.ndarray | None = None  # 印と説明まで描いた、今の画面

    @property
    def edge(self) -> str | None:
        """次に記録する辺。None=4辺とも終わった"""
        return next((k for k in EDGES if k not in self.marks), None)

    @property
    def zoomed(self) -> bool:
        return self.view is not self.overview

    def _show(self, view: View) -> None:
        self.view, self._base = view, None

    def click(self, x: float, y: float) -> None:
        if self.edge is None or not self.view.contains(x, y):
            return
        u, v = self.view.to_film(x, y)
        if not self.zoomed:
            ppm = min(self.window[0] / ZOOM_MM[0], self.window[1] / ZOOM_MM[1])
            w, h = (round(mm * ppm) for mm in ZOOM_MM)
            self._show(View(u - w / ppm / 2, v - h / ppm / 2, ppm, (w, h)))
            return
        px, py = film_to_px(self.map, [[u, v]])[0]
        if 0 <= px <= self.gray.shape[1] - 1 and 0 <= py <= self.gray.shape[0] - 1:  # 写真の外は記録しない
            self.marks[self.edge] = (round(float(px), 2), round(float(py), 2))
            self._show(self.overview)

    def skip(self) -> None:
        if self.edge is not None:
            self.marks[self.edge] = None
            self._show(self.overview)

    def undo(self) -> None:
        """拡大していればやめる。していなければ、最後に記録した辺を消す"""
        if not self.zoomed and self.marks:
            self.marks.popitem()
        self._show(self.overview)

    def image(self, title: str = "", cursor: tuple[int, int] | None = None) -> np.ndarray:
        if self._base is None:
            self._base = self._render(title)
        img = self._base
        if self.zoomed and cursor and self.view.contains(*cursor):  # 縁と平行な線で、合わせやすくする
            img = img.copy()
            x, y = cursor
            a, b = ((x, HEADER), (x, len(img))) if self.edge in "LR" else ((0, y), (img.shape[1], y))
            cv2.line(img, a, b, CURSOR, 1)
        return img

    def _strip(self, view: View) -> np.ndarray:
        """まっすぐに直し、見やすい濃さにした画像"""
        fine = 1 if view is not self.overview else 2  # 全体は、細かく展開してから平均して縮める
        w, h = view.size
        g = resample(self.gray, self.map, view.u0, view.u0 + w / view.ppm, view.v0, view.v0 + h / view.ppm,
                     view.ppm * fine)
        ln = np.log(np.maximum(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32), 3))
        seen = ln[ln > np.log(3.5)]
        lo, hi = np.percentile(seen, [1, 99]) if len(seen) else (0, 1)
        return np.uint8(np.clip((ln - lo) / max(hi - lo, 0.05), 0, 1) * 255)

    def _render(self, title: str) -> np.ndarray:
        view = self.view
        if self.zoomed:
            picture = self._strip(view)
        else:
            if self._picture is None:
                self._picture = self._strip(view)
            picture = self._picture
        w, h = view.size
        img = np.zeros((h + HEADER, w, 3), np.uint8)
        img[HEADER:] = picture[..., None]
        for p in self.marks.values():
            if p is not None:
                at = view.to_window(*px_to_film(self.map, p)[0])
                cv2.drawMarker(img, at, MARK, cv2.MARKER_CROSS, 24, 2)
        return draw_text(img, (8, 6), f"{title}  {self._guide()}", 20)

    def _guide(self) -> str:
        done = "  ".join(f"{NAMES[k]}:{'読めない' if p is None else '済'}" for k, p in self.marks.items())
        if self.edge is None:
            return f"{done}\nEnter: 保存して次のコマへ   Z: 1つ戻す   Q: 終了"
        if self.zoomed:
            return f"【{NAMES[self.edge]}】 縁の線の上をクリック\n右クリックかZ: 拡大をやめる   N: 読めない   Q: 終了"
        return (f"【{NAMES[self.edge]}】 だいたいの位置をクリックして拡大   {done}\n"
                "N: 読めない   Z: 1つ戻す   Q: 終了")


def annotate(a: Annotator, title: str) -> bool:
    """1コマを記録する。終えたら True、途中で終了したら False"""
    cursor = [None]

    def on_mouse(event, x, y, *_):
        cursor[0] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            a.click(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN and a.zoomed:
            a.undo()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, a.image(title, cursor[0]))
        key = cv2.waitKey(20) & 0xFF
        if key in map(ord, "qQ") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if key in map(ord, "nN"):
            a.skip()
        elif key in (*map(ord, "zZ"), KEY_ESC):
            a.undo()
        elif key in KEYS_ENTER and a.edge is None:
            return True


def run(folder: Path, out: Path, redo: list[str], window: tuple[int, int]) -> int:
    paths = image_files(folder)
    if not paths:
        print("写真が見つかりません:", folder)
        return 1
    unknown = set(redo) - {p.name for p in paths}
    if unknown:
        print("--redo のファイルがありません:", ", ".join(sorted(unknown)))
        return 1
    frames = load_truth(out)
    todo = [p for p in paths if p.name in redo or not all(k in frames.get(p.name, {}) for k in EDGES)]
    print(f"{len(paths)}枚のうち、残り{len(todo)}枚。保存先: {out}")
    for i, p in enumerate(todo, 1):
        try:
            gray = encoded_gray(load_rgb(p))
            m, _ = fit_lattice(gray)
        except FilmScanError as ex:
            print(f"{p.name}: {ex.user_message}。飛ばします")
            continue
        a = Annotator(gray, m, window)
        if not annotate(a, f"{p.name} ({i}/{len(todo)})"):
            print("終了しました。途中のコマは保存していません")
            break
        frames[p.name] = {"size": [gray.shape[1], gray.shape[0]], **a.marks}
        save_truth(out, frames)
    else:
        print("すべて終わりました")
    cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="四辺の正解を、目で見て記録する")
    ap.add_argument("folder", type=Path, help="写真のフォルダ")
    ap.add_argument("--out", type=Path, help=f"保存先(既定は 写真のフォルダの {TRUTH_NAME})")
    ap.add_argument("--redo", nargs="+", default=[], metavar="ファイル名", help="記録し直す写真")
    ap.add_argument("--window", type=int, nargs=2, default=(1400, 860), metavar=("幅", "高さ"), help="窓の大きさ")
    a = ap.parse_args(argv)
    if not a.folder.is_dir():
        ap.error(f"フォルダがありません: {a.folder}")
    try:
        return run(a.folder, a.out or a.folder / TRUTH_NAME, a.redo, tuple(a.window))
    except TruthError as ex:  # 読めない記録を上書きしない
        print(ex)
        return 1


if __name__ == "__main__":
    sys.exit(main())
