"""四辺の正解を、目で見て記録する(設計書11.3)。

    python tools/annotate.py 写真のフォルダ [--out 正解.json] [--redo IMG_0001.HEIC ...]
    python tools/annotate.py 写真のフォルダ --review [IMG_0001.HEIC ...] [--from IMG_0010.HEIC]

送り穴だけを使って傾きを直した帯を表示する。検出した枠は出さない(正解が検出結果に引きずられるため)。
辺ごとに、だいたいの位置をクリックして拡大し、縁の上をもう一度クリックする。縁の線の上ならどこでもよい。
1コマ終わるごとに保存し、次に起動したときは続きから始まる。
--review は、前の記録を1コマずつ見直す。直す辺だけを選んで記録し直せる。前の記録は「正解_見直し前.json」に残す。
--half は、ハーフ判のフォルダ。全体が写っているコマを、帯の左から順に記録する(ファイル名で指定すると、その写真の全コマ)。
記録したときと大きさの違う写真は、前の記録の位置が合わないので、見直さずに飛ばす(--redo で記録し直す)。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from common import EDGES, TRUTH_NAME, TruthError, draw_text, load_truth, save_truth

from filmscan135.core.exceptions import FilmScanError
from filmscan135.core.models import FilmMap, FrameFormat
from filmscan135.imaging.constants import FULL, HALF
from filmscan135.imaging.lattice import film_to_px, fit_lattice, px_to_film, resample
from filmscan135.imaging.loader import encoded_gray, list_images, load_rgb
from filmscan135.imaging.names import split_name
from filmscan135.imaging.pipeline import analyze_photo
from filmscan135.imaging.strip import V0, V1, u_range

WINDOW = "annotate"
HEADER = 64  # 説明を書く、上の帯の高さ [px]
ZOOM_MM = (8.0, 5.0)  # 拡大して見せる範囲
NAMES = {"L": "左の辺", "R": "右の辺", "T": "上の辺", "B": "下の辺"}
MARK, CURSOR, OLD = (255, 200, 0), (0, 220, 255), (80, 80, 255)  # BGR
BOOST = (None, 0.12, 0.04)  # 濃淡の強調。白から黒までの明るさの差(自然対数)。None=強調しない
BOOST_BLUR, BOOST_SMOOTH = 0.04, 0.75  # 強調するとき、粒子をならす幅と、照明のむらを測る幅 [mm]
HOLE_STEP = 0.15  # 中央値よりこれ以上明るい所は送り穴とみなす(自然対数)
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
        self.boost = 0  # BOOST の番号
        self._old: tuple[str, tuple[float, float] | None] | None = None  # 記録し直している辺と、前の記録
        self._history: list[dict[str, tuple[float, float] | None]] = []  # 記録を変える前の marks。古い順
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
            self._zoom(u, v)
            return
        px, py = film_to_px(self.map, [[u, v]])[0]
        if 0 <= px <= self.gray.shape[1] - 1 and 0 <= py <= self.gray.shape[0] - 1:  # 写真の外は記録しない
            self._record((round(float(px), 2), round(float(py), 2)))

    def _zoom(self, u: float, v: float) -> None:
        ppm = min(self.window[0] / ZOOM_MM[0], self.window[1] / ZOOM_MM[1])
        w, h = (round(mm * ppm) for mm in ZOOM_MM)
        self._show(View(u - w / ppm / 2, v - h / ppm / 2, ppm, (w, h)))

    def _record(self, p: tuple[float, float] | None) -> None:
        if self._old is None:  # 記録し直すときは、辺を選んだときに積んである
            self._history.append(dict(self.marks))
        self.marks[self.edge] = p
        self._old = None
        self._show(self.overview)

    def skip(self) -> None:
        if self.edge is not None:
            self._record(None)

    def undo(self) -> None:
        """拡大していればやめる。していなければ、記録を1つ前の状態に戻す。記録し直す途中なら、辺を選ぶ前に戻す。

        見直しで読み込んだ前の記録は、ここで変えたものではないので、消さない
        """
        if self._history and (self._old or not self.zoomed):
            self.marks = self._history.pop()
        self._old = None
        self._show(self.overview)

    def redo(self, edge: str) -> None:
        """4辺とも終わった後で、1つの辺だけを記録し直す。前の記録の所を拡大する"""
        if self.edge is not None:
            return
        self._history.append(dict(self.marks))
        p = self.marks.pop(edge)
        self._old = edge, p
        if p is None:
            self._show(self.overview)
        else:
            self._zoom(*px_to_film(self.map, p)[0])

    def change_boost(self) -> None:
        """濃淡の強調を、なし → 弱 → 強 の順に切り替える"""
        self.boost = (self.boost + 1) % len(BOOST)
        self._picture = None
        self._show(self.view)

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
        if BOOST[self.boost] and (ln > np.log(3.5)).any():
            axes = (0, 1) if view is self.overview else (1,) if self.edge in "LR" else (0,)
            return _boosted(ln, view.ppm, BOOST[self.boost], axes)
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
        for p, color in (*((p, MARK) for p in self.marks.values()), (self._old and self._old[1], OLD)):
            if p is not None:
                at = view.to_window(*px_to_film(self.map, p)[0])
                cv2.drawMarker(img, at, color, cv2.MARKER_CROSS, 24, 2)
        return draw_text(img, (8, 6), f"{title}  {self._guide()}", 20)

    def _guide(self) -> str:
        done = "  ".join(f"{NAMES[k]}:{'読めない' if p is None else '済'}" for k, p in self.marks.items())
        boost = f"C: 濃淡の強調({('なし', '弱', '強')[self.boost]})"
        if self.edge is None:
            return (f"{done}\nEnter: 保存して次のコマへ   L・R・T・B: 左・右・上・下の辺を記録し直す   {boost}   "
                    "Z: 1つ戻す   Q: 終了")
        back = "前の記録(赤)のままにする" if self._old else "拡大をやめる" if self.zoomed else "1つ戻す"
        if self.zoomed:
            return (f"【{NAMES[self.edge]}】 縁の線の上をクリック\n"
                    f"右クリックかZ: {back}   {boost}   N: 読めない   Q: 終了")
        return (f"【{NAMES[self.edge]}】 だいたいの位置をクリックして拡大   {done}\n"
                f"N: 読めない   {boost}   Z: {back}   Q: 終了")


def _boosted(ln: np.ndarray, ppm: float, span: float, axes: tuple[int, ...]) -> np.ndarray:
    """ごく薄い像が見えるように、付近の最も明るい所(未露光部)を白、それより span だけ暗い所を黒にした画像

    照明のむらは、axes が 0 なら列ごと、1 なら行ごとに測って除く。縁と平行に測ると縁の段差まで消えるので、
    拡大したときは縁と直角の向きだけにする
    """
    seen = ln > np.log(3.5)
    usable = seen & (ln < np.median(ln[seen]) + HOLE_STEP)
    around = 2 * int(np.ceil(3 * BOOST_BLUR * ppm)) + 1  # 写真の外や送り穴が、ならすとにじむ範囲。むらを測るのに使わない
    usable = cv2.erode(np.uint8(usable), np.ones((around, around), np.uint8)) > 0
    x = cv2.GaussianBlur(ln, (0, 0), BOOST_BLUR * ppm)
    if not usable.any():
        x, axes = x - np.median(x[seen]), ()
    for axis in axes:
        lines, keep = (x, usable) if axis == 1 else (x.T, usable.T)
        ref = np.array([np.percentile(q[k], 90) if k.any() else np.nan for q, k in zip(lines, keep)])
        known = np.flatnonzero(np.isfinite(ref))
        ref = np.interp(np.arange(len(ref)), known, ref[known]).astype(np.float32)[:, None]
        ref = cv2.GaussianBlur(ref, (1, 0), sigmaX=1, sigmaY=BOOST_SMOOTH * ppm, borderType=cv2.BORDER_REPLICATE)
        x = x - (ref if axis == 1 else ref.T)
    return np.uint8(np.clip(x / span + 0.8, 0, 1) * 255)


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
        elif key in map(ord, "cC"):
            a.change_boost()
        elif key in map(ord, "lrtbLRTB"):
            a.redo(chr(key).upper())
        elif key in KEYS_ENTER and a.edge is None:
            return True


def run(folder: Path, out: Path, redo: list[str], window: tuple[int, int], review: list[str] | None = None,
        start: str | None = None, fmt: FrameFormat = FULL) -> int:
    """review: 見直すファイル名。空なら全部、None なら見直しをしない"""
    paths = list_images(folder)
    if not paths:
        print("写真が見つかりません:", folder)
        return 1
    unknown = {*redo, *(review or []), *([start] if start else [])} - {p.name for p in paths}
    if unknown:
        print("指定したファイルがありません:", ", ".join(sorted(unknown)))
        return 1
    frames = load_truth(out)
    if fmt == FULL:
        items = [(p.name, p) for p in paths]
    else:
        print("写っているコマを数えています…")
        items = [(a.frame_id, p) for p in paths for a in analyze_photo(p, fmt)]
    done = {name for name, f in frames.items() if all(k in f for k in EDGES)}
    if review is None:
        todo = [(n, p) for n, p in items if p.name in redo or n not in done]
    else:
        todo = [(n, p) for n, p in items if n in done and (not review or p.name in review)]
        backup = out.with_name(f"{out.stem}_見直し前{out.suffix}")
        first = load_truth(backup)
        if todo and frames.keys() - first.keys():  # 2回目からは、後で記録したコマだけを加え、最初の記録を残す
            save_truth(backup, {**frames, **first})
    if start:
        todo = [(n, p) for n, p in todo if paths.index(p) >= [q.name for q in paths].index(start)]
    print(f"{len(items)}{'枚' if fmt == FULL else 'コマ'}のうち、{'見直すのは' if review is not None else '残り'}"
          f"{len(todo)}{'枚' if fmt == FULL else 'コマ'}。保存先: {out}")
    for i, (name, p) in enumerate(todo, 1):
        try:
            gray = encoded_gray(load_rgb(p))
            size = [gray.shape[1], gray.shape[0]]
            if review is not None and list(frames[name]["size"]) != size:
                print(f"{p.name}: 写真の大きさが、記録したときと違います。前の記録は使えないので飛ばします"
                      f"(記録し直すには --redo {p.name})")
                continue
            m, _ = fit_lattice(gray)
        except FilmScanError as ex:
            print(f"{p.name}: {ex.user_message}。飛ばします")
            continue
        a = Annotator(gray, m, window)
        if review is not None:
            a.marks = {k: frames[name][k] and tuple(frames[name][k]) for k in EDGES}
        number = split_name(name)[1]
        which = "" if number is None else f" 全体が写っているコマの、左から{number}つ目"
        if not annotate(a, f"{p.name}{which} ({i}/{len(todo)})"):
            print("終了しました。途中のコマは保存していません")
            if review is not None:
                print("続きから見直すには、--review に加えて --from", p.name)
            break
        frames[name] = {"size": size, **a.marks}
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
    ap.add_argument("--review", nargs="*", metavar="ファイル名", help="前の記録を見直す(名前を省くと全部)")
    ap.add_argument("--from", dest="start", metavar="ファイル名", help="この写真から始める")
    ap.add_argument("--window", type=int, nargs=2, default=(1400, 860), metavar=("幅", "高さ"), help="窓の大きさ")
    ap.add_argument("--half", action="store_true", help="ハーフ判のフォルダ")
    a = ap.parse_args(argv)
    if not a.folder.is_dir():
        ap.error(f"フォルダがありません: {a.folder}")
    if a.redo and a.review is not None:
        ap.error("--redo(記録し直す)と --review(前の記録を見直す)は、一緒に指定できません")
    try:
        return run(a.folder, a.out or a.folder / TRUTH_NAME, a.redo, tuple(a.window), a.review, a.start,
                   HALF if a.half else FULL)
    except TruthError as ex:  # 読めない記録を上書きしない
        print(ex)
        return 1


if __name__ == "__main__":
    sys.exit(main())
