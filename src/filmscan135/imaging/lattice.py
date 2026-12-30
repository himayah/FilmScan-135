"""送り穴の格子と、フィルム座標 [mm] → 元画像 [px] の写像(設計書4.2)。

計算の手順と値は参照実装の fit_lattice と同じ。変えるときは設計書と参照実装も合わせること。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.exceptions import LatticeError
from ..core.models import FilmMap, LatticeInfo
from . import constants as C

_S = C.STRIP_PPM
_NO_LIMIT = (-np.inf, np.inf)
_BLOCK = 8  # 展開するとき、一度に計算する行数


# ---------------------------------------------------------------- 写像


def _basis(uv: np.ndarray, full: bool) -> np.ndarray:
    u, v = uv[:, 0] / 25, (uv[:, 1] - C.ROW_GAP / 2) / (C.ROW_GAP / 2)
    terms = [np.ones_like(u), u, v, u * v]
    if full:
        terms += [u * u, u * u * v, u**3, u**3 * v]
    return np.stack(terms, 1)


def _correction(m: FilmMap, uv: np.ndarray) -> np.ndarray:
    """射影変換に加える、反りとレンズ歪みの補正 [px]"""
    if m.coef is None:
        return np.zeros_like(uv)
    w = uv.copy()
    w[:, 0] = np.clip(w[:, 0], *m.u_range)
    return _basis(w, len(m.coef) == 8) @ m.coef


def _lift(m: FilmMap, v: np.ndarray) -> np.ndarray:
    """反りで大きく写る割合。送り穴の列で 0、フィルムの中央で最大"""
    t = (v - C.ROW_GAP / 2) / (C.ROW_GAP / 2)
    return m.curl[0] * (1 - t * t)


def film_to_px(m: FilmMap, uv) -> np.ndarray:
    """フィルム座標 (N, 2) [mm] → 元画像の座標 (N, 2) [px]"""
    uv = np.asarray(uv, float).reshape(-1, 2)
    if m.curl[0]:
        uv = np.stack([uv[:, 0] + _lift(m, uv[:, 1]) * (uv[:, 0] - m.curl[1]), uv[:, 1]], 1)
    return cv2.perspectiveTransform(uv[None], m.H)[0] + _correction(m, uv)


def px_to_film(m: FilmMap, xy) -> np.ndarray:
    """元画像の座標 (N, 2) [px] → フィルム座標 (N, 2) [mm]。film_to_px の逆"""
    xy = np.asarray(xy, float).reshape(-1, 2)
    back = np.linalg.inv(m.H)
    uv = cv2.perspectiveTransform(xy[None], back)[0]
    for _ in range(10):  # 補正は数px以内でなだらかなので、数回で収束する
        uv = cv2.perspectiveTransform((xy - _correction(m, uv))[None], back)[0]
    if m.curl[0]:
        k = _lift(m, uv[:, 1])
        uv[:, 0] = (uv[:, 0] + k * m.curl[1]) / (1 + k)
    return uv


def wrap(u):
    """最も近い送り穴からの距離 [mm]。−PITCH/2 以上、PITCH/2 未満"""
    return (u + C.PITCH / 2) % C.PITCH - C.PITCH / 2


def film_grid(m: FilmMap, u0: float, u1: float, v0: float, v1: float, ppm: float) -> np.ndarray:
    """フィルム座標の長方形をまっすぐに展開するとき、各画素が読む元画像の位置 (行, 列, xy) float32"""
    nu, nv = int(round((u1 - u0) * ppm)), int(round((v1 - v0) * ppm))
    us, vs = u0 + (np.arange(nu) + 0.5) / ppm, v0 + (np.arange(nv) + 0.5) / ppm
    q = np.empty((nv, nu, 2), np.float32)
    for i in range(0, nv, _BLOCK):  # 一度に計算すると、帯1枚で数百MBを使い、並列にしたとき遅くなる
        u, v = np.meshgrid(us, vs[i:i + _BLOCK])
        q[i:i + _BLOCK] = film_to_px(m, np.stack([u.ravel(), v.ravel()], 1)).reshape(-1, nu, 2)
    return q


def resample(img: np.ndarray, m: FilmMap, u0: float, u1: float, v0: float, v1: float,
             ppm: float, border: float = 0) -> np.ndarray:
    """フィルム座標の長方形を、まっすぐな画像に展開する。写真の外は border"""
    q = film_grid(m, u0, u1, v0, v1, ppm)
    return cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ---------------------------------------------------------------- 孔の候補と列


def _hole_blobs(img: np.ndarray) -> np.ndarray:
    """孔らしい形の連結成分。(中心x, 中心y, 幅, 高さ, 面積) の行を、面積の大きい順に返す"""
    ih, iw = img.shape
    found = []
    for level in C.BLOB_LEVELS:
        _, _, stats, centers = cv2.connectedComponentsWithStats((img > level).astype(np.uint8))
        x, y, w, h, area = stats[1:].astype(float).T
        aspect = np.maximum(w, h) / np.minimum(w, h)
        ok = (area > C.BLOB_AREA[0]) & (area < C.BLOB_AREA[1]) & (area / (w * h) >= C.BLOB_FILL)
        ok &= (aspect > C.BLOB_ASPECT[0]) & (aspect < C.BLOB_ASPECT[1])
        ok &= (x > 1) & (y > 1) & (x + w < iw - 1) & (y + h < ih - 1)  # 画像の端に接していない
        found.append(np.column_stack([centers[1:], w, h, area])[ok])
    blobs = np.concatenate(found)
    keep: list[np.ndarray] = []
    for b in blobs[np.argsort(-blobs[:, 4], kind="stable")]:
        if all(abs(b[0] - k[0]) > C.BLOB_SAME_PX or abs(b[1] - k[1]) > C.BLOB_SAME_PX for k in keep):
            keep.append(b)
    return np.array(keep, float).reshape(-1, 5)


def _find_rows(along: np.ndarray, across: np.ndarray) -> list[np.ndarray] | None:
    """2本の列。それぞれ孔の番号の配列で、across の小さい順。なければ None"""
    used = np.zeros(len(along), bool)
    rows = []
    for _ in range(2):
        best = None
        for i in np.flatnonzero(~used):
            da = along - along[i]
            js = np.flatnonzero(~used & (da >= C.ROW_SPAN_PX))
            slope = (across[js] - across[i]) / da[js]
            slope = slope[np.abs(slope) <= C.ROW_SLOPE]
            if not len(slope):
                continue
            on_line = (np.abs(across - (across[i] + slope[:, None] * da)) < C.ROW_TOL_PX) & ~used
            k = on_line[np.argmax(on_line.sum(1))]
            if best is None or k.sum() > best.sum():
                best = k
        if best is None or best.sum() < C.ROW_MIN:
            return None
        used |= best
        rows.append(np.flatnonzero(best))
    return sorted(rows, key=lambda k: across[k].mean())


@dataclass(frozen=True)
class _Candidates:
    scale: float
    vertical: bool  # フィルムの長手方向が、画像の縦
    along: np.ndarray  # 長手方向の位置 [縮小後のpx]
    across: np.ndarray
    rows: list[np.ndarray]
    single_side: int | None = None  # 片側の列だけのとき、画像の手前側なら0、奥側なら1


def _split(blobs: np.ndarray, vertical: bool) -> tuple[np.ndarray, np.ndarray]:
    return (blobs[:, 1], blobs[:, 0]) if vertical else (blobs[:, 0], blobs[:, 1])


def _find_candidates(gray: np.ndarray) -> _Candidates:
    best: _Candidates | None = None
    n_best = 0
    most = None  # 列によらず、候補が最も多かった縮尺
    for f in C.SCALES:
        img = gray if f == 1 else cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        blobs = _hole_blobs(img)
        for vertical in (True, False):  # 孔の長辺は幅方向を向くので、長手方向が縦か横かが分かる
            q = blobs[(blobs[:, 2] > blobs[:, 3]) == vertical]
            if len(q) < C.BLOB_MIN:
                continue
            along, across = _split(q, vertical)
            rows = _find_rows(along, across)
            if rows and sum(map(len, rows)) > n_best:
                n_best = sum(map(len, rows))
                best = _Candidates(f, vertical, along, across, rows)
        if most is None or len(blobs) > len(most[0]):
            most = (blobs, img.shape, f)
        if n_best >= C.SCALE_ENOUGH:
            break
    if best is not None:
        return best

    blobs, shape, f = most
    if len(blobs) < C.SINGLE_ROW_MIN:
        raise LatticeError(f"送り穴の候補が足りない({len(blobs)}個)")
    vertical = bool(np.median(blobs[:, 2] - blobs[:, 3]) > 0)
    along, across = _split(blobs, vertical)
    side = int(across.mean() > shape[1 if vertical else 0] / 2)
    return _Candidates(f, vertical, along, across, [np.arange(len(blobs))], side)


# ---------------------------------------------------------------- 最初の写像


def _number_holes(c: _Candidates) -> tuple[np.ndarray, np.ndarray]:
    """候補に番号を付け、(フィルム座標 [mm], 元画像の座標 [px]) の組にする"""
    pitch = np.median(np.concatenate([np.diff(np.sort(c.along[k])) for k in c.rows]))
    if not pitch > 0:
        raise LatticeError("送り穴の候補が列に並んでいない")

    def full(z):  # 縮小した画像 → 元画像の座標
        return (z + 0.5) / c.scale - 0.5

    ref = c.along[c.rows[0]].min()
    mm, px = [], []
    for r, k in enumerate(c.rows):
        row = r if c.single_side is None else c.single_side
        order = k[np.argsort(c.along[k])]
        i = int(round((c.along[order[0]] - ref) / pitch))
        for n, j in enumerate(order):
            if n:
                i += int(round((c.along[j] - c.along[order[n - 1]]) / pitch))
            a, b = full(c.along[j]), full(c.across[j])
            px.append((b, a) if c.vertical else (a, b))
            mm.append((i * C.PITCH, row * C.ROW_GAP))
    mm, px = np.array(mm, float), np.array(px, float)
    mm[:, 0] -= C.PITCH * round(mm[:, 0].mean() / C.PITCH)  # i=0 を写真の中央付近にする
    if c.vertical:
        mm[:, 1] = C.ROW_GAP - mm[:, 1]  # 鏡像にせず、回転だけで横向きにそろえる
    return mm, px


def _shear_deg(H: np.ndarray) -> float:
    """コマの中央で、長手方向と幅方向がなす角の、直角からのずれ [度]"""
    mid = C.ROW_GAP / 2
    o, a, b = cv2.perspectiveTransform(np.array([[[0, mid], [5, mid], [0, mid + 5.0]]]), H)[0]
    a, b = a - o, b - o
    return float(abs(np.degrees(np.arcsin(a @ b / np.hypot(*a) / np.hypot(*b)))))


def _initial_homography(c: _Candidates, mm: np.ndarray, px: np.ndarray) -> tuple[np.ndarray, int, float | None]:
    """(射影変換, 上の列をずらした個数, 剪断角)。片側の列だけなら、剪断角はまだ分からない"""
    if c.single_side is not None:
        A, _ = cv2.estimateAffinePartial2D(mm, px)
        if A is None:
            raise LatticeError("片側の列から写像を求められない")
        return np.vstack([A, [0, 0, 1]]), 0, None

    # 2列の番号の対応は±1個ずれうる。残差には表れないので、剪断が最小のものを選ぶ
    found = []
    for k in C.ROW_SHIFTS:
        moved = mm.copy()
        moved[moved[:, 1] < 1, 0] += k * C.PITCH
        H, _ = cv2.findHomography(moved, px, cv2.RANSAC, C.RANSAC_PX / c.scale)
        if H is not None:
            found.append((H, k, _shear_deg(H)))
    if not found:
        raise LatticeError("射影変換を求められない")
    return min(found, key=lambda x: x[2])


# ---------------------------------------------------------------- 孔の測定


def _crossing(profile: np.ndarray, level: float, i: int, step: int) -> float | None:
    """i から step の向きに進み、level を上から下へ横切る位置"""
    while 0 <= i + step < len(profile):
        a, b = profile[i], profile[i + step]
        if a >= level > b:
            return i + step * (a - level) / (a - b + 1e-9)
        i += step
    return None


def _inside(m: FilmMap, uv, gray: np.ndarray) -> bool:
    q = film_to_px(m, uv)
    return bool(q.min() >= 1 and q[:, 0].max() <= gray.shape[1] - 2 and q[:, 1].max() <= gray.shape[0] - 2)


def _surround(p: np.ndarray, gray: np.ndarray, m: FilmMap, u: float, v0: float, v1: float) -> float | None:
    """孔の両側のフィルムの明るさ。p は u ± MEASURE_R、v0〜v1 を展開したもの。

    写真の外は黒く読まれるので、全部が写っている側だけを使う。どちらも写っていなければ None
    """
    R, w = C.MEASURE_R, C.MEASURE_SIDE
    n = round(w * _S)
    sides = [x.ravel() for x, a in ((p[:, :n], u - R), (p[:, -n:], u + R - w))
             if _inside(m, [(x, y) for x in (a, a + w) for y in (v0, v1)], gray)]
    return np.median(np.concatenate(sides)) if sides else None


def _measure_hole(gray: np.ndarray, m: FilmMap, u: float, v: float) -> tuple[float, float] | None:
    """予測した位置の周りを展開し、4辺の半値の位置から孔の中心を求める"""
    R = C.MEASURE_R
    if not _inside(m, [[u + a, v + b] for a in (-1.5, 1.5) for b in (-1.9, 1.9)], gray):
        return None
    p = resample(gray, m, u - R, u + R, v - R, v + R, _S).astype(np.float32)
    mid, k = len(p) // 2, _S // 2
    core = slice(mid - k, mid + k)
    hi = np.median(p[core, core])
    lo = _surround(p[core], gray, m, u, v - 0.5, v + 0.5)
    if lo is None or hi - lo < C.MEASURE_CONTRAST:
        return None
    level = (hi + lo) / 2
    pu, pv = np.median(p[core], 0), np.median(p[:, core], 1)
    a, b = _crossing(pu, level, mid, -1), _crossing(pu, level, mid, 1)
    c, d = _crossing(pv, level, mid, -1), _crossing(pv, level, mid, 1)
    if None in (a, b, c, d):
        return None
    if abs((b - a) / _S - C.HOLE_L) > C.HOLE_L_TOL or abs((d - c) / _S - C.HOLE_W) > C.HOLE_W_TOL:
        return None
    return u + ((a + b) / 2 + 0.5) / _S - R, v + ((c + d) / 2 + 0.5) / _S - R


def _measure_clipped(gray: np.ndarray, m: FilmMap, u: float, row: int) -> tuple[float, float] | None:
    """写真の端で切れた孔。内側の辺と、長手方向の2辺だけで測る"""
    R = C.MEASURE_R
    sign = 1 if row == 0 else -1  # 孔からフィルムの中央への向き
    edge = row * C.ROW_GAP + sign * C.HOLE_W / 2
    if not _inside(m, [[u + a, edge + sign * b] for a in (-1.5, 1.5) for b in (0.5, -0.7)], gray):
        return None
    v0, v1 = (edge - 0.7, edge + 0.5) if sign > 0 else (edge - 0.5, edge + 0.7)
    p = resample(gray, m, u - R, u + R, v0, v1, _S).astype(np.float32)
    q, k = int(0.45 * _S), _S // 2
    pu = np.median(p[:q] if sign > 0 else p[-q:], 0)
    mid = len(pu) // 2
    core = slice(mid - k, mid + k)
    hi = np.median(pu[core])
    lo = _surround(pu[None], gray, m, u, *((v0, v0 + q / _S) if sign > 0 else (v1 - q / _S, v1)))
    if lo is None or hi - lo < C.MEASURE_CONTRAST:
        return None
    level = (hi + lo) / 2
    a, b = _crossing(pu, level, mid, -1), _crossing(pu, level, mid, 1)
    pv = np.median(p[:, core], 1)
    d = _crossing(pv, level, 2, 1) if sign > 0 else _crossing(pv, level, len(pv) - 3, -1)
    if None in (a, b, d) or abs((b - a) / _S - C.HOLE_L) > C.HOLE_L_TOL:
        return None
    return u + ((a + b) / 2 + 0.5) / _S - R, v0 + (d + 0.5) / _S - sign * C.HOLE_W / 2


def _measure_all(gray: np.ndarray, m: FilmMap) -> tuple[np.ndarray, np.ndarray]:
    """見つかった孔の (規格の位置, 今の写像で測った位置) [mm]"""
    nominal, measured = [], []
    for i in range(-C.HOLE_INDEX_MAX, C.HOLE_INDEX_MAX + 1):
        for row in (0, 1):
            u, v = i * C.PITCH, row * C.ROW_GAP
            at = _measure_hole(gray, m, u, v) or _measure_clipped(gray, m, u, row)
            if at:
                nominal.append((u, v))
                measured.append(at)
    if len(nominal) < C.HOLES_MIN:
        raise LatticeError(f"測れた送り穴が足りない({len(nominal)}個)")
    if len({v for _, v in nominal}) < 2:
        raise LatticeError(f"送り穴を片側の列しか測れない({len(nominal)}個)")
    return np.array(nominal, float), np.array(measured, float)


# ---------------------------------------------------------------- 全体


def fit_lattice(gray: np.ndarray) -> tuple[FilmMap, LatticeInfo]:
    """符号化グレーの写真から、送り穴の格子を求める。求められなければ LatticeError。"""
    c = _find_candidates(gray)
    mm, px = _number_holes(c)
    H, row_shift, shear = _initial_homography(c, mm, px)
    m = FilmMap(H, None, _NO_LIMIT)

    for n in range(C.FIT_ROUNDS):  # 予測 → 実測 → 当てはめ
        mm, measured = _measure_all(gray, m)
        px = film_to_px(m, measured)
        H, _ = cv2.findHomography(mm, px, 0)
        if H is None:
            raise LatticeError("射影変換を求められない")
        u_range = (float(mm[:, 0].min()), float(mm[:, 0].max()))
        res = px - film_to_px(FilmMap(H, None, u_range), mm)
        coef, err = _fit_residual(mm, res)
        # 1回目は番号の誤りや測定の粗さが残っているので、射影変換だけを使う
        m = FilmMap(H, coef if n else None, u_range)

    q = film_to_px(m, [[0, 0], [0, C.ROW_GAP]])
    ppm = np.hypot(*(q[1] - q[0])) / C.ROW_GAP
    info = LatticeInfo(
        n_holes=len(mm),
        rms_h_mm=float(np.sqrt((res**2).sum(1).mean()) / ppm),
        rms_mm=float(np.sqrt((err**2).mean()) / ppm),
        px_per_mm=float(ppm),
        vertical=c.vertical,
        row_shift=row_shift,
        shear_deg=_shear_deg(H) if shear is None else shear,
    )
    if not np.isfinite([info.rms_h_mm, info.rms_mm, info.px_per_mm, info.shear_deg]).all():
        raise LatticeError("格子の計算が発散した")
    return m, info


def _fit_residual(mm: np.ndarray, res: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """射影変換の残差 [px] に多項式を当てはめる。(係数, 孔ごとの残り [px])。外れ値の重みは下げる"""
    B = _basis(mm, len(mm) >= C.FIT_FULL_MIN)
    w = np.ones(len(mm))
    for _ in range(C.FIT_REWEIGHTS):
        Bw = B * w[:, None]
        coef = np.linalg.solve(B.T @ Bw + C.FIT_RIDGE * np.eye(B.shape[1]), B.T @ (res * w[:, None]))
        err = np.hypot(*(res - B @ coef).T)
        spread = 1.48 * np.median(err) + C.FIT_NOISE_PX
        w = 1 / (1 + (err / (2 * spread)) ** 2)
    return coef, err
