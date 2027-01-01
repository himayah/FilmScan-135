"""第2段。フォルダの縦横比の組を使って、四角形を選び直す(中判大判検討.md の手順5)。"""

from __future__ import annotations

import copy

import cv2
import numpy as np

from 四辺検出 import CLOSE, Found, _homography, _size, measure, off_center, ranked, shape_of, to_ln

NEAR = 0.012  # 縦横比が組と合うとみなす幅。復元の誤差は95%点で0.8%
BONUS = 1.0
BENT = 0.27  # 向かい合う辺の弓の、反りの形からの外れの上限。中央のコマの1辺だけなら、弓0.38まで通る。0.2まで下げると、135の正しいコマも止まる
BASIS = (2.2, 0.35, 0.3)  # 組を作るのに使うコマの、得点 / 次点との差 / 最も弱い辺


def longer(a: float) -> float:
    return max(a, 1 / a)


def groups(firsts: list[list[Found]]) -> list[tuple[float, int]]:
    """四辺がはっきりしたコマの、縦横比(長辺/短辺)の組。(中央値, コマ数)。2コマ以上のものだけ"""
    use = sorted(longer(c[0].aspect) for c in firsts
                 if c and c[0].total > BASIS[0] and c[0].margin > BASIS[1] and min(c[0].notes["edges"]) > BASIS[2])
    out = []
    left = np.array(use)
    while len(left):  # 近くに最も多く集まる所から取る
        n = [(np.abs(left / a - 1) < NEAR).sum() for a in left]
        near = np.abs(left / left[int(np.argmax(n))] - 1) < NEAR
        if near.sum() < 2:
            break
        out.append((float(np.median(left[near])), int(near.sum())))
        left = left[np.abs(left / out[-1][0] - 1) > 2 * NEAR]
    # 1〜2コマだけの組は、たまたま比の近い誤りのことがある。多い組の1割に満たないものは使わない
    return [g for g in out if g[1] >= max(2, 0.1 * out[0][1])]


def _line(p, q):
    return np.cross([*p, 1.0], [*q, 1.0])


def predict(quad: np.ndarray, side: int, aspect: float, f: float, size) -> np.ndarray | None:
    """side(0=右 1=下 2=左 3=上)を隠し、残り3辺と焦点距離と縦横比(横/縦)から決める"""
    P = np.roll(quad, -side, 0)  # 隠す辺が、P[1]〜P[2] になる
    want = aspect if side % 2 == 0 else 1 / aspect
    c = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])
    P = (P - c) / f
    top, left, bottom = _line(P[0], P[1]), _line(P[0], P[3]), _line(P[3], P[2])
    far = np.cross(top, bottom)  # 奥行きの向き。隠した辺は、これと直角な向きの消失点を通る
    v = np.cross(left, far)

    def quad_at(s):
        a = P[0] + s * (P[1] - P[0])
        b = np.cross(np.cross([*a, 1.0], v), bottom)
        return np.array([P[0], a, b[:2] / b[2], P[3]]) if abs(b[2]) > 1e-12 else None

    s = 1.0
    for _ in range(8):  # 比は s にほぼ比例する
        q = quad_at(s)
        if q is None:
            return None
        r = float(shape_of(q, 1.0, (1, 1))[0])
        if not np.isfinite(r) or r <= 0:
            return None
        s *= np.clip(want / r, 0.3, 3)
        if not 0.2 < s < 4:
            return None
    return np.roll(quad_at(s) * f + c, side, 0)


def second(small: np.ndarray, found: list[Found], f: float, known: list[tuple[float, int]], film: str | None = None) -> list[Found]:
    """組の縦横比に合う四角形を足し、合うものに加点して選び直す"""
    if not found or not known:
        return found
    x = to_ln(small)
    size = x.shape[::-1]
    pool = [copy.copy(a) for a in found]
    tried = [a.quad for a in pool]
    for a in found[:6]:
        for g, _ in known:
            for asp in (g, 1 / g):
                for side in range(4):
                    q = predict(a.quad, side, asp, f, size)
                    if q is None or q.min() < -4 or (q > np.array(size) + 4).any():
                        continue
                    if any(np.abs(q - t).max() < 0.008 * min(size) for t in tried):
                        continue
                    tried.append(q)
                    m = measure(x, q, f, film, CLOSE)
                    if m is not None:
                        pool.append(m)
    for a in pool:
        off = min(abs(longer(a.aspect) / g - 1) for g, _ in known)
        a.notes = dict(a.notes, off=off, alone=a.total)
        a.total += BONUS * float(np.exp(-0.5 * (off / (NEAR / 2)) ** 2))
    return ranked(pool, min(size))


def bent(a: Found, size) -> float:
    """向かい合う辺の弓が、フィルムの反りの形からどれだけ外れているか。

    反りによる弓は、写真の中心からの向きつきの距離にほぼ比例する。中心をはさむ2辺なら逆向き、コマが中心から外れていれば
    同じ向きになる。1辺だけが弓なりなら、像の中の線に乗っている。弓の大きさそのものは見ない(135の実写では、正しい辺でも
    探す範囲の端まで曲がる)
    """
    w, h = _size(a.aspect)
    u, v = cv2.perspectiveTransform(np.array([[[(size[0] - 1) / 2, (size[1] - 1) / 2]]], float), np.linalg.inv(_homography(a.quad, w, h)))[0, 0]
    b = {k: a.curves[k][0] for k in "LRTB"}
    return float(max(abs(b[p] * y - b[q] * x) / np.hypot(x, y) for p, q, x, y in (("L", "R", -u, w - u), ("T", "B", -v, h - v))))


def is_auto(final: Found, picked: Found, known: list[tuple[float, int]], size) -> list[str]:
    """自動で通してよいか。空ならよい。picked は縮小画像で選んだときの結果、size は元の写真の (幅, 高さ)"""
    n, why = picked.notes, []
    if min(final.curves[k][1] for k in "LRTB") < 0.30:
        why.append("弱い辺")
    if picked.margin < 0.5:
        why.append("次点と近い")
    alone = not known or min(abs(longer(final.aspect) / g - 1) for g, _ in known) > NEAR
    # 1本に1コマだけのサイズ。比べる相手の代わりに、フィルムの幅と合い、四辺が強く、次点と離れていることを求める。
    # 裏付けは picked のものなので、仕上げで形が変わっていれば使えない。2コマ分でもフィルムの幅とは合うので、そこは厳しく見る
    same = abs(longer(final.aspect) / longer(picked.aspect) - 1) < NEAR
    backed = same and n["split"] < 0.5 and n["fill"] and n["misfit"] == 0 and min(n["edges"]) >= 0.5 and picked.margin >= 1.0 and sum(n["beyond"]) < 1.0
    if alone and not backed:
        why.append("縦横比")
    if sum(n["beyond"]) > 1.5:
        why.append("角の先に縁")
    if n["split"] > 0.75:
        why.append("2コマかもしれない")
    if n["misfit"] > 0.5:
        why.append("フィルムの幅と合わない")
    if n["unbounded"]:
        why.append("フィルムの外形かもしれない")
    if n["cut"] or final.notes["cut"]:
        why.append("切り口かもしれない")
    if n["uneven"] > 0.25:
        why.append("外の明るさが辺で違う")
    if bent(final, size) > BENT:
        why.append("弓なりがそろわない")
    if off_center(final.quad, size) > 0:
        why.append("写真の中央を含まない")
    if abs(final.skew) > 2:
        why.append("直角でない")
    return why
