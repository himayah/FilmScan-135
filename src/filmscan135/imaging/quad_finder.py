"""穴のないフィルム: コマの四辺を「長方形を斜めから見た形」として探す(設計書4.12)。

長さの単位は、コマの短辺を24とした相対値。135では、ほぼ mm に当たる。
手順: 縮小画像で線の候補 → 四辺の組み合わせ → 周りの明るさで選び直す → 展開して精密化

しきい値は、135の実写の穴を隠した画像と、合成写真と、実物のブローニー25枚で決めた。実物の4x5では確かめていない。
変えたら dev/中判大判試作/ の道具で確かめること(経過は dev/docs/中判大判検討.md)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache

import cv2
import numpy as np

from . import constants as C
from .frame_finder import _fit_curve, _step, _vote

SHORT = C.QUAD_SHORT
LONG_PX = 1008  # 候補を探す縮小画像の長辺
SLOPES = np.arange(-0.36, 0.3601, 0.01)
LINE_PX = 604  # そのうち、線の候補を挙げるときの長辺
BAND_PX = 4  # 線に沿って平均する束
WINDOW_PX, GAP_PX, LOOSE_PX = 3, 1, 1  # 段差を測る幅、縁から空ける幅、弓なりを許す幅
KEEP = 40  # 1辺ごとに残す候補
SPREAD = (10, 20, 6)  # ブローニーでは、最後の何本かは混んでいない所から選ぶ。(本数, この幅 [画素] の中に, 何本まで)。ライトボックスの端のなだらかな暗がりが、
# 候補を埋めてしまうことがあるため。4x5では、合成写真で正しい辺が落ちることがあった
KADANE = 0.25  # 線の一部だけが縁のとき、その区間を選ぶための差し引き
SIDES = "LRTB"
UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


@dataclass
class Found:
    quad: np.ndarray | None = None  # 四隅 左上 右上 右下 左下 [px]
    curves: dict = field(default_factory=dict)  # 辺 → (弓, 得点)。弓は相対値
    points: dict = field(default_factory=dict)  # 辺 → 縁に沿った点 [px]
    aspect: float = np.nan  # 横/縦。焦点距離から
    skew: float = np.nan  # 直角からのずれ [度]
    total: float = np.nan
    margin: float = np.nan  # はっきり違う次点との差
    notes: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 線の候補


class Lines:
    """縦に近い線 x = x0 + s·(y − yc) の得点。区間の和をすぐ出せるように、線に沿った累積で持つ"""

    def __init__(self, x: np.ndarray):
        self.h, self.w = x.shape
        self.yc = (self.h - 1) / 2
        n = self.h // BAND_PX
        k = np.ones((1, 2 * LOOSE_PX + 1), np.uint8)
        self.cum = [np.zeros((len(SLOPES), n + 1, self.w), np.float32) for _ in range(2)]  # 左の縁、右の縁
        for i, s in enumerate(SLOPES):
            M = np.float32([[1, s, -s * self.yc], [0, 1, 0]])
            y = cv2.warpAffine(x, M, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            y = y[:n * BAND_PX].reshape(n, BAND_PX, self.w).mean(1)
            step = _step(y, WINDOW_PX, GAP_PX)
            for c, sign in zip(self.cum, (-1, 1)):
                np.cumsum(cv2.dilate(_vote(sign * step).astype(np.float32), k), 0, out=c[i, 1:])

    def best(self, side: int, spread: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(傾きの番号, x0) を、最もよい区間の得点の順に。spread なら、最後の何本かは混んでいない所から選ぶ"""
        c = self.cum[side]
        low = np.zeros_like(c[:, 0])  # それまでの最小。差が、終わりがそこの最良の区間
        top = low.copy()
        for j in range(1, c.shape[1]):
            now = c[:, j] - KADANE * j
            np.maximum(top, now - low, out=top)
            np.minimum(low, now, out=low)
        top[:, :8] = top[:, -8:] = 0
        peak = top == cv2.dilate(top, np.ones((5, 5), np.uint8))
        si, xi = np.nonzero(peak & (top > 4))
        order = np.argsort(-top[si, xi])
        kept = []
        for k in order:
            a = xi[k] + SLOPES[si[k]] * np.array([-self.h / 4, self.h / 4])
            off = [np.abs(a - b).max() for _, _, b in kept]
            free = not spread or len(kept) < KEEP - SPREAD[0] or sum(abs(xi[k] - x0) < SPREAD[1] for _, x0, _ in kept) < SPREAD[2]
            if free and min(off, default=99) > 3:
                kept.append((si[k], xi[k], a))
                if len(kept) == KEEP:
                    break
        return np.array([k[0] for k in kept], int), np.array([k[1] for k in kept], int)

    def beyond(self, side, si, xi, y, sign):
        """y から先(sign の向き)に、縁がまだ続いているか。0〜1"""
        a, b = y + sign * 2, y + sign * 2 + sign * 3 * BAND_PX
        return np.clip(self.mean(side, si, xi, np.minimum(a, b), np.maximum(a, b)), 0, 1)

    def mean(self, side, si, xi, y0, y1):
        """区間 y0〜y1 の平均の得点"""
        n = self.cum[side].shape[1] - 1
        a = np.clip(np.round(y0 / BAND_PX).astype(int), 0, n)
        b = np.clip(np.round(y1 / BAND_PX).astype(int), 0, n)
        c = self.cum[side]
        return (c[si, b, xi] - c[si, a, xi]) / np.maximum((y1 - y0) / BAND_PX, 1)


def _cross(vl: Lines, vs, vx, hl: Lines, hs, hx):
    """縦の線 x = vx + vs(y − vyc) と、横の線 y = hx + hs(x − hyc) の交点。(縦, 横, 2)"""
    a, b = SLOPES[vs][:, None], SLOPES[hs][None]
    p, q = vx[:, None] - a * vl.yc, hx[None] - b * hl.yc
    y = (q + b * p) / (1 - a * b)
    return np.stack([p + a * y, y], -1)


# ---------------------------------------------------------------- 形


def shape_of(q: np.ndarray, f: float, size) -> tuple[np.ndarray, np.ndarray]:
    """四隅 (..., 4, 2) から、(横/縦の比, 直角からのずれ [度])。Zhang & He の式"""
    c = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])
    m = np.concatenate([(q - c) / f, np.ones((*q.shape[:-1], 1))], -1)
    m1, m2, m4, m3 = m[..., 0, :], m[..., 1, :], m[..., 2, :], m[..., 3, :]

    def tri(a, b, d):
        return (np.cross(a, b) * d).sum(-1, keepdims=True)

    with np.errstate(all="ignore"):
        return _ratio(m1, m2, m3, m4, tri)


def _ratio(m1, m2, m3, m4, tri):
    n2 = tri(m1, m4, m3) / tri(m2, m4, m3) * m2 - m1
    n3 = tri(m1, m4, m2) / tri(m3, m4, m2) * m3 - m1
    a, b = np.linalg.norm(n2, axis=-1), np.linalg.norm(n3, axis=-1)
    return a / b, np.degrees(np.arcsin(np.clip((n2 * n3).sum(-1) / (a * b), -1, 1)))


def _homography(quad: np.ndarray, w: float, h: float) -> np.ndarray:
    return cv2.getPerspectiveTransform((UNIT * (w, h)).astype(np.float32), quad.astype(np.float32))


def _size(aspect: float) -> tuple[float, float]:
    return (SHORT * aspect, SHORT) if aspect >= 1 else (SHORT, SHORT / aspect)


def _look(img: np.ndarray, H: np.ndarray, u: np.ndarray, v: np.ndarray, border: float) -> np.ndarray:
    q = cv2.perspectiveTransform(np.stack([u.ravel(), v.ravel()], 1)[None].astype(float), H)[0].astype(np.float32)
    return cv2.remap(img, q[:, 0].reshape(u.shape), q[:, 1].reshape(u.shape), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ---------------------------------------------------------------- 周りの明るさ


OUT = np.array([0.25, 0.35, 0.45, 0.55])  # 縁の外の、素抜けになるはずの範囲。黒い枠が近いと、広くはとれない
BLACK = 12  # 対数をとる前の下限(8bit)。黒い枠の中のノイズを、縁と間違えない高さ
DARK = np.log(BLACK)


PAST = 0.5  # 角の先に縁が続くときの、1つ当たりの減点
PAST_AT = (0.3, 1.0)  # 調べる範囲。角からの距離。反って弓なりになった辺は、角のすぐ先までは続いて見える


@cache
def _parabola(n: int) -> np.ndarray:
    s = np.linspace(-1, 1, n)
    return np.stack([np.ones_like(s), s, s * s], 1)


def _uneven_along(b: np.ndarray) -> float:
    """辺に沿った明るさから、照明のなだらかな変化を除いて、外れた所の割合"""
    A = _parabola(len(b))
    b = b.astype(float)
    w = np.ones(len(b))
    for _ in range(5):
        Aw = A.T * (w * w)
        r = b - A @ np.linalg.solve(Aw @ A + 1e-9 * np.eye(3), Aw @ b)
        w = 1 / (1 + (r / 0.03) ** 2)
    return float(np.mean(np.abs(r) > 0.05))


GAPS = np.arange(0.6, 3.3, 0.15)  # 2コマの間とみなす、素抜けの帯の幅


def split_at(x: np.ndarray, H: np.ndarray, w: float, h: float, base: float) -> float:
    """端から端まで横切る素抜けの帯が中にあり、その両側がコマの縁になっているか。0〜1"""
    S, best = 16, 0.0
    for ww, hh, turn in ((w, h, False), (h, w, True)):
        M = H @ (np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]) if turn else np.eye(3)) @ np.diag([1 / S, 1 / S, 1])
        p = cv2.warpPerspective(x, M, (round(ww * S), round(hh * S)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=DARK)
        n = len(p) // 8
        p = p[4:4 + (n - 1) * 8].reshape(n - 1, 8, -1).mean(1)
        step = _step(p, 3, 1)
        k = np.ones((1, 5), np.uint8)
        right, left = (cv2.dilate(_vote(z).astype(np.float32), k).mean(0) for z in (step, -step))  # 左のコマの右の縁、右のコマの左の縁
        for g in GAPS:
            d = round(g * S)
            a = np.arange(round(0.2 * p.shape[1]), round(0.8 * p.shape[1]) - d)
            both = np.minimum(right[a], left[a + d])
            for i in np.argsort(-both)[:3]:
                if both[i] <= best:
                    break
                m = np.median(p[:, a[i] + 3:a[i] + d - 2], 1)  # 帯に沿った明るさ。照明のむらで、外の素抜けより少し暗いことがある
                if np.median(m) > base - 0.25 and _uneven_along(m) < 0.1:
                    best = float(both[i])
    return best


def surroundings(x: np.ndarray, quad: np.ndarray, aspect: float) -> dict:
    """四角形の外の帯が一様な素抜けか、中にそれより明るい所や、端から端までの素抜けがないか"""
    w, h = _size(aspect)
    H = _homography(quad, w, h)
    s = (np.arange(40) + 0.5) / 40
    lines = {"L": lambda o: (np.full_like(s, -o), s * h), "R": lambda o: (np.full_like(s, w + o), s * h),
             "T": lambda o: (s * w, np.full_like(s, -o)), "B": lambda o: (s * w, np.full_like(s, h + o))}
    level, rough = {}, {}
    for k, at in lines.items():
        b = np.stack([_look(x, H, *at(o), DARK) for o in OUT])
        b = np.sort(b, 0)[-2:].mean(0).ravel()  # 印字や、近くまで来ている黒い枠は暗いので、明るい方の2つで見る
        level[k] = float(np.median(b))
        rough[k] = _uneven_along(b)
    u, v = np.meshgrid((np.arange(60) + 0.5) / 60, (np.arange(60) + 0.5) / 60)
    inside = _look(x, H, u * w, v * h, DARK)
    # 四辺の明るさを、中へなめらかにつなぐ
    a, b = (level["L"] * (1 - u) + level["R"] * u), (level["T"] * (1 - v) + level["B"] * v)
    base = (a + b) / 2
    over = float(np.mean(inside > base + 0.12))  # 照明は中央が明るいので、余裕をとる
    levels = np.array([level[k] for k in SIDES])
    # 角の先。本当の角なら、辺を延ばした先は両側とも素抜けで段差がない。像の中の線を拾っていると、縁がまだ続く
    e = np.linspace(*PAST_AT, 6)
    beyond = []
    for k in SIDES:
        long, at, sign = (h, 0.0 if k == "L" else w, -1 if k == "L" else 1) if k in "LR" else (w, 0.0 if k == "T" else h, -1 if k == "T" else 1)
        for a in (-e, long + e):
            io = [np.mean([_look(x, H, *((np.full_like(a, at + sign * d), a) if k in "LR" else (a, np.full_like(a, at + sign * d))), DARK)
                           for d in dd], 0) for dd in ((0.2, 0.35), (-0.2, -0.35))]
            beyond.append(float(np.clip((io[0] - io[1]) / C.STEP_TAU, 0, 1).mean()))
    return dict(split=split_at(x, H, w, h, float(np.median(list(level.values())))), beyond=beyond, level=level, rough=rough, over=over, uneven=float(levels.max() - levels.min()), dark=float(np.mean(base - inside)))


# ---------------------------------------------------------------- フィルムの切り口


CUT = 1.2  # 切り口に合わせた辺の、1つ当たりの減点
CUT_IN = (0.5, 12.0)  # 切り口からコマの縁までの距離
CUT_CLEAR = 0.35  # 切り口そのものの段差を、内側の縁と数えないように空ける幅
CUT_LIGHT = (0.12, 1.2)  # 外の光と素抜けの明るさの差。代用画像では0.18〜1.14
CUT_ROUGH = 0.2  # 帯のむらの上限
CUT_SAME = 0.12  # 素抜けどうしとみなす明るさの差


def _inside(x: np.ndarray, H: np.ndarray, w: float, h: float, k: str) -> dict:
    """辺のすぐ内側に、一様な帯をはさんで、もう1本の縁があるか。

    強さ score、距離 d、帯の明るさ band、帯のむら rough、辺の外の明るさ out。すぐ内側が一様な素抜けに見えなければ out だけ
    """
    S = 16
    long, wide = (h, w) if k in "LR" else (w, h)
    at, sign = (0.0, 1) if k in "LT" else (wide, -1)
    a = (np.arange(48) + 0.5) / 48 * (long - 1.6) + 0.8
    d = np.arange(-1.2, CUT_IN[1] + 0.6, 1 / S)  # 辺から内側へ
    A, D = np.meshgrid(a, d, indexing="ij")
    X = at + sign * D
    p = _look(x, H, *((X, A) if k in "LR" else (A, X)), DARK)
    out = float(np.median(np.sort(p[:, (d < -0.2) & (d > -0.6)], 1)[:, -2:]))
    near = p[:, (d > 0.15) & (d < 0.45)].max(1)
    if not CUT_LIGHT[0] < out - np.median(near) < CUT_LIGHT[1] or _uneven_along(near) >= CUT_ROUGH:
        return dict(out=out)
    vote = cv2.dilate(_vote(-_step(p, 3, 1)).astype(np.float32), np.ones((1, 3), np.uint8))
    t = np.linspace(-1, 1, len(a))
    j = np.flatnonzero((d >= CUT_IN[0]) & (d <= min(CUT_IN[1], 0.45 * wide)))
    q = np.arange(-0.4, 0.41, 0.1)
    shift = np.round((q[:, None, None] * t + q[None, :, None] * (1 - t * t)) * S).astype(int)  # (傾き, 弓, 束)
    vote[:, d < CUT_CLEAR] = 0
    m = vote[np.arange(len(a))[:, None], np.clip(shift[..., None] + j, 0, p.shape[1] - 1)].mean(2).reshape(-1, len(j)).max(0)
    i = int(np.argmax(m >= min(0.9 * m.max(), 0.9)))  # 同じくらい強ければ、外側のもの
    i += int(np.argmax(m[i:i + 5]))
    band = p[:, (d > 0.15) & (d < max(d[j[i]] - 0.15, 0.45))]
    band = np.sort(band, 1)[:, -max(band.shape[1] // 4, 1):].mean(1)  # 縁の印字は素抜けより暗い。明るい方だけで見る
    return dict(score=float(m[i]), d=float(d[j[i]]), band=float(np.median(band)), rough=_uneven_along(band), out=out)


def cuts(x: np.ndarray, quad: np.ndarray, aspect: float) -> dict[str, float]:
    """コマの縁でなくフィルムの切り口に合わせている辺と、そこから内側の縁までの距離。距離が分からなければ 0。

    外の光 → 素抜けの帯 → 像 と、明るさの段が2つある辺を挙げる。帯が本当に素抜けかは、ほかの辺の外と同じ明るさかで確かめる。
    空や雪が縁に沿って一様に写っているだけなら、素抜けより暗いので合わない
    """
    w, h = _size(aspect)
    H = _homography(quad, w, h)
    s = {k: _inside(x, H, w, h, k) for k in SIDES}
    two = [k for k in SIDES if "band" in s[k] and CUT_LIGHT[0] < s[k]["out"] - s[k]["band"] < CUT_LIGHT[1]
           and s[k]["rough"] < CUT_ROUGH and s[k]["score"] > 0.4]

    def same(k, level):
        return abs(s[k]["band"] - level) < CUT_SAME

    sure = {k: s[k]["d"] for k in two if any(same(k, s[j]["out"]) for j in SIDES if j not in two)
            or (len(two) >= 3 and sum(same(k, s[j]["band"]) for j in two if j != k) >= 2)}
    if sure:  # 素抜けの明るさが分かったので、それより明るい外は光。内側の縁を見つけられなかった辺も切り口
        base, light = np.median([s[k]["band"] for k in sure]), min(s[k]["out"] for k in sure)
        for k in SIDES:
            if k not in sure and s[k]["out"] - base > CUT_LIGHT[0] and s[k]["out"] > light - 0.1:
                sure[k] = 0.0
    return sure


def inset(quad: np.ndarray, aspect: float, by: dict[str, float]) -> np.ndarray:
    """辺を内側へ動かした四角形"""
    w, h = _size(aspect)
    l, r, t, b = by.get("L", 0.0), w - by.get("R", 0.0), by.get("T", 0.0), h - by.get("B", 0.0)
    return cv2.perspectiveTransform(np.array([[[l, t], [r, t], [r, b], [l, b]]], float), _homography(quad, w, h))[0]


# ---------------------------------------------------------------- フィルムの幅


STRIP, SHEET = "strip", "sheet"  # ブローニー、4x5。None なら、フィルムの幅を使わない
FILL = {STRIP: 0.91, SHEET: 0.94}  # 画面の幅 / フィルムの幅。56 / 61.5、120 / 127 と 95 / 102。規格書で確かめていない目安
FILL_TOL = (0.04, 0.05)  # これを超えたら減点を始める差と、そこから満点の減点までの幅
FILL_COST = 1.5


def film_fill(x: np.ndarray, quad: np.ndarray, aspect: float, level: dict[str, float]) -> dict[str, float]:
    """向かい合う辺のどちらの外にもフィルムの端(素抜け → 外の光)が見えるとき、四角形の幅がフィルムの幅に占める割合"""
    w, h = _size(aspect)
    H = _homography(quad, w, h)
    s = (np.arange(24) + 0.5) / 24
    o = np.arange(0.3, 10, 1 / 8)
    out = {}
    base = max(level.values()) if max(level.values()) - min(level.values()) < CUT_LIGHT[0] else float(np.median(list(level.values())))
    for name, wide, long in (("LR", w, h), ("TB", h, w)):
        gaps = []
        for k, at in zip(name, (-o, wide + o)):
            A, O = np.meshgrid(s * long, at, indexing="ij")
            m = np.median(_look(x, H, *((O, A) if name == "LR" else (A, O)), DARK), 0)
            on = m > base + CUT_LIGHT[0]
            on = np.flatnonzero(on[:-2] & on[1:-1] & on[2:])
            gaps.append(float(o[on[0]]) if len(on) else None)
        if None not in gaps:
            out[name] = wide / (wide + sum(gaps))
    return out


def unbounded(x: np.ndarray, quad: np.ndarray, aspect: float, level: dict[str, float]) -> str:
    """すぐ外に、フィルムの端(その先の光)も黒い枠も見えない辺。

    4x5のコマの外には、どの辺にもどちらかがある。見えなければ、像でなくフィルムの外形に合わせている。
    外形と像は縦横比が1.4%しか違わず、比では分からない。写真の外は、枠の証拠に数えない。すぐ外が写っていない辺も挙げる
    """
    w, h = _size(aspect)
    H = _homography(quad, w, h)
    a, o = np.meshgrid((np.arange(24) + 0.5) / 24, np.arange(0.3, 2.5, 1 / 8), indexing="ij")
    out = ""
    for k, u, v in (("L", -o, a * h), ("R", w + o, a * h), ("T", a * w, -o), ("B", a * w, h + o)):
        p = _look(x, H, u, v, np.nan)
        p = p[:, np.isfinite(p).mean(0) >= 0.25]  # 辺の1/4以上が写っている距離だけで見る
        m = np.nanmedian(p, 0) - level[k]
        if not m.size or m.max() < CUT_LIGHT[0] and m.min() > -0.5:
            out += k
    return out


def film_along(fill: dict[str, float], film: str | None) -> str:
    """ブローニーのフィルムの長手方向。"LR"=写真の横、"TB"=縦、""=分からない。両端が見えた向きが、幅方向"""
    if film != STRIP or len(fill) != 1:  # 切り離したコマは四方とも端が見えるので、分からない
        return ""
    return "TB" if "LR" in fill else "LR"


def misfit(fill: dict[str, float], film: str | None) -> float:
    """フィルムの幅と合わない度合い。0〜1。端が見えていなければ 0"""
    if film is None or not fill:
        return 0.0
    off = [np.clip((abs(r - FILL[film]) - FILL_TOL[0]) / FILL_TOL[1], 0, 1) for r in fill.values()]
    return float(max(off) if film == SHEET else min(off))  # 切り離したブローニーの長手方向は、いくつでもよい


# ---------------------------------------------------------------- 組み合わせ


def candidates(x: np.ndarray, f: float, top: int = 400, spread: bool = False):
    """縮小画像の、四角形の候補。(四隅, 得点, 比, 直角からのずれ, 辺ごとの得点)"""
    V, Hz = Lines(x), Lines(x.T)
    l, r = V.best(0, spread), V.best(1, spread)
    t, b = Hz.best(0, spread), Hz.best(1, spread)
    if min(map(len, (l[0], r[0], t[0], b[0]))) == 0:
        return None
    tl, tr = _cross(V, *l, Hz, *t), _cross(V, *r, Hz, *t)  # (縦, 横, 2)
    bl, br = _cross(V, *l, Hz, *b), _cross(V, *r, Hz, *b)
    big = 0.25 * min(x.shape)

    def along(L, side, line, p, q, axis):  # line の、p[line, a] から q[line, c] までの得点。(line, a, c)
        n = len(line[0])
        y0, y1 = p[:, :, None, axis], q[:, None, :, axis]
        y0, y1 = np.broadcast_arrays(y0, y1)
        m = L.mean(side, line[0][:, None, None], line[1][:, None, None], y0, y1)
        return np.where(y1 - y0 > big, m, -9.0)

    sl, sr = along(V, 0, l, tl, bl, 1), along(V, 1, r, tr, br, 1)  # (l, t, b) (r, t, b)
    swap = lambda p: p.transpose(1, 0, 2)
    st, sb = along(Hz, 0, t, swap(tl), swap(tr), 0), along(Hz, 1, b, swap(bl), swap(br), 0)  # (t, l, r) (b, l, r)
    total = (sl[:, None] + sr[None]) + st.transpose(1, 2, 0)[..., None] + sb.transpose(1, 2, 0)[:, :, None]
    # 角の先に縁が続いていれば減点。(縦の辺, 横の辺) の組ごとに1回だけ計算する
    def past(corner, side, line, hside, hline, vs, hs):
        a = V.beyond(side, line[0][:, None], line[1][:, None], corner[..., 1], vs)
        b = Hz.beyond(hside, hline[0][None], hline[1][None], corner[..., 0], hs)
        return PAST * (a + b)

    ptl, ptr = past(tl, 0, l, 0, t, -1, -1), past(tr, 1, r, 0, t, -1, 1)
    pbl, pbr = past(bl, 0, l, 1, b, 1, -1), past(br, 1, r, 1, b, 1, 1)
    total = total - ptl[:, None, :, None] - ptr[None, :, :, None] - pbl[:, None, None] - pbr[None, :, None]
    n = min(20000, total.size - 1)
    pick = np.argpartition(-total.ravel(), n)[:n]
    i, j, k, m = np.unravel_index(pick, total.shape)
    quads = np.stack([tl[i, k], tr[j, k], br[j, m], bl[i, m]], 1)
    edges = np.stack([sl[i, k, m], sr[j, k, m], st[k, i, j], sb[m, i, j]], 1)
    h, w = x.shape
    aspect, skew = shape_of(quads, f, (w, h))
    longer = np.maximum(aspect, 1 / aspect)
    ok = (np.abs(skew) < 4) & (longer < 2.4) & (quads.min((1, 2)) > -3) & (quads[..., 0].max(1) < w + 2) & (quads[..., 1].max(1) < h + 2)
    score = total.ravel()[pick] - 0.15 * np.maximum(np.abs(skew) - 1, 0)
    order = np.flatnonzero(ok)
    order = order[np.argsort(-score[order])][:top]
    return quads[order], score[order], aspect[order], skew[order], edges[order]


def rate(s: dict) -> float:
    """周りの明るさによる減点"""
    rough = np.array(list(s["rough"].values()))
    return -2.0 * np.clip((s["split"] - 0.7) / 0.25, 0, 1) - PAST * sum(s["beyond"]) - 0.75 * rough.sum() - 5.0 * min(s["over"], 0.3) - 4.0 * min(max(s["uneven"] - 0.08, 0), 0.25) - CUT * len(s["cut"]) - FILL_COST * s["misfit"]


# ---------------------------------------------------------------- 精密化


LN = np.log(np.maximum(np.arange(256, dtype=np.float32), BLACK))


def _fit_rough(step, at, t, reach, tilt, bow, S):
    """_fit_curve と同じ考え方を、粗い解像度で。候補を比べるため"""
    c = np.clip(step, -C.EDGE_CAP, C.EDGE_CAP)
    c = np.where(c < 0, C.BRIGHT_PENALTY * c, c)
    n = int(np.ceil(reach * S))
    offsets, tilts, bows = np.arange(-n, n + 1) / S, np.arange(-tilt, tilt + .05, 0.1), np.arange(-bow, bow + .05, 0.1)
    x = np.round((at + tilts[:, None] * t + bows[:, None, None] * (1 - t**2)) * S).astype(int)[..., None] + np.arange(-n, n + 1)
    score = c[np.arange(len(c))[:, None], np.clip(x, 0, c.shape[1] - 1)].mean(2) / C.EDGE_CAP
    k, j, i = np.unravel_index(np.argmax(score), score.shape)
    return float(offsets[i]), float(tilts[j]), float(bows[k]), float(score[k, j, i])


def _solid_step(x: np.ndarray, window: int, sign: int) -> np.ndarray:
    """縁の外が内より明るい量。sign は外の向き。内側ですぐ外の明るさに戻る、細い傷のような線は小さくする"""
    step = sign * _step(x, window, 0)
    n = 2 * window  # 内側の、すぐ隣の先
    c = np.cumsum(np.insert(x, 0, 0, axis=1), axis=1)
    i = np.arange(window + n, x.shape[1] - window - n)
    if sign > 0:
        out, deep = (c[:, i + window] - c[:, i]) / window, (c[:, i - window] - c[:, i - window - n]) / n
    else:
        out, deep = (c[:, i] - c[:, i - window]) / window, (c[:, i + window + n] - c[:, i + window]) / n
    step[:, i] = np.minimum(step[:, i], np.maximum(out - deep, 0))
    return step


FINE = ((0.3, 0.2, 0.45), (0.2, 0.15, 0.45))  # 四辺を探す範囲(前後、傾き、弓)。広いと、選んだ辺のすぐ外の傷や切り口へ飛ぶ
ROUGH = ((0.8, 0.5, 0.5), (0.4, 0.2, 0.5))
CLOSE = ((0.4, 0.3, 0.5), (0.25, 0.2, 0.5))  # 縦横比から予測した四角形の周りだけを探すとき

# 強く反ったフィルムの弓。(普段の範囲での得点がこれ未満のときだけ試す, 弓の上限, 採る得点の上がり方)。実物で0.7(約1.6mm)があった。
# いつでも広く探すと、薄い辺が隣の線に引かれて、正しい四角形まで崩れる。普段の測り方とは別の候補にだけ使う
WIDE_BOW = (0.7, 0.9, 0.25)

INNER = ((0.2, 0.3, 0.4), (0.15, 0.2, 0.4))  # 切り口の内側の縁に合わせ直すとき。広いと、切り口へ戻る


def refine(img: np.ndarray, quad: np.ndarray, f: float, rough: bool = False, reach=FINE, hold: float | None = None, wide: bool = False):
    """仮の四角形で展開 → 四辺を測る → 四隅を作り直す。img は8bit、rough では縮小画像の対数。

    hold があれば、得点がそれに満たない辺は動かさない(手で置いた四隅から探すとき)。wide なら、強く反った辺も探す
    """
    S, pad = (16, 2.0) if rough else (C.STRIP_PPM, 2.0)
    window = 3 if rough else round(C.REFINE_WINDOW * S)
    size = img.shape[::-1]
    for near, tilt, bow in reach:
        aspect = float(shape_of(quad, f, size)[0])
        w, h = _size(aspect)
        H = _homography(quad, w, h)
        shift = np.array([[1 / S, 0, -pad + 0.5 / S], [0, 1 / S, -pad + 0.5 / S], [0, 0, 1]])
        p = cv2.warpPerspective(img, H @ shift, (round((w + 2 * pad) * S), round((h + 2 * pad) * S)),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=DARK if rough else 0)
        if not rough:
            p = LN[p]
        out = {}
        for k, z, long, width in (("L", p, h, w), ("R", p, h, w), ("T", p.T, w, h), ("B", p.T, w, h)):
            n = round(C.BAND * S)
            a = round((pad + 0.6) * S)
            m = (round((pad + long - 0.6) * S) - a) // n
            x = np.ascontiguousarray(z[a:a + m * n]).reshape(m, n, -1).mean(1)
            t = ((a + (np.arange(m) + 0.5) * n) / S - pad) / long * 2 - 1
            sign, start = (-1, 0.0) if k in "LT" else (1, width)
            step = _solid_step(x, window, sign)

            def fit(bow, step=step, start=start, t=t, near=near, tilt=tilt):
                return _fit_rough(step, start + pad, t, near, tilt, bow, S) if rough else _fit_curve(step, start + pad, t, near, tilt, bow)

            d, g, q, score = fit(bow)
            if wide and score < WIDE_BOW[0] and (more := fit(WIDE_BOW[1]))[3] > score + WIDE_BOW[2]:
                d, g, q, score = more
            out[k] = (start, 0.0, 0.0, score) if hold is not None and score < hold else (start + d, g, q, score)
        L, R, T, B = (out[k] for k in SIDES)

        def corner(v, sv, z, sz):  # 縦の辺の端と、横の辺の端の交点。弓は端で0なので、傾きだけでよい
            y = z[0]
            for _ in range(3):
                xx = v[0] + v[1] * (2 * y / h - 1)
                y = z[0] + z[1] * (2 * xx / w - 1)
            return xx, y
        uv = np.array([corner(L, -1, T, -1), corner(R, 1, T, 1), corner(R, 1, B, 1), corner(L, -1, B, -1)])
        s = np.linspace(-1, 1, 21)
        pts = {}
        for k in SIDES:
            c = out[k][0] + out[k][1] * s + out[k][2] * (1 - s**2)
            along = (s + 1) / 2 * (h if k in "LR" else w)
            pts[k] = cv2.perspectiveTransform((np.stack([c, along], 1) if k in "LR" else np.stack([along, c], 1))[None], H)[0]
        quad = cv2.perspectiveTransform(uv[None], H)[0]
    aspect, skew = shape_of(quad, f, size)
    return quad, {k: (out[k][2], out[k][3]) for k in SIDES}, pts, float(aspect), float(skew)


# ---------------------------------------------------------------- 全体


TRY = 24  # 精密化してから比べる候補の数


def distinct(quads: np.ndarray, near: float, limit: int) -> list[int]:
    kept: list[int] = []
    for i, q in enumerate(quads):
        if all(np.abs(q - quads[j]).max() > near for j in kept):
            kept.append(i)
            if len(kept) == limit:
                break
    return kept


def shrink(gray: np.ndarray) -> tuple[np.ndarray, float]:
    k = LONG_PX / max(gray.shape)
    return cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k


def to_ln(small: np.ndarray) -> np.ndarray:
    return LN[small]


def measure(x: np.ndarray, quad: np.ndarray, f: float, film: str | None = None, reach=ROUGH, hold: float | None = None, wide: bool = False) -> Found | None:
    """縮小画像の上で、四角形を大まかに精密化して得点を付ける"""
    quad, curves, points, asp, sk = refine(x, quad, f, rough=True, reach=reach, hold=hold, wide=wide)
    if not (np.isfinite(quad).all() and np.isfinite(asp) and max(asp, 1 / asp) < 2.6 and abs(sk) < 5):
        return None
    s = surroundings(x, quad, asp)
    s["cut"] = cuts(x, quad, asp)
    s["fill"] = film_fill(x, quad, asp, s["level"]) if film else {}
    s["misfit"] = misfit(s["fill"], film)
    s["along"] = film_along(s["fill"], film)
    s["unbounded"] = unbounded(x, quad, asp, s["level"]) if film == SHEET else ""
    s["wide"] = wide
    s["edges"] = [curves[e][1] for e in SIDES]
    s["score"] = float(sum(s["edges"]))
    total = s["score"] + rate(s) - 0.15 * max(abs(sk) - 1, 0) - OFF_CENTER * off_center(quad, x.shape[::-1])
    return Found(quad, curves, points, asp, sk, total, np.nan, s)


def inward(x: np.ndarray, found: list[Found], f: float, film: str | None) -> list[Found]:
    """切り口に合わせた四角形には、内側の縁に合わせ直したものを足す"""
    out = list(found)
    todo = [a for a in found if any(a.notes["cut"].values())]
    for _ in range(2):  # 直した結果、別の辺の切り口が分かることがある
        more = [measure(x, inset(a.quad, a.aspect, a.notes["cut"]), f, film, INNER) for a in todo]
        more = [a for a in more if a is not None]
        out += more
        todo = [a for a in more if any(a.notes["cut"].values())]
    return out


def first(small: np.ndarray, f: float, film: str | None = None) -> list[Found]:
    """第1段。1枚だけで見た候補を、得点の順に。座標と f は縮小画像のもの"""
    x = to_ln(small)
    r = LINE_PX / max(x.shape)
    c = candidates(cv2.resize(x, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), f * r, spread=film == STRIP)
    if c is None:
        return []
    quads = (c[0] + 0.5) / r - 0.5
    found = [measure(x, quads[i], f, film) for i in distinct(quads, 0.02 * min(x.shape), TRY)]
    return ranked(inward(x, [a for a in found if a is not None], f, film), min(x.shape))


APART = 0.15  # 小さい方の面積に対する重なりがこれ未満なら、別のコマとみなす
OFF_CENTER = 4.0  # 写真の中央を含まない四角形の減点


def off_center(quad: np.ndarray, size) -> float:
    """写真の中央が、四角形の外にどれだけ出ているか。0〜1。辺の長さの0.3倍で1"""
    u, v = cv2.perspectiveTransform(np.array([[[(size[0] - 1) / 2, (size[1] - 1) / 2]]], float), np.linalg.inv(_homography(quad, 1, 1)))[0, 0]
    return float(np.clip((max(abs(u - 0.5), abs(v - 0.5)) - 0.5) / 0.3, 0, 1))


def apart(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = a.astype(np.float32), b.astype(np.float32)
    return cv2.intersectConvexConvex(a, b)[0] < APART * min(cv2.contourArea(a), cv2.contourArea(b))


def ranked(found: list[Found], short: int) -> list[Found]:
    """得点の順に並べ、同じ四角形は1つにし、次点との差を付ける。隣のコマは次点に数えない"""
    found = sorted(found, key=lambda a: -a.total)
    kept = distinct(np.array([a.quad for a in found]).reshape(-1, 4, 2), 0.012 * short, 40)
    found = [found[i] for i in kept]
    if found:
        far = [a.total for a in found[1:] if np.abs(a.quad - found[0].quad).max() > 0.02 * short and not apart(a.quad, found[0].quad)]
        found[0].margin = found[0].total - max(far) if far else 9.0
    return found


def finish(gray: np.ndarray, a: Found, k: float, f: float, hold: float | None = None) -> Found:
    """決めた四角形を、元の解像度で精密化したものを返す(a は変えない)。f は元の写真のもの。

    位置が正確になると、切り口に合わせていたと分かることがある。そのときは内側の縁に合わせ直す
    """
    x, a = to_ln(shrink(gray)[0]), replace(a)
    quad, reach = (a.quad + 0.5) / k - 0.5, FINE
    for _ in range(3):
        a.quad, a.curves, a.points, a.aspect, a.skew = refine(gray, quad, f, reach=reach, hold=hold, wide=a.notes["wide"])
        a.notes = dict(a.notes, cut=cuts(x, (a.quad + 0.5) * k - 0.5, a.aspect))
        if not any(a.notes["cut"].values()):
            break
        quad, reach = inset(a.quad, a.aspect, a.notes["cut"]), INNER
    return a
