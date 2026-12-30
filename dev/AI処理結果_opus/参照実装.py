# -*- coding: utf-8 -*-
"""135白黒ネガの 台形補正・切り出し・ネガポジ反転 参照実装(設計の数値根拠を再現する検証用。アプリのコードではない)

  python 参照実装.py [--samples DIR] [--out DIR] [--only 0452,0453] [--no-images] [--auto] [--perforation]

座標系: 送り穴格子座標 (u, v) [mm]。u=フィルム長手方向(孔ピッチ4.75mm)、v=幅方向。
        孔の中心が (4.75*i, 0) と (4.75*i, 28.17) に来る。
"""
import argparse, csv, io, json, os, struct, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2, pillow_heif
from PIL import Image, ImageCms, ImageOps

# ---- 規格寸法 [mm] ----
P, D = 4.75, 28.17            # 孔ピッチ、左右の孔列の中心間隔
HOLE_W, HOLE_L = 2.80, 1.98   # 孔の幅方向・長手方向の寸法
FRAME_PITCH = 8 * P           # コマ送り 38mm
# ---- 検出の定数 ----
S = 40                        # 展開解像度 [px/mm]
STEP_TAU, EDGE_CAP = 0.04, 0.12     # 段差(自然対数輝度)の飽和値: 粗探索 / 精密化
EDGE_TIE = 0.01                     # 精密化で、最高との得点の差がこれ以内なら同点とみなし、頭打ちにしない段差が大きい方を選ぶ
STRONG, WEAK = 0.30, 0.12           # 縁の得点: これ以上なら単独で信頼 / 未満なら使わない
BASE_SPAN = 0.35                    # 素抜け面の明るさの変化幅の上限(自然対数)
MARGIN_MIN = 0.25                   # 次点候補との得点差
VEDGE_USE = 0.30                    # 上下辺をそのコマの測定値で決める最低得点
AGREE = 0.5                         # 単独判定とロール位相を使った判定の中心の差 [mm]。これ以上なら探し直して確かめる
PHASE_TOL, PHASE_IQR = 0.45, 0.60   # 位相の許容差 / 基準コマの位相の四分位範囲の上限 [mm]
PHASE_SD, TB_SD, TURN_MIN = 0.15, 0.06, 2.0        # 置いた向きの判別: 位相と上下辺のばらつきの目安 [mm] / 逆向きとみなす差
W_RANGE, W_ROLL = (36.2, 37.4), .3  # 粗探索のコマ長 [mm] / ロールのコマ長で探すときの、前後の幅
WEAK_WIDTH, CUT_TOL = 0.4, 0.8      # 弱い縁があるときに許すコマ長の差 / 縁が写っているとみなす余裕 [mm]
TB_ROLL = 0.5                       # ロール値の計算と向きの判別に使う上下辺の得点
RMS_MAX, SHEAR_MAX = 0.15, 6.0      # 格子の残差 [mm] と剪断角 [度] の上限。超えたら要確認
END_GAP, END_COLUMN, END_RUN, END_RUN_BORDER = (.12, .50), .8, .30, .05      # 切り口: 透過光と未露光部の差の範囲(自然対数) / フィルムの外とみなす列の割合 / 続く幅 [mm] / 同じく、写真の端で切れているとき
END_COLUMN_BORDER, TIE = .5, 1e-9      # 写真の端から続く列がフィルムの外になる割合 / 境目の値が丸めで分かれないようにする幅
END_MIXED, END_MIXED_MAX, END_BOX_BLUR, END_BOX_BEYOND = (.1, .9), 3, .20, 1.      # 明るい所の境目がはっきりしない束の割合の範囲 / その最多数 / ライトボックスの端がぼけて暗くなる幅 / その外か隣のコマの像かを見分ける幅 [mm]
END_RIM, END_FILL = .20, .10        # 切り口の内側の、断面の影で暗くなる幅 / 塗りつぶす明るさを測る幅 [mm]
END_BLUR, END_NEAR, END_OVER = .35, .15, .5     # 切り口に近くて縁を測れない範囲 / 弱い縁でも測定値を使う差 / コマの途中で切れているとみなす量 [mm]
GAP_AT, GAP_REACH, GAP_ROOM, GAP_IQR = 1.2, .9, .5, .15     # コマの間の幅の測定: 隣のコマの縁を探す位置と範囲 / 写っている範囲の端からの余裕 / 四分位範囲の上限 [mm]
PAIR_MIN, PAIR_REACH, PAIR_GAP, PAIR_OWN = .20, .60, .15, .30  # 隣のコマの縁と合わせた得点の下限 / 位置の範囲 / 間の幅の個体差 / 自分の縁らしい線との差の上限 [mm]
SPREAD_MIN, INFER_TOL = .05, .60    # コマ長と位相のばらつきの下限 / コマ長からの推定と位相からの推定の差の上限 [mm]
CLEAR, CLEAR_TOL, CLEAR_MAX, DARK_MIN = (.25, .90), .30, .003, .004         # 縁の外の必ず素抜けになる範囲 / 中心のずれの許容 [mm] / 素抜けとみなす暗さの上限 / 素抜けでないとみなす暗さの下限(自然対数)
INSET, EDGE = 0.10, 3.15            # 枠の内側を切る幅 / 孔の中心から、パーフォレーションまで含めて切る位置まで [mm]
SCALES = (.5, .25, 1.)              # 孔を探す縮尺。順に試す
NOMINAL = dict(W=36.9, T=1.6, B=26.45, phi=None, W_sd=SPREAD_MIN, phi_sd=SPREAD_MIN, gap=None)   # 基準コマが足りないとき。位相の制限はしない
cv2.setNumThreads(1)


# ================= 1. 読み込み =================
P3_COEF, SRGB_COEF = (.2290, .6917, .0793), (.2126, .7152, .0722)   # 線形輝度の係数
def load_image(path):
    """8bit RGB と線形輝度の係数。HEIC の向きはライブラリに任せ、それ以外は EXIF の向きを適用する"""
    if Path(path).suffix.lower() in (".heic", ".heif"):
        h = pillow_heif.open_heif(str(path), convert_hdr_to_8bit=True); im, icc = Image.frombytes(h.mode, h.size, h.data, "raw"), h.info.get("icc_profile")
    else:
        im = Image.open(path); icc = im.info.get("icc_profile"); im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I"): im = Image.fromarray(np.uint8(np.clip(np.asarray(im).astype(np.int64) >> 8, 0, 255)))      # 16bitグレー。convert だけでは255で切られて真っ白になる
        if im.mode == "L": icc = None                # グレーのプロファイルは RGB の変換に使えない。sRGB の階調とみなす
    im = im.convert("RGB")
    if icc:
        pr = ImageCms.ImageCmsProfile(io.BytesIO(icc)); name = ImageCms.getProfileDescription(pr)
        if "Display P3" in name: return np.asarray(im), P3_COEF
        if "sRGB" not in name: im = ImageCms.profileToProfile(im, pr, ImageCms.createProfile("sRGB"))
    return np.asarray(im), SRGB_COEF
def load_rgb(path): return load_image(path)[0]

def gray_of(rgb): return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ================= 2. 送り穴の格子 → 写像 (mm→px) =================
class FilmMap:
    """射影変換 + 低次多項式の残差(フィルムの反り・レンズ歪み)"""
    def __init__(s, H): s.H, s.c, s.full, s.ur = H, None, True, (-99, 99)
    @staticmethod
    def basis(uv, full):
        u, v = uv[:, 0] / 25, (uv[:, 1] - D / 2) / (D / 2)
        c = [np.ones_like(u), u, v, u * v]
        if full: c += [u * u, u * u * v, u ** 3, u ** 3 * v]
        return np.stack(c, 1)
    def __call__(s, uv):
        uv = np.asarray(uv, float).reshape(-1, 2); q = cv2.perspectiveTransform(uv[None], s.H)[0]
        if s.c is not None:
            w = uv.copy(); w[:, 0] = np.clip(w[:, 0], *s.ur); q = q + s.basis(w, s.full) @ s.c
        return q

def hole_blobs(half):
    """複数しきい値の連結成分から孔らしい形だけを集める(SCALES のどれかに縮小した画像)"""
    out = []
    for t in range(120, 252, 6):
        n, _, st, ce = cv2.connectedComponentsWithStats((half > t).astype(np.uint8))
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not 1500 < a < 25000 or a / (w * h) < .8 or not 1.1 < max(w, h) / min(w, h) < 1.85: continue
            if x <= 1 or y <= 1 or x + w >= half.shape[1] - 1 or y + h >= half.shape[0] - 1: continue
            out.append((ce[i][0], ce[i][1], w, h, a))
    out.sort(key=lambda b: -b[4]); keep = []
    for b in out:
        if all(abs(b[0] - q[0]) > 40 or abs(b[1] - q[1]) > 40 for q in keep): keep.append(b)
    return np.array(keep, float).reshape(-1, 5)

def find_rows(al, ac):
    n = len(al); used = np.zeros(n, bool); rows = []
    for _ in range(2):
        bi = None
        for i in range(n):
            for j in range(n):
                if used[i] or used[j] or al[j] - al[i] < 300: continue
                m = (ac[j] - ac[i]) / (al[j] - al[i])
                if abs(m) > .25: continue
                k = (np.abs(ac - (ac[i] + m * (al - al[i]))) < 8) & ~used
                if bi is None or k.sum() > bi.sum(): bi = k
        if bi is None or bi.sum() < 3: return None
        used |= bi; rows.append(np.where(bi)[0])
    return sorted(rows, key=lambda k: ac[k].mean())

def resample(img, M, u0, u1, v0, v1, s, border=0):
    nu, nv = int(round((u1 - u0) * s)), int(round((v1 - v0) * s))
    U, V = np.meshgrid(u0 + (np.arange(nu) + .5) / s, v0 + (np.arange(nv) + .5) / s)
    q = M(np.stack([U.ravel(), V.ravel()], 1)).astype(np.float32).reshape(nv, nu, 2)
    return cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

def crossing(p, th, i, step):
    while 0 <= i + step < len(p):
        a, b = p[i], p[i + step]
        if a >= th > b: return i + step * (a - th) / (a - b + 1e-9)
        i += step

def inside(M, pts, g):
    c = M(pts); return c.min() >= 1 and c[:, 0].max() <= g.shape[1] - 2 and c[:, 1].max() <= g.shape[0] - 2

def around(p, M, u, v0, v1, g, k, R):
    """孔の両側の明るさ。写真の外は黒く読まれるので、全部が写っている側だけを使う"""
    x = [q.ravel() for q, a, b in ((p[:, :k], -R, k / S - R), (p[:, -k:], R - k / S, R)) if inside(M, [[u + i, j] for i in (a, b) for j in (v0, v1)], g)]
    return np.median(np.concatenate(x)) if x else None

def measure_hole(g, M, u, v, s=40, R=2.3):
    """予測位置の周りを展開し、4辺の半値点から孔中心をサブピクセルで測る"""
    if not inside(M, [[u - 1.5, v - 1.9], [u + 1.5, v - 1.9], [u - 1.5, v + 1.9], [u + 1.5, v + 1.9]], g): return None
    p = resample(g, M, u - R, u + R, v - R, v + R, s).astype(np.float32); m = len(p) // 2; k = s // 2
    hi = np.median(p[m - k:m + k, m - k:m + k]); lo = around(p[m - k:m + k], M, u, v - .5, v + .5, g, k, R)
    if lo is None or hi - lo < 25: return None
    th = (hi + lo) / 2; pu, pv = np.median(p[m - k:m + k], 0), np.median(p[:, m - k:m + k], 1)
    e = [crossing(pu, th, m, -1), crossing(pu, th, m, 1), crossing(pv, th, m, -1), crossing(pv, th, m, 1)]
    if None in e or abs((e[1] - e[0]) / s - HOLE_L) > .3 or abs((e[3] - e[2]) / s - HOLE_W) > .35: return None
    return u + ((e[0] + e[1]) / 2 + .5) / s - R, v + ((e[2] + e[3]) / 2 + .5) / s - R

def measure_clipped(g, M, u, row, s=40, R=2.3):
    """写真の端で切れた孔: 内側の辺と長手方向の2辺だけで測る"""
    sg = 1 if row == 0 else -1; e = row * D + sg * HOLE_W / 2
    if not inside(M, [[u + a, e + sg * b] for a in (-1.5, 1.5) for b in (.5, -.7)], g): return None
    v0, v1 = (e - .7, e + .5) if sg > 0 else (e - .5, e + .7); q = int(.45 * s); k = s // 2
    p = resample(g, M, u - R, u + R, v0, v1, s).astype(np.float32); pu = np.median(p[:q] if sg > 0 else p[-q:], 0); m = len(pu) // 2
    hi, lo = np.median(pu[m - k:m + k]), around(pu[None], M, u, *((v0, v0 + q / s) if sg > 0 else (v1 - q / s, v1)), g, k, R)
    if lo is None or hi - lo < 25: return None
    th = (hi + lo) / 2; a, b = crossing(pu, th, m, -1), crossing(pu, th, m, 1); pv = np.median(p[:, m - k:m + k], 1)
    d = crossing(pv, th, 2, 1) if sg > 0 else crossing(pv, th, len(pv) - 3, -1)
    if None in (a, b, d) or abs((b - a) / s - HOLE_L) > .3: return None
    return u + ((a + b) / 2 + .5) / s - R, v0 + (d + .5) / s - sg * HOLE_W / 2

def fit_lattice(rgb):
    g = gray_of(rgb); best = one = None
    for f in SCALES:                                 # 2列で8個以上見つかった縮尺を採用。なければ最も多い縮尺
        half = g if f == 1 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); b = hole_blobs(half)
        for vert in (True, False):                   # 孔の長辺はフィルム幅方向 → 長手方向が縦か横かが分かる
            q = b[(b[:, 2] > b[:, 3]) == vert]
            if len(q) < 6: continue
            al, ac = (q[:, 1], q[:, 0]) if vert else (q[:, 0], q[:, 1]); r = find_rows(al, ac)
            if r and (best is None or sum(map(len, r)) > best[0]): best = (sum(map(len, r)), vert, al, ac, r, f)
        if one is None or len(b) > len(one[0]): one = (b, half.shape, f)
        if best and best[0] >= 8: break
    single = best is None
    if single:                                       # 片側の列しか見えない → 列1本から相似変換で始める
        b, hs, f = one
        if len(b) < 5: raise RuntimeError("送り穴が見つからない")
        vert = bool(np.median(b[:, 2] - b[:, 3]) > 0); al, ac = (b[:, 1], b[:, 0]) if vert else (b[:, 0], b[:, 1]); rows = [np.arange(len(b))]
    else: _, vert, al, ac, rows, f = best
    X = lambda z: (z + .5) / f - .5                  # 縮小画像 → 元画像の座標
    pit = np.median(np.concatenate([np.diff(np.sort(al[k])) for k in rows])); ref = al[rows[0]].min(); src, dst = [], []
    for r, k in enumerate(rows):
        o = k[np.argsort(al[k])]; i = int(round((al[o[0]] - ref) / pit)); row = r if not single else int(ac.mean() > hs[1 if vert else 0] / 2)
        for n, j in enumerate(o):
            if n: i += int(round((al[j] - al[o[n - 1]]) / pit))
            src.append((X(ac[j]), X(al[j])) if vert else (X(al[j]), X(ac[j]))); dst.append((i * P, row * D))
    src, dst = np.array(src, float), np.array(dst, float); dst[:, 0] -= P * round(dst[:, 0].mean() / P)
    if vert: dst[:, 1] = D - dst[:, 1]               # 鏡像にせず回転だけで横向きにそろえる
    shift, shear = 0, 0.
    if single:
        A, _ = cv2.estimateAffinePartial2D(dst, src); H = np.vstack([A, [0, 0, 1]])
    else:                                            # 2列の対応は±1孔の曖昧さがある。残差では分からないので剪断が最小のものを選ぶ
        cand = []
        for k in (-2, -1, 0, 1, 2):
            d2 = dst.copy(); d2[d2[:, 1] < 1, 0] += k * P; Hk, _ = cv2.findHomography(d2, src, cv2.RANSAC, 12.5 / f)
            if Hk is None: continue
            c = cv2.perspectiveTransform(np.array([[[0, D / 2], [5, D / 2], [0, D / 2 + 5.]]]), Hk)[0]; a1, a2 = c[1] - c[0], c[2] - c[0]
            cand.append((abs(np.degrees(np.arcsin(a1 @ a2 / np.hypot(*a1) / np.hypot(*a2)))), k, Hk))
        shear, shift, H = min(cand, key=lambda x: x[0])
    M = FilmMap(H)
    for it in range(4):                              # 予測 → 実測 → 当てはめ の反復
        pts = [(i, r) + m for i in range(-9, 10) for r in (0, 1) for m in [measure_hole(g, M, i * P, r * D) or measure_clipped(g, M, i * P, r)] if m]
        pts = np.array(pts)
        if len(pts) < 6 or len(set(pts[:, 1])) < 2: raise RuntimeError(f"孔の実測が不足 ({len(pts)})")
        mm = np.stack([pts[:, 0] * P, pts[:, 1] * D], 1); px = M(pts[:, 2:4]); H, _ = cv2.findHomography(mm, px, 0)
        if H is None: raise RuntimeError("射影変換が求まらない")
        N = FilmMap(H); N.ur = (mm[:, 0].min(), mm[:, 0].max()); N.full = len(pts) >= 16
        res = px - N(mm); B = N.basis(mm, N.full); w = np.ones(len(pts))
        for _ in range(8):
            c = np.linalg.solve(B.T @ (B * w[:, None]) + 1e-3 * np.eye(B.shape[1]), B.T @ (res * w[:, None]))
            e = np.hypot(*(res - B @ c).T); sg = 1.48 * np.median(e) + .3; w = 1 / (1 + (e / (2 * sg)) ** 2)
        if it: N.c = c
        M = N
    q = M([[0, 0], [0, D]]); ppm = np.hypot(*(q[1] - q[0])) / D
    return M, dict(vertical=bool(vert), n_holes=len(pts), rms_h=float(np.sqrt((res ** 2).sum(1).mean()) / ppm), rms=float(np.sqrt((e ** 2).mean()) / ppm),
                   px_per_mm=float(ppm), shear=float(shear), row_shift=int(shift), single_row=single, scale=f)

def u_of_px(M, xy):
    """元画像の座標 → 長手方向の位置 u [mm]。保存した center_px を今の格子に合わせ直す"""
    u = np.arange(-45, 45, .01); q = M(np.stack([u, np.full_like(u, D / 2)], 1)); return float(u[np.argmin(np.hypot(*(q - np.asarray(xy, float)).T))])

def u_range(M, shape):
    u = np.arange(-45, 45, .25); q = M(np.stack([u, np.full_like(u, D / 2)], 1)); ok = (q[:, 0] > 0) & (q[:, 1] > 0) & (q[:, 0] < shape[1]) & (q[:, 1] < shape[0])
    return np.floor(u[ok].min()), np.ceil(u[ok].max())


def visible(M, shape):
    """コマの高さ全体が写真に入っている長手方向の範囲 [mm]。縁がこの外にあれば、その縁は写っていない"""
    u = np.arange(-45, 45, .05); lo, hi = [], []
    for v in np.linspace(NOMINAL["T"], NOMINAL["B"], 5):
        q = M(np.stack([u, np.full_like(u, v)], 1)); ok = u[(q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] <= shape[1] - 1) & (q[:, 1] <= shape[0] - 1)]; lo.append(ok.min()); hi.append(ok.max())
    return float(max(lo)), float(min(hi))


# ================= 3. コマの枠 =================
WHOLE = (-np.inf, np.inf)            # 切り口が写っていない
def robust(A, y, noise):
    w = np.ones(len(y))
    for _ in range(10): c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]; e = np.abs(y - A @ c); w = 1 / (1 + (e / (2 * (1.48 * np.median(e) + noise))) ** 2)
    return c

def film_ends(L, u0, vis):
    """フィルムの切り口より外を塗りつぶした帯と、フィルムのある範囲 [mm] を2通り(コマの高さで最も内側、高さの中央)。
    切り口の外は透過光だけで、送り穴の中と同じ明るさになる。そのままだと、満点の縁に見える"""
    h, n = L.shape; u, v = u0 + (np.arange(n) + .5) / S, -4.5 + (np.arange(h) + .5) / S; light, base = [], []
    def sample(u_, v_):
        i0, i1, j0, j1 = [round(t * S) for t in (u_ - .5 - u0, u_ + .5 - u0, v_ - .8 + 4.5, v_ + .8 + 4.5)]
        if i0 < 0 or i1 > n: return None
        p = L[j0:j1, i0:i1]; return None if (p < 1.2).mean() > .02 else float(np.median(p))     # 1.2 未満は写真の外
    for i in range(int(np.ceil(u0 / P)), int(np.floor((u0 + n / S) / P)) + 1):
        for v_ in (0., D):
            for k, q in ((i, light), (i + .5, base)):                       # 穴の中=透過光、穴の間=未露光部
                x = sample(k * P, v_); q += [] if x is None else [(k * P, v_, x)]
    if not light or not base: return L, WHOLE, WHOLE
    q, b = np.array(light), np.array(base); z = b[b[:, 2] < np.median(q[:, 2]) - END_GAP[0], 2]      # 切り口の外では、穴の間も透過光。未露光部だけを使う
    if not len(z): return L, WHOLE, WHOLE
    q = q[q[:, 2] > np.median(z)]      # ライトボックスの外などの暗い所は、透過光ではない
    if len(q) < 6: return L, WHOLE, WHOLE
    X = lambda a, b: np.stack([np.ones_like(a), a / 25, b / D], -1); c = robust(X(q[:, 0], q[:, 1]), q[:, 2], .01); gap = X(b[:, 0], b[:, 1]) @ c - b[:, 2]; b_ = b[gap > END_GAP[0]]; gap = gap[gap > END_GAP[0]]
    if len(gap) < 3: return L, WHOLE, WHOLE
    lit = L > np.float32(c[0] + c[1] * u / 25 + (c[2] * v / D)[:, None] - min(np.percentile(gap, 25), END_GAP[1]) / 2)
    a, b = round((2.4 + 4.5) * S), round((25.8 + 4.5) * S); seen = np.flatnonzero((u > vis[0]) & (u < vis[1])); s0, s1 = seen[0], seen[-1] + 1
    share = lit[a:b].mean(0); m = S // 2; z = lit[a:a + (b - a) // m * m].reshape((b - a) // m, m, n).mean(1); mixed = ((z > END_MIXED[0]) & (z < END_MIXED[1])).sum(0)
    out = share >= END_COLUMN; part = out | (share >= END_COLUMN_BORDER) & (mixed <= END_MIXED_MAX)      # 傾いた切り口は、写真の端では高さの一部にしか写らない。コマの間の反射はまだらなので除く
    dark = np.median(b_[:, 2]) - END_GAP[0]; box = np.flatnonzero(np.median(L[a:b, s0:s1], 0) >= dark) + s0; k, w = round(END_BOX_BLUR * S), round(END_BOX_BEYOND * S)
    is_film = lambda i, j: min(np.median(L[round((v_ - .8 + 4.5) * S):round((v_ + .8 + 4.5) * S), i:j]) for v_ in (0., D)) >= dark
    if not len(box): return L, WHOLE, WHOLE
    x0, x1 = box[0], box[-1] + 1      # 両端の、未露光部より暗い列はライトボックスの外(送り穴の列が明るければ、隣のコマの像)。その手前で切れた透過光も、写真の端と同じに扱う。端のぼけも除く
    if x0 > s0 and not is_film(max(x0 - w, s0), x0): s0 = x0 + np.argmax(part[x0:min(x0 + k, x1)])
    if x1 < s1 and not is_film(x1, min(x1 + w, s1)): s1 = x1 - np.argmax(part[max(x1 - k, x0):x1][::-1])
    out = out[s0:s1]; part = part[s0:s1]
    for d in (1, -1): out[::d][:int(np.argmin(np.r_[part[::d], False]))] = True
    e = np.flatnonzero(np.diff(np.r_[0, out, 0])) + s0; runs = [r for r in e.reshape(-1, 2) if r[1] - r[0] >= (END_RUN_BORDER if r[0] == s0 or r[1] == s1 else END_RUN) * S]      # 写真の端で切れた光は、短くてもよい
    if not runs: return L, WHOLE, WHOLE
    z = np.r_[s0, np.ravel(runs), s1].reshape(-1, 2); x0, x1 = z[np.argmax(z[:, 1] - z[:, 0])]; mid = (x0 + x1) // 2        # 透過光で区切られた、最も長い区間がこのフィルム
    def cover(L, lit, mid):                                                 # 右側の切り口より外を、すぐ内側の明るさで塗る
        m, k, f = S // 2, round(END_RUN * S), round(END_FILL * S); at = lambda y: np.clip((y - (a + b) / 2) / ((b - a) / 2), -1, 1); T = lambda t: np.stack([np.ones_like(t), t, t * t], -1); t, x = [], []
        for y in range(a, b - m + 1, m):
            r = np.convolve(lit[y:y + m, mid:].mean(0) > .5, np.ones(k, int), "valid") == k
            if r.any(): t.append(y + m / 2); x.append(mid + float(np.argmax(r)))
        if len(t) < 6: return None
        line = T(at(np.arange(h) + .5)) @ robust(T(at(np.array(t))), np.array(x), .01 * S); st = np.clip(np.round(line - END_RIM * S).astype(int), f, n); L = L.copy()
        for y in range(h): L[y, st[y]:] = L[y, st[y] - f:st[y]].mean()
        return L, float(line[a:b].min()), float(line[(a + b) // 2])
    beyond = lambda lit, x, end: np.pad(lit[:, :end], ((0, 0), (0, round(END_RUN * S))), constant_values=True) if end - x < END_RUN * S else lit      # 短い光は、写真の端の先にも続いているとみなす
    lo, hi = WHOLE; lm, hm = WHOLE
    if x1 < s1 and (r := cover(L, beyond(lit, x1, s1), mid)): L, hi, hm = r[0], float(u0 + r[1] / S), float(u0 + r[2] / S)
    if x0 > s0 and (r := cover(L[:, ::-1], beyond(lit[:, ::-1], n - x0, n - s0), n - mid)): L, lo, lm = r[0][:, ::-1], float(u0 + (n - r[1]) / S), float(u0 + (n - r[2]) / S)
    return np.ascontiguousarray(L), (lo, hi), (lm, hm)

def box_step(L, w, gap):
    c = np.cumsum(np.insert(L, 0, 0, axis=1), axis=1); n = L.shape[1]; o = np.zeros_like(L); i = np.arange(w + gap, n - w - gap)
    o[:, i] = ((c[:, i + gap + w] - c[:, i + gap]) - (c[:, i - gap] - c[:, i - gap - w])) / w; return o

def vote(d):   # d = 縁の先が暗くなる量。逆に明るくなる行は減点(未露光より明るい像は存在しない)
    return np.where(d > 0, np.clip(d / STEP_TAU, 0, 1), 1.5 * np.clip(d / STEP_TAU, -1, 0))

BOWS = np.arange(-.35, .36, .05)
def coarse(L, u0, u1, phis=None, near=None, W=None, clear=None):
    """36mm枠の左右の縁と、38mm離れた隣コマの縁を同時に照合する。phis=許す位相の一覧。near(手動の中心)があれば位相は見ない。W=コマ長(前後0.3mmだけを探す。なければ W_RANGE)。clear=許す中心の一覧"""
    s = S // 2; H = cv2.resize(L, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); a, b, bl = int((2.4 + 4.5) * s), int((25.8 + 4.5) * s), s // 2
    I = H[a:b]; I = I[:len(I) // bl * bl].reshape(-1, bl, H.shape[1]).mean(1); st = box_step(I, 6, 1); vc = np.linspace(-1, 1, len(I)); nu = I.shape[1]
    EL, ER = np.zeros((len(BOWS), nu)), np.zeros((len(BOWS), nu)); fl, fr = vote(-st), vote(st)
    for k, bw in enumerate(BOWS):
        for j, q in enumerate(np.round(bw * (1 - vc ** 2) * s).astype(int)): EL[k] += np.roll(fl[j], -q); ER[k] += np.roll(fr[j], -q)
    EL /= len(I); ER /= len(I)
    def at(E, u): i = np.round((u - u0) * s).astype(int); return np.where((i >= 8) & (i < nu - 8), E[np.clip(i, 0, nu - 1)], 0.)
    lo, hi = W_RANGE if W is None else (W - W_ROLL, W + W_ROLL); mid = (u0 + u1) / 2; cs = np.arange(mid - FRAME_PITCH / 2, mid + FRAME_PITCH / 2, .05); best = np.full(len(cs), -9.); Wb = np.zeros(len(cs))
    for W in np.arange(lo, hi + .05, .1):
        for k in range(len(BOWS)):
            m = len(BOWS) - 1 - k
            sc = at(EL[k], cs - W / 2) + at(ER[m], cs + W / 2) + at(EL[k], cs - W / 2 + FRAME_PITCH) + at(ER[m], cs + W / 2 - FRAME_PITCH)
            up = sc > best; best[up] = sc[up]; Wb[up] = W
    if near is not None: best = np.where(np.abs(cs - near) < PHASE_TOL, best, -9)
    elif phis: best = np.where(np.min([np.abs(wrap(cs - p)) for p in phis], 0) < PHASE_TOL, best, -9)
    if clear is not None: best = np.where((np.abs(cs[:, None] - clear) <= CLEAR_TOL).any(1), best, -9)
    i = int(np.argmax(best)); far = np.abs(cs - cs[i]) > 1
    return dict(c=float(cs[i]), W=float(Wb[i]), score=float(best[i]), alt=float(best[far].max()))

def fit_curve(Dm, x0, ts, offs, tilts, bows):
    """x(t) = x0 + o + a t + b (1-t^2) を、縁の強さの合計が最大になるように選ぶ。
    濃い像では頭打ちで同点が並ぶので、ほぼ同点の中では、頭打ちにしない段差が最大のものを選ぶ。得点は最高点のまま"""
    C = np.clip(Dm, -EDGE_CAP, EDGE_CAP); C = np.where(C < 0, 1.5 * C, C); J = np.arange(len(C))[:, None]; V, W = [], []
    for b in bows:
        for a in tilts:
            X = np.round(((x0 + a * ts + b * (1 - ts ** 2))[:, None] + offs[None]) * S).astype(int); ok = (X >= 0) & (X < C.shape[1])
            X = np.clip(X, 0, C.shape[1] - 1); V.append(np.where(ok, C[J, X], 0).mean(0)); W.append(np.where(ok, Dm[J, X], 0).mean(0, dtype=float))
    V, W = np.array(V) / EDGE_CAP, np.array(W); n, i = divmod(int(np.argmax(np.where(V >= V.max() - EDGE_TIE, W, -9))), len(offs))
    return float(V.max()), float(offs[i]), float(tilts[n % len(tilts)]), float(bows[n // len(tilts)])

def rows(L, v0, v1):                                  # 幅方向 0.5mm ごとの平均
    bl = S // 2; I = L[int((v0 + 4.5) * S):int((v1 + 4.5) * S)]; return I[:len(I) // bl * bl].reshape(-1, bl, L.shape[1]).mean(1)

def refine_lr(L, u0, d):
    I = rows(L, 2.2, 26); G = box_step(I, 5, 0); ts = np.linspace(-1, 1, len(I)); r = {}
    for k, sg, x in (("L", -1, d["c"] - d["W"] / 2), ("R", 1, d["c"] + d["W"] / 2)):
        fit = lambda x, w: fit_curve(sg * G, x - u0, ts, np.arange(-w, w + .001, .025), np.arange(-.2, .21, .05), np.arange(-.45, .46, .05)); s_, o, a_, b_ = fit(x, .7)
        if abs(o) > .49:                                  # 範囲の外の縁に、傾きと弓で無理に届かせると四隅が歪む。端の近くで見つけたら、そこからもう一度当てはめる
            z = fit(x + o + b_, .2)
            if z[0] >= STRONG and z[0] > s_ + EDGE_TIE: x += o + b_; s_, o, a_, b_ = z
        r[k] = dict(pos=x + o, tilt=a_, bow=b_, s=s_)     # pos: 端の位置。中央は pos+bow
    return r

# ---- コマとコマの間。必ず素抜けで、コマ送りが規則的なら幅は一定 ----
def gap_widths(L, u0, seen, e):
    """このコマの縁と隣のコマの縁の間隔。両方ともはっきり測れた側だけ。seen=フィルムの写っている範囲"""
    I = rows(L, 2.2, 26); G = box_step(I, 5, 0); ts = np.linspace(-1, 1, len(I)); out = []
    for k, sg in (("L", -1), ("R", 1)):
        if e[k]["s"] < STRONG: continue
        m = e[k]["pos"] + e[k]["bow"]; x = m + sg * GAP_AT; s_, o, _, b_ = fit_curve(-sg * G, x - u0, ts, np.arange(-GAP_REACH, GAP_REACH + .001, .025), np.arange(-.2, .21, .05), np.arange(-.45, .46, .05)); n = x + o + b_
        if s_ >= STRONG and seen[0] + GAP_ROOM < n < seen[1] - GAP_ROOM: out.append(sg * (n - m))
    return out

def refine_pair(L, u0, x0, gap, sg):
    """x0 の前後で、このコマの縁(sg: 右 +1、左 -1)と、間の幅だけ離れた隣のコマの縁を同時に当てはめる。(得点の和, 縁)"""
    I = rows(L, 2.2, 26); G = box_step(I, 5, 0); ts = np.linspace(-1, 1, len(I)); J = np.arange(len(I))[:, None]; k = round(PAIR_GAP / .05); os_ = np.arange(-round(PAIR_REACH / .05), round(PAIR_REACH / .05) + 1) * .05; wide = np.arange(-round(PAIR_REACH / .05) - k, round(PAIR_REACH / .05) + k + 1) * .05; V, W, shape = [], [], []
    def along(D_, x, o):
        X = np.round((x[:, None] + o[None]) * S).astype(int); d = np.where((X >= 0) & (X < D_.shape[1]), D_[J, np.clip(X, 0, D_.shape[1] - 1)], 0); c = np.clip(d, -EDGE_CAP, EDGE_CAP); return np.where(c < 0, 1.5 * c, c).mean(0) / EDGE_CAP, d.mean(0)
    for b in np.arange(-3, 4) * .15:
        for a in np.arange(-2, 3) * .1:
            x = x0 - u0 + a * ts + b * (1 - ts ** 2); own, st = along(sg * G, x, os_); nb, sn = along(-sg * G, x + sg * gap, wide); n = len(os_); top = lambda q: np.max([q[j:j + n] for j in range(2 * k + 1)], 0)
            V.append(own + top(nb)); W.append(st + top(sn)); shape.append((a, b, own))
    V, W = np.array(V), np.array(W); i, j = divmod(int(np.argmax(np.where(V >= V.max() - EDGE_TIE, W, -9))), len(os_)); a, b, own = shape[i]
    return float(V.max()), dict(pos=float(x0 + os_[j]), tilt=float(a), bow=float(b), s=float(own[j]))

def disputed(L, u0, x0, sg, e):
    """隣のコマの縁から決めた縁 e(x0 の前後を探した)と違う所に、このコマ自身の縁らしい線があるか"""
    I = rows(L, 2.2, 26); s_, o, _, b_ = fit_curve(sg * box_step(I, 5, 0), x0 - u0, np.linspace(-1, 1, len(I)), np.arange(-PAIR_REACH, PAIR_REACH + .001, .025), np.arange(-.2, .21, .05), np.arange(-.45, .46, .05)); return s_ >= WEAK and abs(x0 + o + b_ - e["pos"] - e["bow"]) > PAIR_OWN + TIE

def darkness(L, u0, u1, seen, W):
    """コマの中心を0.1mmずつ動かし、左右の縁のすぐ外が、付近(両隣6mm)の最も明るい所よりどれだけ暗いか。0なら素抜け。左右の悪い方。(中心, 暗さ)"""
    I = rows(L, 2.4, 25.8); h, n = I.shape; ts = np.linspace(-1, 1, h); J = np.arange(h)[:, None]; c = np.cumsum(np.pad(I, ((0, 0), (1, 0))), 1); mean = lambda w: ((c[:, w:] - c[:, :-w]) / w).astype(np.float32)
    lo, hi = max(int((seen[0] - u0) * S), 0), min(int((seen[1] - u0) * S), n); sm, rc, q, span = 12, 6 * S, round((CLEAR[1] - CLEAR[0]) * S), round(sum(CLEAR) * S); ref = np.full((h, n + 2 * rc), -99., np.float32); ref[:, rc + lo:rc + hi - sm + 1] = mean(sm)[:, lo:hi - sm + 1]
    top = cv2.dilate(ref, np.ones((1, rc), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE); core = mean(q); cs = np.arange((u0 + u1) / 2 - FRAME_PITCH / 2, (u0 + u1) / 2 + FRAME_PITCH / 2 - .05, .1); out = np.full((2, len(cs)), -np.inf)
    for r, sg in zip(out, (-1, 1)):
        x = (cs + sg * W / 2 - u0) * S; a = np.round(x if sg > 0 else x - span).astype(int); ok = (a - 12 - 60 >= lo) & (a + span + 12 + 60 <= hi)      # 間の外に0.3mm空けて比べる。比べる所が1.5mm以上写っている側だけ
        if ok.any(): a = a[ok]; m = np.minimum(top[:, a - 12 - sm + 1], top[:, a + span + 12 + rc]); r[ok] = np.min([np.clip(m - core[J, a + round(CLEAR[0] * S) + np.round(b * (1 - ts ** 2) * S).astype(int)[:, None]], 0, EDGE_CAP).mean(0) for b in np.arange(-3, 4) * .1], 0)
    d = out.max(0); return cs, np.where(np.isfinite(d), d, np.nan)

def refine_tb(L, u0, uL, uR, T0, B0, half):
    i0, i1 = max(int((uL + .6 - u0) * S), 0), min(int((uR - .6 - u0) * S), L.shape[1]); u = u0 + (np.arange(i0, i1) + .5) / S; bl = S // 2; m = len(u) // bl * bl
    keep = (np.abs((u[:m] + P / 2) % P - P / 2) > 1.25).reshape(-1, bl).all(1); X = L[:, i0:i0 + m].reshape(len(L), -1, bl).mean(2)[:, keep].T
    tu = (u[:m].reshape(-1, bl).mean(1)[keep] - (uL + uR) / 2) / ((uR - uL) / 2); G = box_step(X, 5, 0); r = {}
    for k, sg, c in (("T", -1, T0), ("B", 1, B0)):
        s_, o, a_, b_ = fit_curve(sg * G, c + 4.5, tu, np.arange(-half, half + .001, .025), np.arange(-.25, .26, .05), np.arange(-.1, .11, .05))
        r[k] = dict(pos=c + o, tilt=a_, bow=b_, s=s_)
    return r

def circ_median(x):
    x = np.array(x); z = np.angle(np.exp(2j * np.pi * x / P).mean()) / 2 / np.pi * P; e = (x - z + P / 2) % P - P / 2; return float((z + np.median(e)) % P)

def wrap(x): return (x + P / 2) % P - P / 2
def turned(v):
    """フィルムを180度回して置いたときの基準。位相は符号が変わり、上辺と下辺が入れ替わる"""
    return dict(v, phi=None if v["phi"] is None else float(-v["phi"] % P), T=D - v["B"], B=D - v["T"])
def misfit(v, c=None, T=None, B=None):
    """基準 v との合わなさ。c=コマ中心, T,B=上下辺(分からないものは None)"""
    z = min(abs(wrap(c - v["phi"])) / PHASE_SD, 4) if c is not None and v["phi"] is not None else 0.
    return z + sum(min(abs(x - v[k]) / TB_SD, 4) for k, x in (("T", T), ("B", B)) if x is not None)
def tb_mean(c): return c["pos"] + c["bow"] * 2 / 3    # 上下辺の平均の位置

def phase_center(u, ways): return min((u - wrap(u - v["phi"]) for v in ways), key=lambda x: abs(x - u))      # ロールの位相に合う、最も近い中心
def guess(m, sg, roll, ways):
    """反対側の縁の位置 m から、縁の位置を決める。(コマ長だけ, 位相に合う中心で折り返し, ばらつきの小さい方を重く見た平均)"""
    x = m + sg * roll["W"]
    if roll["phi"] is None: return x, x, x
    y = 2 * phase_center(m + sg * roll["W"] / 2, ways) - m; a, b = roll["W_sd"] ** -2, (2 * roll["phi_sd"]) ** -2; return x, y, (a * x + b * y) / (a + b)

def decide(L, u0, u1, c0, roll, near=None, info=None):
    """ロール共通値 roll(phi,W,T,B,rev) を使った最終決定と確信度"""
    ways = [roll, turned(roll)] if roll.get("rev") else [roll]       # rev: 180度回して置いたコマがロールにある
    away = roll["W"] + W_ROLL < W_RANGE[0] or roll["W"] - W_ROLL > W_RANGE[1]         # コマ長が既定の範囲から大きく外れたカメラでだけ、ロールのコマ長に合わせて探す
    c = coarse(L, u0, u1, [v["phi"] for v in ways if v["phi"] is not None], near, roll["W"] if away else None); e = refine_lr(L, u0, c); why = []
    sL, sR = e["L"]["s"], e["R"]["s"]; margin = c["score"] - c["alt"]; agree = near is not None or abs(c["c"] - c0["c"]) < AGREE
    src = {"L": "測定", "R": "測定"}; raw = dict(e); clash = None; middle = lambda c: c["pos"] + c["bow"]; put = lambda m, b, s: dict(pos=m - b, tilt=0., bow=b, s=s)
    if max(sL, sR) >= STRONG:
        for k, o, sg in (("L", "R", -1), ("R", "L", 1)):
            wide = abs((e["R"]["pos"] + e["R"]["bow"]) - (e["L"]["pos"] + e["L"]["bow"]) - roll["W"]) > .8 and e[k]["s"] < STRONG
            if e[k]["s"] < WEAK or (wide and e[k]["s"] < e[o]["s"]):
                x, y, m = guess(middle(e[o]), sg, roll, ways); clash = (k, o, sg, x) if abs(x - y) > INFER_TOL else None; e[k] = put(m, -e[o]["bow"], e[k]["s"]); src[k] = "推定"; why.append(f"{'左' if k == 'L' else '右'}辺は反対側の縁とロール値から推定")
        conf = "HIGH" if "推定" not in src.values() else "ESTIMATED"
    else:
        conf = "REVIEW"; why.append("左右の縁がどちらも弱い(ほぼ未露光・かぶり等)")
        for k, sg in (("L", -1), ("R", 1)):
            if e[k]["s"] < WEAK: e[k] = dict(pos=c["c"] + sg * roll["W"] / 2, tilt=0., bow=0., s=e[k]["s"]); src[k] = "仮置き"
    film = info.get("film", WHOLE) if info else WHOLE; e0, s0 = dict(e), dict(src); mid = {k: e0[k]["pos"] + e0[k]["bow"] for k in "LR"}; lim = dict(L=film[0], R=film[1]); doubt = []; fm = info.get("film_mid", film) if info else film; lim_mid = dict(L=fm[0], R=fm[1])
    clear = lambda k, sg: s0[k] == "測定" and sg * (lim[k] - mid[k]) > END_BLUR       # 切り口に邪魔されずに測れている
    for k, o, sg in (("L", "R", -1), ("R", "L", 1)):  # 切り口と重なる縁は塗りつぶされて見えないので、反対側の縁とコマ長から決める
        if s0[o] != "測定" or e0[o]["s"] < STRONG: continue
        x = mid[o] + sg * roll["W"]; over = sg * (x - lim[k]); off = abs(mid[k] - x)
        if over <= -END_BLUR:                        # 推定した位置は切り口から離れているので、そこに縁があれば測れる
            if np.isfinite(lim[k]) and e0[k]["s"] < STRONG: doubt.append("コマの縁がフィルムの切り口に隠れている疑いがある")
            continue
        if over > END_OVER: doubt.append("コマの途中でフィルムが切れている")
        elif not clear(o, -sg): doubt.append("フィルムの切り口の近くで、縁の位置がコマ長と合わない")
        elif clear(k, sg) and e0[k]["s"] >= STRONG: doubt += ["フィルムの切り口の近くで、縁の位置がコマ長と合わない"] if off > WEAK_WIDTH else []
        elif not (clear(k, sg) and e0[k]["s"] >= WEAK and off < END_NEAR):
            x = lim[k] + sg * min(max(over, -END_RIM), 0.); b = e0[o]["bow"]; e[k] = dict(pos=x + b, tilt=0., bow=-b, s=e0[k]["s"]); src[k] = "推定"
            if sg * (lim_mid[k] - (mid[o] + sg * roll["W"])) >= END_BLUR and not (s0[k] == "測定" and e0[k]["s"] >= WEAK and off < END_NEAR): doubt.append("コマの縁がフィルムの切り口に隠れている疑いがある")      # 傾いた切り口。中央では、推定した位置まで縁が見えるはず
            conf = "ESTIMATED"; why = [w for w in why if "切り口" in w] + [f"{'左' if k == 'L' else '右'}辺はフィルムの切り口と重なるので、反対側とロールのコマ長から推定"]
    if any(src[k] == "推定" and np.isfinite(lim[o]) for k, o in ("LR", "RL")): doubt.append("コマの縁がフィルムの切り口に隠れている疑いがある")   # もとにした縁が本物でないかもしれない
    if doubt: conf = "REVIEW"; why += list(dict.fromkeys(doubt))
    small = margin < MARGIN_MIN; mL, mR = middle(e["L"]), middle(e["R"])
    if not agree and src["L"] == src["R"] == "測定" and min(sL, sR) >= WEAK and abs(mR - mL - roll["W"]) <= WEAK_WIDTH:      # 左右とも測れてコマ長も合うなら、位相を使わずロールのコマ長だけで探し直し、同じ位置になれば食い違いとしない
        z = refine_lr(L, u0, coarse(L, u0, u1, W=roll["W"])); agree = abs(sum(z[k]["pos"] + z[k]["bow"] for k in "LR") - mL - mR) / 2 < AGREE
    if roll["phi"] is not None and not doubt and not any("切り口" in w for w in why) and (small or not agree or conf != "HIGH"):      # 弱い縁と位置の疑いを、コマの間で確かめる
        vis = info.get("vis", WHOLE) if info else WHOLE; dark = []; by_end = lambda x, sg: sg * ((film[1] if sg > 0 else film[0]) - x) < END_BLUR
        def pair(xs, sg):                            # 隣のコマの縁と合わせて測った縁、隣の縁が見えているか(和から自分の得点を引いて比べる)、このコマ自身の線と食い違うか
            z = [(*refine_pair(L, u0, x, roll["gap"], sg), x) for x in xs if not by_end(x, sg)] if roll["gap"] else []; z = max(z, key=lambda t: t[0], default=(0,)); return (z[1], z[0] - z[1]["s"] >= WEAK, disputed(L, u0, z[2], sg, z[1])) if z[0] >= PAIR_MIN else (None, False, False)
        def only(c):                                 # 位相に合う位置のうち、間が素抜けになるのはここだけか
            if not dark: dark.extend(darkness(L, u0, u1, (max(film[0], vis[0]), min(film[1], vis[1])), roll["W"]))
            cs, d = dark; d = np.where(np.isnan(d), 9., d); z = np.abs((cs - c + 19) % 38 - 19); ph = np.min([np.abs(wrap(cs - v["phi"])) for v in ways], 0) < PHASE_TOL; return np.append(d[z <= CLEAR_TOL], 9).min() <= CLEAR_MAX and np.append(d[(z > 1) & ph], 9).min() >= DARK_MIN
        if conf == "REVIEW":                         # 左右とも弱い
            c1 = phase_center(c["c"], ways); z = {k: pair([c1 + sg * roll["W"] / 2], sg) for k, sg in (("L", -1), ("R", 1))}; f = {k: (z[k][0] if z[k][1] else None) if np.isfinite(lim[k]) else z[k][0] or (raw[k] if raw[k]["s"] >= WEAK else None) for k in "LR"}; how = {k: "測定" if f[k] is raw[k] else "推定" for k in "LR"}; ok = not (z["L"][2] or z["R"][2])
            for k, o, sg in (("L", "R", -1), ("R", "L", 1)):
                if f[k] is None and f[o] is not None: x, y, m = guess(middle(f[o]), sg, roll, ways); f[k] = put(m, -f[o]["bow"], raw[k]["s"]); ok = ok and abs(x - y) <= INFER_TOL and not np.isfinite(lim[k])       # 切り口のある側では、縁が隠れているかもしれない
            if f["L"] and ok:
                a, b = middle(f["L"]), middle(f["R"]); c1 = (a + b) / 2
                if abs(b - a - roll["W"]) <= WEAK_WIDTH and abs(c1 - phase_center(c1, ways)) < PHASE_TOL and only(c1): e.update(f); src.update(how); conf = "ESTIMATED"; why = ["左右の縁が弱いので、コマの間の素抜けで位置を確かめた"]
        for k, o, sg in (("L", "R", -1), ("R", "L", 1)):
            if conf == "ESTIMATED" and src[k] == "推定" and src[o] == "測定" and "反対側の縁" in why[0]:       # 片側を推定した。2通りの推定が食い違うときは、両方の近くを探す
                x, y, m = guess(middle(e[o]), sg, roll, ways); z, seen, bad = pair([x, y] if clash else [m], sg)
                if seen and near is None and min(abs(middle(z) - x), abs(middle(z) - y)) > WEAK_WIDTH:      # コマ長とも位相とも合わない。このコマだけ間の幅が違うかもしれない
                    if not clash: conf = "REVIEW"; why.append("隣のコマから決めた縁の位置が、コマ長とも位相とも合わない"); break
                    continue
                if seen: e[k] = z; clash = None
                elif z: bad = abs(middle(z) - middle(e[k])) > PAIR_OWN + TIE     # 隣の縁が見えず、このコマの中の線だけで決まった位置は使わない。推定した位置と離れていれば、どちらが本当の縁か分からない
                if bad and near is None and not clash: conf = "REVIEW"; why.append("ほかのコマから決めた縁と違う所に、縁らしい線がある"); break
        mL, mR = middle(e["L"]), middle(e["R"])
        if conf != "REVIEW" and (small or not agree) and only((mL + mR) / 2):
            fit = abs(mR - mL - roll["W"]) <= WEAK_WIDTH; small = agree and not fit      # 片側の縁だけが外れていると、中心のずれは半分で間も合って見えるので、コマ長も確かめる
            if not agree and fit: z = coarse(L, u0, u1, W=roll["W"], clear=dark[0][np.nan_to_num(dark[1], nan=9.) <= CLEAR_MAX]); agree = abs(z["c"] - (mL + mR) / 2) < AGREE and z["score"] - z["alt"] >= MARGIN_MIN
    if clash:                                        # どちらの推定が正しいか分からないので、コマ長だけで決めて要確認
        k, o, sg, x = clash
        if not any("切り口と重なるので" in w for w in why): e[k] = put(x, -e[o]["bow"], e[k]["s"]); mL, mR = middle(e["L"]), middle(e["R"])
        if near is None: conf = "REVIEW"; why.append("推定した縁の位置が、コマ長と位相で食い違う")
    if roll["n"] < 3 and "推定" in (src["L"], src["R"]): conf = "REVIEW"; why.append("ロールのコマ長を測れていないので、推定した縁を信じられない")      # コマ長は既定値
    if small: conf = "REVIEW"; why.append(f"次点の位置と得点差が小さい({margin:.2f})")
    if not agree: conf = "REVIEW"; why.append("単独判定とロール位相を使った判定が異なる")
    q = [refine_tb(L, u0, mL, mR, v["T"], v["B"], .25) for v in ways]                 # 置いた向きは、位相と上下辺が合う方
    b = [max((r[k] for r in q), key=lambda c: c["s"]) for k in "TB"]; b = [tb_mean(c) if c["s"] >= TB_ROLL else None for c in b]      # 得点の高い方の測定値を、両方の向きに使う(向きごとの値だと、辺が見つからない向きが「ずれがない」ことになる)
    z = [misfit(v, (mL + mR) / 2, *b) for v in ways]; way = int(len(z) > 1 and z[1] < z[0]); roll = ways[way]; e.update(q[way])
    if info and "vis" in info:                       # 縁が写真の外にあるはずなら、内側の別の線を拾っている
        lo, hi = info["vis"]; cut = False
        for s, a, b, ok, gap in ((e["L"]["s"], mL, mR - roll["W"], src["R"] == "測定", lambda u: u - lo), (e["R"]["s"], mR, mL + roll["W"], src["L"] == "測定", lambda u: hi - u)):
            b = b if ok else a; sure = s >= STRONG and abs(a - b) <= WEAK_WIDTH      # a=見つけた縁、b=反対側の縁とコマ長から予想した縁
            cut |= min(gap(a), gap(b)) < (0 if sure else CUT_TOL)
        if cut: conf = "REVIEW"; why.append("コマの端が写真に写っていない")
    if conf == "HIGH" and min(sL, sR) < STRONG and abs(mR - mL - roll["W"]) > WEAK_WIDTH: conf = "REVIEW"; why.append("片側の縁が弱く、コマ長がほかのコマと違う")
    for k in "TB":
        src[k] = "測定"
        z = e[k]["pos"] + e[k]["tilt"] * np.linspace(-1, 1, 41) + e[k]["bow"] * (1 - np.linspace(-1, 1, 41) ** 2)
        hole = z.min() < HOLE_W / 2 - INSET if k == "T" else z.max() > D - HOLE_W / 2 + INSET     # 送り穴に食い込む線は像の縁ではない
        if e[k]["s"] < VEDGE_USE or hole: e[k] = dict(pos=roll[k], tilt=0., bow=0., s=e[k]["s"]); src[k] = "ロール値"
    if conf == "HIGH" and src["T"] == src["B"] == "ロール値": conf = "ESTIMATED"; why.append("上下辺ともロール値")
    if conf == "HIGH" and roll["phi"] is None: conf = "ESTIMATED"; why.append("ロールの基準を求められない")
    if info and (info["rms"] > RMS_MAX or info["shear"] > SHEAR_MAX): conf = "REVIEW"; why.append("送り穴の並びが規格と合わない")
    return dict(edges=e, src=src, conf=conf, turned=bool(way), why=" / ".join(why) or "四辺とも整合", coarse=c, margin=margin)

def candidates(u0, u1, c0, roll, way=False):
    """手動で枠を動かすときに吸着する中心の一覧。ロールの位相(逆向きがあれば両方)と、単独判定の位置"""
    mid = (u0 + u1) / 2; ways = [turned(roll) if way else roll] + ([roll if way else turned(roll)] if roll.get("rev") else []); out = []
    grid = [v["phi"] + k * P for v in ways if v["phi"] is not None for k in range(-20, 21)] or [c0["c"] + k * P for k in range(-20, 21)]
    for c in grid + [c0["c"]]:                       # 先に入れた方(そのコマの向き)を優先し、許容差の中で重なるものは省く
        if abs(c - mid) <= 17 and all(abs(c - x) >= PHASE_TOL for x in out): out.append(float(c))
    return sorted(out)

def frame_uv(e, nx, ny, inset, step=1):
    """出力画素 → (u,v)。四辺の曲線の間を補間するので、幅方向の反りによる弓なりも消える"""
    a, b = (np.arange(0, nx + step, step) + .5) / nx, (np.arange(0, ny + step, step) + .5) / ny; A, Bb = np.meshgrid(a, b); q = lambda c, t: c["pos"] + c["tilt"] * t + c["bow"] * (1 - t * t)
    tv, tu = 2 * Bb - 1, 2 * A - 1; l, r, t, m = q(e["L"], tv) + inset, q(e["R"], tv) - inset, q(e["T"], tu) + inset, q(e["B"], tu) - inset
    return l + (r - l) * A, t + (m - t) * Bb

def frame_uv_perf(e, nx, ny, inset, step=1):
    """パーフォレーションまで含める切り出し。上下は直線、左右は辺の曲線を上下辺の外側で止めて使う"""
    a, b = (np.arange(0, nx + step, step) + .5) / nx, (np.arange(0, ny + step, step) + .5) / ny; A, Bb = np.meshgrid(a, b); V = -EDGE + (D + 2 * EDGE) * Bb
    t = np.clip((2 * V - e["T"]["pos"] - e["B"]["pos"]) / (e["B"]["pos"] - e["T"]["pos"]), -1, 1); q = lambda c: c["pos"] + c["tilt"] * t + c["bow"] * (1 - t * t)
    l, r = q(e["L"]) + inset, q(e["R"]) - inset; return l + (r - l) * A, V


# ================= 4. ネガポジ反転 =================
_x = np.arange(256, dtype=np.float32) / 255
SRGB_LUT = np.where(_x <= .04045, _x / 12.92, ((_x + .055) / 1.055) ** 2.4).astype(np.float32)
def linear_gray(rgb, coef=P3_COEF):   # 線形輝度。伝達関数は Display P3 も sRGB も同じ
    return np.maximum(SRGB_LUT[rgb] @ np.array(coef, np.float32), 1e-4)

def upsample(c, nx, ny, step):   # 粗い格子で計算した滑らかな量を全画素へ
    X, Y = np.meshgrid(np.arange(nx, dtype=np.float32) / step, np.arange(ny, dtype=np.float32) / step); return cv2.remap(c.astype(np.float32), X, Y, cv2.INTER_LINEAR)

def base_surface(logI, u0, e, film=WHOLE):
    """コマを囲む未露光部(左右のコマ間帯と、孔の間の余白)から、素抜け濃度+照明の面を2次式で推定"""
    uL, uR = e["L"]["pos"] + e["L"]["bow"], e["R"]["pos"] + e["R"]["bow"]; pts = []
    def add(ua, ub, va, vb):
        if ua < film[0] + END_RIM or ub > film[1] - END_RIM: return       # 切り口の外の透過光は、未露光部ではない
        i0, i1, j0, j1 = [int(round(t)) for t in ((ua - u0) * S, (ub - u0) * S, (va + 4.5) * S, (vb + 4.5) * S)]
        if i0 < 0 or i1 >= logI.shape[1]: return
        p = logI[j0:j1, i0:i1]
        if p.size and p.min() > -8: pts.append(((ua + ub) / 2, (va + vb) / 2, float(np.median(p))))
    for v in np.arange(2, 26, 1.): add(uL - .75, uL - .35, v, v + 1); add(uR + .35, uR + .75, v, v + 1)
    for i in range(int(np.floor(uL / P)), int(np.ceil(uR / P)) + 1): 
        for v in (-.6, D - .6): add((i + .5) * P - .7, (i + .5) * P + .7, v, v + 1.2)
    if len(pts) < 12: return None, 9.
    q = np.array(pts); top = np.percentile(q[:, 2], 90); q = q[q[:, 2] > top - BASE_SPAN]   # かぶった側は素抜けより大きく暗いので丸ごと捨てる
    if len(q) < 12 or np.ptp(q[:, 0]) == 0: return None, 9.               # 縁の外の1列だけでは、左右の傾きが丸め誤差で決まってしまう
    X = lambda u, v: np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], -1); f = lambda u, v: X((u - (uL + uR) / 2) / 18, (v - D / 2) / 12)
    A = f(q[:, 0], q[:, 1]); w = np.ones(len(q))
    for _ in range(15):                              # 像やかぶりが混じった点は必ず暗い側に外れるので、暗い側だけ強く落とす
        c = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([0, 0, 0, .3, .3, .3]), A.T @ (q[:, 2] * w)); r = q[:, 2] - A @ c; sg = 1.48 * np.median(np.abs(r)) + .01
        w = np.where(r < 0, 1 / (1 + (r / sg) ** 2), 1 / (1 + (r / (3 * sg)) ** 2))
    return (lambda u, v: np.clip(f(u, v) @ c, top - BASE_SPAN, top + .15)), float(1.48 * np.median(np.abs(r)))

def tone_params(dens, tone, ok=None):
    """画像の部分の濃度から (lo, hi, gamma) を決める。ok が偽の画素(写真の外)は使わない"""
    d = np.maximum(dens, 0); h, w = d.shape; k = max(1, round(min(h, w) / 800)); z = np.s_[int(.03 * h):int(.97 * h):k, int(.03 * w):int(.97 * w):k]; c = d[z] if ok is None else d[z][ok[z]]
    lo, hi = np.percentile(c, [.5, 99.7]); hi = max(hi, lo + tone["range_min"]); med = float(np.clip(np.median((c - lo) / (hi - lo)), .02, .98))
    return float(lo), float(hi), tone["gamma"] or float(np.clip(np.log(med) / np.log(tone["mid"]), 1.0, 1.6))   # 自動: 中央値を mid へ。上げ過ぎは粒子が目立つので1.6まで

def apply_tone(dens, params, tone, perforation=False):
    """濃度 → ポジ(0..1)。素抜けを黒の基準、上位を白とする"""
    lo, hi, g = params; r = hi - lo; lo, hi = lo + tone["black"] * r, hi - tone["white"] * r; x = np.clip((np.maximum(dens, 0) - lo) / (hi - lo), 0, 1) ** (1 / g)
    return .9 * x + .1 * np.clip((dens + .15) / .15, 0, 1) if perforation else x        # 送り穴=0、未露光の縁=約0.10

TONE = dict(gamma=None, mid=.35, range_min=.30, black=0., white=0.)      # gamma=None は自動


# ================= 5. ロール処理 =================
def pass1(path):
    t = time.time(); rgb, coef = load_image(path); t1 = time.time()
    try: M, info = fit_lattice(rgb)
    except RuntimeError as ex: return dict(path=path, error=str(ex))
    u0, u1 = u_range(M, rgb.shape); R = resample(gray_of(rgb), M, u0, u1, -4.5, D + 4.5, S); info["vis"] = visible(M, rgb.shape); L, info["film"], info["film_mid"] = film_ends(np.log(np.maximum(R.astype(np.float32), 3)), u0, info["vis"])
    c = coarse(L, u0, u1); e = refine_lr(L, u0, c); mL, mR = [e[k]["pos"] + e[k]["bow"] for k in "LR"]; e.update(refine_tb(L, u0, mL, mR, NOMINAL["T"], NOMINAL["B"], .45)); info["gaps"] = gap_widths(L, u0, (max(info["film"][0], info["vis"][0]), min(info["film"][1], info["vis"][1])), e)
    return dict(path=path, M=M, info=info, u0=u0, u1=u1, c0=c, e0=e, L=L.astype(np.float16), t_load=t1 - t, t_ana=time.time() - t1)

def roll_values(rs):
    """ロールの基準。フィルムを180度回して置いたコマが混ざっていても、多い方の向きにそろえて求める"""
    F = []
    for r in rs:
        if "error" in r: continue
        e, i = r["e0"], r["info"]; good = i["rms"] <= RMS_MAX and i["shear"] <= SHEAR_MAX and min(e["L"]["s"], e["R"]["s"]) >= STRONG and r["c0"]["score"] - r["c0"]["alt"] > .5
        mL, mR = e["L"]["pos"] + e["L"]["bow"], e["R"]["pos"] + e["R"]["bow"]; F.append(dict(name=Path(r["path"]).stem, good=good, gaps=i.get("gaps", ()), W=mR - mL, c=(mL + mR) / 2 if good else None, **{k: tb_mean(e[k]) if e[k]["s"] >= TB_ROLL else None for k in "TB"}))
    good = [f for f in F if f["good"]]; ro = dict(NOMINAL, n=len(good), mixed=[], rev=[]); fit = lambda f, v: misfit(v, f["c"], f["T"], f["B"]); far = []
    def center(q, v):                                # q の中央値。足りないものは v のまま
        x = {k: [f[k] for f in q if f[k] is not None] for k in ("c", "T", "B")}; return dict(v, phi=circ_median(x["c"]) if x["c"] else v["phi"], **{k: float(np.median(x[k])) if len(x[k]) >= 3 else v[k] for k in "TB"})
    if len(good) >= 3:
        seeds = [dict(NOMINAL, phi=f["c"] % P, **{k: f[k] for k in "TB" if f[k] is not None}) for f in good]; v = min(seeds, key=lambda v: sum(min(fit(f, v), fit(f, turned(v))) for f in good))
        back = lambda f: dict(f, c=None if f["c"] is None else -f["c"], T=None if f["B"] is None else D - f["B"], B=None if f["T"] is None else D - f["T"])
        opposite = lambda v: [fit(f, v) - fit(f, turned(v)) > TURN_MIN for f in F]
        for _ in range(4):
            rev = opposite(v)
            if sum(rev) * 2 > len(F): v = turned(v); rev = opposite(v)        # 多い方の向きを基準にする
            q = [back(f) if k else f for f, k in zip(F, rev)]; v = center(q, v)
        d = np.array([wrap(f["c"] - v["phi"]) for f in q if f["good"]]); ro.update(v, W=float(np.median([f["W"] for f in good])), rev=[f["name"] for f, k in zip(F, rev) if k and f["good"]])
        rms = lambda x: max(float(np.sqrt(np.mean(np.square(x)))), SPREAD_MIN); g = [x for f in good for x in f["gaps"]]; ro.update(W_sd=rms([f["W"] - ro["W"] for f in good]), phi_sd=rms(d), gap=float(np.median(g)) if len(g) >= 3 and np.subtract(*np.percentile(g, [75, 25])) <= GAP_IQR else None)
        ro.update({k: NOMINAL[k] for k in "TB" if sum(f[k] is not None for f in q) < 3})        # 標本が足りない辺は既定値
        far = [f["name"] for f, x in zip(good, d) if abs(x) > .6]
        if np.subtract(*np.percentile(d, [75, 25])) > PHASE_IQR: ro["phi"] = None      # 位相がばらばら。混在を疑うが、どのコマが別のフィルムかは分からない
        elif len(far) >= 2: ro["mixed"] = far     # 別のフィルムが混ざっている疑い(警告だけ)
    else: ro.update(center([dict(f, c=None) for f in F], ro))
    return ro

OUTSIDE = -20.                                        # 対数輝度の帯で、写真の外を表す値(実際の値は ln(1e-4)=-9.2 以上)
def lum_strip(lin, M, u0, u1): return resample(np.log(lin), M, u0, u1, -4.5, D + 4.5, S, OUTSIDE)   # 階調の決定とプレビューに使う帯

def measure_tone(strip, u0, e, tone, film=WHOLE):
    """帯だけから 未露光面と (lo, hi, gamma) を決める。プレビューと書き出しで同じ値になる"""
    W, H = e["R"]["pos"] - e["L"]["pos"] - 2 * INSET, e["B"]["pos"] - e["T"]["pos"] - 2 * INSET; b, rb = base_surface(strip, u0, e, film); flat = b is not None and rb < .12
    U, V = frame_uv(e, int(W * S), int(H * S), INSET); x = from_strip(strip, u0, U, V); ok = x > -9.5
    surf = b if flat else (lambda u, v, k=float(np.percentile(x[ok], 99.5)): np.full(np.shape(u), k)); d = (surf(U, V) - x) / np.log(10)
    return surf, tone_params(d, tone, ok), bool(flat), rb

def from_strip(strip, u0, U, V):
    return cv2.remap(strip, np.float32((U - u0) * S - .5), np.float32((V + 4.5) * S - .5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE)

def out_grid(e, ppm, perforation, step):
    # 出力の縦横比は四隅(送り穴に近く、反りの影響が小さい)の寸法で決める。辺の中央は反りで±1.5%ほど伸び縮みして見える
    W, H = e["R"]["pos"] - e["L"]["pos"] - 2 * INSET, D + 2 * EDGE if perforation else e["B"]["pos"] - e["T"]["pos"] - 2 * INSET; nx, ny = int(round(W * ppm)), int(round(H * ppm))
    return (nx, ny) + (frame_uv_perf if perforation else frame_uv)(e, nx, ny, INSET, step)

def render_full(lin, M, info, e, surf, params, tone, perforation=False):
    """元画像 → 書き出し用のポジ(0..1)"""
    nx, ny, U, V = out_grid(e, info["px_per_mm"], perforation, 8); q = M(np.stack([U.ravel(), V.ravel()], 1)).reshape(U.shape + (2,)); x, y = upsample(q[..., 0], nx, ny, 8), upsample(q[..., 1], nx, ny, 8)
    f = cv2.remap(lin, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); d = (upsample(surf(U, V), nx, ny, 8) - np.log(np.maximum(f, 1e-4))) / np.log(10)
    pos = apply_tone(d, params, tone, perforation); pos[(x < 0) | (y < 0) | (x > lin.shape[1] - 1) | (y > lin.shape[0] - 1)] = 0; return pos      # 写真の外は黒

def render_preview(strip, u0, e, surf, params, tone, perforation=False, long_side=1040):
    """帯 → 画面用のポジ(0..1)。元画像を読まない"""
    W = e["R"]["pos"] - e["L"]["pos"]; k = max(1, int(np.ceil(W * S / long_side))); nx, ny, U, V = out_grid(e, long_side * k / W, perforation, 8); s_ = upsample(surf(U, V), nx, ny, 8); U, V = upsample(U, nx, ny, 8), upsample(V, nx, ny, 8)   # 縮小で粒子が荒れないよう整数倍で作って平均する
    x = from_strip(strip, u0, U, V); pos = np.float32(apply_tone((s_ - x) / np.float32(np.log(10)), params, tone, perforation)); pos[x < -9.5] = 0; return cv2.resize(pos, (nx // k, ny // k), interpolation=cv2.INTER_AREA)

def auto_turns(is_turned): return 2 if is_turned else 0      # 反時計回り90度の回数。180度回して置いたコマは、最初から戻しておく
def finish(pos, mirror, turns):   # 裏返し → 回転
    return np.ascontiguousarray(np.rot90(pos[:, ::-1] if mirror else pos, turns))

def render_quad(lin, quad, tone):
    """送り穴が見つからないコマ。quad は元画像で時計回りの四隅。長い辺を横にして36:24の比で切り出す"""
    q = np.array(quad, np.float32); n = np.hypot(*(np.roll(q, -1, 0) - q).T)
    if n[1] + n[3] > n[0] + n[2]: q, n = np.roll(q, 1, 0), np.roll(n, 1)       # 縦長なら時計回りに90度回して横長にする
    w = int(round((n[0] + n[2]) / 2)); h = int(round(w * 2 / 3)); H = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    f = cv2.warpPerspective(lin, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); d = (np.log(np.percentile(f, 99.5)) - np.log(np.maximum(f, 1e-4))) / np.log(10); return apply_tone(d, tone_params(d, tone), tone)

def pass2(a):
    r, roll, outdir, mirror, turns, near, images, perf = a; t = time.time(); r = dict(r); L = r.pop("L").astype(np.float32); near = u_of_px(r["M"], near) if near else None
    r.update(decide(L, r["u0"], r["u1"], r["c0"], roll, near, r["info"])); r["t_dec"] = time.time() - t; r["roll"], r["near"] = roll, near; turns = r["turns"] = auto_turns(r["turned"]) if turns is None else turns      # 手動の指定が優先
    if not images: return r
    t = time.time(); rgb, coef = load_image(r["path"]); M, e = r["M"], r["edges"]; name = Path(r["path"]).stem
    lin = linear_gray(rgb, coef); surf, r["d_range"], r["flat"], r["base_rms"] = measure_tone(lum_strip(lin, M, r["u0"], r["u1"]), r["u0"], e, TONE, r["info"]["film"])
    pos = finish(render_full(lin, M, r["info"], e, surf, r["d_range"], TONE, perf), mirror, turns); save_gray(outdir / ("positive_perf" if perf else "positive") / f"{name}.jpg", pos, taken_at(r["path"]))
    r["t_ren"] = time.time() - t
    if perf: return r
    # 検出枠の重ね描き
    k = 1400 / max(rgb.shape[:2]); o = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy(); t_ = np.linspace(-1, 1, 41); qv = lambda c: c["pos"] + c["tilt"] * t_ + c["bow"] * (1 - t_ ** 2)
    cl, cr, ct, cb = [e[x]["pos"] for x in "LRTB"]; vv, uu = (ct + cb) / 2 + t_ * (cb - ct) / 2, (cl + cr) / 2 + t_ * (cr - cl) / 2
    for key, uv in (("L", (qv(e["L"]), vv)), ("R", (qv(e["R"]), vv)), ("T", (uu, qv(e["T"]))), ("B", (uu, qv(e["B"])))):
        cv2.polylines(o, [np.round(M(np.stack(uv, 1)) * k).astype(np.int32)], False, (0, 0, 255) if r["src"][key] == "測定" else (0, 200, 255), 2, cv2.LINE_AA)
    for i in range(-9, 10):
        for v in (0, D): cv2.circle(o, tuple(int(z) for z in M([[i * P, v]])[0] * k), 4, (0, 255, 0), 1, cv2.LINE_AA)
    write(outdir / "検出枠" / f"{name}.jpg", o, 85); return r

def gray_profile():
    """sRGB と同じ階調曲線のグレースケール用ICCプロファイル(v2)"""
    x = np.arange(1024) / 1023; y = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); t = b"Gray sRGB TRC\0"
    tags = [(b"desc", b"desc" + bytes(4) + struct.pack(">I", len(t)) + t + bytes(78)), (b"wtpt", b"XYZ " + bytes(4) + struct.pack(">3i", *[round(v * 65536) for v in (.9642, 1., .8249)])),
            (b"kTRC", b"curv" + bytes(4) + struct.pack(">I", 1024) + np.round(y * 65535).astype(">u2").tobytes()), (b"cprt", b"text" + bytes(4) + b"CC0\0")]
    off, head, body = 132 + 12 * len(tags), struct.pack(">I", len(tags)), b""
    for k, d in tags: d += bytes(-len(d) % 4); head += k + struct.pack(">2I", off + len(body), len(d)); body += d
    n = off + len(body); return struct.pack(">I4sI4s4s4s6H4sI4s4s4s8sI3i", n, bytes(4), 0x02100000, b"mntr", b"GRAY", b"XYZ ", 2026, 1, 1, 0, 0, 0, b"acsp", 0, bytes(4), bytes(4), bytes(4), bytes(8), 0, 63190, 65536, 54061) + bytes(48) + head + body

def taken_at(path):   # 撮影日時だけを引き継ぐ。位置情報などは写さない
    ex = Image.Exif(); h = pillow_heif.open_heif(str(path)).info.get("exif") if Path(path).suffix.lower() in (".heic", ".heif") else Image.open(path).info.get("exif")
    if h: ex.load(h)
    return ex.get_ifd(0x8769).get(0x9003)

def save_gray(p, pos, taken=None, bits=8):
    """0..1 のポジを JPEG(8bit)か TIFF(16bit)で保存。一時ファイルに書いて置き換える"""
    p.parent.mkdir(parents=True, exist_ok=True); ex = Image.Exif()
    if taken: ex.get_ifd(0x8769)[0x9003] = taken; ex[0x0132] = taken
    top = 255 if bits == 8 else 65535; im = Image.fromarray((np.clip(pos, 0, 1) * top + .5).astype(np.uint8 if bits == 8 else np.uint16)); t = p.with_name(p.name + ".part")
    im.save(t, "JPEG", quality=94, icc_profile=gray_profile(), exif=ex) if bits == 8 else im.save(t, "TIFF", icc_profile=gray_profile(), exif=ex, compression="tiff_adobe_deflate"); os.replace(t, p)

def write(p, img, q): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())

def sample_paths(root):
    """正解データのある76枚。後から Samples に加えた検証用のフィルムは読まない。1枚もなければ、root の全部(別のフィルムを試すとき)"""
    names = json.loads((Path(__file__).resolve().parent / "正解データ.json").read_text("utf8"))["frames"]; every = sorted(Path(root).rglob("*.HEIC")); return [p for p in every if p.stem in names] or every

def main():
    here = Path(__file__).resolve().parent; ap = argparse.ArgumentParser(); ap.add_argument("--samples", default=here.parent / "Samples"); ap.add_argument("--out", default=here); ap.add_argument("--only"); ap.add_argument("--no-images", action="store_true"); ap.add_argument("--auto", action="store_true", help="手動の中心指定を使わず自動だけで評価"); ap.add_argument("--perforation", action="store_true", help="パーフォレーションまで含めて positive_perf に書き出す"); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(); a.out = Path(a.out); man = json.loads((here / "手動指定.json").read_text("utf8")); gtp = here / "正解データ.json"; gt = json.loads(gtp.read_text("utf8"))["frames"] if gtp.exists() else {}
    rolls = {}
    for p in sample_paths(a.samples): rolls.setdefault(p.parent.name, []).append(p)
    t = time.time(); rows = []
    with Pool(a.jobs) as pool:
        flat = [p for v in rolls.values() for p in v]; R1 = dict(zip(flat, pool.map(pass1, flat, 1))); t1 = time.time() - t; jobs = []
        for name, ps in rolls.items():
            ro = roll_values([R1[p] for p in ps]); print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in ro.items()})
            for p in ps:
                if "error" in R1[p]: print("ERROR", p.stem, R1[p]["error"]); continue
                if a.only and p.stem[4:] not in a.only.split(","): continue
                jobs.append((R1[p], ro, a.out, man["mirror"].get(name, False), man["quarter_turns"].get(p.stem), None if a.auto else man["center_px"].get(p.stem), not a.no_images, a.perforation))
        R2 = pool.map(pass2, jobs, 1)
    for r in R2:
        n = Path(r["path"]).stem; e, i = r["edges"], r["info"]; mid = {k: e[k]["pos"] + e[k]["bow"] * (1 if k in "LR" else 2 / 3) for k in "LRTB"}; g = gt.get(n, {})
        row = dict(コマ=n, ロール=Path(r["path"]).parent.name, 確信度=r["conf"], 中心の手動指定=bool(r["near"] is not None), 逆向き=r["turned"], 回転=r["turns"], 理由=r["why"], 孔数=i["n_holes"], 射影のみ残差mm=round(i["rms_h"], 3), 反り補正後残差mm=round(i["rms"], 3), px_per_mm=round(i["px_per_mm"], 1), 列ずれ補正=i["row_shift"], 得点差=round(r["margin"], 2))
        for k in "LRTB": row[k + "_mm"] = round(mid[k], 3); row[k + "_得点"] = round(e[k]["s"], 2); row[k + "_由来"] = r["src"][k]; row[k + "_誤差mm"] = round(mid[k] - g[k], 3) if g.get(k) is not None else ""
        row.update(四隅のコマ長mm=round(e["R"]["pos"] - e["L"]["pos"], 3), 左の弓mm=round(e["L"]["bow"], 3), 右の弓mm=round(e["R"]["bow"], 3), 上の弓mm=round(e["T"]["bow"], 3), 下の弓mm=round(e["B"]["bow"], 3), **{f"{n_}の傾きmm": round(e[k]["tilt"], 3) for n_, k in zip("左右上下", "LRTB")}, 縦横比=round((e["R"]["pos"] - e["L"]["pos"]) / (mid["B"] - mid["T"]), 3), 平坦化=r.get("flat", ""), 素抜け面残差=round(r.get("base_rms", 0), 3), 濃度下限=round(r.get("d_range", (0, 0))[0], 3), 濃度上限=round(r.get("d_range", (0, 0))[1], 3), ガンマ=round(r.get("d_range", (0, 0, 0))[2], 2), 秒_読込=round(r["t_load"], 2), 秒_解析=round(r["t_ana"] + r["t_dec"], 2), 秒_描画=round(r.get("t_ren", 0), 2)); rows.append(row)
    if not a.only and not a.perforation:
        with open(a.out / "計測結果.csv", "w", newline="", encoding="utf-8-sig") as fp: w = csv.DictWriter(fp, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("計 %d枚 %.1f秒 (第1パス %.1f秒, %d並列)" % (len(rows), time.time() - t, t1, a.jobs)); 
    for c in ("HIGH", "ESTIMATED", "REVIEW"):
        q = [x for x in rows if x["確信度"] == c]; er = [abs(x[k + "_誤差mm"]) for x in q for k in "LRTB" if x[k + "_誤差mm"] != ""]
        if q: print(c, len(q), "辺", len(er), "中央値 %.3f 95%% %.3f 最大 %.3f" % ((np.median(er), np.percentile(er, 95), max(er)) if er else (0, 0, 0)), [x["コマ"][4:] for x in q] if c != "HIGH" else "")
    for x in rows:
        for k in "LRTB":
            if x[k + "_誤差mm"] != "" and abs(x[k + "_誤差mm"]) > .15: print("  誤差大", x["コマ"], k, x[k + "_誤差mm"], x[k + "_由来"], x["確信度"])
if __name__ == "__main__": main()
