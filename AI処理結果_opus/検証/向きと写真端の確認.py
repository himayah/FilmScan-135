# 設計 1.5 で変えた処理の確認。引数: 向き / 端 / 形式 (省くと全部)。中間データは一時フォルダに置き、終わったら消す
#   向き: 位相の違うカメラと、フィルムを180度回して置いたコマの混在を、検出用の帯をずらす・回すことで模擬する
#   端  : 元画像をコマの端の近くで切り、写っていない縁が確認なしで通らないかを調べる
#   形式: 16bit、EXIFの向き、グレーのICCプロファイル
import collections, importlib.util, pickle, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from PIL import Image
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[2]; sp = importlib.util.spec_from_file_location("refimpl", R / "AI処理結果_opus/参照実装.py"); m = importlib.util.module_from_spec(sp); sys.modules["refimpl"] = m; sp.loader.exec_module(m)
P, D, S = m.P, m.D, m.S; RTB, LOAD = m.refine_tb, m.load_image
TURNED = {f"IMG_{i:04d}" for i in (*range(467, 473), *range(488, 492))}      # 180度回して置かれていたコマ(仕上がりの向きから確認)
stem = lambda r: Path(r["path"]).stem
def mids(e): return {k: e[k]["pos"] + e[k]["bow"] * (1 if k in "LR" else 2 / 3) for k in "LRTB"}
def one(d, n): return pickle.loads((Path(d) / n).read_bytes())
def first(a):   # 帯は大きいので、プロセス間で渡さずファイルに置く
    d, p = a; r = m.pass1(p); (Path(d) / p.stem).write_bytes(pickle.dumps(r)); return {k: v for k, v in r.items() if k != "L"}
def base(a): d, n, ro = a; r = one(d, n); x = m.decide(r["L"].astype(np.float32), r["u0"], r["u1"], r["c0"], ro, None, r["info"]); return n, (x["conf"], mids(x["edges"]), x["turned"])

# ---- 向き
def prep(d, n, dist, flip):
    r = one(d, n); s = -dist if n in TURNED else dist; k = int(round(s * S)); L = r["L"]; X = np.full_like(L, np.log(3.))
    if k > 0: X[:, k:] = L[:, :-k]
    elif k < 0: X[:, :k] = L[:, -k:]
    else: X = L
    if flip: X = X[::-1, ::-1]; lo, hi = r["info"]["vis"]; r.update(u0=-r["u1"], u1=-r["u0"], info=dict(r["info"], vis=(-hi, -lo)))
    h = -s if flip else s; m.refine_tb = lambda L, u0, a, b, T, B, w: RTB(L, u0 - h, a - h, b - h, T, B, w)      # 帯と一緒に動いた送り穴に、除外する列を合わせる
    return r, X.astype(np.float32), s
def solo(a):
    r, L, _ = prep(*a); c = m.coarse(L, r["u0"], r["u1"]); e = m.refine_lr(L, r["u0"], c); e.update(m.refine_tb(L, r["u0"], *[e[k]["pos"] + e[k]["bow"] for k in "LR"], m.NOMINAL["T"], m.NOMINAL["B"], .45)); return dict(path=r["path"], info=r["info"], c0=c, e0=e)
def final(a):
    key, ro, c0, t = a; r, L, s = prep(*key); f = lambda near=None: m.decide(L, r["u0"], r["u1"], c0, ro, near, r["info"]); t = [t["L"] + s, t["R"] + s, t["T"], t["B"]]
    if key[3]: t = [-t[1], -t[0], D - t[3], D - t[2]]
    err = lambda x: (max(abs(x["L"] - t[0]), abs(x["R"] - t[1])), max(abs(x["T"] - t[2]), abs(x["B"] - t[3]))); x = f(); a, b = err(mids(x["edges"])); cs = m.candidates(r["u0"], r["u1"], c0, ro, x["turned"]); c = (t[0] + t[1]) / 2
    return key[1], x["conf"], a, b, err(mids(f(min(cs, key=lambda v: abs(v - c)))["edges"]))[0] if a > .3 else 0.       # 最後: 一番近い候補へ動かしたときの誤差
def turn_test(po, d, G, B):
    ns = [stem(r) for v in G.values() for r in v]
    def run(tag, dist, flips):
        A = dict(zip(ns, po.map(solo, [(d, n, dist, n in flips) for n in ns], 4))); RO = {k: m.roll_values([A[stem(r)] for r in v]) for k, v in G.items()}
        z = po.map(final, [((d, stem(r), dist, stem(r) in flips), RO[k], A[stem(r)]["c0"], B[stem(r)][1]) for k, v in G.items() for r in v], 4); h = [x for x in z if B[x[0]][0] == "HIGH"]; c = collections.Counter(x[1] for x in z)
        print(f"{tag} 位相{dist:+.1f}mm HIGH {c['HIGH']} ESTIMATED {c['ESTIMATED']} REVIEW {c['REVIEW']} / 混在の警告 {sum(bool(v['mixed']) or (v['phi'] is None and v['n'] >= 3) for v in RO.values())}組 / 0.3mm超 {sum(x[2] > .3 for x in h)}(要確認でない {sum(x[2] > .3 and x[1] != 'REVIEW' for x in h)}) / 候補へ動かしても直らない {sum(x[4] > .3 for x in h)} / 上下辺0.15mm超 {sum(x[3] > .15 for x in h)}")
    for q in (0, .3, -.3, .6, -.6, 1., -1., 1.6, -1.6, 2.3): run("サンプルのまま", q, ())
    for q in (0, .6, 1., 1.6): run("1枚おきに180度回す", q, set(ns[1::2]))

# ---- 端
def cut(a):
    d, n, ro, t, cl, cr = a; r = one(d, n); rgb, co = LOAD(r["path"]); M = r["M"]; ax = 1 if r["info"]["vertical"] else 0; w = lambda u: float(M([[u, D / 2]])[0][ax]); x = [0, rgb.shape[1 - ax]]; up = w(5) > w(0)
    for c, u, s in ((cl, t["L"], 1), (cr, t["R"], -1)):
        if c is not None: p = int(round(w(u + s * c))); i = 0 if (s > 0) == up else 1; x[i] = max(x[0], p) if i == 0 else min(x[1], p)
    im = np.ascontiguousarray(rgb[x[0]:x[1]] if ax else rgb[:, x[0]:x[1]]); m.load_image = lambda _: (im, co); q = m.pass1(r["path"]); m.load_image = LOAD
    if "error" in q: return cl, cr, "FAILED", 0.
    y = m.decide(q["L"].astype(np.float32), q["u0"], q["u1"], q["c0"], ro, None, q["info"]); g = mids(y["edges"]); off = [0, x[0]] if ax else [x[0], 0]
    return cl, cr, y["conf"], max(abs(m.u_of_px(M, q["M"]([[g[k], D / 2]])[0] + off) - t[k]) for k in "LR")
def edge_test(po, d, G, B):
    RO = {k: m.roll_values(v) for k, v in G.items()}; N = [r for v in G.values() for r in v if B[stem(r)][0] == "HIGH"][::4]; one_side = (-2, -1, -.5, -.2, 0, .3, .5, 1.5)
    C = [(None, c) for c in one_side] + [(c, None) for c in one_side] + [(-1, -1), (1, 1), (2.5, 2.5)]; T = collections.defaultdict(list)
    for x in po.map(cut, [(d, stem(r), RO[Path(r["path"]).parent.name], B[stem(r)][1], *c) for r in N for c in C], 2): T[("両側", x[0]) if None not in x[:2] else ("片側", x[0] if x[1] is None else x[1])].append(x)
    for (k, c), v in T.items(): print(f"{k} {'余白' if c <= 0 else '欠け'}{abs(c):.1f}mm {len(v)}通り", dict(collections.Counter(x[2] for x in v)), "0.3mm超で要確認でない", sum(x[3] > .3 and x[2] in ("HIGH", "ESTIMATED") for x in v))

# ---- 形式
def format_test():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); a = np.tile(np.linspace(2000, 60000, 150).astype(np.uint16), (100, 1)); ends = lambda p: m.load_rgb(p)[0, [0, -1], 0].tolist()
        for x in ("tif", "png"):
            Image.fromarray(a).save(d / f"g.{x}"); cv2.imencode("." + x, np.dstack([a, a, a]))[1].tofile(d / f"c.{x}"); print(f"16bit {x}: グレー", ends(d / f"g.{x}"), "カラー", ends(d / f"c.{x}"), "(正しい値は 7, 234)")
        Image.fromarray((a >> 8).astype(np.uint8)).save(d / "i.jpg", icc_profile=m.gray_profile().replace(b"Gray sRGB TRC", b"Gray other   ")); print("グレーのICC付きJPEG", ends(d / "i.jpg"))
        b = np.zeros((100, 200, 3), np.uint8); b[:50, :100] = 255
        for o, want in ((1, "左上"), (3, "右下"), (6, "右上"), (8, "左下")): ex = Image.Exif(); ex[0x112] = o; Image.fromarray(b).save(d / "o.png", exif=ex); v = m.load_rgb(d / "o.png"); print("EXIFの向き", o, v.shape[:2], "白い隅", [k for k, s in dict(左上=v[5, 5], 右上=v[5, -5], 左下=v[-5, 5], 右下=v[-5, -5]).items() if s[0] > 99], "正しくは", want)

if __name__ == "__main__":
    t = time.time(); what = sys.argv[1:] or ["向き", "端", "形式"]
    if "形式" in what: format_test()
    if {"向き", "端"} & set(what):
        with tempfile.TemporaryDirectory() as d, Pool(8) as po:
            G = collections.defaultdict(list); [G[Path(r["path"]).parent.name].append(r) for r in po.map(first, [(d, p) for p in sorted((R / "Samples").rglob("*.HEIC"))], 1)]
            B = dict(po.map(base, [(d, stem(r), ro) for v in G.values() for ro in [m.roll_values(v)] for r in v], 2)); print("逆向きと判定したコマが正しいか:", {n for n, b in B.items() if b[2]} == TURNED)
            if "向き" in what: turn_test(po, d, G, B)
            if "端" in what: edge_test(po, d, G, B)
    print("%.0f秒" % (time.time() - t))
