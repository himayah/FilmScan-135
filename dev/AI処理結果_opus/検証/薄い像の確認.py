# 像がごく薄いコマの扱い(設計 1.16、4.4と4.7)の確認。像の濃さだけを薄めた帯で、確認なし(要確認でない)になる数と、その誤りを数える
#   引数: --before を付けると、1.15 の参照実装(93633bf)で調べる。中間データは一時フォルダに置き、終わったら消す
#   薄める: 139枚のうち、元の濃さで要確認にならず、正解のある辺を持つコマ。素抜けの明るさを両側の間から決め、そこからの差だけを 0.3〜0.04倍にする。フィルムの粒子の分は雑音で補う
#   全部  : 隣のコマも含めて薄くする / 1枚だけ: このコマだけ薄くする
#   狂った基準: 薄めた像(0.15倍と0.04倍)を、位相・コマ長をずらした基準と、ほかのフォルダの基準で判定する
#   評価用のフィルム(11.3)は読まない。0566と0584の左辺は、正しい位置を目でも決めにくいので数えない
import collections, importlib.util, json, pickle, subprocess, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[2]; BEFORE = "--before" in sys.argv
sp = importlib.util.spec_from_file_location("kuichigai", R / "AI処理結果_opus/検証/食い違いの確認.py"); q = importlib.util.module_from_spec(sp); sys.modules["kuichigai"] = q; argv, sys.argv = sys.argv, sys.argv[:1]; sp.loader.exec_module(q); sys.argv = argv
m, S, P = q.m, q.S, q.P
if BEFORE: exec(compile(subprocess.run(["git", "show", "93633bf:AI処理結果_opus/参照実装.py"], cwd=R, capture_output=True, check=True).stdout, str(q.SRC), "exec"), m.__dict__)
ALPHA = (.3, .15, .08, .04)

def weaken(L, r, l, rt, W, alpha, rng, only):
    """像の濃さだけを alpha 倍にする。l, rt = 正しい左右の縁"""
    u0, film, vis = r["u0"], r["info"]["film"], r["info"]["vis"]; g = (38 - W) / 2; n = L.shape[1]; pts = []
    for c in (l - g, rt + g):
        i, h = int((c - u0) * S), max(int((g - .25) * S), 3)
        if c - g > max(film[0], vis[0]) and c + g < min(film[1], vis[1]) and i - h >= 0 and i + h < n: pts.append((c, cv2.blur(np.median(L[:, i - h:i + h], 1)[:, None], (1, 41))[:, 0], L[:, i - h:i + h]))
    if not pts: return None                          # 間が写っていないと、素抜けの明るさが分からない
    u = u0 + (np.arange(n) + .5) / S; base = np.repeat(pts[0][1][:, None], n, 1) if len(pts) == 1 else pts[0][1][:, None] + (pts[1][1] - pts[0][1])[:, None] * np.clip((u - pts[0][0]) / (pts[1][0] - pts[0][0]), -.3, 1.3)[None]
    a, b = round((1.3 + 4.5) * S), round((26.9 + 4.5) * S); flat = pts[0][2][a:b]; sd = float(np.std(flat - cv2.blur(flat, (9, 9)))); noise = cv2.blur(rng.normal(0, 1, (b - a, n)).astype(np.float32), (2, 2)); noise *= sd * np.sqrt(1 - alpha ** 2) / noise.std()
    X = L.copy(); Y = np.where(L[a:b] > 1.2, base[a:b] + alpha * (L[a:b] - base[a:b]) + noise, L[a:b])
    if only: keep = (u < l - g) | (u > rt + g); Y[:, keep] = L[a:b][:, keep]
    for s, e in ((slice(None), film[1]), (slice(None, None, -1), film[0])):                  # 切り口の外は、すぐ内側の明るさで塗ってある
        if np.isfinite(e): out = u > e - .2 if e > 0 else u < e + .2; Y[:, out] = Y[:, [int(np.clip((e - np.sign(e) * .3 - u0) * S, 0, n - 1))]]
    X[a:b] = Y; return X.astype(np.float32)

def wrong(RO, k):
    ro = RO[k]; out = [("位相", dict(ro, phi=(ro["phi"] + x) % P)) for x in (.6, 1.2, 2.4, 3.6)] + [("コマ長", dict(ro, W=ro["W"] + x)) for x in (-1., -.5, .5, 1.)]; return out + [("別のフォルダの基準", RO[j]) for j in RO if j != k]

def one(a):
    d, n, RO, k = a; r, L = q.load(d, n); f = lambda X, c, ro: m.decide(X, r["u0"], r["u1"], c, ro, None, r["info"]); x = f(L, r["c0"], RO[k]); er = q.lr_errors(r, x["edges"]); out = [("そのまま", 1., False, x["conf"], er, k)]; G = q.gold(r, x["edges"], x["src"])
    if x["conf"] == "REVIEW" or not G: return out
    t = {s: q.mid(x["edges"], s) for s in "LR"}
    for alpha in ALPHA:
        for only in (False, True):
            X = weaken(L, r, t["L"], t["R"], RO[k]["W"], alpha, np.random.default_rng([int(n[4:]), int(alpha * 100), only]), only)
            if X is None: continue
            c = m.coarse(X, r["u0"], r["u1"]); y = f(X, c, RO[k]); out.append(("薄めた", alpha, only, y["conf"], q.worst(y["edges"], G), k))
            if alpha in (.15, .04) and not only:
                for kind, ro in wrong(RO, k): y = f(X, c, ro); out.append((kind, alpha, only, y["conf"], q.worst(y["edges"], G), k))
    return out

if __name__ == "__main__":
    t0 = time.time(); folder = lambda k: R / "Samples" / ("" if k == "Samples" else k)
    with tempfile.TemporaryDirectory() as d, Pool(10) as po:
        F = [(d, p) for k in q.ROLLS for p in sorted(folder(k).glob("*.HEIC"))]; g = collections.defaultdict(list); [g[Path(r["path"]).parent.name].append(r) for r in po.map(q.first, F, 1)]; RO = {k: m.roll_values(v) for k, v in g.items()}; t1 = time.time() - t0
        Z = [x for o in po.map(one, [(d, q.stem(r), RO, k) for k, v in g.items() for r in v], 1) for x in o]
    print("1.15" if BEFORE else "今", "コマ", len(F), "第1パスまで %.0f秒" % t1); pick = lambda f: [(x[0], x[3], x[4]) for x in Z if f(x)]
    print("■ そのまま"); [q.show(t, pick(lambda x: x[0] == "そのまま" and x[5] in ks)) for t, ks in (("76枚", q.ROLLS[:4]), ("fs004・fs005", q.ROLLS[4:]))]
    print("■ 像を薄めた"); [q.show(f"{a}倍 {'1枚だけ' if o else '全部  '}", pick(lambda x: x[:3] == ("薄めた", a, o))) for a in ALPHA for o in (False, True)]; q.show("計", pick(lambda x: x[0] == "薄めた"))
    print("■ 像を薄めて、基準を狂わせた"); [q.show(k, pick(lambda x: x[0] == k)) for k in ("位相", "コマ長", "別のフォルダの基準")]; print("%.0f秒" % (time.time() - t0))
