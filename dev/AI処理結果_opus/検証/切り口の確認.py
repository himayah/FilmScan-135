# フィルムの切り口(設計 1.13、4.3と4.7)の確認。正解の分かっている76枚のうち自動でHIGHのコマに人工の切り口を付け、切り口を縁と間違えないかを調べる
#   引数: --before を付けると、対策なし(切り口をそのままにした帯)で調べる。中間データは一時フォルダに置き、終わったら消す
#   距離: 正しい縁から切り口まで [mm]。負はコマの途中で切ったもの。例の半分では切り口を傾け、コマの上下の端で±0.3mmずらす
#   正しい端: 縁と、切り口の最も内側の位置のうち、内側にある方(枠に透過光を入れないため)
import collections, importlib.util, pickle, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[2]; sp = importlib.util.spec_from_file_location("refimpl", R / "AI処理結果_opus/参照実装.py"); m = importlib.util.module_from_spec(sp); sys.modules["refimpl"] = m; sp.loader.exec_module(m)
S = m.S; DIST = (-1.5, -.7, -.3, 0., .15, .3, .45, .6, .9, 1.3, 1.8); SLANT = .3
ODD = {f"IMG_{i:04d}" for i in range(467, 473)}      # 同じフォルダのほかのコマと、コマ長が約0.6mm違う
stem = lambda r: Path(r["path"]).stem
mid = lambda e, k: e[k]["pos"] + e[k]["bow"]
def first(a):   # 帯は大きいので、プロセス間で渡さずファイルに置く
    d, p = a; r = m.pass1(p); (Path(d) / p.stem).write_bytes(pickle.dumps(r)); return {k: v for k, v in r.items() if k != "L"}
def judge(L, r, film, film_mid, ro):
    c = m.coarse(L, r["u0"], r["u1"]); return m.decide(L, r["u0"], r["u1"], c, ro, None, dict(r["info"], film=film, film_mid=film_mid))
def one(a):
    d, n, ro, before, turn = a; r = pickle.loads((Path(d) / n).read_bytes()); L = r["L"].astype(np.float32); x = m.decide(L, r["u0"], r["u1"], r["c0"], ro, None, r["info"]); out = []
    if x["conf"] != "HIGH": return out
    t = {k: mid(x["edges"], k) for k in "LR"}; u = r["u0"] + (np.arange(L.shape[1]) + .5) / S; v = ((-4.5 + (np.arange(len(L)) + .5) / S) - 14.1) / 11.7
    hole = np.abs(m.wrap(u)) < .5; light = float(np.median(np.concatenate([L[160:200, hole].ravel(), L[1287:1327, hole].ravel()])))      # 送り穴の中の明るさ
    for k, sg in (("L", -1), ("R", 1)):
        for i, q in enumerate(DIST):
            sl = SLANT * ((i + turn) % 2); o = sg * (u[None] - t[k]) - q - sl * v[:, None]                       # 切り口から外への距離
            if (o[len(o) // 2] > 0).sum() < .5 * S: continue                                                       # 切り口の外がほとんど写らない
            C = np.where(L < 1.2, L, np.where(o > 0, light, L - .1 * ((o > -.12) & (o <= 0)))).astype(np.float32); goal = dict(t); goal[k] += sg * min(q - sl, 0)
            X, film, fm = (C, m.WHOLE, m.WHOLE) if before else m.film_ends(C, r["u0"], r["info"]["vis"]); y = judge(X, r, film, fm, ro)
            out.append((q, n, y["conf"], max(abs(mid(y["edges"], j) - goal[j]) for j in "LR"), before or tuple(np.isfinite(film)) == (k == "L", k == "R")))
    return out
if __name__ == "__main__":
    t0 = time.time(); before = "--before" in sys.argv
    with tempfile.TemporaryDirectory() as d, Pool(10) as po:
        G = collections.defaultdict(list); [G[Path(r["path"]).parent.name].append(r) for r in po.map(first, [(d, p) for p in m.sample_paths(R / "Samples")], 1)]
        jobs = [(d, stem(r), ro, before) for v in G.values() for ro in [m.roll_values(v)] for r in v]; Z = [x for z in po.map(one, [(*j, i % 2) for i, j in enumerate(jobs)], 1) for x in z]
    print("対策なし" if before else f"対策あり 切り口を付けた側だけに見つけた: {all(x[4] for x in Z)}", " 例", len(Z), " コマ", len({x[1] for x in Z}))
    for title, keep in (("コマ長のそろったコマ", lambda n: n not in ODD), ("コマ長の違うコマ(0467〜0472)", lambda n: n in ODD)):
        print("■", title)
        for q in DIST:
            z = [x for x in Z if x[0] == q and keep(x[1])]; ok = [x for x in z if x[2] != "REVIEW"]
            print(f"  距離{q:+.2f}mm {len(z)}例", dict(collections.Counter(x[2] for x in z)), "0.3mm超で要確認でない", sum(x[3] > .301 for x in ok), "最大 %.2f" % max([x[3] for x in ok], default=0))
    print("%.0f秒" % (time.time() - t0))
