# 単独判定との食い違いの扱いと、コマ長の範囲(設計 1.15、4.4と4.7)の確認。ロールの基準が狂っていても、誤った枠が確認なしで通らないかを調べる
#   引数: 基準 / カメラ (省くと両方)。--before を付けると、1.14 の参照実装(985ee7c)で調べる。中間データは一時フォルダに置き、終わったら消す
#   基準  : 76枚と fs004・fs005 で、位相・コマ長をずらした基準と、ほかのフォルダの基準で判定する
#   カメラ: 帯の像だけを動かして、コマ長とコマの間隔が違うカメラを模擬する。第1パスからやり直す。隣のコマも同じだけ縮める。切り口のあるコマは除く
#   評価用のフィルム(11.3)は読まない。0566と0584の左辺は、正しい位置を目でも決めにくいので数えない
import collections, importlib.util, json, pickle, subprocess, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[2]; BEFORE = "--before" in sys.argv; SRC = R / "AI処理結果_opus/参照実装.py"
sp = importlib.util.spec_from_file_location("refimpl", SRC); m = importlib.util.module_from_spec(sp); sys.modules["refimpl"] = m
if BEFORE: exec(compile(subprocess.run(["git", "show", "985ee7c:AI処理結果_opus/参照実装.py"], cwd=R, capture_output=True, check=True).stdout, str(SRC), "exec"), m.__dict__)
else: sp.loader.exec_module(m)
P, S = m.P, m.S; SKIP = {("IMG_0566", "L"), ("IMG_0584", "L")}; ROLLS = ("Samples", "fs001", "fs002", "fs003", "fs004", "fs005")
REF = json.loads((R / "AI処理結果_opus/正解データ.json").read_text("utf8"))["frames"]; NEW = json.loads((R / "Samples/正解_M2.5.json").read_text("utf8"))["frames"]
WIDTHS, JITTER = (-1.2, -.8, -.4, 0., .4), (0., .6)
stem = lambda r: Path(r["path"]).stem
mid = lambda e, k: e[k]["pos"] + e[k]["bow"]
at = lambda c: c["pos"] + c["tilt"] * np.array([-1, 0, 1]) + c["bow"] * np.array([0, 1, 0])      # 辺の上端・中央・下端。中央だけ合って、四隅が歪むことがある
def lr_errors(r, e):   # 検出 − 正解 [mm]
    n = stem(r); out = {}
    for k in "LR":
        if (n, k) in SKIP: continue
        if n in REF:
            if REF[n].get(k) is not None: out[k] = mid(e, k) - REF[n][k]
        elif NEW.get(n + ".HEIC", {}).get(k) is not None:
            q = NEW[n + ".HEIC"][k]; u = m.u_of_px(r["M"], q); f = lambda v: r["M"]([[u, v]])[0] - q; a = f(0); d = f(m.D) - a; v = -np.dot(a, d) / np.dot(d, d) * m.D
            t = np.clip(2 * (v - e["T"]["pos"]) / (e["B"]["pos"] - e["T"]["pos"]) - 1, -1, 1); out[k] = e[k]["pos"] + e[k]["tilt"] * t + e[k]["bow"] * (1 - t * t) - u
    return out
def load(d, n): r = pickle.loads((Path(d) / n).read_bytes()); return r, r["L"].astype(np.float32)
def first(a):   # 帯は大きいので、プロセス間で渡さずファイルに置く
    d, p = a; r = m.pass1(p); (Path(d) / p.stem).write_bytes(pickle.dumps(r)); return {k: v for k, v in r.items() if k != "L"}
def gold(r, e, src):   # 正しい縁。正解は1点なので、正しい基準で測った縁の形を、正解に合わせてずらす。測れていない辺は中央だけを比べる
    return {k: ((at(e[k]) if src[k] == "測定" and e[k]["s"] >= .3 else np.array([np.nan, mid(e, k), np.nan])) - x) for k, x in lr_errors(r, e).items()}
def worst(e, G, s=0.): return {k: float(np.nanmax(np.abs(at(e[k]) - g - (s[k] if isinstance(s, dict) else s)))) for k, g in G.items()}
def bad(x): return x[1] != "REVIEW" and any(abs(e) > .3 for e in x[2].values())
def show(tag, z): b = [x for x in z if bad(x)]; print(f"  {tag} {len(z)}例", dict(collections.Counter(x[1] for x in z)), f"0.3mm超で要確認でない {len(b)}(HIGH {sum(x[1] == 'HIGH' for x in b)}、1mm超 {sum(max(map(abs, x[2].values())) > 1 for x in b)})")

def wrong_rolls(RO, k):
    ro = RO[k]; yield "そのまま", ro
    for q in np.arange(.5, P, .5): yield "位相", dict(ro, phi=(ro["phi"] + q) % P)
    for q in (-1.5, -1., -.6, -.3, .3, .6, 1., 1.5): yield "コマ長", dict(ro, W=ro["W"] + q)
    for j in RO:
        if j != k: yield "別のフォルダの基準", RO[j]
def judge(a):
    d, n, RO, k = a; r, L = load(d, n); out = []; f = lambda ro: m.decide(L, r["u0"], r["u1"], r["c0"], ro, None, r["info"]); x = f(RO[k]); G = gold(r, x["edges"], x["src"])
    for kind, ro in wrong_rolls(RO, k): x = f(ro); out.append((kind, x["conf"], worst(x["edges"], G), k))
    return out

def warp(r, L, t, dw, s):   # コマ長を dw だけ変え、中心を s だけ動かす。送り穴の行はそのまま
    h, g = -dw / 2, .3; c = sum(t) / 2; u = r["u0"] + (np.arange(L.shape[1]) + .5) / S - s
    u = np.interp(u, [-99, t[1] - 38 - h + g, t[0] + h - g, c - 1e-6, c + 1e-6, t[1] - h + g, t[0] + 38 + h - g, 99], [-99 + h, t[1] - 38 + g, t[0] - g, c - h, c + h, t[1] + g, t[0] + 38 - g, 99 - h])
    a, b = round((1.3 + 4.5) * S), round((26.9 + 4.5) * S); n = b - a; X = L.copy(); x = np.tile(((u - r["u0"]) * S - .5).astype(np.float32), (n, 1)); y = np.tile(np.arange(n, dtype=np.float32)[:, None], (1, L.shape[1]))
    X[a:b] = cv2.remap(L[a:b], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return X
def truth(a):
    d, n, ro = a; r, L = load(d, n); x = m.decide(L, r["u0"], r["u1"], r["c0"], ro, None, r["info"]); G = gold(r, x["edges"], x["src"]); q = {k: g[1] for k, g in G.items()}
    if not q or np.isfinite(r["info"]["film"]).any(): return None
    lo = q.get("L", q.get("R", 0) - ro["W"]); return n, (lo, q.get("R", lo + ro["W"])), G
def cam_first(a):
    d, (n, t, _), dw, s = a; r, L = load(d, n); L = warp(r, L, t, dw, s); c = m.coarse(L, r["u0"], r["u1"]); e = m.refine_lr(L, r["u0"], c); e.update(m.refine_tb(L, r["u0"], mid(e, "L"), mid(e, "R"), m.NOMINAL["T"], m.NOMINAL["B"], .45)); i = dict(r["info"])
    if hasattr(m, "gap_widths"): i["gaps"] = m.gap_widths(L, r["u0"], i["vis"], e)      # コマ長を変えると、間の幅も変わる(1.16 から)
    return dict(path=r["path"], info=i, c0=c, e0=e)
def cam_final(a):
    d, (n, t, G), dw, s, ro, c0 = a; r, L = load(d, n); x = m.decide(warp(r, L, t, dw, s), r["u0"], r["u1"], c0, ro, None, r["info"]); return dw, x["conf"], worst(x["edges"], G, dict(L=s - dw / 2, R=s + dw / 2))
def cameras(po, d, G, RO):
    T = {k: [t for t in po.map(truth, [(d, stem(r), RO[k]) for r in v], 2) if t] for k, v in G.items()}; rng = np.random.default_rng(1); Z = []
    J = [(k, t, dw, j, float(rng.uniform(-j, j)) if j else 0.) for dw in WIDTHS for j in JITTER for k, v in T.items() for t in v]; A = po.map(cam_first, [(d, t, dw, s) for k, t, dw, j, s in J], 4)
    H = collections.defaultdict(list); [H[k, dw, j].append(a) for a, (k, t, dw, j, s) in zip(A, J)]; Q = {k: m.roll_values(v) for k, v in H.items()}
    Z = po.map(cam_final, [(d, t, dw, s, Q[k, dw, j], a["c0"]) for a, (k, t, dw, j, s) in zip(A, J)], 4); print("■ コマ長とコマの間隔が違うカメラ")
    for dw in WIDTHS:
        for j in JITTER: show(f"コマ長{dw:+.1f}mm 間隔のばらつき±{j}mm", [z for z, x in zip(Z, J) if x[2] == dw and x[3] == j])
    show("計", Z)

if __name__ == "__main__":
    t0 = time.time(); what = [a for a in sys.argv[1:] if not a.startswith("--")] or ["基準", "カメラ"]; folder = lambda k: R / "Samples" / ("" if k == "Samples" else k)
    with tempfile.TemporaryDirectory() as d, Pool(10) as po:
        F = [(d, p) for k in ROLLS for p in sorted(folder(k).glob("*.HEIC"))]; G = collections.defaultdict(list); [G[Path(r["path"]).parent.name].append(r) for r in po.map(first, F, 1)]; RO = {k: m.roll_values(v) for k, v in G.items()}
        print("1.14" if BEFORE else "今", "コマ", len(F), "第1パスまで %.0f秒" % (time.time() - t0))
        if "基準" in what:
            Z = [x for o in po.map(judge, [(d, stem(r), RO, k) for k, v in G.items() for r in v], 1) for x in o]
            for t, ks in (("76枚", ROLLS[:4]), ("fs004・fs005", ROLLS[4:])): show(f"■ そのまま {t}", [x for x in Z if x[0] == "そのまま" and x[3] in ks])
            print("■ 狂わせた基準"); [show(kind, [x for x in Z if x[0] == kind]) for kind in ("位相", "コマ長", "別のフォルダの基準")]
        if "カメラ" in what: cameras(po, d, G, RO)
    print("%.0f秒" % (time.time() - t0))
