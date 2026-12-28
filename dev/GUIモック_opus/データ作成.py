# -*- coding: utf-8 -*-
"""モック用データを Samples と参照実装から作る(作り直すときだけ実行)"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
_s = importlib.util.spec_from_file_location("refimpl", HERE.parent / "AI処理結果_opus" / "参照実装.py")
m = importlib.util.module_from_spec(_s); sys.modules["refimpl"] = m; _s.loader.exec_module(m)
K = 28          # モックの帯画像の解像度 [px/mm]
OUT = HERE / "data"


EDGE = 3.15     # 送り穴の中心からフィルムの端の少し内側まで [mm]


def pack(d, roll):
    # 上下辺が送り穴に食い込むときはロール値にする(設計書4.5)
    for k, bad in (("T", d["edges"]["T"]["pos"] - abs(d["edges"]["T"]["tilt"]) < 1.40 - .1), ("B", d["edges"]["B"]["pos"] + abs(d["edges"]["B"]["tilt"]) > m.D - 1.40 + .1)):
        if bad: d["edges"][k] = dict(pos=roll[k], tilt=0., bow=0.); d["src"][k] = "ロール値"
    return dict(conf=d["conf"], why=d["why"], edges={k: dict(pos=round(float(e["pos"]), 3), tilt=round(float(e["tilt"]), 3), bow=round(float(e["bow"]), 3), src=d["src"][k]) for k, e in d["edges"].items()})


def job(a):
    r, roll, folder = a
    name = Path(r["path"]).stem; L = r["L"].astype(np.float32); u0, u1 = r["u0"], r["u1"]
    auto = m.decide(L, u0, u1, r["c0"], roll)
    mid = (u0 + u1) / 2; ks = np.arange(np.ceil((mid - 17 - roll["phi"]) / m.P), np.floor((mid + 17 - roll["phi"]) / m.P) + 1)
    cands = [dict(c=round(float(roll["phi"] + k * m.P), 3), **pack(m.decide(L, u0, u1, r["c0"], roll, near=roll["phi"] + k * m.P), roll)) for k in ks]
    rgb = m.load_rgb(r["path"]); M = r["M"]
    write(OUT / "neg" / f"{name}.jpg", m.resample(rgb, M, u0, u1, -4.5, m.D + 4.5, K)[:, :, ::-1], 86)
    lin = m.linear_gray(rgb); e = auto["edges"]
    b, rb = m.base_surface(m.lum_strip(lin, M, u0, u1), u0, e)
    x = m.resample(np.log(lin), M, u0, u1, -4.5, m.D + 4.5, K)
    h, w = x.shape; U, V = np.meshgrid(u0 + (np.arange(w) + .5) / K, -4.5 + (np.arange(h) + .5) / K)
    i = [int(round(v)) for v in ((e["T"]["pos"] + 4.5) * K, (e["B"]["pos"] + 4.5) * K, max(e["L"]["pos"] - u0, 0) * K, (e["R"]["pos"] - u0) * K)]
    base = b(U, V) if b is not None and rb < .12 else np.percentile(x[i[0]:i[1], i[2]:i[3]], 99.5)
    sd = (base - x) / np.log(10); d = np.maximum(sd, 0); c = d[i[0] + 20:i[1] - 20, i[2] + 30:i[3] - 30]; lo, hi = np.percentile(c, [.1, 99.9]); lo, hi = max(lo - .05, 0), hi + .1
    # 送り穴まで含めるとき用: 未露光部より明るい側(孔)も持つ符号つき濃度。写真の外は0
    inside = m.resample(np.full(lin.shape, 255, np.uint8), M, u0, u1, -4.5, m.D + 4.5, K) > 250
    write(OUT / "edge" / f"{name}.jpg", np.where(inside, np.clip((sd + .5) * 255, 1, 255), 0).astype(np.uint8), 82)
    j = [int((v + 4.5) * K) for v in (-EDGE, m.D + EDGE)]; missing = bool((~inside[j[0]:j[1], i[2]:i[3]]).mean() > .001); d[~inside] = 0
    write(OUT / "dens" / f"{name}.jpg", (np.clip((d - lo) / (hi - lo), 0, 1) * 255 + .5).astype(np.uint8), 90)
    if name == "IMG_0495": k = 1600 / max(rgb.shape[:2]); write(OUT / "failed.jpg", cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :, ::-1], 86)
    p = np.percentile(c, [.5, 99.7])
    return dict(name=name, roll=folder, u0=float(u0), u1=float(u1), dlo=float(lo), dhi=float(hi), empty=bool(p[1] - p[0] < .30), holes=r["info"]["n_holes"], rms=round(r["info"]["rms"], 3), auto=pack(auto, roll), missing=missing, cands=cands)


def write(p, img, q):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())


if __name__ == "__main__":
    fs = sorted((HERE.parent / "Samples").rglob("*.HEIC"))
    with Pool(10) as pool:
        R = pool.map(m.pass1, fs, 1); jobs = []
        for f in dict.fromkeys(p.parent.name for p in fs):
            rs = [r for r in R if Path(r["path"]).parent.name == f]; ro = m.roll_values(rs); jobs += [(r, ro, f) for r in rs]
        J = pool.map(job, jobs, 1)
    (OUT / "frames.json").write_text(json.dumps(dict(k=K, frames=J), ensure_ascii=False), "utf8"); print(len(J), "コマ")
