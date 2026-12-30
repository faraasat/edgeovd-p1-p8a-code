"""Class-balanced choice of boxes to check. Rules: docs/phases/p8a-class-balanced-checks-prereg.md
  python class_balanced.py LVIS_VAL.json DETS.npz SCOREDIR CAPDIR yw|owl OUT.json"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import load_pool
from verifier import W_GRID, Part
from llmcv.cascade import bootstrap_weights
annp, pk, sdir, cap, m, outp = sys.argv[1:7]
ann, Z = json.load(open(annp)), dict(np.load(pk)); T, C = (Part(ann, Z, m, s) for s in ("tune2", "confirm")); NC = T.L.n_cat
P = load_pool(cap, m, "iou0.7"); pos = {s: (Z[f"{s}_pos"][0], Z[f"{s}_pos"][-1]) for s in ("tune2", "confirm")}
full = {s: (P["cls"][k].astype(int), P["score"][k].astype(np.float64)) for s, (a, b) in pos.items() for k in [(P["img"] >= a) & (P["img"] <= b)]}; del P
raw = {s: Z[f"{m}_score"][p.sel].astype(np.float64) for s, p in (("tune2", T), ("confirm", C))}
one, W = np.ones((1, T.n)), bootstrap_weights(C.n, 200, seed=0); base = C.ap(C.logit, W); out = {"base": base[0].tolist()}; keepd = {}
def cut(K):
    c, s = full["tune2"]; o = np.lexsort((-s, c)); c, s = c[o], s[o]; st, n = np.searchsorted(c, np.arange(NC)), np.bincount(c, minlength=NC); k = int(round(T.n * K / NC))
    t = np.zeros(NC); ok = n >= k; t[ok] = s[st[ok] + k - 1]; return t
def run(name, v, at, ac, cost):
    x, y = V[v][T.sel], V[v][C.sel]; mu, sd = x[at].mean(), x[at].std(); f = lambda Q, q, a, w: Q.logit + w * a * (q - mu) / sd
    tune = [round(float(T.ap(f(T, x, at, w), one)[0, 0]), 6) for w in W_GRID]; w = W_GRID[int(np.argmax(tune))]; d = C.ap(f(C, y, ac, w), W) - base; keepd[name] = d; se = d[1:].std(0, ddof=1)
    out[name] = {"w": w, "checks_per_image": cost, **{g: [round(float(d[0, i] + z * se[i]), 3) for z in (0, -2.73, 2.73)] for i, g in enumerate(("AP", "APr", "APc", "APf"))}}; print(m, name, out[name], flush=True)
V = {v: np.load(pathlib.Path(sdir) / f"{m}_{v}.npy").astype(np.float64) for v in ("siglip", "clip")}
for v, Ks in (("siglip", (10, 5, 20, 50)), ("clip", (10,))):
    for K in (10, 100): run(f"{v} top{K}", v, T.rank < K, C.rank < K, K)
    for K in Ks:
        t = cut(K); cost = float((full["confirm"][1] >= t[full["confirm"][0]]).sum() / C.n); run(f"{v} balanced{K}", v, raw["tune2"] >= t[T.cls], raw["confirm"] >= t[C.cls], round(cost, 2))
for v in ("siglip", "clip"):
    d = keepd[f"{v} balanced10"] - keepd[f"{v} top10"]; se = d[1:, 0].std(ddof=1); lo = float(d[0, 0] - 2.73 * se); share = out[f"{v} balanced10"]["AP"][0] / out[f"{v} top100"]["AP"][0]
    out[f"{v} test"] = {"cost_ok": out[f"{v} balanced10"]["checks_per_image"] <= 11, "share_of_top100": round(share, 3), "diff_to_top10": [round(float(d[0, 0]), 3), round(lo, 3), round(float(d[0, 0] + 2.73 * se), 3)], "pass": bool(out[f"{v} balanced10"]["checks_per_image"] <= 11 and share >= .5 and lo > 0)}; print(m, v, out[f"{v} test"])
json.dump(out, open(outp, "w"), indent=1)
