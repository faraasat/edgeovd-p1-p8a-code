"""Correct a small-set gain to its full-set size. Rules: docs/phases/p8a-gain-correction-prereg.md
  python gain_correction.py ANN CAPDIR WORK dev|confirm [variant]  (two processes, CPU only)"""
import json, pathlib, sys
from itertools import pairwise
from multiprocessing import get_context
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, load_pool
from small_set_test import BASE, OTHER, PRIMARY
from llmcv.cascade import IOU_THR, LvisFast

CON = {**PRIMARY, **{k: v for k, v in OTHER.items() if k.startswith("budget")}}
VARS = ("A", "B", "A0", "B0")
HALVES = 10


def same_image_above(key, order, flag):
    """For detections in score order: number of flagged boxes of the same image and class at or above each one."""
    k = key[order]; o = np.argsort(k, kind="stable"); f = flag[order][o].astype(np.float64); c = np.cumsum(f)
    st = np.r_[0, np.nonzero(np.diff(k[o]))[0] + 1]; base = np.repeat(c[st] - f[st], np.diff(np.r_[st, len(k)]))
    out = np.empty(len(k)); out[o] = c - base
    return out


def corrected(L, tp, ign, score, keep, W, ratio):
    """{variant: [subset, class]} expected average precision x100 for a set ``ratio`` = (N-1)/(n-1) times larger."""
    out = {v: np.full((len(W), L.n_cat), np.nan) for v in VARS}
    gc, gi = L.gt_key % L.n_cat, L.gt_key // L.n_cat
    npos = np.array([np.bincount(gc, weights=w[gi] * L.gt_cnt, minlength=L.n_cat) for w in W])
    sel = L.elig_det[keep[L.elig_det]]; cat = L.det_key[sel] % L.n_cat
    o = np.lexsort((-score[sel], cat)); sel, cat = sel[o], cat[o]; img = L.det_key[sel] // L.n_cat
    acc = {v: np.zeros((len(W), L.n_cat)) for v in VARS}
    for a, b in pairwise(np.r_[0, np.nonzero(np.diff(cat))[0] + 1, len(cat)]):
        c, s, w = int(cat[a]), sel[a:b], W[:, img[a:b]]; idx = np.arange(b - a); key = img[a:b]
        for t in range(len(IOU_THR)):
            T, F = tp[t, s] & ~ign[t, s], ~tp[t, s] & ~ign[t, s]
            if not T.any(): continue
            st, sf = same_image_above(key, idx, T)[T], same_image_above(key, idx, F)[T]
            ct, cf, wt = np.cumsum(w * T, 1)[:, T], np.cumsum(w * F, 1)[:, T], w[:, T]
            for v in VARS:
                a_t, a_f = (1.0, 0.0) if v.endswith("0") else (st, sf)
                x = a_t + ratio * np.maximum(ct - a_t, 0); y = a_f + ratio * np.maximum(cf - a_f, 0)
                p = np.where(wt > 0, x / (x + y), 0)
                if v[0] == "B": p = np.maximum.accumulate(p[:, ::-1], 1)[:, ::-1] * (wt > 0)
                acc[v][:, c] += p.sum(1)
    for v in VARS: out[v] = np.where(npos > 0, 100 * acc[v] / len(IOU_THR) / np.maximum(npos, 1), np.nan)
    return out


def draws(n_img, n, k, seed):
    rng = np.random.default_rng(seed); W, H = np.zeros((k, n_img)), np.zeros((k * HALVES, n_img))
    for i in range(k):
        r = rng.choice(n_img, n, replace=False); W[i, r] = 1
        for h in range(HALVES): H[i * HALVES + h, rng.choice(r, n // 2, replace=False)] = 1
    return W, H


def job(a):
    annp, cap, work, mode, m, cfg = a
    ims = json.load(open(pathlib.Path(cap) / "meta.json"))["images"]
    use = [p for p, i in enumerate(ims) if (i["set"] == "confirm") == (mode == "confirm")]
    new = np.full(len(ims), -1); new[use] = np.arange(len(use)); N = len(use)
    P = load_pool(cap, m, cfg); img = new[P["img"]]; k = img >= 0; P = {x: v[k] for x, v in P.items()}; img = img[k].astype(np.int64)
    L = LvisFast(json.load(open(annp)), [ims[p]["id"] for p in use])
    cls = P["cls"].astype(np.int64); score = P["score"].astype(np.float64); st = np.r_[0, np.nonzero(np.diff(img))[0] + 1]
    rank = np.arange(len(img)) - np.repeat(st, np.diff(np.r_[st, len(img)]))
    e = np.isin(img * L.n_cat + cls, L.elig_keys); img, cls, score, rank = img[e], cls[e], score[e], rank[e]
    L.set_detections(img, cls, P["box"][e]); tp, ign = L.match(score)
    sizes = (500,) if mode == "dev" else (1000, 500, 2000)
    for s in sorted({x for v in CON.values() if v[0] == m for x in v[1:3] if x[0] == cfg}):
        f = pathlib.Path(work) / f"{mode}_{m}_{s[0]}_{s[1]}_{s[2]}.npz"
        if f.exists(): continue
        keep = (rank < s[1]) & (score >= s[2]); r = {"full": ap_masked(L, tp, ign, score, keep, np.ones((1, N))) * 100}
        r["fullA"] = corrected(L, tp, ign, score, keep, np.ones((1, N)), 1.0)["A"]
        for n in sizes:
            W, H = draws(N, n, 40, n); H = H if n == sizes[0] else W.repeat(HALVES, 0)[:0]
            r[f"raw{n}"] = ap_masked(L, tp, ign, score, keep, W) * 100
            if len(H): r[f"half{n}"] = np.nanmean(ap_masked(L, tp, ign, score, keep, H) * 100, 1).reshape(40, HALVES).mean(1)
            for v, x in corrected(L, tp, ign, score, keep, W, (N - 1) / (n - 1)).items(): r[f"{v}{n}"] = x
        np.savez_compressed(f, N=N, **r)
    return m, cfg


def main():
    annp, cap, work, mode = sys.argv[1:5]; pathlib.Path(work).mkdir(parents=True, exist_ok=True)
    jobs = sorted({(annp, cap, work, mode, v[0], x[0]) for v in CON.values() for x in v[1:3]}, key=lambda j: j[5] != "iou0.7")
    with get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for d in p.imap_unordered(job, jobs): print("done", *d, flush=True)
    rd = lambda m, s: np.load(pathlib.Path(work) / f"{mode}_{m}_{s[0]}_{s[1]}_{s[2]}.npz")
    out = {}
    for n in ((500,) if mode == "dev" else (1000, 500, 2000)):
        o = out[n] = {}; mean = lambda x: np.nanmean(x, 1)
        for name, (m, s1, s0, _) in CON.items():
            a, b = rd(m, s1), rd(m, s0); full = float(mean(a["full"])[0] - mean(b["full"])[0]); g = {"raw": mean(a[f"raw{n}"]) - mean(b[f"raw{n}"])}
            half = a[f"half{n}"] - b[f"half{n}"] if f"half{n}" in a.files else np.nan; g["halves"] = g["raw"] + np.log2(int(a["N"]) / n) * (g["raw"] - half)
            for v in VARS: g[v] = mean(a[f"{v}{n}"]) - mean(b[f"{v}{n}"])
            o[name] = {"full": full, "full_plain_AP": float(mean(a["fullA"])[0] - mean(b["fullA"])[0]), "AP_full": float(mean(b["full"])[0]),
                       "AP_raw": float(mean(b[f"raw{n}"]).mean()), "AP_corrected": {v: float(mean(b[f"{v}{n}"]).mean()) for v in VARS},
                       **{k: {"mean": float(x.mean()), "err": float(abs(x.mean() / full - 1)), "rmse": float(((x - full) ** 2).mean() ** .5)} for k, x in g.items()}}
        med = {k: float(np.median([c[k]["err"] for c in o.values()])) for k in ("raw", "halves", *VARS)}
        o["median_err"] = med
        o["rules"] = {v: {"1_median": med[v] <= .10, "2_closer": sum(c[v]["err"] < c["raw"]["err"] for k, c in o.items() if k in CON), "3_rmse": sum(c[v]["rmse"] < c["raw"]["rmse"] for k, c in o.items() if k in CON), "4_vs_halves": med[v] <= .5 * med["halves"]} for v in VARS}
        print("n", n)
        for k in CON: c = o[k]; print(f"{k:18s} full {c['full']:7.2f} plain {c['full_plain_AP']:7.2f} | " + " ".join(f"{x} {c[x]['mean']:7.2f}({c[x]['err']:.2f},{c[x]['rmse']:.2f})" for x in ("raw", "halves", *VARS)) + f" | AP {c['AP_raw']:.1f}->{c['AP_corrected']['A']:.1f}/{c['AP_corrected']['B']:.1f} full {c['AP_full']:.1f}")
        print(med, o["rules"])
    json.dump(out, open(HERE.parents[1] / f"results/p8a/gain_correction_{mode}.json", "w"), indent=1)


if __name__ == "__main__": main()
