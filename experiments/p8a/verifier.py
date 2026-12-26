"""CLIP/SigLIP check of stored detections (docs/phases/p8a-verifier-prereg.md).
  verifier.py pack LVIS_VAL.json CAPDIR OUT.npz          scored-class detections of tune2 and confirm, both detectors
  verifier.py eval LVIS_VAL.json OUT.npz SCOREDIR RES.json"""
import json, pathlib, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, group_means
from llmcv.cascade import LvisFast, bootstrap_weights
W_GRID, DEPTHS, SETS = (0, .25, .5, 1, 1.5, 2, 3, 4), (100, 10, 1000), ("tune2", "confirm")

def pack(annp, cap, out):
    ann, meta = json.loads(pathlib.Path(annp).read_text()), json.loads((pathlib.Path(cap) / "meta.json").read_text())
    ncat, elig = None, {}
    for s in SETS:
        pos = np.array([k for k, im in enumerate(meta["images"]) if im["set"] == s])
        L = LvisFast(ann, [meta["images"][k]["id"] for k in pos]); elig[s] = (pos, L.elig_keys); ncat = L.n_cat
    R = {"names": np.array(meta["names"]), "urls": np.array([im["url"] for im in meta["images"]])}
    for s in SETS: R[f"{s}_pos"], R[f"{s}_ids"] = elig[s][0], np.array([meta["images"][k]["id"] for k in elig[s][0]])
    for m in ("yw", "owl"):
        P = []
        for f in sorted(pathlib.Path(cap).glob(f"{m}_*.npz")):
            z = np.load(f)
            if "iou0.7_img" not in z.files: continue
            img, cls, sc, box = (z[f"iou0.7_{k}"] for k in ("img", "cls", "score", "box"))
            start = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]; rank = np.arange(len(img)) - np.repeat(start, np.diff(np.r_[start, len(img)]))
            assert np.all((np.diff(sc) <= 1e-7) | (np.diff(img) != 0)), "pools must be sorted by score"
            use = np.zeros(len(img), bool)
            for s in SETS:
                pos, keys = elig[s]; w = np.nonzero((img >= pos[0]) & (img <= pos[-1]))[0]
                use[w] = np.isin((img[w].astype(np.int64) - pos[0]) * ncat + cls[w], keys)
            P.append((img[use], cls[use], sc[use], box[use], rank[use].astype(np.int16)))
        for i, k in enumerate(("img", "cls", "score", "box", "rank")): R[f"{m}_{k}"] = np.concatenate([p[i] for p in P])
        print(m, len(R[f"{m}_img"]), flush=True)
    np.savez_compressed(out, **R)

class Part:
    def __init__(self, ann, Z, m, s):
        pos = Z[f"{s}_pos"]; sel = (Z[f"{m}_img"] >= pos[0]) & (Z[f"{m}_img"] <= pos[-1]); self.sel, self.n = sel, len(pos)
        self.L = LvisFast(ann, [int(x) for x in Z[f"{s}_ids"]]); self.cls = Z[f"{m}_cls"][sel].astype(np.int64)
        self.L.set_detections((Z[f"{m}_img"][sel] - pos[0]).astype(np.int64), self.cls, Z[f"{m}_box"][sel])
        p = np.clip(Z[f"{m}_score"][sel].astype(np.float64), 1e-6, 1 - 1e-6); self.logit, self.rank = np.log(p / (1 - p)), Z[f"{m}_rank"][sel]
    def ap(self, key, W):
        tp, ign = self.L.match(key)
        return group_means(ap_masked(self.L, tp, ign, key, np.ones(len(key), bool), W), self.L.freq) * 100

def auroc(x, y):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); u, inv, c = np.unique(x[o], return_inverse=True, return_counts=True); e = np.cumsum(c); r[o] = ((e - c + 1 + e) / 2)[inv]
    n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))

def evaluate(annp, pk, sdir, res):
    t0, ann, Z = time.time(), json.loads(pathlib.Path(annp).read_text()), dict(np.load(pk)); G = ("AP", "APr", "APc", "APf"); out = {"base": {}, "cells": {}, "auroc_rare": {}}
    for m in ("yw", "owl"):
        T, C = (Part(ann, Z, m, s) for s in SETS); one, W = np.ones((1, T.n)), bootstrap_weights(C.n, 200, seed=0); base = C.ap(C.logit, W); out["base"][m] = np.round(base[0], 3).tolist()
        tp, ign = C.L.match(C.logit); ok = (~ign[0]) & (C.L.freq[C.cls] == 0); y = tp[0][ok]; out["auroc_rare"][m] = {"n": int(ok.sum()), "correct": int(y.sum()), "detector": round(auroc(C.logit[ok], y), 3)}
        for v in ("clip", "siglip"):
            V = np.load(pathlib.Path(sdir) / f"{m}_{v}.npy").astype(np.float64); assert np.isfinite(V).all() and len(V) == len(Z[f"{m}_img"]); vt, vc = V[T.sel], V[C.sel]
            out["auroc_rare"][m][v] = round(auroc(vc[ok], y), 3)
            for K in DEPTHS:
                a = T.rank < K; mu, sd = vt[a].mean(), vt[a].std(); f = lambda P, x, w: P.logit + w * (P.rank < K) * (x - mu) / sd
                tune = [round(float(T.ap(f(T, vt, w), one)[0, 0]), 6) for w in W_GRID]; w = W_GRID[int(np.argmax(tune))]
                d = C.ap(f(C, vc, w), W) - base; se = d[1:].std(0, ddof=1)
                out["cells"][f"{m} {v} K{K}"] = {"w": w, "tune_AP": tune, **{g: [round(float(d[0, i] + s * z * se[i]), 3) for s, z in ((0, 0), (-1, 1.96), (1, 1.96), (-1, 2.73), (1, 2.73))] for i, g in enumerate(G)}}
                print(m, v, K, w, out["cells"][f"{m} {v} K{K}"]["AP"], out["cells"][f"{m} {v} K{K}"]["APr"], round(time.time() - t0), "s", flush=True)
    pathlib.Path(res).write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out["auroc_rare"]), out["base"])

if __name__ == "__main__":
    pack(*sys.argv[2:5]) if sys.argv[1] == "pack" else evaluate(*sys.argv[2:6])
