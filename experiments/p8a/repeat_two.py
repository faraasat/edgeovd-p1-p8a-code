"""Part B of docs/phases/p8a-more-detectors-prereg.md: the two tests that had been run on one detector only.
  repeat_two.py gate  LVIS_VAL.json CAPDIR - - RES.json               background gate (D6)
  repeat_two.py calls LVIS_VAL.json CAPDIR DETS.npz SCOREDIR RES.json  learned choice of at most 10 checks (V1)"""
import itertools, json, pathlib, sys, time
from multiprocessing import get_context
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, group_means, load_pool
from llmcv.bggate import class_bias, class_evidence, class_ranks, rescore
from llmcv.budget import count_bin, gt_counts_by_class, priorities, topk_per_image
from llmcv.cascade import LvisFast, bootstrap_weights, final_scores, fit_calibrator
Pool = get_context("fork").Pool  # workers read the large arrays in G without copying
GR = ("AP", "APr", "APc", "APf"); SETS = ("tune2", "confirm"); G = {}
GRID = {"rank": [{"R": R, "lam": l} for R, l in itertools.product((5, 10, 20, 40, 80, 160), (.5, .2, .05))],
        "softmax": [{"beta": b, "T": T, "gamma": g} for b, T, g in itertools.product((0, 1), (.5, 1, 2), (.1, .25, .5, 1))],
        "boost": [{"b": b, "tau": t} for b, t in itertools.product((.5, 1, 2), (.05, .1, .2, .3))]}
POL = ("top_score", "rare_first", "group_gate", "vov", "oracle"); DEPTH = 100

def iv(d):
    sd = d[1:].std(0, ddof=1); lo, hi = np.percentile(d[1:], (2.5, 97.5), axis=0)
    return {g: {"d": round(float(d[0, i]), 3), "ci": [round(float(lo[i]), 3), round(float(hi[i]), 3)],
                "ci_normal": [round(float(d[0, i] + s * 1.96 * sd[i]), 3) for s in (-1, 1)]} for i, g in enumerate(GR)}

def ranks(img):
    st = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
    return np.arange(len(img)) - np.repeat(st, np.diff(np.r_[st, len(img)]))

def setup(annp, cap):
    ann, meta = json.loads(pathlib.Path(annp).read_text()), json.loads((pathlib.Path(cap) / "meta.json").read_text())
    pos = {s: np.array([k for k, im in enumerate(meta["images"]) if im["set"] == s]) for s in SETS}
    for p in pos.values(): assert np.all(np.diff(p) == 1), "a set must be a run of positions"
    return ann, meta, pos

# ---- D6. Every variant multiplies or shifts all boxes of one class in one image together, so the order inside an
# (image, class) group and hence the matching do not change; the budget keeps a prefix of each group. One match is enough.
class Gate:
    def __init__(self, ann, meta, pos, pool, s, boot):
        p = pos[s]; w = (pool["img"] >= p[0]) & (pool["img"] <= p[-1]); self.P = {k: v[w] for k, v in pool.items()}
        self.P["img"] = (self.P["img"] - p[0]).astype(np.int64); self.P["cls"] = self.P["cls"].astype(np.int64); self.n = len(p)
        self.L = LvisFast(ann, [meta["images"][k]["id"] for k in p]); self.L.set_detections(self.P["img"], self.P["cls"], self.P["box"])
        self.tp, self.ign = self.L.match(self.P["score"].astype(np.float64)); self.E = class_evidence(self.P, self.n, self.L.n_cat)
        self.r = class_ranks(self.E); self.W = bootstrap_weights(self.n, boot, seed=0)
    def ap(self, kind, par, mu):
        sc = rescore(self.P, self.E, self.r, self.L.freq, kind, **({**par, "mu": mu} if kind == "softmax" else par)); out = {}
        o = np.lexsort((-sc, self.P["img"])); rk = np.empty(len(o), np.int64); rk[o] = ranks(self.P["img"][o])
        for B in (300, 1000): out[B] = group_means(ap_masked(self.L, self.tp, self.ign, sc, rk < B, self.W), self.L.freq) * 100
        return out

def gtask(t): return G["g"].ap(*t, G["mu"])

def gate(annp, cap, _a, _b, res):
    ann, meta, pos = setup(annp, cap); R, t0 = {}, time.time()
    for m in ("yw", "owl"):
        pool = load_pool(cap, m, "iou0.7"); g = G["g"] = Gate(ann, meta, pos, pool, "tune2", 0); G["mu"] = class_bias(g.E)
        jobs = [("base", {})] + [(k, p) for k, ps in GRID.items() for p in ps]
        with Pool(4) as P: A = P.map(gtask, jobs, chunksize=1)
        mean = [(a[300][0, :2] + a[1000][0, :2]) / 2 for a in A]; sel = {}
        for k in GRID:
            ok = [(mean[i][0], -i) for i, j in enumerate(jobs) if j[0] == k and mean[i][1] >= mean[0][1]]
            sel[k] = jobs[-max(ok)[1]][1] if ok else None
        print(m, "tune", sel, round(time.time() - t0), "s", flush=True)
        g = G["g"] = Gate(ann, meta, pos, pool, "confirm", 200); del pool
        jj = [("base", {})] + [(k, p) for k, p in sel.items() if p is not None]
        with Pool(2) as P: C = P.map(gtask, jj, chunksize=1)
        R[m] = {"tune_base": [round(float(x), 3) for x in mean[0]], "tune_grid": [[*j, *(round(float(x), 3) for x in v)] for j, v in zip(jobs[1:], mean[1:])], "selected": sel,
                "base": {B: [round(float(x), 3) for x in C[0][B][0]] for B in (300, 1000)},
                "confirm": {j[0]: {B: iv(c[B] - C[0][B]) for B in (300, 1000)} for j, c in zip(jj[1:], C[1:])}}
        print(m, json.dumps(R[m]["base"]), json.dumps({k: {B: v[B]["AP"] for B in v} for k, v in R[m]["confirm"].items()}), round(time.time() - t0), "s", flush=True)
        pathlib.Path(res).write_text(json.dumps(R, indent=1) + "\n")

# ---- V1. Fitted on tune2, applied to confirm, with the unchanged functions of src/llmcv/budget.py.
def ctask(t):
    pol, B = t; D, cal, test, L, S, cf = (G[k] for k in ("D", "cal", "test", "L", "S", "calib"))
    if pol == "none": esc = np.zeros(len(cal), bool)
    elif pol == "all": esc = D["pool"] & test
    else: esc = topk_per_image(*priorities(D, pol, cal, test, cf, G["ngt"]), D["img"], B)
    s = S["score"].copy(); q = S["at"] >= 0; ix = S["at"][q]; s[q] = final_scores(D, esc, cf, ix)
    tp, ign = L.match(s); a = group_means(ap_masked(L, tp, ign, s, np.ones(len(s), bool), G["W"]), L.freq) * 100
    return float(esc.sum() / L.n_img), a

def calls(annp, cap, detp, sdir, res):
    ann, meta, pos = setup(annp, cap); Z, R, t0 = dict(np.load(detp)), {}, time.time()
    hw = {im["id"]: im["height"] * im["width"] for im in ann["images"]}; area = np.array([hw[im["id"]] if im["set"] in SETS else 1 for im in meta["images"]], float)
    cb = count_bin(np.array([c["image_count"] for c in sorted(ann["categories"], key=lambda c: c["id"])]))
    for m in ("yw", "owl"):
        pool = load_pool(cap, m, "iou0.7"); rk = ranks(pool["img"]); w = (rk < DEPTH) & np.isin(pool["img"], np.concatenate([pos[s] for s in SETS])); P = {k: v[w] for k, v in pool.items()}; rk = rk[w]; del pool
        img, cls = P["img"].astype(np.int64), P["cls"].astype(np.int64); at = np.full((len(meta["images"]), DEPTH), -1); at[img, rk] = np.arange(len(img))
        zi, zc, zr = Z[f"{m}_img"].astype(np.int64), Z[f"{m}_cls"].astype(np.int64), Z[f"{m}_rank"].astype(np.int64)
        za = np.where(zr < DEPTH, at[zi, np.minimum(zr, DEPTH - 1)], -1); k = za >= 0
        assert np.all(za[zr < DEPTH] >= 0) and np.array_equal(cls[za[k]], zc[k]) and np.allclose(P["score"][za[k]], Z[f"{m}_score"][k])
        correct, lab, Ls = np.zeros(len(img), bool), np.zeros(len(img), bool), {}
        for s in SETS:
            y = (zi >= pos[s][0]) & (zi <= pos[s][-1]); L = Ls[s] = LvisFast(ann, [int(x) for x in Z[f"{s}_ids"]]); L.set_detections(zi[y] - pos[s][0], zc[y], Z[f"{m}_box"][y])
            c, l = L.labels(Z[f"{m}_score"][y].astype(np.float64)); q = za[y] >= 0; correct[za[y][q]], lab[za[y][q]] = c[q], l[q]
        cal, test = img <= pos["tune2"][-1], img >= pos["confirm"][0]; assert np.all(cal ^ test)
        y = zi >= pos["confirm"][0]; L = Ls["confirm"]; freq = L.freq; b = P["box"].astype(float)
        G.update(cal=cal, test=test, L=L, W=bootstrap_weights(L.n_img, 200, seed=0), S={"score": Z[f"{m}_score"][y].astype(np.float64), "at": za[y]},
                 ngt=gt_counts_by_class(Ls["tune2"].gt_key, Ls["tune2"].gt_cnt, L.n_cat)); base, R[m] = None, {}
        for v in ("clip", "siglip"):
            V = np.full(len(img), np.nan); V[za[k]] = np.load(pathlib.Path(sdir) / f"{m}_{v}.npy").astype(np.float64)[k]; assert np.isfinite(V[lab]).all()
            D = G["D"] = {"img": img, "cls": cls, "grp": freq[cls], "score": P["score"].astype(np.float64), "correct": correct, "labelled": lab, "pool": np.ones(len(img), bool), "v": V, "freq": freq,
                          "area": (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / area[img], "cnt_bin": cb, "rank": rk}
            G["calib"] = fit_calibrator(D["score"][cal], V[cal], D["grp"][cal], correct[cal], lab[cal], D["pool"][cal])
            jobs = ([("none", 0)] if base is None else []) + [("all", DEPTH)] + [(p, B) for p in POL for B in (10, 5)]
            with Pool(4) as Q: A = Q.map(ctask, jobs, chunksize=1)
            if base is None: base = A[0][1]; R[m]["base"] = [round(float(x), 3) for x in base[0]]
            T = dict(zip(jobs, A)); R[m][v] = {f"{p}@{B}": {"calls": round(c, 2), **iv(a - base)} for (p, B), (c, a) in T.items() if p != "none"}
            for B in (10, 5):
                for p in POL[:3]: R[m][v][f"vov-{p}@{B}"] = iv(T["vov", B][1] - T[p, B][1])
            print(m, v, R[m]["base"], {k: (r["AP"]["d"], r["APr"]["d"], r["APr"]["ci"]) for k, r in R[m][v].items()}, round(time.time() - t0), "s", flush=True)
            pathlib.Path(res).write_text(json.dumps(R, indent=1) + "\n")

if __name__ == "__main__":
    {"gate": gate, "calls": calls}[sys.argv[1]](*sys.argv[2:7])
