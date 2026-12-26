"""B4 and B5 on the larger set, from stored pools. Rules: docs/phases/p8a-remaining-rows-prereg.md, part 1.
  python experiments/p8a/selection_large.py LVIS_VAL.json CAPDIR OUT.json MODEL"""
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, group_means, load_pool

from llmcv.cascade import LvisFast, bootstrap_weights

BR, BC, BUDGETS = (0, .5, 1, 1.5, 2, 3), (0, .25, .5, 1, 1.5), (50, 100, 200, 300)


def rank_by(img, key):
    """0-based rank within each image, highest key first; ties keep the stored (score) order."""
    o = np.lexsort((np.arange(len(img)), -key, img))
    s = img[o]
    start = np.r_[0, np.nonzero(s[1:] != s[:-1])[0] + 1]
    r = np.empty(len(img), np.int64)
    r[o] = np.arange(len(img)) - np.repeat(start, np.diff(np.r_[start, len(img)]))
    return r


class Set:
    def __init__(self, ann, meta, pool, name):
        pos = [k for k, im in enumerate(meta["images"]) if im["set"] == name]
        sel = (pool["img"] >= pos[0]) & (pool["img"] <= pos[-1])
        assert pos[-1] - pos[0] + 1 == len(pos)
        self.n = len(pos)
        L = self.L = LvisFast(ann, [meta["images"][k]["id"] for k in pos])
        self.img, cls = (pool["img"][sel] - pos[0]).astype(np.int64), pool["cls"][sel].astype(np.int64)
        sc = pool["score"][sel].astype(np.float64)
        p = np.clip(sc, 1e-6, 1 - 1e-6)
        self.logit, self.grp = np.log(p / (1 - p)), L.freq[cls]
        self.use = np.isin(self.img * L.n_cat + cls, L.elig_keys)  # only these can change AP; ranks still use every detection
        L.set_detections(self.img[self.use], cls[self.use], pool["box"][sel][self.use])
        self.score = sc[self.use]
        self.tp, self.ign = L.match(self.score)

    def ap(self, br, bc, budgets, W):
        r = rank_by(self.img, self.logit + np.array([br, bc, 0.0])[self.grp])[self.use]
        return [group_means(ap_masked(self.L, self.tp, self.ign, self.score, r < b, W), self.L.freq) * 100 for b in budgets]


def ci(x):
    d, se = x[0], x[1:].std(0, ddof=1)
    return {k: [round(float(v), 3) for v in (d[i], d[i] - 1.96 * se[i], d[i] + 1.96 * se[i])] for i, k in enumerate(("AP", "APr", "APc", "APf"))}


def main():
    ann_p, cap, outf, model = sys.argv[1:5]
    ann, meta = json.loads(pathlib.Path(ann_p).read_text()), json.loads((pathlib.Path(cap) / "meta.json").read_text())
    pool, t0 = load_pool(cap, model, "iou0.7"), time.time()
    tune = Set(ann, meta, pool, "tune2")
    grid = {(r, c): np.array(tune.ap(r, c, BUDGETS, np.ones((1, tune.n))))[:, 0] for r in BR for c in BC}
    out = {"model": model, "tune_AP": {f"{r}/{c}": np.round(v[:, 0], 3).tolist() for (r, c), v in grid.items()}, "fitted": {}, "fixed_boost": {}}
    best = {b: max(grid, key=lambda k, i=i: (round(grid[k][i, 0], 6), k == (0, 0))) for i, b in enumerate(BUDGETS)}
    print("fit done", round(time.time() - t0), "s", best, flush=True)
    del tune
    conf = Set(ann, meta, pool, "confirm")
    del pool
    W = bootstrap_weights(conf.n, 200, seed=0)
    need = sorted({b for b in BUDGETS if best[b] != (0, 0)} | {100, 300})
    base = dict(zip(need, conf.ap(0, 0, need, W), strict=True))
    out["base_confirm"] = {b: np.round(v[0], 3).tolist() for b, v in base.items()}
    for b in BUDGETS:
        e = {"b_rare": best[b][0], "b_common": best[b][1]}
        if best[b] != (0, 0):
            e["diff"] = ci(conf.ap(*best[b], [b], W)[0] - base[b])
            e["helps_rare"] = bool(e["diff"]["APr"][0] >= 1 and e["diff"]["APr"][1] > 0 and e["diff"]["AP"][0] >= -0.2)
        out["fitted"][b] = e
        print(b, e, flush=True)
    for r in (1, 2):
        for b, v in zip((100, 300), conf.ap(r, 0, (100, 300), W), strict=True):
            out["fixed_boost"][f"b_rare={r}, budget {b}"] = ci(v - base[b])
    out["seconds"] = round(time.time() - t0)
    pathlib.Path(outf).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["fixed_boost"]), out["base_confirm"], out["seconds"], "s")


if __name__ == "__main__":
    main()
