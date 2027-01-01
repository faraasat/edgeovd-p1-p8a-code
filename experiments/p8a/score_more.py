"""Score the four added detectors, and the two old ones with the same code. Rules: docs/phases/p8a-more-detectors-prereg.md.
  python experiments/p8a/score_more.py rules LVIS_VAL.json NEWDIR OLDDIR WORKDIR OUT.json   rules N1-N6, gate P2
  python experiments/p8a/score_more.py tune  LVIS_VAL.json NEWDIR OLDDIR WORKDIR OUT.json   Part C on the three new detectors with all images
CPU only; no model is run. Per-class AP of every setting is stored in WORKDIR, so a stopped run continues where it left off."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import auto_tuning as T
from evaluate import ap_masked, class_weights, load_pool

from llmcv.cascade import LvisFast, bootstrap_weights

OLD, NEW = ("yw", "owl"), ("omdet", "detic", "regionclip", "ovdino")
NMS, WORDS = ("iou0.7", "iou0.5", "iou0.6", "iou0.8"), ("photo_iou0.7", "syn_iou0.7")
NO_WORDS = ("yw", "ovdino")  # only the bare names were captured
BUD, BOOT, DRAWS, N6 = (100, 300, 1000), 200, 40, 4809


def rules_cfgs(m):
    return (*NMS, "agn0.7", *(() if m in NO_WORDS else WORDS))


def rules_rows(m, n_img, ov_rows):
    """0/1 or count weights and where each block is"""
    rng5, rng6, at = np.random.default_rng(0), np.random.default_rng(1), {}
    W = [bootstrap_weights(n_img, BOOT)]
    at["boot"] = slice(0, BOOT + 1)

    def sets(name, n, rng):
        w = np.zeros((DRAWS, n_img))
        for r in w:
            r[rng.choice(n_img, n, replace=False)] = 1
        k = sum(len(x) for x in W)
        W.append(w)
        at[name] = slice(k, k + DRAWS)

    if m == "ovdino":
        sets("n5", 500, rng5)
    else:
        sets("n5", 1000, rng5)
        sets("n6", N6, rng6)  # the same sets as in minival_gap.py
        w = np.zeros((1, n_img))
        w[0, ov_rows] = 1
        at["ov2000"] = slice(sum(len(x) for x in W), None)
        W.append(w)
    return np.concatenate(W), at


def images(a, m):
    """positions in the image list that this detector is scored on, and their LVIS ids"""
    ims = json.loads((pathlib.Path(a["old"]) / "meta.json").read_text())["images"]
    conf = [p for p, i in enumerate(ims) if i["set"] == "confirm"]
    ov = np.sort(np.concatenate([np.load(f)["pos"] for f in pathlib.Path(a["new"]).glob("ovdino_*.npz")]))
    assert len(ov) == 2000 and set(ov) <= set(conf)
    use = [int(p) for p in ov] if m == "ovdino" else conf
    return use, [ims[p]["id"] for p in use], np.searchsorted(conf, ov)


def get(a, m, cfg, use, ids):
    """LvisFast with the scorable boxes, and for each box its score and its rank among ALL boxes of its image"""
    if m in OLD:
        P = load_pool(a["old"], m, cfg)
        img = P["img"].astype(np.int64)
        assert np.all(np.diff(img) >= 0), "pools are not in image order"
        s = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
        P["rank"] = np.arange(len(img)) - np.repeat(s, np.diff(np.r_[s, len(img)]))
    else:
        fs = [np.load(f) for f in sorted(pathlib.Path(a["new"]).glob(f"{m}_*.npz"))]
        P = {k: np.concatenate([f[f"{cfg}_{k}"] for f in fs]) for k in ("img", "box", "score", "cls", "rank")}
        seen = np.concatenate([f["pos"] for f in fs])
        assert len(seen) == len(set(seen)) and set(use) <= set(seen), "images missing or double"
    new = np.full(max(int(P["img"].max()), use[-1]) + 1, -1)
    new[use] = np.arange(len(use))
    L = LvisFast(a["ann"], ids)
    img, cls = new[P["img"]], P["cls"].astype(np.int64)
    k = (img >= 0) & np.isin(img * L.n_cat + cls, L.elig_keys)
    L.set_detections(img[k], cls[k], P["box"][k])
    sc = P["score"][k].astype(np.float64)
    tp, ign = L.match(sc)
    return L, tp, ign, sc, P["rank"][k]


def job(x):
    a, m, cfg = x
    f = pathlib.Path(a["work"]) / (f"rules__{m}__{cfg}.npy" if a["mode"] == "rules" else f"{m}__{cfg}.npy")
    if f.exists():
        return f"{m} {cfg}: already done"
    t0 = time.time()
    a = {**a, "ann": json.loads(pathlib.Path(a["ann_p"]).read_text())}
    use, ids, ov = images(a, m)
    L, tp, ign, sc, rank = get(a, m, cfg, use, ids)
    if a["mode"] == "rules":
        W = rules_rows(m, len(ids), ov)[0]
        r = np.stack([ap_masked(L, tp, ign, sc, rank < b, W) for b in BUD]) * 100
    else:
        r = ap_masked(L, tp, ign, sc, rank < 1000, T.plan(L.n_img)[0]) * 100
    with open(f.with_suffix(".part"), "wb") as fh:
        np.save(fh, r.astype(np.float32))
    f.with_suffix(".part").rename(f)
    return f"{m} {cfg}: {len(sc)} scorable boxes, {(time.time() - t0) / 60:.1f} min"


def diff(x, freq, cw):
    """x [row, class], one paired difference; rows 0..BOOT are the resamples"""
    b, have = np.nanmean(x[1:BOOT + 1], 1), ~np.isnan(x[:BOOT + 1])
    w = cw * have
    both = ((np.where(have, x[:BOOT + 1], 0) * w).sum(1) / w.sum(1))[1:]

    def q(v):
        return [round(float(z), 3) for z in np.percentile(v, [2.5, 97.5])]

    d, se = float(np.nanmean(x[0])), b.std(ddof=1)
    return {"d": round(d, 3), "ci": q(b), "ci_normal": [round(float(d + z * se), 3) for z in (-1.96, 1.96)], "ci_images_and_classes": q(both),
            "by_freq": {k: round(float(np.nanmean(x[0, freq == g])), 3) for g, k in enumerate("rcf")}}


def ratio(sub, full, least):
    r = sub / full
    lo = r.mean() - 1.96 * r.std(ddof=1) / np.sqrt(len(r))
    return {"full": round(float(full), 3), "mean": round(float(sub.mean()), 3), "ratio": round(float(r.mean()), 3), "lower": round(float(lo), 3), "holds": bool(r.mean() >= least and lo > 1)}


def rules(a):
    out = {}
    for m in (*OLD, *NEW):
        _, ids, ov = images(a, m)
        at = rules_rows(m, len(ids), ov)[1]
        L = LvisFast(a["ann"], ids)
        A = {(c, b): np.load(pathlib.Path(a["work"]) / f"rules__{m}__{c}.npy")[i].astype(np.float64) for c in rules_cfgs(m) for i, b in enumerate(BUD)}
        cw = class_weights(~np.isnan(A["iou0.7", 300][0]), L.freq, BOOT)
        o = out[m] = {"images": len(ids), "classes": int((~np.isnan(A["iou0.7", 300][0])).sum()),
                      "AP": {f"{c}@{b}": [round(float(np.nanmean(x[0, s])), 2) for s in (L.freq >= 0, L.freq == 0, L.freq == 1, L.freq == 2)] for (c, b), x in A.items()}}
        g = A["iou0.7", 1000] - A["iou0.7", 300]
        o["P2"] = bool(np.nanmean(A["iou0.7", 300][0]) >= 10)
        o["N1"] = diff(g, L.freq, cw)
        o["N1"]["holds"] = o["N1"]["d"] >= 1 and o["N1"]["ci"][0] > 0
        o["N2"] = diff(A["agn0.7", 1000] - A["iou0.7", 1000], L.freq, cw)
        o["N2"]["holds"] = o["N2"]["d"] <= -1 and o["N2"]["ci"][1] < 0
        o["N3"] = diff(A["iou0.6", 100] - A["iou0.7", 100], L.freq, cw)
        o["N3"]["holds"] = o["N3"]["ci"][0] > 0
        for w in WORDS if m not in NO_WORDS else ():
            d = o[f"N4_{w.split('_')[0]}"] = diff(A[w, 300] - A["iou0.7", 300], L.freq, cw)
            d["result"] = "helps" if d["d"] >= 0.3 and d["ci"][0] > 0 else "hurts" if d["d"] <= -0.3 and d["ci"][1] < 0 else "no clear effect"
        o["N5"] = ratio(np.nanmean(g[at["n5"]], 1), np.nanmean(g[0]), 1.2)
        if "n6" in at:
            o["N6"] = {}
            for b in BUD:
                x = A["iou0.7", b]
                s, F = np.nanmean(x[at["n6"]], 1), np.nanmean(x[0])
                o["N6"][b] = {"full": round(float(F), 3), "mean": round(float(s.mean()), 3), "sd": round(float(s.std(ddof=1)), 3), "min": round(float(s.min()), 3),
                              "gap": round(float(s.mean() - F), 3), "holds": bool(s.mean() - F >= 2)}
            r = at["ov2000"].start
            p = {f"{c}@{b}": float(np.nanmean(x[r])) for (c, b), x in A.items()}
            o["on_the_2000_images"] = {"AP300": p["iou0.7@300"], "N1": p["iou0.7@1000"] - p["iou0.7@300"], "N2": p["agn0.7@1000"] - p["iou0.7@1000"], "N3": p["iou0.6@100"] - p["iou0.7@100"]}
    return out


def tune(a):
    _, ids, _ = images(a, "omdet")
    W, at = T.plan(len(ids))
    L = LvisFast(a["ann"], ids)
    npos = np.stack([np.bincount(L.gt_key % L.n_cat, weights=w[L.gt_key // L.n_cat], minlength=L.n_cat) for w in W])
    out = {}
    for m in NEW[:3]:
        cs = NMS + WORDS
        A = np.stack([np.load(pathlib.Path(a["work"]) / f"{m}__{c}.npy") for c in cs]).astype(np.float64)
        o = out[m] = {"full_AP": {c: round(float(np.nanmean(A[i, 0])), 3) for i, c in enumerate(cs)}, "by_size": {}}
        rng = np.random.default_rng(2)
        for n in T.SIZES:
            ks = [T.choose(A, x, npos[x[0]], rng) for x in at[n]]
            g = {t: np.array([T.gains(A, k[t], x[:3]) for k, x in zip(ks, at[n], strict=True)]) for t in T.TUNERS}
            e = o["by_size"][n] = {t: T.table(g[t]) for t in T.TUNERS}
            e["bandit_minus_equal_R"] = T.spread(g["bandit"][:, 2] - g["equal"][:, 2])
            e["bandit_minus_search_R"] = T.spread(g["bandit"][:, 2] - g["search"][:, 2])
            e["shuffled_minus_random_F"] = T.spread(g["shuffled"][:, 1] - g["random"][:, 1])
        e = o["by_size"][T.MAIN]
        s, d = e["search"], e["bandit_minus_equal_R"]
        o["rules"] = {"A1": s["luck"]["mean"] >= 0.5 and s["luck"]["lo"] > 0, "A2": s["R"]["mean"] <= 0.5 * s["T"]["mean"], "A3": d["mean"] >= 0.1 and d["lo"] > 0}
    return out


def main():
    a = dict(zip(("mode", "ann_p", "new", "old", "work", "out"), sys.argv[1:7], strict=True))
    pathlib.Path(a["work"]).mkdir(parents=True, exist_ok=True)
    jobs = [(a, m, c) for m in (*NEW, *OLD) for c in rules_cfgs(m)] if a["mode"] == "rules" else [(a, m, c) for m in NEW[:3] for c in NMS + WORDS]
    with get_context("spawn").Pool(4) as p:
        for x in p.imap_unordered(job, jobs):
            print(x, flush=True)
    a["ann"] = json.loads(pathlib.Path(a["ann_p"]).read_text())
    r = rules(a) if a["mode"] == "rules" else tune(a)
    pathlib.Path(a["out"]).write_text(json.dumps(r, indent=1))
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
