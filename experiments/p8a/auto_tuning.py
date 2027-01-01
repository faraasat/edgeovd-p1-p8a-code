"""Does automatic tuning, a bandit included, make gains on small sets look better than they are? Rules: docs/phases/p8a-automatic-tuning-prereg.md.
  python experiments/p8a/auto_tuning.py LVIS_VAL.json CAPDIR WORKDIR --out=FILE.json [--procs=4] [--check=results/p8a/small_set_test.json]
CPU only; no model is run. Per-class AP of each setting is stored in WORKDIR, so a stopped run continues where it left off.
Fixed before the first run: a class learns only from batches that contain it; the baseline is never tried, since its reward is 0 by
definition; Thompson sampling uses a normal prior (mean 0, sd 5 AP) and noise sd 10 AP."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, load_pool
from small_set_test import confirm

from llmcv.cascade import LvisFast

SIZES, DRAWS, BATCH, MAIN, CAP = (500, 1000, 2000, 4000), 40, 100, 1000, 1000
SETTINGS = {"yw": ("iou0.7", "iou0.5", "iou0.6", "iou0.8"),
            "owl": ("iou0.7", "iou0.5", "iou0.6", "iou0.8", "photo_iou0.7", "syn_iou0.7")}  # the first one is the baseline
TUNERS = ("search", "random", "bandit", "equal", "one", "search10", "shuffled")


def plan(n_img, sizes=SIZES, draws=DRAWS, seed=1):
    """rows [subset, image] of 0/1 and where each draw is: row 0 = all; at[n][d] = (T, F, R, first batch row, batches)"""
    rng, rows, at = np.random.default_rng(seed), [np.ones(n_img, np.float32)], {}

    def add(idx):
        w = np.zeros(n_img, np.float32)
        w[idx] = 1
        rows.append(w)
        return len(rows) - 1

    for n in sizes:
        at[n] = []
        for _ in range(draws):
            p = rng.permutation(n_img)
            t, f, r = add(p[:n]), add(p[n:2 * n]), add(p[2 * n:])
            b = [add(p[i:i + BATCH]) for i in range(0, n, BATCH)]
            at[n].append((t, f, r, b[0], len(b)))
    return np.array(rows), at


def load(ann_p, capdir, model, cfg):
    """LvisFast with the scorable boxes of one setting registered, plus all boxes (position, class, score) for the exact version"""
    ids, lo = confirm(capdir)
    pool = load_pool(capdir, model, cfg)
    sel = (pool["img"] >= lo) & (pool["img"] < lo + len(ids))
    img, cls, score, box = pool["img"][sel].astype(np.int64) - lo, pool["cls"][sel].astype(np.int64), pool["score"][sel].astype(np.float64), pool["box"][sel]
    assert np.all(np.diff(img) >= 0), "pools are not in image order"
    starts = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
    rank = np.arange(len(img)) - np.repeat(starts, np.diff(np.r_[starts, len(img)]))
    L = LvisFast(json.loads(pathlib.Path(ann_p).read_text()), ids)
    use = np.isin(img * L.n_cat + cls, L.elig_keys)
    L.set_detections(img[use], cls[use], box[use])
    tp, ign = L.match(score[use])
    return L, tp, ign, score[use], rank[use], (img.astype(np.int32), cls.astype(np.int16), score.astype(np.float32), use, rank)


def job(a):
    ann_p, capdir, work, model, cfg = a
    f = pathlib.Path(work) / f"{model}__{cfg}.npy"
    if f.exists():
        return f"{model} {cfg}: already done"
    t0 = time.time()
    L, tp, ign, score, rank, _ = load(ann_p, capdir, model, cfg)
    ap = ap_masked(L, tp, ign, score, rank < CAP, plan(L.n_img)[0]) * 100
    with open(f.with_suffix(".part"), "wb") as fh:
        np.save(fh, ap.astype(np.float32))
    f.with_suffix(".part").rename(f)
    return f"{model} {cfg}: {len(score)} scorable boxes, {(time.time() - t0) / 60:.1f} min"


# ------------------------------------------------------------------ tuners: AP [setting, class] on T -> setting of each class
def best(gain):
    """highest gain; ties and classes without ground truth keep the baseline (setting 0)"""
    g = np.where(np.isnan(gain), -np.inf, gain)
    k = g.argmax(0)  # the first of equal values, so the baseline wins ties
    return np.where(np.isneginf(g.max(0)), 0, k)


def learner(rew, rng, thompson, prior=5.0, noise=10.0):
    """rew [batch, setting, class], nan where the batch has no ground truth of the class; one setting per class and batch"""
    B, S, C = rew.shape
    n, tot, c = np.zeros((S, C)), np.zeros((S, C)), np.arange(C)
    first = rng.integers(0, S - 1, C)
    for b in range(B):
        have = ~np.isnan(rew[b, 0])
        if thompson:
            prec = 1 / prior**2 + n / noise**2
            draw = tot / noise**2 / prec + rng.normal(size=(S, C)) / np.sqrt(prec)
            arm = 1 + draw[1:].argmax(0)
        else:
            arm = 1 + (first + n.sum(0).astype(int)) % (S - 1)
        n[arm[have], c[have]] += 1
        tot[arm[have], c[have]] += rew[b, arm[have], c[have]]
    mean = np.where(n > 0, tot / np.maximum(n, 1), -np.inf)
    mean[0] = 0.0
    return mean.argmax(0)


def choose(A, at, npos_img, rng):
    """A [setting, row, class] -> {tuner: setting of each class}"""
    t, _f, _r, b0, nb = at
    S, _, C = A.shape
    gain = A[:, t] - A[0, t]
    have, out = ~np.isnan(gain[0]), {}
    out["search"] = best(gain)
    out["random"] = np.where(have, rng.integers(0, S, C), 0)
    rew = np.moveaxis(A[:, b0:b0 + nb] - A[0, b0:b0 + nb], 0, 1)
    out["bandit"], out["equal"] = learner(rew, rng, True), learner(rew, rng, False)
    out["one"] = np.where(have, int(np.nanmean(gain, axis=1).argmax()), 0)
    out["search10"] = np.where(npos_img >= 10, out["search"], 0)
    perm = rng.permuted(np.tile(np.arange(S)[:, None], (1, C)), axis=0)
    out["shuffled"] = np.where(have, perm[out["search"], np.arange(C)], 0)
    return out


def gains(A, k, rows):
    """mean gain over the baseline on each row, over the classes with ground truth there"""
    c = np.arange(A.shape[2])
    return [float(np.nanmean(A[k, r, c] - A[0, r, c])) for r in rows]


def spread(x):
    x = np.asarray(x)
    return {"mean": round(float(x.mean()), 3), "lo": round(float(np.percentile(x, 2.5)), 3), "hi": round(float(np.percentile(x, 97.5)), 3)}


def table(g):
    """g [draw, (T, F, R)]"""
    g = np.asarray(g)
    return {"T": spread(g[:, 0]), "F": spread(g[:, 1]), "R": spread(g[:, 2]), "luck": spread(g[:, 0] - g[:, 1]), "set_size": spread(g[:, 1] - g[:, 2])}


# ------------------------------------------------------------------ exact version: boxes of all classes merged and cut to 1,000 again
E: dict = {}


def exact_job(a):
    k, rows = a
    img, cls, score, sid, eid = E["all"]
    keep = np.nonzero(k[cls] == sid)[0]
    o = keep[np.lexsort((-score[keep], img[keep]))]
    i = img[o]
    starts = np.r_[0, np.nonzero(i[1:] != i[:-1])[0] + 1]
    rank = np.arange(len(i)) - np.repeat(starts, np.diff(np.r_[starts, len(i)]))
    ok = eid[o[rank < CAP]]
    kept = np.zeros(E["L"].n_det, bool)
    kept[ok[ok >= 0]] = True
    ap = ap_masked(E["L"], E["tp"], E["ign"], E["score"], kept, E["W"][list(rows)]) * 100
    return ap


def exact(ann_p, capdir, model, picks, at, W, base, procs):
    parts, L0, n0 = [], None, 0
    for s, cfg in enumerate(SETTINGS[model]):
        L, tp, ign, sc, _rank, (img, cls, score, use, _) = load(ann_p, capdir, model, cfg)
        eid = np.full(len(img), -1, np.int64)
        eid[use] = n0 + np.arange(use.sum())
        n0 += int(use.sum())
        parts.append((img, cls, score, np.full(len(img), s, np.int8), eid, L.det_key, tp, ign, sc))
        L0 = L
    z = list(zip(*parts, strict=True))
    key = np.concatenate(z[5])
    E.update(all=[np.concatenate(z[i]) for i in range(5)], tp=np.concatenate(z[6], 1), ign=np.concatenate(z[7], 1), score=np.concatenate(z[8]), W=W,
             L=SimpleNamespace(n_cat=L0.n_cat, gt_key=L0.gt_key, gt_cnt=L0.gt_cnt, det_key=key, n_det=len(key), elig_det=np.arange(len(key))))
    del parts, z
    with get_context("fork").Pool(procs) as p:
        zero = p.apply(exact_job, ((np.zeros(L0.n_cat, int), (0,)),))[0]
        res = p.map(exact_job, [(k, a[:3]) for k, a in zip(picks, at, strict=True)], chunksize=1)
    drift = float(np.nanmax(np.abs(zero - base[0])))
    return table([np.nanmean(ap - base[list(a[:3])], axis=1) for ap, a in zip(res, at, strict=True)]), drift


def main():
    ann_p, capdir, work = (x for x in sys.argv[1:] if not x.startswith("--"))
    o = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--"))
    procs, t0 = int(o.get("procs", 4)), time.time()
    pathlib.Path(work).mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(procs) as p:
        for m in p.imap_unordered(job, [(ann_p, capdir, work, m, c) for m, cs in SETTINGS.items() for c in cs]):
            print(m, flush=True)
    ids, _ = confirm(capdir)
    W, at = plan(len(ids))
    L = LvisFast(json.loads(pathlib.Path(ann_p).read_text()), ids)
    npos = np.zeros((len(W), L.n_cat), np.int32)
    for r in range(len(W)):
        npos[r] = np.bincount(L.gt_key % L.n_cat, weights=W[r, L.gt_key // L.n_cat], minlength=L.n_cat)
    out = {"checks": {}, "by_size": {}, "exact": {}}
    for m, cs in SETTINGS.items():
        A = np.stack([np.load(pathlib.Path(work) / f"{m}__{c}.npy") for c in cs]).astype(np.float64)
        full = {c: round(float(np.nanmean(A[i, 0])), 3) for i, c in enumerate(cs)}
        out["checks"][m] = {"full_AP": full}
        if "check" in o:
            ref = json.loads(pathlib.Path(o["check"]).read_text())["choices"][m]["full_AP"]
            out["checks"][m]["largest_difference_from_small_set_test"] = max(abs(full[c] - ref[c]) for c in cs)
        out["by_size"][m], rng = {}, np.random.default_rng(2)
        for n in SIZES:
            ks = [choose(A, a, npos[a[0]], rng) for a in at[n]]
            g = {t: np.array([gains(A, k[t], a[:3]) for k, a in zip(ks, at[n], strict=True)]) for t in TUNERS}
            e = {t: table(g[t]) for t in TUNERS}
            e["bandit_minus_equal_R"] = spread(g["bandit"][:, 2] - g["equal"][:, 2])
            e["bandit_minus_search_R"] = spread(g["bandit"][:, 2] - g["search"][:, 2])
            e["shuffled_minus_random_F"] = spread(g["shuffled"][:, 1] - g["random"][:, 1])
            e["changed_classes_search"] = round(float(np.mean([(k["search"] > 0).sum() for k in ks])), 1)
            out["by_size"][m][n] = e
            if n == MAIN:
                picks = [k["search"] for k in ks]
        x, drift = exact(ann_p, capdir, m, picks, at[MAIN], W, A[0], procs)
        out["exact"][m] = {"search": x, "largest_baseline_difference_per_class": round(drift, 4)}
        print(m, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    r = {}
    for m in SETTINGS:
        e = out["by_size"][m][MAIN]
        s, d = e["search"], e["bandit_minus_equal_R"]
        r[m] = {"A1": s["luck"]["mean"] >= 0.5 and s["luck"]["lo"] > 0, "A2": s["R"]["mean"] <= 0.5 * s["T"]["mean"], "A3": d["mean"] >= 0.1 and d["lo"] > 0,
                "exact_within_0.1": abs(out["exact"][m]["search"]["R"]["mean"] - s["R"]["mean"]) <= 0.1}
    out["rules_per_detector"] = r
    pathlib.Path(o["out"]).write_text(json.dumps(out, indent=1))
    print(json.dumps({"checks": out["checks"], "rules": r, "main": {m: out["by_size"][m][MAIN] for m in SETTINGS}, "exact": out["exact"]}), flush=True)


if __name__ == "__main__":
    main()
