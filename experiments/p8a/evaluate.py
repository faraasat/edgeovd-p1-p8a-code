"""P8-null A generality study: score captured pools (LVIS Fixed AP, no per-image cap beyond the budget under test).
  python evaluate.py ANN.json CAPDIR RESDIR [--boot=200] [--procs=6] [--only=model:cfg,...]
Writes RESDIR/<model>__<cfg>__<set>.npz (bootstrap AP rows, image-only and image+class resampling, per-class AP,
mechanism counts). numpy only; reuses src/llmcv/cascade.LvisFast. Protocol: docs/phases/p8a-generality-prereg.md."""

from __future__ import annotations

import json
import pathlib
import sys
from itertools import pairwise
from multiprocessing import Pool

import numpy as np

from llmcv.cascade import IOU_THR, LvisFast, bootstrap_weights

BUDGETS = (10, 20, 50, 100, 200, 300, 500, 700, 1000)
AP_BUDGETS = (100, 300, 1000)
THRS = (0.001, 0.005, 0.01, 0.02, 0.05)
G: dict = {}


def load_pool(capdir, model, cfg):
    fs = sorted(pathlib.Path(capdir).glob(f"{model}_*.npz"))
    parts = [np.load(f) for f in fs]
    parts = [p for p in parts if f"{cfg}_img" in p.files]
    return {k: np.concatenate([p[f"{cfg}_{k}"] for p in parts]) for k in ("img", "box", "score", "cls")}


def ap_masked(L, tp, ign, score, keep, W, chunk=50):
    """per-class AP [B1, C] (nan if no GT) with detections outside ``keep`` removed."""
    tp = tp & keep[None]
    ign = ign | ~keep[None]
    B1 = len(W)
    gcat, gimg = L.gt_key % L.n_cat, L.gt_key // L.n_cat
    sel = L.elig_det[keep[L.elig_det]]
    cat = (L.det_key[sel] % L.n_cat).astype(np.int64)
    o = np.lexsort((-score[sel], cat))
    sel, cat = sel[o], cat[o]
    cut = np.r_[0, np.nonzero(cat[1:] != cat[:-1])[0] + 1, len(cat)]
    di = (L.det_key[sel] // L.n_cat).astype(np.int64)
    out = np.full((B1, L.n_cat), np.nan)
    for b0 in range(0, B1, chunk):
        Wc = W[b0 : b0 + chunk]
        n1 = len(Wc)
        npos = np.zeros((n1, L.n_cat))
        for b in range(n1):
            npos[b] = np.bincount(gcat, weights=Wc[b, gimg] * L.gt_cnt, minlength=L.n_cat)
        for a, b_ in pairwise(cut):
            c = int(cat[a])
            w = Wc[:, di[a:b_]]
            acc = np.zeros(n1)
            for t in range(len(IOU_THR)):
                ok = ~ign[t, sel[a:b_]]
                is_tp = tp[t, sel[a:b_]] & ok
                is_fp = ~tp[t, sel[a:b_]] & ok
                ctp = np.cumsum(w * is_tp, axis=1)
                cfp = np.cumsum(w * is_fp, axis=1)
                rc = ctp / np.maximum(npos[:, c : c + 1], 1e-12)
                pr = ctp / np.maximum(ctp + cfp, 1e-12)
                pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                kk = np.minimum(np.floor(rc * 100 + 1e-9) + 1, 101)
                prev = np.concatenate([np.zeros((n1, 1)), kk[:, :-1]], axis=1)
                acc += ((kk - prev) * pr).sum(1) / 101.0
            out[b0 : b0 + n1, c] = acc / len(IOU_THR)
        out[b0 : b0 + n1] = np.where(npos > 0, out[b0 : b0 + n1], np.nan)
        # classes with GT but no eligible kept detection: AP 0
        zero = (npos > 0) & np.isnan(out[b0 : b0 + n1])
        out[b0 : b0 + n1][zero] = 0.0
    return out


def group_means(apc, freq, cw=None):
    """[B1, 4] AP, APr, APc, APf; ``cw`` [B1, C] class resampling counts (None = plain mean over classes with GT)."""
    have = ~np.isnan(apc)
    a = np.where(have, apc, 0.0)
    w = have.astype(float) if cw is None else cw * have
    out = np.zeros((len(apc), 4))
    out[:, 0] = (a * w).sum(1) / np.maximum(w.sum(1), 1e-12)
    for g in range(3):
        m = (freq == g)[None]
        out[:, 1 + g] = (a * w * m).sum(1) / np.maximum((w * m).sum(1), 1e-12)
    return out


def class_weights(have0, freq, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    C = len(freq)
    cw = np.ones((n_boot + 1, C))
    for b in range(1, n_boot + 1):
        cw[b] = 0
        for g in range(3):
            idx = np.nonzero(have0 & (freq == g))[0]
            if len(idx):
                cw[b] += np.bincount(rng.choice(idx, len(idx)), minlength=C)
    return cw


def mechanism(L, tp, ign, score, rank, cfg):
    freq = L.freq
    grp = freq[(L.det_key % L.n_cat).astype(np.int64)]
    elig = ~ign[0]
    t5 = tp[0] & elig
    gtg = freq[L.gt_key % L.n_cat]
    m = {"gt_boxes": np.array([L.gt_cnt[gtg == g].sum() for g in range(3)])}
    m["tp_by_budget"] = np.array([[(t5 & (rank < k) & (grp == g)).sum() for g in range(3)] for k in BUDGETS])
    ex = (rank >= 300) & (rank < 1000)
    m["extra"] = np.array([ex.sum(), (ex & elig).sum(), (ex & t5).sum(), (ex & elig & ~t5).sum()])
    m["extra_tp_by_group"] = np.array([(ex & t5 & (grp == g)).sum() for g in range(3)])
    m["extra_score_q"] = np.array([np.quantile(score[ex & t5], [.1, .5, .9]) if (ex & t5).any() else [np.nan] * 3,
                                   np.quantile(score[ex & elig & ~t5], [.1, .5, .9]) if (ex & elig & ~t5).any() else [np.nan] * 3,
                                   np.quantile(score[ex & ~elig], [.1, .5, .9]) if (ex & ~elig).any() else [np.nan] * 3])
    dup = np.zeros(L.n_det, bool)
    for _k, idx, iou, _nx in L.groups:
        if iou is not None:
            mm = iou.max(1) >= 0.5
            dup[idx[mm & ~tp[0][idx]]] = True
    rows = []
    for B in AP_BUDGETS:
        kp = rank < B
        rows.append([kp.sum(), (kp & t5).sum(), (kp & dup & elig).sum(), (kp & elig & ~t5 & ~dup).sum(), (kp & ~elig).sum()])
    m["fate_by_budget"] = np.array(rows)  # kept, TP, duplicate FP, other labelled FP, unscored
    return m


def init(g):
    G.update(g)


def task(job):
    model, cfg = job
    ann, meta, capdir, resdir, boot = G["ann"], G["meta"], G["capdir"], G["resdir"], G["boot"]
    pool = load_pool(capdir, model, cfg)
    sets = {}
    for p, im in enumerate(meta["images"]):
        sets.setdefault(im["set"], []).append(p)
    for sname in ("t0", "tune2", "confirm", "oi"):
        outf = pathlib.Path(resdir) / f"{model}__{cfg}__{sname}.npz"
        if outf.exists():
            continue
        if sname not in sets:
            continue
        ps = np.array(sets[sname])
        lo, hi = ps[0], ps[-1]
        sel = (pool["img"] >= lo) & (pool["img"] <= hi)
        if not sel.any():
            continue
        L = LvisFast(ann, [meta["images"][p]["id"] for p in ps])
        img = (pool["img"][sel] - lo).astype(np.int64)
        cls, box, score = pool["cls"][sel].astype(np.int64), pool["box"][sel], pool["score"][sel].astype(np.float64)
        L.set_detections(img, cls, box)
        tp, ign = L.match(score)
        starts = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
        rank = np.arange(len(img)) - np.repeat(starts, np.diff(np.r_[starts, len(img)]))
        n_boot = 0 if sname == "tune2" else boot
        W = bootstrap_weights(len(ps), n_boot, seed=0)
        res = {}
        have0 = None
        keeps = {f"B{B}": rank < B for B in AP_BUDGETS}
        if cfg == "iou0.7" or cfg == "iou0.7" or cfg.endswith("iou0.7"):
            for t in THRS:
                for B in AP_BUDGETS:
                    keeps[f"B{B}_t{t}"] = (rank < B) & (score >= t)
        cw = None
        for k, kp in keeps.items():
            apc = ap_masked(L, tp, ign, score, kp, W)
            if have0 is None:
                have0 = ~np.isnan(apc[0])
                cw = class_weights(have0, L.freq, n_boot, seed=1)
            res[k] = group_means(apc, L.freq)
            res[k + "_cls"] = group_means(apc, L.freq, cw)
            res[k + "_apc"] = apc[0]
        res["n_classes"] = np.array([[(have0 & (L.freq == g)).sum() for g in range(3)]])
        res["n_img"] = np.array([len(ps)])
        mech = mechanism(L, tp, ign, score, rank, cfg)
        import shutil
        import tempfile

        tmp = tempfile.mktemp(suffix=".npz")  # gcsfuse needs sequential writes: write locally, then copy
        np.savez_compressed(tmp, **res, **{f"mech_{k}": v for k, v in mech.items()})
        shutil.copyfile(tmp, str(outf) + ".part")
        pathlib.Path(tmp).unlink()
        pathlib.Path(str(outf) + ".part").rename(outf)
        print("done", model, cfg, sname, flush=True)
    return job


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
    ann_p, capdir, resdir = args[:3]
    pathlib.Path(resdir).mkdir(parents=True, exist_ok=True)
    g = dict(ann=json.loads(pathlib.Path(ann_p).read_text()), meta=json.loads((pathlib.Path(capdir) / "meta.json").read_text()),
             capdir=capdir, resdir=resdir, boot=int(opts.get("boot", 200)))
    G.update(g)
    jobs = [("yw", c) for c in ("iou0.5", "iou0.6", "iou0.7", "iou0.8", "agn0.7")]
    jobs += [("owl", c) for c in ("iou0.5", "iou0.6", "iou0.7", "iou0.8", "agn0.7", "photo_iou0.7", "syn_iou0.7")]
    if "only" in opts:
        keep = set(opts["only"].split(","))
        jobs = [j for j in jobs if f"{j[0]}:{j[1]}" in keep]
    with Pool(int(opts.get("procs", 6)), initializer=init, initargs=(g,)) as p:
        for j in p.imap_unordered(task, jobs):
            print("finished", j, flush=True)


if __name__ == "__main__":
    main()
