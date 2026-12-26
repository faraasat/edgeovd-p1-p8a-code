"""Do small evaluation sets exaggerate improvements? Rules: docs/phases/p8a-small-set-prereg.md.
  python experiments/p8a/small_set_test.py LVIS_VAL.json CAPDIR WORKDIR --out=FILE.json [--procs=3] [--check=results/p8a/set_size_gain.json]
CPU only; no model is run. Per-class AP of each setting is stored in WORKDIR, so a stopped run continues where it left off."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, load_pool

from llmcv.cascade import LvisFast

SIZES, DRAWS, KS, MAIN = (500, 1000, 2000, 4000, 8000), 40, (1, 2, 3, 5, 10, 20, 30), 1000
IOU = ("iou0.5", "iou0.6", "iou0.7", "iou0.8", "agn0.7")
# setting = (pool, budget, score threshold)
BASE = {b: ("iou0.7", b, 0.0) for b in (100, 300, 1000)}
SETTINGS = {"yw": [*BASE.values(), ("iou0.7", 1000, 0.05), *((c, 1000, 0.0) for c in IOU if c != "iou0.7")],
            "owl": [*BASE.values(), *((c, 1000, 0.0) for c in IOU if c != "iou0.7"),
                    *((c, b, 0.0) for c in ("photo_iou0.7", "syn_iou0.7") for b in (300, 1000))]}
CHOICES = {"yw": IOU, "owl": (*IOU, "photo_iou0.7", "syn_iou0.7")}
# id: (detector, changed setting, baseline, full-set d in the registration)
PRIMARY = {"P1": ("yw", BASE[300], BASE[100], 2.39), "P2": ("owl", BASE[300], BASE[100], 2.84),
           "P3": ("yw", ("agn0.7", 1000, 0.0), BASE[1000], -11.66), "P4": ("owl", ("agn0.7", 1000, 0.0), BASE[1000], -11.45),
           "P5": ("yw", ("iou0.7", 1000, 0.05), BASE[1000], -1.85),
           "P6": ("owl", ("photo_iou0.7", 300, 0.0), BASE[300], -0.86), "P7": ("owl", ("syn_iou0.7", 300, 0.0), BASE[300], 0.62)}
OTHER = {f"budget300-1000_{m}": (m, BASE[1000], BASE[300], None) for m in ("yw", "owl")}
OTHER |= {f"{c}_{m}": (m, (c, 1000, 0.0), BASE[1000], None) for m in ("yw", "owl") for c in ("iou0.5", "iou0.6", "iou0.8")}


def subsets(n_img, sizes=SIZES, draws=DRAWS, seed=0):
    """Row 0 is the full set; the draws are those of set_size_gain.py."""
    rng = np.random.default_rng(seed)
    rows = [np.ones(n_img)]
    for n in sizes:
        for _ in range(draws):
            w = np.zeros(n_img)
            w[rng.choice(n_img, n, replace=False)] = 1
            rows.append(w)
    return np.array(rows)


def score_pool(ann, ids, W, pool, settings):
    """Per-class AP x100 [subset, class] for each (budget, threshold) of one pool. ``pool['img']`` is the position in ids."""
    L = LvisFast(ann, ids)
    img, score = pool["img"].astype(np.int64), pool["score"].astype(np.float64)
    assert np.all(np.diff(img) >= 0), "pools are not in image order"
    starts = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
    rank = np.arange(len(img)) - np.repeat(starts, np.diff(np.r_[starts, len(img)]))
    # LVIS ignores a class that is neither present nor a verified negative in the image; drop those after ranking (memory)
    cls = pool["cls"].astype(np.int64)
    use = np.isin(img * L.n_cat + cls, L.elig_keys)
    img, cls, score, rank = img[use], cls[use], score[use], rank[use]
    L.set_detections(img, cls, pool["box"][use])
    tp, ign = L.match(score)
    return [ap_masked(L, tp, ign, score, (rank < b) & (score >= t), W) * 100 for b, t in settings]


def fname(work, model, s):
    return pathlib.Path(work) / f"{model}__{s[0]}__B{s[1]}__t{s[2]}.npy"


def job(a):
    ann_p, capdir, work, model, cfg = a
    todo = [s for s in SETTINGS[model] if s[0] == cfg and not fname(work, model, s).exists()]
    if not todo:
        return f"{model} {cfg}: already done"
    t0 = time.time()
    ids, lo = confirm(capdir)
    pool = load_pool(capdir, model, cfg)
    sel = (pool["img"] >= lo) & (pool["img"] < lo + len(ids))
    pool = {k: v[sel] for k, v in pool.items()}
    pool["img"] = pool["img"] - lo
    ann = json.loads(pathlib.Path(ann_p).read_text())
    for s, ap in zip(todo, score_pool(ann, ids, subsets(len(ids)), pool, [s[1:] for s in todo]), strict=True):
        f = fname(work, model, s)
        tmp = f.with_suffix(".part")
        with open(tmp, "wb") as fh:
            np.save(fh, ap)
        tmp.rename(f)
    return f"{model} {cfg}: {len(todo)} settings in {(time.time() - t0) / 60:.1f} min"


def confirm(capdir):
    meta = json.loads((pathlib.Path(capdir) / "meta.json").read_text())
    pos = [k for k, im in enumerate(meta["images"]) if im["set"] == "confirm"]
    assert pos[-1] + 1 - pos[0] == len(pos), "confirm images are not contiguous in meta.json"
    return [meta["images"][k]["id"] for k in pos], pos[0]


def exaggerated(sub, full, least):
    """Ratio of the subset mean to the full value, its lower 95% limit, and the rule."""
    r = sub / full
    lo = r.mean() - 1.96 * r.std(ddof=1) / np.sqrt(len(r))
    return {"ratio": round(float(r.mean()), 3), "lower": round(float(lo), 3), "exaggerated": bool(r.mean() >= least and lo > 1)}


def class_means(d, keep):
    """Mean over the kept classes of each subset; nan where a subset keeps none."""
    n = keep.sum(1)
    return np.where(n > 0, np.where(keep, d, 0).sum(1) / np.maximum(n, 1), np.nan)


def summarize(ap, npos, freq, sizes=SIZES, draws=DRAWS):
    """ap[model][setting] = per-class AP [subset, class]; npos[subset, class] = images that contain the class."""
    rows = {n: slice(1 + i * draws, 1 + (i + 1) * draws) for i, n in enumerate(sizes)}
    out = {"contrasts": {}, "choices": {}, "min_images": {}}
    for name, (m, a, b, _reg) in {**PRIMARY, **OTHER}.items():
        d, base = ap[m][a] - ap[m][b], np.nanmean(ap[m][b], axis=1)
        dm = np.nanmean(d, axis=1)
        e = {"full_d": round(float(dm[0]), 3), "full_pct_of_AP": round(float(100 * dm[0] / base[0]), 2), "by_size": {}}
        for n, s in rows.items():
            e["by_size"][n] = {"d": round(float(dm[s].mean()), 3), "sd": round(float(dm[s].std(ddof=1)), 3),
                               "S1": exaggerated(dm[s], dm[0], 1.20), "S2": exaggerated(dm[s] / base[s], dm[0] / base[0], 1.10),
                               "wrong_sign_pct": round(float(100 * (np.sign(dm[s]) != np.sign(dm[0])).mean()), 1)}
        out["contrasts"][name] = e
    for m, cfgs in CHOICES.items():
        A = np.array([np.nanmean(ap[m][(c, 1000, 0.0)], axis=1) for c in cfgs])
        best = int(A[:, 0].argmax())
        out["choices"][m] = {"full_AP": {c: round(float(x), 3) for c, x in zip(cfgs, A[:, 0], strict=True)}, "full_best": cfgs[best]}
        for n, s in rows.items():
            pick = A[:, s].argmax(0)
            out["choices"][m][n] = {"wrong_pct": round(float(100 * (pick != best).mean()), 1),
                                    "mean_AP_lost": round(float((A[best, 0] - A[pick, 0]).mean()), 3),
                                    "picks": {cfgs[i]: int((pick == i).sum()) for i in np.unique(pick)}}
    for n, s in rows.items():
        tab = {}
        for k in KS:
            keep = npos[s] >= k
            t = {"classes": {g: round(float(keep[:, freq == i].sum(1).mean()), 1) for i, g in enumerate("rcf")}, "bias": {}}
            for name, (m, a, b, _reg) in PRIMARY.items():
                d = ap[m][a] - ap[m][b]
                sub = np.nanmean(class_means(d[s], keep)) if keep.any() else np.nan
                full = np.nanmean(class_means(np.broadcast_to(d[0], keep.shape), keep)) if keep.any() else np.nan
                t["bias"][name] = round(float(sub / full), 3) if abs(full) >= 0.3 else None
            tab[k] = t
        out["min_images"][n] = tab
    out["verdict"] = verdict(out)
    return out


def verdict(out):
    c = {p: out["contrasts"][p]["by_size"][MAIN] for p in PRIMARY}
    v = {"S1_count": sum(x["S1"]["exaggerated"] for x in c.values()), "S2_count": sum(x["S2"]["exaggerated"] for x in c.values())}
    v["S1"], v["S2"] = v["S1_count"] >= 5, v["S2_count"] >= 5
    ch = [out["choices"][m][MAIN] for m in CHOICES]
    v["S3"] = all(x["wrong_pct"] >= 20 and x["mean_AP_lost"] >= 0.10 for x in ch)
    tab, v["k"], v["S4"] = out["min_images"][MAIN], None, False
    for k in KS:
        b = [tab[k]["bias"][p] for p in ("P1", "P3", "P5")]
        if None not in b and np.median([round(abs(x - 1), 3) for x in b]) <= 0.10:
            v["k"] = k
            o = [x for p in ("P2", "P4", "P6", "P7") if (x := tab[k]["bias"][p]) is not None]
            v["S4"] = len(o) >= 3 and sum(round(abs(x - 1), 3) > 0.15 for x in o) <= 1
            break
    v["go"] = v["S1"] and v["S2"] and (v["S3"] or v["S4"])
    return v


def check(out, ref):
    """Registered checks; returns the list of problems."""
    bad = [f"{p}: full-set d {out['contrasts'][p]['full_d']} against {r[3]}" for p, r in PRIMARY.items()
           if abs(out["contrasts"][p]["full_d"] - r[3]) > 0.01]
    for m in ("yw", "owl"):
        e = out["contrasts"][f"budget300-1000_{m}"]
        for n in SIZES:
            if abs(e["by_size"][n]["d"] - ref[m][str(n)]["gain"]) > 0.002:
                bad.append(f"budget 300-1000 {m} {n}: {e['by_size'][n]['d']} against {ref[m][str(n)]['gain']}")
    return bad


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    ann_p, capdir, work = args[:3]
    pathlib.Path(work).mkdir(parents=True, exist_ok=True)
    ref = json.loads(pathlib.Path(opts.get("check", HERE.parents[1] / "results/p8a/set_size_gain.json")).read_text())
    jobs = [(ann_p, capdir, work, m, c) for m in SETTINGS for c in dict.fromkeys(s[0] for s in SETTINGS[m])]
    with get_context("spawn").Pool(int(opts.get("procs", 3)), maxtasksperchild=1) as p:
        for i, msg in enumerate(p.imap_unordered(job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    ids, _lo = confirm(capdir)
    L = LvisFast(json.loads(pathlib.Path(ann_p).read_text()), ids)
    present = np.zeros((len(ids), L.n_cat))
    present[L.gt_key // L.n_cat, L.gt_key % L.n_cat] = 1
    ap = {m: {s: np.load(fname(work, m, s)) for s in SETTINGS[m]} for m in SETTINGS}
    out = summarize(ap, subsets(len(ids)) @ present, L.freq)
    bad = check(out, ref)
    out = {"checks_failed": bad, **out}
    pathlib.Path(opts["out"]).write_text(json.dumps(out, indent=1) + "\n")
    print("CHECKS FAILED, do not read the result:\n" + "\n".join(bad) if bad else "checks passed\n" + json.dumps(out["verdict"]))


if __name__ == "__main__":
    main()
