"""Budget gain (AP@1000 - AP@300) against evaluation-set size, on random subsets of the 13,000 confirm images.
Post hoc and descriptive: no pass/fail rule.
Each subset's excess gain over the full set is split exactly in two: "class_part" (the classes that have ground truth in
the subset have a different mean full-set gain) and "image_part" (the same classes gain more when scored on fewer images).
  python experiments/p8a/set_size_gain.py LVIS_VAL.json CAPDIR [--models=yw,owl] [--draws=40] [--out=FILE.json]
CPU only; reads the stored capture pools and prints a small JSON."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, load_pool  # noqa: E402

from llmcv.cascade import LvisFast  # noqa: E402

SIZES = (500, 1000, 2000, 4000, 8000)


def curve(ann, ids, img, box, cls, score, sizes=SIZES, draws=40, seed=0):
    """Each subset is a 0/1 image weight, so detections are matched once. A class with no box in a subset is left out, as in LVIS."""
    L = LvisFast(ann, ids)
    L.set_detections(img, cls, box)
    tp, ign = L.match(score)
    starts = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
    rank = np.arange(len(img)) - np.repeat(starts, np.diff(np.r_[starts, len(img)]))
    rng = np.random.default_rng(seed)
    rows = [np.ones(len(ids))]
    for n in sizes:
        for _ in range(draws):
            w = np.zeros(len(ids))
            w[rng.choice(len(ids), n, replace=False)] = 1
            rows.append(w)
    a3, a10 = (ap_masked(L, tp, ign, score, rank < b, np.array(rows)) for b in (300, 1000))
    base, gain = np.nanmean(a3, axis=1) * 100, np.nanmean(a10 - a3, axis=1) * 100
    has = ~np.isnan(a3)
    ncls = has.sum(1)
    per = (a10 - a3) * 100  # per subset and class; row 0 is the full set
    class_part = np.array([per[0, h].mean() for h in has]) - gain[0]
    image_part = gain - gain[0] - class_part

    def by_freq(x):
        return {k: round(float(np.nanmean(x[:, L.freq == f])), 3) if np.any(has[:, L.freq == f]) else None for f, k in enumerate("rcf")}

    def row(s):
        return {"AP300": round(float(base[s].mean()), 3), "gain": round(float(gain[s].mean()), 3),
                "gain_sd": round(float(gain[s].std(ddof=1)), 3) if s.stop - s.start > 1 else None,
                "gain_min": round(float(gain[s].min()), 3), "gain_max": round(float(gain[s].max()), 3),
                "share_pct": round(float((100 * gain[s] / base[s]).mean()), 2), "classes": round(float(ncls[s].mean()), 1),
                "class_part": round(float(class_part[s].mean()), 3), "image_part": round(float(image_part[s].mean()), 3),
                "class_part_sd": round(float(class_part[s].std(ddof=1)), 3) if s.stop - s.start > 1 else None,
                "image_part_sd": round(float(image_part[s].std(ddof=1)), 3) if s.stop - s.start > 1 else None,
                "class_count": {k: round(float(has[s][:, L.freq == f].sum(1).mean()), 1) for f, k in enumerate("rcf")},
                "gain_by_freq": by_freq(per[s]), "full_gain_of_present": by_freq(np.where(has[s], per[0], np.nan))}

    out = {str(len(ids)): row(slice(0, 1))}
    for k, n in enumerate(sizes):
        out[str(n)] = row(slice(1 + k * draws, 1 + (k + 1) * draws))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    ann = json.loads(pathlib.Path(args[0]).read_text())
    capdir = pathlib.Path(args[1])
    meta = json.loads((capdir / "meta.json").read_text())
    pos = [k for k, im in enumerate(meta["images"]) if im["set"] == "confirm"]
    lo, hi = pos[0], pos[-1] + 1
    assert hi - lo == len(pos), "confirm images are not contiguous in meta.json"
    ids = [meta["images"][k]["id"] for k in pos]
    out = {}
    for model in opts.get("models", "yw,owl").split(","):
        pool = load_pool(capdir, model, "iou0.7")
        sel = (pool["img"] >= lo) & (pool["img"] < hi)
        img = (pool["img"][sel] - lo).astype(np.int64)
        assert np.all(np.diff(img) >= 0), "pools are not in image order"
        print("scoring", model, "...", file=sys.stderr, flush=True)
        out[model] = curve(ann, ids, img, pool["box"][sel], pool["cls"][sel].astype(np.int64),
                           pool["score"][sel].astype(np.float64), draws=int(opts.get("draws", 40)))
    text = json.dumps(out, indent=1)
    if "out" in opts:
        pathlib.Path(opts["out"]).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
