"""Budget gain (AP@1000 - AP@300) on sparse against dense images. Protocol: docs/phases/p8a-density-prereg.md.
  python experiments/p8a/density_gain.py LVIS_VAL.json CAPDIR [--models=yw,owl] [--boot=200] [--out=FILE.json]
CAPDIR holds meta.json and the capture pools (<model>_NNNNNN.npz). CPU only; prints a small JSON."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from evaluate import ap_masked, load_pool  # noqa: E402

from llmcv.cascade import LvisFast, bootstrap_weights  # noqa: E402


def per_class_gain(ann, ids, img, box, cls, score, boot, seed):
    """img = position of each detection in ``ids``; detections of one image are in score order.
    Returns AP300, AP1000 as [boot+1, n_classes] (NaN where a class has no ground truth)."""
    L = LvisFast(ann, ids)
    L.set_detections(img, cls, box)
    tp, ign = L.match(score)
    starts = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1]
    rank = np.arange(len(img)) - np.repeat(starts, np.diff(np.r_[starts, len(img)]))
    W = bootstrap_weights(len(ids), boot, seed=seed)
    return tuple(ap_masked(L, tp, ign, score, rank < b, W) for b in (300, 1000))


def take(img, keep_pos):
    """Detections of the images at positions ``keep_pos``, with positions renumbered 0..n-1."""
    new = np.full(int(max(img.max(), keep_pos.max())) + 1, -1)
    new[keep_pos] = np.arange(len(keep_pos))
    sel = new[img] >= 0
    return sel, new[img[sel]]


def summary(x, se=None):
    se = float(np.nanstd(x[1:], ddof=1)) if se is None else se
    return {"d": round(float(x[0]), 3), "lo": round(float(x[0]) - 1.96 * se, 3), "hi": round(float(x[0]) + 1.96 * se, 3), "se": round(se, 4)}


def analyse(ann, ids, img, box, cls, score, boot=200):
    n_box = {i: 0 for i in ids}
    for a in ann["annotations"]:
        if a["image_id"] in n_box:
            n_box[a["image_id"]] += 1
    count = np.array([n_box[i] for i in ids])
    med = float(np.median(count))
    halves = {"sparse": np.nonzero(count <= med)[0], "dense": np.nonzero(count > med)[0]}
    full = per_class_gain(ann, ids, img, box, cls, score, 0, 0)
    out = {"n_img": len(ids), "median_boxes": med,
           "full_AP300": round(float(np.nanmean(full[0][0])) * 100, 3), "full_AP1000": round(float(np.nanmean(full[1][0])) * 100, 3)}
    res = {}
    for seed, (name, pos) in enumerate(halves.items()):
        sel, new = take(img, pos)
        res[name] = per_class_gain(ann, [ids[p] for p in pos], new, box[sel], cls[sel], score[sel], boot, seed)
        out[name] = {"n_img": len(pos), "mean_boxes": round(float(count[pos].mean()), 2)}
    common = ~np.isnan(res["sparse"][0][0]) & ~np.isnan(res["dense"][0][0])
    out["common_classes"] = int(common.sum())
    gain = {}
    for name, (a3, a10) in res.items():
        gain[name] = np.nanmean((a10 - a3)[:, common], axis=1) * 100
        out[name]["gain"] = summary(gain[name])
    se = float(np.hypot(np.nanstd(gain["dense"][1:], ddof=1), np.nanstd(gain["sparse"][1:], ddof=1)))
    c = summary(gain["dense"] - gain["sparse"], se)
    c["verdict"] = "holds" if c["lo"] > 0 else ("contradicted" if c["hi"] < 0 else "inconclusive")
    out["dense_minus_sparse"] = c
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
        assert len(np.unique(img)) == len(ids), f"{model}: {len(np.unique(img))} of {len(ids)} confirm images have detections"
        print("scoring", model, "...", file=sys.stderr, flush=True)
        out[model] = analyse(ann, ids, img, pool["box"][sel], pool["cls"][sel].astype(np.int64),
                             pool["score"][sel].astype(np.float64), int(opts.get("boot", 200)))
    text = json.dumps(out, indent=1)
    if "out" in opts:
        pathlib.Path(opts["out"]).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
