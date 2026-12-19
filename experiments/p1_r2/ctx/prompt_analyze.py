"""P8 prompt levers analysis (docs/phases/p8-prompt-levers.md). numpy + llmcv.cascade.LvisFast only (the optional
official-API cross-check needs `lvis`).

  PYTHONPATH=src uv run --with lvis --with setuptools python scripts/levers/prompt_analyze.py \
      LVIS_VAL.json IMG_ORDER.json DETDIR OUTDIR [--boot=1000] [--official=1]

Per variant and split: Fixed AP (per-class top-10000 cap per split) with LvisFast, official lvis API cross-check,
per-class AP; paired bootstrap over images of the difference to `name`; rare improved/worsened and the same with
classes of <= 2 GT boxes removed. Writes OUTDIR/prompt_<variant>_<split>.json and prompt_summary.json."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from llmcv.cascade import LvisFast, bootstrap_weights, ci

VARIANTS = ["name", "photo", "syn", "def", "namedef", "tpl", "syntpl"]
SPLITS = {"tune": (0, 1000), "test": (1000, 2000)}


_GT: dict = {}


def load(detdir, v):
    parts = [np.load(f) for f in sorted((detdir / v).glob("dets_*.npz"))]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("pos", "box", "score", "cls")}


def split_dets(D, lo, hi, cap=10000):
    m = (D["pos"] >= lo) & (D["pos"] < hi)
    pos, box, sc, cl = D["pos"][m] - lo, D["box"][m], D["score"][m], D["cls"][m].astype(np.int64)
    keep = np.zeros(len(sc), bool)
    for c in np.unique(cl):
        ii = np.nonzero(cl == c)[0]
        keep[ii[np.argsort(-sc[ii], kind="stable")[:cap]]] = True
    return pos[keep], box[keep], sc[keep], cl[keep]


def official(ann_path, ids, cats, pos, box, sc, cl):
    import numpy as _np

    for a, t in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(_np, a):
            setattr(_np, a, t)
    from lvis import LVIS, LVISEval, LVISResults

    if "gt" not in _GT:
        _GT["gt"] = LVIS(ann_path)
    gt = _GT["gt"]
    dl = [{"image_id": int(ids[p]), "category_id": int(cats[c]), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]),
           float(b[3] - b[1])], "score": float(s)} for p, b, s, c in zip(pos, box, sc, cl, strict=True)]
    big = 10**9
    res = LVISResults(gt, dl, max_dets=big)
    e = LVISEval(gt, res, "bbox")
    e.params.img_ids = [int(i) for i in ids]
    e.params.max_dets = big
    e.run()
    r = e.get_results()
    return {k: float(r[k]) * 100 for k in ("AP", "APr", "APc", "APf")}


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    ann_path, order_f, detdir, outdir = a[0], a[1], pathlib.Path(a[2]), pathlib.Path(a[3])
    outdir.mkdir(parents=True, exist_ok=True)
    B = int(o.get("boot", 1000))
    do_off = int(o.get("official", 1))
    variants = [v for v in VARIANTS if (detdir / v).exists()]
    ann = json.loads(pathlib.Path(ann_path).read_text())
    order = json.loads(pathlib.Path(order_f).read_text())
    cats = [c["id"] for c in sorted(ann["categories"], key=lambda c: c["id"])]
    summary = {"boot": B, "variants": variants, "splits": {s: list(r) for s, r in SPLITS.items()}}
    for sp, (lo, hi) in SPLITS.items():
        ids = order[lo:hi]
        ev = LvisFast(ann, ids)
        W = bootstrap_weights(len(ids), B, seed=0)
        gt_cnt = np.zeros(ev.n_cat)
        for k, c in zip(ev.gt_key, ev.gt_cnt, strict=True):
            gt_cnt[k % ev.n_cat] += c
        res = {}
        for v in variants:
            D = load(detdir, v)
            if len(np.unique(D["pos"][(D["pos"] >= lo) & (D["pos"] < hi)])) < 1:
                continue
            pos, box, sc, cl = split_dets(D, lo, hi)
            ev.set_detections(pos, cl, box)
            ap, apc = ev.ap(sc, W, cats_ap=True)
            res[v] = {"ap": ap, "apc": apc, "n_dets": int(len(sc)),
                      "official": official(ann_path, ids, cats, pos, box, sc, cl) if do_off else None}
        base = res["name"]
        rare = ev.freq == 0
        have = gt_cnt > 0
        out_sp = {"n_images": hi - lo, "classes_with_gt": {g: int((have & (ev.freq == i)).sum())
                                                          for i, g in enumerate("rcf")},
                  "gt_boxes": {g: int(gt_cnt[ev.freq == i].sum()) for i, g in enumerate("rcf")},
                  "rare_classes_gt_le2": int((rare & have & (gt_cnt <= 2)).sum()), "variants": {}}
        for v, r in res.items():
            d = {"point": dict(zip(("AP", "APr", "APc", "APf"), (100 * r["ap"][0]).round(3).tolist(), strict=True)),
                 "official": r["official"], "n_dets": r["n_dets"]}
            diff = r["ap"] - base["ap"]
            d["delta_vs_name"] = {n: dict(zip(("point", "lo", "hi"), (100 * np.array(ci(diff, i))).round(3).tolist(),
                                              strict=True)) for i, n in enumerate(("AP", "APr", "APc", "APf"))}
            dc = r["apc"][0] - base["apc"][0]
            for tag, sel in (("all", rare & have), ("gt_gt2", rare & have & (gt_cnt > 2))):
                d[f"rare_classes_{tag}"] = {"n": int(sel.sum()), "improved": int((dc[sel] > 1e-9).sum()),
                                            "worsened": int((dc[sel] < -1e-9).sum()),
                                            "tied": int((np.abs(dc[sel]) <= 1e-9).sum())}
            # trimmed (classes with <= 2 GT boxes removed) AP / APr deltas with the same bootstrap weights
            keep = have & (gt_cnt > 2)
            tr = {}
            for tag, sel in (("AP", keep), ("APr", keep & rare), ("APc", keep & (ev.freq == 1)),
                             ("APf", keep & (ev.freq == 2))):
                dd = np.nanmean(r["apc"][:, sel] - base["apc"][:, sel], axis=1)
                tr[tag] = dict(zip(("point", "lo", "hi"), (100 * np.array(ci(dd))).round(3).tolist(), strict=True))
            d["delta_vs_name_gt_gt2"] = tr
            out_sp["variants"][v] = d
            (outdir / f"prompt_{v}_{sp}.json").write_text(json.dumps(d, indent=1))
        summary[sp] = out_sp
    (outdir / "prompt_summary.json").write_text(json.dumps(summary, indent=1))
    for sp in SPLITS:
        print(sp, {k: summary[sp][k] for k in ("n_images", "classes_with_gt", "gt_boxes")})
        for v, d in summary[sp]["variants"].items():
            print(f"  {v:8s} AP {d['point']['AP']:.2f} APr {d['point']['APr']:.2f} dAP {d['delta_vs_name']['AP']}"
                  f" rare +{d['rare_classes_all']['improved']}/-{d['rare_classes_all']['worsened']} off {d['official']}")


if __name__ == "__main__":
    main()
