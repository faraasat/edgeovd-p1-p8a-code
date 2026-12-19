"""Generalised copy (P1 generality study): sizes via VOCAB_SIZES, official cross-check optional (OFFICIAL=0).
P8 vocab scaling analysis (docs/phases/p8-vocab-scaling.md).
  PYTHONPATH=src:scripts/levers uv run --with lvis --with setuptools python scripts/levers/vocab_analyze.py \
     LVIS_VAL.json IMG_ORDER.json SETS.json DETDIR NAME_DETDIR OUTDIR [--boot=1000]
AP_E = mean per-class AP over the 80 evaluated classes (LvisFast, Fixed AP), per split, path (std, ctrl), config;
paired bootstrap; size-level dAP = mean over draws within each replicate."""
import json
import os
import pathlib
import sys

import numpy as np
from prompt_analyze import load, split_dets

from llmcv.cascade import LvisFast, bootstrap_weights, ci

SPLITS = {"tune": (0, 1000), "test": (1000, 2000)}
SIZES = [int(x) for x in os.environ.get("VOCAB_SIZES", "80,160,320,640,1203").split(",")]
FULL = SIZES[-1]
OFFICIAL = os.environ.get("OFFICIAL", "1") == "1"


def cfgs(size):
    return ["v80"] if size == 80 else [f"v{FULL}"] if size == FULL else [f"v{size}_d{d}" for d in range(3)]


def official_e(ann_path, ids, cat_ids, E, pos, box, sc, cl):
    for a, t in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, a):
            setattr(np, a, t)
    from lvis import LVIS, LVISEval, LVISResults

    gt = LVIS(ann_path)
    dl = [{"image_id": int(ids[p]), "category_id": int(cat_ids[c]), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]),
           float(b[3] - b[1])], "score": float(s)} for p, b, s, c in zip(pos, box, sc, cl, strict=True)]
    res = LVISResults(gt, dl, max_dets=10**9)
    e = LVISEval(gt, res, "bbox")
    e.params.img_ids = [int(i) for i in ids]
    e.params.cat_ids = [int(cat_ids[c]) for c in E]
    e.params.max_dets = 10**9
    e.run()
    return float(e.get_results()["AP"]) * 100


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    ann_path, order_f, sets_f, detdir, outdir = a[0], a[1], a[2], *map(pathlib.Path, a[3:5])
    outdir.mkdir(parents=True, exist_ok=True)
    B = int(o.get("boot", 1000))
    ann = json.loads(pathlib.Path(ann_path).read_text())
    order = json.loads(pathlib.Path(order_f).read_text())
    cat_ids = [c["id"] for c in sorted(ann["categories"], key=lambda c: c["id"])]
    E = json.loads(pathlib.Path(sets_f).read_text())["E"]
    Em = np.zeros(len(cat_ids), bool)
    Em[E] = True
    summary = {"boot": B, "n_E": len(E)}
    for sp, (lo, hi) in SPLITS.items():
        ids = order[lo:hi]
        ev = LvisFast(ann, ids)
        W = bootstrap_weights(len(ids), B, seed=0)
        res = {}
        for size in SIZES:
            for cfg in cfgs(size):
                for path in ("std", "ctrl"):
                    if not (detdir / cfg / path).exists() or not list((detdir / cfg / path).glob("dets_*.npz")):
                        continue
                    pos, box, sc, cl = split_dets(load(detdir / cfg, path), lo, hi)
                    ev.set_detections(pos, cl, box)
                    _, apc = ev.ap(sc, W, cats_ap=True)
                    ape = np.nanmean(apc[:, Em], axis=1)  # [B+1]
                    res[(cfg, path)] = ape
                    if OFFICIAL and cfg in ("v80", f"v{FULL}"):
                        res[(cfg, path, "off")] = official_e(ann_path, ids, cat_ids, E, pos, box, sc, cl)
        prior = float("nan")
        out = {"n_images": hi - lo, "prior_name_AP_E": prior, "configs": {}, "sizes": {}}
        for (cfg, path), ape in [(k, v) for k, v in res.items() if len(k) == 2]:
            d = {"AP_E": float(100 * ape[0]), "official_AP_E": res.get((cfg, path, "off"))}
            out["configs"][f"{cfg}/{path}"] = d
        base = res[("v80", "std")]
        for size in SIZES:
            row = {}
            for path in ("std", "ctrl"):
                ks = [(c, path) for c in cfgs(size) if (c, path) in res]
                if not ks:
                    continue
                mean = np.mean([res[k] for k in ks], axis=0)
                diff = mean - base
                p, lo_, hi_ = (100 * np.array(ci(diff))).tolist()
                row[path] = {"n_draws": len(ks), "AP_E": float(100 * mean[0]), "dAP": p, "lo": lo_, "hi": hi_,
                             "draw_AP_E": [float(100 * res[k][0]) for k in ks]}
                row[path]["draw_dAP_ci"] = [dict(zip(("point", "lo", "hi"), (100 * np.array(ci(res[k] - base))).round(3).tolist(),
                                                     strict=True)) for k in ks]
            out["sizes"][str(size)] = row
        summary[sp] = out
        (outdir / f"vocab_scaling_{sp}.json").write_text(json.dumps(out, indent=1))
    (outdir / "vocab_scaling_summary.json").write_text(json.dumps(summary, indent=1))
    for sp in SPLITS:
        print(sp, "prior name AP_E", round(summary[sp]["prior_name_AP_E"], 2))
        for s, r in summary[sp]["sizes"].items():
            for p, d in r.items():
                print(f"  V={s:5s} {p:4s} AP_E {d['AP_E']:.2f} dAP {d['dAP']:+.2f} [{d['lo']:+.2f},{d['hi']:+.2f}] draws {[round(x,2) for x in d['draw_AP_E']]}")


if __name__ == "__main__":
    main()
