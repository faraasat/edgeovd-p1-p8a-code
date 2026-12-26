"""Do the classes move the same way under a change? Reads the per-class AP stored by small_set_test.py; descriptive.
  python experiments/p8a/effect_shape.py LVIS_VAL.json CAPDIR WORKDIR OUT.json"""
import json
import pathlib
import sys

import numpy as np

C = {"budget 100-300 yw": ("yw", "iou0.7__B300__t0.0", "iou0.7__B100__t0.0"), "budget 100-300 owl": ("owl", "iou0.7__B300__t0.0", "iou0.7__B100__t0.0"),
     "agnostic yw": ("yw", "agn0.7__B1000__t0.0", "iou0.7__B1000__t0.0"), "agnostic owl": ("owl", "agn0.7__B1000__t0.0", "iou0.7__B1000__t0.0"),
     "threshold yw": ("yw", "iou0.7__B1000__t0.05", "iou0.7__B1000__t0.0"),
     "photo owl": ("owl", "photo_iou0.7__B300__t0.0", "iou0.7__B300__t0.0"), "synonym owl": ("owl", "syn_iou0.7__B300__t0.0", "iou0.7__B300__t0.0")}


def shape(d, s=slice(41, 81)):
    """d[subset, class]; row 0 is the full set, rows 41-80 are the 1,000-image subsets."""
    f = d[0][~np.isnan(d[0])]
    sub = d[s]
    has = ~np.isnan(sub)
    full = np.broadcast_to(d[0], sub.shape)[has]
    sub = sub[has]
    main = np.sign(f.mean())
    r = {"full_d": f.mean(), "pct_with_net": 100 * (np.sign(f) == main).mean(), "pct_against_net": 100 * (np.sign(f) == -main).mean(),
         "gross_over_net": np.abs(f).sum() / abs(f.sum())}
    for name, m in (("with", np.sign(full) == main), ("against", np.sign(full) == -main)):
        r[f"mean_{name}_full"], r[f"mean_{name}_sub"] = (full[m].mean(), sub[m].mean()) if m.any() else (np.nan, np.nan)
    return {k: round(float(v), 3) for k, v in r.items()}


def main():
    work = pathlib.Path(sys.argv[3])
    out = {k: shape(np.load(work / f"{m}__{a}.npy") - np.load(work / f"{m}__{b}.npy")) for k, (m, a, b) in C.items()}
    pathlib.Path(sys.argv[4]).write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
