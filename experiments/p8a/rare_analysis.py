"""P8-null A extension, Part A: rare-class (AP_r) contrasts on the LVIS confirm set from cached evaluate.py output.
  python rare_analysis.py RESDIR LVIS_VAL.json OUT.json
Rules: docs/phases/p8a-extension-prereg.md (RA1-RA6). numpy only."""
import json
import math
import pathlib
import sys

import numpy as np

res, ann_p, out_p = sys.argv[1:4]


def L(model, cfg):
    z = np.load(pathlib.Path(res) / f"{model}__{cfg}__confirm.npz")
    return {k: (z[k] * 100.0 if k.startswith("B") else z[k]) for k in z.files}


cats = sorted(json.loads(pathlib.Path(ann_p).read_text())["categories"], key=lambda c: c["id"])
rare = np.array([c["frequency"] == "r" for c in cats])


def con(a, ka, b, kb, col):
    d_img, d_cls = a[ka] - b[kb], a[ka + "_cls"] - b[kb + "_cls"]
    p = float(d_img[0, col])
    se_i, se_c = float(np.nanstd(d_img[1:, col], ddof=1)), float(np.nanstd(d_cls[1:, col], ddof=1))
    return {"d": round(p, 3), "se_img": round(se_i, 4), "se_cls": round(se_c, 4),
            "lo": round(p - 1.96 * se_c, 3), "hi": round(p + 1.96 * se_c, 3),
            "lo_img": round(p - 1.96 * se_i, 3), "hi_img": round(p + 1.96 * se_i, 3)}


def sign(a, ka, b, kb):
    d = (a[ka + "_apc"] - b[kb + "_apc"])[rare]
    d = d[~np.isnan(d)]
    up, dn = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    n = up + dn
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(up, dn) + 1)) / 2**n)
    pos = np.sort(d[d > 1e-9])[::-1]
    k = max(1, int(round(0.1 * len(d))))
    top = float(pos[:k].sum() / pos.sum()) if len(pos) else None
    return {"n_rare_classes": int(len(d)), "improved": up, "worse": dn, "unchanged": int(len(d) - n),
            "share_improved_of_changed": round(up / n, 3) if n else None, "p_sign": round(p, 4),
            "top10pct_share_of_positive_gain": None if top is None else round(top, 3)}


S = {}
for m in ("yw", "owl"):
    b = L(m, "iou0.7")
    R = {"n_classes_rcf": b["n_classes"][0].tolist(), "base_APr": {f"B{B}": round(float(b[f"B{B}"][0, 1]), 2) for B in (100, 300, 1000)}}
    R["RA1_budget"] = {"APr": con(b, "B1000", b, "B300", 1), "AP": con(b, "B1000", b, "B300", 0), "sign": sign(b, "B1000", b, "B300")}
    for t in ("0.5", "0.6", "0.8"):
        o = L(m, f"iou{t}")
        R[f"RA2_iou{t}"] = {f"B{B}": {"APr": con(o, f"B{B}", b, f"B{B}", 1), "AP": con(o, f"B{B}", b, f"B{B}", 0), "sign": sign(o, f"B{B}", b, f"B{B}")} for B in (100, 300, 1000)}
    a = L(m, "agn0.7")
    R["RA3_agnostic"] = {f"B{B}": {"APr": con(a, f"B{B}", b, f"B{B}", 1), "AP": con(a, f"B{B}", b, f"B{B}", 0)} for B in (100, 300, 1000)}
    R["RA4_threshold"] = {f"{t}": {f"B{B}": {"APr": con(b, f"B{B}_t{t}", b, f"B{B}", 1), "AP": con(b, f"B{B}_t{t}", b, f"B{B}", 0)} for B in (100, 300, 1000)} for t in (0.005, 0.01, 0.02, 0.05)}
    S[m] = R
pathlib.Path(out_p).write_text(json.dumps(S, indent=1))
print("wrote", out_p)
