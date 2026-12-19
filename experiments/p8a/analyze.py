"""P8-null A generality study: turn evaluate.py outputs into results/p8a/summary.json (small) and two figures.
  python analyze.py RESDIR ANN.json META.json OUT_SUMMARY.json [FIGDIR]
Decision rules are those of docs/phases/p8a-generality-prereg.md. numpy (+ matplotlib for figures)."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

AP = ("AP", "APr", "APc", "APf")
BUD = (100, 300, 1000)
IOUS = ("0.5", "0.6", "0.7", "0.8")


def L(resdir, model, cfg, sname):
    f = pathlib.Path(resdir) / f"{model}__{cfg}__{sname}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: (z[k] * 100.0 if k.startswith("B") and not k.startswith("mech") else z[k]) for k in z.files}


def ci(x, col, lvl=95):
    """(point, lo, hi) of bootstrap array x[B1, 4] (row 0 = point)."""
    v = x[:, col]
    lo, hi = np.nanpercentile(v[1:], [(100 - lvl) / 2, 100 - (100 - lvl) / 2])
    return float(v[0]), float(lo), float(hi)


def bonf(x, col, z=2.73):
    se = float(np.nanstd(x[1:, col], ddof=1))
    return float(x[0, col] - z * se), float(x[0, col] + z * se)


def normci(x, col):
    """Normal-approximation 95% interval centred on the point estimate, SE from the bootstrap replicates.
    Used for the tables because the percentile interval is not centred on the point (see paper, Section 3)."""
    return bonf(x, col, z=1.96)


def contrast(a, b, key, col=0):
    """a - b on the same bootstrap rows; returns dict with image CI, class+image CI, Bonferroni CI."""
    d_img = a[key] - b[key]
    d_cls = a[key + "_cls"] - b[key + "_cls"]
    p, lo, hi = ci(d_img, col)
    _, clo, chi = ci(d_cls, col)
    blo, bhi = bonf(d_img, col)
    nlo, nhi = normci(d_img, col)
    return {"d": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3), "cls_lo": round(clo, 3), "cls_hi": round(chi, 3),
            "bonf_lo": round(blo, 3), "bonf_hi": round(bhi, 3),
            "norm_lo": round(nlo, 3), "norm_hi": round(nhi, 3),
            "se": round(float(np.nanstd(d_img[1:, col], ddof=1)), 4)}


def verdict_h1(c):
    return "replicates" if c["d"] >= 1.0 and c["lo"] > 0 else ("reversed" if c["hi"] < 0 else "fails to replicate")


def main():
    resdir, ann_p, meta_p, out_p = sys.argv[1:5]
    figdir = sys.argv[5] if len(sys.argv) > 5 else None
    S: dict = {"models": {}}
    for model in ("yw", "owl"):
        if L(resdir, model, "iou0.7", "confirm") is None or L(resdir, model, "syn_iou0.7", "confirm") is None and model == "owl":
            continue
        M: dict = {}
        base = {s: L(resdir, model, "iou0.7", s) for s in ("t0", "tune2", "confirm")}
        for s, b in base.items():
            if b is None:
                continue
            M[s] = {"n_img": int(b["n_img"][0]), "n_classes_rcf": b["n_classes"][0].tolist(),
                    "base": {f"B{B}": [round(float(v), 2) for v in b[f"B{B}"][0]] for B in BUD}}
        for sname in ("t0", "confirm"):
            b = base[sname]
            if b is None:
                continue
            R: dict = {}
            R["h1_budget"] = {AP[c]: contrast_kv(b, b, "B1000", "B300", c) for c in (0, 1)}
            R["h1_budget"]["verdict"] = verdict_h1(R["h1_budget"]["AP"])
            # IoU contrasts
            R["iou"] = {}
            for t in ("0.5", "0.6", "0.8"):
                o = L(resdir, model, f"iou{t}", sname)
                R["iou"][t] = {f"B{B}": {AP[c]: contrast(o, b, f"B{B}", c) for c in (0, 1)} for B in BUD}
            # tuned IoU on tune2
            tun = {}
            for B in BUD:
                best, bv = None, -1
                for t in ("0.5", "0.6", "0.8"):
                    o = L(resdir, model, f"iou{t}", "tune2")
                    v = float(o[f"B{B}"][0, 0])
                    if v > bv:
                        best, bv = t, v
                tun[f"B{B}"] = {"iou": best, "tune2_ap": round(bv, 3),
                                "tune2_ap_iou0.7": round(float(base["tune2"][f"B{B}"][0, 0]), 3)}
                tun[f"B{B}"].update({AP[c]: R["iou"][best][f"B{B}"][AP[c]] for c in (0, 1)})
            R["iou_tuned_on_tune2"] = tun
            R["h2_verdict_B100"] = ("replicates the small gain" if tun["B100"]["AP"]["lo"] > 0 else "fails to replicate")
            R["h2_fixed06_B100_verdict"] = ("replicates the small gain" if R["iou"]["0.6"]["B100"]["AP"]["lo"] > 0 else "fails to replicate")
            # agnostic
            a = L(resdir, model, "agn0.7", sname)
            R["agnostic"] = {f"B{B}": {AP[c]: contrast(a, b, f"B{B}", c) for c in (0, 1)} for B in BUD}
            ag = R["agnostic"]["B1000"]["AP"]
            R["h3_verdict"] = "harmful" if ag["d"] <= -1.0 and ag["hi"] < 0 else "not shown harmful"
            # thresholds
            R["threshold"] = {}
            for t in (0.005, 0.01, 0.02, 0.05):
                R["threshold"][str(t)] = {}
                for B in BUD:
                    k = f"B{B}_t{t}"
                    cc = contrast_kv(b, b, k, f"B{B}", 0)
                    cc["equivalent_0.25"] = bool(-0.25 <= cc["lo"] and cc["hi"] <= 0.25)
                    R["threshold"][str(t)][f"B{B}"] = cc
            R["h4_verdict"] = {f"B{B}": R["threshold"]["0.01"][f"B{B}"]["equivalent_0.25"] for B in (100, 300)}
            if model == "owl":
                R["prompts"] = {}
                for p in ("photo", "syn"):
                    o = L(resdir, model, f"{p}_iou0.7", sname)
                    R["prompts"][p] = {f"B{B}": {AP[c]: contrast(o, b, f"B{B}", c) for c in (0, 1)} for B in (300, 1000)}
                    c3 = R["prompts"][p]["B300"]["AP"]
                    R["prompts"][p]["verdict_B300"] = ("helps" if c3["lo"] > 0 and c3["d"] >= 0.3 else "harms" if c3["hi"] < 0 and c3["d"] <= -0.3 else "null")
            # mechanism (iou0.7 + all iou fates)
            mech = {"gt_boxes_rcf": b["mech_gt_boxes"].tolist(),
                    "recall_by_rank": {AP[g + 1]: [round(float(x), 4) for x in b["mech_tp_by_budget"][:, g] / max(b["mech_gt_boxes"][g], 1)] for g in range(3)},
                    "extra_301_1000": dict(zip(("dets", "scored", "tp", "labelled_fp"), b["mech_extra"].tolist())),
                    "extra_tp_by_group_rcf": b["mech_extra_tp_by_group"].tolist(),
                    "extra_score_q10_50_90": {k: [round(float(x), 3) for x in b["mech_extra_score_q"][i]] for i, k in enumerate(("tp", "labelled_fp", "unscored"))},
                    "fate": {}}
            for t in IOUS:
                o = L(resdir, model, f"iou{t}", sname)
                mech["fate"][t] = {f"B{B}": dict(zip(("kept", "tp", "dup_fp", "other_labelled_fp", "unscored"), o["mech_fate_by_budget"][i].tolist())) for i, B in enumerate(BUD)}
            a_ = L(resdir, model, "agn0.7", sname)
            mech["fate"]["agn0.7"] = {f"B{B}": dict(zip(("kept", "tp", "dup_fp", "other_labelled_fp", "unscored"), a_["mech_fate_by_budget"][i].tolist())) for i, B in enumerate(BUD)}
            M[sname]["contrasts"] = R
            M[sname]["mechanism"] = mech
        # per-class gain vs crowding on confirm
        b = base["confirm"]
        if b is not None:
            M["crowding"] = crowding(b, ann_p, meta_p)
        S["models"][model] = M
    # reproduction gate
    yb = S["models"].get("yw", {}).get("t0", {}).get("base")
    if yb:
        S["repro_gate"] = {"AP300": yb["B300"][0], "AP1000": yb["B1000"][0], "paper_AP300": 28.96, "paper_AP1000": 32.41,
                           "pass": bool(abs(yb["B300"][0] - 28.96) <= 0.5 and abs(yb["B1000"][0] - 32.41) <= 0.5)}
    pathlib.Path(out_p).write_text(json.dumps(S, indent=1))
    print("wrote", out_p)
    if figdir:
        figures(resdir, S, figdir)


def contrast_kv(a, b, ka, kb, col):
    d_img = a[ka] - b[kb]
    d_cls = a[ka + "_cls"] - b[kb + "_cls"]
    p, lo, hi = ci(d_img, col)
    _, clo, chi = ci(d_cls, col)
    blo, bhi = bonf(d_img, col)
    nlo, nhi = normci(d_img, col)
    return {"d": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3), "cls_lo": round(clo, 3), "cls_hi": round(chi, 3),
            "bonf_lo": round(blo, 3), "bonf_hi": round(bhi, 3),
            "norm_lo": round(nlo, 3), "norm_hi": round(nhi, 3),
            "se": round(float(np.nanstd(d_img[1:, col], ddof=1)), 4)}


def rank(x):
    o = np.argsort(x)
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r


def crowding(b, ann_p, meta_p):
    ann = json.loads(pathlib.Path(ann_p).read_text())
    meta = json.loads(pathlib.Path(meta_p).read_text())
    ids = {im["id"] for im in meta["images"] if im["set"] == "confirm"}
    cats = sorted(ann["categories"], key=lambda c: c["id"])
    idx = {c["id"]: i for i, c in enumerate(cats)}
    cnt = np.zeros(len(cats))
    imgs = [set() for _ in cats]
    for a in ann["annotations"]:
        if a["image_id"] in ids:
            c = idx[a["category_id"]]
            cnt[c] += 1
            imgs[c].add(a["image_id"])
    npos = np.array([len(s) for s in imgs])
    per = np.where(npos > 0, cnt / np.maximum(npos, 1), np.nan)
    d = b["B1000_apc"] - b["B300_apc"]
    ok = ~np.isnan(d) & ~np.isnan(per)
    rho = float(np.corrcoef(rank(per[ok]), rank(d[ok]))[0, 1])
    rho_n = float(np.corrcoef(rank(npos[ok].astype(float)), rank(d[ok]))[0, 1])
    pos = d[ok]
    top = np.sort(pos)[::-1]
    k = max(1, int(round(0.1 * len(top))))
    return {"n_classes": int(ok.sum()), "spearman_gain_vs_boxes_per_image": round(rho, 3),
            "spearman_gain_vs_n_images": round(rho_n, 3),
            "share_classes_improved": round(float((pos > 1e-9).mean()), 3), "share_worse": round(float((pos < -1e-9).mean()), 3),
            "share_unchanged": round(float((np.abs(pos) <= 1e-9).mean()), 3),
            "top_decile_share_of_positive_gain": round(float(top[:k][top[:k] > 0].sum() / max(top[top > 0].sum(), 1e-12)), 3),
            "median_boxes_per_image_improved": round(float(np.nanmedian(per[ok][pos > 1e-9])), 2) if (pos > 1e-9).any() else None,
            "median_boxes_per_image_unchanged": round(float(np.nanmedian(per[ok][np.abs(pos) <= 1e-9])), 2) if (np.abs(pos) <= 1e-9).any() else None}


def figures(resdir, S, figdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fd = pathlib.Path(figdir)
    fd.mkdir(parents=True, exist_ok=True)
    ks = [10, 20, 50, 100, 200, 300, 500, 700, 1000]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for a, (model, title) in zip(ax, [m for m in (("yw", "YOLO-World S v2"), ("owl", "OWLv2 B/16")) if m[0] in S["models"]]):
        mech = S["models"][model]["confirm"]["mechanism"]["recall_by_rank"]
        for g, st in zip(("APr", "APc", "APf"), ("-", "--", ":")):
            a.plot(ks, mech[g], st, color="k", label={"APr": "rare", "APc": "common", "APf": "frequent"}[g])
        a.set_xscale("log")
        a.set_title(title, fontsize=8)
        a.set_xlabel("detections kept per image (k)", fontsize=8)
        a.tick_params(labelsize=7)
        a.axvline(300, color="0.7", lw=0.8)
    ax[0].set_ylabel("recall of GT boxes (IoU 0.5)", fontsize=8)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "recall_by_rank.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=False)
    for a, (model, title) in zip(ax, [m for m in (("yw", "YOLO-World S v2"), ("owl", "OWLv2 B/16")) if m[0] in S["models"]]):
        fate = S["models"][model]["confirm"]["mechanism"]["fate"]
        xs = list(IOUS)
        tot = np.array([fate[t]["B300"]["kept"] for t in xs], float)
        for key, st in (("tp", "-"), ("dup_fp", "--"), ("other_labelled_fp", ":")):
            a.plot(xs, [fate[t]["B300"][key] / n_img(S, model) for t in xs], st, color="k", marker="o", ms=3, label={"tp": "true positive", "dup_fp": "duplicate FP", "other_labelled_fp": "other scored FP"}[key])
        a.set_title(title, fontsize=8)
        a.set_xlabel("per-class NMS IoU (budget 300)", fontsize=8)
        a.tick_params(labelsize=7)
    ax[0].set_ylabel("detections per image", fontsize=8)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "fate_by_iou.pdf")


def n_img(S, model):
    return S["models"][model]["confirm"]["n_img"]


if __name__ == "__main__":
    main()
