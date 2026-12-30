"""Boxes shown to a user at a fixed cut-off, INT8 against float, by calibration rule. Usage: box_counts.py DIR_FULL FRESH_SUMMARY OUT"""
import collections, glob, gzip, json, os, statistics as st, sys
full, fresh, out = sys.argv[1:4]; B = {b["build"]: b for b in json.load(open(fresh))["builds"]}; G = collections.defaultdict(list); ref = {}
for p in sorted(glob.glob(full + "/S*/dets_*_first_OPT.json.gz")):
    n = os.path.basename(p)[5:-len("_first_OPT.json.gz")]; f = os.path.dirname(p) + "/dets_float.json.gz"
    if f not in ref: ref[f] = [d[3] for d in json.load(gzip.open(f))]
    s = [d[3] for d in json.load(gzip.open(p))]; a = n.split("_"); b = B[n]
    G[a[1] + "_" + a[3]].append({"build": n, **{f"ratio{c}": round(sum(x >= c for x in s) / sum(x >= c for x in ref[f]), 3) for c in (0.1, 0.25, 0.4, 0.5)}, "prec": round(b["prec_ref"] - b["prec_loss"], 2), "prec_float": round(b["prec_ref"], 2), "AP_loss": round(b["AP_loss"], 2),
        "rec": round(100 * b["tpd"] / b["g"], 2), "rec_float": round(b["rec_ref"], 2)})
r = {"float_boxes_per_image_0.25": [round(sum(x >= .25 for x in v) / 1000, 2) for v in ref.values()], "groups": {}}
for g, v in G.items(): r["groups"][g] = {k: {"median": round(st.median(x[k] for x in v), 3), "min": min(x[k] for x in v), "max": max(x[k] for x in v)} for k in ("ratio0.1", "ratio0.25", "ratio0.4", "ratio0.5", "prec", "rec", "AP_loss")}
r["builds"] = {g: v for g, v in G.items()}; json.dump(r, open(out, "w"), indent=1)
print(r["float_boxes_per_image_0.25"]); [print(g, json.dumps(x)) for g, x in r["groups"].items()]; [print(x) for x in G["n128_minmax"]]
