"""label_free.py DIR OUT.json : docs/phases/p1-label-free-phone-check.md, on saved phone boxes"""
import json, math, sys, pathlib, collections
import numpy as np
D = pathlib.Path(sys.argv[1]); PAIRS = [("yw_fp32_fp16math", "yw_fp32_plain", 0), ("yw_fp32_gpu", "yw_fp32_plain", 0), ("yw_dyn_fp16math", "yw_dyn_plain", 1), ("rf_dyn_gpu", "rf_dyn_plain", 0), ("rf_dyn_fp16math", "rf_dyn_plain", 1), ("rf_fp32_fp16math", "rf_dyn_plain", 1), ("rf_fp32_gpu", "rf_dyn_plain", 1)]
def load(a):
    r = {}
    for l in open(D / f"{a}.jsonl"): x = json.loads(l); r[x["id"]] = [(d["score"], d["category_id"], d["bbox"]) for d in x.get("dets") or [] if all(isinstance(v, (int, float)) and math.isfinite(v) for v in [d["score"], *d["bbox"]]) and d["bbox"][2] > 0 and d["bbox"][3] > 0]
    return r
def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / (a[2] * a[3] + b[2] * b[3] - w * h)
def match(x, y, cut):
    x, y = sorted((d for d in x if d[0] >= cut), reverse=True), [d for d in y if d[0] >= cut]; free = set(range(len(y))); m = 0
    for s, c, b in x:
        o = max(((iou(b, y[j][2]), j) for j in free if y[j][1] == c), default=(0, 0))
        if o[0] >= .5: free.discard(o[1]); m += 1
    return m, len(x), len(y)
R = {a: load(a) for a in {q for p in PAIRS for q in p[:2]}}; ids = sorted(set.intersection(*(set(r) for r in R.values())))[:100]; assert len(ids) == 100, len(ids)
dis = lambda c: 100 * (1 - 2 * c[0] / max(1, c[1] + c[2])) if c[1] + c[2] else 0.0
out = {"images": len(ids), "pairs": {}}; T = {}
for cut in (.25, .1, .5):
    for a, b, bad in PAIRS:
        t = np.array([match(R[a][i], R[b][i], cut) for i in ids]); T[cut, a] = t; out["pairs"].setdefault(a, {"reference": b, "broken": bool(bad)})[f"disagreement_{cut}"] = round(dis(t.sum(0)), 2)
rng = np.random.default_rng(0)
for n in (5, 10, 20, 50):
    c = collections.Counter()
    for _ in range(1000):
        s = rng.choice(100, n, replace=False); al = {a: dis(T[.25, a][s].sum(0)) > 10 for a, _, _ in PAIRS}
        x, y = all(al[a] for a, _, b in PAIRS if b), not any(al[a] for a, _, b in PAIRS if not b); c["caught"] += x; c["passed"] += y; c["all"] += x and y
    out[f"draws_{n}"] = {k: v / 10 for k, v in c.items()}
v = out["pairs"]; out["rule_100"] = all((v[a]["disagreement_0.25"] > 10) == bool(b) for a, _, b in PAIRS); out["rule_20"] = out["draws_20"]["all"] >= 95
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
