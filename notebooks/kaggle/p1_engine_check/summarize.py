"""summarize.py STORE_DIR OUT_JSON   Summary of the Kaggle engine check. Drops rows whose raw outputs equal the previous run of another file (stale files)."""
import collections, glob, gzip, json, pathlib, sys
S = pathlib.Path(sys.argv[1]); F = ["lvis_n8_s4_minmax", "lvis_n128_s4_mer", "lvis_n128_s7_minmax", "lvis_n128_s4_p9999"]
rep = lambda p: json.loads(next((S / p / "out").glob("*report.json")).read_text())
def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)
def boxes(f, keep=None):
    g = collections.defaultdict(list)
    for i, c, b, s in json.load(gzip.open(f)):
        if s >= 0.25 and (keep is None or i in keep): g[i, c].append((s, b))
    return g
def changed(a, b):
    """Boxes of a and of b without a same-class partner at IoU 0.95 (one-to-one, best score first)."""
    na, nb = sum(map(len, a.values())), sum(map(len, b.values())); m = 0
    for k in a:
        left = [x[1] for x in b.get(k, [])]
        for _, p in sorted(a[k], reverse=True):
            j = max(range(len(left)), key=lambda q: iou(p, left[q]), default=None)
            if j is not None and iou(p, left[j]) >= 0.95: left.pop(j); m += 1
    return {"boxes_a": na, "boxes_b": nb, "unmatched_a": na - m, "unmatched_b": nb - m}
r = rep("engine_versions"); out = {"cpu": r["cpu"], "flags": r["flags"], "float_AP": r["float"]["AP"], "versions": {}, "paths": {}, "cloud_vs_kaggle": {}}; prev = (None, None)
src = [r] + ([rep("engine_recheck")] if (S / "engine_recheck/out").exists() else [])
for n, q in enumerate(src):
    prev = (None, None)
    for k, v in q.items():
        if not k.startswith("v|"): continue
        _, ver, f, kern = k.split("|"); sha = v.get("raw_sha")
        row = {"error": v["error"][-400:]} if "error" in v else {"invalid": "stale output of previous run"} if sha == prev[0] and f != prev[1] else {"AP": v["AP"], "raw_sha": sha}
        if sha: prev = (sha, prev[1] if "invalid" in row else f)
        key = f"{f}|{kern}"; d = out["versions"].setdefault(ver, {})
        if n and key in d and "AP" in d[key]: row["same_as_first_run"] = d[key].get("raw_sha") == row.get("raw_sha")
        if n: row["cpu"] = q["cpu"]
        d[key] = row
for ver, d in out["versions"].items():
    for f in F:
        x, o = d.get(f"{f}|XNN", {}), d.get(f"{f}|OPT") or out["versions"]["2.3.0"].get(f"{f}|OPT") or {"AP": rep("engine_trigger")[f"path|{f}|auto"]["AP"]}
        if "AP" in x: x["collapse"] = x["AP"] < 0.5 * o["AP"]
t = rep("engine_trigger"); out["paths"] = {k[5:]: v for k, v in t.items() if k.startswith("path|")}
mb = json.loads((S / "engine_versions/out/minimal_bmm.json").read_text())
out["one_op_wrong_xnnpack_of_48"] = {v: sum(c["xnnpack"][0] > 2 for c in d.values() if isinstance(c, dict) and "xnnpack" in c) if isinstance(d, dict) else str(d)[:200] for v, d in mb.items()}
ids = {x[0] for x in json.load(gzip.open(S / "engine_versions/out/dets_float.json.gz"))}
for f in F:
    a = glob.glob(str(S / f"full/S*/dets_{f}_first_OPT.json.gz"))[0]; b = S / f"engine_trigger/out/dets_{f}_2.1.2_OPT_auto.json.gz"
    out["cloud_vs_kaggle"][f] = changed(boxes(a, ids), boxes(b, ids))
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("one_op_wrong_xnnpack_of_48", "cloud_vs_kaggle")}, indent=0))
for v, d in out["versions"].items(): print(v, {k: (x.get("AP"), x.get("collapse")) if "AP" in x else x for k, x in d.items() if k.endswith("XNN")})
