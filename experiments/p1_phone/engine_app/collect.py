"""collect.py PHONES_DIR OUT_JSON   Joins the run summaries (all phones) with the AP scores (one device; raw outputs elsewhere are compared by checksum)."""
import collections, glob, json, statistics as st, sys
R, out = sys.argv[1:]; O = {"devices": {}, "identical_outputs": {}, "score": {}}; d = collections.defaultdict(lambda: collections.defaultdict(dict)); ops = collections.defaultdict(dict)
for f in sorted(glob.glob(R + "/*/*/summary.json")):
    p, e = f.split("/")[-3:-1]; s = json.load(open(f)); ops[e][p] = json.dumps(s["one_op"], sort_keys=True); m = collections.defaultdict(list); bad = sorted(n for n, v in s["one_op"].items() if isinstance(v["xnnpack"], str) or v["xnnpack"][0] > 2)
    for r in s["rows"]:
        d[e][r["run"], r["image"]][p] = r["sha"]; m[r["run"]].append(r["ms"])
    x = O["devices"].setdefault(p, {k: s.get(k) for k in ("device", "soc", "hardware", "sdk")}); x[e] = {"fatal": s.get("fatal"), "one_op_wrong_xnnpack": len(bad), "all_with_nonzero_zero_point": all("_zb102_" in n for n in bad), "one_op_wrong_builtin": sum(isinstance(v["builtin"], str) or v["builtin"][0] > 2 for v in s["one_op"].values()), "median_ms": {k: st.median(v) for k, v in m.items()}, "app_seconds": round(s["total_s"], 1)}
for e, g in d.items(): O["identical_outputs"][e] = {"devices": len(ops[e]), "image_runs": len(g), "identical_on_all": sum(len(set(v.values())) == 1 and len(v) == len(ops[e]) for v in g.values()), "one_op_identical": len(set(ops[e].values())) == 1}
for f in sorted(glob.glob(R + "/*/*/score.json")): O["score"]["/".join(f.split("/")[-3:-1])] = json.load(open(f))["runs"]
json.dump(O, open(out, "w"), indent=1)
for p, x in O["devices"].items(): print(p, x["device"], x["soc"], {e: (v["one_op_wrong_xnnpack"], v["median_ms"].get("lvis_n8_s4_minmax_XNN"), v["median_ms"].get("lvis_n128_s4_mer_XNN")) for e, v in x.items() if isinstance(v, dict)})
print(O["identical_outputs"])
for k, r in O["score"].items():
    for n, v in r.items(): print(k, n, v)
