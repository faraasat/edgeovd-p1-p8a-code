"""Add norm_lo/norm_hi (normal-approximation 95% interval centred on the point, z=1.96) to every contrast in
results/p8a/summary.json that has a Bonferroni interval. The bootstrap SE is recovered exactly from the stored
Bonferroni half-width (z=2.73), so no replicate is re-read. Stored values are rounded to 3 decimals, so the
derived bounds carry up to ~0.0002 of rounding; analyze.py now writes the same fields from the full replicates.
Idempotent.  python3 scripts/p8a_add_norm_ci.py"""
import json, pathlib
P = pathlib.Path(__file__).resolve().parents[1] / "results/p8a/summary.json"
S = json.loads(P.read_text())
n = 0
def walk(o):
    global n
    if isinstance(o, dict):
        if "bonf_lo" in o and "bonf_hi" in o and "d" in o:
            se = (o["bonf_hi"] - o["bonf_lo"]) / (2 * 2.73)
            o["se"] = round(se, 4)
            o["norm_lo"] = round(o["d"] - 1.96 * se, 3)
            o["norm_hi"] = round(o["d"] + 1.96 * se, 3)
            n += 1
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(S)
P.write_text(json.dumps(S, indent=1))
print("added norm CI to", n, "contrasts")
