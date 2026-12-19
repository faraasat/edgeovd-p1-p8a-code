"""Summaries for the P1 evidence round (docs/research/meta/readiness/p1-experiments-prereg.md), experiments A, B, C.
usage: python3 analyze_x.py [A|B|C ...]  -> merges into results/p1_x/summary.json. Inputs under ~/research-store/edgeovd/ (p1x_out, p1r3/yw_main).
Thresholds are those of the pre-registration and are not changed here."""
import json, sys, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; S = pathlib.Path.home() / "research-store/edgeovd"
OUT = ROOT / "results/p1_x/summary.json"
R = json.load(open(OUT)) if OUT.exists() else {}
ld = lambda p: json.load(open(p))
STORED = S / "p1r3/yw_main"; FP32 = ld(STORED / "fp32.json")["AP"]

def A():
    cells = []
    for n, s in ((8, 0), (8, 1), (8, 2), (128, 7)):
        a, b = (ld(S / f"p1x_out/{t}/yw_n{n}_s{s}.json") for t in ("A1", "A2")); o = ld(STORED / f"yw_n{n}_s{s}.json")
        for e in ("minmax", "mer"):
            same_rng = all(a["ranges"][k][f] == b["ranges"][k][f] for k in a["ranges"] for f in a["ranges"][k]) and a["ranges"] == b["ranges"]
            idx = ("minmax", "mer").index(e)   # rows 0 and 1 of the per-estimator range list
            rng_stored = all(a["ranges"][k]["rng"][idx] == o["ranges"][k]["rng"][idx] for k in a["ranges"])
            cells.append({"n": n, "seed": s, "est": e, "sha_equal": a["dets_sha1"][e] == b["dets_sha1"][e], "ranges_equal_AB": same_rng, "ranges_equal_stored": rng_stored,
                          "ap_A1": a["ap"][e]["AP"], "ap_A2": b["ap"][e]["AP"], "ap_stored": o["ap"][e]["AP"], "gpu_A1": a["gpu"], "gpu_A2": b["gpu"], "torch_A1": a["torch"], "torch_A2": b["torch"]})
    R["A"] = {"cells": cells, "n_cells": len(cells), "A1_met": all(c["sha_equal"] and c["ranges_equal_AB"] for c in cells),
              "max_abs_AP_A1_A2": max(abs(c["ap_A1"] - c["ap_A2"]) for c in cells), "max_abs_AP_vs_stored": max(max(abs(c["ap_A1"] - c["ap_stored"]), abs(c["ap_A2"] - c["ap_stored"])) for c in cells),
              "ranges_equal_stored_all": all(c["ranges_equal_stored"] for c in cells), "same_gpu_uuid": len({c["gpu_A1"] for c in cells} | {c["gpu_A2"] for c in cells}) == 1,
              "gpu": cells[0]["gpu_A1"].split(" ")[0:3], "torch": cells[0]["torch_A1"]}
    R["A"]["A2_met"] = R["A"]["max_abs_AP_A1_A2"] <= 0.05; R["A"]["A3_met"] = R["A"]["max_abs_AP_vs_stored"] <= 0.15

def B():
    ap = {"minmax": [], "mer": []}
    for s in range(20):
        d = ld((STORED if s < 10 else S / f"p1x_out/{'B1' if s < 15 else 'B2'}") / f"yw_n8_s{s}.json")
        for e in ap: ap[e].append(d["ap"][e]["AP"])
    ap = {e: np.array(v) for e, v in ap.items()}; rg = np.random.default_rng(0)
    def ci(x):
        bs = np.array([x[rg.integers(0, len(x), len(x))].mean() for _ in range(10000)]); return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    st = lambda x: {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max()), "worst_seed": int(x.argmin())}
    d = ap["mer"] - ap["minmax"]; dn = d[10:]
    R["B"] = {"fp32": FP32, "minmax": st(ap["minmax"]), "mer": st(ap["mer"]), "diff_mean": float(d.mean()), "diff_ci": ci(d), "improved": int((d > 0).sum()),
              "diff_new_mean": float(dn.mean()), "diff_new_ci": ci(dn), "improved_new": int((dn > 0).sum()), "sd_ratio": float(ap["minmax"].std(ddof=1) / ap["mer"].std(ddof=1)),
              "old10_diff_mean": float(d[:10].mean()), "minmax_ap": ap["minmax"].tolist(), "mer_ap": ap["mer"].tolist()}
    b = R["B"]; b["B1_met"] = b["diff_ci"][0] <= 0 <= b["diff_ci"][1]; b["B2_met"] = b["minmax"]["min"] > FP32 - 1.0; b["B3_met"] = b["minmax"]["sd"] < 0.5

def C():
    from scipy.stats import spearmanr
    m = ld(S / "p1x_out/C/mech.json"); import re
    tf = ld(ROOT / "results/ovd_int8_v6_calsize_runs.json")
    rows = []
    for k, v in m.items():
        mt = re.match(r"n(\d+)_s(\d+)_(\w+)", k); rows.append((int(mt[1]), int(mt[2]), mt[3], v))
    out = {}
    for n in (8, 128):
        for e in ("minmax", "mer"):
            sel = [r for r in rows if r[0] == n and r[2] == e]
            if not sel: continue
            apv = []
            for _, s, _, v in sel:
                apv.append(ld(STORED / f"yw_n{n}_s{s}.json")["ap"][e]["AP"] if s < 10 else ld(S / f"p1x_out/{'B1' if s < 15 else 'B2'}/yw_n{n}_s{s}.json")["ap"][e]["AP"])
            ent = {"n_draws": len(sel), "ap": apv}
            for key in ("mean_clip", "mean_log10_nsr", "max_nsr", "mean_log2_relw"):
                x = [r[3][key] for r in sel]; rho = spearmanr(x, apv).statistic
                ent[key] = {"values": x, "rho_sim_ap": float(rho), "rank_s7": int(sorted(x, reverse=True).index(x[[r[1] for r in sel].index(7)]) + 1) if n == 128 else None,
                            "rank_s9": int(sorted(x, reverse=True).index(x[[r[1] for r in sel].index(9)]) + 1) if n == 128 else None}
            if n == 128 and e == "minmax":
                tfl = {s: tf["v6b_new_runs_first1000"][f"lvis_n128_s{s}"]["AP"] * 100 for s in range(10) if f"lvis_n128_s{s}" in tf["v6b_new_runs_first1000"]}
                seeds = [r[1] for r in sel]; ent["tflite_seeds"] = sorted(tfl)
                for key in ("mean_clip", "mean_log10_nsr", "max_nsr", "mean_log2_relw"):
                    ent[key]["rho_tflite"] = float(spearmanr([ent[key]["values"][seeds.index(s)] for s in sorted(tfl)], [tfl[s] for s in sorted(tfl)]).statistic)
            out[f"n{n}_{e}"] = ent
    R["C"] = out

if __name__ == "__main__":
    for k in (sys.argv[1:] or ["A"]): globals()[k]()
    OUT.parent.mkdir(exist_ok=True); json.dump(R, open(OUT, "w"), indent=1); print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("cells", "minmax_ap", "mer_ap")} if isinstance(v, dict) else v for k, v in R.items()}, indent=1)[:3500])
