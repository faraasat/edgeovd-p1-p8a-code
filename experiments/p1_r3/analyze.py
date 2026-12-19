"""Analysis for docs/research/meta/readiness/p1-round2-prereg.md. usage: python analyze.py OUTDIR_YW OUTDIR_OWL SUMMARY.json"""
import glob, json, sys
import numpy as np
from scipy import stats as st
from scipy.special import ndtri

EST = ["minmax", "mer", "ema", "p999", "mse", "kl"]
ESTS = list(EST)
rng = np.random.default_rng(0)


def load(d):
    runs = {}
    for f in glob.glob(f"{d}/*_n*_s*.json"):
        j = json.load(open(f)); runs[(j["size"], j["seed"])] = j
    fp = json.load(open(f"{d}/fp32.json"))
    return runs, fp


def boot_ci(x, B=10000):
    x = np.asarray(x); m = rng.integers(0, len(x), (B, len(x))); b = x[m].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cell(runs, size, e, key="AP"):
    return np.array([runs[(size, s)]["ap"][e][key] for s in range(10) if (size, s) in runs])


def paired(runs, size, a, b):
    xa, xb = cell(runs, size, a), cell(runs, size, b); d = xa - xb
    m, lo, hi = boot_ci(d)
    return {"mean": m, "lo": lo, "hi": hi, "improved": int((d > 0).sum()), "n": len(d)}


def order_stat(runs):
    """Section C: fit per-image maxima of the n=8 draws, predict global max at n=32,128, compare with observed draws."""
    names = list(runs[(8, 0)]["ranges"])
    out = {"lognormal": {}, "gumbel": {}}; rows = []
    for nm in names:
        pm = np.concatenate([np.array(runs[(8, s)]["ranges"][nm]["pmax"]) for s in range(10) if (8, s) in runs])
        if (pm <= 0).any() or len(pm) < 20: continue
        lg = np.log(pm); mu, sg = lg.mean(), lg.std(ddof=1)
        beta = pm.std(ddof=1) * np.sqrt(6) / np.pi; loc = pm.mean() - 0.5772 * beta
        for n in (32, 128):
            obs = np.array([runs[(n, s)]["ranges"][nm]["gmax"] for s in range(10) if (n, s) in runs])
            if len(obs) < 5: continue
            U = rng.random(4000) ** (1.0 / n)
            ln = np.exp(mu + sg * ndtri(np.clip(U, 1e-12, 1 - 1e-12))); gb = loc - beta * np.log(-np.log(np.clip(U, 1e-12, 1 - 1e-12)))
            rows.append({"name": nm, "n": n, "obs_mean": obs.mean(), "obs_sd": obs.std(ddof=1), "ln_mean": ln.mean(), "ln_sd": ln.std(), "gb_mean": gb.mean(), "gb_sd": gb.std(),
                         "mer_obs": float(np.mean([runs[(n, s)]["ranges"][nm]["pmax_mean"] for s in range(10) if (n, s) in runs])), "mer_sd_pred": float(pm.std(ddof=1) / np.sqrt(n))})
    res = {}
    for n in (32, 128):
        R = [r for r in rows if r["n"] == n]
        for f in ("ln", "gb"):
            err = np.array([abs(r[f + "_mean"] - r["obs_mean"]) / abs(r["obs_mean"]) for r in R])
            rho = st.spearmanr([r[f + "_sd"] for r in R], [r["obs_sd"] for r in R]).statistic
            res[f"{f}_n{n}"] = {"median_abs_rel_err_mean": float(np.median(err)), "spearman_sd": float(rho), "n_tensors": len(R)}
        sdr = [r["obs_sd"] / r["obs_mean"] for r in R]; msd = [r["mer_sd_pred"] / r["mer_obs"] for r in R]
        res[f"mer_vs_max_relative_sd_n{n}"] = {"median_obs_rel_sd_of_global_max": float(np.median(sdr)), "median_pred_rel_sd_of_mer_range": float(np.median(msd))}
    return res


def detector(d, label, tflite=None):
    global ESTS
    runs, fp = load(d); ESTS = [e for e in EST if e in next(iter(runs.values()))["ap"]]; S = {"fp32": fp, "n_runs": len(runs), "cells": {}, "contrasts": {}, "hyp": {}}
    sizes = sorted({k[0] for k in runs})
    for n in sizes:
        S["cells"][n] = {e: {"mean": float(cell(runs, n, e).mean()), "sd": float(cell(runs, n, e).std(ddof=1)), "worst": float(cell(runs, n, e).min()), "n": len(cell(runs, n, e))} for e in ESTS}
        S["contrasts"][n] = {f"{a}-{b}": paired(runs, n, a, b) for a, b in [("mer", "minmax"), ("ema", "minmax"), ("p999", "minmax"), ("mse", "minmax"), ("kl", "minmax"), ("mer", "mse"), ("mer", "kl"), ("mer", "ema"), ("mer", "p999")] if a in ESTS and b in ESTS}
    if 8 in sizes and 128 in sizes:
        sd_ = sorted({k[1] for k in runs if k[0] == 8} & {k[1] for k in runs if k[0] == 128})
        d8 = np.array([runs[(8, k)]["ap"]["minmax"]["AP"] for k in sd_]); d128 = np.array([runs[(128, k)]["ap"]["minmax"]["AP"] for k in sd_]); diff = d8 - d128
        m, lo, hi = boot_ci(diff)
        sd8, sd128 = d8.std(ddof=1), d128.std(ddof=1)
        S["hyp"]["H1"] = {"minmax_8_minus_128": [m, lo, hi], "sd8": float(sd8), "sd128": float(sd128), "holds": bool(sd128 > sd8 and m >= 0.5 and lo > 0)}
        c = S["contrasts"][128]["mer-minmax"]; S["hyp"]["H2"] = {**c, "holds": bool(c["lo"] > 0 and c["improved"] >= 7)}
        sm = cell(runs, 128, "mer").std(ddof=1)
        S["hyp"]["H4"] = {"sd_mer": float(sm), "sd_minmax": float(sd128), "holds": (bool(sm <= 0.5 * sd128) if sd128 >= 0.5 else None)}
        h3 = {}
        for n in sizes:
            best = max(("mse", "kl"), key=lambda e: cell(runs, n, e).mean()); c = paired(runs, n, "mer", best)
            beaten = [e for e in ("mse", "kl") if paired(runs, n, e, "mer")["lo"] > 0]
            h3[n] = {"best_other": best, "mer_minus_best": c, "competitive": bool(c["lo"] >= -0.3), "beaten_by": beaten}
        S["hyp"]["H3"] = h3
    if tflite:
        ks = [k for k in sorted(tflite) if tflite[k] is not None and (128, k) in runs]
        a = [tflite[k] for k in ks]; b = [runs[(128, k)]["ap"]["minmax"]["AP"] for k in ks]
        S["hyp"]["S0"] = {"seeds": ks, "spearman_sim_vs_tflite_minmax_n128": float(st.spearmanr(a, b).statistic), "tflite_ref": a, "sim": b, "fp32_sim": fp["AP"], "fp32_ok_within_1.5_of_30.15": bool(abs(fp["AP"] - 30.15) <= 1.5)}
    if all((s, k) in runs for s in (8, 128) for k in range(10)) and all((32, k) in runs for k in range(5)): S["order_stat"] = order_stat(runs)
    S["rel_l2"] = {str(k): v["rel_l2_first20"] for k, v in runs.items() if (k[1] == 0)}
    return S


if __name__ == "__main__":
    tfl = None
    try:
        r = json.load(open("results/ovd_int8_v6_calsize_runs.json")); v = r["v6b_new_runs_first1000"]
        cv = json.load(open("results/ovd_int8_v6_calvar_summary.json"))
        tfl = {}
        for s in range(10):
            k = f"lvis_n128_s{s}"
            tfl[s] = 100 * v[k]["AP"] if k in v else None
        print("TFLite REF n=128 per-draw values available for seeds", [s for s in tfl if tfl[s] is not None])
    except Exception as e: print("tflite", e)
    out = {}
    for d, lab in ((sys.argv[1], "yw"), (sys.argv[2], "owl")):
        try: out[lab] = detector(d, lab, tfl if lab == "yw" else None)
        except Exception as e: print(lab, "failed", repr(e))
    json.dump(out, open(sys.argv[3], "w"), indent=1, default=float)
    print(json.dumps({k: {"cells": v["cells"], "hyp": v["hyp"]} for k, v in out.items()}, indent=1, default=float)[:6000])
