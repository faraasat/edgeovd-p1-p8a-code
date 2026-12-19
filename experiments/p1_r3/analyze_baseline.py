"""Analysis for docs/research/meta/readiness/p1-baseline-prereg.md.
usage: python analyze_baseline.py NEW_YW NEW_OWL OLD_YW OLD_OWL SUMMARY.json
NEW_* hold the baseline-round draws (ap: minmax(yw only), p9999, ada_minmax, ada_mer); OLD_* hold round 2 (same draws, minmax, mer, ema, p999, mse, kl)."""
import glob, json, sys, math
import numpy as np

OLD6 = ["minmax", "mer", "ema", "p999", "mse", "kl"]


def load(d):
    r = {}
    for f in glob.glob(f"{d}/*_n*_s*.json"):
        j = json.load(open(f)); r[(j["size"], j["seed"])] = j
    return r


def ms(x): x = np.asarray(x, float); return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "worst": float(x.min()), "n": len(x)}


def rule(d, nd, pos_need):
    d = np.asarray(d); m = d.mean(); pos = int((d > 0).sum()); neg = int((d < 0).sum())
    if m >= 0.3 and pos >= pos_need: return "helps"
    if m <= -0.3 and neg >= pos_need: return "hurts"
    return "no effect"


def beat(d):
    d = np.asarray(d); m = d.mean()
    if m >= 0.3 and (d > 0).all(): return "beats"
    if m <= -0.3 and (d < 0).all(): return "beaten"
    return "comparable"


def pair(a, b): d = np.asarray(a) - np.asarray(b); return {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max()), "improved": int((d > 0).sum()), "n": len(d)}


def run(new, old, fp, model):
    out = {"fp32": json.load(open(fp)), "cells": {}, "contrasts": {}, "rules": {}, "flips": {}, "failures": [], "control": None, "seeds": {}}
    ctrl = []
    for n in (8, 128):
        seeds = sorted(s for (z, s) in new if z == n and (z, s) in old); 
        if not seeds: continue
        out["seeds"][str(n)] = seeds
        g = lambda R, s, e: R[(n, s)]["ap"][e]["AP"]
        cells = {}
        for e in OLD6 + (["p9999"] if True else []):
            pass
        for e in OLD6: 
            if e in old[(n, seeds[0])]["ap"]: cells[e] = ms([g(old, s, e) for s in seeds])
        for e in ("p9999", "ada_minmax", "ada_mer"): cells[e] = ms([g(new, s, e) for s in seeds])
        if "minmax" in new[(n, seeds[0])]["ap"]:
            cells["minmax_rerun"] = ms([g(new, s, "minmax") for s in seeds])
            ctrl += [abs(g(new, s, "minmax") - g(old, s, "minmax")) for s in seeds]
        out["cells"][str(n)] = cells
        mer = [g(old, s, "mer") for s in seeds]; mm = [g(old, s, "minmax") for s in seeds]
        p = [g(new, s, "p9999") for s in seeds]; am = [g(new, s, "ada_minmax") for s in seeds]; ar = [g(new, s, "ada_mer") for s in seeds]
        need = math.ceil(0.8 * len(seeds))
        best = max(OLD6, key=lambda e: cells[e]["mean"] if e in cells else -1)
        c = {"p9999-mer": pair(p, mer), "p9999-best6": pair(p, [g(old, s, best) for s in seeds]), "best6": best,
             "ada_minmax-minmax": pair(am, mm), "ada_mer-mer": pair(ar, mer), "ada_mer-ada_minmax": pair(ar, am), "mer-minmax": pair(mer, mm),
             "ada_mer-minmax": pair(ar, mm), "p9999-minmax": pair(p, mm)}
        out["contrasts"][str(n)] = c
        stronger = [k for k, v in (("p9999", p), ("ada_minmax", am), ("ada_mer", ar)) if np.mean(np.array(v) - np.array(mer)) >= 0.3 and (np.array(v) > np.array(mer)).all()]
        out["rules"][str(n)] = {"B1_vs_mer": beat(np.array(p) - np.array(mer)), "B1_vs_best6": beat(np.array(p) - np.array([g(old, s, best) for s in seeds])),
                                "B2": rule(np.array(am) - np.array(mm), len(seeds), need), "B3": rule(np.array(ar) - np.array(mer), len(seeds), need),
                                "B4_gain_ada": c["ada_mer-ada_minmax"]["mean"], "B4_gain_r2": c["mer-minmax"]["mean"], "B5_stronger": stronger, "need": need}
        for lab, a_, b_ in (("ada_minmax", am, mm), ("ada_mer", ar, mer)):
            for s, x, y in zip(seeds, a_, b_):
                if x < 0.9 * y: out["failures"].append(f"{lab} n={n} seed={s}: {x:.2f} < 90% of {y:.2f}")
        out["flips"][str(n)] = float(np.mean([new[(n, s)]["ada_flip_frac"] for s in seeds]))
    if ctrl: out["control"] = {"max_abs_diff": float(max(ctrl)), "n": len(ctrl), "ok": bool(max(ctrl) <= 0.15)}
    return out


if __name__ == "__main__":
    ny, no, oy, oo, outf = sys.argv[1:6]
    S = {"yw": run(load(ny), load(oy), f"{ny}/fp32.json", "yw"), "owl": run(load(no), load(oo), f"{no}/fp32.json", "owl")}
    json.dump(S, open(outf, "w"), indent=1); print(json.dumps({k: {"rules": v["rules"], "control": v["control"], "failures": v["failures"], "seeds": v["seeds"]} for k, v in S.items()}, indent=1))
