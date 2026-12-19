"""Text of the second-phone paragraph and table (Section 'sec:phone2') in main.tex, built from results/p1_phone/*.json
(docs/research/meta/readiness/p1-phone-samsung-a07-2026-12-19.md). trace_check.py checks that every paragraph and table row appears exactly once.
BASE holds the 100-image x86 baselines (docs/research/meta/readiness/p1-phone-samsung-a07-2026-12-19.md, 'Full-100 x86 baseline')."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def load(f): return {r["label"]: r for r in json.load(open(ROOT / "results/p1_phone" / f))["rows"]}
P30, P20, X = load("phone_summary.json"), load("phone_sub20.json"), load("x86_subset_summary.json")
P36, X36, P26, X26 = load("phone_summary_a36.json"), load("x86_subset_a36.json"), load("phone_summary_a26.json"), load("x86_subset_a26.json")
BC = json.load(open(ROOT / "results/p1_phone/bytecmp_a36_a26.json"))
BASE = {"minmax_s0_good": 34.99, "minmax_s7_bad": 30.99, "minmax_s9_bad": 31.40, "mer_s7": 36.96}
G, B7, B9, M = "minmax_s0_good", "minmax_s7_bad", "minmax_s9_bad", "mer_s7"
def a(x): return f"{x:.2f}"
def m(x): return f"${x:.1f}$" if round(x, 1) >= 0 else f"$-{abs(x):.1f}$"
def p20(k): return P20[k]["AP"]
def diffs():
    d = [P30[B7]["AP"] - X[B7]["AP"]] + [P20[k]["AP"] - X[k]["AP"] for k in (G, B9, M)]
    return [abs(v) for v in d]
def diffs_all():
    return diffs() + [abs(P36[k]["AP"] - X36[k]["AP"]) for k in P36] + [abs(P26[k]["AP"] - X26[k]["AP"]) for k in P26]
def lat(P): return [P[k]["latency_ms_mean"] for k in P]

def checks():
    assert all(P20[k]["n_ok"] == 20 for k in P20) and P30[B7]["n_ok"] == 30 and X[B7]["n_ok"] == 30
    assert all(X[k]["n_ok"] == 20 for k in (G, B9, M))
    assert 0.3 <= min(diffs()) and max(diffs()) <= 0.8
    # direction of the bad-draw gap and of the MER gain reproduces on the phone
    assert p20(B7) < p20(G) and p20(B9) < p20(G) and p20(M) > p20(B7)
    assert BASE[B7] < BASE[G] and BASE[B9] < BASE[G] and BASE[M] > BASE[B7]
    l = lat(P30)
    assert 925 <= min(l) and max(l) < 1000
    # A36 and A26: 10 images, same AP on both phones, same x86 reference, raw outputs byte-identical to the A07 files
    assert all(P36[k]["n_ok"] == 10 and P26[k]["n_ok"] == 10 and X36[k]["n_ok"] == 10 and X26[k]["n_ok"] == 10 for k in P36)
    assert all(P36[k]["AP"] == P26[k]["AP"] and X36[k]["AP"] == X26[k]["AP"] for k in P36)
    assert P36[B7]["AP"] < P36[G] ["AP"] and P36[B9]["AP"] < P36[G]["AP"] and P36[M]["AP"] > P36[B7]["AP"]
    assert 0.1 <= min(diffs_all()) and max(diffs_all()) < 1.2
    assert all(v["compared"] == 40 and v["differ"] == 0 for k, v in BC.items() if k != "note")
    assert 500 <= min(lat(P36)) and max(lat(P36)) < 1000 and 1300 <= min(lat(P26)) and max(lat(P26)) < 1500

def SENTS():
    checks(); lat_a07 = [P30[k]["latency_ms_mean"] for k in P30]; d = diffs(); da = diffs_all(); l36, l26 = lat(P36), lat(P26)
    P = []
    P.append("We repeated the bad-draw comparison on a second phone, a Samsung Galaxy A07 (SM-A075F, MediaTek MT6789), reached through a remote test lab. "
             f"The official TFLite benchmark app ran the static-INT8 YOLO-World S graphs with XNNPACK and 4 threads, one inference per launch, "
             f"on the first 20 images of the 100-image LVIS subset (30 for the bad draw 7, which scores {a(p20(B7))} on its first 20), and AP was computed from the raw outputs. "
             f"Draws 0, 7 and 9 are the min/max calibration draws of Section~\\ref{{sec:cal}} (7 and 9 are bad ones); MER is the mean-of-extremes build on draw 7.")
    P.append(f"On identical images the phone and the x86 reference differ by {min(d):.1f} to {max(d):.1f} AP (Table~\\ref{{tab:phone2}}). "
             f"On the common 20 images the two bad draws score {a(p20(G) - p20(B7))} (draw 7) and {a(p20(G) - p20(B9))} (draw 9) AP below the good draw, "
             f"against {a(BASE[G] - BASE[B7])} and {a(BASE[G] - BASE[B9])} on the 100 images, and MER gains {a(p20(M) - p20(B7))} AP over its min/max draw, against {a(BASE[M] - BASE[B7])}. "
             f"MER lands within {a(abs(p20(M) - p20(G)))} AP of the good draw. "
             f"Cold single-run latency has a mean of {min(lat_a07):.0f} to {max(lat_a07):.0f}\\,ms per model, with no difference between models.")
    P.append("We then ran the same four builds on the first 10 images of that subset on two more Samsung phones, a Galaxy A36 (SM-A366, Snapdragon 6 Gen 3, SM6475) and a Galaxy A26 (SM-A266B, Exynos 1380). "
             "With the Galaxy A07 (MediaTek) these are three ARM SoCs from three vendors.")
    P.append(f"The raw output tensors of the A36 and of the A26 are byte-identical to those of the A07 on all {BC['a36_vs_a07']['compared']} build-and-image pairs they share, and to each other, so the phone AP is the same on both (Table~\\ref{{tab:phone3}}). "
             f"On these 10 images the bad draws score {a(P36[G]['AP'] - P36[B7]['AP'])} (draw 7) and {a(P36[G]['AP'] - P36[B9]['AP'])} (draw 9) AP below the good draw and MER gains {a(P36[M]['AP'] - P36[B7]['AP'])} AP over its min/max draw. "
             f"Across all three phones the phone and x86 values differ by {min(da):.1f} to {max(da):.1f} AP. "
             f"Only latency differs: the mean of one cold run per model is {min(l36):.0f} to {max(l36):.0f}\\,ms on the A36 and {min(l26):.0f} to {max(l26):.0f}\\,ms on the A26.")
    P.append("The check is small: 10 images per build (20 on the A07), a single run per image, one TFLite model family and one benchmark app. "
             "On this evidence the bad-draw gap and the MER gain belong to the model file and not to the chipset. "
             "It supports the direction of the bad-draw gap and of the MER gain; it gives no firm effect size and no interval, and the latencies are not a benchmark.")
    return P

def table():
    rows = []
    for lab, k, n in (("min/max, draw 0 (good)", G, 20), ("min/max, draw 9 (bad)", B9, 20), ("min/max, draw 7 (bad)", B7, 30), ("MER, draw 7", M, 20)):
        rows.append(f"{lab} & {n} & {a(P30[k]['AP'])} & {a(X[k]['AP'])} & {P30[k]['latency_ms_mean']:.0f} & {a(BASE[k])}\\\\")
    return "\n".join(rows)

def table3():
    rows = []
    for lab, k in (("min/max, draw 0 (good)", G), ("min/max, draw 9 (bad)", B9), ("min/max, draw 7 (bad)", B7), ("MER, draw 7", M)):
        rows.append(f"{lab} & {a(P36[k]['AP'])} & {a(X36[k]['AP'])} & {P36[k]['latency_ms_mean']:.0f} & {P26[k]['latency_ms_mean']:.0f}\\\\")
    return "\n".join(rows)

if __name__ == "__main__":
    print("\n\n".join(SENTS())); print(table()); print(table3())
