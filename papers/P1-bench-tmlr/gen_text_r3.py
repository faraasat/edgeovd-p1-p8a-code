"""Text of the baseline paragraph and table of Section 'sec:cal2' in main.tex, built from results/p1_r4/summary.json
(docs/research/meta/readiness/p1-baseline-prereg.md). trace_check.py checks that every paragraph and table row appears exactly once in main.tex.
The pre-registered rules are asserted against the data so the wording cannot drift."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "results/p1_r4/summary.json")); Y, O = D["yw"], D["owl"]

def a(x): return f"{x:.2f}"
def m(x): return f"${x:.2f}$" if round(x, 2) >= 0 else f"$-{abs(x):.2f}$"
def rng(c): 
    f = lambda v: f"{v:.2f}" if round(v, 2) >= 0 else f"-{abs(v):.2f}"
    return f"$[{f(c['min'])},{f(c['max'])}]$"
def con(R, n, k): return R["contrasts"][str(n)][k]
def cell(R, n, e): return R["cells"][str(n)][e]
def cs(R, n, e): c = cell(R, n, e); return f"{a(c['mean'])}/{a(c['sd'])}/{a(c['worst'])}"

def checks():
    for R, lo in ((Y, 4), (O, 3)):
        for n in ("8", "128"): assert R["rules"][n]["need"] == lo and R["rules"][n]["B5_stronger"] == []
    assert Y["control"]["ok"] and Y["control"]["max_abs_diff"] == 0.0 and Y["control"]["n"] == 10 and not Y["failures"] and not O["failures"]
    assert all(Y["rules"][n]["B1_vs_mer"] == "comparable" and Y["rules"][n]["B2"] == "hurts" and Y["rules"][n]["B3"] == "hurts" for n in ("8", "128"))
    assert Y["rules"]["8"]["B1_vs_best6"] == "beaten" and Y["rules"]["128"]["B1_vs_best6"] == "comparable"
    assert all(O["rules"][n]["B1_vs_mer"] == "beaten" and O["rules"][n]["B2"] == "no effect" and O["rules"][n]["B3"] == "no effect" for n in ("8", "128"))
    assert Y["contrasts"]["8"]["best6"] == "ema" and Y["contrasts"]["128"]["best6"] == "mse"

def SENTS():
    checks(); P = []
    P.append("\\emph{Stronger baselines: percentile ranges and learned weight rounding.} We added two baselines to the same draws and images (pre-registered before the runs; YOLO-World S on the first five draws and OWLv2 on the first three draws at 8 and 128 images, so the cells are not those of the ten-draw table above). "
             "p99.99 ranges are the 0.01 and 99.99 percentiles of the pooled activations; the MSE ranges of the table above are already an optimal-clipping (OMSE-type) search. "
             "AdaRound-style rounding learns, for every wrapped layer, whether each weight rounds up or down by minimising the squared error of the layer output on 16\\,384 float input rows from the calibration draw (1\\,000 Adam steps, fixed before any run, no tuning), and is then evaluated with min/max or MER ranges. "
             f"The min/max rerun reproduces the stored AP of all {Y['control']['n']} YOLO-World draws exactly.")
    P.append(f"On YOLO-World S the tighter percentile is comparable with MER (p99.99 minus MER is {m(con(Y,8,'p9999-mer')['mean'])} AP at 8 images, range over draws {rng(con(Y,8,'p9999-mer'))}, and {m(con(Y,128,'p9999-mer')['mean'])} at 128, {rng(con(Y,128,'p9999-mer'))}); "
             f"against the best of the six earlier estimators (EMA at 8 images, MSE at 128) it is {m(con(Y,8,'p9999-best6')['mean'])} and {m(con(Y,128,'p9999-best6')['mean'])} AP. "
             f"Learned rounding lowers AP: min/max ranges lose {a(-con(Y,8,'ada_minmax-minmax')['mean'])} AP at 8 images and {a(-con(Y,128,'ada_minmax-minmax')['mean'])} at 128, MER ranges {a(-con(Y,8,'ada_mer-mer')['mean'])} and {a(-con(Y,128,'ada_mer-mer')['mean'])}, in every draw ({Y['flips']['8']*100:.0f}\\% of weights change rounding direction). "
             f"MER still helps on top of learned rounding ({m(con(Y,8,'ada_mer-ada_minmax')['mean'])} and {m(con(Y,128,'ada_mer-ada_minmax')['mean'])} AP at 8 and 128 images, against {m(con(Y,8,'mer-minmax')['mean'])} and {m(con(Y,128,'mer-minmax')['mean'])} with nearest rounding). No new configuration beats MER in any cell.")
    P.append(f"On OWLv2 B/16 the 99.99th-percentile ranges are far worse than MER ({a(-con(O,8,'p9999-mer')['mean'])} AP below at 8 images and {a(-con(O,128,'p9999-mer')['mean'])} at 128, every draw), as the 99.9th percentile was in the pilot. "
             f"Learned rounding is within draw noise of nearest rounding: {m(con(O,8,'ada_minmax-minmax')['mean'])} and {m(con(O,128,'ada_minmax-minmax')['mean'])} AP with min/max ranges, {m(con(O,8,'ada_mer-mer')['mean'])} and {m(con(O,128,'ada_mer-mer')['mean'])} with MER ranges at 8 and 128 images ({con(O,128,'ada_mer-mer')['improved']} of {con(O,128,'ada_mer-mer')['n']} draws up at 128). "
             f"Its best cell is learned rounding with MER ranges at 128 images ({a(cell(O,128,'ada_mer')['mean'])} AP against {a(cell(O,128,'mer')['mean'])} for MER), which the pre-registered rule does not count as a gain because one draw is below MER; the MER gain over min/max is {m(con(O,8,'ada_mer-ada_minmax')['mean'])} and {m(con(O,128,'ada_mer-ada_minmax')['mean'])} AP under learned rounding. "
             "Three draws allow only descriptive statements here.")
    return P

def table():
    """One row per (detector, n, statistic): mean, SD, worst draw; no slash-packed cells."""
    rows = []
    for lab, R in (("YOLO-World S, 5 draws", Y), ("OWLv2 B/16, 3 draws", O)):
        for i, n in enumerate((8, 128)):
            for k, (st, key) in enumerate((("mean", "mean"), ("SD", "sd"), ("worst", "worst"))):
                cells = " & ".join(a(cell(R, n, e)[key]) for e in ["minmax", "mer", "mse", "p9999", "ada_minmax", "ada_mer"])
                rows.append(f"{lab if (i == 0 and k == 0) else ''} & {n if k == 0 else ''} & {st} & {cells}\\\\")
    return "\n".join(rows)

if __name__ == "__main__":
    print("\n\n".join(SENTS())); print(table())
