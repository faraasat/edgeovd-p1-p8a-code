"""Text of the simulated-INT8 subsection (Section 'sec:cal2') of main.tex, built from results/p1_r3/summary.json and s0_check.json.
trace_check.py checks that every paragraph in SENTS() and every row of table() appears exactly once in main.tex; `python3 gen_text_r2.py` prints them.
Pre-registered rules (docs/research/meta/readiness/p1-round2-prereg.md) are asserted against the data so the wording below cannot drift from them."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "results/p1_r3/summary.json")); S0 = json.load(open(ROOT / "results/p1_r3/s0_check.json"))
Y, O = D["yw"], D["owl"]

def a(x): return f"{x:.2f}"
def m(x): return f"${x:.2f}$" if round(x, 2) >= 0 else f"$-{abs(x):.2f}$"
def iv(c): return f"$[{c['lo']:.2f},{c['hi']:.2f}]$".replace("[-", "[-")
def ivs(c):
    f = lambda v: f"{v:.2f}" if round(v, 2) >= 0 else f"-{abs(v):.2f}"
    return f"$[{f(c['lo'])},{f(c['hi'])}]$"
def cell(R, n, e): return R["cells"][str(n)][e]
def con(R, n, k): return R["contrasts"][str(n)][k]
def cs(R, n, e): c = cell(R, n, e); return f"{a(c['mean'])}/{a(c['sd'])}/{a(c['worst'])}"

def checks():
    assert abs(Y["fp32"]["AP"] - 30.15) <= 1.5 and S0["spearman"] >= 0.5      # S0 as run (5 seeds)
    assert Y["hyp"]["H1"]["holds"] is False and Y["hyp"]["H2"]["holds"] is True   # YOLO-World sim: no size trend, small MER gain
    assert O["hyp"]["H1"]["holds"] is True and O["hyp"]["H2"]["holds"] is True
    assert con(Y, 32, "mer-mse")["hi"] < 0 and con(Y, 128, "mer-mse")["lo"] < 0 < con(Y, 128, "mer-mse")["hi"]
    assert all(O["hyp"]["H3"][n]["competitive"] for n in ("8", "32", "128"))
    assert cell(Y, 128, "kl")["mean"] < 1 and cell(O, 128, "mse")["mean"] < cell(O, 128, "minmax")["mean"]
    for R in (Y, O):
        for k in ("ln_n32", "ln_n128"): assert R["order_stat"][k]["median_abs_rel_err_mean"] <= 0.15 and R["order_stat"][k]["spearman_sd"] >= 0.5

def SENTS():
    checks(); P = []
    ys = [Y["cells"][n]["minmax"] for n in ("8", "32", "128")]
    P.append(f"The simulated FP32 AP of YOLO-World S is {a(Y['fp32']['AP'])} on the first 500 images ({a(S0['tflite_fp32_ap'])} on 1\\,000 images in the TFLite study). "
             f"For the five draws whose TFLite min/max AP is stored per draw (seeds 5 to 9, $n{{=}}128$) the Spearman correlation between simulated and TFLite AP is {a(S0['spearman'])}, but the simulation does not reproduce the size of the effect: simulated min/max AP lies between {a(min(S0['sim_minmax_ap']))} and {a(max(S0['sim_minmax_ap']))}, TFLite AP between {a(min(S0['tflite_ref_minmax_ap']))} and {a(max(S0['tflite_ref_minmax_ap']))}. "
             f"Simulated min/max AP is {a(ys[0]['mean'])}, {a(ys[1]['mean'])} and {a(ys[2]['mean'])} at 8, 32 and 128 images (SD {a(ys[0]['sd'])}, {a(ys[1]['sd'])}, {a(ys[2]['sd'])}), so there is no size trend: 8 minus 128 images is {m(Y['hyp']['H1']['minmax_8_minus_128'][0])} AP (95\\% CI {ivs({'lo': Y['hyp']['H1']['minmax_8_minus_128'][1], 'hi': Y['hyp']['H1']['minmax_8_minus_128'][2]})}).")
    c = con(Y, 128, "mer-minmax")
    P.append(f"MER gains {m(c['mean'])} AP over min/max at 128 images ({ivs(c)}, {c['improved']} of {c['n']} draws), far below the $+3.00$ of the TFLite study. "
             f"MER minus MSE is {m(con(Y,8,'mer-mse')['mean'])} at 8 images ({ivs(con(Y,8,'mer-mse'))}) and {m(con(Y,128,'mer-mse')['mean'])} at 128 ({ivs(con(Y,128,'mer-mse'))}); "
             f"at 32 images (5 draws) it is {m(con(Y,32,'mer-mse')['mean'])} ({ivs(con(Y,32,'mer-mse'))}), the one cell in which MER is beaten. "
             f"The 99.9th-percentile estimator is {a(con(Y,128,'mer-p999')['mean'])} AP below MER at 128 images. Entropy (KL) ranges collapse the detector (mean AP {a(cell(Y,128,'kl')['mean'])} at 128 images, worst draw {a(cell(Y,128,'kl')['worst'])}); we read this as a verdict on our implementation, not on entropy calibration: in draw 0 its median range is {100*S0['kl_width_yw_n128_s0']['median_ratio_kl_to_minmax_width']:.0f}\\% of the min/max width and {100*S0['kl_width_yw_n128_s0']['fraction_tensors_below_half']:.0f}\\% of the tensors are clipped below half of it.")
    om = [O["cells"][n]["minmax"] for n in ("8", "32", "128")]; h = O["hyp"]["H1"]["minmax_8_minus_128"]
    P.append(f"OWLv2 B/16 loses far more than YOLO-World to per-tensor W8A8 (FP32 {a(O['fp32']['AP'])} on the first 250 images; min/max {a(om[0]['mean'])}, {a(om[1]['mean'])} and {a(om[2]['mean'])} at 8, 32 and 128 images, SD {a(om[0]['sd'])}, {a(om[1]['sd'])}, {a(om[2]['sd'])}). "
             f"The size trend is present but small: 8 minus 128 images is {m(h[0])} AP ({ivs({'lo': h[1], 'hi': h[2]})}); the SD at 128 images ({a(om[2]['sd'])}) is above that at 8 ({a(om[0]['sd'])}) but not monotone in $n$, and the worst draw at 128 images is {a(om[2]['worst'])}. No bad-draw tail like the TFLite one appears.")
    c8, c32, c128 = con(O, 8, "mer-minmax"), con(O, 32, "mer-minmax"), con(O, 128, "mer-minmax")
    P.append(f"MER gains {m(c8['mean'])}, {m(c32['mean'])} and {m(c128['mean'])} AP over min/max at 8, 32 and 128 images ({c8['improved']} of {c8['n']}, {c32['improved']} of {c32['n']} and {c128['improved']} of {c128['n']} draws; interval at 128 images {ivs(c128)}). "
             f"MSE ranges are {a(-con(O,128,'mse-minmax')['mean'])} AP below min/max at 128 images and KL ranges {a(cell(O,128,'minmax')['mean']-cell(O,128,'kl')['mean'])} AP below, so MER beats MSE by {m(con(O,128,'mer-mse')['mean'])} ({ivs(con(O,128,'mer-mse'))}) and KL by {m(con(O,128,'mer-kl')['mean'])} ({ivs(con(O,128,'mer-kl'))}) at 128 images, with the same sign at 8 and 32.")
    ys_, os_ = Y["order_stat"], O["order_stat"]
    P.append(f"Fitting a lognormal law to the 80 per-image maxima of the ten 8-image draws predicts the mean global maximum of the 32-image and 128-image draws with a median absolute relative error of {100*ys_['ln_n32']['median_abs_rel_err_mean']:.1f}\\% and {100*ys_['ln_n128']['median_abs_rel_err_mean']:.1f}\\% over {ys_['ln_n32']['n_tensors']} YOLO-World tensors and {100*os_['ln_n32']['median_abs_rel_err_mean']:.1f}\\% and {100*os_['ln_n128']['median_abs_rel_err_mean']:.1f}\\% over {os_['ln_n32']['n_tensors']} OWLv2 tensors. "
             f"The Spearman correlation over tensors between predicted and observed SD of the global maximum is {a(ys_['ln_n32']['spearman_sd'])} and {a(ys_['ln_n128']['spearman_sd'])} (YOLO-World) and {a(os_['ln_n32']['spearman_sd'])} and {a(os_['ln_n128']['spearman_sd'])} (OWLv2). "
             f"At 128 images the median SD of the global maximum over draws is {100*ys_['mer_vs_max_relative_sd_n128']['median_obs_rel_sd_of_global_max']:.1f}\\% of its mean for YOLO-World and {100*os_['mer_vs_max_relative_sd_n128']['median_obs_rel_sd_of_global_max']:.1f}\\% for OWLv2, whereas the same fit predicts {100*ys_['mer_vs_max_relative_sd_n128']['median_pred_rel_sd_of_mer_range']:.1f}\\% and {100*os_['mer_vs_max_relative_sd_n128']['median_pred_rel_sd_of_mer_range']:.1f}\\% for the MER range.")
    return P

def table():
    """One row per (detector, n, statistic): mean, SD, worst draw; no slash-packed cells."""
    rows = []
    for lab, R, es in (("YOLO-World S, 500 imgs", Y, ["minmax", "mer", "ema", "p999", "mse", "kl"]), ("OWLv2 B/16, 250 imgs", O, ["minmax", "mer", "mse", "kl"])):
        for i, n in enumerate((8, 32, 128)):
            for k, (st, key) in enumerate((("mean", "mean"), ("SD", "sd"), ("worst", "worst"))):
                cells = " & ".join(a(cell(R, n, e)[key]) if e in es else "--" for e in ["minmax", "mer", "ema", "p999", "mse", "kl"])
                rows.append(f"{lab if (i == 0 and k == 0) else ''} & {n if k == 0 else ''} & {st} & {cells}\\\\")
    return "\n".join(rows)

if __name__ == "__main__":
    print("\n\n".join(SENTS())); print(table())
