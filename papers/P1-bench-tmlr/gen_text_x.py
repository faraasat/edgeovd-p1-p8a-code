"""Text of the evidence-round subsections (determinism, 20-draw study, mechanism) in main.tex, built from results/p1_x/summary.json
(docs/research/meta/readiness/p1-experiments-2026-12-19.md, pre-registration p1-experiments-prereg.md). trace_check.py checks that every paragraph appears exactly once.
The pre-registered thresholds are asserted against the data so the wording cannot drift."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "results/p1_x/summary.json"))
def a(x): return f"{x:.2f}"
def m(x): return f"${x:.2f}$" if round(x, 2) >= 0 else f"$-{abs(x):.2f}$"

def SENTS():
    P = []
    A = D["A"]
    assert A["n_cells"] == 8 and A["A1_met"] and A["A2_met"] and A["A3_met"] and A["ranges_equal_stored_all"] and A["same_gpu_uuid"]
    assert A["max_abs_AP_A1_A2"] == 0.0 and A["max_abs_AP_vs_stored"] == 0.0 and A["torch"] == "2.6.0+cu124"
    P.append(f"We ran the simulation twice, one run after the other in separate containers on an NVIDIA L4 GPU (same device identifier, PyTorch 2.6.0 with CUDA 12.4), for draws 0, 1 and 2 at 8 images and draw 7 at 128 images, with min/max and MER ranges on 500 evaluation images ({A['n_cells']} cells; the protocol was written before the runs, thresholds 0.05 AP between runs and 0.15 AP against the stored values). "
             f"In every cell the detections hash to the same SHA-1 and all calibration ranges are identical in the two runs, so the AP difference is {a(A['max_abs_AP_A1_A2'])}. "
             f"The ranges and the AP also equal the stored values of Section~\\ref{{sec:cal2}} exactly (largest difference {a(A['max_abs_AP_vs_stored'])} AP). "
             "The simulation is therefore repeatable on one GPU model and software stack; this does not test other GPUs or library versions, and it says nothing about the phone runs.")
    if "B" in D: P += SENTS_B()
    if "C" in D: P += SENTS_C()
    return P

def SENTS_B():
    B = D["B"]; mm, me = B["minmax"], B["mer"]
    assert not B["B1_met"] and B["B2_met"] and B["B3_met"] and B["diff_ci"][0] > 0 and B["diff_new_ci"][0] < 0 < B["diff_new_ci"][1]
    return [
        f"We then drew 10 new sets of 8 images by the committed rule (seeds 10 to 19; the rule reproduces the ten committed draws exactly before any new AP is computed) and scored them with the same simulated pipeline on the same 500 images, giving 20 draws at 8 images; FP32 is {a(B['fp32'])} AP on these images. "
        f"Min/max ranges give a mean of {a(mm['mean'])} AP (SD {a(mm['sd'])}, worst draw {a(mm['min'])}); MER ranges give {a(me['mean'])} (SD {a(me['sd'])}, worst {a(me['min'])}). "
        f"The paired difference MER minus min/max is {m(B['diff_mean'])} AP over the 20 draws (95\\% percentile bootstrap interval {m(B['diff_ci'][0])} to {m(B['diff_ci'][1])}, MER higher in {B['improved']} of 20 draws), {m(B['old10_diff_mean'])} on the first ten draws and {m(B['diff_new_mean'])} on the ten new ones alone (interval {m(B['diff_new_ci'][0])} to {m(B['diff_new_ci'][1])}, MER higher in {B['improved_new']} of 10). "
        "Of the three pre-registered expectations, two held and one failed. The interval of the difference was expected to include 0, and it excludes 0 over the 20 draws, although it includes 0 on the ten new draws taken alone. "
        f"No draw falls more than 1.0 AP below FP32 (the lowest min/max draw is {a(B['fp32'] - mm['min'])} AP below), and the SD of min/max is below 0.5 AP ({a(mm['sd'])}). "
        "This is a simulation that does not reproduce the TFLite bad draws; no new TFLite draws were run."]
def SENTS_C():
    C = D["C"]; r = lambda k, q, f="rho_sim_ap": f"${C[k][q][f]:.2f}$" if C[k][q][f] >= 0 else f"$-{abs(C[k][q][f]):.2f}$"
    mm, me = C["n128_minmax"], C["n128_mer"]
    assert mm["n_draws"] == 10 and C["n8_minmax"]["n_draws"] == 20 and mm["tflite_seeds"] == [5, 6, 7, 8, 9]
    assert max(mm["mean_clip"]["values"]) < 1e-6 and max(abs(C[k][q]["rho_sim_ap"]) for k in C for q in ("mean_clip", "mean_log10_nsr", "max_nsr", "mean_log2_relw")) < 0.8
    assert {mm["mean_clip"]["rank_s7"], mm["mean_clip"]["rank_s9"]} == {3, 2} and {mm["max_nsr"]["rank_s7"], mm["max_nsr"]["rank_s9"]} == {5, 1}
    return [
        "To look for a mechanism we logged, for every activation quantiser, the fraction of elements outside the range, the noise-to-signal ratio of the quantisation error and the range width relative to the median per-image width, on the first 50 evaluation images with the stored ranges of 20 draws at 8 images and 10 at 128 (descriptive, planned before the run, no threshold). "
        f"At 128 images the mean clipped fraction of min/max ranges is below $10^{{-6}}$ in every draw, and the mean $\\log_{{10}}$ noise-to-signal ratio is between $-3.48$ and $-3.45$ in all ten, so the simulated draws are nearly equal on these summaries. "
        f"The Spearman correlation of each summary with the simulated AP of the draw is weak to moderate (absolute value up to {max(abs(C[k][q]['rho_sim_ap']) for k in C for q in ('mean_clip', 'mean_log10_nsr', 'max_nsr', 'mean_log2_relw')):.2f} over both estimators and both sizes, and it changes sign between cells; for example {r('n128_minmax', 'max_nsr')} for the largest tensor noise at 128 images with min/max ranges, {r('n8_minmax', 'mean_log10_nsr')} for the mean noise at 8 images). "
        f"Draws 7 and 9, the two TFLite bad draws, rank 3rd and 2nd of 10 on mean clipped fraction and 5th and 1st on the largest tensor noise (min/max ranges), so no summary singles out both. "
        f"Against the TFLite AP of the five draws that have one (seeds 5 to 9) the correlations are {r('n128_minmax', 'mean_clip', 'rho_tflite')} for the clipped fraction and {r('n128_minmax', 'mean_log10_nsr', 'rho_tflite')} for the mean noise, which five draws cannot support. "
        "We conclude that the tensors we logged do not explain the bad draws, which keeps the explanation open: the loss may arise in operators the simulation does not quantise."]
def table(): return ""
if __name__ == "__main__":
    print("\n\n".join(SENTS()))
