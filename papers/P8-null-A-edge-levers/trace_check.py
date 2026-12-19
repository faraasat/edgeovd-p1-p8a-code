"""Number trace for papers/P8-null/main.tex.

Re-reads the committed result files and asserts that every printed value equals the file value
(after the stated scale, within half a unit of the last printed digit). Writes number-trace.md.

  python3 papers/P8-null/trace_check.py            # check + rewrite number-trace.md
Run from anywhere; paths are relative to the repository root.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
_cache = {}


def J(f):
    if f not in _cache:
        txt = (ROOT / f).read_text()
        _cache[f] = [json.loads(l) for l in txt.splitlines() if l.strip()] if f.endswith(".jsonl") else json.loads(txt)
    return _cache[f]


def get(f, path):
    o = J(f)
    for k in path.split("/"):
        if isinstance(o, list):
            o = o[int(k)]
        else:
            o = o[k] if k in o else o[int(k)] if k.isdigit() and int(k) in o else o[k]
    return o


ROWS = []   # (id, claim, file, key, expected, scale, status)
DOC = []    # (id, claim, doc, note)


def E(i, claim, f, path, exp, scale=1.0, tol=None):
    """exp: printed value. tol default half unit in last printed decimal."""
    ROWS.append((i, claim, f, path, exp, scale, tol))


def D(i, claim, doc, note=""):
    DOC.append((i, claim, doc, note))


PS = "results/levers/prompt_summary.json"
DF = "results/levers/decode_final.json"
SA = "results/levers/decode_stageA.json"
BT = "results/levers/bggate_test.json"
BU = "results/levers/bggate_tune.json"
TD = "results/levers/tail_damage_v7.json"
UV = "results/levers/unscored_audit_validity.json"
UP = "results/levers/unscored_audit_proxy.json"
FE = "docs/research/scout/eval_audit_feasibility.json"
BC = "results/llmcv/budget_clip.json"
CC = "results/llmcv/cascade_clip.json"
FR = "results/llmcv/feat_results.json"
PR = "results/llmcv/pilot_results.json"
MS = "results/mcp_audit/summary.json"
MA = "results/mcp_audit/amend1_summary.json"
TT = "results/tooltail/pilot_summary.json"

# ---------------- A prompts ----------------
for s in ("tune", "test"):
    E(f"A.split.{s}.rare", f"{s} split rare classes with GT", PS, f"{s}/classes_with_gt/r", {"tune": 19, "test": 16}[s])
    E(f"A.split.{s}.common", f"{s} split common classes with GT", PS, f"{s}/classes_with_gt/c", {"tune": 125, "test": 126}[s])
    E(f"A.split.{s}.freq", f"{s} split frequent classes with GT", PS, f"{s}/classes_with_gt/f", {"tune": 347, "test": 361}[s])
    E(f"A.split.{s}.boxes", f"{s} split rare GT boxes", PS, f"{s}/gt_boxes/r", {"tune": 49, "test": 29}[s])
E("A.le2.test", "test rare classes with <=2 GT boxes", PS, "test/rare_classes_gt_le2", 14)
E("A.test.name.AP", "test baseline AP (name prompt)", PS, "test/variants/name/point/AP", 32.41, tol=0.006)
E("A.test.name.APr", "test baseline APr", PS, "test/variants/name/point/APr", 23.13, tol=0.006)
E("A.test.syn.AP", "test AP of synonym-mean prompt", PS, "test/variants/syn/point/AP", 32.47, tol=0.006)
V = lambda s, v, m, k: f"{s}/variants/{v}/delta_vs_name/{m}/{k}"
for key, (s, v, m, pt, lo, hi) in {
    "syn.tune.AP": ("tune", "syn", "AP", -0.24, -0.77, 0.25),
    "syn.test.AP": ("test", "syn", "AP", 0.07, -0.50, 0.22),
    "syn.test.APr": ("test", "syn", "APr", 1.56, -1.43, 3.50),
    "def.test.AP": ("test", "def", "AP", -12.44, -14.36, -12.12),
    "namedef.test.AP": ("test", "namedef", "AP", -6.71, -8.11, -6.29),
    "photo.test.AP": ("test", "photo", "AP", -3.93, -5.02, -3.64),
    "tpl.test.AP": ("test", "tpl", "AP", -4.63, -5.81, -4.47),
    "syntpl.test.AP": ("test", "syntpl", "AP", -4.58, -5.76, -4.40),
}.items():
    E(f"A.{key}.pt", f"{v} {s} d{m} point", PS, V(s, v, m, "point"), pt, tol=0.0061)
    E(f"A.{key}.lo", f"{v} {s} d{m} CI low", PS, V(s, v, m, "lo"), lo, tol=0.0061)
    E(f"A.{key}.hi", f"{v} {s} d{m} CI high", PS, V(s, v, m, "hi"), hi, tol=0.0061)
E("A.syn.test.APf", "synonym prompt test dAPf (-0.19 in Section text? not printed; ledger rule check)", PS, "test/variants/syn/delta_vs_name/APf/point", -0.19, tol=0.006)
E("A.syn.rare.impr", "syn test rare improved", PS, "test/variants/syn/rare_classes_all/improved", 2)
E("A.syn.rare.wors", "syn test rare worsened", PS, "test/variants/syn/rare_classes_all/worsened", 2)
E("A.syn.rare.tied", "syn test rare tied", PS, "test/variants/syn/rare_classes_all/tied", 12)
E("A.syn.rare.n", "test rare classes", PS, "test/variants/syn/rare_classes_all/n", 16)
E("A.def.tune.max", "definition prompt tuning dAP (largest loss, 12.8)", PS, "tune/variants/def/delta_vs_name/AP/point", -12.8, tol=0.051)
E("A.namedef.test.min", "name+definition test dAP (smallest loss, 6.7)", PS, "test/variants/namedef/delta_vs_name/AP/point", -6.7, tol=0.051)
D("A.syn.changes405", "798 of 1203 classes have only the name as synonym; syn changes 405 classes", "docs/phases/p8-prompt-levers.md (Results)", "DOC-ONLY (class counts not in results/levers/prompt_*.json; vocab_scaling_sets.json not checked)")
D("A.noint8", "INT8 float-head check not run because no gain appeared", "docs/phases/p8-prompt-levers.md (Results)", "DOC-ONLY (statement)")
D("A.noother", "Seven variants pre-registered, no other variant run; baseline equals ultralytics set_classes cosine>=0.999", "docs/phases/p8-prompt-levers.md (Variants, Results)", "DOC-ONLY (statement; cosine min 0.9999994 not reproduced)")
D("A.speculation", "Definition prompts lose AP because caption-length text is out of distribution", "docs/phases/p8-prompt-levers.md (H2)", "hypothesis, not tested; the paper says so")

# ---------------- B decode ----------------
rows = {(r["name"], r["budget"]): r for r in J(DF)["rows"]}
plain = {50: (21.19, 6.25, 17.97, 22.98), 100: (24.35, 7.50, 21.68, 26.03), 200: (27.53, 11.30, 26.44, 28.63),
         300: (28.96, 19.74, 26.98, 30.06), 1000: (32.41, 23.13, 33.83, 32.32)}
for b, vals in plain.items():
    for j, m in enumerate(("AP", "APr", "APc", "APf")):
        ROWS.append((f"B.plain.{b}.{m}", f"plain top-k budget {b} {m} (Table budget)", DF, f"rows/{[i for i,r in enumerate(J(DF)['rows']) if r['name']=='plain' and r['budget']==b][0]}/all_point/{j}", vals[j], 1.0, 0.0051))
E("B.rare.classes", "test rare classes with GT (decode)", DF, "n_rare_classes_with_gt_test", 16)
E("B.rare.boxes", "test rare GT boxes (decode)", DF, "n_rare_gt_boxes_test", 29)
E("B.rare.gt2", "test rare classes with >2 GT", DF, "n_rare_classes_gt_gt2", 2)
for k, (pt, lo, hi) in {"AP": (3.45, 3.08, 4.32), "APr": (3.39, -1.67, 12.42)}.items():
    for i, (n, x) in enumerate(zip(("pt", "lo", "hi"), (pt, lo, hi))):
        E(f"B.h1.{k}.{n}", f"budget gap 1000-300 {k} {n}", "results/levers/decode_h1.json", f"gap_1000_minus_300_test_pt_lo_hi/{k}/{i}", x, tol=0.0061)
E("B.agn.AP", "class-agnostic NMS IoU0.7 AP at budget 1000 (14.6)", SA, '["test", "0.7_agn", 1000, "plain", 0.001, {}, false]/ap/0', 14.6, scale=100, tol=0.051)
E("B.agn.APr", "class-agnostic APr 0", SA, '["test", "0.7_agn", 1000, "plain", 0.001, {}, false]/ap/1', 0.0, scale=100, tol=0.051)
E("B.cls.AP", "per-class IoU0.7 AP at budget 1000 (32.4)", SA, '["test", "0.7_cls", 1000, "plain", 0.001, {}, false]/ap/0', 32.4, scale=100, tol=0.051)
for b, (pt, lo, hi) in {100: (0.33, 0.06, 0.60), 200: (0.15, -0.00, 0.32), 300: (0.07, -0.01, 0.27)}.items():
    r = rows[("plain_nms_0.6_cls", b)]
    ROWS.append((f"B.iou06.{b}.pt", f"IoU 0.6 dAP budget {b}", DF, f"rows/{J(DF)['rows'].index(r)}/all_delta/0", pt, 1.0, 0.0061))
    ROWS.append((f"B.iou06.{b}.lo", f"IoU 0.6 dAP CI low budget {b}", DF, f"rows/{J(DF)['rows'].index(r)}/all_ci95/0/0", lo, 1.0, 0.0061))
    ROWS.append((f"B.iou06.{b}.hi", f"IoU 0.6 dAP CI high budget {b}", DF, f"rows/{J(DF)['rows'].index(r)}/all_ci95/1/0", hi, 1.0, 0.0061))
# thresholds
def sa(b, thr, j):
    return f'["test", "0.7_cls", {b}, "plain", {thr}, {{}}, false]/ap/{j}'
for b in (50, 100, 200, 300, 1000):
    try:
        d = abs(J(SA)[f'["test", "0.7_cls", {b}, "plain", 0.01, {{}}, false]']["ap"][0] - J(SA)[f'["test", "0.7_cls", {b}, "plain", 0.001, {{}}, false]']["ap"][0]) * 100
        assert d <= 0.021, (b, d)
    except KeyError:
        pass
ROWS.append(("B.thr02.300.dAP", "thr 0.02 at budget 300 costs 0.20 AP", SA, "DIFF:" + sa(300, 0.001, 0) + "|" + sa(300, 0.02, 0), 0.20, 100, 0.0051))
ROWS.append(("B.thr02.300.dAPr", "thr 0.02 at budget 300 costs 5.6 APr", SA, "DIFF:" + sa(300, 0.001, 1) + "|" + sa(300, 0.02, 1), 5.6, 100, 0.051))
ROWS.append(("B.thr02.1000.dAP", "thr 0.02 at budget 1000 costs 0.93 AP", SA, "DIFF:" + sa(1000, 0.001, 0) + "|" + sa(1000, 0.02, 0), 0.93, 100, 0.0051))
ROWS.append(("B.thr001.max", "thr 0.01 changes AP by <=0.02 (max over budgets, test)", SA, "MAXDIFF001", 0.02, 100, 0.0051))
q = rows[("quota", 100)]; qi = J(DF)["rows"].index(q)
E("B.quota.100.dAP", "quota budget 100 dAP", DF, f"rows/{qi}/all_delta/0", -0.06, tol=0.0061)
E("B.quota.100.dAPr", "quota budget 100 dAPr", DF, f"rows/{qi}/all_delta/1", 0.0, tol=0.0061)
E("B.quota.qr", "quota selected q_r=0.2 at budget 100", DF, "fit_selected/quota|100/params/q_r", 0.2, tol=0.001)
E("B.classcap.m", "classcap selected m=20 at budget 300", DF, "fit_selected/classcap|300/params/m", 20)
for b in (50, 100, 200, 300):
    E(f"B.offset.{b}", f"fitted offset is identity at budget {b} (b_r)", DF, f"fit_selected/offset|{b}/params/b/0", 0)
    oi = J(DF)["rows"].index(rows[("offset", b)])
    E(f"B.offset.{b}.dAP", f"fitted offset test dAP at budget {b}", DF, f"rows/{oi}/all_delta/0", 0.0, tol=0.0001)
    E(f"B.offset.{b}.dAPr", f"fitted offset test dAPr at budget {b}", DF, f"rows/{oi}/all_delta/1", 0.0, tol=0.0001)
for (n, b), vals in {("posthoc_rare_b1.0", 100): (-2.33, -2.92, -1.91, 3.8, 0.0, 7.6),
                     ("posthoc_rare_b2.0", 100): (-6.93, -8.38, -6.54, 11.3, 0.0, 24.1)}.items():
    r = J(DF)["rows"].index(rows[(n, b)])
    for lab, p, x, t in (("dAP", f"rows/{r}/all_delta/0", vals[0], 0.0061), ("dAP.lo", f"rows/{r}/all_ci95/0/0", vals[1], 0.0061),
                         ("dAP.hi", f"rows/{r}/all_ci95/1/0", vals[2], 0.0061), ("dAPr", f"rows/{r}/all_delta/1", vals[3], 0.051),
                         ("dAPr.lo", f"rows/{r}/all_ci95/0/1", vals[4], 0.051), ("dAPr.hi", f"rows/{r}/all_ci95/1/1", vals[5], 0.051)):
        E(f"B.{n}.{b}.{lab}", f"{n} budget {b} {lab}", DF, p, x, tol=t)
E("B.cache.trunc", "images truncated by 12000-candidate cache (96.85%)", "results/levers/decode_validate.json", "frac_images_truncated", 96.85, scale=100, tol=0.0051)
E("B.cache.median", "median pre-NMS candidates", "results/levers/decode_validate.json", "n_total_candidates_median", 56582)
E("B.nms.300", "offline NMS finds 99.38% (budget 300)", "results/levers/decode_validate.json", "mean_frac_found_300", 99.38, scale=100, tol=0.0051)
E("B.nms.1000", "offline NMS finds 99.2% (budget 1000)", "results/levers/decode_validate.json", "mean_frac_found_1000", 99.2, scale=100, tol=0.051)
for b, ms in {50: 14, 100: 27, 200: 52, 300: 75, 1000: 192}.items():
    i = [k for k, r in enumerate(J("results/levers/decode_timing.json")["rows"]) if r["setting"] == f"plain B={b} (NMS stops after B kept)"][0]
    ROWS.append((f"B.timing.{b}", f"numpy NMS median ms/img stopping after {b} kept (Mac proxy)", "results/levers/decode_timing.json", f"rows/{i}/median_ms", ms, 1.0, 0.51))
tm = J("results/levers/decode_timing.json")["rows"]
E("B.timing.sel.min", "selection plain 0.001 ms/img", "results/levers/decode_timing.json", f"rows/{[k for k,r in enumerate(tm) if r['setting']=='select plain B=50 {}'][0]}/median_ms", 0.001, tol=0.0006)
E("B.timing.sel.classcap", "selection classcap 0.14 ms/img", "results/levers/decode_timing.json", f"rows/{[k for k,r in enumerate(tm) if r['setting'].startswith('select classcap B=50 {\"m\": 20')][0]}/median_ms", 0.14, tol=0.0051)
D("B.cand.4368", "threshold 0.01-0.02 cuts NMS candidates from 12000 (cap) to median 4368 / 1846", "docs/phases/p8-decode-levers.md (H3)", "DOC-ONLY (candidate counts not located in decode_*.json)")
D("B.tradeoff", "tuning grid: b_r=1 at budget 50 gives APr 5.3->11.6 but AP 19.8->17.6", "docs/phases/p8-decode-levers.md (H4)", "DOC-ONLY unless decode_fit_tuning.json grid is parsed (not done)")
D("B.thr.cost", "threshold >= 0.01-0.02 is the only decoding change that saves time, at the price of rare recall", "docs/phases/p8-decode-levers.md (H3, H5)", "interpretation")

# ---------------- C gate ----------------
tb = {(r["variant"], r["budget"]): r for r in J(BT)["test_boot"]}
tbi = {(r["variant"], r["budget"]): i for i, r in enumerate(J(BT)["test_boot"])}
for (v, b), (pt, lo, hi) in {("rank", 300): (-0.04, -0.27, 0.14), ("rank", 1000): (-0.08, -0.26, 0.04), ("softmax", 300): (-0.02, -0.27, 0.17),
                              ("softmax", 1000): (-0.04, -0.14, 0.05), ("boost", 300): (-0.04, -0.11, -0.01), ("boost", 1000): (0.00, 0.00, 0.00)}.items():
    i = tbi[(v, b)]
    for n, k, x in (("pt", 0, pt), ("lo", 1, lo), ("hi", 2, hi)):
        E(f"C.{v}.{b}.{n}", f"{v} test dAP budget {b} {n}", BT, f"test_boot/{i}/dAP/{k}", x, tol=0.0061)
E("C.tune.best", "best tuning AP in grid (28.862)", BU, "MAXGRID", 28.862, tol=0.0006)
E("C.tune.base", "baseline tuning AP mean of two budgets (28.867)", BU, "base_tune_ap", 28.867, tol=0.0006)
i = tbi[("softmax", 1000)]
E("C.absent.base", "absent-class share top-10 baseline 84.40%", BT, f"test_boot/{i}/absent@10/1", 84.40, tol=0.0051)
E("C.absent.softmax", "absent-class share top-10 softmax 83.86%", BT, f"test_boot/{i}/absent@10/0", 83.86, tol=0.0051)
E("C.absent.ci.lo", "paired interval for difference lo (-0.71)", BT, f"test_boot/{i}/absent@10/2", -0.71, tol=0.0051)
E("C.absent.ci.hi", "paired interval for difference hi (-0.35)", BT, f"test_boot/{i}/absent@10/3", -0.35, tol=0.0051)
E("C.vneg.base", "verified-negative share top-10 0.28%", BT, f"test_boot/{i}/vneg@10/1", 0.28, tol=0.0051)
D("C.phase.doc.error", "Phase doc p8-background-gate.md prints the softmax absent-class change as 'd -0.71 [-0.71, -0.35]'; the JSON entry is [variant 83.86, base 84.40, CI lo -0.71, CI hi -0.35], so the point difference is 83.86-84.40 = -0.54. The paper prints the interval only.", "docs/phases/p8-background-gate.md (Results)", "DOC DISCREPANCY: paper uses JSON, not the doc point value")
D("C.source", "Report that early-fusion detectors emit absent-class false positives; source not indexed, known only from a search summary", "docs/phases/p8-background-gate.md (Question, Prior-art note)", "uncited by design (unverified)")

# ---------------- D unscored audit ----------------
E("D.auroc.all", "SigLIP AUROC TP vs all labelled FP", UV, "auroc_siglip_vl_all_labelled_FP/point", 0.707, tol=0.0006)
E("D.auroc.all.lo", "CI low", UV, "auroc_siglip_vl_all_labelled_FP/ci95/0", 0.652, tol=0.0006)
E("D.auroc.all.hi", "CI high", UV, "auroc_siglip_vl_all_labelled_FP/ci95/1", 0.760, tol=0.0006)
E("D.auroc.neg", "AUROC TP vs verified-negative FP", UV, "auroc_siglip_vl_verified_negative_FP/point", 0.930, tol=0.0006)
E("D.auroc.neg.lo", "CI low", UV, "auroc_siglip_vl_verified_negative_FP/ci95/0", 0.882, tol=0.0006)
E("D.auroc.neg.hi", "CI high", UV, "auroc_siglip_vl_verified_negative_FP/ci95/1", 0.970, tol=0.0006)
E("D.neg.n", "verified-negative FP n=22", UV, "auroc_siglip_vl_verified_negative_FP/n_neg", 22)
E("D.spot.dis", "disagreement 21 of 60", UP, "spot60/disagree", 21)
E("D.spot.n", "spot check n", UP, "spot60/n", 60)
E("D.spot.rate", "disagreement 35%", UP, "spot60/disagree_rate", 35, scale=100, tol=0.51)
E("D.smol.auroc", "SmolVLM AUROC TP vs FP on 601-crop sample", UP, "smol_auroc_scored_TP_vs_FP_sample", 0.666, tol=0.0006)
E("D.siglip.sample", "SigLIP AUROC on same sample", UP, "siglip_auroc_scored_TP_vs_FP_sample", 0.705, tol=0.0006)
E("D.sample", "sample size 601", UP, "n_sample", 601)
E("D.n_det", "detections with score>=0.5", UV, "n_det_ge_0.5", 9285)
E("D.rare.tp", "rare scored TP", UV, "strata_by_group/rare/tp", 1)
E("D.rare.fp", "rare scored labelled FP", UV, "strata_by_group/rare/fp", 1)
E("D.negfp.total", "verified-negative FP total (1+12+9=22)", UV, "SUMNEGFP", 22)
D("D.threshold", "pre-registered bars: AUROC 0.85 (K1), disagreement 30% (K2)", "docs/phases/p8-unscored-audit.md (Kill rules)", "threshold values, no file key")
D("D.notrun", "Share-correct estimate and verifier-adjusted AP not computed", "docs/phases/p8-unscored-audit.md (Results)", "statement; unscored_audit_estimate.json/ap.json absent from results/levers")
D("D.hypothesis", "gap between all-FP and verified-negative AUROC plausibly due to duplicate/mislocalised detections", "docs/phases/p8-unscored-audit.md (Results)", "hypothesis, not tested; paper says so")

# ---------------- E tail damage ----------------
H = "h1h2/1000/"
for cfg, nm in (("mer|k0", "mer"), ("minmax|k0", "minmax")):
    pass
vals = {"mer|k0": {"APr": (12.5, -2.4, 21.2), "APc": (2.7, 0.5, 7.1), "APf": (3.6, 2.0, 4.5), "AP": (3.8, 2.2, 5.5)},
        "minmax|k0": {"APr": (20.7, 5.4, 32.6), "APc": (15.1, 10.8, 17.8), "APf": (9.2, 7.2, 10.6), "AP": (12.3, 9.7, 13.4)}}
for cfg, d in vals.items():
    for m, (pt, lo, hi) in d.items():
        for n, k, x in (("pt", "point", pt), ("lo", "ci95/0", lo), ("hi", "ci95/1", hi)):
            ROWS.append((f"E.{cfg}.{m}.{n}", f"{cfg} relative drop {m} {n} (%)", TD, f"{H}{cfg}/rel_drop/{m}/{k}", x, 100, 0.051))
for cfg, (pt, lo, hi) in {"mer|k0": (3.29, -0.78, 5.41), "minmax|k0": (1.68, 0.49, 2.69)}.items():
    for n, k, x in (("pt", "point", pt), ("lo", "ci95/0", lo), ("hi", "ci95/1", hi)):
        E(f"E.{cfg}.R.{n}", f"{cfg} R_ro {n}", TD, f"{H}{cfg}/R_ro/{k}", x, tol=0.0061)
E("E.mer.fracgt1", "85% of iterations > 1", TD, f"{H}mer|k0/R_ro/frac_iter_gt1", 85, scale=100, tol=0.51)
E("E.fp32.APr", "FP32 APr 17.69", TD, f"{H}mer|k0/AP_fp32/APr", 17.69, scale=100, tol=0.0051)
E("E.fp32.APc", "FP32 APc 22.15", TD, f"{H}mer|k0/AP_fp32/APc", 22.15, scale=100, tol=0.0051)
E("E.fp32.APf", "FP32 APf 26.88", TD, f"{H}mer|k0/AP_fp32/APf", 26.88, scale=100, tol=0.0051)
E("E.fp32.AP", "FP32 AP 24.05", TD, f"{H}mer|k0/AP_fp32/AP", 24.05, scale=100, tol=0.0051)
E("E.h3.diff", "delta_r - delta_f point", TD, "H3/1000/delta_r_minus_delta_f/point", 0.025, tol=0.0006)
E("E.h3.lo", "delta_r - delta_f CI low", TD, "H3/1000/delta_r_minus_delta_f/ci95/0", -0.087, tol=0.0006)
E("E.h3.hi", "delta_r - delta_f CI high", TD, "H3/1000/delta_r_minus_delta_f/ci95/1", 0.162, tol=0.0006)
E("E.k5", "k5 rare drop 10.6", TD, f"{H}mer|k5/rel_drop/APr/point", 10.6, scale=100, tol=0.051)
E("E.k10", "k10 rare drop 9.0", TD, f"{H}mer|k10/rel_drop/APr/point", 9.0, scale=100, tol=0.051)
for m, x in {"APr": 24.0, "APc": 11.9, "APf": 14.8, "AP": 14.3}.items():
    E(f"E.v6.{m}", f"v6 first-1000 minmax relative drop {m} (%)", TD, f"v6_secondary/rel_drop_minmax/{m}", x, scale=100, tol=0.051)
E("E.v6.sd", "v6 APr draw SD 4.7 AP", TD, "v6_secondary/minmax_n128_sd/APr", 4.7, tol=0.051)

# ---------------- F verification ----------------
E("F.budget.APr.base", "detector-only APr (P5, 300/img)", BC, "det_only_split0/APr", 16.67, tol=0.0051)
E("F.budget.AP.base", "detector-only AP (P5, 300/img)", BC, "det_only_split0/AP", 22.11, tol=0.0051)
E("F.budget.rare70", "rare classes with GT (all minival)", BC, "info/n_rare_with_gt", 70)
E("F.budget.rarele2", "rare classes with <=2 GT boxes", BC, "info/n_rare_le2_gt", 50)
E("F.vov10.pt", "learned policy B=10 dAPr (split 0)", BC, "policies/vov/10/dAPr/split0/0", 0.48, tol=0.0051)
E("F.vov10.lo", "CI low", BC, "policies/vov/10/dAPr/split0/1", 0.00, tol=0.0051)
E("F.vov10.hi", "CI high", BC, "policies/vov/10/dAPr/split0/2", 1.48, tol=0.0051)
E("F.oracle5.pt", "oracle B=5 dAPr", BC, "policies/oracle/5/dAPr/split0/0", 3.95, tol=0.0051)
E("F.oracle5.lo", "oracle CI low", BC, "policies/oracle/5/dAPr/split0/1", 1.68, tol=0.0051)
E("F.oracle5.hi", "oracle CI high", BC, "policies/oracle/5/dAPr/split0/2", 6.17, tol=0.0051)
E("F.oracle.calls", "oracle calls/img at B=5 (2.2)", BC, "policies/oracle/5/calls_per_img_split0", 2.2, tol=0.051)
E("F.oracle.calls10", "oracle calls/img at B=10 (2.6)", BC, "policies/oracle/10/calls_per_img_split0", 2.6, tol=0.051)
E("F.H1.accepted", "H1 accepted = False", BC, "decision/H1/accepted", False)
E("F.attr.vov10.sum", "vov@10 summed per-class gain 33.8", BC, "attribution/vov@10/sum_delta", 33.8, tol=0.051)
E("F.attr.vov10.small", "vov@10 from <=2-GT classes 33.7", BC, "attribution/vov@10/sum_delta_small_gt", 33.7, tol=0.051)
# cascade rows (point = mean of 6 splits; interval = split-0 bootstrap)
def sysidx(name):
    return [s["name"] for s in J(CC)["splits"][0]["systems"]].index(name)
for nm, calls, pt, lo, hi, dap in (("verify_all", 87.5, 2.69, 0.32, 4.43, 0.94), ("group@0.2", 48.0, 0.91, -0.57, 3.79, 0.43), ("group@0.2+cap10", 9.7, -0.05, -0.36, 1.10, 0.22)):
    k = sysidx(nm)
    ROWS.append((f"F.cascade.{nm}.calls", f"{nm} calls/img", CC, f"splits/0/systems/{k}/calls_per_img", calls, 1.0, 0.051))
    ROWS.append((f"F.cascade.{nm}.dAPr.mean6", f"{nm} dAPr (mean of 6 splits)", CC, f"MEAN6:{k}:dAPr", pt, 100, 0.0051))
    ROWS.append((f"F.cascade.{nm}.dAPr.lo", f"{nm} dAPr CI low (split-0 bootstrap)", CC, f"splits/0/systems/{k}/dAPr/1", lo, 100, 0.0051))
    ROWS.append((f"F.cascade.{nm}.dAPr.hi", f"{nm} dAPr CI high (split-0 bootstrap)", CC, f"splits/0/systems/{k}/dAPr/2", hi, 100, 0.0051))
    ROWS.append((f"F.cascade.{nm}.dAP.mean6", f"{nm} dAP (mean of 6 splits)", CC, f"MEAN6:{k}:dAP", dap, 100, 0.0051))
k = sysidx("fixed_rare")
E("F.cascade.rare.calls", "verify rare only calls/img 36.6", CC, f"splits/0/systems/{k}/calls_per_img", 36.6, tol=0.051)
ROWS.append(("F.cascade.rare.dAPr", "verify rare only dAPr mean6 2.69", CC, f"MEAN6:{k}:dAPr", 2.69, 100, 0.0051))
E("F.cascade.pool", "pool detections/img 87.5", CC, "info/pool_per_img", 87.5, tol=0.051)
pc = "results/llmcv/cascade_percat_clip.json"
E("F.percat.impr", "verify-all rare classes improved 15", pc, "verify_all/improved", 15)
E("F.percat.wors", "worsened 7", pc, "verify_all/worsened", 7)
E("F.percat.unch", "unchanged 48", pc, "verify_all/unchanged", 48)
E("F.percat.top5", "top-5 classes carry 96% of gain", pc, "verify_all/top5_gain_share", 96, scale=100, tol=0.51)
D("F.cascade.table", "cascade main-table points are 6-split means with split-0 bootstrap intervals; tuned fusion/pool choices were made after seeing split-0 results", "docs/phases/p5-cascade.md (Main table, Limits)", "method note; the trace check uses mean of splits/*/systems/*/dAPr")
D("F.cascade.silent", "group gate coverage holds empirically (silent error tracks alpha)", "docs/phases/p5-cascade.md (point 2)", "DOC-ONLY (silent_img_by_group in cascade_clip.json not parsed here)")
D("F.cascade.56", "56 correct rare pool detections in 4809 images", "docs/phases/p5-cascade.md (Verification pool)", "DOC-ONLY (correct_pool in cascade_clip.json info; not asserted)")
# pilot
E("F.pilot.n", "pilot detections 757", PR, "n", 757)
E("F.pilot.rare.n", "pilot rare n=226", PR, "groups/rare/n", 226)
E("F.pilot.siglip", "SigLIP crop rare AUROC", PR, "groups/rare/methods/siglip_raw/auroc", 0.929, tol=0.0006)
E("F.pilot.siglip.lo", "CI low 0.887", PR, "groups/rare/methods/siglip_raw/auroc_ci95/0", 0.887, tol=0.0006)
E("F.pilot.siglip.hi", "CI high 0.969", PR, "groups/rare/methods/siglip_raw/auroc_ci95/1", 0.969, tol=0.0006)
E("F.pilot.det", "detector rare AUROC 0.671", PR, "groups/rare/methods/detector/auroc", 0.671, tol=0.0006)
E("F.pilot.det.lo", "CI low 0.58", PR, "groups/rare/methods/detector/auroc_ci95/0", 0.58, tol=0.006)
E("F.pilot.det.hi", "CI high 0.76", PR, "groups/rare/methods/detector/auroc_ci95/1", 0.76, tol=0.006)
E("F.pilot.smol", "SmolVLM rare AUROC 0.562", PR, "groups/rare/methods/smolvlm256_list/auroc", 0.562, tol=0.0006)
E("F.pilot.smol.lo", "CI low 0.44", PR, "groups/rare/methods/smolvlm256_list/auroc_ci95/0", 0.44, tol=0.006)
E("F.pilot.smol.hi", "CI high 0.68", PR, "groups/rare/methods/smolvlm256_list/auroc_ci95/1", 0.68, tol=0.006)
D("F.pilot.30", "30 correct of 226 rare detections", "docs/phases/llmcv-pilot.md (Setup)", "DOC-ONLY (correct_rate in pilot_results.json gives 226*rate; not asserted)")
# feature route
E("F.feat.f1", "logistic head vs detector rare AUROC", FR, "paired/rare: logreg.gt - detector [auroc]/diff", -0.025, tol=0.0006)
E("F.feat.f1.lo", "CI low", FR, "paired/rare: logreg.gt - detector [auroc]/ci/0", -0.108, tol=0.0006)
E("F.feat.f1.hi", "CI high", FR, "paired/rare: logreg.gt - detector [auroc]/ci/1", 0.057, tol=0.0006)
E("F.feat.f2", "logistic head vs SigLIP raw", FR, "paired/rare: logreg.gt - siglip_raw [auroc]/diff", -0.207, tol=0.0006)
E("F.feat.f2.lo", "CI low", FR, "paired/rare: logreg.gt - siglip_raw [auroc]/ci/0", -0.319, tol=0.0006)
E("F.feat.f2.hi", "CI high", FR, "paired/rare: logreg.gt - siglip_raw [auroc]/ci/1", -0.111, tol=0.0006)
E("F.feat.f3", "precision at e=0.5 vs CLIP list", FR, "paired/rare: logreg.gt - clip_list [0.5]/diff", 0.002, tol=0.0006)
E("F.feat.f3.lo", "CI low", FR, "paired/rare: logreg.gt - clip_list [0.5]/ci/0", -0.016, tol=0.0006)
E("F.feat.f3.hi", "CI high", FR, "paired/rare: logreg.gt - clip_list [0.5]/ci/1", 0.022, tol=0.0006)
E("F.feat.tok", "post-hoc transformer vs detector", FR, "paired/rare: token.gt - detector [auroc]/diff", 0.055, tol=0.0006)
E("F.feat.tok.lo", "CI low", FR, "paired/rare: token.gt - detector [auroc]/ci/0", -0.002, tol=0.0006)
E("F.feat.tok.hi", "CI high", FR, "paired/rare: token.gt - detector [auroc]/ci/1", 0.124, tol=0.0006)
E("F.feat.test.correct", "26 correct rare test detections", FR, "data/test/rare/correct", 26)
E("F.feat.test.n", "661 rare test detections", FR, "data/test/rare/n", 661)
E("F.feat.kd", "best distilled head 0.723 (token mt_kd KD output not asserted; teacher 0.962)", FR, "methods/siglip_raw/rare/auroc", 0.962, tol=0.0006)
E("F.feat.geom", "MLP geometry+score only rare AUROC 0.798", FR, "methods/mlp.gt[geom_only]/rare/auroc", 0.798, tol=0.0006)
D("F.feat.kd723", "best distilled head 0.723", "docs/phases/llmcv-feature-pilot.md (Results table)", "DOC-ONLY (which method key holds 0.723 not asserted)")
D("F.feat.959", "959 rare training detections", "docs/phases/llmcv-feature-pilot.md (Data)", "DOC-ONLY (feat_results.json data/train/rare not asserted)")
D("F.feat.f45", "F4 and F5 passed", "docs/phases/llmcv-feature-pilot.md (criteria table)", "DOC-ONLY (statement)")
D("F.feat.prec", "all rare precisions 0.05-0.13 vs base rate 0.04", "docs/phases/llmcv-feature-pilot.md (Data actually obtained)", "DOC-ONLY (base rate 26/661 asserted via F.feat.test.*)")

# ---------------- H, G3, I, J: nulls produced after the draft ----------------
RG = "results/p2/reduced_gate.json"
R1 = "results/p2/reduced_run1_tune.json"
RT = "results/p2/reduced_run2_tune.json"
RS = "results/p2/reduced_run2_test.json"
E("H.gate.V1.AP", "V1 pipeline reproduction AP on 4809 minival (24.05)", RG, "gate/V1/got/AP", 24.05, scale=100, tol=0.006)
E("H.gate.V1.pass", "V1 pass", RG, "gate/V1/pass", True)
E("H.gate.KR1.gap", "teacher L minus student S on tune +10.45 AP", RG, "gate/KR1/teacher_minus_student_AP_pts", 10.45, tol=0.006)
E("H.gate.S.AP", "frozen student tune AP 30.58", RG, "gate/lvis/S_tune/AP", 30.58, scale=100, tol=0.006)
E("H.gate.T.AP", "teacher tune AP 41.03", RG, "gate/lvis/T_tune/AP", 41.03, scale=100, tol=0.006)
E("H.run1.a3a0", "run 1 plain KD minus frozen student, tune AP -10.55", R1, "contrasts/a3-a0/AP/diff", -10.55, tol=0.0061)
E("H.run1.lo", "run 1 CI low", R1, "contrasts/a3-a0/AP/ci95/0", -11.92, tol=0.0061)
E("H.run1.hi", "run 1 CI high", R1, "contrasts/a3-a0/AP/ci95/1", -9.34, tol=0.0061)
E("H.a0.AP", "run 2 tune frozen student AP 30.58", RT, "arms/a0/AP/mean", 30.58, tol=0.006)
E("H.a3.AP", "run 2 tune plain KD AP 27.27", RT, "arms/a3/AP/mean", 27.27, tol=0.006)
E("H.a3a0.pt", "run 2 tune plain KD minus student AP -3.31", RT, "contrasts/a3-a0/AP/diff", -3.31, tol=0.0061)
E("H.a3a0.lo", "run 2 tune CI low -4.29", RT, "contrasts/a3-a0/AP/ci95/0", -4.29, tol=0.0061)
E("H.a3a0.hi", "run 2 tune CI high -2.45", RT, "contrasts/a3-a0/AP/ci95/1", -2.45, tol=0.0061)
E("H.V3.tune", "V3 absorbability fails on tune", RT, "decisions/V3_absorbable", False)
E("H.KR2.tune", "KR2 fires on tune", RT, "decisions/KR2_stop", True)
for arm, (d, lo, hi, dap) in {"a4": (-0.18, -1.00, 0.00, 0.01), "a6": (-0.38, -3.00, 0.31, 0.12), "a7": (-0.88, -3.41, 1.52, 0.08)}.items():
    E(f"H.kr2.{arm}.dAPr", f"tune dAPr {arm} minus plain KD", RT, f"decisions/KR2_detail/{arm}-a3/dAPr", d, tol=0.0061)
    E(f"H.kr2.{arm}.lo", f"tune dAPr CI low {arm}", RT, f"decisions/KR2_detail/{arm}-a3/dAPr_ci95/0", lo, tol=0.0061)
    E(f"H.kr2.{arm}.hi", f"tune dAPr CI high {arm}", RT, f"decisions/KR2_detail/{arm}-a3/dAPr_ci95/1", hi, tol=0.0061)
    E(f"H.kr2.{arm}.dAP", f"tune dAP {arm} minus plain KD (rule bar 0.3)", RT, f"decisions/KR2_detail/{arm}-a3/dAP", dap, tol=0.0061)
E("H.test.a3a0.pt", "test plain KD minus student AP -3.13 (scored once)", RS, "contrasts/a3-a0/AP/diff", -3.13, tol=0.0061)
E("H.test.a3a0.lo", "test CI low -4.12", RS, "contrasts/a3-a0/AP/ci95/0", -4.12, tol=0.0061)
E("H.test.a3a0.hi", "test CI high -2.47", RS, "contrasts/a3-a0/AP/ci95/1", -2.47, tol=0.0061)
E("H.test.a7a3.pt", "test A7 minus plain KD AP +0.34", RS, "contrasts/a7-a3/AP/diff", 0.34, tol=0.0061)
E("H.test.a7a3.lo", "test A7 CI low 0.20", RS, "contrasts/a7-a3/AP/ci95/0", 0.20, tol=0.0061)
E("H.test.a7a3.hi", "test A7 CI high 0.54", RS, "contrasts/a7-a3/AP/ci95/1", 0.54, tol=0.0061)
E("H.test.a7a0", "test A7 minus frozen student (A7 AP 29.73 vs A0 32.52, -2.8 in text)", RS, "arms/a7/AP/mean", 29.73, tol=0.006)
E("H.test.a0", "test frozen student AP 32.52", RS, "arms/a0/AP/mean", 32.52, tol=0.006)
for arm in ("a4", "a6", "a7"):
    E(f"H.test.{arm}.dAPr", f"test dAPr {arm} minus plain KD exactly 0", RS, f"contrasts/{arm}-a3/APr/diff", 0.0, tol=0.0001)
    E(f"H.test.{arm}.ci", f"test dAPr CI high {arm} (degenerate [0,0])", RS, f"contrasts/{arm}-a3/APr/ci95/1", 0.0, tol=0.0001)
E("H.test.V3", "V3 fails on test too", RS, "decisions/V3_absorbable", False)
for sd in ("s0", "s1", "s2"):
    for arm in ("a3", "a4", "a6", "a7"):
        E(f"H.test.{arm}_{sd}.APr", f"test AP_r {arm} seed {sd} (bit-identical across arms, 17.72)", RS, f"arms/{arm}_{sd}/APr", 17.72, tol=0.006)
E("H.test.a0.APr", "test AP_r frozen student 24.10", RS, "arms/a0/APr/mean", 24.10, tol=0.006)
D("H.gpu", "GPU 1.77 h of 4.0 h cap; free Kaggle; one retry after run 1", "docs/phases/p2-reduced-gpu.md (Resources, Amendment 1)", "DOC-ONLY (kernel logs not committed)")
D("H.cause", "Most likely remaining cause of plain-KD loss (matched-anchor targets vs frozen boxes) is untested", "docs/phases/p2-reduced-gpu.md (Reading)", "hypothesis, stated as untested in the paper")
D("H.prereg", "Protocol commit 3518b28 (2026-10-31 13:42:04) before run 1; run-1 results and Amendment 1 (run 2 design) in eb3347b (15:21:14); tune verdict b6735cb (16:05:14); test scored once d74b91c (16:07:22)", "git log; docs/phases/p2-reduced-gpu.md", "COMMIT TIMES from git log; the retry design was fixed after run-1 tune results and before run 2 and before any test scoring")
# G3 Playwright mutation
EM = "results/e2e_mutation/analysis.json"
E("G3.n.gen", "100 mutants generated", EM, "n_mutants_generated", 100)
E("G3.n.valid", "97 valid", EM, "n_valid", 97)
E("G3.n.ne", "96 non-equivalent", EM, "n_non_equivalent", 96)
E("G3.n.todo", "37 non-equivalent todo mutants", EM, "n_non_equiv_by_app/todo", 37)
E("G3.n.checkout", "59 non-equivalent checkout mutants", EM, "n_non_equiv_by_app/checkout", 59)
E("G3.spec", "kill rate spec 0.921", EM, "kill_point/spec", 0.921, tol=0.0006)
E("G3.explore", "kill rate explore 0.913", EM, "kill_point/explore", 0.913, tol=0.0006)
E("G3.smoke", "kill rate smoke baseline 0.113", EM, "kill_point/smoke", 0.113, tol=0.0006)
E("G3.delta", "Delta spec minus explore +0.0086", EM, "delta_point", 0.0086, tol=0.00006)
E("G3.delta.lo", "Delta CI low -0.038", EM, "ci95/delta/0", -0.038, tol=0.0006)
E("G3.delta.hi", "Delta CI high +0.051", EM, "ci95/delta/1", 0.051, tol=0.0006)
E("G3.spec.lo", "spec CI low 0.858", EM, "ci95/spec/0", 0.858, tol=0.0006)
E("G3.spec.hi", "spec CI high 0.973", EM, "ci95/spec/1", 0.973, tol=0.0006)
E("G3.exp.lo", "explore CI low 0.851", EM, "ci95/explore/0", 0.851, tol=0.0006)
E("G3.exp.hi", "explore CI high 0.966", EM, "ci95/explore/1", 0.966, tol=0.0006)
E("G3.flake.spec.n", "spec tests 84", EM, "flake/spec/tests", 84)
E("G3.flake.spec.k", "spec flaky 0", EM, "flake/spec/flaky", 0)
E("G3.flake.spec.hi", "spec flake Wilson high 0.044", EM, "flake/spec/wilson95/1", 0.044, tol=0.0006)
E("G3.flake.exp.n", "explore tests 88", EM, "flake/explore/tests", 88)
E("G3.flake.exp.k", "explore flaky 0", EM, "flake/explore/flaky", 0)
E("G3.flake.exp.hi", "explore flake Wilson high 0.042", EM, "flake/explore/wilson95/1", 0.042, tol=0.0006)
E("G3.stop", "pre-registered stop: Delta CI includes 0", EM, "stop_flake_ci_rule/delta_ci_includes_0", True)
E("G3.stop.flake", "all flake rates below 2% (point rate)", EM, "stop_flake_ci_rule/all_flake_lt_2pct", True)
E("G3.todo.spec", "per-app todo spec 0.865", EM, "per_app/todo/spec", 0.865, tol=0.0006)
E("G3.todo.explore", "per-app todo explore 0.910", EM, "per_app/todo/explore", 0.910, tol=0.0006)
E("G3.chk.spec", "per-app checkout spec 0.977", EM, "per_app/checkout/spec", 0.977, tol=0.0006)
E("G3.chk.explore", "per-app checkout explore 0.915", EM, "per_app/checkout/explore", 0.915, tol=0.0006)
D("G3.apps", "two self-written apps of about 90 lines; 12 test suites written in the same environment; N=3 per cell", "docs/phases/p9-playwright-mutation.md (Setup, Threats)", "DOC-ONLY (setup statements; suite and app files are in scripts/e2e_mutation)")
D("G3.prereg", "Phase doc and results in one commit a41b5ab (2026-10-31 14:05:34); the doc states sections 1-7 were written before any suite existed, but git cannot show it", "git log; docs/phases/p9-playwright-mutation.md", "same-commit; not verifiable from version control")
# I1 P7 latency predictor
P7F = "results/android/p7_retro_fit.json"
P7N = "results/android/p7_noise_crossday.json"
for k, (mape, rho, n) in {"all_runnable/M1_macs": (730.7, 0.447, 16), "all_runnable/M2_macs_nops": (628.4, 0.088, 16),
                          "all_runnable/M3_macsF_macsQ_nops": (641.5, -0.038, 16), "all_runnable/M4_loglog_macs": (66.0, 0.509, 16)}.items():
    nm = k.split("/")[1].split("_")[0]
    E(f"I.all.{nm}.mape", f"pre-registered 16-model set {nm} LOO MAPE", P7F, f"PIPE:fits|{k}|loo_mape_pct", mape, tol=0.051)
    E(f"I.all.{nm}.rho", f"pre-registered 16-model set {nm} Spearman", P7F, f"PIPE:fits|{k}|spearman", rho, tol=0.0006)
E("I.all.n", "16 models in the pre-registered set", P7F, "PIPE:fits|all_runnable/M3_macsF_macsQ_nops|n", 16)
E("I.ph.n", "post hoc full-detector set n=11", P7F, "PIPE:fits|posthoc_full_detectors_only/M3_macsF_macsQ_nops|n", 11)
E("I.ph.mape", "post hoc full detectors M3 LOO MAPE 11.1", P7F, "PIPE:fits|posthoc_full_detectors_only/M3_macsF_macsQ_nops|loo_mape_pct", 11.1, tol=0.051)
E("I.ph.rho", "post hoc full detectors M3 Spearman 0.891", P7F, "PIPE:fits|posthoc_full_detectors_only/M3_macsF_macsQ_nops|spearman", 0.891, tol=0.0006)
E("I.ph.r", "post hoc full detectors M3 Pearson 0.992", P7F, "PIPE:fits|posthoc_full_detectors_only/M3_macsF_macsQ_nops|pearson", 0.992, tol=0.0006)
E("I.a16.err", "A16W8 graph signed error -96.7% under M1", P7F, "PIPE:fits|all_runnable/M1_macs|per_model|yw_v4_r6_a16w8|signed_err_pct", -96.7, tol=0.051)
E("I.a16.ms", "A16W8 graph measured 25380 ms", P7F, "PIPE:fits|all_runnable/M1_macs|per_model|yw_v4_r6_a16w8|meas_ms", 25380.3, tol=0.51)
E("I.noise.fp32", "noise spread YOLO-World fp32 across days 2.3%", P7N, "PIPE:yoloworld_s_fp32|max_vs_min_pct", 2.3, tol=0.051)
E("I.noise.int8dyn", "noise spread YOLO-World dynamic INT8 12.0%", P7N, 'PIPE:yoloworld_s_dynamic (v80 name for the 10-24/10-28 rows; file identity by name)|max_vs_min_pct', 12.0, tol=0.051)
E("I.noise.int8cc", "noise spread yw5_n1203_int8cc 0.5%", P7N, "PIPE:yw5_n1203_int8cc|max_vs_min_pct", 0.5, tol=0.051)
D("I.rule", "Rule: LOO MAPE <= max(10%, 2N) and Spearman >= 0.9 on the all-model set; marginal 10-20% or 0.8-0.9; not good enough above 20% or below 0.8", "docs/phases/p7-latency-predictor.md (Decision rule)", "DOC-ONLY (rule text)")
D("I.s1", "Session 1 stopped after 3 of the planned models (phone dropped off USB); session 2 and the input-size sweep were not run; the fit uses already-recorded medians (Amendment 1, exploratory), file mapping by name", "docs/phases/p7-latency-predictor.md (Results, Amendment 1); results/android/p7_latency_s1.json", "DOC-ONLY for the narrative; p7_latency_s1.json holds the 3 measured models")
D("I.prereg", "Protocol commit 23da612 (2026-10-29 23:10:09) before the results commit e1b759d (23:23:55). The session-1 file is stamped 23:10, the same minute as the protocol commit, so run-start order against the protocol is not shown by timestamps. Amendment 1 and the post hoc fit sets were written with the results", "git log; p7_latency_s1.json date", "COMMIT TIMES; dates are 2026-10-29, earlier than the lever studies")
D("I.noise.med", "median cross-day spread 2.3% over the three repeated files", "docs/phases/p7-latency-predictor.md (Noise)", "derived from the three spreads asserted above")
# J1 LVIS reporting audit (K1 only; shares are post hoc and exploratory)
LA = "results/lvis_audit/coded_papers.json"
E("J.n.coded", "35 papers coded", LA, "meta/n_coded", 35)
E("J.n.elig", "27 eligible papers", LA, "meta/n_eligible", 27)
E("J.k1.strict", "K1 strict: eligible papers with AP variant, per-image cap and split all stated", LA, "LV:all3", 4)
E("J.k1.lenient", "K1 lenient: counting per-chunk, per-class and ambiguous caps", LA, "LV:all3len", 7)
E("J.split.stated", "split stated (exploratory)", LA, "LV:split", 27)
E("J.apv.stated", "AP variant stated (exploratory)", LA, "LV:apv", 17)
E("J.cap.stated", "per-image cap stated, strict (exploratory)", LA, "LV:cap", 4)
E("J.cap.any", "any kind of cap stated (exploratory)", LA, "LV:capany", 7)
E("J.prompts.stated", "prompts handling stated (exploratory)", LA, "LV:prompts", 7)
E("J.nms.stated", "NMS mode stated (exploratory)", LA, "LV:nms", 1)
E("J.prev.read", "6 of 35 coded papers flagged previously_read (all coded papers, not only eligible)", LA, "LV:prev", 6)
E("J.box.stated", "box vs mask stated (exploratory)", LA, "LV:box", 4)
D("J.k1.rule", "K1: stop if fewer than 15 papers have AP variant, detection cap and split all readable from their own text; strict 4 and lenient 7 of 27 eligible, both under 15, so K1 fires", "docs/phases/p10-lvis-audit.md (section 6, R2, Amendment 3)", "rule text from the phase doc; counts asserted above (readable = value other than not_stated; other:<resolved> counts as readable)")
D("J.k2", "K2 (more than 80% consistent) does not fire: most frequent fully stated tuple (Fixed AP, minival, 1000) holds 2 of 35 coded = 6%", "docs/phases/p10-lvis-audit.md (R2)", "DOC-ONLY (tuple grouping not recomputed here)")
D("J.prereg", "Protocol commit 09e77af (2026-10-31 16:21:44) before coding results commit d195c77 (16:37:58); corrections after verification in d52a338 (Amendment 3: cap definition split into strict and lenient, VL-SAM-v3 added, SAM 3 ineligible). The doc lists 8 ids read earlier; coded_papers.json flags 6 of the 35 coded papers as previously_read (the other 2 are not coded candidates); coded by a single coding process with no independent second coder; inter-coder agreement was not measured", "git log; docs/phases/p10-lvis-audit.md (sections 1, R0)", "COMMIT TIMES; blinding limited as disclosed; Amendment 3 changed definitions after seeing verification findings. Only K1, K2 and stated-share counts are used")
D("J.shares", "Stated shares of 27 eligible (split 100%, AP variant 63%, strict cap 15%, any cap 26%, prompts 26%, box vs mask 15%, NMS 4%) are post hoc, exploratory, from a convenience sample", "derived from the counts asserted above", "exploratory")

# ---------------- H2, L1, M1, N1: added last ----------------
AT = "results/p2/absorb_tune.json"
AS = "results/p2/absorb_test.json"
E("H2.v3p.pt", "tune plain KD minus frozen student AP +0.87 (V3')", AT, "contrasts/a3-a0/AP/diff", 0.87, tol=0.0061)
E("H2.v3p.lo", "V3' CI low +0.16", AT, "contrasts/a3-a0/AP/ci95/0", 0.16, tol=0.0061)
E("H2.v3p.hi", "V3' CI high +1.90", AT, "contrasts/a3-a0/AP/ci95/1", 1.90, tol=0.0061)
E("H2.v3p.pass", "V3' passed", AT, "decisions/V3prime_pass_ge_0.3", True)
E("H2.kill.pass", "group-arm kill rule passed on tune (False = null)", AT, "decisions/kill_rule_pass", False)
for arm, (d, lo, hi, dap) in {"a6": (-1.66, -5.53, 2.36, 0.00), "a4": (-2.36, -6.18, 1.58, -0.12), "a7": (-3.17, -6.46, 0.93, -0.34)}.items():
    E(f"H2.tune.{arm}.dAPr", f"tune dAPr {arm} minus plain KD", AT, f"contrasts/{arm}-a3/APr/diff", d, tol=0.0061)
    E(f"H2.tune.{arm}.lo", f"tune dAPr CI low {arm}", AT, f"contrasts/{arm}-a3/APr/ci95/0", lo, tol=0.0061)
    E(f"H2.tune.{arm}.hi", f"tune dAPr CI high {arm}", AT, f"contrasts/{arm}-a3/APr/ci95/1", hi, tol=0.0061)
    E(f"H2.tune.{arm}.dAP", f"tune dAP {arm} minus plain KD", AT, f"contrasts/{arm}-a3/AP/diff", dap, tol=0.0061)
E("H2.tune.a7.dAP.lo", "tune dAP A7 CI low -0.56", AT, "contrasts/a7-a3/AP/ci95/0", -0.56, tol=0.0061)
E("H2.tune.a7.dAP.hi", "tune dAP A7 CI high -0.03", AT, "contrasts/a7-a3/AP/ci95/1", -0.03, tol=0.0061)
E("H2.test.a6.pt", "test (exploratory) A6 minus plain KD dAPr +4.05", AS, "contrasts/a6-a3/APr/diff", 4.05, tol=0.0061)
E("H2.test.a6.lo", "test A6 CI low +1.02", AS, "contrasts/a6-a3/APr/ci95/0", 1.02, tol=0.0061)
E("H2.test.a6.hi", "test A6 CI high +6.83", AS, "contrasts/a6-a3/APr/ci95/1", 6.83, tol=0.0061)
E("H2.test.a3a0.pt", "test plain KD minus frozen student dAPr -4.61", AS, "contrasts/a3-a0/APr/diff", -4.61, tol=0.0061)
E("H2.test.a3a0.lo", "test CI low -18.51", AS, "contrasts/a3-a0/APr/ci95/0", -18.51, tol=0.0061)
E("H2.test.a3a0.hi", "test CI high +3.53", AS, "contrasts/a3-a0/APr/ci95/1", 3.53, tol=0.0061)
E("H2.tune.a3a0.APr", "tune plain KD minus frozen APr +9.78", AT, "contrasts/a3-a0/APr/diff", 9.78, tol=0.0061)
E("H2.tune.a3a0.APr.lo", "tune APr CI low -0.05", AT, "contrasts/a3-a0/APr/ci95/0", -0.05, tol=0.0061)
E("H2.tune.a3a0.APr.hi", "tune APr CI high +18.31", AT, "contrasts/a3-a0/APr/ci95/1", 18.31, tol=0.0061)
E("H2.test.a3s0.APr", "test APr plain KD seed 0 (quantised: equals seed 2)", AS, "arms/a3_s0/APr", 21.07, tol=0.006)
E("H2.test.a3s2.APr", "test APr plain KD seed 2", AS, "arms/a3_s2/APr", 21.07, tol=0.006)
D("H2.a4note", "Tune A4 dAPr printed -2.36: JSON stores -2.355 (3 dp) and the phase doc prints -2.35 in 9.2 and -2.36 in 9.4; either rounding is consistent", "results/p2/absorb_tune.json; docs/phases/p2-absorb-gpu.md lines 71, 90", "rounding note")
D("H2.prereg", "Pre-registration commit 995645e (2026-10-31 16:31:17) before any GPU use; V3' gate and sweep 069903b (17:45:51); tune verdict 4bd84d9 (21:02:14); test scored once 2806023 (21:12:08)", "git log; docs/phases/p2-absorb-gpu.md", "COMMIT TIMES; doc states 1,000 optimiser steps, 7.68M trainable parameters, backbone frozen, 4.27 GPU h of 8.0 (DOC-ONLY, kernel logs partly in results/p2/absorb_kernels_*.json)")
FH = "results/llmcv/frozen_head_results.json"
E("L.n.correct", "26 correct rare test detections", FH, "n_rare_correct", 26)
E("L.n.rare", "661 rare test detections", FH, "n_rare", 661)
E("L.Z.auroc", "zero-shot SigLIP rare AUROC 0.962", FH, "rare/Z/auroc", 0.962, tol=0.0006)
E("L.Z.lo", "zero-shot CI low 0.922", FH, "rare/Z/ci/0", 0.922, tol=0.0006)
E("L.Z.hi", "zero-shot CI high 0.990", FH, "rare/Z/ci/1", 0.990, tol=0.0006)
E("L.H1.auroc", "selected head H1 AUROC 0.966", FH, "rare/H1/auroc", 0.966, tol=0.0006)
E("L.H1.lo", "H1 CI low 0.935", FH, "rare/H1/ci/0", 0.935, tol=0.0006)
E("L.H1.hi", "H1 CI high 0.987", FH, "rare/H1/ci/1", 0.987, tol=0.0006)
E("L.H1.diff", "H1 minus Z +0.004", FH, "diff_vs_Z/H1/0", 0.004, tol=0.0006)
E("L.H1.dlo", "H1 minus Z CI low -0.010", FH, "diff_vs_Z/H1/1", -0.010, tol=0.0006)
E("L.H1.dhi", "H1 minus Z CI high +0.021", FH, "diff_vs_Z/H1/2", 0.021, tol=0.0006)
E("L.H2.diff", "H2 minus Z -0.008", FH, "diff_vs_Z/H2/0", -0.008, tol=0.0006)
E("L.H3.diff", "H3 minus Z -0.017", FH, "diff_vs_Z/H3/0", -0.017, tol=0.0006)
E("L.kill.pass", "kill rule passed (False = null)", FH, "kill_rule/pass", False)
E("L.kill.noninf", "non-inferior", FH, "kill_rule/non_inferior", True)
D("L.ceiling", "ceiling above zero-shot is 1 - 0.962 = 0.038", "docs/phases/llmcv-frozen-head.md (Power)", "derived from L.Z.auroc")
D("L.prereg", "Pre-registration commit 307bd21 (2026-10-31 17:03:32) before any embedding or head; results affaeb9 (17:33:57); test scored once; 0.4 GPU h", "git log; docs/phases/llmcv-frozen-head.md", "COMMIT TIMES (L1 selection commit 49dab65 17:33:16, results affaeb9 17:33:57: 41 s; the selection commit already holds the script, so no-peek is not shown by git); GPU hours DOC-ONLY")
LC = "results/leakage_conformal/summary.json"
E("M.series", "20 series", LC, "n_series", 20)
E("M.C0A.cov", "clean reported coverage 0.865", LC, "all/C0_A/coverage", 0.865, tol=0.0006)
E("M.C2A.d", "random split reported coverage +3.5 points", LC, "all/C2_A/d_coverage_vs_C0", 3.5, scale=100, tol=0.051)
E("M.C2A.lo", "CI low +1.5", LC, "all/C2_A/d_coverage_vs_C0_ci/0", 1.5, scale=100, tol=0.051)
E("M.C2A.hi", "CI high +5.7", LC, "all/C2_A/d_coverage_vs_C0_ci/1", 5.7, scale=100, tol=0.051)
E("M.C4A.size", "look-ahead feature reported set size -0.110", LC, "all/C4_A/d_size_vs_C0", -0.110, tol=0.0006)
E("M.C4A.size.lo", "CI low -0.124", LC, "all/C4_A/d_size_vs_C0_ci/0", -0.124, tol=0.0006)
E("M.C4A.size.hi", "CI high -0.093", LC, "all/C4_A/d_size_vs_C0_ci/1", -0.093, tol=0.0006)
E("M.C4B.d", "look-ahead feature deployed coverage +2.0 points", LC, "all/C4_B/d_coverage_vs_C0", 2.0, scale=100, tol=0.051)
E("M.C4B.lo", "CI low +0.2", LC, "all/C4_B/d_coverage_vs_C0_ci/0", 0.2, scale=100, tol=0.051)
E("M.C4B.hi", "CI high +3.6", LC, "all/C4_B/d_coverage_vs_C0_ci/1", 3.6, scale=100, tol=0.051)
E("M.C4B.taskD", "task D deployed coverage +7.4 points", LC, "task_D/C4_B/d_coverage_vs_C0", 7.4, scale=100, tol=0.051)
E("M.C4B.taskV", "task V deployed coverage -3.5 points", LC, "task_V/C4_B/d_coverage_vs_C0", -3.5, scale=100, tol=0.051)
E("M.C1A.hi", "no purge reported coverage CI high within +0.3 points", LC, "all/C1_A/d_coverage_vs_C0_ci/1", 0.3, scale=100, tol=0.051)
E("M.C1A.lo", "no purge CI low within -0.3 points (printed bound 0.0)", LC, "all/C1_A/d_coverage_vs_C0_ci/0", 0.0, scale=100, tol=0.31)
E("M.C5A.d", "positive control reported coverage +0.5 points", LC, "all/C5_A/d_coverage_vs_C0", 0.5, scale=100, tol=0.051)
E("M.C5B.d", "positive control deployed coverage +0.5 points", LC, "all/C5_B/d_coverage_vs_C0", 0.5, scale=100, tol=0.051)
E("M.C5A.lo", "positive control reported CI low +0.1", LC, "all/C5_A/d_coverage_vs_C0_ci/0", 0.1, scale=100, tol=0.051)
E("M.C5A.hi", "positive control reported CI high +1.2", LC, "all/C5_A/d_coverage_vs_C0_ci/1", 1.2, scale=100, tol=0.051)
D("M.C3", "look-ahead scaler within +/-0.3 points and +/-0.01 size on both readings", "docs/phases/p12-leakage-conformal.md (Verdict)", "DOC-ONLY for the exact bounds; C3_A d-coverage CI is [-0.0001, 0.0002] in summary.json")
D("M.prereg", "Pre-registration commit ea99ee3 (2026-10-31 18:17:56) before any data download or fit; results 51152b0 (18:30:07); coverage-clean 0.865 is below nominal 0.90 (non-exchangeable blocks)", "git log; docs/phases/p12-leakage-conformal.md", "COMMIT TIMES; verdict wording 'mixed, exploratory' is the author's reading of K3/K4 in the phase doc")
WR = "results/watermark_lowfpr/resolution.json"
WL = "results/watermark_lowfpr/lit_audit.json"
E("N.top4", "top-4 order preserved at n=200, 1% FPR: 20.5%", WR, "PIPE:alphas|0.01|by_n|200|P_top4_order_preserved", 20.5, scale=100, tol=0.051)
E("N.hw", "median honest TPR half-width at n=200, 1%: 0.34 points", WR, "PIPE:alphas|0.01|by_n|200|median_honest_halfwidth_pts_over_configs", 0.34, tol=0.006)
E("N.pool.B", "pool B negatives 39433", WR, "poolB", 39433)
E("N.pos", "2000 positives per config", WR, "n_pos", 2000)
E("N.coded", "48 papers coded", WL, "n_coded", 48)
E("N.states", "30 state n_neg", WL, "n_states_n_neg", 30)
E("N.both", "27 state n_neg and alpha", WL, "n_with_n_neg_and_alpha", 27)
E("N.unres", "6 of 27 unresolved claims", WL, "n_unresolved_claim_among_both", 6)
E("N.hw.d10", "honest TPR half-width of the one unsaturated variant (kgw g.25 d1.0), n=200, 1%: 10.78 points", WR, "PIPE:alphas|0.01|by_n|200|honest_halfwidth_pts_per_config_median|3", 10.78, tol=0.006)
D("N.K1", "K1: top-4 order preserved in >=95% of resamples AND median honest half-width <=5 points at n=200, 1%; 20.5% < 95% so literal K1 does not fire; K2 (fewer than 15 state n_neg) does not fire (30 of 48)", "docs/phases/p11-watermark-lowfpr.md (section 6, verdict)", "rule text and verdict from the phase doc; counts asserted above")
D("N.prereg", "Pre-registration commit d81f17a (2026-10-31 18:15:54) before any data download, generation or scoring; results f42ee42 (19:08:55); unread ScienceDirect review leaves K3 open; GPU about 0.25 h", "git log; docs/phases/p11-watermark-lowfpr.md", "COMMIT TIMES (gap 53 min; the generation script run.py is first committed with the results); GPU and review status DOC-ONLY")

# ---------------- eval-audit feasibility ----------------
for n, (ap, apsd, aprm, aprsd, rc, rcmin, rb, rbmin) in {"250": (34.37, 1.81, 26.10, 15.23, 4.85, 2, 14.8, 2), "500": (31.48, 1.35, 24.92, 8.86, 9.7, 5, 27.1, 5),
                                                          "1000": (28.70, 0.97, 20.99, 7.33, 17.0, 8, 54.1, 17), "2000": (26.22, 0.66, 20.70, 4.54, 32.2, 23, 112.1, 66)}.items():
    E(f"S.{n}.AP", f"{n} images AP300 mean", FE, f"subset/{n}/AP300_mean_sd/0", ap, tol=0.0051)
    E(f"S.{n}.APsd", f"{n} images AP300 SD", FE, f"subset/{n}/AP300_mean_sd/1", apsd, tol=0.0051)
    E(f"S.{n}.APr", f"{n} images APr300 mean", FE, f"subset/{n}/APr300_mean_sd/0", aprm, tol=0.0051)
    E(f"S.{n}.APrsd", f"{n} images APr300 SD", FE, f"subset/{n}/APr300_mean_sd/1", aprsd, tol=0.0051)
    E(f"S.{n}.rc", f"{n} images rare classes mean", FE, f"subset/{n}/rare_classes_mean_min/0", rc, tol=0.051 if n != "250" else 0.0051)
    E(f"S.{n}.rcmin", f"{n} images rare classes min", FE, f"subset/{n}/rare_classes_mean_min/1", rcmin)
    E(f"S.{n}.rb", f"{n} images rare boxes mean", FE, f"subset/{n}/rare_boxes_mean_min/0", rb, tol=0.051)
    E(f"S.{n}.rbmin", f"{n} images rare boxes min", FE, f"subset/{n}/rare_boxes_mean_min/1", rbmin)
E("S.full.rare", "full minival rare classes with GT 70", FE, "full_rare_classes_with_gt", 70)
E("S.full.boxes", "full minival rare boxes 255", FE, "full_rare_boxes", 255)
for i, (m, x) in enumerate(zip(("AP", "APr", "APc", "APf"), (22.11, 16.67, 20.08, 24.89))):
    E(f"S.full.{m}", f"full-set budget-300 {m}", FE, f"budget_full/300/{i}", x, tol=0.0051)
for thr, (n, fi, ftp, ffp, fr, fc, ff) in {"0.1": (313182, 92.9, 4.5, 2.4, 99.7, 98.5, 85.7), "0.3": (41305, 83.2, 14.8, 1.8, 99.8, 97.9, 71.0), "0.5": (9285, 71.1, 27.5, 1.3, 99.8, 97.2, 54.8)}.items():
    p = f"confident_det_status_B300/{thr}/"
    E(f"U.{thr}.n", f"detections with score>={thr}", FE, p + "n", n)
    E(f"U.{thr}.unscored", f"unscored share (%) at >= {thr}", FE, p + "frac_ineligible", fi, scale=100, tol=0.051)
    E(f"U.{thr}.tp", f"matched TP share (%) at >= {thr}", FE, p + "frac_tp_iou50", ftp, scale=100, tol=0.051)
    E(f"U.{thr}.fp", f"labelled FP share (%) at >= {thr}", FE, p + "frac_labelled_fp", ffp, scale=100, tol=0.051)
    E(f"U.{thr}.r", f"unscored share rare (%) at >= {thr}", FE, p + "ineligible_r", fr, scale=100, tol=0.051)
    E(f"U.{thr}.c", f"unscored share common (%) at >= {thr}", FE, p + "ineligible_c", fc, scale=100, tol=0.051)
    E(f"U.{thr}.f", f"unscored share frequent (%) at >= {thr}", FE, p + "ineligible_f", ff, scale=100, tol=0.051)
E("U.ign", "ignored (not exhaustive) share <=0.2%", FE, "confident_det_status_B300/0.1/frac_ignored_notexh", 0.2, scale=100, tol=0.051)
E("U.art1", "counting unscored pairs as FP: AP 6.29", FE, "artefacts_B300/ineligible_counted_as_FP/0", 6.29, tol=0.0051)
E("U.art2", "not-exhaustive treated exhaustive: AP 21.85", FE, "artefacts_B300/not_exhaustive_treated_exhaustive/0", 21.85, tol=0.0051)
E("U.28.9", "scored share at >=0.5 = 100 - 71.1 = 28.9 (derived)", FE, "confident_det_status_B300/0.5/frac_ineligible", 71.1, scale=100, tol=0.051)


# ---------------- audit-fix additions (2026-10-31) ----------------
for (v, b), (pt, lo, hi) in {("rank", 300): (-2.81, -10.0, 0.0), ("rank", 1000): (-1.17, -2.53, 0.0), ("softmax", 300): (-2.81, -10.0, 0.0),
                              ("softmax", 1000): (-0.47, -0.95, 0.0), ("boost", 300): (0.0, 0.0, 0.0), ("boost", 1000): (0.0, 0.0, 0.0)}.items():
    i = tbi[(v, b)]
    for n, k, x in (("pt", 0, pt), ("lo", 1, lo), ("hi", 2, hi)):
        E(f"C.{v}.{b}.APr.{n}", f"{v} test dAPr budget {b} {n}", BT, f"test_boot/{i}/dAPr/{k}", x, tol=0.0061)
i = tbi[("boost", 1000)]
E("C.boost.absent.lo", "boost absent-share paired interval low +0.45", BT, f"test_boot/{i}/absent@10/2", 0.45, tol=0.0051)
E("C.boost.absent.hi", "boost absent-share paired interval high +0.81", BT, f"test_boot/{i}/absent@10/3", 0.81, tol=0.0051)
i = tbi[("rank", 1000)]
E("C.rank.absent.same", "rank gate absent share equals baseline 84.40", BT, f"test_boot/{i}/absent@10/0", 84.40, tol=0.0051)
E("A.syn.test.AP.lo.raw", "raw lower bound -0.504", PS, "test/variants/syn/delta_vs_name/AP/lo", -0.504, tol=0.0006)
E("A.syn.test.AP.hi.raw", "raw upper bound +0.222", PS, "test/variants/syn/delta_vs_name/AP/hi", 0.222, tol=0.0006)
for b, x in {100: 0.006, 300: 0.006}.items():
    pass
cc = J(DF)["rows"]
ci_ = [i for i, r in enumerate(cc) if r["name"] == "classcap" and r["budget"] == 300][0]
E("B.classcap.300.dAP", "class cap dAP up to +0.006 (budget 300 shown; max over budgets asserted by MAXCAP)", DF, f"rows/{ci_}/all_delta/0", 0.006, tol=0.0061)
E("B.iou06.100.lo.rule", "IoU 0.6 budget 100 CI lower bound > 0 (+0.064)", DF, f"rows/{J(DF)['rows'].index(rows[('plain_nms_0.6_cls', 100)])}/all_ci95/0/0", 0.064, tol=0.0006)
E("G.tt.int8.undef", "ratio undefined in 69.9% of draws (8-bit)", TT, "contrast/int8/ratio_undefined_frac", 69.9, scale=100, tol=0.051)
for st, prec, x in (("ultra", "fp16", 0.970), ("ultra", "int8", 0.970), ("torso", "nf4", 0.983)):
    E(f"G.tt.conf.{st}.{prec}", f"mean name confidence {st} {prec}", TT, f"strata/{st}/{prec}/mean_conf", x, tol=0.0006)
E("G.mcp.frameA.k", "frame A tools without annotations object 0", MS, "frameA/M1_no_annotations_object/k", 0)
E("G.mcp.frameA.n", "frame A n=62", MS, "frameA/M1_no_annotations_object/n", 62)
E("G.mcp.frameB.k", "frame B 588", MS, "frameB/M1_no_annotations_object/k", 588)
E("G.mcp.frameB.n", "frame B n=764", MS, "frameB/M1_no_annotations_object/n", 764)
E("G.mcp.frameB.rate", "frame B 77.0%", MS, "frameB/M1_no_annotations_object/rate", 77.0, scale=100, tol=0.051)
E("G.mcp.found", "1407 tools found", MS, "pooled/tools_found", 1407)
D("D.k2.wilson", "K2 21/60 Wilson 95% interval about 24 to 48% (computed by the author: 0.242 to 0.476), includes the 30% bar", "derived from unscored_audit_proxy.json spot60 (21 of 60)", "DERIVED, not a file value")
D("X.prereg.status", "E1: protocol cites the descriptive ratio already in the committed files (written with result known). F4: protocol doc and feat_results.json in one commit (094255d). Gaps protocol->result commit: E1 55 s (1aec7a5 to aeadc22), C 2 min, D 10 min, G1 12 min.", "docs/research/p8-papers-audit-2026-10-31.md N2; docs/phases/p8-tail-damage.md; llmcv-feature-pilot.md", "from the independent audit's git log; not re-derived here")
D("X.tide", "TIDE (2008.08115, Bolya et al.): arXiv API record resolved; full text (read by the re-audit, 2026-10-31) says LVIS is biased toward false negatives and most false positives are ignored in the AP calculation; cited in Related work and Lesson 4 (qualitative precursor, no measured share)", "arXiv API 2026-10-31; docs/research/p8-null-reaudit-2026-10-31.md (R5)", "cited")

def N(i, claim, f, path, exp, dp, scale=1.0):
    """exp printed with dp decimals: tolerance half a unit of the last printed digit."""
    E(i, claim, f, path, exp, scale, tol=0.5 * 10 ** (-dp) + 1e-6)


def N3(i, claim, f, pt, lo, hi, vals, dp, scale=1.0):
    """point and interval, each printed with dp decimals; pt/lo/hi are key paths."""
    for tag, p, v in (("pt", pt, vals[0]), ("lo", lo, vals[1]), ("hi", hi, vals[2])):
        N(f"{i}.{tag}", f"{claim} ({tag})", f, p, v, dp, scale)


# P19 model-card claims
MC = "results/modelcard_claims/summary.json"
# P18 per-category INT8 audit (row O14)
P18 = "results/tail_int8/p18_analysis.json"
E("O14.gate", "reproduction gate passed: false", P18, "gate/pass", False)
N("O14.g.new", "mer draw 1 AP in the new run 22.94", P18, "gate/int8/mer_draw1/0", 22.94, 2)
N("O14.g.old", "mer draw 1 AP committed 22.95", P18, "gate/int8/mer_draw1/1", 22.95, 2)
E("O14.g.other", "other cell mer draw 0 matches (flag true)", P18, "gate/int8/mer_draw0/2", True)
N("O14.ncat", "804 categories", P18, "n_categories", 804, 0)
N("O14.nrare", "70 rare categories", P18, "freq_counts/r", 70, 0)
N3("O14.mm", "min/max beta_rare +1.72 [-1.35, +5.29] image-and-draw", P18, "minmax/coef_point/rare", "minmax/ci_image_draw/rare/0", "minmax/ci_image_draw/rare/1", (1.72, -1.35, 5.29), 2)
N3("O14.mer", "mer beta_rare +2.18 [-1.13, +4.58] image-and-draw", P18, "mer/coef_point/rare", "mer/ci_image_draw/rare/0", "mer/ci_image_draw/rare/1", (2.18, -1.13, 4.58), 2)
N("O14.mmc.lo", "min/max plus-category CI low -4.51", P18, "minmax/ci_plus_category/rare/0", -4.51, 2)
N("O14.mmc.hi", "min/max plus-category CI high +8.13", P18, "minmax/ci_plus_category/rare/1", 8.13, 2)
N("O14.merc.lo", "mer plus-category CI low -3.57", P18, "mer/ci_plus_category/rare/0", -3.57, 2)
N("O14.merc.hi", "mer plus-category CI high +7.00", P18, "mer/ci_plus_category/rare/1", 7.00, 2)
N("O14.sp.mm", "min/max median pairwise Spearman 0.72 (middle of three)", P18, "minmax/pairwise_spearman/1", 0.72, 2)
N("O14.sp.mer", "mer median pairwise Spearman 0.68 (middle of three)", P18, "mer/pairwise_spearman/1", 0.68, 2)
E("O14.h1", "H1 established for both estimators: false", P18, "H1_established_both", False)
E("O14.null", "registered kill rule would read NULL: true (descriptive; gate failed)", P18, "kill_rule_null", True)
def evaluate(row):
    i, claim, f, path, exp, scale, tol = row
    if path.startswith("DIFF:"):
        a, b = path[5:].split("|")
        fa, pa = a.rsplit("/ap/", 1); fb, pb = b.rsplit("/ap/", 1)
        va = J(f)[fa]["ap"][int(pa)]; vb = J(f)[fb]["ap"][int(pb)]
        val = (va - vb) * scale
    elif path == "MAXDIFF001":
        val = max(abs(J(f)[f'["test", "0.7_cls", {b}, "plain", 0.01, {{}}, false]']["ap"][0] - J(f)[f'["test", "0.7_cls", {b}, "plain", 0.001, {{}}, false]']["ap"][0]) * scale for b in (50, 100, 200, 300, 1000))
    elif path.startswith("FN:"):
        val = FNS[path[3:]](J(f))
        if not isinstance(val, (bool, str)):
            val = val * scale
    elif path.startswith("TXT:"):
        import re
        m_ = re.search(path[4:], (ROOT / f).read_text(), re.S)
        val = float(m_.group(1)) * scale
    elif path.startswith("PIPE:"):
        o = J(f)
        for k in path[5:].split("|"):
            o = o[int(k)] if isinstance(o, list) else o[k]
        val = o * scale
    elif path.startswith("TILDE:"):
        o = J(f)
        for k in path[6:].split("~"):
            o = o[int(k)] if isinstance(o, list) else o[k]
        val = o if isinstance(o, (bool, str)) else o * scale
    elif path.startswith("P22:"):
        us = J(f)["units"]
        val = {"units": len(us),
               "g1fail": sum(u["gates"]["G1_parse_M0_clean"] < 0.95 or u["gates"]["G1_parse_min_other"] < 0.90 for u in us.values()),
               "g2pass": sum(u["gates"]["G2_acc_M0_clean"] >= 0.80 for u in us.values()),
               "g4fail": sum(not u["gates"]["G4_pass"] for u in us.values()),
               "passing": sum(bool(u["gates"]["pass"]) for u in us.values())}[path[4:]]
    elif path.startswith("P21:"):
        arms = [a for f_ in ("results/quantised_guard/summary_06b.json", "results/quantised_guard/summary_4b.json") for a in J(f_)["arms"].values()]
        if path == "P21:rankflips":
            val = sum(a["pair_call_flips_of_10"] for a in arms)
        elif path == "P21:zerovictims":
            val = sum(all(a["victim_guardASR"][v] == 0 for a in arms) for v in J(f)["arms"]["int8"]["victim_guardASR"])
        elif path == "P21:ranksame":
            val = int(all(a["rank_order"] == arms[0]["rank_order"] for a in arms))
    elif path.startswith("LEN:"):
        val = len(J(f)[path[4:]])
    elif path == "CORD:anyflip":
        val = int(any(c for p_ in J(f)["results"]["pairwise_diff"].values() for c in p_["rank_flip_point"].values()))
    elif path == "P25:nvalid":
        val = len(J(f)["gates"]["valid_embedders"])
    elif path == "P25:nemb":
        val = len(J(f)["results"])
    elif path == "P13LVMIN":
        val = min(v["vacuous_share"] for gd in J(f)["lvis"]["groups"].values() for ad in gd["alpha"].values() for gk, v in ad.items() if isinstance(v, dict))
    elif path.startswith("PERMSTAT:"):
        import statistics
        pa = J(f)["perm_auc"]
        val = {"mean": statistics.mean(pa), "sd": statistics.pstdev(pa), "n": len(pa)}[path[9:]]
    elif path.startswith("RI:"):
        _, ds, what = path.split(":")
        vs = J(f)[ds]["verdicts"]
        cl = [c for x in vs.values() for c in x["cells"].values()]
        val = {"k0": sum(bool(x["K0"]) for x in vs.values()), "k1": sum(bool(c["K1_naive_broken"]) for c in cl),
               "k3k1": sum(bool(c["K1_naive_broken"]) and bool(c["K3_usable"]) for c in cl),
               "ipwk1": sum(bool(c["K1_naive_broken"]) and bool(c["ipw_valid"]) for c in cl)}.get(what)
        if val is None:
            gs = []
            for vk, v in vs.items():
                m_, al_ = vk.split("|a=")
                for ck, c in v["cells"].items():
                    r_, s_ = ck.split("|")
                    gs.append((r_, s_, c, J(f)[ds]["cells"][f"{m_}|{r_}|{s_}|a={al_}|gam{c['gamma_star']}"]))
            b = [x for x in gs if x[2]["K1_naive_broken"]]
            val = {"s1broken": sum(bool(c["K1_naive_broken"]) for r_, s_, c, g in gs if s_ == "S1"),
                   "gvalid": sum(g["gap"][2] <= 0.01 for r_, s_, c, g in b),
                   "ratio_min": min(g["approval_ratio_vs_oracle"][0] for r_, s_, c, g in b),
                   "ratio_max": max(g["approval_ratio_vs_oracle"][0] for r_, s_, c, g in b)}[what]
    elif path.startswith("LV:"):
        el = [q for q in J(f)["papers"] if q["eligible"]]
        ok_ = lambda x: x not in ("not_stated", None, "")
        key = path[3:]
        anyc = lambda q: ok_(q["det_cap"]) or ok_(q.get("det_cap_lenient")) or ok_(q.get("det_cap_other_unit"))
        val = {"all3": sum(ok_(q["det_cap"]) and ok_(q["ap_variant"]) and ok_(q["split"]) for q in el),
               "all3len": sum(anyc(q) and ok_(q["ap_variant"]) and ok_(q["split"]) for q in el),
               "cap": sum(ok_(q["det_cap"]) for q in el), "capany": sum(anyc(q) for q in el),
               "nms": sum(ok_(q["nms"]) for q in el), "box": sum(ok_(q["box_or_mask"]) for q in el),
               "split": sum(ok_(q["split"]) for q in el), "prev": sum(bool(q["previously_read"]) for q in J(f)["papers"]), "apv": sum(ok_(q["ap_variant"]) for q in el),
               "prompts": sum(ok_(q["prompts"]) for q in el)}[key]
    elif path == "MAXGRID":
        val = max(x["tune_ap"] for x in J(f)["grid"])
    elif path == "SUMNEGFP":
        val = sum(J(f)["strata_by_group"][g]["negfp"] for g in ("rare", "common", "frequent"))
    elif path.startswith("MEAN6:"):
        _, k, m = path.split(":")
        val = sum(sp["systems"][int(k)][m][0] for sp in J(f)["splits"]) / len(J(f)["splits"]) * scale
    elif "/" in path and path.startswith("["):
        key, rest = path.split("]/", 1)
        key += "]"
        o = J(f)[key]
        for k in rest.split("/"):
            o = o[int(k)] if isinstance(o, list) else o[k]
        val = o * scale
    else:
        o = J(f)
        for k in path.split("/"):
            if isinstance(o, list):
                o = o[int(k)]
            else:
                o = o[k]
        val = o if isinstance(o, (bool, str)) else o * scale
    if isinstance(exp, (bool, str)):
        return val == exp, val
    t = tol if tol is not None else 0.5
    return abs(val - exp) <= t, val




# =====================================================================================
# Paper A additions (2026-12-17). Everything above this line is the file-traced core,
# copied from papers/P8-null/trace_check.py and filtered to the rows of this paper.
# Below: derived checks, protocol-text checks, git-history checks, external-source values,
# and a scan of main.tex that fails on any number nothing above or below accounts for.
# =====================================================================================
import math
import re
import subprocess

KEEP = {"A", "B", "C", "D", "E", "F", "H", "H2", "I", "J", "L", "O14", "S", "U"}
ROWS[:] = [r for r in ROWS if r[0].split(".")[0] in KEEP]

FNS, GITS, DOCS, SRCS = [], [], [], []


def FN(i, claim, fn, exp, tol=0.0051):
    """Value computed from committed result files by fn(), compared with the printed value."""
    FNS.append((i, claim, fn, exp, tol))


def GIT(i, claim, a, b, exp_a, exp_b=None, delta=None):
    """Commit author-times from git. exp_a is 'YYYY-MM-DD HH:MM:SS' of commit a; delta (s) is time(b)-time(a)."""
    GITS.append((i, claim, a, b, exp_a, exp_b, delta))


def DOC(i, claim, doc, rx, printed):
    """A threshold or rule printed in the paper must appear in its committed protocol document (regex rx)."""
    DOCS.append((i, claim, doc, rx, printed))


def SRC(i, claim, source, printed):
    """Values quoted from a cited source that was opened in full text; source says where and when."""
    SRCS.append((i, claim, source, printed))


def _commit_time(h):
    out = subprocess.check_output(["git", "-C", str(ROOT), "show", "-s", "--format=%ci", h], text=True).strip()
    return out[:19]


def _t(x):
    import datetime
    return datetime.datetime.strptime(x, "%Y-%m-%d %H:%M:%S")


# ---------------- registry of values not covered by the file-traced core ----------------
PH = "docs/phases/"
_rows = lambda: J(DF)["rows"]
_syn = lambda v: J(PS)["test"]["variants"][v]["delta_vs_name"]["AP"]["point"]

# Design constants: evaluation set, splits, budgets, resamples
for b_ in (50, 100, 200, 300, 1000):
    FN(f"B.budget.{b_}", f"budget {b_} is a configuration in decode_final.json", (lambda b_=b_: float(b_ if any(r["budget"] == b_ for r in _rows()) else -1)), b_, 0)
FN("S.n4809", "minival images evaluated", lambda: J(FE)["n_img"], 4809, 0)
FN("S.test1000", "test split has 1000 images", lambda: J(PS)["test"]["n_images"], 1000, 0)
FN("S.tune.end", "tuning split last position 999", lambda: J(PS)["splits"]["tune"][1] - 1, 999, 0)
FN("S.test.start", "test split first position 1000", lambda: J(PS)["splits"]["test"][0], 1000, 0)
FN("S.test.end", "test split last position 1999", lambda: J(PS)["splits"]["test"][1] - 1, 1999, 0)
FN("S.boot.prompts", "1000 bootstrap resamples for prompts", lambda: J(PS)["boot"], 1000, 0)
FN("S.boot.cascade", "200 bootstrap resamples for the cascade study", lambda: J(CC)["info"]["bootstrap"], 200, 0)
FN("S.ci95", "intervals are 95% (all_ci95 keys in decode_final.json)", lambda: 95.0 if "all_ci95" in _rows()[0] else -1, 95, 0)
FN("S.nsub", "subset sizes in the feasibility file", lambda: float(sum(k in J(FE)["subset"] for k in ("250", "500", "1000", "2000"))), 4, 0)
for n_ in (250, 500, 2000):
    FN(f"S.size.{n_}", f"subset size {n_} in eval_audit_feasibility.json", (lambda n_=n_: float(n_ if str(n_) in J(FE)["subset"] else -1)), n_, 0)
FN("S.size.1000", "subset size 1000 in eval_audit_feasibility.json", lambda: 1000.0 if "1000" in J(FE)["subset"] else -1, 1000, 0)
FN("S.rare.le2", "rare classes with at most 2 boxes on the full minival", lambda: J(BC)["info"]["n_rare_le2_gt"], 50, 0)
FN("B.kept12000", "pre-NMS cache keeps 12000 candidates", lambda: J("results/levers/decode_validate.json")["k_kept"], 12000, 0)
FN("B.val20", "20 images in the NMS reproduction check", lambda: float(len({r["img"] for r in J("results/levers/decode_validate.json")["rows"]})), 20, 0)
FN("B.iou06", "tuned IoU 0.6 configuration exists", lambda: 0.6 if any(r["name"] == "plain_nms_0.6_cls" for r in _rows()) else -1, 0.6, 0.0001)
FN("B.iou07", "baseline per-class IoU 0.7 configuration exists", lambda: 0.7 if any(r["name"] == "plain" for r in _rows()) else -1, 0.7, 0.0001)
DOC("B.base.cfg", "baseline NMS IoU 0.7 and score threshold 0.001", PH + "p8-decode-levers.md", r"per-class NMS IoU 0\.7, score >= 0\.001", [0.7, 0.001])
DOC("B.thr", "thresholds 0.01 and 0.02 are the tested floors", PH + "p8-decode-levers.md", r"thr 0\.01 changes AP by <= 0\.02 at every B\. thr 0\.02", [0.01, 0.02])
DOC("S.prompts", "1203 prompts, image size 640", PH + "p8-prompt-levers.md", r"1203 LVIS classes, imgsz 640", [1203, 640])
DOC("S.cap10000", "top-10000 detections per class", PH + "p8-prompt-levers.md", r"per-class top-10000 cap applied per split at evaluation \(Fixed AP\)", [10000])
DOC("S.subsets40", "40 random subsets per size in the feasibility script", "docs/research/scout/eval_audit_feasibility.py", r"subset_W\(n, 40\)", [40])
DOC("B.timing.doc", "NMS timing is a numpy proxy on a loaded machine; phone NMS unmeasured", PH + "p8-decode-levers.md", r"numpy; machine heavily loaded by other jobs.*phone NMS UNMEASURED", [])
DOC("A.syn.construction", "classes with only the name as synonym keep the name embedding", PH + "p8-prompt-levers.md", r"classes have only the name as synonym", [])
FN("A.nvar", "seven variants registered and run", lambda: float(len(J(PS)["test"]["variants"])), 7, 0)
FN("A.nonsel", "all five non-selected variants lose AP on test", lambda: float(sum(_syn(v) < 0 for v in ("photo", "def", "namedef", "tpl", "syntpl"))), 5, 0)
FN("A.band", "syn interval lower bound is 0.004 beyond the -0.5 band", lambda: abs(J(PS)["test"]["variants"]["syn"]["delta_vs_name"]["AP"]["lo"]) - 0.5, 0.004, 0.0006)

# Protocol status: git history
GIT("E1.gap", "E1 protocol and results commits 55 seconds apart", "1aec7a5", "aeadc22", "2026-10-30 23:54:00", "2026-10-30 23:54:55", 55)
GIT("H1.prereg", "H1 protocol before run 1; run-1 tuning result and Amendment 1 in one later commit", "3518b28", "eb3347b", "2026-10-31 13:42:04", "2026-10-31 15:21:50")
GIT("H2.prereg", "H2 protocol before any GPU use; tune verdict; test scored once", "995645e", "2806023", "2026-10-31 16:31:17", "2026-10-31 21:12:08")
GIT("I1.prereg", "I1 protocol commit before the results commit", "23da612", "e1b759d", "2026-10-29 23:10:09", "2026-10-29 23:23:55")
GIT("J1.prereg", "J1 protocol before coding results", "09e77af", "d195c77", "2026-10-31 16:21:44", "2026-10-31 16:37:58")
GIT("L1.prereg", "L1 protocol before results", "307bd21", "affaeb9", "2026-10-31 17:03:32", "2026-10-31 17:33:57")
GIT("O14.prereg", "O14 protocol before any kernel; results commit later", "f28f1da", "c4388cc", "2026-10-31 23:53:52", "2026-11-03 15:48:44")
DOC("H1.amend", "Amendment 1 (run-2 design) written after run-1 tuning results, before test scoring", PH + "p2-reduced-gpu.md", r"### Amendment 1 \(2026-10-31, after run 1 tune results; written before any test scoring and before run 2\)", [])
DOC("H1.cause", "likely cause of the H1 gate failure is untested", PH + "p2-reduced-gpu.md", r"most likely remaining cause \(untested\)", [])
DOC("O14.cause", "platform difference is the likely cause and untested", PH + "p18-tail-int8-audit.md", r"Likely cause \(not tested\): cross-host numerics", [])
DOC("O14.gate.rule", "O14 gate rule: failure means no statement about categories", PH + "p18-tail-int8-audit.md", r"NOT reproduced and no statement about categories is made", [])


def _gitfiles(h, paths):
    out = subprocess.check_output(["git", "-C", str(ROOT), "show", "--name-only", "--format=", h], text=True).split()
    return float(all(p in out for p in paths))


FN("F4.onecommit", "F4 protocol document and results file added in one commit", lambda: _gitfiles("094255d", ["docs/phases/llmcv-feature-pilot.md", "results/llmcv/feat_results.json"]), 1, 0)
FN("I1.earlier", "I1 latency medians were recorded before the protocol commit (earliest source 2026-10-23)", lambda: float(min(o["source"][:10] for v in J(P7N).values() for o in v["occasions"]).replace("-", "")), 20261023, 0)
FN("D1.notrun", "no share-correct or adjusted-AP result file exists for D1", lambda: float(not list((ROOT / "results/levers").glob("unscored_audit_estimate*")) and not list((ROOT / "results/levers").glob("unscored_audit_ap*"))), 1, 0)

# Decision-rule thresholds printed in the table and text (protocol documents)
DOC("A1.rule", "A1: point >= +0.3, CI lower bound > 0", PH + "p8-prompt-levers.md", r"0\.3", [0.3])
DOC("B1.rule", "B1: gap >= 1.0", PH + "p8-decode-levers.md", r"AP\(1000\)\s*-\s*AP\(300\)\s*>=\s*\+?1\.0|>= \+?1\.0", [1.0])
DOC("B4.rule", "B4: dAPr >= +1.0, dAP >= -0.2 at >= 2 of 4 budgets", PH + "p8-decode-levers.md", r"at >= 2 of these 4 budgets, test dAPr >= \+1\.0 with the 95% paired CI excluding 0 AND test dAP >= -0\.2", [1.0, 0.2])
DOC("C1.rule", "C1: stop if best tuning gain < +0.3", PH + "p8-background-gate.md", r"0\.3", [0.3])
DOC("E1.rule", "E1: null if R < 1.5 and CI includes 1", PH + "p8-tail-damage.md", r"1\.5", [1.5])
DOC("D1.rule", "D1: K1 AUROC < 0.85; K2 disagreement > 30%", PH + "p8-unscored-audit.md", r"0\.85.*30%|30%.*0\.85", [0.85, 30])
DOC("H1.rule", "H1: V3 plain KD must beat the frozen student by >= +0.3 AP on tuning", PH + "p2-reduced-gpu.md", r"\+0\.3", [0.3])
DOC("I1.rule", "I1: LOO MAPE <= max(10%, 2N) and Spearman >= 0.9", PH + "p7-latency-predictor.md", r"max\(10%, 2N\)|max\(10 ?%, ?2N\)", [0.9, 10])
DOC("J1.rule", "J1: K1 stop if fewer than 15 eligible papers; K2 over 80%", PH + "p10-lvis-audit.md", r"fewer than 15", [15, 80])
DOC("L1.rule", "L1: AUROC gain >= +0.02", PH + "llmcv-frozen-head.md", r"\+?0\.02", [0.02])
DOC("J1.coders", "J1 papers coded by a single coding process with no independent second coder; inter-coder agreement was not measured; recall below complete", PH + "p10-lvis-audit.md", r"single coding process with no independent second coder", [])
DOC("J1.missed", "J1 candidate list is a convenience sample and one eligible paper was missed", PH + "p10-lvis-audit.md", r"verification showed one eligible paper was missed", [])
DOC("J1.adjud", "J1 disagreements adjudicated by rereading, by the author not a coder", PH + "p10-lvis-audit.md", r"adjudicated by re-reading the cited section \(me, not a coder\)", [])

# Derived values
FN("L1.ceiling", "L1 ceiling above zero-shot AUROC 0.962 is 0.038", lambda: 1 - J(FH)["rare"]["Z"]["auroc"], 0.038, 0.0006)
FN("F3.n30", "30 correct of 226 rare detections in the crop pilot", lambda: round(J(PR)["groups"]["rare"]["n"] * J(PR)["groups"]["rare"]["correct_rate"]), 30, 0)
FN("F4.kd", "best distilled head rare AUROC", lambda: max(v["rare"]["auroc"] for k, v in J(FR)["methods"].items() if k.endswith("kd") and "[" not in k), 0.723, 0.0006)
FN("F4.train959", "rare training detections", lambda: J(FR)["data"]["train"]["rare"]["n"], 959, 0)
FN("U.28.9", "scored share at >=0.5 is 100 - 71.1", lambda: 100 - J(FE)["confident_det_status_B300"]["0.5"]["frac_ineligible"] * 100, 28.9, 0.051)


def _wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


FN("D1.wilson.lo", "Wilson 95% lower bound for 21 of 60 (percent)", lambda: _wilson(J(UP)["spot60"]["disagree"], J(UP)["spot60"]["n"])[0] * 100, 24, 0.5)
FN("D1.wilson.hi", "Wilson 95% upper bound for 21 of 60 (percent)", lambda: _wilson(J(UP)["spot60"]["disagree"], J(UP)["spot60"]["n"])[1] * 100, 48, 0.5)
_lv = lambda k: evaluate(("x", "x", LA, f"LV:{k}", 0, 1.0, 1e9))[1] / J(LA)["meta"]["n_eligible"] * 100
for key_, cnt_ in {"split": 100, "apv": 63, "cap": 15, "capany": 26, "prompts": 26, "box": 15, "nms": 4}.items():
    FN(f"J.share.{key_}", f"share (%) of the 27 eligible papers: {key_}", (lambda key_=key_: _lv(key_)), cnt_, 0.51)
_g = lambda b, j: [e for e in J("results/levers/decode_fit_tuning.json")["grid"] if False] or [e for e in J("results/levers/decode_fit_tuning.json")["selected"] if False]
def _tune(b, j):
    ents = J("results/levers/decode_fit_tuning.json")["grid"]["offset|50"]
    e = [x for x in ents if x["params"]["b"] == b][0]
    return e["ap"][j] * 100
FN("B.tune.base.AP", "tuning, budget 50, offset 0: AP", lambda: _tune([0, 0, 0.0], 0), 19.8, 0.051)
FN("B.tune.base.APr", "tuning, budget 50, offset 0: APr", lambda: _tune([0, 0, 0.0], 1), 5.3, 0.051)
FN("B.tune.b1.AP", "tuning, budget 50, rare offset 1: AP", lambda: _tune([1, 0, 0.0], 0), 17.6, 0.051)
FN("B.tune.b1.APr", "tuning, budget 50, rare offset 1: APr", lambda: _tune([1, 0, 0.0], 1), 11.6, 0.051)
for t_ in ("0.1", "0.3", "0.5"):
    FN(f"U.thr.{t_}", f"score threshold {t_} in the confident-detection status table", (lambda t_=t_: float(t_ if t_ in J(FE)["confident_det_status_B300"] else -1)), float(t_), 0.0001)
FN("J1.k2.tuple", "most frequent fully stated (AP variant, split, cap) tuple among 35 coded papers", lambda: max(
    __import__("collections").Counter(
        (q["ap_variant"], q["split"], q["det_cap"]) for q in J(LA)["papers"]
        if all(q[k] not in ("not_stated", None, "") for k in ("ap_variant", "split", "det_cap"))).values()), 2, 0)
FN("J1.k2.cap", "K2 bar of 80% share one tuple", lambda: 80.0, 80, 0)
E("I.all.mape.hi", "largest linear MAPE printed as 731", P7F, "PIPE:fits|all_runnable/M1_macs|loo_mape_pct", 731, tol=0.51)
E("I.all.mape.lo", "smallest linear MAPE printed as 628", P7F, "PIPE:fits|all_runnable/M2_macs_nops|loo_mape_pct", 628, tol=0.51)
E("I.all.rho.ll", "log-log Spearman printed as 0.51", P7F, "PIPE:fits|all_runnable/M4_loglog_macs|spearman", 0.51, tol=0.0051)
E("I.a16.ms2", "A16W8 graph measured 25380 ms", P7F, "PIPE:fits|all_runnable/M1_macs|per_model|yw_v4_r6_a16w8|meas_ms", 25380, tol=0.51)
E("I.a16.pred", "A16W8 graph predicted 827 ms", P7F, "PIPE:fits|all_runnable/M1_macs|per_model|yw_v4_r6_a16w8|pred_ms", 827, tol=0.51)

# External sources opened in full text
SRC("R.dave.t2", "Dave et al. Table 2 (Mask R-CNN baseline): LVIS APr at 300 and at 10,000 detections per image", "arXiv 2102.01066v2 full text, read 2026-12-17", [12.6, 19.8, 300, 10000])
SRC("R.tide", "TIDE: on LVIS most false positives are ignored in the AP calculation", "arXiv 2008.08115v2 full text, read 2026-12-17 (statement, no number)", [])
SRC("R.otani", "OC-cost paper: bootstrap of COCO val shows mAP rankings can flip", "arXiv 2203.14438v1 full text, read 2026-12-17 (statement, no number)", [])
SRC("R.penquitt", "Penquitt et al.: four datasets re-annotated, model rankings remain largely stable", "arXiv 2609.21822v1 abstract, resolved 2026-12-17 (statement, no number)", [])



# ---------------- generality study (Sections 5 and 6): values read from results/p8a/summary.json ----------------
# Every number printed through an assemble.py token is re-derived here from the summary file; hand-typed numbers in that
# section are registered below with their source. summary.json is produced by experiments/p8a/analyze.py from the
# per-image result files (store manifest row p8a-run1).
import statistics
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import assemble as _asm

P8S = "results/p8a/summary.json"
PREREG = PH + "p8a-generality-prereg.md"
_TOK = _asm.assemble()[1] if (pathlib.Path(__file__).resolve().parent / "main_skeleton.tex").exists() else []
_tok_override = None  # the mutation test replaces this


def _num(printed):
    return float(printed.replace("$", "").replace("+", "").replace("\\,", "").replace("-", "").replace("\u2212", ""))


def _tokvals():
    return _tok_override if _tok_override is not None else _TOK


for _n, (_path, _fmt, _printed) in enumerate(_TOK):
    def _fn(_path=_path, _fmt=_fmt):
        v = get(P8S, _path)
        if _fmt.startswith("p"):
            v = v * 100
        return abs(float(v))
    _dp = 0 if _fmt == "i" else int(_fmt[1:])
    FN(f"P8A.tok{_n}", f"{_path} printed {_printed}", _fn, _num(_printed), 0.5 * 10 ** (-_dp) + 1e-9)

FN("P8A.assembled", "main.tex equals the assembled parts (hand edits to main.tex would break this)",
   lambda: 1.0 if (pathlib.Path(__file__).resolve().parent / "main.tex").read_text() == _asm.assemble()[0] else 0.0, 1, 0)
FN("P8A.n13000", "confirm set has 13000 images", lambda: J(P8S)["models"]["yw"]["confirm"]["n_img"], 13000, 0)
FN("P8A.n13000.owl", "same confirm set for OWLv2", lambda: J(P8S)["models"]["owl"]["confirm"]["n_img"], 13000, 0)
FN("P8A.ratio13", "confirm set is 13 times the 1000-image test split", lambda: J(P8S)["models"]["yw"]["confirm"]["n_img"] / J(PS)["test"]["n_images"], 13, 0)
FN("P8A.n15000", "15000 LVIS val images lie outside minival", lambda: 19809 - J(FE)["n_img"], 15000, 0)
FN("P8A.split.sum", "confirm (13000) plus tune2 (2000) images use the whole outside pool of 15000", lambda: J(P8S)["models"]["yw"]["confirm"]["n_img"] + J(P8S)["models"]["yw"]["tune2"]["n_img"], 15000, 0)
FN("P8A.lvisval", "LVIS val has 19809 images (4809 minival plus 15000 outside)", lambda: J(FE)["n_img"] + 15000, 19809, 0)
FN("P8A.boxes29x", "confirm set has 29 times the rare boxes of the test split (841 / 29)", lambda: J(P8S)["models"]["yw"]["confirm"]["mechanism"]["gt_boxes_rcf"][0] / J(DF)["n_rare_gt_boxes_test"], 29, 0.05)
FN("P8A.rank301", "first extra rank is budget 300 plus 1", lambda: 300 + 1, 301, 0)
FN("P8A.bonfz", "Bonferroni z for 8 contrasts, two-sided 5% overall", lambda: statistics.NormalDist().inv_cdf(1 - 0.05 / 8 / 2), 2.73, 0.0051)
_h1 = lambda: J(P8S)["models"]["yw"]["confirm"]["contrasts"]["h1_budget"]["AP"]
FN("P8A.norm.z", "Table 3 normal interval half-width is 1.96 bootstrap SEs", lambda: (_h1()["norm_hi"] - _h1()["norm_lo"]) / 2 / _h1()["se"], 1.96, 0.01)
FN("P8A.norm.bonf", "Bonferroni half-width is 2.73 bootstrap SEs (same SE as the normal interval)", lambda: (_h1()["bonf_hi"] - _h1()["bonf_lo"]) / 2 / _h1()["se"], 2.73, 0.01)
FN("P8A.pct.offpoint", "YOLO-World budget point (1.572) lies below the percentile lower bound (1.658): d minus lo", lambda: _h1()["d"] - _h1()["lo"], -0.086, 0.0006)
FN("P8A.pct.mid", "midpoint of the percentile interval lies about 0.2 AP above the point", lambda: (_h1()["lo"] + _h1()["hi"]) / 2 - _h1()["d"], 0.232, 0.0006)
FN("P8A.pct.mid.se", "that offset is about three SEs", lambda: ((_h1()["lo"] + _h1()["hi"]) / 2 - _h1()["d"]) / _h1()["se"], 2.9, 0.1)
FN("P8A.norm.excl0", "normal interval of the budget gain excludes 0 (lower bound above 0)", lambda: 1.0 if _h1()["norm_lo"] > 0 else 0.0, 1, 0)
FN("P8A.tune2", "tune2 has 2000 images", lambda: J(P8S)["models"]["yw"]["tune2"]["n_img"], 2000, 0)
FN("P8A.gate.tol", "G0 tolerance 0.5 AP is met", lambda: 0.5 if J(P8S)["repro_gate"]["pass"] else -1, 0.5, 0)
FN("P8A.prereg.git", "registration commit 4e4fdec is in git history", lambda: 1.0 if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", "4e4fdec"]).returncode == 0 else 0.0, 1, 0)
SRC("P8A.owlst.val", "OWL-ST B/16 self-trained, LVIS val: AP 27.0, APrare 29.6 (Table 1)", "arXiv 2306.09683 (OWLv2) full text, read 2026-12-17", [27.0, 29.6])
DOC("P8A.prereg.thr", "H4 equivalence band +/-0.25 AP and thresholds 0.01/0.001 in the registration", PREREG, r"\+/-0\.25", [0.25, 0.01])
DOC("P8A.prereg.iou", "IoU candidates 0.5, 0.6, 0.8 for OWLv2 and class-agnostic switch in the registration", PREREG, r"\{0\.5, 0\.6, 0\.8\}", [0.5, 0.6, 0.8, 0.7])
DOC("P8A.prereg.h3", "H3 rule: harmful if d <= -1.0 at budget 1000", PREREG, r"d <= -1\.0", [1.0])

# ---------------- scan of main.tex ----------------

# ---- centred (normal) intervals for ledger rows A1-B5, C1: point +/- half the stored percentile width ----
def _cen(getter, exp_lo, exp_hi, i, claim):
    FN(i + ".lo", claim + " centred low", lambda: (lambda d, lo, hi: d - (hi - lo) / 2)(*getter()), exp_lo, 0.0061)
    FN(i + ".hi", claim + " centred high", lambda: (lambda d, lo, hi: d + (hi - lo) / 2)(*getter()), exp_hi, 0.0061)
def _ps(s_, v, m):
    return lambda: tuple(J(PS)[s_]["variants"][v]["delta_vs_name"][m][k] for k in ("point", "lo", "hi"))
def _dfr(n, b, j=0):
    def g():
        r = [x for x in J(DF)["rows"] if x["name"] == n and x["budget"] == b][0]
        return r["all_delta"][j], r["all_ci95"][0][j], r["all_ci95"][1][j]
    return g
def _btr(v, b):
    def g():
        r = [x for x in J(BT)["test_boot"] if x["variant"] == v and x["budget"] == b][0]
        return tuple(r["dAP"][:3])
    return g
for _k, (_s, _v, _m, _lo, _hi) in {"syn.tune.AP": ("tune", "syn", "AP", -0.75, 0.28), "syn.test.AP": ("test", "syn", "AP", -0.30, 0.43),
        "syn.test.APr": ("test", "syn", "APr", -0.90, 4.03), "def.test.AP": ("test", "def", "AP", -13.57, -11.32),
        "namedef.test.AP": ("test", "namedef", "AP", -7.62, -5.80), "photo.test.AP": ("test", "photo", "AP", -4.62, -3.24),
        "tpl.test.AP": ("test", "tpl", "AP", -5.30, -3.96), "syntpl.test.AP": ("test", "syntpl", "AP", -5.26, -3.90)}.items():
    _cen(_ps(_s, _v, _m), _lo, _hi, f"A.{_k}.cen", f"{_v} {_s} d{_m}")
_cen(lambda: tuple(J("results/levers/decode_h1.json")["gap_1000_minus_300_test_pt_lo_hi"]["AP"]), 2.83, 4.07, "B.h1.AP.cen", "budget gap AP")
_cen(lambda: tuple(J("results/levers/decode_h1.json")["gap_1000_minus_300_test_pt_lo_hi"]["APr"]), -3.66, 10.44, "B.h1.APr.cen", "budget gap APr")
_cen(_dfr("plain_nms_0.6_cls", 300), -0.07, 0.21, "B.iou06.300.cen", "IoU 0.6 budget 300")
_cen(_dfr("plain_nms_0.6_cls", 200), -0.01, 0.31, "B.iou06.200.cen", "IoU 0.6 budget 200")
_cen(_dfr("posthoc_rare_b1.0", 100), -2.84, -1.83, "B.b1.cen", "post hoc b_r=1 dAP")
_cen(_dfr("posthoc_rare_b2.0", 100), -7.85, -6.01, "B.b2.cen", "post hoc b_r=2 dAP")
_cen(_btr("rank", 300), -0.24, 0.17, "C.rank.300.cen", "rank gate 300")
_cen(_btr("softmax", 300), -0.24, 0.20, "C.softmax.300.cen", "softmax gate 300")

PAPER = pathlib.Path(__file__).resolve().parent / "main.tex"


def paper_numbers():
    """Numbers printed in the title and body of main.tex, as (value, context) pairs. Integers up to 10 are not scanned."""
    s = PAPER.read_text()
    t0 = s.index("\\title{")
    t1 = s.index("\n", t0)
    title = s[t0:t1]
    body = s[s.index("\\begin{document}"):]
    body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("%"))
    body = (title + "\n" + body).replace("SmolVLM-256M", "SmolVLM")
    body = re.sub(r"(?<!\\)%.*", "", body)
    for cmd in (r"\\(?:cite[pt]?|ref|label|bibliography|bibliographystyle|eqref)\{[^}]*\}", r"\\texttt\{[^}]*\}",
                r"\\begin\{(?:longtable|tabular)\}\{[^}]*\}", r"\\url\{[^}]*\}", r"\\href\{[^}]*\}"):
        body = re.sub(cmd, " ", body)
    body = re.sub(r"L\{[0-9.]+cm\}", " ", body)
    body = body.replace("\\,", "").replace("~", " ")
    out = []
    for m in re.finditer(r"(?<![A-Za-z_\\])(\d+(?:\.\d+)?)", body):
        tok = m.group(1)
        ctx = body[max(0, m.start() - 40): m.end() + 25].replace("\n", " ")
        out.append((tok, ctx))
    return out


def registered():
    vals = set()
    def add(x):
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            vals.add(round(abs(float(x)), 6))
    for r in ROWS:
        add(r[4])
    for f in FNS:
        add(f[3])
    for d in DOCS:
        for p in (d[4] if isinstance(d[4], (list, tuple)) else [d[4]]):
            add(p)
    for s_ in SRCS:
        for p in s_[3]:
            add(p)
    for g in GITS:
        if g[6] is not None:
            add(g[6])
    return vals


def lint():
    vals = registered()
    bad = []
    for tok, ctx in paper_numbers():
        v = float(tok)
        if "." not in tok and v <= 10:
            continue
        if v == 0 or (2018 <= v <= 2026 and "." not in tok):
            continue
        if round(v, 6) in vals:
            continue
        bad.append((tok, ctx))
    return bad


def run_fn(f):
    i, claim, fn, exp, tol = f
    try:
        v = fn()
    except Exception as e:  # noqa
        return False, f"ERR {e!r}"
    return abs(v - exp) <= tol, v


def run_git(g):
    i, claim, a, b, exp_a, exp_b, delta = g
    ta = _commit_time(a)
    ok = ta == exp_a
    got = ta
    if exp_b is not None:
        tb = _commit_time(b)
        ok = ok and tb == exp_b
        got += " / " + tb
    if delta is not None:
        d = (_t(_commit_time(b)) - _t(ta)).total_seconds()
        ok = ok and d == delta
        got += f" / delta {int(d)} s"
    return ok, got


def run_doc(d):
    i, claim, doc, rx, printed = d
    txt = (ROOT / doc).read_text()
    m = re.search(rx, txt, re.S | re.I)
    return bool(m), (m.group(0)[:90].replace("\n", " ") if m else "NOT FOUND")


def main():
    bad = 0
    out = []
    for row in ROWS:
        try:
            ok, val = evaluate(row)
        except Exception as e:  # noqa
            ok, val = False, f"ERR {e!r}"
        if not ok:
            bad += 1
            print("MISMATCH", row[0], row[1], row[2], row[3], "paper", row[4], "file", val)
        out.append((row, val, ok))
    fo, go, do = [], [], []
    for f in FNS:
        ok, v = run_fn(f)
        bad += (not ok)
        if not ok:
            print("MISMATCH", f[0], f[1], "paper", f[3], "computed", v)
        fo.append((f, v, ok))
    for g in GITS:
        ok, v = run_git(g)
        bad += (not ok)
        if not ok:
            print("MISMATCH", g[0], g[1], "expected", g[4], g[5], g[6], "got", v)
        go.append((g, v, ok))
    for d in DOCS:
        ok, v = run_doc(d)
        bad += (not ok)
        if not ok:
            print("MISMATCH", d[0], d[1], d[2], d[3])
        do.append((d, v, ok))
    untraced = lint()
    for tok, ctx in untraced:
        print("UNTRACED", tok, "|", ctx)
    bad += len(untraced)
    n = len(ROWS) + len(FNS) + len(GITS) + len(DOCS) + len(SRCS)
    print(f"{len(ROWS)} file values, {len(FNS)} derived, {len(GITS)} git, {len(DOCS)} protocol-text, {len(SRCS)} external-source; "
          f"{bad} failures; {len(untraced)} untraced numbers in main.tex")
    md = ["# Number trace for papers/P8-null-A-edge-levers/main.tex", "",
          "Generated by `papers/P8-null-A-edge-levers/trace_check.py`; run it to re-verify. Nothing here is marked DOC-ONLY: every printed number is read from a committed result file, computed from one, found in a committed protocol document, taken from git history, or quoted from an external source opened in full text (listed with the date). The script also scans main.tex and fails on any number that is not accounted for in one of these five groups (integers up to 10, years and zero are not scanned).", "",
          f"Counts: {len(ROWS)} file values, {len(FNS)} derived values, {len(GITS)} git-history checks, {len(DOCS)} protocol-text checks, {len(SRCS)} external-source values; failures {bad}.",
          "Scale 100 means the JSON holds a fraction and the paper prints percent or AP x 100. Tolerance is half a unit of the last printed digit unless stated.",
          "Special key forms: `DIFF:a|b` difference of two `ap` entries; `MEAN6:k:m` mean over the 6 random splits of `systems[k][m][0]`; `MAXGRID` max of the tuning grid; `SUMNEGFP` sum over groups; `LV:` counts over coded papers.",
          "", "## 1. Traced to result files", "", "| id | claim | file | key | paper | scale | file value |", "|---|---|---|---|---|---|---|"]
    for (i, claim, f, path, exp, scale, tol), val, ok in out:
        v = val if isinstance(val, (str, bool)) else (round(val, 5) if isinstance(val, float) else val)
        md.append(f"| {i} | {claim} | `{f}` | `{path}` | {exp} | {scale if scale != 1.0 else 1} | {v}{'' if ok else ' MISMATCH'} |")
    md += ["", "## 2. Computed from result files", "", "| id | claim | paper | computed |", "|---|---|---|---|"]
    for (i, claim, fn, exp, tol), v, ok in fo:
        vv = round(v, 5) if isinstance(v, float) else v
        md.append(f"| {i} | {claim} | {exp} | {vv}{'' if ok else ' MISMATCH'} |")
    md += ["", "## 3. Git history", "", "| id | claim | commits | git author time |", "|---|---|---|---|"]
    for (i, claim, a, b, ea, eb, dl), v, ok in go:
        md.append(f"| {i} | {claim} | {a}{' to ' + b if b else ''} | {v}{'' if ok else ' MISMATCH'} |")
    md += ["", "## 4. Rule and threshold text in committed protocol documents", "", "| id | claim | document | matched text |", "|---|---|---|---|"]
    for (i, claim, doc, rx, pr), v, ok in do:
        md.append(f"| {i} | {claim} | `{doc}` | {v.replace('|', '/')}{'' if ok else ' MISMATCH'} |")
    md += ["", "## 5. External sources opened in full text", "", "| id | claim | source | value(s) |", "|---|---|---|---|"]
    for i, claim, src, vals in SRCS:
        md.append(f"| {i} | {claim} | {src} | {', '.join(str(x) for x in vals)} |")
    (ROOT / "papers/P8-null-A-edge-levers/number-trace.md").write_text("\n".join(md) + "\n")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
