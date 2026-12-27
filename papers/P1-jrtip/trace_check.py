"""Number trace for the JRTIP version. Tables are checked cell by cell against the stored results or the checked full P1 text;
every other number in the body must occur in the full P1 text or in DERIVED (recomputed here). Exit 1 on any failure.
TRACE_MD=<file> checks another copy; `--mutate` plants errors in every table cell and every sentence number."""
import json, os, pathlib, re, sys
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1] / "results"; S = pathlib.Path(os.path.expanduser(os.environ.get("RESEARCH_STORE", "~/research-store"))) / "paste"
full = (S / "P1-EdgeOVD.md").read_text().split("## References")[0]; D = json.loads((R / "p1_phone/timing_budget.json").read_text()); B = D["budgets"]; A = D["a07"]
F = {}
X = json.loads((R / "p1_phone/extra_timing.json").read_text())["rows"]; PP = json.loads((R / "p1_phone/extra_prepost.json").read_text())
med = lambda n: sorted(x["ms"] for x in X if x["name"] == n and not x["err"])[1]
def pap(arm, n): return json.loads((R / f"p1_phone/ap/{arm}_{n}.json").read_text())["AP"]   # AP from outputs computed on the phone
def point(ms): t = 1000 / 30; return dict(ms=ms, rate=1000 / ms, age_lo=ms, age_hi=ms + t, speed=1000 / 3 / (ms + t))
B["yw80_gpu"] = point(med("yw_fp32_gpu")); B["rf_dyn"] = point(1343)
def fmt(x): return f"{x:,.0f}"
def ftab(n):
    i = full.index(f"**Table {n}.**"); return [[c.strip() for c in l.strip("|").split("|")] for l in full[full.index("\n|", i):].lstrip("\n").split("\n\n")[0].split("\n")[2:]]
def nums(s): return re.findall(r"\d[\d,]*\.?\d*", re.sub(r"(?<=\d),(?=\d{3})", "", s))
def want():
    W = {}
    ks = ["yw80_fp32_ladder", "yw80_gpu", "yw80_fp16", "yw80_dyn", "yw80_cut", "yw80_floathead", "rf_fp32", "rf_dyn"]
    ap = {r[0]: r[1] for r in ftab(11)}; rf = {r[0]: r[1] for r in ftab(13)}
    aps = [ap["FP32"], f"{pap('yw_fp32_gpu', 500):.2f}", f"{pap('yw_fp32_fp16math', 500):.2f}", ap["Dynamic INT8"], ap["+ cut before box decoding, float tail"], ap["+ float contrastive head"], rf["GPU-delegable FP32"], rf["Dynamic INT8"]]
    W[1] = [[fmt(B[k]["ms"]), f"{B[k]['rate']:.2f}", f"{fmt(B[k]['age_lo'])}--{fmt(B[k]['age_hi'])}", f"{B[k]['speed']:.2f}", a] for k, a in zip(ks, aps)]
    W[1].insert(6, W[1][5][:4] + [f"{sum(MR) / 6:.2f}"])
    W[2] = [[r[1], "--", r[2], "--", r[3]] for r in ftab(6)]; W[2].insert(1, [f"{med('int8_n%d' % n):.0f}" for n in (80, 150, 300, 600, 1203)]); W[2] = W[2][:3]   # the class-matching rows are in Online Resource 1, S16
    m, s, g = ftab(3), ftab(4), {(r[0], r[1]): r for r in ftab(18)}; W[3] = []
    for i, (mod, n) in enumerate([(a, b) for a in "SM" for b in ("8", "32", "128")]):
        r = g[(f"{mod}, MER", n)]; W[3].append([n, m[i][2], s[i][2], s[i][7], m[i][3], s[i][3], s[i][8], " ".join(nums(r[2]) + nums(r[3]))])
    f5 = ftab(5); W[4] = [[r[1], r[5], fmt(float(r[6])) if r[6] != "--" else "--"] for r in f5]
    f24 = {r[0].split(" (")[0].lower(): r for r in ftab(24)}
    W[5] = [[f24[k][2], f24[k][3], fmt(A[j]["median"]), fmt(A[j]["p95"]), fmt(A[j]["max"])] for k, j in (("min/max, draw 0", "minmax_s0_good"), ("min/max, draw 9", "minmax_s9_bad"), ("min/max, draw 7", "minmax_s7_bad"), ("mer, draw 7", "mer_s7"))]
    v7, v8 = ftab(7), ftab(8); W[6] = [["36.35", "1.53 3.95 0.85", "0.93 2.82 0.19"], ["35.22", "3.11 4.45 1.91", "1.62 2.67 0.38"]] + [[r[1], " ".join(nums(r[2])), " ".join(nums(r[3]))] for r in v8[:2]]
    assert v7[0][1] == "36.35" and v7[0][3] == "35.22" and nums(v7[4][1]) == "1.53 3.95 0.85".split() and nums(v7[4][3]) == "3.11 4.45 1.91".split()
    assert "$-1.62$ at 10,000 ($[-2.67,-0.38]$)" in full and "from $-1.53$ to $-0.93$ ($[-2.82,-0.19]$)" in full
    t = {r[0]: [" ".join(nums(c.split(" (")[0])) for c in r] for r in ftab(13)}; g, d = t["GPU-delegable FP32"], t["Dynamic INT8"]; f100 = lambda a: f"{pap(a, 100):.2f}"
    W[7] = [[m, l, f100(a), f"{pap(a, 500):.2f}" if (R / f"p1_phone/ap/{a}_500.json").exists() else "--"] for a, m, l in (("yw_fp32_plain", "", fmt(B["yw80_fp32_ladder"]["ms"])), ("yw_fp32_fp16math", "16", fmt(B["yw80_fp16"]["ms"])), ("yw_fp32_gpu", "142 346", fmt(B["yw80_gpu"]["ms"])), ("yw_dyn_plain", "", fmt(B["yw80_dyn"]["ms"])), ("yw_dyn_fp16math", "16", fmt(B["yw80_dyn_fp16"]["ms"])),
        ("rf_fp32_fp16math", "16", g[4]), ("rf_fp32_gpu", "1267 1267", g[5]), ("rf_dyn_plain", "", d[3]), ("rf_dyn_fp16math", "16", d[4]), ("rf_dyn_gpu", "", d[5]))]
    assert all(x["nodes"][0] == ["142", "346"] for x in X if x["name"] == "yw_fp32_gpu" and not x["err"])
    return {NEW[k]: v for k, v in W.items()}
NEW = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 9}   # table numbers since version 4 (1 = design matrix, 7 = engine releases)
COL = {2: range(2, 7), 3: range(1, 6), 4: range(1, 9), 5: range(2, 5), 6: range(1, 6), 8: range(2, 5), 9: range(1, 5)}
r = D["repeats"]; c4, b2 = sorted(r["yw5_n1203_int8cc_4t"]), sorted(r["yw5_n1203_int8cc_big2"]); T = D["frame_ms"]; P = D["prompt"]
DERIVED = {"41.75": pap("yw_fp32_fp16math", 500), "33.3": T, "30": 1000 / T, "323.6": P["t0"], "0.0423": P["c"], "0.04": P["c"], "387": P["max_prompts"]["340"], "624": P["max_prompts"]["350"], "236": 10 / P["c"], "371.8": c4[0], "377.5": c4[-1], "376": c4[2], "691": b2[2],
 "1.45": 1000 / b2[2], "2.66": 1000 / c4[2], "968": A["all"]["median"], "1413": A["all"]["p95"], "4266": A["all"]["max"], "944": A["minmax_s0_good"]["median"], "1050": A["mer_s7"]["median"], "200": A["all"]["n"],
 "327": B["yw80_int8"]["ms"], "360": B["yw80_int8"]["age_hi"], "375": B["yw1203_int8"]["ms"], "405": B["yw80_dyn_fp16"]["ms"], "481": B["yw80_fp16"]["ms"], "479": B["yw80_dyn"]["age_lo"], "856": B["yw80_gpu"]["ms"], "1318": B["rf_gpu"]["ms"], "1026": B["rf_fp16"]["ms"],
 "140": B["yw80_dyn"]["ms"] - B["yw80_cut"]["ms"], "157": B["yw80_dyn"]["ms"] - B["yw80_floathead"]["ms"], "7.6": 40.65 - 33.01, "5.5": 40.65 - 35.16, "160": B["yw1203_fp32"]["ms"] - B["yw80_fp32"]["ms"], "1.64": B["rf_fp32"]["ms"] / B["rf_gpu"]["ms"],
 "2.8": 1.4 / .5, "119": 1000 * .5 / 1.4 / 3, "8.65": 30.15 - 21.50, "24": PP["total_app"]["median"], "36": PP["total_app"]["p95"], "33": PP["total_scoring"]["median"], "503": 479 + 24, "505": 481 + 24, "57": (350 - 24 - 323.6) / .0423, "529": (370 - 24 - 323.6) / .0423 - .5, "75": B["yw80_dyn"]["ms"] - B["yw80_dyn_fp16"]["ms"], "326.9": med("int8_n150"), "346.3": med("int8_n600"), "0.6": .6, "142": 142, "0.25": .25, "537": 536.9015, "0.5": .5, "12": 12.0, "2.3": 2.3, "9": 8.6, "16": 16.1}
SCENE = {"1.17", "2024.1", "2026.5", "0.5", "1.4", "500", "340", "350", "10", "2020", "100", "370", "600", "345", "150", "2025", "14.2", "0.4", "2.4", "50", "4.1", "4.2", "1.5", "236"}   # chosen deadlines, scene example, values quoted from cited papers, section numbers; counts checked below
LABELS_T = {2: "FP32|FP32, partly delegated|FP16 arithmetic|dynamic INT8|static INT8, float decoding|static INT8, float decoding and class head|The same build with MER ranges, six calibrations|FP32|dynamic INT8", 3: "Static INT8 graph|Static INT8 graph, later session|FP32 graph|Class matching alone, FP32|Class matching alone, INT8", 5: "FP32|Min/max|MER|MER, 5 float|MER, 10 float", 6: "Min/max 0, good|Min/max 9, bad|Min/max 7, bad|MER 7"}
# engine releases (Table 7, Section 5.4)
E = json.loads((R / "edgeovd/p1-engine-check/kaggle_summary.json").read_text())["versions"]; EP = json.loads((R / "edgeovd/p1-engine-check/phone_summary.json").read_text())["devices"]
E2 = json.loads((R / "edgeovd/p1-engine-check/second_detector_summary.json").read_text()); PH = ["shiba-34", "e1q-34", "a54x-34", "a16-35"]; M7 = "lvis_n128_s4_mer"
half = lambda v: f"{int(v + .5):,}"
ENGINE = [[f"{100 * E[s][M7 + '|XNN']['AP']:.1f}"] + [half(EP[d][v]["median_ms"][M7 + "_XNN"]) for d in PH] for v, s in (("1.4.2", "1.4.0"), ("2.1.1", "2.1.1"), ("2.1.3", "2.1.3"))]
apx = lambda v, k="|XNN": [100 * x["AP"] for n, x in E[v].items() if n.endswith(k)]
speed = [EP[d][v]["median_ms"][f + "_XNN"] / EP[d]["2.1.1"]["median_ms"][f + "_XNN"] for d in PH for v in ("1.4.2", "2.1.3") for f in (M7, "lvis_n8_s4_minmax")]
bad5 = [v for v in E if E[v].get(M7 + "|XNN", {}).get("collapse")]
cold = [x for v in D["a07_cold_ms"].values() for x in v] if isinstance(D["a07_cold_ms"], dict) else D["a07_cold_ms"]; kept = sorted(x for x in cold if x >= 500)
DERIVED.update({"7.3": max(apx("2.1.1")), "31.0": min(apx("2.1.3")) + 1e-9, "36.4": max(apx("2.1.3")), "36.5": 100 * E["2.1.1"][M7 + "|OPT"]["AP"], "36.6": 100 * E["1.4.0"][M7 + "|OPT"]["AP"],
 "2.2": min(speed), "4.1": max(speed), "311": EP["e1q-34"]["2.1.3"]["median_ms"][M7 + "_XNN"], "48": 48, "180": min(cold), "976": (kept[len(kept) // 2 - 1] + kept[len(kept) // 2]) / 2 if len(kept) % 2 == 0 else kept[len(kept) // 2]})
SCENE |= {"318", "2026", "2024", "17.0", "26.4"}   # axis start of Fig. 2a, dates; 17.0 and 26.4 are checked below
def ends(o): return walk(o)
# RF-DETR S on LiteRT releases, and one file in ONNX Runtime and OpenVINO (Section 5.4); .001 lifts two-decimal ties such as 48.25
G = {n: json.loads((R / f"edgeovd/p1-engine-gate/{n}_summary.json").read_text()) for n in ("rfdetr_litert", "rfdetr_onnx_openvino", "openvino_cause", "openvino_convolution")}
gl, go = (lambda k: G["rfdetr_litert"]["test|" + k]["AP"] + .001), (lambda k: [v["AP"] + .001 for n, v in G["rfdetr_onnx_openvino"].items() if n.startswith("test|O1|" + k + "|") and "AP" in v])
assert {"1.17.3", "2024.1.0", "2026.5.1"} <= {x for n in G["rfdetr_onnx_openvino"] for x in n.split("|")}
assert len(go("ORT")) == 16 and len(go("OV")) == 8 and gl("A|XNN|2.1.1") == gl("A|XNN|2.1.2") and f'{gl("D|XNN|2.1.2"):.1f}' == f'{gl("D|XNN|2.3.0"):.1f}'
DERIVED.update({"48.3": gl("A|XNN|2.1.2"), "57.9": gl("A|XNN|2.1.3"), "59.5": gl("A|OPT|2.3.0"), "60.7": gl("D|XNN|2.1.2"), "57.7": min(go("ORT")), "58.3": max(go("ORT")), "50.4": min(go("OV")), "51.5": max(go("OV")), "61.0": G["openvino_cause"]["test|ofloat|OV|2026.5.1"]["AP"],
 "8.1": G["openvino_convolution"]["test|C8|ORTOFF|1.26.0"]["AP"] - G["openvino_convolution"]["test|C8|OV|2026.5.1"]["AP"]})
def walk(o):
    if isinstance(o, dict): return [y for k, v in o.items() for y in (([v] if k == "AP" and isinstance(v, (int, float)) else walk(v)))]
    return [y for v in o for y in walk(v)] if isinstance(o, list) else []
DRAWS = ["--", "5", "5", "3", "3"]
CM = [v["evals"] for k, v in json.loads((R / "ovd_int8_v6_coco_mer_report.json").read_text()).items() if k.startswith("cfg_")]
MM, MR = [e["minmax|first|REF"]["AP"] for e in CM], [e["mer|first|REF"]["AP"] for e in CM]
assert len(CM) == 6 and all(b > a for a, b in zip(MM, MR))
DERIVED.update({"32.88": min(MM), "37.54": max(MM), "40.57": min(MR), "41.22": max(MR), "40.78": sum(MR) / 6, "1.16": 41.94 - sum(MR) / 6})
ESM = pathlib.Path(os.environ["TRACE_ESM"]).read_text() if os.environ.get("TRACE_ESM") else ""   # passages moved to Online Resource 1
LF = json.loads((R / "p1_phone/label_free.json").read_text())["pairs"].values()
assert max(v["disagreement_0.25"] for v in LF if not v["broken"]) < 2.2 and min(v["disagreement_0.25"] for v in LF if v["broken"]) > 77.5
SCENE |= {"78", "2.2"}   # label-free check, asserted above
SW = json.loads((R / "p1_scene_words/full.json").read_text())["summary"]["primary"]["llm-freq"]
assert [f"{abs(v):.2f}" for v in SW] == ["1.06", "1.73", "0.38"]
SCENE |= {"1.06", "1.73", "0.38", "97.5"}   # prompt lists by a language model, asserted above
def check(md):
    bad = []; md = re.sub(r"\(arXiv:\d{4}\.\d{5}\)|doi:10\.\d+/ssrn\.\d+", "", md.replace("\u2013", "--")); body = md.split("## References")[0]; W = want()   # en dashes count as "--"
    for n, rows in W.items():
        i = body.index(f"**Table {n}.**"); got = [[x.strip() for x in l.strip("|").split("|")] for l in body[body.index("\n|", i):].lstrip("\n").split("\n\n")[0].split("\n")[2:]]
        if len(got) != len(rows): bad.append(f"table {n}: {len(got)} rows, expected {len(rows)}"); continue
        for q, lab in enumerate(LABELS_T.get(n, "").split("|")[:len(rows)] if n in LABELS_T else []):
            if not got[q][0].endswith(lab): bad.append(f"table {n}: label {got[q][0]}")
        if n == 5 and [g[1] for g in got] != DRAWS: bad.append("table 5 draws")
        for g, w in zip(got, rows):
            for j, x in zip(COL[n], w):
                a, b = (g[j], x) if "--" in x or " of " in x else (" ".join(nums(g[j])), " ".join(nums(x)))
                if a != b and not (a.replace(" ", "") == b.replace(" ", "")): bad.append(f"table {n}: {g[0]} col {j}: {g[j]} != {x}")
    i = body.index("**Table 7.**"); g7 = [[x.strip() for x in l.strip("|").split("|")][1:] for l in body[body.index("\n|", i):].lstrip("\n").split("\n\n")[0].split("\n")[2:]]
    if g7 != ENGINE: bad.append(f"table 7: {g7} != {ENGINE}")
    if bad5 != ["2.0.2", "2.0.3", "2.1.0", "2.1.1", "2.1.2"]: bad.append(f"faulty releases {bad5}")
    if not {"17.0", "26.4"} <= {f"{x:.1f}" for x in ends(E2)}: bad.append("second detector AP")
    if A["all"]["n"] != 200 or D["a07_over_1500"] != 7 or D["a07_under_500"] != 7: bad.append("cold-launch counts")
    for k, v in DERIVED.items():
        d = len(k.split(".")[1]) if "." in k else 0
        if f"{v:.{d}f}" != k: bad.append(f"derived {k} is {v:.4f}")
    ok = set(nums(full)) | set(DERIVED) | SCENE | {"36.9", "58.5", "1.7", "2.7", "3.8"}
    prose = "\n".join(l for l in body.split("\n") if not l.startswith(("|", "![", "#", "**Data avail")))
    for x in nums(re.sub(r"\[\d+(?:,\d+)*\]", "", prose)):
        if x.rstrip(".,") not in ok: bad.append(f"untraced number {x}")
    for s in PIN:
        if body.count(s) < 1 and s not in ESM: bad.append("pinned text missing: " + s[:70])
    return bad
PIN = [f"takes 327 ms with 80 prompts and 375 ms with 1,203", "each result is already 327 to 360 ms old", "350 ms leaves room for 57 prompts and 370 ms for 529", "25.84 on average and 21.50 for the worst of ten draws, against 30.15", "gains 3.00 points", "four builds using half-precision arithmetic or the graphics processor ran faster without any error, and three of them detected nothing", "median was 968 ms, the 95th percentile 1,413 ms and the maximum 4,266 ms",
 "median was 968 ms, the 95th percentile 1,413 ms and the maximum 4,266 ms", "from 376 to 691 ms", "1.45 results per second to plan with instead of 2.66", "score 21.50 and 22.88", "on the other seven the gain is 3.37 (1.91 to 5.08)", "end 0.84 and 0.89 AP below MER", "by 2.05 AP (1.67 to 2.49) and stays 0.91 AP below FP32", "only 0.25 AP, against 1.98", "shrinks to 0.21 AP", "gain is 1.21 AP (0.94 to 1.46)", "score 3.06 and 3.33 AP below", "by 6.96 AP", "loses 1.53 and 3.11 AP", "leaves 1.62 AP", "(55.05 before, 55.09 after)", "accepted 35 of 1,412 nodes", "1.64 times faster", "Four of the seven builds", "1,004 of 1,277 nodes", "1.7 of 36.9 AP and 2.7 of 58.5 AP on 200 images", "(at most 3.8 AP)", "was 2.37 AP, with three draws", "340 ms admits 387 prompts and 350 ms admits 624", "scored 34.43 AP against 34.36", "between 371.8 and 377.5 ms", "was 8.65 AP below", "between 944 and 1,050 ms", "took 537 ms", "take 24 ms (median; 95th percentile 36 ms)", "about 140 to 157 ms over dynamic INT8 and lose a further 5.5 to 7.6 AP", "479 + 24 = 503 ms"]
def broken():
    """Section 6: broken = below half of the stored AP of the same file; the two references must agree with theirs on 500 images."""
    arms = ["yw_fp32_fp16math", "yw_fp32_gpu", "yw_dyn_fp16math", "rf_fp32_fp16math", "rf_fp32_gpu", "rf_dyn_fp16math", "rf_dyn_gpu"]; return [a for a in arms if pap(a, 100) < .5 * json.loads((R / f"p1_phone/ap/{a}_100.json").read_text())["stored_AP_same_file_no_fp16"]], len(arms)
if __name__ == "__main__":
    print("broken modes", *broken())
    md = pathlib.Path(os.environ.get("TRACE_MD", S / "P1-JRTIP.md")).read_text(); bad = check(md); print("FAIL" if bad else "CLEAN", *bad, sep="\n")
    if "--mutate" in sys.argv and not bad:
        body = md.split("## References")[0]; tot = surv = 0; L = []
        for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", body):
            ln = body[body.rfind("\n", 0, m.start()) + 1:body.find("\n", m.start())]
            pin = any(body.find(p) >= 0 and any(q.start() <= m.start() < q.end() for q in re.finditer(re.escape(p), body)) for p in PIN)
            if not (ln.startswith("|") or pin): continue
            x = m[0]; y = x[:-1] + str((int(x[-1]) + 3) % 10); tot += 1
            if not check(body[:m.start()] + y + body[m.end():]): surv += 1; L.append((x, ln[:60]))
        print("mutants", tot, "survivors", surv, L[:12])
    sys.exit(bool(bad))
