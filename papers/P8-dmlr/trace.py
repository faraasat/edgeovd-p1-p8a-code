"""Where the numbers of P8 come from. python3 papers/P8-dmlr/trace.py PAPER.md SUPPLEMENT.md [OUT.md]
Tables 7, 8, 9, 10, 12, 14, 15, S5, S6 and S9 to S16 are checked cell by cell. Every number of the other tables is looked up in the result files of that table. Rows of the older value list are kept when their printed value still occurs in the paper."""
import csv, json, math, pathlib, re, sys
R = pathlib.Path(__file__).resolve().parents[2]; t = "\n\n".join(pathlib.Path(a).read_text() for a in sys.argv[1:3]).replace("$", ""); P = "results/p8a/"; L = "results/levers/"
load = lambda f: json.loads((R / f).read_text()); bad = []; out = []
def dec(s): return len(s.split(".")[1]) if "." in s else 0
def eq(s, v, sc=(1,)): s = s.replace(",", ""); return any(abs(abs(float(s)) - abs(v * k)) <= .5000001 * 10 ** -dec(s) for k in sc)
def table(n):
    i = t.index(f"**Table {n}.**"); b = t[i:].split("\n\n")[1]; return [[c.strip() for c in l.strip("|").split("|")] for l in b.split("\n")][2:]
nums = lambda s: re.findall(r"[+-]?\d[\d,]*\.?\d*", re.sub(r"IoU 0\.\d|\bv2\b|B/16|FP32|INT8", "", s))
def want(where, cell, vals, src):
    n = nums(cell); ok = len(n) == len(vals) and all(eq(a, b) and (float(a.replace(",", "")) < 0) == (b < 0 and float(a.replace(",", "")) != 0) for a, b in zip(n, vals)); out.append((where, cell, src, "ok" if ok else "FAIL"))
    if not ok: bad.append((where, cell, vals))
pl, ps, es, ss, sm = load(P + "prompts_large.json"), load(P + "prompt_sizes.json"), load(P + "effect_shape.json"), load(P + "small_set_test.json"), load(P + "summary.json")
KEY = {"Synonym mean": "syn", '"a photo of"': "photo", "Mean of 7 templates": "tpl", "Name plus definition": "namedef", "Definition alone": "def"}; last = ""
for r in table(7):
    last = r[0] or last; m = "yw" if "YOLO" in r[1] else "owl"; k = f"{m} {KEY[last]} B1000"
    if k not in pl["contrasts"]: out.append((f"Table 7, {last}, {r[1]}", r[3], P + "summary.json (first plan)", "looked up below")); continue
    c = pl["contrasts"][k]; w = f"Table 7, {last}, {r[1]}"; s = P + "prompts_large.json: contrasts/" + k
    want(w + ", dAP", r[3], [c["AP"]["d"], *c["AP"]["ci95"]], s); want(w + ", adjusted", r[4], c["AP"]["ci_adj"], s); want(w + ", dAPr", r[5], [c["APr"]["d"], *c["APr"]["ci95"]], s)
old = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]; sh = list(es); new = ["yw photo", "yw tpl", "yw namedef", "yw def", "owl tpl", "owl namedef", "owl def"]
for i, r in enumerate(table(14)):
    if i < 7: a, s, src = ss["contrasts"][old[i]], es[sh[i]], P + f"small_set_test.json: {old[i]}; effect_shape.json: {sh[i]}"
    else: a = ps["contrasts"][new[i - 7] + " B300"]; s = a["shape"]; src = P + f"prompt_sizes.json: {new[i - 7]} B300"
    b = a["by_size"]["1000"]; w = f"Table 14, {r[0]}, {r[1]}"
    for c, v in zip(r[2:], ([a["full_d"]], [b["d"], b["sd"]], [b["S1"]["ratio"]], [b["S2"]["ratio"]], [s["pct_with_net"]], [s["pct_against_net"]], [s["gross_over_net"]])): want(w, c, v, src)
lp, ve = load(P + "llm_prompts/pairs_t4.json"), load(P + "verifier_large.json")
for r, k in zip(table(8), ("lsyn-name", "ldesc-name", "ldesc-lswap", "ldesc-lrand")):
    for m, c in (("yw", r[1]), ("owl", r[2])): v = lp[f"{m} {k} B1000"]["AP"]; want(f"Table 8, {r[0]}, {m}", c, [v[0], v[3], v[4]], P + f"llm_prompts/pairs_t4.json: {m} {k} B1000")
for r, (m, k) in zip(table(9), (("yw", "clip"), ("yw", "siglip"), ("owl", "clip"), ("owl", "siglip"))):
    q = lambda K, a: ve["cells"][f"{m} {k} K{K}"][a]
    for c, v in zip(r[2:], ([q(100, "AP")[i] for i in (0, 3, 4)], [q(100, "APr")[i] for i in (0, 3, 4)], [q(10, "AP")[0]], [q(1000, "AP")[0]])): want(f"Table 9, {m}, {k}", c, v, P + f"verifier_large.json: cells/{m} {k}")
cb, gc = {m: load(P + f"class_balanced_{m}.json") for m in ("yw", "owl")}, load(P + "gain_correction_confirm.json")["1000"]
for r in table("S5"):
    m = "yw" if "YOLO" in r[0] else "owl"; k = ("siglip" if "SigLIP" in r[1] else "clip") + (" top" if "confident" in r[1] else " balanced") + r[2]; v = cb[m][k]; w = f"Table S5, {m}, {k}"; f = P + f"class_balanced_{m}.json: {k}"
    for c, x in zip(r[3:], ([v["checks_per_image"]], [v["w"]], v["AP"], v["APr"])): want(w, c, x, f)
for r, k in zip(table("S6"), ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "budget300-1000_yw", "budget300-1000_owl")):
    v = gc[k]; f = P + f"gain_correction_confirm.json: 1000/{k}"; want(f"Table S6, {r[0]}", r[1], [v["full"]], f)
    for c, x in zip(r[2:], ("raw", "A0", "halves")): want(f"Table S6, {r[0]}, {x}", c, [v[x]["mean"], v[x]["rmse"]], f)
mg = load(P + "minival_gap.json")
for r, k in zip(table(12), ("yw_b300", "yw_b1000", "owl_b300", "owl_b1000")):
    v = mg[k]; lo, hi = r[4].split(" to ")
    for c, x in zip((r[2], r[3], lo, hi, r[5], r[6]), ([v["full"]], [v["mean"], v["sd"]], [v["min"]], [v["max"]], [v["part_size"]], [v["part_classes"]])): want(f"Table 12, {k}", c, x, P + f"minival_gap.json: {k}")
for r, k in zip(table("S9"), ("P1", "P2", "budget300-1000_yw", "budget300-1000_owl", "P3", "P4", "P5", "P6", "P7", "iou0.8_yw", "iou0.5_owl", "iou0.6_yw", "iou0.8_owl", "iou0.5_yw", "iou0.6_owl")):
    c = ss["contrasts"][k]; f = P + f"small_set_test.json: {k}"; want(f"Table S9, {k}", r[1], [c["full_d"]], f)
    for x, z in zip(r[2:5], ("1000", "4000", "8000")):
        if x != "-": want(f"Table S9, {k}, ratio {z}", x, [c["by_size"][z]["d"] / c["full_d"]], f)
    for x, z in zip(r[5:], ("500", "1000", "4000")): want(f"Table S9, {k}, wrong sign {z}", x, [c["by_size"][z]["wrong_sign_pct"]], f)
md, at, an = load(P + "more_detectors.json"), load(P + "auto_tuning.json"), load(P + "auto_tuning_more_detectors.json")
DN = {"YOLO-World S v2": "yw", "OWLv2 B/16": "owl", "OmDet-Turbo-T": "omdet", "OV-DINO-T": "ovdino", "Detic R50": "detic", "RegionCLIP R50": "regionclip"}
f = P + "more_detectors.json: "
for r in table(10):
    k = DN[r[0]]; d = md[k]; g = [d["N6"]["300"]["gap"]] if "N6" in d else []
    for c, x in zip(r[1:], ([d["AP"]["iou0.7@300"][0]], *([d[a]["d"], *d[a]["ci_normal"]] for a in ("N1", "N2", "N3")), [d["N5"]["ratio"]], g)): want(f"Table 10, {k}", c, x, f + k)
for r in table("S11"):
    k = DN[r[0]]; d = md[k]; g = [[d["N6"][b]["gap"]] for b in ("100", "300", "1000")] if "N6" in d else [[]] * 3
    for c, x in zip(r[1:], (*([v] for v in d["AP"]["iou0.7@300"]), [d["AP"]["iou0.7@1000"][0]], [d["N5"]["full"]], [d["N5"]["mean"]], *g)): want(f"Table S11, {k}", c, x, f + k)
for r in table("S12"):
    k = DN[r[1]]; d = md[k]["N4_photo" if "photo" in r[0] else "N4_syn"]
    for c, x in zip(r[2:5], ([d["d"]], d["ci"], d["ci_normal"])): want(f"Table S12, {r[0]}, {k}", c, x, f + k)
mlh = lambda v: [v["mean"], v["lo"], v["hi"]]
for r in table(15):
    k = DN[r[0]]; v = at["exact"][k]["search"] if k in at["exact"] else an[k]["by_size"]["1000"]["search"]
    for c, a in zip(r[1:], ("T", "luck", "set_size", "R")): want(f"Table 15, {k}, {a}", c, mlh(v[a]), P + ("auto_tuning.json: exact/" if k in at["exact"] else "auto_tuning_more_detectors.json: ") + k)
for r in table("S16"):
    k = DN[r[0]]; v = at["by_size"][k] if k in at["by_size"] else an[k]["by_size"]; s = P + ("auto_tuning.json: by_size/" if k in at["by_size"] else "auto_tuning_more_detectors.json: ") + k
    for c, x in zip(r[1:], (*(mlh(v["1000"][a]["R"]) for a in ("bandit", "equal", "one")), [v["4000"]["search"]["T"]["mean"]], [v["4000"]["search"]["R"]["mean"]])): want(f"Table S16, {k}", c, x, s)
tg = load(P + "two_gate.json")
for r in table("S13"):
    if "none" in r[2]: continue
    k = DN[r[0]]; v = {"Rank gate": "rank", "Softmax gate": "softmax", "Guarded rare boost": "boost"}[r[1]]; x = tg[k]["confirm"][v][r[2].replace(",", "")]
    for c, a in zip(r[3:], ("AP", "APr")): want(f"Table S13, {k}, {v} {r[2]}", c, [x[a]["d"], *x[a]["ci"]], P + f"two_gate.json: {k}/confirm/{v}")
tc = load(P + "two_calls.json"); CH = {"Most confident first": "top_score", "Rare classes first": "rare_first", "Group gate": "group_gate", "Learned": "vov", "Knows the labels": "oracle", "All 100 boxes": "all"}
for r in table("S14"):
    k, v, c = DN[r[0]], r[1].lower(), CH[r[2]]; c += "@100" if c == "all" else "@10"; x = tc[k][v][c]; w = P + f"two_calls.json: {k}/{v}/{c}"
    want(f"Table S14, {k}, {v}, {c}", r[3], [x["calls"]], w)
    for d, a in zip(r[4:], ("AP", "APr")): want(f"Table S14, {k}, {v}, {c}", d, [x[a]["d"], *x[a]["ci"]], w)
for r in table("S15"):
    k, v, c = DN[r[0]], r[1].lower(), CH[r[2]]
    for d, (b, a) in zip(r[3:], ((10, "AP"), (10, "APr"), (5, "AP"), (5, "APr"))): x = tc[k][v][f"vov-{c}@{b}"][a]; want(f"Table S15, {k}, {v}, {c}@{b}", d, [x["d"], *x["ci"]], P + f"two_calls.json: {k}/{v}/vov-{c}@{b}")
pp = load(P + "published_pairs.json"); prow = {r["detector"]: r for r in csv.DictReader(open(R / (P + "published_pairs.csv")))}; tab10 = table("S10")
if sorted(r[0] for r in tab10) != sorted(prow): bad.append(("Table S10", "rows differ", []))
for r in tab10:
    a, b = float(prow[r[0]]["minival"]), float(prow[r[0]]["val"])
    for c, x in zip(r[1:4], (a, b, a - b)): want(f"Table S10, {r[0]}", c, [x], P + "published_pairs.csv")
lo, hi = pp["slope_ci_family"]; B = pp["bins"]; o = pp["own_owl_minus_yw"]["300"]
for name, txt in (("gap range", f"by {pp['gap_mean']:.1f} AP on average"), ("slope", f"{pp['slope_val_on_minival']:.2f} (95% interval {lo:.2f} to {hi:.2f}, resampling the {len(pp['families'])} model families)"),
                  ("order", f"{B['0-1']['reversed']} of the {B['0-1']['n']} pairs up to 1 AP apart on minival, {B['1-2']['reversed']} of {B['1-2']['n']} between 1 and 2 AP, {B['2-4']['reversed']} of {B['2-4']['n']} between 2 and 4 AP, and none of the {B['4-100']['n']} pairs"),
                  ("own detectors", f"by {o['subset']:.2f} AP on the subsets of 4,809 images and by {o['full']:.2f} on all 13,000"), ("range", f"{pp['gap_min']:.1f} to {pp['gap_max']:.1f} AP higher")):
    good = txt in t and (name != "order" or B["4-100"]["reversed"] == 0); out.append((f"Section 6.2, {name}", txt, P + "published_pairs.json", "ok" if good else "FAIL"))
    if not good: bad.append((name, txt, []))
def leaves(o, p=""):
    if isinstance(o, (dict, list)):
        for k, v in (o.items() if isinstance(o, dict) else enumerate(o)): yield from leaves(v, f"{p}/{k}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and math.isfinite(o): yield p, o
lev = sorted(str(f.relative_to(R)) for f in (R / L).glob("*.json"))
SRC = {2: lev, 3: lev, 4: [P + "summary.json"], 5: [P + "summary.json"], 6: [P + "selection_large_yw.json", P + "selection_large_owl.json"], 11: lev, 13: [P + "set_size_gain.json"], "S4": [P + "set_size_gain.json"], "S7": lev, "S8": lev}
miss = []
for n, fs in SRC.items():
    lv = [(f, p, v) for f in fs for p, v in leaves(load(f))]
    for r in table(n):
        for c in r[1:] if n not in (2,) else r[2:]:
            for x in nums(c):
                h = next(((f, p) for f, p, v in lv if eq(x, v, (1, 100))), None)
                if h: out.append((f"Table {n}, {r[0][:40]}", x, f"{h[0]}: {h[1].strip('/')}", "found"))
                else: miss.append((n, r[0][:40], x))
tr = (R / "papers/P8-null-A-edge-levers/number-trace.md").read_text().split("\n"); have = set(x.replace(",", "").lstrip("+-") for x in nums(t)); kept = []; head = {}; sec = ""
for l in tr:
    if l.startswith("## "): sec = l[3:]
    c = [x.strip() for x in l.strip("|").split("|")] if l.startswith("|") else None
    if c and sec[:1] in ("1", "2") and len(c) >= 4 and c[0] != "id" and not c[0].startswith("---"):
        if sec[0] == "2": c = [c[0], c[1], "computed from the result files", "", c[2]]
        if any(re.fullmatch(r"-?\d[\d.,]*", x) and x.lstrip("-") in have for x in c[4:5]): kept.append(c)
oldv = set(); [oldv.update(x.lstrip("-") for x in c[4:5] if re.fullmatch(r"-?\d[\d.,]*", x)) for c in kept]
left = [m for m in miss if m[2].lstrip("+-").replace(",", "") not in oldv]
print("cell checks", sum(o[3] in ("ok", "FAIL") for o in out), "failures", len(bad), bad[:5]); print("looked up", sum(o[3] == "found" for o in out), "not in the table's files", len(miss), "of which not in the older list either", len(left)); print(left)
if len(sys.argv) > 3:
    e = lambda s: str(s).replace("|", "\\|")
    d = ["# S2. Where the numbers come from", "", "Paper: Small Test Sets Can Inflate Gains in Open-Vocabulary Detection: Training-Free Changes Retested on 13,000 LVIS Images. Files are in the public code repository. Made by `papers/P8-dmlr/trace.py`.", "",
     f"Part A checks Tables 7, 8, 9, 10, 12, 14, 15, S5, S6 and S9 to S16 cell by cell against the result files ({sum(o[3] == 'ok' for o in out)} cells, {len(bad)} failures). Part B gives, for each number in the other data tables, one place in that table's result files that holds the same value after rounding; two entries can share a value. The one number not found that way, 1.70 in Table S4, is the sum of its class and image parts. Part C is the value list made when the twelve tests were first written up, cut to the {len(kept)} entries whose value still occurs in the paper. Its letters are the file labels of Supplement A.", ""]
    for name, st in (("A. Tables 7, 8, 9, 10, 12, 14, 15, S5, S6 and S9 to S16, cell by cell", ("ok", "FAIL")), ("B. Other tables, looked up by value", ("found",))): d += ["## " + name, "", "| Place | Printed | Source | Status |", "|---|---|---|---|"] + [f"| {e(a)} | {e(b)} | {e(c)} | {s} |" for a, b, c, s in out if s in st] + [""]
    d += ["## C. Value list of the twelve tests", "", "| Id | Claim | File | Key or rule | Printed |", "|---|---|---|---|---|"] + ["| " + " | ".join(c[:5]) + " |" for c in kept]; pathlib.Path(sys.argv[3]).write_text("\n".join(d) + "\n")
