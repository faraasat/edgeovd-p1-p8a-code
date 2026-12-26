"""Main-text figures of P8: effects on the small split and the larger set, and budget gain by set size.
Values: results/p8a/summary.json where stored, otherwise paper Tables 5-6 and 12."""
import json, os, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = pathlib.Path(os.path.expanduser("~/research-store/edgeovd/p8a-run1/figures")); O.mkdir(exist_ok=True)
S = json.load(open(os.path.expanduser("~/research-store/edgeovd/p8a-run1/summary.json")))["models"]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
B, R, G = "#1f5fa8", "#c8641e", "#8a8a8a"
def big(m, f):
    v = f(S[m]["confirm"]["contrasts"])["AP"]; h = (v["hi"] - v["lo"]) / 2; return v["d"], v["d"] - h, v["d"] + h
Y = json.loads((pathlib.Path(__file__).resolve().parents[2] / "results/p8a/prompts_large.json").read_text())["contrasts"]
def ywp(f):
    v = Y[f"yw {f} B1000"]["AP"]; return v["d"], *v["ci95"]
rows = {"left": [("Budget 300 to 1,000", (3.45, 2.83, 4.07), lambda c: c["h1_budget"]), ("Class-agnostic NMS,\nbudget 1,000", (-17.85, None, None), lambda c: c["agnostic"]["B1000"]), ("\"a photo of\" prompt", (-3.93, -4.62, -3.24), "photo")],
        "right": [("NMS IoU 0.6,\nbudget 100", (.33, .06, .60), lambda c: c["iou"]["0.6"]["B100"]), ("Synonym prompts", (.07, -.30, .43), "syn"), ("Threshold 0.01,\nbudget 300", (0, None, None), None)]}
L, V = (json.loads((pathlib.Path(__file__).resolve().parents[2] / "results/p8a" / f).read_text()) for f in ("llm_prompts/summary_t4.json", "verifier_large.json"))
def llm(f): return {m: (v["d"], *v["ci95"]) for m in ("yw", "owl") for v in [L["contrasts"][f"{m} {f} B1000"]["AP"]]}
def chk(v): return {m: V["cells"][f"{m} {v} K100"]["AP"][:3] for m in ("yw", "owl")}
rows["new"] = [("SigLIP checks\n100 boxes", None, chk("siglip")), ("CLIP checks\n100 boxes", None, chk("clip")), ("LLM synonyms", None, llm("lsyn")), ("LLM descriptions", None, llm("ldesc"))]
fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.9))
for a, side in zip(ax, ("left", "right", "new")):
    for i, (lab, small, f) in enumerate(rows[side]):
        y = -i
        pts = [(small, G, "s", .22)]
        if f is None: pts += [((-.002, -.005, .001), B, "o", 0), ((0, 0, 0), R, "D", -.22)]
        elif isinstance(f, dict): pts = [(f["yw"], B, "o", .11), (f["owl"], R, "D", -.11)]
        elif isinstance(f, str): pts += [(ywp(f), B, "o", 0), (big("owl", lambda c, f=f: c["prompts"][f]["B1000"]), R, "D", -.22)]
        else: pts += [(big("yw", f), B, "o", 0), (big("owl", f), R, "D", -.22)]
        for (d, l, h), c, m, dy in pts:
            if l is not None: a.plot([l, h], [y + dy] * 2, color=c, lw=1.3)
            a.plot(d, y + dy, m, color=c, ms=4.5)
    a.axvline(0, color="#444", lw=.7); k = len(rows[side]); a.set_yticks([-i for i in range(k)]); a.set_yticklabels([r[0] for r in rows[side]]); a.set_ylim(-k + .4, .6); a.set_title({"left": "(a)", "right": "(b)", "new": "(c) larger set only"}[side], fontsize=8, loc="left"); a.set_xlabel("difference in AP"); a.tick_params(left=False)
h = [plt.Line2D([], [], marker=m, color=c, ls="", ms=5) for m, c in (("s", G), ("o", B), ("D", R))]
fig.legend(h, ["YOLO-World, 1,000 images", "YOLO-World, 13,000 images", "OWLv2, 13,000 images"], ncol=3, frameon=False, loc="upper center", fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(O / "effects_by_set.png", dpi=300); plt.close(fig)
n = [500, 1000, 2000, 4000, 8000]; yw = [(3.02, .41), (2.90, .33), (2.63, .28), (2.21, .15), (1.79, .07)]; ow = [(3.52, .42), (3.12, .39), (2.74, .20), (2.35, .18), (2.00, .10)]
fig, a = plt.subplots(figsize=(4.6, 2.8))
for v, full, c, m, l in ((yw, 1.572, B, "o", "YOLO-World"), (ow, 1.83, R, "D", "OWLv2")):
    a.errorbar(n, [x[0] for x in v], [x[1] for x in v], color=c, marker=m, ms=4, lw=1.2, capsize=2, label=l); a.plot([8000, 13000], [v[-1][0], full], color=c, lw=1.2); a.plot(13000, full, m, color=c, ms=4)
a.plot(1000, 3.45, "s", color=G, ms=5, label="first test split (YOLO-World)")
a.set_xscale("log"); a.set_xticks(n + [13000]); a.set_xticklabels(["500", "1,000", "2,000", "4,000", "8,000", "13,000"]); a.minorticks_off(); a.set_ylim(0, 4.3); a.set_xlabel("evaluation images"); a.set_ylabel("AP gain, budget 300 to 1,000"); a.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout(); fig.savefig(O / "gain_by_set_size.png", dpi=300)
