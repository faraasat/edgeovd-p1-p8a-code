"""Figures 1, 2 and 4 of the JRTIP version, from results/p1_phone/timing_budget.json (run timing.py first)."""
import json, pathlib, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; D = json.loads((H.parents[1] / "results/p1_phone/timing_budget.json").read_text())
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
B, O, G, K = "#1f5fa8", "#c8641e", "#8a8a8a", "#222222"
T = D["frame_ms"]; C = D["budgets"]["yw80_int8"]["ms"]
fig, ax = plt.subplots(figsize=(6.6, 1.75))
for i in range(int(1080 / T) + 1): ax.plot([i * T] * 2, [2, 2.35], color=G, lw=.8)
t = 0
for k in range(3):
    ax.barh(1.25, C, left=t, height=.5, color=B if k % 2 == 0 else "#7fa6d3"); ax.text(t + C / 2, 1.25, f"inference {k+1}", ha="center", va="center", color="white", fontsize=7.5)
    ax.annotate("", (t + C, .62), (t + C, 1.0), arrowprops=dict(arrowstyle="->", color=O)); t += C
ax.text(C + 6, .68, "result 1", color=O, fontsize=7.5); ax.text(2 * C + 6, .68, "result 2", color=O, fontsize=7.5)
ax.annotate("", (0, .28), (2 * C, .28), arrowprops=dict(arrowstyle="<->", color=K, lw=.8)); ax.text(C, .05, "result 1 is the newest one until here", ha="center", va="center", fontsize=7.5)
ax.set_yticks([2.17, 1.25]); ax.set_yticklabels(["camera, 30 frames/s", "detector"]); ax.set_ylim(-.15, 2.5); ax.set_xlim(-10, 1080); ax.set_xlabel("time (ms)"); ax.tick_params(left=False)
fig.tight_layout(); fig.savefig(H / "figures/timing_model.png", dpi=250); plt.close(fig)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
x = [80, 300, 1203]; y = [D["budgets"][k]["ms"] for k in ("yw80_int8", "yw300_int8", "yw1203_int8")]
a.plot([80, 1203], [D["prompt"]["t0"] + D["prompt"]["c"] * n for n in (80, 1203)], color=G, lw=1, label="line through end points"); a.plot(x, y, "o", color=B, ms=5, label="measured, static INT8")
a.axhline(350, color=O, lw=.9, ls="--"); a.text(1203, 351.5, "350 ms deadline", color=O, ha="right", fontsize=7.5); n = D["prompt"]["max_prompts"]["350"]; a.plot([n, n], [318, 350], color=O, lw=.9, ls=":"); a.text(n + 15, 327, f"{n} prompts", color=O, fontsize=7.5)
a.set_xlabel("prompts in the graph"); a.set_ylabel("latency (ms)"); a.set_ylim(318, 382); a.legend(frameon=False, fontsize=7, loc="upper left"); a.set_title("(a) TECNO CE7j, warm runs", fontsize=8, loc="left")
for dy in (.045, .075): a.plot([-.02, .02], [dy - .015, dy + .015], transform=a.transAxes, color=K, lw=1, clip_on=False)   # visible axis break
a.text(.035, .045, "axis broken, starts at 318", transform=a.transAxes, fontsize=6.5, color=G)
for (k, lab), c, ls in zip((("minmax_s0_good", "min/max, draw 0"), ("minmax_s9_bad", "min/max, draw 9"), ("minmax_s7_bad", "min/max, draw 7"), ("mer_s7", "MER, draw 7")), (B, G, O, K), ("-", "-", "-", "--")):
    v = sorted(D["a07_cold_ms"][k]); b.step([z / 1000 for z in v], [(i + 1) / len(v) for i in range(len(v))], where="post", color=c, ls=ls, lw=1.1, label=lab)
b.axhline(.95, color=G, lw=.6, ls=":"); b.text(4.3, .915, "95%", ha="right", fontsize=7, color=G); b.set_xlabel("cold latency (s)"); b.set_ylabel("share of launches"); b.legend(frameon=False, fontsize=7, loc="lower right"); b.set_title("(b) Galaxy A07, 50 cold launches per build", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(H / "figures/latency.png", dpi=250)

plt.close(fig)
# Figure 4: the seven-step procedure
fig, ax = plt.subplots(figsize=(6.6, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
def box(x, y, w, h, s, fill="#eaf1f9", ec=B): ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=7.2, linespacing=1.25)
def arr(p, q, s="", at=None): ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", color=K, lw=1)); s and ax.text(*at, s, fontsize=7.2, color=O, ha="center", va="center")
box(0, 28, 20, 12, "1. Set the deadline\nfrom the scene"); box(26, 28, 20, 12, "2. Fix the\nprompt list"); box(52, 28, 22, 12, "3. Time and score\nFP16, dynamic INT8\nand the GPU"); box(82, 28, 18, 12, "Deadline and\naccuracy met?", "#fbefe6", O)
box(74, 3, 26, 14, "4. Static INT8: at least\nten calibration draws,\nmin/max and MER"); box(49, 3, 20, 14, "5. Score the converted\nfile with the engine and\nmode that will ship"); box(24, 3, 20, 14, "6. Time it as\nit will be used\n(warm or cold)"); box(0, 3, 19, 14, "7. Record\nthe conditions")
arr((20, 34), (26, 34)); arr((46, 34), (52, 34)); arr((74, 34), (82, 34)); arr((93, 28), (93, 17), "no", (95.5, 22.5)); arr((84, 28), (62, 17), "yes", (70, 23.5)); arr((74, 10), (69, 10)); arr((49, 10), (44, 10)); arr((24, 10), (19, 10))
fig.tight_layout(pad=.2); fig.savefig(H / "figures/procedure.png", dpi=300)
