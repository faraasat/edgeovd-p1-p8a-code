"""AP on LVIS minival against AP on the full validation set, for published detectors.

Exploratory. The values had been seen before the rule below was written.
Rule: detectors prompted with class names, zero-shot on LVIS, with both numbers in one source.
One row per released model (variant with the most data, largest input). Left out: models trained
on LVIS or COCO boxes, visual prompts, ablations, reproductions, and methods that wrap another
detector of the list. Tables often copy each other, so a value is taken from the detector's own
authors where we found it there; the note column says so where we did not.
"""
import csv, json, random, statistics as st, sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(ROOT / "results/p8a/published_pairs.csv")))
mv = [float(r["minival"]) for r in rows]
va = [float(r["val"]) for r in rows]
fam = [r["detector"].replace("MM-Grounding-DINO", "MMG").split("-T")[0].split("-L")[0].split("-B")[0]
       .split(" ")[0].split("v")[0] for r in rows]


def slope(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def pairs(idx):
    out = []
    for i, j in combinations(idx, 2):
        dm, dv = mv[i] - mv[j], va[i] - va[j]
        if dm < 0:
            dm, dv = -dm, -dv
        out.append((dm, dv, i, j))
    return out


gap = [a - b for a, b in zip(mv, va)]
P = pairs(range(len(rows)))
bins = {}
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 100)):
    s = [p for p in P if lo < p[0] <= hi + (1e-9)] if lo else [p for p in P if 1e-9 < p[0] <= 1 + 1e-9]
    s = [p for p in s if p[0] > lo + 1e-9]
    bins[f"{lo}-{hi}"] = dict(n=len(s), reversed=sum(p[1] < -1e-9 for p in s))
fams = sorted(set(fam))
rng = random.Random(0)
boot = []
for _ in range(10000):
    ids = [i for f in rng.choices(fams, k=len(fams)) for i in range(len(rows)) if fam[i] == f]
    if len({mv[i] for i in ids}) > 2:
        boot.append(slope([mv[i] for i in ids], [va[i] for i in ids]))
boot.sort()
big = [p for p in P if p[0] > 2]
res = dict(
    n=len(rows), families=fams, gap_mean=st.mean(gap), gap_sd=st.stdev(gap), gap_min=min(gap), gap_max=max(gap),
    slope_val_on_minival=slope(mv, va), slope_ci_family=[boot[int(.025 * len(boot))], boot[int(.975 * len(boot))]],
    slope_gap_note="slope 1 = differences between detectors have the same size on both sets",
    pairs=len(P), reversed=sum(p[1] < -1e-9 for p in P if p[0] > 1e-9), bins=bins,
    median_ratio_pairs_over_2=st.median(p[1] / p[0] for p in big), n_pairs_over_2=len(big),
    largest_reversal=max(((round(p[0], 1), round(p[1], 1), rows[p[2]]["detector"], rows[p[3]]["detector"])
                          for p in P if p[1] < -1e-9), default=None),
    abs_change_in_difference=dict(median=st.median(abs(p[1] - p[0]) for p in P),
                                  p95=sorted(abs(p[1] - p[0]) for p in P)[int(.95 * len(P))]),
)
# Same question on our own two detectors, equal images (Table 11 of the paper)
own = {300: (18.05, 21.58, 26.80, 30.18), 1000: (19.63, 23.66, 28.63, 32.42)}
res["own_owl_minus_yw"] = {b: dict(full=round(c - a, 2), subset=round(d - s, 2)) for b, (a, s, c, d) in own.items()}
json.dump(res, open(ROOT / "results/p8a/published_pairs.json", "w"), indent=1)
print(json.dumps(res, indent=1))
