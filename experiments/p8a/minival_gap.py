"""Is the minival gap a matter of set size? Plan: docs/phases/p8a-minival-gap-plan.md
  python experiments/p8a/minival_gap.py LVIS_VAL.json CAPDIR OUT.npz yw|owl      per-class AP of 40 subsets of 4,809 confirm images
  python experiments/p8a/minival_gap.py report YW.npz OWL.npz OUT.json"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
N, DRAWS, MINIVAL = 4809, 40, 22.11


def run(ann, cap, out, m):
    from evaluate import load_pool
    from small_set_test import score_pool
    ims = json.load(open(pathlib.Path(cap) / "meta.json"))["images"]
    use = [p for p, i in enumerate(ims) if i["set"] == "confirm"]; new = np.full(len(ims), -1); new[use] = np.arange(len(use))
    P = load_pool(cap, m, "iou0.7"); img = new[P["img"]]; k = img >= 0; P = {x: v[k] for x, v in P.items()}; P["img"] = img[k]
    rng = np.random.default_rng(1); W = np.zeros((DRAWS + 1, len(use))); W[0] = 1
    for w in W[1:]: w[rng.choice(len(use), N, replace=False)] = 1
    a = score_pool(json.load(open(ann)), [ims[p]["id"] for p in use], W, P, [(300, 0.0), (1000, 0.0)])
    a = [np.where(x < 0, np.nan, x) for x in a]; np.savez_compressed(out, b300=a[0], b1000=a[1])


def report(files, out):
    r = {}
    for m, f in zip(("yw", "owl"), files):
        z = np.load(f)
        for b in ("b300", "b1000"):
            a = z[b]; full = a[0]; s = np.nanmean(a[1:], 1); has = ~np.isnan(a[1:])
            comp = np.array([np.nanmean(full[h]) for h in has]); F = np.nanmean(full)
            r[f"{m}_{b}"] = {k: round(float(v), 3) for k, v in dict(full=F, mean=s.mean(), sd=s.std(ddof=1), min=s.min(), max=s.max(), classes=has.sum(1).mean(),
                             classes_full=(~np.isnan(full)).sum(), part_classes=(comp - F).mean(), part_size=(s - comp).mean()).items()}
        r[f"{m}_budget_gain"] = {"full": round(float(np.nanmean(z["b1000"][0]) - np.nanmean(z["b300"][0])), 3), "mean": round(float((np.nanmean(z["b1000"][1:], 1) - np.nanmean(z["b300"][1:], 1)).mean()), 3)}
    y = r["yw_b300"]; r["share_of_gap"] = round((y["mean"] - y["full"]) / (MINIVAL - y["full"]), 3)
    r["rule1"], r["rule2"] = r["share_of_gap"] >= 2 / 3, y["min"] <= MINIVAL <= y["max"]
    json.dump(r, open(out, "w"), indent=1); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    report(a[1:3], a[3]) if a[0] == "report" else run(*a)
