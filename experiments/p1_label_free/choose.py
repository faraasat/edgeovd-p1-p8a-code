"""Label-free choice of an INT8 file. Plan: docs/phases/p1-label-free-draw-choice.md.
Usage: choose.py DIR_FULL FRESH_SUMMARY OUT. Opens no label file; AP losses come from FRESH_SUMMARY."""
import glob, gzip, json, os, random, statistics as st, sys
from collections import defaultdict
from multiprocessing import Pool
CUTS, TAU = (0.1, 0.25, 0.4), 0.5


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def nmatch(A, B):
    adj = [[j for j, b in enumerate(B) if iou(a, b) >= TAU] for a in A]; own = {}
    def aug(u, seen):
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                if v not in own or aug(own[v], seen): own[v] = u; return True
        return False
    return sum(aug(u, set()) for u in range(len(A)))


def load(p):
    o = defaultdict(lambda: defaultdict(list))
    for i, c, b, s in json.load(gzip.open(p)): o[i][c].append((s, b))
    return o


def job(p):
    R, D = load(os.path.dirname(p) + "/dets_float.json.gz"), load(p); out = {}
    for c in CUTS:
        for i in set(R) | set(D):
            m = nr = nd = 0
            for k in set(R[i]) | set(D[i]):
                A = [b for s, b in R[i][k] if s >= c]; B = [b for s, b in D[i][k] if s >= c]
                nr += len(A); nd += len(B); m += nmatch(A, B) if A and B else 0
            out[f"{c}|{i}"] = (m, nr, nd)
    return os.path.basename(p)[5:-len("_first_OPT.json.gz")], out


def ranks(x):
    s = sorted(range(len(x)), key=x.__getitem__); r = [0.0] * len(x); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and x[s[j + 1]] == x[s[i]]: j += 1
        for k in range(i, j + 1): r[s[k]] = (i + j) / 2
        i = j + 1
    return r


def rho(a, b): return st.correlation(ranks(a), ranks(b))


def main(full, fresh, out):
    files = sorted(glob.glob(full + "/S*/dets_*_first_OPT.json.gz")); assert len(files) == 60
    with Pool(4) as p: T = dict(p.imap_unordered(job, files))
    loss = {b["build"]: b["AP_loss"] for b in json.load(open(fresh))["builds"]}; names = sorted(T); assert set(names) == set(loss)
    ims = sorted({int(k.split("|")[1]) for t in T.values() for k in t})
    def dis(n, c, S):
        z = [T[n].get(f"{c}|{i}", (0, 0, 0)) for i in S]; m, r, d = (sum(v[j] for v in z) for j in range(3)); return 100 * (1 - 2 * m / max(r + d, 1)), 100 * abs(d / max(r, 1) - 1)
    L = [loss[n] for n in names]; G = defaultdict(list)
    for n in names: a = n.split("_"); G[a[1] + "_" + a[3]].append(n)
    def regret(score):
        r = {g: loss[min(v, key=score.__getitem__)] - min(loss[n] for n in v) for g, v in G.items()}
        q = {g: st.mean(loss[n] for n in v) - min(loss[n] for n in v) for g, v in G.items()}; return r, q
    res = {"images": len(ims)}
    for c in CUTS:
        D = {n: dis(n, c, ims) for n in names}
        for j, w in enumerate(("disagreement", "count")):
            s = {n: D[n][j] for n in names}; r, q = regret(s); b = min(names, key=s.__getitem__)
            res[f"{w}|{c}"] = {"spearman_60": round(rho([s[n] for n in names], L), 3), "within_group": {g: round(rho([s[n] for n in v], [loss[n] for n in v]), 3) for g, v in G.items()},
                "regret_pick": {g: round(x, 2) for g, x in r.items()}, "regret_random": {g: round(x, 2) for g, x in q.items()}, "mean_pick": round(st.mean(r.values()), 3), "mean_random": round(st.mean(q.values()), 3),
                "pick_of_60": [b, round(loss[b], 2), "best", round(min(L), 2), "mean", round(st.mean(L), 2)]}
        if c == 0.25: res["values"] = {n: [round(D[n][0], 2), round(D[n][1], 2), round(loss[n], 2)] for n in names}
    rng = random.Random(0); g = G["n128_minmax"]; bad = {"lvis_n128_s7_minmax", "lvis_n128_s9_minmax"}
    for N in (20, 50, 100):
        hit = [0, 0]; reg = [[], []]; sp = [[], []]
        for _ in range(1000):
            S = rng.sample(ims, N); D = {n: dis(n, 0.25, S) for n in names}
            for j in (0, 1):
                s = {n: D[n][j] for n in names}; hit[j] += set(sorted(g, key=s.__getitem__)[-2:]) == bad; reg[j].append(st.mean(regret(s)[0].values())); sp[j].append(rho([s[n] for n in names], L))
        res[f"N{N}"] = {w: {"bad_two_last_pct": hit[j] / 10, "mean_regret": round(st.mean(reg[j]), 3), "median_spearman": round(st.median(sp[j]), 3)} for j, w in enumerate(("disagreement", "count"))}
    d = res["disagreement|0.25"]; ok = [d["spearman_60"] >= 0.7, res["N100"]["disagreement"]["bad_two_last_pct"] >= 95, d["mean_pick"] <= d["mean_random"] / 2]
    res["rules"], res["decision"] = ok, "PASS" if all(ok) else "FAIL"; json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__": main(*sys.argv[1:4])
