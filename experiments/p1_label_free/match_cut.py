"""Cut-off matched to the float model's box count without labels, judged on other images. Usage: match_cut.py DIR_FULL DIR_FRESH LVIS_VAL OUT"""
import glob, gzip, json, os, statistics as st, sys
from collections import defaultdict
from multiprocessing import Pool
from choose import nmatch


def rd(p): return json.load(gzip.open(p))


def pr(p, cut):
    o = defaultdict(list); n = tp = 0
    for i, c, b, s in rd(p):
        if s >= cut and c in AL.get(i, ()): o[i, c].append(b); n += 1
    for k, v in o.items():
        if k in GT: tp += nmatch(v, GT[k])
    return n, 100 * tp / n, 100 * tp / NG


def init(*a):
    global GT, AL, NG
    GT, AL, NG = a


def job(a):
    full, fresh, n = a; s = sorted((d[3] for d in rd(full)), reverse=True); r = sum(d[3] >= 0.25 for d in rd(os.path.dirname(full) + "/dets_float.json.gz"))
    cut = s[r - 1] if len(s) >= r else None
    return {"build": n, "cut": cut, "at_0.25": pr(fresh, 0.25), "matched": pr(fresh, cut) if cut else None}


if __name__ == "__main__":
    F, H, ann, out = sys.argv[1:5]; j = json.load(open(ann)); im = {i["id"]: i for i in j["images"] if "/val2017/" in i["coco_url"]}; ids = set(sorted(im)[1000:2000]); gt = defaultdict(list)
    for a in j["annotations"]:
        if a["image_id"] in ids: gt[a["image_id"], a["category_id"]].append(a["bbox"])
    al = {i: set(im[i]["neg_category_ids"]) for i in ids}
    for i, c in gt: al[i].add(c)
    ng = sum(map(len, gt.values())); gt = dict(gt); del j; init(gt, al, ng); J = []
    for p in sorted(glob.glob(F + "/S*/dets_*_first_OPT.json.gz")): J.append((p, p.replace(F, H), os.path.basename(p)[5:-len("_first_OPT.json.gz")]))
    ref = pr(H + "/S0/dets_float.json.gz", 0.25); print("float n, precision, recall", ref, "objects", ng)
    with Pool(4, init, (gt, al, ng)) as p: R = p.map(job, J)
    json.dump({"float": ref, "builds": R}, open(out, "w"), indent=1); G = defaultdict(list)
    for r in R: a = r["build"].split("_"); G[a[1] + "_" + a[3]].append(r)
    for g, v in G.items():
        f = lambda k, i: "%.1f (%.1f-%.1f)" % ((lambda x: (st.median(x), min(x), max(x)))([r[k][i] for r in v if r[k]]))
        c = [r["cut"] for r in v if r["cut"]]; print(g, "cut %.2f (%.2f-%.2f) n=%d" % (st.median(c), min(c), max(c), len(c)), "| 0.25: P", f("at_0.25", 1), "R", f("at_0.25", 2), "| matched: P", f("matched", 1), "R", f("matched", 2))
    for r in R:
        if r["build"] in ("lvis_n128_s7_minmax", "lvis_n128_s9_minmax"): print(r)
