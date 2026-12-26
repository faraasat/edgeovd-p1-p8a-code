"""score.py RUN_DIR ASSETS PARAMS COMMON LVIS_JSON KAGGLE_OUT OUT_JSON   Scores one phone run (summary.json + *.i8) with the Kaggle code path and compares with Kaggle on the same images."""
import collections, glob, gzip, importlib.util, json, os, pathlib, sys
import numpy as np, torch
for a, t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, a): setattr(np, a, t)
rd, assets, params, common, lv, kg, out = sys.argv[1:]; sp = importlib.util.spec_from_file_location("common", common); C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)
from lvis import LVIS, LVISEval, LVISResults
import logging; logging.disable(logging.CRITICAL)
man = json.load(open(assets + "/manifest.json")); S = json.load(open(glob.glob(rd + "/**/summary.json", recursive=True)[0])); P = torch.load(params); gt = LVIS(lv); cats = sorted(gt.get_cat_ids())
def ap(d, ids):
    if not d: return 0.0
    e = LVISEval(gt, LVISResults(gt, d, max_dets=300), "bbox"); e.params.img_ids = ids; e.run(); return round(e.get_results()["AP"] * 100, 2)
def boxes(d, ids=None): 
    g = collections.defaultdict(list)
    for x in d:
        i, c, b, s = x if isinstance(x, list) else (x["image_id"], x["category_id"], x["bbox"], x["score"])
        if s >= .25 and (ids is None or i in ids): g[i, c].append((s, b))
    return g
def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]); return 0. if w <= 0 or h <= 0 else w * h / (a[2] * a[3] + b[2] * b[3] - w * h)
def same(a, b, t=.95):
    m = 0
    for k in a:
        left = [x[1] for x in b.get(k, [])]
        for _, p in sorted(a[k], reverse=True):
            j = max(range(len(left)), key=lambda q: iou(p, left[q]), default=None)
            if j is not None and iou(p, left[j]) >= t: left.pop(j); m += 1
    return m
R = {k: S.get(k) for k in ("engine", "device", "soc", "hardware", "board", "sdk", "total_s", "fatal")}; bad = lambda k: sorted(n for n, v in S["one_op"].items() if isinstance(v[k], str) or v[k][0] > 2)
R["one_op_wrong"] = {k: len(bad(k)) for k in ("builtin", "xnnpack")}; R["one_op_wrong_all_nonzero_zero_point"] = bad("xnnpack") == sorted(n for n in S["one_op"] if "_zb102_" in n); R["one_op_errors"] = [v[k] for v in S["one_op"].values() for k in v if isinstance(v[k], str)][:2]; R["runs"] = {}
for mo in man["models"]:
    codes = {}
    for kern in ("OPT", "XNN"):
        tag = f"{mo['name']}_{kern}"; rows = [r for r in S.get("rows", []) if r["run"] == tag]; r = R["runs"][tag] = {"errors": [x["error"] for x in rows if "error" in x]}; rows = [x for x in rows if "sha" in x]; D = []; ids = []
        for x in rows:
            f = glob.glob(f"{rd}/**/{tag}__{x['image']}.i8", recursive=True); assert len(f) == 1, (tag, x["image"], f); b = np.fromfile(f[0], np.int8); codes[kern, x["image"]] = b; o = 0; ys = []
            for sc, z, sh in zip(mo["scale"], mo["zero"], mo["shapes"]): n = int(np.prod(sh)); ys.append(C.hwc(np.squeeze(((b[o:o + n].astype(np.float32) - z) * np.float32(sc)).reshape(sh), 0))); o += n
            assert o == b.size; i = int(x["image"]); inf = gt.imgs[i]; w, h = inf["width"], inf["height"]; q = min(640 / w, 640 / h); nw, nh = round(w * q), round(h * q); D += C.dets(*C.tail(ys, P), i, q, (640 - nw) // 2, (640 - nh) // 2, cats); ids.append(i)
        if not ids: continue
        r.update(n=len(ids), AP=ap(D, ids), max_code_error=max(x["code_error"] for x in rows), median_ms=float(np.median([x["ms"] for x in rows])))
        for kv, kk in ((S["engine"], kern), ("2.3.0", "OPT")):
            f = f"{kg}/dets_{mo['name']}_{'1.4.0' if kv == '1.4.2' else kv}_{kk}.json.gz"
            if os.path.exists(f):
                d = [dict(image_id=a, category_id=b, bbox=c, score=s) for a, b, c, s in json.load(gzip.open(f)) if a in set(ids)]; a, b = boxes(D), boxes(d); na, nb = sum(map(len, a.values())), sum(map(len, b.values())); r[f"kaggle_{kv}_{kk}"] = {"AP_scores_over_0.1": ap(d, ids), "boxes_phone": na, "boxes_kaggle": nb, "matched_iou95": same(a, b)}
        r["AP_scores_over_0.1"] = ap([x for x in D if x["score"] >= .1], ids)
    c = [float(np.corrcoef(codes["OPT", i].astype(float), codes["XNN", i].astype(float))[0, 1]) for k, i in codes if k == "OPT" and ("XNN", i) in codes]; R["runs"][mo["name"] + "_XNN"]["corr_with_builtin_on_phone"] = [round(x, 3) for x in c]
pathlib.Path(out).write_text(json.dumps(R, indent=1)); print(json.dumps(R))
