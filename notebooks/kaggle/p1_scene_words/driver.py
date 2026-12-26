"""YOLO-World S with short word lists per scene (docs/phases/p1-scene-words-prereg.md). driver.py [LIMIT]"""
import collections, json, multiprocessing, os, pathlib, re, subprocess, sys, time
import numpy as np
IN, OUT, HERE = pathlib.Path("/kaggle/input"), pathlib.Path(os.environ.get("OUT", "/kaggle/working")), pathlib.Path(__file__).resolve().parent
T = np.arange(.5, .96, .05); CAP = 300
def find(n): return next(p for p in IN.rglob(n))
def scenes(ann, sc):
    cap = collections.defaultdict(list)
    for f in ("captions_train2017.json", "captions_val2017.json"):
        for a in json.loads(find(f).read_text())["annotations"]: cap[a["image_id"]].append(a["caption"].lower())
    ids = {im["id"]: "/val2017/" in im["coco_url"] for im in ann["images"]}; r = {}
    for s in sc:
        w = re.compile(r"\b" + s + r"s?\b"); h = [i for i in sorted(ids) if sum(bool(w.search(c)) for c in cap[i][:5]) >= 2]; r[s] = ([i for i in h if ids[i]], [i for i in h if not ids[i]])
    return r, [i for i in sorted(ids) if ids[i]]
def lists(ann, L, S, stat):
    has = collections.defaultdict(set)
    for a in ann["annotations"]: has[a["image_id"]].add(a["category_id"])
    top = lambda ims: [c for c, _ in sorted(collections.Counter(c for i in ims for c in has[i]).items(), key=lambda x: (-x[1], x[0]))[:L["k"]]]
    n2id = {c["name"].replace("_", " "): c["id"] for c in ann["categories"]}; allc = sorted(n2id.values()); rng = np.random.default_rng(0); A = {}
    for s in S:
        A[s] = {"all": allc, "freq": top(stat), "label": top(S[s][0]), "rand": sorted(int(x) for x in rng.choice(allc, L["k"], replace=False))}
        for k, v in L["lists"].items():
            m, q = k.split("|")
            if q == s: A[s]["llm" if m.startswith("openai") else m.split("/")[-1]] = [n2id[x] for x in v]
    return A
def detect(names, cids, files):
    """per image [box xyxy, score, class id], multi-label, class-wise NMS 0.7, 300 boxes"""
    import cv2, torch, torchvision as tv, ultralytics
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops
    if not hasattr(detect, "cap"):
        detect.cap = {}; orig = DetectionPredictor.postprocess
        def post(self, preds, img, o, *a, **k): p = preds[0] if isinstance(preds, (list, tuple)) else preds; detect.cap.update(p=p.detach().clone(), s=tuple(img.shape[2:])); return orig(self, preds, img, o, *a, **k)
        DetectionPredictor.postprocess = post
    m = ultralytics.YOLOWorld("yolov8s-worldv2.pt"); m.set_classes(names); out, cid = {}, np.array(cids)
    for i, f in files:
        r = m.predict(cv2.imread(str(f)), imgsz=640, conf=.9, iou=.7, max_det=1, verbose=False, device=0)[0]; p = detect.cap["p"][0].T.float(); sc = p[:, 4:]; assert sc.shape[1] == len(names)
        a, c = torch.nonzero(sc > .001, as_tuple=True); v = sc[a, c]; t = torch.topk(v, min(12000, len(v))).indices; a, c, v = a[t], c[t], v[t]
        b = ops.scale_boxes(detect.cap["s"], ops.xywh2xyxy(p[a, :4]), r.orig_shape); k = tv.ops.nms(b.double() + (c.double() * (b.double().max() + 1) if len(b) else c.double())[:, None], v.double(), .7)[:CAP]
        out[i] = (b[k].cpu().numpy(), v[k].cpu().numpy(), cid[c[k].cpu().numpy()])
    return out
def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:]); w = np.clip(rb - lt, 0, None); x = w[..., 0] * w[..., 1]
    ar = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]); return x / np.maximum(ar(a)[:, None] + ar(b)[None] - x, 1e-9)
def prep(ann, ims):
    G = collections.defaultdict(list); keep = set(ims)
    for a in ann["annotations"]:
        if a["image_id"] in keep: x, y, w, h = a["bbox"]; G[a["image_id"], a["category_id"]].append([x, y, x + w, y + h])
    I = {im["id"]: im for im in ann["images"] if im["id"] in keep}; return {k: np.array(v) for k, v in G.items()}, {i: (set(I[i]["neg_category_ids"]), set(I[i]["not_exhaustive_category_ids"])) for i in ims}
def tables(G, F, D, ims):
    """class -> (image index, score, tp[10], ignore[10]); class -> objects per image"""
    R, npos = collections.defaultdict(list), collections.defaultdict(lambda: np.zeros(len(ims)))
    for q, i in enumerate(ims):
        for c in GC[i]: npos[c][q] = len(G[i, c])
        b, s, c = D[i]
        for k in set(c.tolist()):
            gt = G.get((i, k))
            if gt is None and k not in F[i][0]: continue   # not verified in this image
            z = c == k; bb, ss = b[z], s[z]; tp = np.zeros((len(bb), 10), bool)
            if gt is not None:
                M = iou(bb, gt)
                for t, th in enumerate(T):
                    free = np.ones(len(gt), bool)
                    for d in range(len(bb)):
                        v = np.where(free, M[d], -1); o = int(v.argmax())
                        if v[o] >= min(th, 1 - 1e-10): free[o] = False; tp[d, t] = True
            ig = ~tp & (k in F[i][1]); R[k].append((np.full(len(bb), q), ss, tp, ig))
    return {k: tuple(np.concatenate(x) for x in zip(*v)) for k, v in R.items()}, npos
def ap(R, npos, W):
    """W [B, images]; returns [B, classes] with nan where a class has no object"""
    C = sorted(npos); out = np.full((len(W), len(C)), np.nan); rec = np.linspace(0, 1, 101)
    for j, c in enumerate(C):
        n = W @ npos[c]; out[n > 0, j] = 0
        if c not in R: continue
        q, s, tp, ig = R[c]; o = np.argsort(-s, kind="mergesort"); q, tp, ig = q[o], tp[o], ig[o]
        for b in range(len(W)):
            if n[b] <= 0: continue
            w = W[b][q][:, None]; t, f = np.cumsum(w * tp, 0), np.cumsum(w * (~tp & ~ig), 0); r = t / n[b]; p = t / np.maximum(t + f, np.spacing(1)); p = np.maximum.accumulate(p[::-1], 0)[::-1]; v = 0
            for k in range(10): x = np.searchsorted(r[:, k], rec, side="left"); v += np.where(x < len(p), p[np.minimum(x, len(p) - 1), k], 0).mean()
            out[b, j] = v / 10
    return C, out
def official(annf, D, ims, cids=None):
    np.float = float   # removed name still used by the package
    from lvis import LVIS, LVISResults, LVISEval
    g = LVIS(str(annf)); r = [dict(image_id=i, category_id=int(c), bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], score=float(s)) for i in ims for b, s, c in zip(*D[i])]
    e = LVISEval(g, LVISResults(g, r, max_dets=CAP), "bbox"); e.params.img_ids = ims; e.evaluate(); e.accumulate(); p = e.eval["precision"][:, :, :, 0]; return float(p[p > -1].mean()) if (p > -1).any() else 0.0
def _call(a): C, x, n = _J(a); return C, x, [n[c] for c in C]
def evaluate(ann, annf, ims, DD, A, B=200, check=("all", "llm")):
    global GC
    G, F = prep(ann, ims); GC = collections.defaultdict(list); [GC[i].append(c) for i, c in G]
    rng = np.random.default_rng(0); W = np.vstack([np.ones(len(ims)), np.array([np.bincount(rng.integers(0, len(ims), len(ims)), minlength=len(ims)) for _ in range(B)])]).astype(float); r, rows, llm = {"images": len(ims)}, {}, set(A["llm"])
    global _J; _J = lambda a: (lambda t: ap(*t, W) + (t[1],))(tables(G, F, DD[a], ims))
    with multiprocessing.get_context("fork").Pool(4) as P: Z = dict(zip(DD, P.map(_call, list(DD), chunksize=1)))
    for a, D in DD.items():
        C, x, n = Z[a]; n = dict(zip(C, n)); on = np.array([c in llm for c in C]); rows[a] = 100 * np.nanmean(x, 1); tot = sum(v.sum() for v in n.values())
        r[a] = {"AP": round(float(rows[a][0]), 3), "coverage": round(100 * sum(n[c].sum() for c in C if c in set(A[a])) / tot, 2), "classes": len(C), "prompts": len(A[a]), "AP_on_llm_list": round(100 * float(np.nanmean(x[0, on])), 3)}; assert len(C) == len(n); rows[a + "|on"] = 100 * np.nanmean(x[:, on], 1)
        if a in check: o = 100 * official(annf, D, ims); r[a]["official"] = round(o, 3); assert abs(o - rows[a][0]) < .05, (a, o, rows[a][0])
    return r, rows
def summary(rows, S):
    f = lambda a, b, z: (lambda d: [round(float(v), 3) for v in (d[0], d[0] - z * d[1:].std(ddof=1), d[0] + z * d[1:].std(ddof=1))])(np.mean([rows[s][a] - rows[s][b] for s in S], 0))
    names = [a for a in rows[S[0]] if "|" not in a]; return {"mean_AP": {a: round(float(np.mean([rows[s][a][0] for s in S])), 3) for a in names}, "primary": {"llm-freq": f("llm", "freq", 2.24), "llm-rand": f("llm", "rand", 2.24)}, "other": {**{f"{a}-freq": f(a, "freq", 1.96) for a in names if a not in ("llm", "freq")}, "label-llm": f("label", "llm", 1.96), "llm-all, listed classes": f("llm|on", "all|on", 1.96)}}
def main(limit=None):
    annf = next(p for p in IN.rglob("lvis_v1_val.json") if p.is_file())
    ann = json.loads(annf.read_text()); L = json.loads((HERE / "lists.json").read_text()); S, stat = scenes(ann, L["scenes"]); n = {s: [len(x) for x in v] for s, v in S.items()}; print(n, flush=True)
    S = {s: v for s, v in S.items() if len(v[1]) >= 100}; A = lists(ann, L, S, stat); nm = {c["id"]: c["name"].replace("_", " ") for c in ann["categories"]}; tr = find("train2017"); res, rows, t0 = {}, {}, time.time(); cache = {}
    for s in S:
        ims = S[s][1][:limit]; DD = {}
        for a, c in A[s].items():
            files = [(i, tr / f"{i:012d}.jpg") for i in ims]
            if a in ("all", "freq"): todo = [x for x in files if x[0] not in cache.setdefault(a, {})]; cache[a].update(detect([nm[k] for k in c], c, todo) if todo else {}); DD[a] = {i: cache[a][i] for i in ims}
            else: DD[a] = detect([nm[k] for k in c], c, files)
        res[s], rows[s] = evaluate(ann, annf, ims, DD, A[s]); res[s]["lists"] = {a: [nm[k] for k in c] for a, c in A[s].items() if a != "all"}; print(s, round(time.time() - t0), "s", {a: v["AP"] for a, v in res[s].items() if isinstance(v, dict) and "AP" in v}, flush=True)
    o = {"scene_images_stat_test": n, "summary": summary(rows, list(S)), "scenes": res}; tag = "trial" if limit else "full"; (OUT / f"{tag}.json").write_text(json.dumps(o, indent=0)); print(tag, json.dumps(o["summary"]), round(time.time() - t0), "s", flush=True)
if __name__ == "__main__":
    main(12); main()
