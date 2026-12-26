"""v6c range-estimator study (P1; pre-registration docs/phases/p1-range-estimators.md). Based on the v6b calibration-size template/intervention template.
Per draw: calibrate-only conversion, per-image min/max (one Calibrator per image), a float-interpreter pass for pooled histograms (percentile), then for each estimator
(minmax = converter default, mer = mean of per-image extremes, ema = debiased EMA(0.9) of per-image extremes in sorted-id order, p999/p9999 = pooled percentiles)
the ranges are written into the calibrated flatbuffer, re-quantised with the converter's own mlir_quantize and evaluated (clean subprocess, 4 single-thread workers).
CPU kernel only. Measure/export only: uses AGPL ultralytics inside this Kaggle script, not in our packages."""
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import traceback

CFG = json.loads(r'''{"shard": "S0", "model": "yolov8s-worldv2.pt", "n_eval": 1000, "fp32": ["first"], "ev1000_sha1": "91b2d145d8c6cfe8aad87b1b68e5fa4865fd9741", "configs": [{"name": "lvis_n128_s7", "draw": "lvis_n128_s7", "pool": "lvis_train", "size": 128, "seed": 7, "ids": [1397, 28870, 30299, 35552, 39120, 40069, 42260, 59000, 69968, 70477, 79513, 85933, 89930, 97712, 98476, 101985, 108243, 108425, 109051, 110693, 113123, 126678, 137265, 138730, 139590, 139686, 143129, 148193, 154254, 157708, 159133, 159582, 159608, 161865, 170267, 172197, 176732, 184135, 184138, 191893, 194532, 198406, 199133, 202373, 205791, 207775, 212027, 213536, 219264, 234633, 239959, 240057, 241762, 241797, 246988, 248270, 253615, 261050, 266001, 266579, 273102, 277961, 285705, 291182, 293121, 296252, 296698, 297204, 310104, 312316, 314044, 318529, 320403, 331492, 337780, 340412, 340441, 341809, 349153, 357512, 359303, 369504, 372868, 386984, 391842, 396030, 398126, 401854, 403407, 409623, 413929, 431047, 434179, 441814, 447020, 448176, 448613, 451550, 460885, 464443, 464725, 466396, 467469, 467502, 472506, 473773, 475275, 479780, 485897, 492178, 509518, 512838, 516505, 516906, 519135, 530047, 531378, 538977, 542248, 546261, 555668, 556871, 560391, 563447, 572935, 574203, 575594, 576667], "plan": [{"est": "minmax", "set": "first", "resolver": "OPT"}, {"est": "minmax", "set": "sub", "resolver": "XNN"}, {"est": "minmax", "set": "sub", "resolver": "XNN23"}, {"est": "mer", "set": "first", "resolver": "OPT"}, {"est": "mer", "set": "sub", "resolver": "XNN"}, {"est": "mer", "set": "sub", "resolver": "XNN23"}, {"est": "p9999", "set": "first", "resolver": "OPT"}]}, {"name": "lvis_n8_s7", "draw": "lvis_n8_s7", "pool": "lvis_train", "size": 8, "seed": 7, "ids": [75747, 95924, 123172, 138589, 221785, 349208, 439479, 440359], "plan": [{"est": "minmax", "set": "first", "resolver": "OPT"}, {"est": "mer", "set": "first", "resolver": "OPT"}, {"est": "p9999", "set": "first", "resolver": "OPT"}]}, {"name": "lvis_n128_s0", "draw": "lvis_n128_s0", "pool": "lvis_train", "size": 128, "seed": 0, "ids": [384, 8639, 14428, 23004, 24371, 25812, 27163, 32375, 34437, 35318, 36124, 46230, 49301, 52948, 62691, 63147, 68147, 73668, 84168, 92216, 94261, 94608, 96475, 108314, 110573, 115511, 117743, 124737, 127330, 137321, 142318, 145921, 150867, 155029, 158887, 163283, 163479, 170780, 172673, 177472, 181756, 202298, 204779, 207491, 217594, 219910, 224677, 227502, 235213, 235916, 236141, 237286, 241037, 253444, 267709, 275976, 276711, 285433, 293142, 297632, 302236, 307497, 312298, 313260, 320374, 325682, 329462, 337663, 341118, 347819, 350668, 358841, 364665, 365358, 366753, 367552, 369589, 375915, 379580, 382400, 383404, 386984, 389031, 392575, 396194, 399284, 406177, 407372, 408029, 410781, 412681, 415048, 416656, 421744, 423770, 426663, 427118, 428565, 428881, 431897, 432967, 433278, 441385, 445167, 452031, 459643, 467799, 477005, 490264, 497907, 505949, 513451, 518954, 520041, 520154, 521004, 532787, 535626, 538828, 542969, 546130, 555606, 558128, 562123, 569096, 571895, 575293, 577385], "plan": [{"est": "minmax", "set": "first", "resolver": "OPT"}, {"est": "minmax", "set": "sub", "resolver": "XNN"}, {"est": "minmax", "set": "sub", "resolver": "XNN23"}, {"est": "mer", "set": "first", "resolver": "OPT"}, {"est": "mer", "set": "sub", "resolver": "XNN"}, {"est": "mer", "set": "sub", "resolver": "XNN23"}, {"est": "p9999", "set": "first", "resolver": "OPT"}]}, {"name": "lvis_n8_s0", "draw": "lvis_n8_s0", "pool": "lvis_train", "size": 8, "seed": 0, "ids": [102754, 136700, 186099, 190872, 373970, 418949, 459502, 574696], "plan": [{"est": "minmax", "set": "first", "resolver": "OPT"}, {"est": "mer", "set": "first", "resolver": "OPT"}, {"est": "p9999", "set": "first", "resolver": "OPT"}]}]}''')
os.makedirs("/kaggle/temp/w", exist_ok=True); os.chdir("/kaggle/temp")
W = pathlib.Path("/kaggle/temp/w"); OUT = pathlib.Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
N_EVAL = int(CFG["n_eval"])
MODEL = CFG.get("model", "yolov8s-worldv2.pt")
report: dict = {"cfg": {k: v for k, v in CFG.items() if k != "configs"}, "configs_planned": [c["name"] for c in CFG["configs"]]}
T0 = time.time()


def pip(*a):
    for _ in range(3):
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False).returncode == 0:
            return


pip("ultralytics==8.4.191", "lvis==0.5.3", "ai-edge-litert==2.1.2", "git+https://github.com/ultralytics/CLIP.git")
import numpy as np
for _a, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _a):
        setattr(np, _a, _t)


def save():
    (OUT / f"ovd_int8_v6_{CFG['shard']}_report.json").write_text(json.dumps(report, indent=2, default=str))


def step(name, fn):
    t0 = time.time()
    try:
        report[name] = fn()
    except BaseException as e:  # noqa: BLE001
        err = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc().splitlines()[-8:]}
        if isinstance(report.get(name), dict): report[name].update(err)    # keep evaluations finished before the failure
        else: report[name] = err
    if isinstance(report[name], dict):
        report[name]["wall_s"] = round(time.time() - t0, 1)
    save(); print(name, json.dumps(report[name], default=str)[:1500], flush=True)


COMMON = r'''
import numpy as np, torch, torch.nn.functional as F, torchvision
from PIL import Image


def letterbox(im, size=640):
    w, h = im.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    return np.asarray(canvas, dtype=np.float32) / 255, r, px, py


def hwc(y):
    return y.transpose(1, 2, 0) if (y.ndim == 3 and y.shape[1] == y.shape[2] and y.shape[0] in (64, 512)) else y


def tail(ys, P):
    box = sorted([y for y in ys if y.shape[-1] == 64], key=lambda y: -y.shape[0])
    emb = sorted([y for y in ys if y.shape[-1] == 512], key=lambda y: -y.shape[0])
    B, S = [], []
    w = F.normalize(P["txt"].float(), dim=-1, p=2)[0]
    with torch.no_grad():
        for i, (b, e) in enumerate(zip(box, emb)):
            h, wd = b.shape[:2]; stride = 640 // h
            bt = torch.from_numpy(np.ascontiguousarray(b.transpose(2, 0, 1)))[None]
            bl = F.conv2d(bt, P["cw"][i], P["cb"][i])[0].permute(1, 2, 0).numpy()
            d = bl.reshape(h * wd, 4, 16)
            d = np.exp(d - d.max(-1, keepdims=True)); d /= d.sum(-1, keepdims=True)
            ltrb = (d * np.arange(16, dtype=np.float32)).sum(-1)
            gy, gx = np.meshgrid(np.arange(h) + 0.5, np.arange(wd) + 0.5, indexing="ij")
            ap = np.stack([gx.ravel(), gy.ravel()], 1)
            B.append((np.concatenate([ap - ltrb[:, :2], ap + ltrb[:, 2:]], 1) * stride).astype(np.float32))
            et = torch.from_numpy(np.ascontiguousarray(e.reshape(h * wd, 512)))
            lg = (et @ w.T) * P["scale"][i] + P["bias"][i]
            S.append(torch.sigmoid(lg).numpy())
    return np.concatenate(B), np.concatenate(S)


def dets(xyxy_all, scores, img_id, r, px, py, cat_ids):
    a, c = np.nonzero(scores > 0.001)
    sc = scores[a, c]; top = np.argsort(-sc)[:3000]
    a, c, sc = a[top], c[top], sc[top]
    xyxy = xyxy_all[a]
    keep = torchvision.ops.batched_nms(torch.tensor(xyxy), torch.tensor(sc), torch.tensor(c), 0.7)[:300]
    out = []
    for k in keep.tolist():
        x1, y1, x2, y2 = (xyxy[k] - [px, py, px, py]) / r
        out.append({"image_id": int(img_id), "category_id": int(cat_ids[int(c[k])]), "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(sc[k])})
    return out
'''
pathlib.Path("/kaggle/working/common.py").write_text(COMMON)
# clean-process inference with reference kernels; 4 single-thread worker processes over image slices (deterministic, thread-count independent)
INFER = r'''
import json, sys, subprocess, numpy as np
if sys.argv[1] != "child":
    tfl, jobs, params, out, nproc = sys.argv[1:6]; nproc = int(nproc); resolver = sys.argv[6] if len(sys.argv) > 6 else "REF"
    ps = [subprocess.Popen([sys.executable, __file__, "child", tfl, jobs, params, f"{out}.part{k}", str(k), str(nproc), resolver]) for k in range(nproc)]
    rc = [p.wait() for p in ps]
    res = []
    for k in range(nproc):
        res += json.load(open(f"{out}.part{k}"))
    json.dump(res, open(out, "w")); print("rc", rc, "dets", len(res), flush=True); sys.exit(0)
import torch
torch.set_num_threads(1)
sys.path.insert(0, "/kaggle/working")
from common import *
from PIL import Image
import os, hashlib; sys.path.insert(0, os.environ["LRT_DIR"])
from ai_edge_litert.interpreter import Interpreter, OpResolverType
import ai_edge_litert; assert ai_edge_litert.__file__.startswith(os.environ["LRT_DIR"]), ai_edge_litert.__file__; H = hashlib.sha1()
_, tfl, jobs, params, out, k0, npr, resolver = sys.argv[1:9]; k0 = int(k0); npr = int(npr)
J = json.load(open(jobs)); P = torch.load(params)
it = Interpreter(model_path=tfl, num_threads=1, experimental_op_resolver_type={"REF": OpResolverType.BUILTIN_REF, "OPT": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, "XNN": OpResolverType.AUTO}[resolver]); it.allocate_tensors()
assert "tensorflow" not in sys.modules
inp, outs = it.get_input_details()[0], it.get_output_details()
res = []
for k, (img_id, path) in enumerate(zip(J["ids"], J["paths"])):
    if k % npr != k0: continue
    x, r, px, py = letterbox(Image.open(path).convert("RGB"))
    it.set_tensor(inp["index"], x[None]); it.invoke(); [H.update(it.get_tensor(o["index"]).tobytes()) for o in outs]
    ys = [hwc(np.squeeze(it.get_tensor(o["index"]), 0).astype(np.float32)) for o in outs]
    res += dets(*tail(ys, P), img_id, r, px, py, J["cat_ids"])
    if k % 100 == k0: print("img", k, flush=True)
open(out + ".sha", "w").write(H.hexdigest()); json.dump(res, open(out, "w"))
'''
pathlib.Path("/kaggle/working/infer.py").write_text(INFER)
LL = r'''"""Loss limit for a replacement detector D against a reference R (pure Python, no dependencies).
Claim: match R and D one-to-one, same class, IoU >= 1-eps. A reference box correct at IoU tau+eps whose partner exists
gives a D box correct at tau (1-IoU is a metric). So TP_D(tau) >= #(R boxes correct at tau+eps AND matched to D)."""
from collections import defaultdict

CUTS = (0.1, 0.25, 0.4)      # score cut-offs, same for R and D
EPS = (0.02, 0.05, 0.1, 0.2, 0.3)
TAU = 0.5


def iou(a, b):               # COCO boxes x, y, w, h
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def matched(A, B, thr):
    """Indices of A used by one maximum one-to-one matching of A and B. Items: (class, box)."""
    byc = defaultdict(list)
    for j, (c, b) in enumerate(B):
        byc[c].append(j)
    adj = [[j for j in byc.get(c, ()) if iou(a, B[j][1]) >= thr - 1e-12] for c, a in A]
    owner = {}

    def aug(u, seen):
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                if v not in owner or aug(owner[v], seen):
                    owner[v] = u
                    return True
        return False
    for u in range(len(A)):
        aug(u, set())
    return set(owner.values())


def image_row(G, R, D):
    """Counts for one image and one cut-off."""
    row = {"g": len(G), "r": len(R), "d": len(D), "tpr": len(matched(R, G, TAU)), "tpd": len(matched(D, G, TAU)), "keep": [], "keepfree": [], "part": []}
    for e in EPS:
        a = matched(R, G, TAU + e); m = matched(R, D, 1 - e)
        row["part"].append(len(m))                       # reference boxes with a partner (no labels)
        row["keep"].append(len(a & m))                   # limit on TP_D when vanished boxes are labelled
        row["keepfree"].append(len(a) - (len(R) - len(m)))   # limit without labelling vanished boxes
        assert row["tpd"] >= row["keep"][-1] >= row["keepfree"][-1], "limit violated"
    rr = sorted((c, *[round(v) for v in b]) for c, b in R); dd = sorted((c, *[round(v) for v in b]) for c, b in D)
    row["same"] = int(rr == dd)                          # identical after rounding boxes to whole pixels
    row["same95"] = int(len(R) == len(D) == len(matched(R, D, 0.95)))
    return row


def chain_row(G, R, H, P):
    """Limit on phone-side TP from R->H (labels) and H->P (no labels); slacks add."""
    tp = len(matched(P, G, TAU)); out = []
    for e1 in (0.05, 0.1, 0.2):
        for e2 in (0.02, 0.05):
            lim = len(matched(R, G, TAU + e1 + e2) & matched(R, H, 1 - e1)) - (len(H) - len(matched(H, P, 1 - e2)))
            assert tp >= lim, "chain limit violated"
            out.append(lim)
    return {"g": len(G), "tpr": len(matched(R, G, TAU)), "tpp": tp, "lim": out, "lost_hp": [len(H) - len(matched(H, P, 1 - e)) for e in (0.02, 0.05)]}


def by_image(dets, cut, allowed):
    o = defaultdict(list)
    for d in dets:
        if d["score"] >= cut and d["category_id"] in allowed[d["image_id"]]:
            o[d["image_id"]].append((d["category_id"], d["bbox"]))
    return o


def compare(gt, ref, det, ids, allowed):
    return {str(cut): [image_row(gt[i], R[i], D[i]) for i in ids] for cut in CUTS for R, D in [(by_image(ref, cut, allowed), by_image(det, cut, allowed))]}


def summary(rows):
    g = max(sum(r["g"] for r in rows), 1); s = lambda k: sum(r[k] for r in rows); v = lambda k, j: sum(r[k][j] for r in rows)
    lab = [100 * (s("tpr") - v("keep", j)) / g for j in range(len(EPS))]; fre = [100 * (s("tpr") - v("keepfree", j)) / g for j in range(len(EPS))]
    true = 100 * (s("tpr") - s("tpd")) / g
    return {"n_gt": g, "recall_ref": round(100 * s("tpr") / g, 3), "true_loss": round(true, 3), "limit_labelled": round(min(lab), 3), "eps_labelled": EPS[lab.index(min(lab))],
            "limit_free": round(min(fre), 3), "eps_free": EPS[fre.index(min(fre))], "gap_labelled": round(min(lab) - true, 3), "gap_free": round(min(fre) - true, 3),
            "vanished_pct": [round(100 * (1 - v("part", j) / max(s("r"), 1)), 2) for j in range(len(EPS))], "vanished_n": [s("r") - v("part", j) for j in range(len(EPS))],
            "images_not_identical_pct": round(100 * (1 - s("same") / len(rows)), 2), "images_not_same95_pct": round(100 * (1 - s("same95") / len(rows)), 2)}
'''
pathlib.Path("/kaggle/working/losslimit.py").write_text(LL)
sys.path.insert(0, "/kaggle/working"); import losslimit, gzip
DETS = {}

base = pathlib.Path("/kaggle/input")
_c = [p for p in base.rglob("lvis_v1_val.json") if p.is_file()]
if not _c:   # infra flake (dataset mount missing): fall back to the official annotation file with retries
    import urllib.request, zipfile
    for _try in range(5):
        try:
            urllib.request.urlretrieve("https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip", "/kaggle/temp/lvis_v1_val.json.zip")
            zipfile.ZipFile("/kaggle/temp/lvis_v1_val.json.zip").extractall("/kaggle/temp/lvisval"); break
        except BaseException as e:  # noqa: BLE001
            print("lvis val download retry", _try, e, flush=True); time.sleep(20)
    _c = [p for p in pathlib.Path("/kaggle/temp/lvisval").rglob("lvis_v1_val.json")]
    report["lvis_val_source"] = "downloaded fallback"
ANN = _c[0]
CROOT = next(p for p in base.rglob("instances_val2017.json")).parent.parent
VAL = CROOT / "val2017"; TRAIN = CROOT / "train2017"
from lvis import LVIS, LVISEval, LVISResults
gt = LVIS(str(ANN))
cat_ids = sorted(gt.get_cat_ids())
names = [gt.cats[c]["name"].replace("_", " ") for c in cat_ids]
have = {int(p.stem) for p in VAL.glob("*.jpg")}
all_ids = [i for i in sorted(gt.get_img_ids()) if i in have]
ev_all = all_ids[:1000]
assert hashlib.sha1(json.dumps(ev_all).encode()).hexdigest() == CFG["ev1000_sha1"], "evaluation image list differs from the pre-registered one"
EVS = {"first": ev_all[:100]}
if CFG.get("heldout_ids"):
    EVS["heldout"] = [int(i) for i in CFG["heldout_ids"]]
    assert hashlib.sha1(json.dumps(EVS["heldout"]).encode()).hexdigest() == CFG["heldout_sha1"] and not (set(EVS["heldout"]) & set(ev_all)) and set(EVS["heldout"]) <= have
report["subset"] = {k: {"n_images": len(v), "ids_sha1": hashlib.sha1(json.dumps(v).encode()).hexdigest()} for k, v in EVS.items()}
report["model"] = MODEL
report["cpu"] = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
report["ncpu"] = os.cpu_count()
import importlib.metadata as md
report["versions"] = {p: md.version(p) for p in ("tensorflow", "ai-edge-litert", "ultralytics", "torch", "numpy", "lvis")}
save()


def lvis_eval(d, ids):
    res = LVISResults(gt, d, max_dets=300)
    e = LVISEval(gt, res, "bbox"); e.params.img_ids = ids; e.params.max_dets = 300
    e.run(); e.print_results()
    return {k: round(float(v), 4) for k, v in e.get_results().items() if k.startswith("AP")}


def ll_setup():
    al, g = {}, {}
    for i in EVS["first"]:
        an = gt.load_anns(gt.get_ann_ids(img_ids=[i])); im = gt.load_imgs([i])[0]
        g[i] = [(a["category_id"], a["bbox"]) for a in an]
        al[i] = {a["category_id"] for a in an} | set(im["neg_category_ids"])   # LVIS labels are complete only for these classes
    return g, al


GTB, ALLOWED = ll_setup()
low = lambda d: [x for x in d if x["score"] >= 0.1]


def dump(name, o):
    with gzip.open(OUT / name, "wt") as f: json.dump(o, f, separators=(",", ":"))


def ll_eval(tag, setname, d):
    d = low(d); dump(f"dets_{tag}.json.gz", [[x["image_id"], x["category_id"], [round(v, 2) for v in x["bbox"]], round(x["score"], 4)] for x in d])
    if setname == "first":
        DETS[tag] = d
        rows = losslimit.compare(GTB, DETS["float"], d, EVS["first"], ALLOWED); dump(f"rows_{tag}.json.gz", rows)
        return {k: losslimit.summary(v) for k, v in rows.items()}
    host = DETS[tag.split("_sub_")[0] + "_first_OPT"]; o = {}
    for cut in losslimit.CUTS:
        R, Q, S = [losslimit.by_image(x, cut, ALLOWED) for x in (DETS["float"], host, d)]
        rows = [losslimit.chain_row(GTB[i], R[i], Q[i], S[i]) for i in EVS["sub"]]; n = max(sum(r["g"] for r in rows), 1)
        o[str(cut)] = {"n_gt": n, "true_loss": round(100 * sum(r["tpr"] - r["tpp"] for r in rows) / n, 3), "limit_chain": round(min(100 * sum(r["tpr"] - r["lim"][j] for r in rows) / n for j in range(6)), 3), "lost_host_to_second": [sum(r["lost_hp"][j] for r in rows) for j in (0, 1)]}
    return o


def resolve_ids(c):
    if c.get("ids_rule") == "valids_3000_3200":      # the v4 r15 calibration set (200 LVIS-val images all_ids[3000:3200])
        ids = [int(i) for i in all_ids[3000:3200]]
    else:
        ids = [int(i) for i in c["ids"]]
    assert len(ids) == c["size"], "calibration size mismatch"
    for s_, ev in EVS.items():
        if s_ == "heldout" and c.get("ids_rule"): continue   # the r15 set is only evaluated on the first-N set
        assert not (set(ids) & set(ev)), f"calibration ids must be disjoint from evaluation set {s_}"
    assert not (set(ids) & set(ev_all))
    for i in ids:
        assert (VAL if i in have else TRAIN).joinpath(f"{i:012d}.jpg").exists(), i
    return ids


import torch
from ultralytics import YOLOWorld
from ultralytics.nn.modules.head import WorldDetect
sys.path.insert(0, "/kaggle/working")
import common
for _try in range(5):                      # weight download can be flaky: retry
    try:
        m = YOLOWorld(MODEL); break
    except BaseException as e:  # noqa: BLE001
        print("model load retry", _try, e, flush=True); time.sleep(30)
m.set_classes(names)


def fwd(self, x, text=None):
    outs = []
    for i in range(self.nl):
        outs.append(self.cv2[i][:2](x[i]))
        outs.append(self.cv4[i].norm(self.cv3[i](x[i])))
    return outs


WorldDetect.forward = fwd
net = m.model.eval()
try:
    net = net.fuse(verbose=False)
except BaseException as e:  # noqa: BLE001
    report["fuse_err"] = str(e)[:200]
HEAD = net.model[-1]; TXT = net.txt_feats
P = {"cw": [HEAD.cv2[i][2].weight.detach().clone() for i in range(3)], "cb": [HEAD.cv2[i][2].bias.detach().clone() for i in range(3)],
     "scale": [HEAD.cv4[i].logit_scale.exp().detach().clone() for i in range(3)], "bias": [HEAD.cv4[i].bias.detach().clone() for i in range(3)], "txt": TXT.detach().clone()}
torch.save(P, "/kaggle/working/params.pt")
for k, v in EVS.items():
    json.dump({"ids": v, "paths": [str(VAL / f"{i:012d}.jpg") for i in v], "cat_ids": cat_ids}, open(f"/kaggle/working/jobs_{k}.json", "w"))


def fp32_torch_eval(setname):
    from PIL import Image
    out = []
    with torch.no_grad():
        for k, img_id in enumerate(EVS[setname]):
            x, r, px, py = common.letterbox(Image.open(VAL / f"{img_id:012d}.jpg").convert("RGB"))
            o = net.predict(torch.from_numpy(x).permute(2, 0, 1)[None].contiguous())
            out += common.dets(*common.tail([t[0].permute(1, 2, 0).numpy() for t in o], P), img_id, r, px, py, cat_ids)
    res = lvis_eval(out, EVS[setname]); res["n_dets"] = len(out); DETS["float"] = low(out); dump("dets_float.json.gz", [[x["image_id"], x["category_id"], [round(v, 2) for v in x["bbox"]], round(x["score"], 4)] for x in DETS["float"]]); return res


import numpy as np, gzip

PART = "versions"
SHA = json.loads('''{"lvis_n8_s4_minmax": "0f65469d644feaf929d8bcfed655296a66c3dd92", "lvis_n128_s7_minmax": "176c79cebed21649b0cfe42a90aaf0268efab6e4", "lvis_n128_s4_mer": "2ab3c730a057ad3b1bdca80a62dfa2159b3fbf69", "lvis_n128_s4_p9999": "91a10d59ae0aabad2b173787a460bc883f4b8624"}''')
MINI = '"""One-operation INT8 BATCH_MATMUL models on random data. Usage: minimal_bmm.py LIB_ROOT WORKDIR OUT_JSON RELEASE...    Error is against exact arithmetic, in output steps."""\nimport itertools, json, os, subprocess, sys\nroot, wd, out, *rel = sys.argv[1:]; os.makedirs(wd, exist_ok=True)\nCH = r\'\'\'\nimport sys, json, glob; sys.path.insert(0, sys.argv[1]); import numpy as np; from ai_edge_litert.interpreter import Interpreter, OpResolverType as O\nR = {}\nfor f in sorted(glob.glob(sys.argv[2] + "/*.tflite")):\n    z = np.load(f[:-7] + ".npz"); n = f.split("/")[-1][:-7]; R[n] = {}\n    for k, t in (("builtin", O.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("xnnpack", O.AUTO)):\n        try:\n            it = Interpreter(model_path=f, num_threads=1, experimental_op_resolver_type=t); it.allocate_tensors()\n            for d in it.get_input_details(): it.set_tensor(d["index"], z["a"] if d["name"] == "a" else z["b"])\n            it.invoke(); y = it.get_tensor(it.get_output_details()[0]["index"]).astype(int); R[n][k] = [int(abs(y - z["y"]).max()), round(float(abs(y - z["y"]).mean()), 2)]\n        except Exception as e: R[n][k] = "error: " + str(e)[-80:]\nprint(json.dumps(R))\n\'\'\'\nsys.path.insert(0, f"{root}/{rel[0]}")\nimport numpy as np\nfrom ai_edge_litert import schema_py_generated as s\nfrom ai_edge_litert.tools import flatbuffer_utils as fu\nrng = np.random.default_rng(0); I8 = s.TensorType.INT8\n\n\ndef T(name, shape, scale, zp, buf):\n    t = s.TensorT(); t.name = name; t.shape = np.array(shape, np.int32); t.type = I8; t.buffer = buf; q = s.QuantizationParametersT(); q.scale = np.array([scale], np.float32); q.zeroPoint = np.array([zp], np.int64); t.quantization = q; return t\n\n\ndef make(n, batch, zb, za, adj, const, M=16, K=32, N=24):\n    a = rng.integers(-128, 128, (1, batch, K, M) if adj else (1, batch, M, K)).astype(np.int8); b = rng.integers(-128, 128, (1, batch, K, N)).astype(np.int8); sa, sb = .1, .05\n    y = np.matmul((np.swapaxes(a, 2, 3) if adj else a).astype(np.int64) - za, b.astype(np.int64) - zb); so = float(np.abs(y).max()) * sa * sb / 120; y = np.clip(np.round(y * sa * sb / so), -128, 127).astype(int)\n    m = s.ModelT(); m.version = 3; e, bb = s.BufferT(), s.BufferT(); m.buffers = [e, bb] if const else [e]\n    if const: bb.data = np.frombuffer(b.tobytes(), np.uint8)\n    c = s.OperatorCodeT(); c.builtinCode = s.BuiltinOperator.BATCH_MATMUL; c.deprecatedBuiltinCode = s.BuiltinOperator.BATCH_MATMUL; c.version = 2; m.operatorCodes = [c]\n    o = s.OperatorT(); o.opcodeIndex = 0; o.inputs, o.outputs = np.array([0, 1], np.int32), np.array([2], np.int32); o.builtinOptionsType = s.BuiltinOptions.BatchMatMulOptions; p = s.BatchMatMulOptionsT(); p.adjX, p.adjY, p.asymmetricQuantizeInputs = adj, False, False; o.builtinOptions = p\n    g = s.SubGraphT(); g.tensors = [T("a", a.shape, sa, za, 0), T("b", b.shape, sb, zb, 1 if const else 0), T("y", y.shape, so, 0, 0)]; g.inputs = np.array([0] if const else [0, 1], np.int32); g.outputs = np.array([2], np.int32); g.operators = [o]; g.name = "main"; m.subgraphs = [g]\n    fu.write_model(m, f"{wd}/{n}.tflite"); np.savez(f"{wd}/{n}.npz", a=a, b=b, y=y)\n\n\nfor batch, zb, za, adj, const in itertools.product((1, 2, 4), (0, 102), (0, 6), (False, True), (True, False)): make(f"batch{batch}_zb{zb}_za{za}_adj{int(adj)}_{\'const\' if const else \'input\'}", batch, zb, za, adj, const)\nR = {}\nfor v, p in [(v, subprocess.Popen([sys.executable, "-c", CH, f"{root}/{v}", wd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)) for v in rel]:\n    o, e = p.communicate(); R[v] = json.loads(o.strip().splitlines()[-1]) if p.returncode == 0 else {"error": e[-300:]}\njson.dump(R, open(out, "w"), indent=1)\nfor v in rel:\n    if "error" in R[v]: print(v, R[v]); continue\n    bad = {k: sorted(n for n, r in R[v].items() if isinstance(r[k], str) or r[k][0] > 2) for k in ("builtin", "xnnpack")}; print(v, "of", len(R[v]), "wrong: builtin", len(bad["builtin"]), "xnnpack", len(bad["xnnpack"]), [(n, R[v][n]["xnnpack"]) for n in bad["xnnpack"]][:14])\n'
VERS = ["1.1.2", "1.2.0", "1.3.0", "1.4.0", "2.0.2", "2.0.3", "2.1.0", "2.1.1", "2.1.2", "2.1.3", "2.1.4", "2.1.5", "2.1.6", "2.2.0", "2.3.0", "2.4.1", "2.5.0"]
FILES = ["lvis_n8_s4_minmax", "lvis_n128_s4_mer", "lvis_n128_s7_minmax", "lvis_n128_s4_p9999"]
if PART == "smoke": VERS, FILES = ["2.1.2", "2.3.0"], FILES[:1]
if PART == "recheck": VERS = ["2.1.4", "2.1.5"]      # the first full run reused old partial files when a worker crashed
MOD = {p.stem: p for p in pathlib.Path("/kaggle/input").rglob("*.tflite")}; LIB = pathlib.Path("/kaggle/temp/l")
for f in FILES: assert hashlib.sha1(MOD[f].read_bytes()).hexdigest() == SHA[f], f
report["flags"] = next((l.split(":")[1].split() for l in open("/proc/cpuinfo") if l.startswith("flags")), []); report["flags"] = [x for x in report["flags"] if x.startswith(("avx", "fma", "amx"))]


PY = "/kaggle/temp/py312/bin/python"      # all releases in the sweep have Python 3.12 packages; Kaggle's own Python is newer


def env312():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True); u = [sys.executable, "-m", "uv"]
    subprocess.run([*u, "venv", "-q", "--python", "3.12", "/kaggle/temp/py312"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "torch==2.11.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "numpy==2.1.3", "pillow", "flatbuffers", "absl-py"], check=True)
    return {"python": subprocess.run([PY, "-c", "import sys, torch, numpy, PIL; print(sys.version.split()[0], torch.__version__, numpy.__version__, PIL.__version__)"], capture_output=True, text=True, check=True).stdout.strip()}


def lib(v):
    d = LIB / v
    if not d.exists():
        r = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "--no-deps", "--target", str(d), f"ai-edge-litert=={v}"], capture_output=True, text=True)
        if r.returncode or not (d / "ai_edge_litert").exists(): raise RuntimeError("install: " + r.stderr[-300:])
    return str(d)


def run(v, f, kern, env=None, tag=""):
    out = str(W / "d.json"); [q.unlink() for q in W.glob("d.json*")]; t0 = time.time()
    r = subprocess.run([PY, "/kaggle/working/infer.py", str(MOD[f]), "/kaggle/working/jobs_first.json", "/kaggle/working/params.pt", out, "4", kern], capture_output=True, text=True, env={**os.environ, "LRT_DIR": lib(v), **(env or {})})
    if not pathlib.Path(out).exists(): return {"error": (r.stdout + r.stderr)[-1500:]}
    d = json.load(open(out)); q = lvis_eval(d, EVS["first"]); h = sorted(pathlib.Path(out + f".part{k}.sha").read_text() for k in range(4))
    dump(f"dets_{f}_{v}_{kern}{tag}.json.gz", [[x["image_id"], x["category_id"], [round(z, 2) for z in x["bbox"]], round(x["score"], 4)] for x in d if x["score"] >= 0.1])
    return {"AP": q["AP"], "AP50": q["AP50"], "raw_sha": hashlib.sha1("".join(h).encode()).hexdigest()[:12], "s": round(time.time() - t0, 1)}


LAYER = r'''
import os, sys, numpy as np, json
sys.path.insert(0, os.environ["LRT_DIR"])
from ai_edge_litert.interpreter import Interpreter, OpResolverType as O
_, model, x, kern, out = sys.argv
it = Interpreter(model_path=model, num_threads=1, experimental_op_resolver_type={"OPT": O.BUILTIN_WITHOUT_DEFAULT_DELEGATES, "XNN": O.AUTO}[kern]); it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], np.load(x)); it.invoke()
np.savez(out, **{str(d["index"]): it.get_tensor(d["index"]) for d in it.get_output_details()})
'''


def layers(f):
    """Per operation: difference between XNNPACK and built-in kernels, in quantisation steps."""
    from PIL import Image
    from tensorflow.lite.python import schema_py_generated as sch
    from tensorflow.lite.tools import flatbuffer_utils as fu
    pathlib.Path("/kaggle/working/layer.py").write_text(LAYER); xp = str(W / "x.npy")
    np.save(xp, common.letterbox(Image.open(VAL / f"{EVS['first'][0]:012d}.jpg").convert("RGB"))[0][None])
    m0 = fu.read_model(str(MOD[f])); g = m0.subgraphs[0]; code = {v: k for k, v in vars(sch.BuiltinOperator).items() if isinstance(v, int)}
    oc = lambda o: code.get(max(m0.operatorCodes[o.opcodeIndex].builtinCode, m0.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?")
    ops = [(i, oc(o), int(o.outputs[0])) for i, o in enumerate(g.operators)]; orig = [int(x) for x in g.outputs]
    info = {t: (g.tensors[t].name.decode()[-70:], [int(z) for z in g.tensors[t].shape], float(g.tensors[t].quantization.scale[0]) if g.tensors[t].quantization is not None and g.tensors[t].quantization.scale is not None and len(g.tensors[t].quantization.scale) else None) for _, _, t in ops}

    def cmp(extra, v):
        g.outputs = orig + [t for t in extra if t not in orig]; m0.signatureDefs = []; p = str(W / "cut.tflite"); fu.write_model(m0, p); a = {}
        for k in ("OPT", "XNN"):
            o = str(W / f"{k}.npz"); r = subprocess.run([PY, "/kaggle/working/layer.py", p, xp, k, o], capture_output=True, text=True, env={**os.environ, "LRT_DIR": lib(v)})
            if r.returncode: raise RuntimeError(r.stderr[-400:])
            a[k] = dict(np.load(o))
        z = {}
        for t in a["OPT"]:
            x, y = a["OPT"][t].astype(np.float64).ravel(), a["XNN"][t].astype(np.float64).ravel(); d = np.abs(x - y)
            z[int(t)] = [round(float(d.max()), 4), round(float(d.mean()), 4), round(float(np.corrcoef(x, y)[0, 1]), 4) if x.std() > 0 and y.std() > 0 else None]
        return z
    res = {"n_ops": len(ops), "orig_outputs": orig, "ops": [[i, n, t, *info[t]] for i, n, t in ops]}
    for v in ("2.1.2", "2.3.0"):
        base = cmp([], v); full = cmp([t for _, _, t in ops], v); res[v] = {"final_plain": {t: base[t] for t in orig}, "final_all_exposed": {t: full[t] for t in orig}, "all_exposed": [[i, n, *full[t]] for i, n, t in ops if t in full]}
        bad = [j for j, (i, n, t) in enumerate(ops) if t in full and full[t][2] is not None and full[t][2] < 0.95]
        pick = sorted(set(range(0, len(ops), 40 if PART == "smoke" else 8)) | (set(range(max(0, bad[0] - 6), min(len(ops), bad[0] + 7))) if bad else set())); one = []
        for j in pick:
            i, n, t = ops[j]
            try: z = cmp([t], v); one.append([i, n, *z[t], min((z[q][2] if z[q][2] is not None else 0) for q in orig)])
            except BaseException as e: one.append([i, n, repr(e)[-200:]])  # noqa: BLE001
        res[v]["one_exposed"] = one; report["layers_" + f] = res; save()
    return res


def minimal():
    """One-operation BATCH_MATMUL models (cause found on ARM: second matrix with a nonzero zero point)."""
    ok = [v for v in ["2.1.2"] + [v for v in VERS if v != "2.1.2"] if not lib_error(v)]; p = pathlib.Path("/kaggle/working/minimal_bmm.py"); p.write_text(MINI)
    r = subprocess.run([PY, str(p), str(LIB), str(W / "bmm"), str(OUT / "minimal_bmm.json"), *ok], capture_output=True, text=True); return {"tail": (r.stdout + r.stderr)[-6000:]}


def lib_error(v):
    try: lib(v)
    except RuntimeError as e: return str(e)


step("env312", env312)
if PART in ("versions", "smoke"): step("minimal", minimal)
step("float", lambda: fp32_torch_eval("first"))
if PART in ("versions", "smoke", "recheck"):
    for v in VERS:
        for k, f in enumerate(FILES):
            step(f"v|{v}|{f}|XNN", lambda: run(v, f, "XNN"))
            if k < 2: step(f"v|{v}|{f}|OPT", lambda: run(v, f, "OPT"))
if PART in ("trigger", "smoke"):
    for f in FILES:
        for name, bits, need in (("auto", None, None), ("AVX", "10", "avx"), ("AVX2", "20", "avx2"), ("AVX512", "40", "avx512f")):
            if need and need not in report["flags"]: report[f"path|{f}|{name}"] = {"error": "not on this processor"}; continue
            step(f"path|{f}|{name}", lambda: run("2.1.2", f, "OPT", {"RUY_PATHS": bits} if bits else None, "_" + name))
    for f in FILES[:2]: step("layers|" + f, lambda: layers(f) and {"ok": True})
report["total_wall_s"] = round(time.time() - T0, 1); save(); pathlib.Path("/kaggle/working/params.pt").unlink(missing_ok=True)
