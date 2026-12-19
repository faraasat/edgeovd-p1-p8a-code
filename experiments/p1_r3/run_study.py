"""P1 round 2 study runner: simulated W8A8 PTQ calibration-draw study for YOLO-World S v2 (yw) and OWLv2 B/16 ensemble (owl).
usage: python run_study.py MODEL WORK OUT --sizes=8,32,128 --seeds=0-9 --n_eval=1000 [--local=1 for smoke (no AP)]
WORK holds in/ (lvis_v1_val.json, draws.json, img_order.json, names.json, emb.npz) and image caches. One JSON per (size, seed) in OUT."""
import json, os, pathlib, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import quantsim as Q

a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
MODEL, WORK, OUT = a[0], pathlib.Path(a[1]), pathlib.Path(a[2]); OUT.mkdir(parents=True, exist_ok=True)
SIZES = [int(s) for s in o.get("sizes", "8,32,128").split(",")]
lo_s, hi_s = (o.get("seeds", "0-9").split("-") + [None])[:2]; SEEDS = list(range(int(lo_s), int(hi_s or lo_s) + 1))
USE = o.get("est", ",".join(Q.EST)).split(","); CFG = o.get("cfg", "").split(",") if o.get("cfg") else None
if CFG: Q.ACTIVE = {c.replace("ada_", "") for c in CFG}; N_EVAL = int(o.get("n_eval", 1000)); LOCAL = o.get("local") == "1"; NW = int(o.get("workers", 4))
dev = o.get("dev") or ("cuda" if torch.cuda.is_available() else "cpu")
draws = json.load(open(WORK / "in/draws.json"))["draws"]; order = json.load(open(WORK / "in/img_order.json")); names = json.load(open(WORK / "in/names.json"))
ann = json.load(open(WORK / "in/lvis_v1_val.json")); cat_ids = [c["id"] for c in sorted(ann["categories"], key=lambda c: c["id"])]
EV = order[:N_EVAL]; (WORK / "tr").mkdir(exist_ok=True); (WORK / "va").mkdir(exist_ok=True)


def fetch(split, iid):
    p = WORK / ("tr" if split == "train2017" else "va") / f"{iid:012d}.jpg"
    for _ in range(8):
        if p.exists() and p.stat().st_size > 1000: return p
        try: urllib.request.urlretrieve(f"http://images.cocodataset.org/{split}/{iid:012d}.jpg", p)
        except OSError: time.sleep(2)
    raise RuntimeError(iid)


def fetch_all(split, ids):
    with ThreadPoolExecutor(16) as ex: return list(ex.map(lambda i: fetch(split, i), ids))


# ---------------- model adapters: prep(path)->(tensor, meta), forward(tensor)->raw, decode(raw, meta, img_id)->dets ----------------
if MODEL == "yw":
    import ultralytics
    from torchvision.ops import batched_nms
    try: from ultralytics.utils.nms import non_max_suppression as nms_fn
    except Exception: from ultralytics.utils.ops import non_max_suppression as nms_fn
    yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt"); net = yw.model
    emb = np.load(WORK / "in/emb.npz")["name"]
    net.txt_feats = torch.from_numpy(emb)[None].to(net.txt_feats.dtype); net.model[-1].nc = len(names)
    net.model[-1].no = len(names) + net.model[-1].reg_max * 4
    net = net.fuse().eval().to(dev)
    FB = o.get("fallback") == "1"
    qm = Q.wrap(net, lambda n, m: isinstance(m, torch.nn.Conv2d) and not (FB and ".22." in n), qout=lambda n: (not FB) and re.search(r"cv[23]\.\d\.2$", n) is not None)

    def prep(path):
        im = Image.open(path).convert("RGB"); w, h = im.size; r = min(640 / w, 640 / h); nw, nh = round(w * r), round(h * r)
        cv = Image.new("RGB", (640, 640), (114, 114, 114)); px, py = (640 - nw) // 2, (640 - nh) // 2
        cv.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
        return torch.from_numpy(np.asarray(cv, dtype=np.float32).transpose(2, 0, 1) / 255), (r, px, py)

    def forward(x):
        y = net(x[None].to(dev)); return y[0] if isinstance(y, (list, tuple)) else y

    def decode(y, meta, iid):
        r, px, py = meta
        d = nms_fn(y, 0.001, 0.7, multi_label=True, max_det=300)[0].float().cpu().numpy()
        return [{"image_id": int(iid), "category_id": int(cat_ids[int(c)]), "bbox": [float((x1 - px) / r), float((y1 - py) / r), float((x2 - x1) / r), float((y2 - y1) / r)], "score": float(s)}
                for x1, y1, x2, y2, s, c in d]
else:
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    from torchvision.ops import batched_nms
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    net = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").eval().to(dev)
    with torch.no_grad():
        t = proc.tokenizer([f"a photo of a {n}" for n in names], padding="max_length", max_length=16, return_tensors="pt", truncation=True)
        te = []
        for i in range(0, len(names), 100):
            x = net.owlv2.get_text_features(input_ids=t["input_ids"][i:i + 100].to(dev), attention_mask=t["attention_mask"][i:i + 100].to(dev))
            te.append((x.pooler_output if hasattr(x, "pooler_output") else x).float())
        TE = torch.cat(te)[None]
    FB = o.get("fallback") == "1"
    qm = Q.wrap(net, lambda n, m: n.startswith("owlv2.vision_model") and (not FB or re.search(r"(q_proj|k_proj|v_proj|out_proj|fc1)$", n) is not None))

    def prep(path):
        im = Image.open(path).convert("RGB"); w, h = im.size
        return proc(images=im, return_tensors="pt")["pixel_values"][0], (w, h)

    def forward(x):
        fm, _ = net.image_embedder(pixel_values=x[None].to(dev))[:2]
        b, hh, ww, d = fm.shape; feats = fm.reshape(b, hh * ww, d)
        boxes = net.box_predictor(feats, fm)[0].float(); logits, _ = net.class_predictor(feats, TE, None)
        return boxes, logits[0].float()

    def decode(raw, meta, iid):
        boxes, logits = raw; w, h = meta; s = max(w, h); P = torch.sigmoid(logits)
        ii, jj = torch.nonzero(P > 0.001, as_tuple=True); sc = P[ii, jj]
        if len(sc) > 30000:
            top = torch.topk(sc, 30000).indices; ii, jj, sc = ii[top], jj[top], sc[top]
        cx, cy, bw, bh = boxes.unbind(-1)
        xy = torch.stack([(cx - bw / 2) * s, (cy - bh / 2) * s, (cx + bw / 2) * s, (cy + bh / 2) * s], -1)
        xy[:, 0::2] = xy[:, 0::2].clamp(0, w); xy[:, 1::2] = xy[:, 1::2].clamp(0, h)
        bx = xy[ii]; keep = batched_nms(bx, sc, jj, 0.7)[:300]
        bx, sc, cl = bx[keep].cpu().numpy(), sc[keep].cpu().numpy(), jj[keep].cpu().numpy()
        return [{"image_id": int(iid), "category_id": int(cat_ids[int(c)]), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s_)} for b, s_, c in zip(bx, sc, cl)]


class DS(torch.utils.data.Dataset):
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return prep(s.p[i])


def loader(paths): return torch.utils.data.DataLoader(DS(paths), batch_size=None, shuffle=False, num_workers=NW)


def lvis_eval(dets):
    for a_, t in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, a_): setattr(np, a_, t)
    from lvis import LVIS, LVISEval, LVISResults
    gt = LVIS(str(WORK / "in/lvis_v1_val.json")); res = LVISResults(gt, dets, max_dets=300)
    e = LVISEval(gt, res, "bbox"); e.params.img_ids = [int(i) for i in EV]; e.params.max_dets = 300; e.run(); r = e.get_results()
    return {k: float(r[k]) * 100 for k in ("AP", "APr", "APc", "APf")}


DIAG = {}; HASH = {}


def eval_all(ests):
    """one pass over eval images; ests = list of (label, mode, e). returns dets per label"""
    paths = fetch_all("val2017", EV); out = {l: [] for l, _, _ in ests}
    with torch.no_grad():
        for k, (x, meta) in enumerate(loader(paths)):
            ref = None
            for l, mode, e in ests:
                Q.ST.mode = mode; Q.ST.e = e; Q.ST.ada = l.startswith("ada_")
                raw = forward(x)
                if k < 20:
                    t = raw[1] if isinstance(raw, tuple) else raw
                    t = torch.sigmoid(t) if MODEL == "owl" else t
                    if mode == "fp32": ref = t
                    else:
                        if ref is None: Q.ST.mode = "fp32"; r0 = forward(x); ref = torch.sigmoid(r0[1]) if MODEL == "owl" else r0; Q.ST.mode = mode
                        DIAG.setdefault(l, []).append(float((t - ref).norm() / ref.norm()))
                out[l] += decode(raw, meta, EV[k])
    import hashlib
    for l, d in out.items(): HASH[l] = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()
    Q.ST.mode = "fp32"; return out


def score(dets_by):
    if LOCAL: return {l: {"n_dets": len(d)} for l, d in dets_by.items()}
    from multiprocessing import get_context
    with get_context("fork").Pool(min(4, len(dets_by))) as p:
        rs = p.map(lvis_eval, list(dets_by.values()))
    return dict(zip(dets_by.keys(), rs))


t0 = time.time()
fetch_all("val2017", EV)
f32 = OUT / "fp32.json"
if not f32.exists():
    r = score(eval_all([("fp32", "fp32", 0)])); json.dump(r["fp32"], open(f32, "w")); print("fp32", r, f"{time.time()-t0:.0f}s", flush=True)
for size in SIZES:
    for seed in SEEDS:
        fo = OUT / f"{MODEL}_n{size}_s{seed}.json"
        if fo.exists(): continue
        ids = sorted(draws[f"lvis_n{size}_s{seed}"]["ids"]); paths = fetch_all("train2017", ids)
        def run_images():
            with torch.no_grad():
                for x, _ in loader(paths): Q.ST.mode = Q.ST.mode; net_forward(x)
        net_forward = lambda x: forward(x)
        stats = Q.calibrate(qm, run_images, dev)
        flips = None
        if CFG and any(c.startswith("ada_") for c in CFG):
            Q.ROWS_PER_IMG = max(Q.ROWS_CAP // len(ids), 16); ta = time.time()
            flips = Q.adaround_all(qm, run_images); print("adaround done", f"{time.time()-ta:.0f}s flips={flips:.4f}", flush=True)
        tc = time.time(); print("calib done", f"{tc-t0:.0f}s", flush=True)
        dets = eval_all([(c, "quant", Q.EST.index(c.replace("ada_", ""))) for c in CFG] if CFG else [(e, "quant", i) for i, e in enumerate(Q.EST) if e in USE]); te_ = time.time(); print("eval fwd done", f"{te_-tc:.0f}s", flush=True)
        res = score(dets); print("lvis eval done", f"{time.time()-te_:.0f}s", flush=True)
        rg = {s.name: {"gmin": s.gmin, "gmax": s.gmax, "pmin_mean": float(s.pmin.mean()), "pmax_mean": float(s.pmax.mean()), "pmax": s.pmax.tolist(), "rng": s.rng.cpu().tolist()} for s in stats}
        json.dump({"size": size, "seed": seed, "ap": res, "ranges": rg, "n_stats": len(stats), "ada_flip_frac": flips, "dets_sha1": dict(HASH), "gpu": (torch.cuda.get_device_name(0) + " " + str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))) if torch.cuda.is_available() else "cpu", "torch": torch.__version__, "rel_l2_first20": {k: float(np.mean(v)) for k, v in DIAG.items()}, "wall_s": time.time() - t0}, open(fo, "w"))
        print(MODEL, size, seed, {k: round(v.get("AP", 0), 2) for k, v in res.items()}, f"{time.time()-t0:.0f}s", flush=True)
