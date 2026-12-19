"""P1 generality: OWLv2 (Apache-2.0) detections for the vocabulary scan. Same output layout as experiments/p1_r2/ctx/vocab_capture.py:
OUT/<cfg>/<path>/dets_XXXXX.npz (pos, box xyxy original pixels, score, cls = class index). Paths std (filter E after cap) and ctrl (drop non-E first).
usage: python owl_capture.py IMG_ORDER.json SETS.json IMGDIR NAMES.json OUT --ids=lvis|oi --sizes=80,160,320,640,1203 --lo=0 --hi=2000 --maxdet=1000,10000
Image cache: per-image class embeddings are kept in memory only; vocabulary configs are evaluated per image from one forward pass."""
import json, pathlib, sys, time
import numpy as np, torch
from PIL import Image
from torchvision.ops import batched_nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
order_f, sets_f, imgdir, names_f, outdir = a
lo, hi = int(o.get("lo", 0)), int(o.get("hi", 2000)); caps = [int(c) for c in o.get("maxdet", "1000,10000").split(",")]
sizes = [int(s) for s in o["sizes"].split(",")]; oi = o.get("ids") == "oi"; SHARD = 100
sets = json.load(open(sets_f)); E = sets["E"]; ne = len(E); names = json.load(open(names_f)); order = json.load(open(order_f))
oi_ids = sets.get("oi_ids")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").eval().to(dev)
N = len(names)
with torch.no_grad():
    t = proc.tokenizer([f"a photo of a {n}" for n in names], padding="max_length", max_length=16, return_tensors="pt", truncation=True)
    te = []
    for i in range(0, N, 100):
        te.append(model.owlv2.get_text_features(input_ids=t["input_ids"][i:i+100].to(dev), attention_mask=t["attention_mask"][i:i+100].to(dev)))
    te = [x.pooler_output if hasattr(x, "pooler_output") else x for x in te]
    TE = torch.cat([x.float().cpu() for x in te])
def cfgs():
    res = []
    for s in sizes:
        if s == 80: res.append(("v80", E))
        elif s == N: res.append((f"v{s}", E + [c for c in range(N) if c not in set(E)]))
        else:
            for d in range(3):
                res.append((f"v{s}_d{d}", E + [c for c in sets["draw_perm"][str(d)] ][: s - ne]))
    return res
CF = cfgs()
for _, V in CF: assert len(set(V)) == len(V)
for cfg, V in CF:
    for cap in caps:
        for p in ("std", "ctrl"): (pathlib.Path(outdir) / f"cap{cap}" / cfg / p).mkdir(parents=True, exist_ok=True)

def img_path(k):
    return pathlib.Path(imgdir) / (f"{oi_ids[k]}.jpg" if oi else f"{order[k]:012d}.jpg")

def run_image(k):
    im = Image.open(img_path(k)).convert("RGB"); w, h = im.size
    px = proc(images=im, return_tensors="pt")["pixel_values"].to(dev)
    with torch.no_grad():
        fm, _ = model.image_embedder(pixel_values=px)[:2]
        b, hh, ww, d = fm.shape; feats = fm.reshape(b, hh * ww, d)
        boxes = model.box_predictor(feats, fm)[0].float().cpu()  # cxcywh normalised to padded square
        qe = TE.to(dev)[None]
        logits, _ = model.class_predictor(feats, qe, None)
    logits = logits[0].float().cpu()  # [3600, N]
    s = max(w, h); cx, cy, bw, bh = boxes.unbind(-1)
    xyxy = torch.stack([(cx - bw / 2) * s, (cy - bh / 2) * s, (cx + bw / 2) * s, (cy + bh / 2) * s], -1)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w); xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
    return torch.sigmoid(logits), xyxy

def decode(prob, xyxy, V, only_E, cap):
    cols = torch.tensor(V[:ne] if only_E else V)
    P = prob[:, cols]  # [3600, nv]
    ii, jj = torch.nonzero(P > 0.001, as_tuple=True)
    sc = P[ii, jj]
    if len(sc) > 30000:
        top = torch.topk(sc, 30000).indices; ii, jj, sc = ii[top], jj[top], sc[top]
    bx = xyxy[ii]
    keep = batched_nms(bx, sc, jj, 0.7)[:cap]
    return bx[keep], sc[keep], cols[jj[keep]], jj[keep]

t0 = time.time()
for s0 in range(lo, hi, SHARD):
    marker = pathlib.Path(outdir) / f"cap{caps[-1]}" / CF[-1][0] / "ctrl" / f"dets_{s0:05d}.npz"
    if marker.exists(): continue
    acc = {}
    for k in range(s0, min(s0 + SHARD, hi)):
        prob, xyxy = run_image(k)
        for cfg, V in CF:
            for cap in caps:
                for p in ("std", "ctrl"):
                    bx, sc, cl, jj = decode(prob, xyxy, V, p == "ctrl", cap)
                    if p == "std":
                        m = jj < ne; bx, sc, cl = bx[m], sc[m], cl[m]
                    r = acc.setdefault((cap, cfg, p), ([], [], [], []))
                    r[0].append(np.full(len(sc), k, np.int32)); r[1].append(bx.numpy().astype(np.float32))
                    r[2].append(sc.numpy().astype(np.float32)); r[3].append(cl.numpy().astype(np.int16))
    for (cap, cfg, p), r in acc.items():
        pos, box, sc, cl = (np.concatenate(x) if len(x[0]) else np.zeros(0) for x in r)
        np.savez_compressed(pathlib.Path(outdir) / f"cap{cap}" / cfg / p / f"dets_{s0:05d}.npz", pos=pos, box=box.reshape(-1, 4), score=sc, cls=cl)
    print(s0 + SHARD, hi, f"{time.time()-t0:.0f}s", flush=True)
