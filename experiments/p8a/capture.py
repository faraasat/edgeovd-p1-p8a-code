"""P8-null A generality study: capture post-NMS detection pools of two open-vocabulary detectors on LVIS val.
Measurement only. ultralytics (AGPL) is imported here only; OWLv2 (Apache-2.0) comes from transformers.
Protocol: docs/phases/p8a-generality-prereg.md (committed before any confirmatory run).

  python capture.py meta  LVIS_VAL.json OUTDIR                       # image list + names, no model
  python capture.py run   LVIS_VAL.json OUTDIR MODEL [--sets=t0,tune2,confirm] [--limit=N] [--shard=250]
MODEL: yw (YOLO-World S v2, ultralytics, imgsz 640) | owl (google/owlv2-base-patch16, fp16, 960 px)

Per image the top K=12000 (anchor/patch, class) candidates with score > 0.001 are kept (as in the original
study), per-class NMS runs at IoU 0.5/0.6/0.7/0.8 and class-agnostic NMS at 0.7 (top 1000 kept, score order).
OWLv2 also runs two prompt variants ("a photo of a {name}", synonym mean) at per-class IoU 0.7.
Shards (npz) hold flat arrays per config: <cfg>_img (global image position), _box (xyxy px), _score, _cls.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

K = 12000
PROMPTS = ("name", "photo", "syn")  # set from --prompts=name for the Open Images run (one prompt per class)
POOL = 1000
IOUS = (0.5, 0.6, 0.7, 0.8)


def build_meta(ann_path: str) -> dict:
    ann = json.loads(pathlib.Path(ann_path).read_text())
    cats = sorted(ann["categories"], key=lambda c: c["id"])
    names = [c["name"].replace("_", " ") for c in cats]
    syns = [list(dict.fromkeys(s.replace("_", " ") for s in c["synonyms"])) for c in cats]
    mini = sorted(im["id"] for im in ann["images"] if "/val2017/" in im["coco_url"])
    order = [int(i) for i in np.random.default_rng(0).permutation(mini)]  # seed-0 permutation, as the original study
    url = {im["id"]: im["coco_url"] for im in ann["images"]}
    rest = sorted(im["id"] for im in ann["images"] if "/val2017/" not in im["coco_url"])
    rest = [int(i) for i in np.random.default_rng(1).permutation(rest)]
    imgs = [{"id": i, "url": url[i], "set": "tune"} for i in order[:1000]]  # code smoke tests only
    imgs += [{"id": i, "url": url[i], "set": "t0"} for i in order[1000:2000]]  # original test split
    imgs += [{"id": i, "url": url[i], "set": "tune2"} for i in rest[:2000]]
    imgs += [{"id": i, "url": url[i], "set": "confirm"} for i in rest[2000:]]
    return {"names": names, "syns": syns, "images": imgs}


def fetch(url: str) -> bytes:
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                b = r.read()
            if len(b) > 1000:
                return b
        except OSError:
            pass
        time.sleep(1 + 2 * k)
    return b""


def pools_from(box, score, cls, ious, agn, torch, tv):
    """box [n,4], score [n], cls [n] sorted by score desc (torch, same device). Returns {cfg: (idx tensor)}."""
    out = {}
    # class-offset trick in float64 (torchvision's batched_nms falls back to a per-class Python loop above 20000 box coordinates)
    ob = box.double() + (cls.double() * (box.double().max() + 1.0))[:, None]
    for t in ious:
        out[f"iou{t}"] = tv.ops.nms(ob, score.double(), t)[:POOL]
    if agn:
        out["agn0.7"] = tv.ops.nms(box, score, 0.7)[:POOL]
    return out


class Sink:
    def __init__(self):
        self.d = {}

    def add(self, cfg, pos, box, score, cls):
        e = self.d.setdefault(cfg, {"img": [], "box": [], "score": [], "cls": []})
        e["img"].append(np.full(len(score), pos, np.int32))
        e["box"].append(box.astype(np.float32))
        e["score"].append(score.astype(np.float32))
        e["cls"].append(cls.astype(np.int16))

    def save(self, path, extra):
        import shutil
        import tempfile

        flat = {f"{c}_{k}": np.concatenate(v) if v else np.zeros(0) for c, e in self.d.items() for k, v in e.items()}
        tmp = tempfile.mktemp(suffix=".npz")  # gcsfuse needs sequential writes: write locally, then copy
        np.savez_compressed(tmp, **flat, **extra)
        shutil.copyfile(tmp, str(path) + ".part")
        pathlib.Path(tmp).unlink()
        pathlib.Path(str(path) + ".part").rename(path)


def run_yw(meta, todo, out, shard, dev):
    import torch
    import torchvision as tv
    import ultralytics
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops
    import cv2

    cap = {}
    orig = DetectionPredictor.postprocess

    def post(self, preds, img, orig_imgs, *a, **k):
        p = preds[0] if isinstance(preds, (list, tuple)) else preds
        cap["pred"], cap["shape"] = p.detach().clone(), tuple(img.shape[2:])
        return orig(self, preds, img, orig_imgs, *a, **k)

    DetectionPredictor.postprocess = post
    yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt")
    yw.set_classes(meta["names"])
    print("ultralytics", ultralytics.__version__, "torch", torch.__version__, flush=True)
    t0 = time.time()
    ex = ThreadPoolExecutor(32)
    starts = [s for s in range(0, len(todo), shard) if not (out / f"yw_{todo[s][0]:06d}.npz").exists()]
    fut = {s: [ex.submit(fetch, t[1]["url"]) for t in todo[s : s + shard]] for s in starts[:2]}
    for n, s in enumerate(starts):
        f = out / f"yw_{todo[s][0]:06d}.npz"
        chunk = todo[s : s + shard]
        t1 = time.time()
        blobs = [x.result() for x in fut.pop(s)]
        if n + 2 < len(starts):
            s2 = starts[n + 2]
            fut[s2] = [ex.submit(fetch, t[1]["url"]) for t in todo[s2 : s2 + shard]]
        t_fetch = time.time() - t1
        sink, nt, hw = Sink(), [], []
        for (pos, im), b in zip(chunk, blobs):
            arr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None
            if arr is None:
                raise RuntimeError(f"image {im['id']} failed")
            r = yw.predict(arr, imgsz=640, conf=0.9, iou=0.7, max_det=1, verbose=False, device=dev)[0]  # raw tensor is hooked; own NMS below
            pred = cap["pred"][0].T
            xyxy = ops.xywh2xyxy(pred[:, :4])
            sc = pred[:, 4:]
            ai, ci = torch.nonzero(sc > 0.001, as_tuple=True)
            sv = sc[ai, ci]
            nt.append(len(sv))
            top = torch.topk(sv, min(K, len(sv))).indices
            ai, ci, sv = ai[top], ci[top], sv[top]
            bx = ops.scale_boxes(cap["shape"], xyxy[ai].clone(), r.orig_shape)
            for cfg, keep in pools_from(bx, sv, ci, IOUS, True, torch, tv).items():
                sink.add(cfg, pos, bx[keep].cpu().numpy(), sv[keep].cpu().numpy(), ci[keep].cpu().numpy())
            hw.append(r.orig_shape)
        sink.save(f, {"pos": np.array([p for p, _ in chunk]), "n_total": np.array(nt), "hw": np.array(hw)})
        print("yw", s + len(chunk), len(todo), f"{time.time() - t0:.0f}s fetch_wait={t_fetch:.0f}s", flush=True)


def run_owl(meta, todo, out, shard, dev, bs=8):
    import torch
    import torch.nn.functional as F
    import torchvision as tv
    import transformers
    from PIL import Image
    import io

    name = "google/owlv2-base-patch16"
    for k in range(8):
        try:
            model = transformers.Owlv2ForObjectDetection.from_pretrained(name).to(dev).half().eval()
            tok = transformers.AutoTokenizer.from_pretrained(name)
            break
        except Exception as e:  # HF rate limit from Cloud Run
            print("hf retry", k, e, flush=True)
            time.sleep(20 * (k + 1))
    print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)

    def temb(texts):
        out_ = []
        for i in range(0, len(texts), 128):
            t = tok(texts[i : i + 128], padding="max_length", max_length=16, truncation=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out_.append(model.owlv2.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask).float())
        e = torch.cat(out_)
        return e / e.norm(dim=-1, keepdim=True)

    names, syns = meta["names"], meta["syns"]
    q = {"name": temb(names)}
    if "photo" in PROMPTS:
        q["photo"] = temb([f"a photo of a {n}" for n in names])
    flat = [s for ss in syns for s in ss]
    se = temb(flat)
    own = torch.tensor([i for i, ss in enumerate(syns) for _ in ss], device=dev)
    mean = torch.zeros(len(names), se.shape[1], device=dev).index_add_(0, own, se)
    if "syn" in PROMPTS:
        q["syn"] = mean / mean.norm(dim=-1, keepdim=True)
    q = {k: v.half()[None] for k, v in q.items()}
    mu = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)

    def prep(b):
        im = torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))).permute(2, 0, 1).float().div(255)
        h, w = im.shape[1:]
        S = max(h, w)
        pad = torch.full((3, S, S), 0.5)
        pad[:, :h, :w] = im
        pad = F.interpolate(pad[None], size=(960, 960), mode="bilinear", antialias=True, align_corners=False)
        return pad[0], (h, w)

    t0 = time.time()
    ex = ThreadPoolExecutor(32)
    starts = [s for s in range(0, len(todo), shard) if not (out / f"owl_{todo[s][0]:06d}.npz").exists()]
    fetch_prep = lambda t: prep(fetch(t[1]["url"]))
    fut = {s: [ex.submit(fetch_prep, t) for t in todo[s : s + shard]] for s in starts[:2]}
    for n, s in enumerate(starts):
        f = out / f"owl_{todo[s][0]:06d}.npz"
        chunk = todo[s : s + shard]
        t1 = time.time()
        prepped = [x.result() for x in fut.pop(s)]
        if n + 2 < len(starts):
            s2 = starts[n + 2]
            fut[s2] = [ex.submit(fetch_prep, t) for t in todo[s2 : s2 + shard]]
        t_fetch = time.time() - t1
        sink, nt, hw = Sink(), [], []
        for b0 in range(0, len(chunk), bs):
            part = prepped[b0 : b0 + bs]
            x = torch.stack([p for p, _ in part]).to(dev)
            x = ((x - mu) / sd).half()
            with torch.no_grad():
                fmap, _ = model.image_embedder(pixel_values=x)
                B, ph, pw, D = fmap.shape
                feats = fmap.reshape(B, ph * pw, D)
                boxes = model.box_predictor(feats, fmap)  # cxcywh in [0,1] of the padded square
                logits = {k: model.class_predictor(feats, v.expand(B, -1, -1), None)[0] for k, v in q.items()}
            for j, (_, (h, w)) in enumerate(part):
                pos = chunk[b0 + j][0]
                S = float(max(h, w))
                cx, cy, bw, bh = boxes[j].float().unbind(-1)
                xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * S
                xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
                xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
                for pk in PROMPTS:
                    sc = torch.sigmoid(logits[pk][j].float())  # [3600, 1203]
                    flat_sc = sc.flatten()
                    nn = int((flat_sc > 0.001).sum())
                    if pk == "name":
                        nt.append(nn)
                    top = torch.topk(flat_sc, min(K, nn))
                    pi, ci = top.indices // sc.shape[1], top.indices % sc.shape[1]
                    bx = xyxy[pi]
                    if pk == "name":
                        pools = pools_from(bx, top.values, ci, IOUS, True, torch, tv)
                    else:
                        pools = {f"{pk}_iou0.7": pools_from(bx, top.values, ci, (0.7,), False, torch, tv)["iou0.7"]}
                    for cfg, keep in pools.items():
                        sink.add(cfg, pos, bx[keep].cpu().numpy(), top.values[keep].cpu().numpy(), ci[keep].cpu().numpy())
                hw.append((h, w))
        sink.save(f, {"pos": np.array([p for p, _ in chunk]), "n_total": np.array(nt), "hw": np.array(hw)})
        print("owl", s + len(chunk), len(todo), f"{time.time() - t0:.0f}s fetch_wait={t_fetch:.0f}s", flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
    cmd, ann, outd = args[:3]
    out = pathlib.Path(outd)
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "meta.json"
    if not mf.exists():
        mf.write_text(json.dumps(build_meta(ann)))
    meta = json.loads(mf.read_text())
    if cmd == "meta":
        from collections import Counter
        print(Counter(i["set"] for i in meta["images"]))
        return
    model = args[3]
    sets = set(opts.get("sets", "t0,tune2,confirm").split(","))
    todo = [(p, im) for p, im in enumerate(meta["images"]) if im["set"] in sets]
    if "limit" in opts:
        todo = todo[: int(opts["limit"])]
    import torch

    dev = opts.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    shard = int(opts.get("shard", 250))
    global PROMPTS
    PROMPTS = tuple(opts.get("prompts", "name,photo,syn").split(","))
    (run_yw if model == "yw" else run_owl)(meta, todo, out, shard, dev)


if __name__ == "__main__":
    main()
