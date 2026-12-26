"""P8-null A, parts 2 and 3 of docs/phases/p8a-remaining-rows-prereg.md. Free Kaggle T4 x2, private.
driver.py            runs a short trial, then YOLO-World on GPU 0 and OWLv2 on GPU 1, then the evaluation
driver.py yw|owl|check|eval N OUT   one stage (used by the call above)"""
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "src")]
IN = pathlib.Path("/kaggle/input")
TEMPLATES = ["a photo of a {}", "a photo of the {}", "a close-up photo of a {}", "a cropped photo of the {}",
             "a bright photo of a {}", "a low resolution photo of a {}", "a photo of a small {}"]
YW, OWL = ("name", "photo", "syn", "def", "namedef", "tpl"), ("name", "def", "namedef", "tpl")


def find(name):
    return next(p for p in IN.rglob(name) if (p.is_file() if "." in name else p.is_dir()))


def setup(out):
    import capture
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    annp = find("lvis_v1_val.json")
    mf = out / "meta.json"
    if not mf.exists():
        tmp = mf.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps(capture.build_meta(str(annp))))
        tmp.rename(mf)
    meta = json.loads(mf.read_text())
    cats = sorted(json.loads(annp.read_text())["categories"], key=lambda c: c["id"])
    meta["defs"] = [c["def"] for c in cats]
    train = find("train2017")
    capture.fetch = lambda url: (train / url.rsplit("/", 1)[1]).read_bytes()
    todo = [(p, im) for p, im in enumerate(meta["images"]) if im["set"] == "confirm"]
    return capture, out, meta, todo


def texts(meta):
    n, d = meta["names"], meta["defs"]
    return {"name": [[x] for x in n], "photo": [[f"a photo of a {x}"] for x in n], "syn": meta["syns"], "def": [[x] for x in d],
            "namedef": [[f"{a}: {b}"] for a, b in zip(n, d)], "tpl": [[t.format(x) for t in TEMPLATES] for x in n]}


def embed(groups, enc):
    """Unit mean of unit text features per class."""
    import torch
    flat = [t for g in groups for t in g]
    e = torch.cat([enc(flat[i:i + 128]) for i in range(0, len(flat), 128)]).float()
    e = e / e.norm(dim=-1, keepdim=True)
    own = torch.tensor([i for i, g in enumerate(groups) for _ in g], device=e.device)
    m = torch.zeros(len(groups), e.shape[1], device=e.device).index_add_(0, own, e)
    return m / m.norm(dim=-1, keepdim=True)


def yw(n, out):
    import clip
    import cv2
    import torch
    import torchvision as tv
    import ultralytics
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops
    capture, out, meta, todo = setup(out)
    todo = todo[:n]
    cm, _ = clip.load("ViT-B/32", device="cuda")
    cm = cm.float().eval()

    def enc(t):
        with torch.no_grad():
            return cm.encode_text(clip.tokenize(t, truncate=True).cuda())
    E = {k: embed(g, enc) for k, g in texts(meta).items()}
    cap, orig = {}, DetectionPredictor.postprocess

    def post(self, preds, img, orig_imgs, *a, **k):
        p = preds[0] if isinstance(preds, (list, tuple)) else preds
        cap["pred"], cap["shape"] = p.detach().clone(), tuple(img.shape[2:])
        return orig(self, preds, img, orig_imgs, *a, **k)
    DetectionPredictor.postprocess = post
    ex, info = ThreadPoolExecutor(4), {"ultralytics": ultralytics.__version__, "torch": torch.__version__}
    read = lambda t: cv2.imdecode(np.frombuffer(capture.fetch(t[1]["url"]), np.uint8), cv2.IMREAD_COLOR)
    for v in YW:
        m = ultralytics.YOLOWorld("yolov8s-worldv2.pt")
        m.set_classes(meta["names"])
        ref = m.model.txt_feats.detach().float().cpu()[0]
        if v == "name":
            info["name_cos_min"] = float((ref * E["name"].cpu()).sum(1).min())
            assert info["name_cos_min"] >= 0.999, info
        m.model.txt_feats = E[v].cpu()[None].to(m.model.txt_feats.dtype)
        t0 = time.time()
        for a in range(0, len(todo), 500):
            f = out / f"yw{v}_{todo[a][0]:06d}.npz"
            if f.exists():
                continue
            sink = capture.Sink()
            for (pos, _im), arr in zip(todo[a:a + 500], ex.map(read, todo[a:a + 500])):
                r = m.predict(arr, imgsz=640, conf=0.9, iou=0.7, max_det=1, verbose=False, device=0)[0]
                pred = cap["pred"][0].T.float()
                sc = pred[:, 4:]
                assert sc.shape[1] == 1203
                ai, ci = torch.nonzero(sc > 0.001, as_tuple=True)
                sv = sc[ai, ci]
                top = torch.topk(sv, min(capture.K, len(sv))).indices
                ai, ci, sv = ai[top], ci[top], sv[top]
                bx = ops.scale_boxes(cap["shape"], ops.xywh2xyxy(pred[ai, :4]), r.orig_shape)
                k = capture.pools_from(bx, sv, ci, (0.7,), False, torch, tv)["iou0.7"]
                sink.add("iou0.7", pos, bx[k].cpu().numpy(), sv[k].cpu().numpy(), ci[k].cpu().numpy())
            sink.save(f, {})
        print("yw", v, len(todo), round(time.time() - t0), "s", flush=True)
    (out / "yw_info.json").write_text(json.dumps(info))


def owl(n, out, check=False):
    """check: official processor and FP32 against our padding and FP16, name prompts only."""
    import io
    import torch
    import torchvision as tv
    import transformers
    import torch.nn.functional as F
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    capture, out, meta, todo = setup(out)
    todo = todo[:n]
    name = "google/owlv2-base-patch16"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    T = texts(meta)
    ex = ThreadPoolExecutor(4)
    mu = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    sd = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    for mode in (("ours", "official") if check else ("ours",)):
        dt = torch.float16 if mode == "ours" else torch.float32
        model = transformers.Owlv2ForObjectDetection.from_pretrained(name).cuda().to(dt).eval()
        proc = transformers.Owlv2ImageProcessor.from_pretrained(name) if mode == "official" else None

        def enc(t):
            q = tok(t, padding="max_length", max_length=16, truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                f = model.owlv2.get_text_features(input_ids=q.input_ids, attention_mask=q.attention_mask)
            return (f if torch.is_tensor(f) else f.pooler_output).float()
        Q = {k: embed(T[k], enc).to(dt)[None] for k in (("name",) if check else OWL)}

        def prep(t):
            im = Image.open(io.BytesIO(capture.fetch(t[1]["url"]))).convert("RGB")
            w, h = im.size
            if proc is not None:
                return proc(images=im, return_tensors="pt").pixel_values[0], (h, w)
            x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255)
            pad = torch.full((3, max(h, w), max(h, w)), 0.5)
            pad[:, :h, :w] = x
            pad = F.interpolate(pad[None], size=(960, 960), mode="bilinear", antialias=True, align_corners=False)[0]
            return (pad - mu) / sd, (h, w)
        t0 = time.time()
        for a in range(0, len(todo), 250):
            tag = f"chk{mode}" if check else "owl"
            f = out / f"{tag}_{todo[a][0]:06d}.npz"
            if f.exists():
                continue
            sink, chunk = capture.Sink(), todo[a:a + 250]
            it = ex.map(prep, chunk)
            for b in range(0, len(chunk), 8):
                part = [next(it) for _ in chunk[b:b + 8]]
                x = torch.stack([p for p, _ in part]).cuda().to(dt)
                with torch.no_grad():
                    fmap = model.image_embedder(pixel_values=x)[0]
                    B, ph, pw, D = fmap.shape
                    feats = fmap.reshape(B, ph * pw, D)
                    boxes = model.box_predictor(feats, fmap)
                    lg = {k: model.class_predictor(feats, v.expand(B, -1, -1), None)[0] for k, v in Q.items()}
                for j, (_, (h, w)) in enumerate(part):
                    cx, cy, bw, bh = boxes[j].float().unbind(-1)
                    xy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * float(max(h, w))
                    xy[:, 0::2] = xy[:, 0::2].clamp(0, w)
                    xy[:, 1::2] = xy[:, 1::2].clamp(0, h)
                    for k in Q:
                        sc = torch.sigmoid(lg[k][j].float()).flatten()
                        top = torch.topk(sc, min(capture.K, int((sc > 0.001).sum())))
                        pi, ci = top.indices // 1203, top.indices % 1203
                        kp = capture.pools_from(xy[pi], top.values, ci, (0.7,), False, torch, tv)["iou0.7"]
                        sink.add("iou0.7" if check else k, chunk[b + j][0], xy[pi][kp].cpu().numpy(), top.values[kp].cpu().numpy(), ci[kp].cpu().numpy())
            sink.save(f, {})
            print(tag, a + len(chunk), len(todo), round(time.time() - t0), "s", flush=True)
        (out / "owl_info.json").write_text(json.dumps({"transformers": transformers.__version__, "torch": torch.__version__}))


def ap_job(a):
    """Bootstrap rows [201, 4] of AP, APr, APc, APf at budgets 300 and 1,000, and per-class AP."""
    n, out, model, cfg, dst = a
    from evaluate import ap_masked, group_means, load_pool
    from selection_large import Set
    from llmcv.cascade import bootstrap_weights
    meta = json.loads((pathlib.Path(out) / "meta.json").read_text())
    left, imgs = n, []
    for im in meta["images"]:  # keep the first n confirm images
        im = dict(im)
        if im["set"] == "confirm":
            left -= 1
            im["set"] = "confirm" if left >= 0 else "rest"
        imgs.append(im)
    S = Set(json.loads(find("lvis_v1_val.json").read_text()), {"images": imgs}, load_pool(out, model, cfg), "confirm")
    W = bootstrap_weights(S.n, 200, seed=0)
    from selection_large import rank_by
    r = rank_by(S.img, S.logit)[S.use]
    res = {}
    for b in (300, 1000):
        ap = ap_masked(S.L, S.tp, S.ign, S.score, r < b, W)
        res[f"B{b}"], res[f"B{b}_apc"] = group_means(ap, S.L.freq) * 100, ap[0] * 100
    np.savez_compressed(dst, **res)
    return str(dst)


def same_boxes(out, n):
    from evaluate import load_pool
    from llmcv.cascade import box_iou
    A, B = (load_pool(out, f"chk{m}", "iou0.7") for m in ("official", "ours"))
    hit = tot = 0
    for i in np.unique(A["img"]):
        a, b = (A["img"] == i) & (A["score"] >= 0.1), (B["img"] == i) & (B["score"] >= 0.05)
        tot += a.sum()
        if a.any() and b.any():
            iou = box_iou(A["box"][a].astype(float), B["box"][b].astype(float)) * (A["cls"][a][:, None] == B["cls"][b][None])
            hit += (iou.max(1) >= 0.9).sum()
    return {"boxes": int(tot), "with_partner_pct": round(100 * float(hit) / max(int(tot), 1), 2)}


def evaluate_all(n, out, dst):
    from multiprocessing import Pool
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(n, out, f"yw{v}", "iou0.7", dst / f"yw__{v}.npz") for v in YW] + [(n, out, "owl", v, dst / f"owl__{v}.npz") for v in OWL]
    nc = min(200, n)
    jobs += [(nc, out, f"chk{m}", "iou0.7", dst / f"chk__{m}.npz") for m in ("ours", "official")]
    with Pool(2, maxtasksperchild=1) as p:
        for x in p.imap_unordered(ap_job, jobs):
            print("scored", x, flush=True)
    R, S = lambda k: np.load(dst / f"{k}.npz"), {"n": n, "AP": {}, "contrasts": {}}
    for m, vs in (("yw", YW), ("owl", OWL)):
        base = R(f"{m}__name")
        for v in vs:
            r = R(f"{m}__{v}")
            S["AP"][f"{m} {v}"] = {b: np.round(r[b][0], 3).tolist() for b in ("B300", "B1000")}
            for b in ("B300", "B1000") if v != "name" else ():
                d = r[b] - base[b]
                se = d[1:].std(0, ddof=1)
                S["contrasts"][f"{m} {v} {b}"] = {g: {"d": round(float(d[0, i]), 3), "ci95": [round(float(d[0, i] + s * 1.96 * se[i]), 3) for s in (-1, 1)],
                                                    "ci_adj": [round(float(d[0, i] + s * 2.73 * se[i]), 3) for s in (-1, 1)]} for i, g in enumerate(("AP", "APr", "APc", "APf"))}
    S["pipeline_check"] = {"images": nc, **{m: np.round(R(f"chk__{m}")["B1000"][0], 3).tolist() for m in ("ours", "official")}, **same_boxes(out, nc)}
    for f in ("yw_info.json", "owl_info.json"):
        S[f[:-5]] = json.loads((pathlib.Path(out) / f).read_text())
    (dst / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1), flush=True)


def full(n, out, dst):
    t0 = time.time()
    me = [sys.executable, str(HERE / "driver.py")]
    a = subprocess.Popen([*me, "yw", str(n), out], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    for st, k in (("owl", n), ("check", min(200, n))):
        subprocess.run([*me, st, str(k), out], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}, check=True)
    assert a.wait() == 0, "yw stage failed"
    print("inference done", round(time.time() - t0), "s", flush=True)
    subprocess.run([*me, "eval", str(n), out, dst], check=True)
    print("all done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        full(24, "/kaggle/temp/trial", "/kaggle/working/trial")
        full(13000, "/kaggle/temp/full", "/kaggle/working/full")
    elif a[0] == "eval":
        evaluate_all(int(a[1]), a[2], a[3])
    elif a[0] == "yw":
        yw(int(a[1]), a[2])
    else:
        owl(int(a[1]), a[2], check=a[0] == "check")
