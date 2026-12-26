"""Time of the detection budget and of the second model on one L4 (docs/phases/p8a-timing-plan.md)."""
import json, pathlib, sys, time
import numpy as np, torch, torch.nn.functional as F, torchvision as tv
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import capture, verify_driver as vd
IN, OUT, D, WARM, N, PASSES = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working"), "cuda:0", 10, 100, 1
Z = np.load(next(IN.rglob("dets.npz"))); names = [str(x) for x in Z["names"]]; tr = next(IN.rglob("train2017")); files = []
for p in Z["confirm_pos"]:
    f = tr / str(Z["urls"][p]).rsplit("/", 1)[1]
    if f.exists(): files.append(f)
    if len(files) == N + WARM: break
ims = [np.asarray(Image.open(f).convert("RGB")).copy() for f in files]; assert len(ims) == N + WARM
def now(): torch.cuda.synchronize(); return time.perf_counter()

def detector_yw():
    import ultralytics
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops
    cap, orig = {}, DetectionPredictor.postprocess
    def post(self, preds, img, orig_imgs, *a, **k):
        cap["t"] = now(); p = preds[0] if isinstance(preds, (list, tuple)) else preds; cap["pred"], cap["shape"] = p.detach().clone(), tuple(img.shape[2:]); return orig(self, preds, img, orig_imgs, *a, **k)
    DetectionPredictor.postprocess = post
    m = ultralytics.YOLOWorld("yolov8s-worldv2.pt"); m.set_classes(names)
    def run(im):
        bgr = im[:, :, ::-1].copy(); t = now(); r = m.predict(bgr, imgsz=640, conf=0.9, iou=0.7, max_det=1, verbose=False, device=0)[0]; return cap["t"] - t, (cap["pred"], cap["shape"], r.orig_shape)
    def cand(raw):
        pred = raw[0][0].T.float(); sc = pred[:, 4:]; ai, ci = torch.nonzero(sc > 0.001, as_tuple=True); sv = sc[ai, ci]; top = torch.topk(sv, min(capture.K, len(sv))).indices
        return ops.scale_boxes(raw[1], ops.xywh2xyxy(pred[ai[top], :4]), raw[2]), sv[top], ci[top]
    return run, cand, {"ultralytics": ultralytics.__version__}

def detector_owl():
    import transformers
    n = "google/owlv2-base-patch16"; model = transformers.Owlv2ForObjectDetection.from_pretrained(n).to(D).half().eval(); tok = transformers.AutoTokenizer.from_pretrained(n); q = []
    with torch.no_grad():
        for i in range(0, len(names), 128):
            t = tok(names[i:i + 128], padding="max_length", max_length=16, truncation=True, return_tensors="pt").to(D); o = model.owlv2.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask)
            q.append((o if torch.is_tensor(o) else o.pooler_output).float())
    q = torch.cat(q); q = (q / q.norm(dim=-1, keepdim=True)).half()[None]
    mu, sd = (torch.tensor(v, device=D).view(1, 3, 1, 1) for v in ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]))
    def run(im):
        t = now(); x = torch.from_numpy(im).to(D).permute(2, 0, 1).float().div(255); h, w = x.shape[1:]; S = max(h, w); pad = torch.full((1, 3, S, S), 0.5, device=D); pad[0, :, :h, :w] = x
        x = ((F.interpolate(pad, size=(960, 960), mode="bilinear", antialias=True, align_corners=False) - mu) / sd).half()
        with torch.no_grad():
            fm, _ = model.image_embedder(pixel_values=x); B, ph, pw, C = fm.shape; ft = fm.reshape(B, ph * pw, C); box = model.box_predictor(ft, fm); lg = model.class_predictor(ft, q, None)[0]
        return now() - t, (box, lg, h, w)
    def cand(raw):
        box, lg, h, w = raw; sc = torch.sigmoid(lg[0].float()); fl = sc.flatten(); top = torch.topk(fl, min(capture.K, int((fl > 0.001).sum()))); pi, ci = top.indices // sc.shape[1], top.indices % sc.shape[1]
        cx, cy, bw, bh = box[0].float().unbind(-1); b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * float(max(h, w)); b[:, 0::2] = b[:, 0::2].clamp(0, w); b[:, 1::2] = b[:, 1::2].clamp(0, h)
        return b[pi], top.values, ci
    return run, cand, {"transformers": transformers.__version__}

prep, score, M = vd.models(names)
T, info, count = {}, {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "images": N, "passes": PASSES}, {}
DET = {"yw": detector_yw(), "owl": detector_owl()}
for run, cand, v in DET.values(): b, s, c = cand(run(ims[0])[1]); print(v, tuple(b.shape), float(s[0]), names[int(c[0])], flush=True); info.update(v)
for det, (run, cand, v) in DET.items():
    for ps in range(PASSES):
        for k, im in enumerate(ims):
            rec = {}; rec["detector"], raw = run(im)
            for B in ((300, 1000) if k % 2 else (1000, 300)):
                t = now(); b, s, c = cand(raw); ob = b.double() + (c.double() * (b.double().max() + 1.0))[:, None]; keep = tv.ops.nms(ob, s.double(), 0.7)[:B]
                boxes, _, cls = b[keep].cpu().numpy(), s[keep].cpu().numpy(), c[keep].cpu().numpy(); rec[f"post{B}"] = now() - t
                if B == 1000: best = boxes, cls
            for n in ("clip", "siglip"):
                for K in ((10, 100, 1000) if k % 3 == 0 else (10, 100)):
                    t = now(); g = torch.from_numpy(im).to(D).permute(2, 0, 1).float() / 255; H, W = im.shape[:2]; X = []
                    for x in best[0][:K]: x0, y0, x1, y1 = vd.crop_box(x, W, H); X.append(prep(n, g[:, y0:y1, x0:x1]))
                    for a in range(0, len(X), 256): score(n, X[a:a + 256], best[1][:K][a:a + 256].astype(int).tolist())
                    rec[f"{n}{K}"] = now() - t
            if k % 10 == 0: print(det, k, flush=True)
            if k >= WARM:
                for a, x in rec.items(): T.setdefault((det, a), []).append((ps, x * 1000))
                count.setdefault(det, []).append(len(best[0]))
        print(det, ps, {a: round(float(np.median([x for p, x in v if p == ps])), 1) for (d, a), v in T.items() if d == det}, flush=True)
R = {f"{d} {a}": {"median": round(float(np.median([x for _, x in v])), 2), "p95": round(float(np.percentile([x for _, x in v], 95)), 2), "n": len(v), "half_medians": [round(float(np.median([x for _, x in h])), 2) for h in (v[:len(v) // 2], v[len(v) // 2:])]} for (d, a), v in T.items()}
(OUT / "timing.json").write_text(json.dumps({"info": info, "boxes_at_1000": {d: [int(np.median(v)), int(min(v))] for d, v in count.items()}, "ms": R}, indent=1)); print(json.dumps(R), flush=True)
