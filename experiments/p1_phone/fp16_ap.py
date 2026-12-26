"""Part 4 of docs/phases/p1-phone-extra-prereg.md: COCO AP on the phone. uv run --with pycocotools --with numpy --with pillow python fp16_ap.py ARM N IMGDIR OUTDIR
Images are prepared and boxes scored on the computer, as in notebooks/kaggle/ovd_int8_v4/r16_ref and rfdetr_s_ops; the phone runs the network. Resumes after a break."""
import json, pathlib, re, shutil, sys, tempfile, time
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from phone_common import *
G = "--use_gpu=true"; F = "--use_xnnpack=true --xnnpack_force_fp16=true"
ARMS = dict(yw_fp32_plain=("yoloworld_s_fp32.tflite", "--use_xnnpack=true", 41.94), yw_fp32_fp16math=("yoloworld_s_fp32.tflite", F, 41.94), yw_dyn_fp16math=("yoloworld_s_dynamic.tflite", F, 40.65),
 rf_fp32_fp16math=("b4_fp32.tflite", F, 55.09), yw_fp32_gpu=("yoloworld_s_fp32.tflite", G, 41.94), yw_dyn_plain=("yoloworld_s_dynamic.tflite", "--use_xnnpack=true", 40.65), rf_fp32_gpu=("b4_fp32.tflite", G, 55.09),
 rf_dyn_gpu=("rfdetr_s_tanh_dynamic_int8.tflite", G, 54.94), rf_dyn_plain=("rfdetr_s_tanh_dynamic_int8.tflite", "--use_xnnpack=true", 54.94), rf_dyn_fp16math=("rfdetr_s_tanh_dynamic_int8.tflite", F, 54.94))
arm, N, IM, OUT = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]).expanduser(), pathlib.Path(sys.argv[4]).expanduser(); model, flags, ref = ARMS[arm]; rf = arm.startswith("rf")
gt = COCO(str(pathlib.Path(__file__).resolve().parents[2] / "data/p13_coco_ann/annotations/instances_val2017.json")); cats = sorted(gt.getCatIds()); ids = sorted(gt.getImgIds())[:N]
def prep(i, shape):
    im = Image.open(IM / f"{i:012d}.jpg").convert("RGB"); w, h = im.size
    if rf:
        x = (np.asarray(im.resize((512, 512), Image.BILINEAR), np.float32) / 255 - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32); m = (w, h)
    else:
        r = min(640 / w, 640 / h); nw, nh = round(w * r), round(h * r); c = Image.new("RGB", (640, 640), (114, 114, 114)); px, py = (640 - nw) // 2, (640 - nh) // 2
        c.paste(im.resize((nw, nh), Image.BILINEAR), (px, py)); x = np.asarray(c, dtype=np.float32) / 255; m = (r, px, py)
    if shape[1] == 3: x = x.transpose(2, 0, 1)
    assert list(x.shape) == shape[1:], (x.shape, shape); return x.astype("<f4").tobytes(), m
def nms(b, s, c, t=.7):
    keep = []; b = b + c[:, None] * 10000.0; ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); o = np.argsort(-s, kind="stable")
    while len(o) and len(keep) < 300:
        i, o = o[0], o[1:]; keep.append(i); wh = np.clip(np.minimum(b[i, 2:], b[o, 2:]) - np.maximum(b[i, :2], b[o, :2]), 0, None); n = wh[:, 0] * wh[:, 1]; o = o[n / (ar[i] + ar[o] - n) <= t]
    return keep
def dets(buf, outs, i, m):
    ys, o = [], 0
    for t in outs: n = int(np.prod(t["shape"])); ys.append(buf[o:o + n].reshape(t["shape"])); o += n
    assert o == len(buf)
    if rf:
        ys = [y.reshape(-1, y.shape[-1]) for y in ys]; bx = next(y for y in ys if y.shape[1] == 4); lg = next(y for y in ys if y.shape[1] > 4); p = 1 / (1 + np.exp(-lg)); p[np.isnan(p) | np.isnan(bx).any(1)[:, None]] = -1; f = p.ravel(); top = np.argsort(-f)[:300]; top = top[f[top] >= 0]; q, c = top // p.shape[1], top % p.shape[1]; b = bx[q]; w, h = m
        return [dict(image_id=i, category_id=int(ci), bbox=[float((v[0] - v[2] / 2) * w), float((v[1] - v[3] / 2) * h), float(v[2] * w), float(v[3] * h)], score=float(s)) for v, ci, s in zip(b, c, f[top])]
    ys = [np.squeeze(y) for y in ys]; ys = [y.T if y.shape[0] < y.shape[1] else y for y in ys]; bx, sc = (ys[0][:, :4], ys[0][:, 4:]) if len(ys) == 1 else sorted(ys, key=lambda y: y.shape[1])
    a, c = np.nonzero((sc > .001) & np.isfinite(bx).all(1)[:, None]); s = sc[a, c]; top = np.argsort(-s)[:3000]; a, c, s = a[top], c[top], s[top]; b = bx[a]; xy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1).astype(np.float64); r, px, py = m; res = []
    for k in nms(xy, s, c): x1, y1, x2, y2 = (xy[k] - [px, py, px, py]) / r; res.append(dict(image_id=i, category_id=cats[int(c[k])], bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s[k])))
    return res
OUT.mkdir(parents=True, exist_ok=True); log = OUT / f"{arm}.jsonl"; done = {json.loads(l)["id"]: json.loads(l) for l in open(log)} if log.exists() else {}
todo = [i for i in ids if i not in done]; D = W + "ap_" + arm; t0 = time.time(); fails = {}
if todo:
    sh(f"mkdir -p {D}"); path, ins, outs = prepare(model); print(arm, ins, outs, flush=True)
for tries in range(3):
    todo = [i for i in ids if i not in done]
    for k in range(0, len(todo), 10):
        ch = todo[k:k + 10]; T = pathlib.Path(tempfile.mkdtemp()); (T / "i").mkdir(); meta = {}
        for i in ch: b, meta[i] = prep(i, ins[0]["shape"]); (T / "i" / f"{i}.in").write_bytes(b)
        try:
            push(str(T / "i") + "/.", D + "/"); L = sh("; ".join(f"echo IMG {i}; " + cmd(path, ins[0], f"{D}/{i}.in", f"{D}/{i}.out", flags) for i in ch)); parts = dict((int(p.split()[0]), p) for p in L.split("IMG ")[1:])
            for i in ch:
                g = re.search(r"Inference \(avg\): ([0-9.e+]+)", parts.get(i, "")); buf = np.frombuffer(cat(f"{D}/{i}.out"), "<f4") if g else np.zeros(0)
                if not g or len(buf) != sum(int(np.prod(t["shape"])) for t in outs): fails[i] = parts.get(i, "no output")[-300:]; continue
                done[i] = dict(id=i, ms=float(g[1]) / 1000, nan=int(np.isnan(buf).sum()), dets=dets(buf, outs, i, meta[i])); fails.pop(i, None); open(log, "a").write(json.dumps(done[i]) + "\n")
        except subprocess.CalledProcessError as e: print("usb", e.returncode, flush=True)
        sh(f"rm -f {D}/*.in {D}/*.out"); shutil.rmtree(T)
        if k % 100 == 0: print(arm, len(done), round(time.time() - t0), len(fails), flush=True)
    if all(i in done for i in ids): break
D = [d for i in ids if i in done for d in done[i]["dets"]]
class e: stats = [0, 0]
if D: e = COCOeval(gt, gt.loadRes(D), "bbox"); e.params.imgIds = ids; e.evaluate(); e.accumulate(); e.summarize()
ms = sorted(done[i]["ms"] for i in ids if i in done)
res = dict(arm=arm, model=model, flags=flags, n=N, n_ok=len(ms), images_with_nan=sum(done[i].get("nan", 0) > 0 for i in ids if i in done), n_dets=len(D), fails=fails, AP=round(100 * e.stats[0], 2), AP50=round(100 * e.stats[1], 2), stored_AP_same_file_no_fp16=ref, difference=round(100 * e.stats[0] - ref, 2), single_run_ms_median=ms[len(ms) // 2])
(OUT / f"{arm}_{N}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
