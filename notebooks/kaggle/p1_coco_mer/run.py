"""YOLO-World S, 80 COCO names, cut graph with a float class head: min/max and MER ranges on the first 500 COCO val2017 images. Built from ovd_int8_v6_range/template_range.py."""
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import traceback

CFG = json.loads(r'''{"shard": "coco_mer", "n_eval": 500, "fp32": ["first"], "configs": [{"name": "coco300", "draw": "coco300", "size": 300, "seed": -1, "ids_rule": "coco_1000_1300", "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}, {"est": "minmax", "set": "first", "resolver": "OPT"}, {"est": "mer", "set": "first", "resolver": "OPT"}]}, {"name": "lvis_n128_s0", "draw": "lvis_n128_s0", "size": 128, "seed": 0, "ids": [384, 8639, 14428, 23004, 24371, 25812, 27163, 32375, 34437, 35318, 36124, 46230, 49301, 52948, 62691, 63147, 68147, 73668, 84168, 92216, 94261, 94608, 96475, 108314, 110573, 115511, 117743, 124737, 127330, 137321, 142318, 145921, 150867, 155029, 158887, 163283, 163479, 170780, 172673, 177472, 181756, 202298, 204779, 207491, 217594, 219910, 224677, 227502, 235213, 235916, 236141, 237286, 241037, 253444, 267709, 275976, 276711, 285433, 293142, 297632, 302236, 307497, 312298, 313260, 320374, 325682, 329462, 337663, 341118, 347819, 350668, 358841, 364665, 365358, 366753, 367552, 369589, 375915, 379580, 382400, 383404, 386984, 389031, 392575, 396194, 399284, 406177, 407372, 408029, 410781, 412681, 415048, 416656, 421744, 423770, 426663, 427118, 428565, 428881, 431897, 432967, 433278, 441385, 445167, 452031, 459643, 467799, 477005, 490264, 497907, 505949, 513451, 518954, 520041, 520154, 521004, 532787, 535626, 538828, 542969, 546130, 555606, 558128, 562123, 569096, 571895, 575293, 577385], "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}]}, {"name": "lvis_n128_s1", "draw": "lvis_n128_s1", "size": 128, "seed": 1, "ids": [8836, 21676, 24458, 25516, 27216, 28764, 38572, 39082, 41377, 59229, 62689, 64730, 66325, 70014, 76648, 79465, 82836, 84171, 86011, 90245, 92342, 100558, 115719, 117407, 123142, 126798, 128649, 129852, 130011, 133227, 133650, 146099, 146786, 147698, 158225, 161244, 169134, 176923, 179331, 187611, 189005, 189391, 192656, 195812, 199432, 205238, 209382, 221932, 224379, 233517, 239005, 241211, 241364, 243574, 244540, 256082, 272603, 274399, 274449, 276514, 278760, 281133, 281573, 281835, 283186, 287062, 288813, 295433, 299349, 304000, 311377, 313244, 313648, 314996, 318333, 332362, 340561, 342469, 347139, 357572, 357837, 358222, 361397, 364157, 364244, 369309, 369701, 377595, 381766, 383902, 386426, 400953, 408373, 410056, 414113, 421676, 424668, 440244, 444152, 448278, 451008, 454690, 455735, 458568, 465973, 466624, 469754, 476735, 483288, 488316, 489072, 495456, 498601, 520430, 524866, 529910, 535322, 537037, 542720, 547730, 548538, 553371, 554102, 559113, 561624, 568396, 569310, 576218], "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}]}, {"name": "lvis_n128_s2", "draw": "lvis_n128_s2", "size": 128, "seed": 2, "ids": [12014, 21215, 26323, 27319, 36569, 36953, 53236, 53464, 53729, 54374, 58239, 58797, 62225, 67482, 67558, 68771, 69572, 77516, 86001, 87443, 92575, 93419, 96573, 103017, 128072, 129415, 134362, 137029, 142208, 147132, 150089, 155746, 160031, 162257, 164552, 167553, 168097, 170101, 171255, 172233, 183015, 191666, 200870, 202507, 203455, 203867, 206751, 208288, 209335, 210522, 221725, 225228, 230091, 230179, 231837, 235759, 237192, 239457, 252086, 261761, 267794, 269045, 270229, 275898, 278469, 291214, 293833, 296110, 300322, 300471, 301029, 308739, 316238, 322443, 325089, 337164, 338741, 340941, 343774, 345399, 348826, 351667, 353489, 354221, 355537, 357696, 361659, 365707, 367452, 367700, 369511, 369633, 372971, 379781, 381890, 383985, 385856, 386553, 391637, 396868, 398648, 399968, 412301, 424788, 424871, 432623, 433907, 440938, 441751, 457943, 471992, 473403, 474693, 478368, 494991, 497388, 505924, 507148, 511438, 520094, 520663, 521094, 525285, 526663, 538380, 571774, 571989, 580829], "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}]}, {"name": "lvis_n128_s3", "draw": "lvis_n128_s3", "size": 128, "seed": 3, "ids": [2570, 3685, 6749, 18127, 22983, 24386, 28209, 28230, 34930, 41630, 41950, 43813, 47396, 47942, 48749, 51324, 53665, 54399, 54837, 58099, 70685, 76009, 76257, 79722, 82873, 87761, 95185, 98922, 99425, 100959, 101074, 101157, 103042, 108316, 111409, 115374, 125262, 130733, 132223, 139151, 142574, 151095, 152060, 158899, 164564, 165162, 188236, 194462, 194527, 203541, 215522, 220371, 223836, 228442, 229312, 232723, 236224, 240698, 244931, 256154, 258108, 258925, 260994, 268547, 269282, 276854, 278714, 296106, 301317, 303218, 304684, 317730, 321806, 324225, 334098, 334187, 334321, 335784, 336372, 338878, 340844, 349737, 357759, 359589, 366706, 370258, 374253, 376090, 382683, 384679, 390966, 394623, 395171, 401946, 416356, 422502, 426538, 430215, 431115, 431378, 436387, 439932, 444764, 451761, 453704, 453883, 462527, 464140, 464366, 473499, 487392, 488812, 492411, 493952, 496832, 496939, 509270, 514440, 532809, 536237, 553633, 558741, 559040, 560372, 561565, 562737, 570620, 577934], "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}]}, {"name": "lvis_n128_s4", "draw": "lvis_n128_s4", "size": 128, "seed": 4, "ids": [3613, 12313, 18723, 23201, 30437, 37549, 41913, 42469, 58930, 64314, 67697, 68878, 77400, 89870, 90331, 109060, 112807, 114225, 116570, 120181, 121570, 125693, 132037, 133995, 143933, 149923, 155746, 161242, 165862, 176828, 180923, 183611, 184614, 190487, 191149, 192806, 192953, 196721, 197503, 199131, 199487, 208806, 225867, 229001, 230109, 235813, 237286, 240695, 244836, 245550, 247160, 254228, 258222, 260359, 261051, 269380, 271546, 288890, 292864, 296067, 301971, 302399, 303361, 313134, 316677, 317521, 318783, 325517, 332322, 338924, 345993, 351183, 353624, 359775, 361460, 365187, 372458, 376677, 382751, 387796, 387919, 388149, 396941, 399998, 404684, 406205, 412664, 422656, 422897, 430230, 430670, 435109, 438709, 440514, 446152, 455881, 457519, 461524, 465017, 467265, 473103, 476465, 484832, 489099, 490643, 490646, 492583, 493212, 496290, 497953, 498641, 503155, 505043, 522856, 524187, 524406, 536760, 540348, 542510, 545163, 547790, 554625, 556424, 563628, 565447, 565834, 570483, 579382], "plan": [{"est": "minmax", "set": "first", "resolver": "REF"}, {"est": "mer", "set": "first", "resolver": "REF"}]}]}''')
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


pip("ultralytics", "pycocotools", "onnx", "onnxsim", "onnxruntime", "onnx2tf", "tensorflow", "tf_keras", "onnx_graphsurgeon", "sng4onnx",
    "ai-edge-litert", "git+https://github.com/ultralytics/CLIP.git", "pillow")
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
from ai_edge_litert.interpreter import Interpreter, OpResolverType
_, tfl, jobs, params, out, k0, npr, resolver = sys.argv[1:9]; k0 = int(k0); npr = int(npr)
J = json.load(open(jobs)); P = torch.load(params)
it = Interpreter(model_path=tfl, num_threads=1, experimental_op_resolver_type={"REF": OpResolverType.BUILTIN_REF, "OPT": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}[resolver]); it.allocate_tensors()
assert "tensorflow" not in sys.modules
inp, outs = it.get_input_details()[0], it.get_output_details()
res = []
for k, (img_id, path) in enumerate(zip(J["ids"], J["paths"])):
    if k % npr != k0: continue
    x, r, px, py = letterbox(Image.open(path).convert("RGB"))
    it.set_tensor(inp["index"], x[None]); it.invoke()
    ys = [hwc(np.squeeze(it.get_tensor(o["index"]), 0).astype(np.float32)) for o in outs]
    res += dets(*tail(ys, P), img_id, r, px, py, J["cat_ids"])
    if k % 100 == k0: print("img", k, flush=True)
json.dump(res, open(out, "w"))
'''
pathlib.Path("/kaggle/working/infer.py").write_text(INFER)

base = pathlib.Path("/kaggle/input")
CROOT = next(p for p in base.rglob("instances_val2017.json")).parent.parent
VAL = CROOT / "val2017"; TRAIN = CROOT / "train2017"
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
          "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
          "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
          "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
          "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
          "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
          "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
          "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
          "toothbrush"]
gt = COCO(str(CROOT / "annotations" / "instances_val2017.json"))
cat_ids = sorted(gt.getCatIds())
names = COCO80
assert [gt.cats[c]["name"] for c in cat_ids] == names, "class order"
have = {int(p.stem) for p in VAL.glob("*.jpg")}
all_ids = sorted(have)
assert len(all_ids) == 5000 and all_ids == sorted(gt.getImgIds())
ev_all = all_ids[:N_EVAL]
EVS = {"first": ev_all}
report["subset"] = {k: {"n_images": len(v), "ids_sha1": hashlib.sha1(json.dumps(v).encode()).hexdigest()} for k, v in EVS.items()}
report["model"] = MODEL
report["cpu"] = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
report["ncpu"] = os.cpu_count()
import importlib.metadata as md
report["versions"] = {p: md.version(p) for p in ("tensorflow", "ai-edge-litert", "ultralytics", "torch", "onnx2tf", "numpy")}
save()


def lvis_eval(d, ids):
    e = COCOeval(gt, gt.loadRes(d), "bbox"); e.params.imgIds = ids
    e.evaluate(); e.accumulate(); e.summarize()
    return {"AP": round(100 * float(e.stats[0]), 2), "AP50": round(100 * float(e.stats[1]), 2)}


def resolve_ids(c):
    if c.get("ids_rule") == "coco_1000_1300":      # the v4 r15 calibration set (200 LVIS-val images all_ids[3000:3200])
        ids = [int(i) for i in all_ids[1000:1300]]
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
    res = lvis_eval(out, EVS[setname]); res["n_dets"] = len(out); return res


import onnx
from onnxsim import simplify
import tensorflow as tf


class Wrap(torch.nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return tuple(self.n.predict(x))


SM = {}


def export_saved_model():
    p = str(W / "lvis_cut.onnx")
    wrap = Wrap(net).eval(); dummy = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        outs = wrap(dummy)
    names_o = [f"o{i}" for i in range(len(outs))]
    try:
        torch.onnx.export(wrap, dummy, p, opset_version=13, input_names=["images"], output_names=names_o, dynamo=False)
    except TypeError:
        torch.onnx.export(wrap, dummy, p, opset_version=13, input_names=["images"], output_names=names_o)
    mm, ok = simplify(onnx.load(p)); onnx.save(mm, p)
    d = W / "tf_lvis"
    r = subprocess.run(["onnx2tf", "-i", p, "-o", str(d), "-tb", "tf_converter"], capture_output=True, text=True, check=False)
    pb = sorted(d.rglob("saved_model.pb"))
    if not pb:
        return {"ok": False, "tail": (r.stdout + r.stderr).splitlines()[-12:]}
    SM["dir"] = str(pb[0].parent)
    return {"ok": True}


def imgpath(i):
    return VAL / f"{i:012d}.jpg" if i in have else TRAIN / f"{i:012d}.jpg"


def convert(ids, path):
    from PIL import Image
    c = tf.lite.TFLiteConverter.from_saved_model(SM["dir"])

    def rep():
        for i in ids:
            yield [common.letterbox(Image.open(imgpath(i)).convert("RGB"))[0][None]]
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    blob = c.convert()
    pathlib.Path(path).write_bytes(blob)
    return len(blob) / 1e6, hashlib.sha1(blob).hexdigest()


def dump_ranges(blob):
    it = tf.lite.Interpreter(model_content=blob)
    out = {}
    for d in it.get_tensor_details():
        q = d.get("quantization_parameters") or {}
        sc, zp = q.get("scales"), q.get("zero_points")
        if np.dtype(d["dtype"]).name in ("int8", "uint8", "int16") and sc is not None and len(sc) >= 1:
            key = d["name"] if d["name"] not in out else f"{d['name']}#{d['index']}"
            out[key] = {"i": int(d["index"]), "shape": [int(x) for x in d["shape"]], "dt": np.dtype(d["dtype"]).name, "nch": int(len(sc)),
                        "s": float(sc[0]) if len(sc) == 1 else float(np.mean(sc)), "zp": int(zp[0]) if len(zp) else 0}
    return {"tensors": out}


def ref_eval(tfl, setname, resolver):
    out = str(W / "dets.json")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", "/kaggle/working/infer.py", tfl, f"/kaggle/working/jobs_{setname}.json", "/kaggle/working/params.pt", out, "4", resolver], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ""})
    if not pathlib.Path(out).exists():
        return {"error": (r.stdout + r.stderr)[-1500:]}
    d = json.load(open(out)); res = lvis_eval(d, EVS[setname]); res["n_dets"] = len(d); res["infer_s"] = round(time.time() - t0, 1)
    pathlib.Path(out).unlink()
    return res


from tensorflow.lite.python import convert as tfconvert
from tensorflow.lite.python.optimize import calibrator as _cal
from tensorflow.lite.tools import flatbuffer_utils as fu
_name = lambda t: t.name.decode() if isinstance(t.name, bytes) else t.name


def tstats(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob)); o = {}
    for t in m.subgraphs[0].tensors:
        q = t.quantization
        if q is not None and q.min is not None and len(q.min):
            o[_name(t)] = (float(q.min[0]), float(q.max[0]))
    return o


NB = 16384          # histogram bins for the pooled-percentile estimators
DECAY = 0.9         # EMA decay (debiased, images in sorted-id order)
STATS = {}


def pooled_hist(cal, ids, glob):
    """Second pass: run the calibrated (float) model with all tensors preserved and no delegates; pooled histogram (NB bins over the global [min,max]) of every stat tensor over all calibration images."""
    from PIL import Image
    try:
        it = tf.lite.Interpreter(model_content=cal, experimental_preserve_all_tensors=True, num_threads=4,
                                 experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
    except BaseException as e:  # noqa: BLE001
        print("tf interpreter failed, trying ai_edge_litert:", repr(e)[:300], flush=True)
        from ai_edge_litert.interpreter import Interpreter as LI, OpResolverType as LR
        it = LI(model_content=cal, experimental_preserve_all_tensors=True, num_threads=4, experimental_op_resolver_type=LR.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
    byname = {}
    for d in it.get_tensor_details():
        byname.setdefault(d["name"], d["index"])
    idx = {n: byname[n] for n in glob if n in byname}
    inp = it.get_input_details()[0]["index"]
    H = {n: np.zeros(NB, np.int64) for n in idx}
    for i in ids:
        x = common.letterbox(Image.open(imgpath(i)).convert("RGB"))[0][None]
        it.set_tensor(inp, x); it.invoke()
        for n, k in idx.items():
            lo, hi = glob[n]
            if hi <= lo: continue
            v = it.tensor(k)().reshape(-1).astype(np.float32)
            b = np.clip(((v - lo) * (NB / (hi - lo))).astype(np.int32), 0, NB - 1)
            H[n] += np.bincount(b, minlength=NB)
    return H, [n for n in glob if n not in idx]


def hist_pct(h, lo, hi, q):
    cum = np.cumsum(h); tot = cum[-1]
    if tot == 0: return None
    tgt = q / 100.0 * tot
    b = int(np.searchsorted(cum, tgt)); b = min(b, NB - 1)
    prev = cum[b - 1] if b > 0 else 0
    frac = (tgt - prev) / max(h[b], 1)
    return float(lo + (b + min(max(frac, 0.0), 1.0)) * (hi - lo) / NB)


def per_image_stats(ids, key):
    """Calibrate-only conversion (hook captures the float model the converter quantises), then one Calibrator per image for per-image min/max, then the pooled-histogram pass."""
    if key in STATS: return STATS[key]
    from PIL import Image
    c = tf.lite.TFLiteConverter.from_saved_model(SM["dir"])

    def rep():
        for i in ids:
            yield [common.letterbox(Image.open(imgpath(i)).convert("RGB"))[0][None]]
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    cap = {}; orig = c._quantize

    def hook(result, *a, **k):
        cap["result"] = result; return orig(result, *a, **k)
    c._quantize = hook; c._experimental_calibrate_only = True
    cal = c.convert()
    per = []
    for i in ids:
        x = common.letterbox(Image.open(imgpath(i)).convert("RGB"))[0][None]
        per.append(tstats(_cal.Calibrator(_cal.add_intermediate_tensors(cap["result"]) if hasattr(_cal, "add_intermediate_tensors") else cap["result"]).calibrate(lambda x=x: iter([[x]]))))
    names_ = list(per[0].keys())
    glob = {n: (min(p[n][0] for p in per), max(p[n][1] for p in per)) for n in names_}
    mer = {n: (float(np.mean([p[n][0] for p in per])), float(np.mean([p[n][1] for p in per]))) for n in names_}
    ema = {}
    for n in names_:
        a = b = 0.0
        for p in per:
            a = DECAY * a + (1 - DECAY) * p[n][0]; b = DECAY * b + (1 - DECAY) * p[n][1]
        den = 1 - DECAY ** len(per)
        ema[n] = (a / den, b / den)
    argmax_img = {n: (int(np.argmin([p[n][0] for p in per])), int(np.argmax([p[n][1] for p in per]))) for n in names_}
    H, missing = {}, []   # percentile ranges are not used here
    pct = {}
    for q in (99.9, 99.99):
        pct[q] = {}
        for n in names_:
            if n in H:
                lo, hi = glob[n]
                a = hist_pct(H[n], lo, hi, 100 - q); b = hist_pct(H[n], lo, hi, q)
                if a is not None and b is not None and b > a:
                    pct[q][n] = (min(a, 0.0), max(b, 0.0)); continue
            pct[q][n] = glob[n]
    STATS[key] = {"cal": cal, "glob": glob, "mer": mer, "ema": ema, "p999": pct[99.9], "p9999": pct[99.99], "calstats": tstats(cal), "missing_hist": missing, "argmax_img": argmax_img}
    return STATS[key]


def requant(cal, rng_):
    m = fu.convert_bytearray_to_object(bytearray(cal))
    ne = 0
    for t in m.subgraphs[0].tensors:
        n = _name(t)
        if n in rng_:
            t.quantization.min = np.array([rng_[n][0]], np.float32); t.quantization.max = np.array([rng_[n][1]], np.float32); ne += 1
    return bytes(tfconvert.mlir_quantize(bytes(fu.convert_object_to_bytearray(m)), False, input_data_type=tf.float32, output_data_type=tf.float32)), ne


def est_ranges(S, est):
    if est == "minmax": return S["glob"]
    return {n: (min(S[est][n][0], 0.0), max(S[est][n][1], 0.0)) for n in S["glob"]}


def run_est(c):
    """c: name, size, seed, draw, ids|ids_rule, plan=[{est,set,resolver}]."""
    ids = resolve_ids(c); t0 = time.time()
    S = per_image_stats(ids, c["draw"])
    glob = S["glob"]
    r = {"size": c["size"], "seed": c["seed"], "draw": c["draw"], "cal_ids_sha1": hashlib.sha1(json.dumps(ids).encode()).hexdigest(), "n_stat_tensors": len(glob),
         "per_image_global_equals_converter_calibration": bool(all(np.allclose(S["calstats"][n], glob[n]) for n in glob)), "n_missing_hist_tensors": len(S["missing_hist"]),
         "missing_hist_examples": S["missing_hist"][:5], "stats_s": round(time.time() - t0, 1)}
    (OUT / f"stats_{c['draw']}.json").write_text(json.dumps({"cal_ids": ids, "glob": glob, "mer": S["mer"], "ema": S["ema"], "p999": S["p999"], "p9999": S["p9999"], "argmin_argmax_img_idx": S["argmax_img"]}))
    std = str(W / f"{c['name']}_std.tflite"); convert(ids, std)
    std_r = dump_ranges(pathlib.Path(std).read_bytes()); pathlib.Path(std).unlink()
    qg, _ = requant(S["cal"], glob)
    g_r = dump_ranges(qg)
    r["control_minmax_requant_scales_equal_standard_convert"] = bool(all(abs(std_r["tensors"][k]["s"] - g_r["tensors"][k]["s"]) <= 1e-12 * max(1, abs(std_r["tensors"][k]["s"])) and std_r["tensors"][k]["zp"] == g_r["tensors"][k]["zp"]
                                                                       for k in std_r["tensors"] if k in g_r["tensors"]) and len(std_r["tensors"]) == len(g_r["tensors"]))
    r["evals"] = {}
    report["cfg_" + c["name"]] = r; save()
    built = {}
    for pl in c["plan"]:
        e = pl["est"]
        if e not in built:
            qb, ne = requant(S["cal"], est_ranges(S, e))
            built[e] = (qb, ne, hashlib.sha1(qb).hexdigest())
            (OUT / f"scales_{c['name']}_{e}.json").write_text(json.dumps(dump_ranges(qb)))
        qb, ne, sha = built[e]
        tfl = str(W / f"{c['name']}_{e}.tflite"); pathlib.Path(tfl).write_bytes(qb)
        ra = {"n_edited": ne, "tflite_sha1": sha}
        ra.update(ref_eval(tfl, pl["set"], pl["resolver"])); pathlib.Path(tfl).unlink()
        r["evals"][f"{e}|{pl['set']}|{pl['resolver']}"] = ra
        report["cfg_" + c["name"]] = r; save()
    return r


step("export_saved_model", export_saved_model)
if SM:
    for sname in CFG.get("fp32") or []:
        step("fp32_torch_" + sname, lambda sname=sname: fp32_torch_eval(sname))
    for c in CFG["configs"]:
        step("cfg_" + c["name"], lambda c=c: run_est(c))
report["total_wall_s"] = round(time.time() - T0, 1)
save()
print(json.dumps({k: v for k, v in report.items() if k.startswith(("cfg_", "fp32"))}, default=str)[:3000])
