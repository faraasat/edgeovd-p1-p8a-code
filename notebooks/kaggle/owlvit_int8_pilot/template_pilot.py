"""P1 second-detector pilot (docs/research/meta/readiness/p1-second-tflite-plan-2026-12-23.md, stage 1).
OWL-ViT B/32 image side -> TFLite. Outputs of the graph: raw box deltas, class embeddings, logit shift, raw logit scale.
The text match, box bias and sigmoid stay in float outside the graph, as the text match does in the YOLO-World files.
Gate A: float TFLite AP within 0.5 of PyTorch. Gate B: static INT8 with MER ranges from 8 images keeps >= 50% of float AP.
Rungs (cumulative): base, tanh GELU, box head in float, LayerNorm in float. Stops at the first rung that passes.
Images: LVIS minival all_ids[3400:3600] for scoring; 8 train2017 images outside every study draw for calibration. CPU only."""
import collections, hashlib, json, os, pathlib, random, subprocess, sys, time, traceback
os.environ["USE_TF"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
CFG = json.loads(r'''__CFG__''')
W = pathlib.Path("/kaggle/temp/w"); W.mkdir(parents=True, exist_ok=True); os.chdir("/kaggle/temp")
OUT = pathlib.Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
report = {"tag": CFG["tag"], "n_eval": CFG["n_eval"], "n_cal": CFG["n_cal"]}
T0 = time.time()


def save():
    report["wall_s"] = round(time.time() - T0, 1)
    (OUT / f"owlvit_pilot_{CFG['tag']}.json").write_text(json.dumps(report, indent=1, default=str))


def step(name, fn):
    t0 = time.time()
    try:
        r = fn()
    except BaseException as e:  # noqa: BLE001
        r = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:1500]}", "trace": traceback.format_exc().splitlines()[-8:]}
    if isinstance(r, dict): r["step_s"] = round(time.time() - t0, 1)
    report[name] = r; save(); print(name, json.dumps(r, default=str)[:1800], flush=True)
    return r


for _ in range(3):
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lvis", "onnx", "onnxsim", "onnxruntime", "onnx2tf", "tensorflow", "tf_keras",
                       "onnx_graphsurgeon", "sng4onnx", "ai-edge-litert", "transformers", "pillow"], check=False).returncode == 0: break
import numpy as np
for _a, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _a): setattr(np, _a, _t)
import torch
from PIL import Image

COMMON = r'''
import numpy as np, torch, torchvision
from PIL import Image
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32); STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def prep(im, mode, size=768):
    """squash: resize to the square, as the released processor; pad: grey padding bottom/right to a square first, as the original code."""
    w, h = im.size
    if mode == "pad":
        s = max(w, h); c = Image.new("RGB", (s, s), (128, 128, 128)); c.paste(im, (0, 0)); im = c; sx = sy = s
    else:
        sx, sy = w, h
    x = (np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
    return x, (sx, sy, w, h)


def arrange(ys, mp):
    """ys: raw output list; mp: for each of box, emb, shift, scale -> [index, transposed]"""
    r = []
    for i, tr in mp:
        y = np.asarray(ys[i], np.float32); y = y[0] if y.ndim == 3 else y
        r.append(y.T if tr else y)
    return r


def dets(box, emb, shift, scale, P, geo, img_id, cat_ids):
    sx, sy, w, h = geo
    e = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-6)
    sc = np.where(scale > 0, scale, np.expm1(np.minimum(scale, 0))) + 1
    logit = (e @ P["txt"].T + shift) * sc
    prob = 1 / (1 + np.exp(-logit))
    b = 1 / (1 + np.exp(-(box + P["bias"])))
    xyxy_all = np.stack([(b[:, 0] - b[:, 2] / 2) * sx, (b[:, 1] - b[:, 3] / 2) * sy, (b[:, 0] + b[:, 2] / 2) * sx, (b[:, 1] + b[:, 3] / 2) * sy], 1)
    xyxy_all[:, 0::2] = xyxy_all[:, 0::2].clip(0, w); xyxy_all[:, 1::2] = xyxy_all[:, 1::2].clip(0, h)
    a, c = np.nonzero(prob > 0.001); s = prob[a, c]; top = np.argsort(-s)[:3000]; a, c, s = a[top], c[top], s[top]
    xy = xyxy_all[a]
    keep = torchvision.ops.batched_nms(torch.tensor(xy, dtype=torch.float32), torch.tensor(s, dtype=torch.float32), torch.tensor(c), 0.7)[:300]
    return [{"image_id": int(img_id), "category_id": int(cat_ids[int(c[k])]), "score": float(s[k]),
             "bbox": [float(xy[k][0]), float(xy[k][1]), float(xy[k][2] - xy[k][0]), float(xy[k][3] - xy[k][1])]} for k in keep.tolist()]
'''
pathlib.Path("/kaggle/working/common.py").write_text(COMMON)
INFER = r'''
import json, sys, subprocess
if sys.argv[1] != "child":
    tfl, jobs, out = sys.argv[1:4]
    ps = [subprocess.Popen([sys.executable, __file__, "child", tfl, jobs, f"{out}.part{k}", str(k)]) for k in range(4)]
    rc = [p.wait() for p in ps]
    if any(rc): print("rc", rc); sys.exit(1)
    json.dump(sum((json.load(open(f"{out}.part{k}")) for k in range(4)), []), open(out, "w")); sys.exit(0)
sys.path.insert(0, "/kaggle/working")
from common import *
torch.set_num_threads(1)
from ai_edge_litert.interpreter import Interpreter, OpResolverType
_, _, tfl, jobs, out, k0 = sys.argv; k0 = int(k0)
J = json.load(open(jobs)); P = dict(np.load(J["params"]))
it = Interpreter(model_path=tfl, num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); it.allocate_tensors()
inp, outs = it.get_input_details()[0], it.get_output_details(); nchw = int(inp["shape"][1]) == 3
res = []
for k, (i, p) in enumerate(zip(J["ids"], J["paths"])):
    if k % 4 != k0: continue
    x, geo = prep(Image.open(p).convert("RGB"), J["mode"])
    it.set_tensor(inp["index"], (x.transpose(2, 0, 1) if nchw else x)[None]); it.invoke()
    res += dets(*arrange([it.get_tensor(o["index"]) for o in outs], J["map"]), P, geo, i, J["cat_ids"])
json.dump(res, open(out, "w"))
'''
pathlib.Path("/kaggle/working/infer.py").write_text(INFER)
sys.path.insert(0, "/kaggle/working")
import common

base = pathlib.Path("/kaggle/input")
ANN = next(p for p in base.rglob("lvis_v1_val.json") if p.is_file())
CROOT = next(base.rglob("instances_val2017.json")).parent.parent
VAL, TRAIN = CROOT / "val2017", CROOT / "train2017"
from lvis import LVIS, LVISEval, LVISResults
gt = LVIS(str(ANN)); cat_ids = sorted(gt.get_cat_ids()); names = [gt.cats[c]["name"].replace("_", " ") for c in cat_ids]
have = {int(p.stem) for p in VAL.glob("*.jpg")}
all_ids = [i for i in sorted(gt.get_img_ids()) if i in have]
assert hashlib.sha1(json.dumps(all_ids[:1000]).encode()).hexdigest() == CFG["ev1000_sha1"]
EV = all_ids[3400:3400 + CFG["n_eval"]]; assert len(EV) == CFG["n_eval"]
used = set(CFG["study_cal_ids"]) | set(gt.get_img_ids())
pool = [i for i in sorted(int(p.stem) for p in TRAIN.glob("*.jpg")) if i not in used]
CAL = sorted(random.Random(20261223).sample(pool, 8))[:CFG["n_cal"]]
sha = lambda v: hashlib.sha1(json.dumps(v).encode()).hexdigest()
report["ids"] = {"eval_sha1": sha(EV), "eval_overlap_first1000": len(set(EV) & set(all_ids[:1000])), "cal": CAL, "pool": len(pool)}
import importlib.metadata as md
report["versions"] = {p: md.version(p) for p in ("tensorflow", "ai-edge-litert", "torch", "transformers", "onnx2tf", "onnx", "numpy")}
report["cpu"] = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"); report["ncpu"] = os.cpu_count()
save()

from transformers import AutoTokenizer, OwlViTForObjectDetection
MID = "google/owlvit-base-patch32"
for _try in range(5):
    try:
        model = OwlViTForObjectDetection.from_pretrained(MID, attn_implementation="eager").eval(); tok = AutoTokenizer.from_pretrained(MID); break
    except BaseException as e:  # noqa: BLE001
        print("load retry", _try, repr(e)[:300], flush=True); time.sleep(20)
with torch.no_grad():
    te = []
    for i in range(0, len(names), 100):
        t = tok([f"a photo of a {n}" for n in names[i:i + 100]], padding="max_length", max_length=16, truncation=True, return_tensors="pt")
        f = model.owlvit.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        te.append(f.pooler_output if hasattr(f, "pooler_output") else f)
    TXT = torch.cat(te).float(); TXT = TXT / (TXT.norm(dim=-1, keepdim=True) + 1e-6)


class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        fm = self.m.image_embedder(pixel_values=x)[0]; f = fm.reshape(1, 576, 768); c = self.m.class_head
        return self.m.box_head(f), c.dense0(f), c.logit_shift(f), c.logit_scale(f)


wrap = Wrap(model).eval()


def tin(i, mode):
    x, geo = common.prep(Image.open(path(i)).convert("RGB"), mode)
    return x[None], geo


def path(i): return VAL / f"{i:012d}.jpg" if i in have else TRAIN / f"{i:012d}.jpg"


def torch_out(x):
    with torch.no_grad(): return [o[0].numpy() for o in wrap(torch.from_numpy(x.transpose(0, 3, 1, 2)).contiguous())]


# box bias from the model itself: predicted box = sigmoid(box_head + bias)
def find_bias():
    x, _ = tin(EV[0], "squash"); xt = torch.from_numpy(x.transpose(0, 3, 1, 2)).contiguous()
    with torch.no_grad():
        fm = model.image_embedder(pixel_values=xt)[0]; f = fm.reshape(1, 576, 768)
        pb = model.box_predictor(f, fm); lg = model.class_predictor(f, TXT[None], None)[0]
        try: bias = model.compute_box_bias(24, 24)
        except TypeError: bias = model.compute_box_bias(fm)
        bias = bias.reshape(576, 4)
        o = torch_out(x)
        e1 = float((torch.sigmoid(torch.from_numpy(o[0]) + bias) - pb[0]).abs().max())
        e = o[1] / (np.linalg.norm(o[1], axis=-1, keepdims=True) + 1e-6); s = o[3]; s = np.where(s > 0, s, np.expm1(np.minimum(s, 0))) + 1
        e2 = float(np.abs((e @ TXT.numpy().T + o[2]) * s - lg[0].numpy()).max())
    np.savez(W / "params.npz", txt=TXT.numpy(), bias=bias.numpy().astype(np.float32))
    assert e1 < 1e-4 and e2 < 2e-2, (e1, e2)
    return {"ok": True, "max_box_diff_vs_model": e1, "max_logit_diff_vs_model": e2}


def lvis_eval(d):
    e = LVISEval(gt, LVISResults(gt, d, max_dets=300), "bbox"); e.params.img_ids = EV; e.params.max_dets = 300; e.run()
    r = {k: round(100 * float(v), 3) for k, v in e.get_results().items() if k.startswith("AP")}
    r["n_dets"] = len(d); r["n_images_with_dets"] = len({x["image_id"] for x in d}); return r


def torch_eval(mode):
    P = dict(np.load(W / "params.npz")); d = []
    for i in EV:
        x, geo = tin(i, mode); d += common.dets(*torch_out(x), P, geo, i, cat_ids)
    return lvis_eval(d)


import onnx
from onnx import TensorProto, helper
import tensorflow as tf
from tensorflow.lite.python import convert as tfconvert
from tensorflow.lite.python.optimize import calibrator as _cal
from tensorflow.lite.python import schema_py_generated as sch
from tensorflow.lite.tools import flatbuffer_utils as fu
OPN = {v: k for k, v in sch.BuiltinOperator.__dict__.items() if isinstance(v, int)}
nm = lambda t: t.name.decode() if isinstance(t.name, bytes) else t.name


def tanh_gelu(src, dst):
    m = onnx.load(src)
    m.graph.initializer.extend([helper.make_tensor("erf_a", TensorProto.FLOAT, [], [1.1283791671]), helper.make_tensor("erf_b", TensorProto.FLOAT, [], [0.100905])])
    new, k = [], 0
    for n in m.graph.node:
        if n.op_type != "Erf": new.append(n); continue
        z, o = n.input[0], n.output[0]; t = [f"erf{k}_{s}" for s in "abcd"]; k += 1
        new += [helper.make_node("Mul", [z, z], [t[0]]), helper.make_node("Mul", [t[0], "erf_b"], [t[1]]), helper.make_node("Add", [t[1], "erf_a"], [t[2]]),
                helper.make_node("Mul", [t[2], z], [t[3]]), helper.make_node("Tanh", [t[3]], [o])]
    del m.graph.node[:]; m.graph.node.extend(new); onnx.save(m, dst); return k


def export_onnx():
    from onnxsim import simplify
    p = str(W / "erf.onnx")
    torch.onnx.export(wrap, torch.zeros(1, 3, 768, 768), p, opset_version=13, input_names=["images"], output_names=["box", "emb", "shift", "scale"], dynamo=False)
    mm, _ = simplify(onnx.load(p)); onnx.save(mm, p)
    k = tanh_gelu(p, str(W / "tanh.onnx"))
    return {"ok": True, "ops": dict(collections.Counter(n.op_type for n in mm.graph.node)), "erf_nodes": k}


MODE, GR = {}, {}


def ops_summary(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob)); g = m.subgraphs[0]; al = collections.Counter(); fl = collections.Counter()
    for o in g.operators:
        c = m.operatorCodes[o.opcodeIndex]; n = OPN.get(max(c.builtinCode, c.deprecatedBuiltinCode), "?"); al[n] += 1
        if any(g.tensors[i].type == sch.TensorType.FLOAT32 for i in o.outputs) and n != "DEQUANTIZE": fl[n] += 1
    return {"ops": dict(al), "float_ops": dict(fl)}


def build_float(kind):
    d = W / f"tf_{kind}"
    r = subprocess.run(["onnx2tf", "-i", str(W / f"{kind}.onnx"), "-o", str(d), "-tb", "tf_converter"], capture_output=True, text=True, check=False)
    pb = sorted(d.rglob("saved_model.pb"))
    if not pb: return {"ok": False, "tail": (r.stdout + r.stderr).splitlines()[-15:]}
    c = tf.lite.TFLiteConverter.from_saved_model(str(pb[0].parent)); blob = c.convert()
    f = W / f"{kind}_float.tflite"; f.write_bytes(blob)
    # output order and layout, found by comparing with PyTorch on one image; the same order holds for every file from this SavedModel
    x, _ = tin(EV[0], MODE["m"]); ref = torch_out(x); ys = run_one(blob, x); mp, err = [], []
    for a in ref:
        best = None
        for i, y in enumerate(ys):
            y = y[0] if y.ndim == 3 else y
            for tr in (False, True):
                z = y.T if tr else y
                if z.shape == a.shape:
                    e = float(np.abs(z - a).max())
                    if best is None or e < best[0]: best = (e, i, tr)
        assert best, ("no output matches", a.shape, [y.shape for y in ys])
        mp.append([best[1], best[2]]); err.append(best[0])
    assert len({i for i, _ in mp}) == 4, mp
    GR[kind] = {"sm": str(pb[0].parent), "map": mp}
    return {"ok": True, "map": mp, "max_abs_diff_vs_torch": err, "size_MB": len(blob) / 1e6, **ops_summary(blob)}


def run_one(blob, x):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_content=blob, num_threads=4, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); it.allocate_tensors()
    i = it.get_input_details()[0]; it.set_tensor(i["index"], x.transpose(0, 3, 1, 2) if int(i["shape"][1]) == 3 else x); it.invoke()
    return [it.get_tensor(o["index"]) for o in it.get_output_details()]


def tfl_eval(f, kind):
    J = {"ids": EV, "paths": [str(path(i)) for i in EV], "cat_ids": cat_ids, "mode": MODE["m"], "map": GR[kind]["map"], "params": str(W / "params.npz")}
    (W / "jobs.json").write_text(json.dumps(J)); out = W / "dets.json"; out.unlink(missing_ok=True); t0 = time.time()
    r = subprocess.run([sys.executable, "-I", "/kaggle/working/infer.py", str(f), str(W / "jobs.json"), str(out)], capture_output=True, text=True)
    if not out.exists(): return {"ok": False, "error": (r.stdout + r.stderr)[-1500:]}
    s = round(time.time() - t0, 1); d = json.load(open(out)); return {"ok": True, **lvis_eval(d), "infer_s": s, "s_per_image_4_workers": round(s / len(EV), 3)}


def tstats(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob))
    return {nm(t): (float(t.quantization.min[0]), float(t.quantization.max[0])) for t in m.subgraphs[0].tensors
            if t.quantization is not None and t.quantization.min is not None and len(t.quantization.min)}


def conv(kind):
    c = tf.lite.TFLiteConverter.from_saved_model(GR[kind]["sm"])
    nchw = c._input_shapes[0][1] == 3 if getattr(c, "_input_shapes", None) else False

    def rep():
        for i in CAL: yield [tin(i, MODE["m"])[0]]
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    return c


def scales(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob))
    return [(int(t.type), tuple(np.round(np.asarray(t.quantization.scale, np.float64), 12).tolist()) if t.quantization is not None and t.quantization.scale is not None else ()) for t in m.subgraphs[0].tensors]


def calibrate(kind):
    c = conv(kind); cap = {}; orig = c._quantize

    def hook(result, *a, **k): cap["r"] = result; return orig(result, *a, **k)
    c._quantize = hook; c._experimental_calibrate_only = True; cal = c.convert(); per = []; t0 = time.time()
    for i in CAL:
        x = tin(i, MODE["m"])[0]
        per.append(tstats(_cal.Calibrator(_cal.add_intermediate_tensors(cap["r"]) if hasattr(_cal, "add_intermediate_tensors") else cap["r"]).calibrate(lambda x=x: iter([[x]]))))
    g = {n: (min(p[n][0] for p in per), max(p[n][1] for p in per)) for n in per[0]}
    mer = {n: (min(float(np.mean([p[n][0] for p in per])), 0.0), max(float(np.mean([p[n][1] for p in per])), 0.0)) for n in g}
    cs = tstats(cal); GR[kind].update(cal=cal, glob=g, mer=mer)
    r = {"ok": True, "n_tensors": len(g), "per_image_max_equals_converter": bool(all(np.allclose(cs[n], g[n]) for n in g if n in cs)), "per_image_s": round((time.time() - t0) / len(CAL), 2)}
    std = conv(kind).convert(); r["minmax_requant_equals_standard_conversion"] = scales(std) == scales(requant(kind, g, set()))
    (OUT / f"ranges_{kind}.json").write_text(json.dumps({"glob": g, "mer": mer, "cal": CAL}))
    return r


def float_ops(kind, box, ln):
    """indices of operators to keep in float, found from the graph structure"""
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"])); g = m.subgraphs[0]; ops = g.operators
    typ = [OPN.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?") for o in ops]
    prod = {t: k for k, o in enumerate(ops) for t in o.outputs}
    const = lambda t: t >= 0 and t not in prod and t not in list(g.inputs)
    keep = set()

    def anc(t):
        s, st = set(), [t]
        while st:
            k = prod.get(st.pop())
            if k is not None and k not in s: s.add(k); st += [int(i) for i in ops[k].inputs]
        return s
    if box:
        o = [int(t) for t in g.outputs]; bi = GR[kind]["map"][0][0]
        keep |= anc(o[bi]) - set().union(*[anc(t) for j, t in enumerate(o) if j != bi])
    if ln:
        L = {k for k, t in enumerate(typ) if t in ("SQUARED_DIFFERENCE", "MEAN", "RSQRT", "SQRT", "DIV", "SUB", "POW")}
        src = lambda k: {prod[t] for t in ops[k].inputs if t in prod}
        L |= {k for k, t in enumerate(typ) if t == "MUL" and any(typ[j] in ("RSQRT", "SQRT") for j in src(k))}          # x * rsqrt(var)
        L |= {k for k, t in enumerate(typ) if t == "MUL" and src(k) & L and any(const(i) for i in ops[k].inputs)}       # gamma
        L |= {k for k, t in enumerate(typ) if t == "ADD" and src(k) & L and any(const(i) for i in ops[k].inputs)}       # beta and epsilon
        L |= {k for k, t in enumerate(typ) if t in ("SQRT", "RSQRT")}
        keep |= L
    return {nm(g.tensors[ops[k].outputs[0]]) for k in keep}, dict(collections.Counter(typ[k] for k in keep))


def requant(kind, rng, deny):
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"]))
    for t in m.subgraphs[0].tensors:
        if nm(t) in rng and t.quantization is not None:
            t.quantization.min = np.array([rng[nm(t)][0]], np.float32); t.quantization.max = np.array([rng[nm(t)][1]], np.float32)
    kw = {"denylisted_nodes": sorted(deny)} if deny else {}
    return bytes(tfconvert.mlir_quantize(bytes(fu.convert_object_to_bytearray(m)), False, input_data_type=tf.float32, output_data_type=tf.float32, **kw))


def rung(kind, box, ln):
    deny, types = float_ops(kind, box, ln); blob = requant(kind, GR[kind]["mer"], deny)
    f = W / "int8.tflite"; f.write_bytes(blob); r = {"asked_float": types, "size_MB": len(blob) / 1e6, **ops_summary(blob)}
    if deny and not r["float_ops"]: r["note"] = "float request had no effect"
    e = collections.defaultdict(list)
    for i in EV[:4]:                       # how close each output is to PyTorch
        x, _ = tin(i, MODE["m"])
        for n, a, b in zip(("box", "emb", "shift", "scale"), torch_out(x), common.arrange(run_one(blob, x), GR[kind]["map"])):
            e[n].append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    r["cosine_vs_torch"] = {k: round(float(np.mean(v)), 4) for k, v in e.items()}
    ev = tfl_eval(f, kind); r.update(ev)
    if ev.get("ok"): r["keeps"] = round(ev["AP"] / max(FL[kind], 1e-9), 4); r["gate_B"] = r["keeps"] >= 0.5
    return r


FL = {}
step("bias_and_tail_check", find_bias)
A = {m: step(f"torch_{m}", lambda m=m: torch_eval(m)) for m in ("squash", "pad")}
MODE["m"] = max(A, key=lambda m: A[m].get("AP", -1)); report["input_mode"] = MODE["m"]; TAP = A[MODE["m"]].get("AP")
step("export_onnx", export_onnx)
passed = None
for kind, rungs in (("erf", [("1_base", False, False)]), ("tanh", [("2_tanh", False, False), ("3_box_float", True, False), ("4_layernorm_float", True, True)])):
    if passed: break
    if not step(f"float_build_{kind}", lambda: build_float(kind)).get("ok"): continue
    fe = step(f"float_eval_{kind}", lambda: tfl_eval(W / f"{kind}_float.tflite", kind))
    if not fe.get("ok"): continue
    FL[kind] = fe["AP"]; report[f"gate_A_{kind}"] = {"torch": TAP, "tflite": fe["AP"], "pass": abs(fe["AP"] - TAP) <= 0.5}; save()
    if not report[f"gate_A_{kind}"]["pass"] and not CFG["smoke"]: continue
    if not step(f"calibrate_{kind}", lambda: calibrate(kind)).get("ok"): continue
    for n, b, l in rungs:
        r = step(f"rung_{n}", lambda: rung(kind, b, l))
        if r.get("gate_B") and not CFG["smoke"]: passed = n; break
report["passed_rung"] = passed; save()
print("DONE", passed, report["wall_s"])
