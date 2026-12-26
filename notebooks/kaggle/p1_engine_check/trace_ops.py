"""Which operation goes wrong? Usage: trace_ops.py LIB_ROOT MODEL IMAGE WORKDIR OUT_JSON RELEASE...    Adds intermediate tensors as extra outputs and compares XNNPACK with built-in kernels."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
CH = r'''
import sys; lib, model, img, out = sys.argv[1:5]; sys.path.insert(0, lib)
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter, OpResolverType as O
im = Image.open(img).convert("RGB"); s = 640; w, h = im.size; r = min(s / w, s / h); nw, nh = round(w * r), round(h * r); c = Image.new("RGB", (s, s), (114, 114, 114)); c.paste(im.resize((nw, nh), Image.BILINEAR), ((s - nw) // 2, (s - nh) // 2)); x = (np.asarray(c, np.float32) / 255.0)[None]
Y = {}
for k, t in (("OPT", O.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("XNN", O.AUTO)):
    it = Interpreter(model_path=model, num_threads=1, experimental_op_resolver_type=t); it.allocate_tensors(); it.set_tensor(it.get_input_details()[0]["index"], x); it.invoke(); Y[k] = {d["index"]: it.get_tensor(d["index"]).astype(np.float64).ravel() for d in it.get_output_details()}
import json; o = {}
for t, a in Y["OPT"].items():
    b = Y["XNN"][t]; d = np.abs(a - b); o[t] = [round(float(d.max()), 4), round(float(d.mean()), 4), round(float(np.corrcoef(a, b)[0, 1]), 4) if a.std() > 0 and b.std() > 0 else None]
json.dump(o, open(out, "w"))
'''
root, model, img, wd, out, *rel = sys.argv[1:]; os.makedirs(wd, exist_ok=True); sys.path.insert(0, f"{root}/{rel[0]}")
from ai_edge_litert import schema_py_generated as sch
from ai_edge_litert.tools import flatbuffer_utils as fu
m = fu.read_model(model); g = m.subgraphs[0]; code = {v: k for k, v in vars(sch.BuiltinOperator).items() if isinstance(v, int)}
nm = lambda o: code.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?")
ops = [(i, nm(o), int(o.outputs[0]), [int(x) for x in o.inputs]) for i, o in enumerate(g.operators)]; orig = [int(x) for x in g.outputs]; m.signatureDefs = []


def write(extra, p):
    g.outputs = orig + [t for t in extra if t not in orig]; fu.write_model(m, p)


def cmp(p, v):
    o = f"{p}.{v}.json"; r = subprocess.run([sys.executable, "-c", CH, f"{root}/{v}", p, img, o], capture_output=True, text=True)
    return {int(k): z for k, z in json.load(open(o)).items()} if r.returncode == 0 else {"error": r.stderr[-300:]}


R = {"n_ops": len(ops), "op_counts": {n: sum(o[1] == n for o in ops) for n in sorted({o[1] for o in ops})}, "outputs": orig}
write([], f"{wd}/plain.tflite"); write([o[2] for o in ops], f"{wd}/all.tflite")
for v in rel:
    a, b = cmp(f"{wd}/plain.tflite", v), cmp(f"{wd}/all.tflite", v); R[v] = {"plain": a, "all_exposed_final": {t: b.get(t) for t in orig} if "error" not in b else b, "all_exposed": [[i, n, t, inp, *b[t]] for i, n, t, inp in ops if t in b]}
pick = [j for j in range(len(ops)) if j % 5 == 0]
for j in pick: write([ops[j][2]], f"{wd}/one{j}.tflite")
with ThreadPoolExecutor(8) as ex: one = list(ex.map(lambda j: cmp(f"{wd}/one{j}.tflite", rel[0]), pick))
R["one_exposed_" + rel[0]] = [[ops[j][0], ops[j][1], *(z.get(ops[j][2]) or [z]), "final:", [z[t][2] for t in orig if t in z]] for j, z in zip(pick, one)]
for f in os.listdir(wd): os.remove(f"{wd}/{f}")
json.dump(R, open(out, "w")); print(json.dumps({k: R[k] for k in ("n_ops", "op_counts")}))
