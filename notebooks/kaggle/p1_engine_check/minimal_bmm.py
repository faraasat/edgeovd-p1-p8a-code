"""One-operation INT8 BATCH_MATMUL models on random data. Usage: minimal_bmm.py LIB_ROOT WORKDIR OUT_JSON RELEASE...    Error is against exact arithmetic, in output steps."""
import itertools, json, os, subprocess, sys
root, wd, out, *rel = sys.argv[1:]; os.makedirs(wd, exist_ok=True)
CH = r'''
import sys, json, glob; sys.path.insert(0, sys.argv[1]); import numpy as np; from ai_edge_litert.interpreter import Interpreter, OpResolverType as O
R = {}
for f in sorted(glob.glob(sys.argv[2] + "/*.tflite")):
    z = np.load(f[:-7] + ".npz"); n = f.split("/")[-1][:-7]; R[n] = {}
    for k, t in (("builtin", O.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("xnnpack", O.AUTO)):
        try:
            it = Interpreter(model_path=f, num_threads=1, experimental_op_resolver_type=t); it.allocate_tensors()
            for d in it.get_input_details(): it.set_tensor(d["index"], z["a"] if d["name"] == "a" else z["b"])
            it.invoke(); y = it.get_tensor(it.get_output_details()[0]["index"]).astype(int); R[n][k] = [int(abs(y - z["y"]).max()), round(float(abs(y - z["y"]).mean()), 2)]
        except Exception as e: R[n][k] = "error: " + str(e)[-80:]
print(json.dumps(R))
'''
sys.path.insert(0, f"{root}/{rel[0]}")
import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.tools import flatbuffer_utils as fu
rng = np.random.default_rng(0); I8 = s.TensorType.INT8


def T(name, shape, scale, zp, buf):
    t = s.TensorT(); t.name = name; t.shape = np.array(shape, np.int32); t.type = I8; t.buffer = buf; q = s.QuantizationParametersT(); q.scale = np.array([scale], np.float32); q.zeroPoint = np.array([zp], np.int64); t.quantization = q; return t


def make(n, batch, zb, za, adj, const, M=16, K=32, N=24):
    a = rng.integers(-128, 128, (1, batch, K, M) if adj else (1, batch, M, K)).astype(np.int8); b = rng.integers(-128, 128, (1, batch, K, N)).astype(np.int8); sa, sb = .1, .05
    y = np.matmul((np.swapaxes(a, 2, 3) if adj else a).astype(np.int64) - za, b.astype(np.int64) - zb); so = float(np.abs(y).max()) * sa * sb / 120; y = np.clip(np.round(y * sa * sb / so), -128, 127).astype(int)
    m = s.ModelT(); m.version = 3; e, bb = s.BufferT(), s.BufferT(); m.buffers = [e, bb] if const else [e]
    if const: bb.data = np.frombuffer(b.tobytes(), np.uint8)
    c = s.OperatorCodeT(); c.builtinCode = s.BuiltinOperator.BATCH_MATMUL; c.deprecatedBuiltinCode = s.BuiltinOperator.BATCH_MATMUL; c.version = 2; m.operatorCodes = [c]
    o = s.OperatorT(); o.opcodeIndex = 0; o.inputs, o.outputs = np.array([0, 1], np.int32), np.array([2], np.int32); o.builtinOptionsType = s.BuiltinOptions.BatchMatMulOptions; p = s.BatchMatMulOptionsT(); p.adjX, p.adjY, p.asymmetricQuantizeInputs = adj, False, False; o.builtinOptions = p
    g = s.SubGraphT(); g.tensors = [T("a", a.shape, sa, za, 0), T("b", b.shape, sb, zb, 1 if const else 0), T("y", y.shape, so, 0, 0)]; g.inputs = np.array([0] if const else [0, 1], np.int32); g.outputs = np.array([2], np.int32); g.operators = [o]; g.name = "main"; m.subgraphs = [g]
    fu.write_model(m, f"{wd}/{n}.tflite"); np.savez(f"{wd}/{n}.npz", a=a, b=b, y=y)


for batch, zb, za, adj, const in itertools.product((1, 2, 4), (0, 102), (0, 6), (False, True), (True, False)): make(f"batch{batch}_zb{zb}_za{za}_adj{int(adj)}_{'const' if const else 'input'}", batch, zb, za, adj, const)
R = {}
for v, p in [(v, subprocess.Popen([sys.executable, "-c", CH, f"{root}/{v}", wd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)) for v in rel]:
    o, e = p.communicate(); R[v] = json.loads(o.strip().splitlines()[-1]) if p.returncode == 0 else {"error": e[-300:]}
json.dump(R, open(out, "w"), indent=1)
for v in rel:
    if "error" in R[v]: print(v, R[v]); continue
    bad = {k: sorted(n for n, r in R[v].items() if isinstance(r[k], str) or r[k][0] > 2) for k in ("builtin", "xnnpack")}; print(v, "of", len(R[v]), "wrong: builtin", len(bad["builtin"]), "xnnpack", len(bad["xnnpack"]), [(n, R[v][n]["xnnpack"]) for n in bad["xnnpack"]][:14])
