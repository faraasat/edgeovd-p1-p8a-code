VERS = ["1.1.2", "1.2.0", "1.3.0", "1.4.0", "2.0.2", "2.0.3", "2.1.0", "2.1.1", "2.1.2", "2.1.3", "2.1.4", "2.1.5", "2.1.6", "2.2.0", "2.3.0", "2.4.1", "2.5.0"]
FILES = ["lvis_n8_s4_minmax", "lvis_n128_s4_mer", "lvis_n128_s7_minmax", "lvis_n128_s4_p9999"]
if PART == "smoke": VERS, FILES = ["2.1.2", "2.3.0"], FILES[:1]
if PART == "recheck": VERS = ["2.1.4", "2.1.5"]      # the first full run reused old partial files when a worker crashed
MOD = {p.stem: p for p in pathlib.Path("/kaggle/input").rglob("*.tflite")}; LIB = pathlib.Path("/kaggle/temp/l")
for f in FILES: assert hashlib.sha1(MOD[f].read_bytes()).hexdigest() == SHA[f], f
report["flags"] = next((l.split(":")[1].split() for l in open("/proc/cpuinfo") if l.startswith("flags")), []); report["flags"] = [x for x in report["flags"] if x.startswith(("avx", "fma", "amx"))]


PY = "/kaggle/temp/py312/bin/python"      # all releases in the sweep have Python 3.12 packages; Kaggle's own Python is newer


def env312():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True); u = [sys.executable, "-m", "uv"]
    subprocess.run([*u, "venv", "-q", "--python", "3.12", "/kaggle/temp/py312"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "torch==2.11.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "numpy==2.1.3", "pillow", "flatbuffers", "absl-py"], check=True)
    return {"python": subprocess.run([PY, "-c", "import sys, torch, numpy, PIL; print(sys.version.split()[0], torch.__version__, numpy.__version__, PIL.__version__)"], capture_output=True, text=True, check=True).stdout.strip()}


def lib(v):
    d = LIB / v
    if not d.exists():
        r = subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "--no-deps", "--target", str(d), f"ai-edge-litert=={v}"], capture_output=True, text=True)
        if r.returncode or not (d / "ai_edge_litert").exists(): raise RuntimeError("install: " + r.stderr[-300:])
    return str(d)


def run(v, f, kern, env=None, tag=""):
    out = str(W / "d.json"); [q.unlink() for q in W.glob("d.json*")]; t0 = time.time()
    r = subprocess.run([PY, "/kaggle/working/infer.py", str(MOD[f]), "/kaggle/working/jobs_first.json", "/kaggle/working/params.pt", out, "4", kern], capture_output=True, text=True, env={**os.environ, "LRT_DIR": lib(v), **(env or {})})
    if not pathlib.Path(out).exists(): return {"error": (r.stdout + r.stderr)[-1500:]}
    d = json.load(open(out)); q = lvis_eval(d, EVS["first"]); h = sorted(pathlib.Path(out + f".part{k}.sha").read_text() for k in range(4))
    dump(f"dets_{f}_{v}_{kern}{tag}.json.gz", [[x["image_id"], x["category_id"], [round(z, 2) for z in x["bbox"]], round(x["score"], 4)] for x in d if x["score"] >= 0.1])
    return {"AP": q["AP"], "AP50": q["AP50"], "raw_sha": hashlib.sha1("".join(h).encode()).hexdigest()[:12], "s": round(time.time() - t0, 1)}


LAYER = r'''
import os, sys, numpy as np, json
sys.path.insert(0, os.environ["LRT_DIR"])
from ai_edge_litert.interpreter import Interpreter, OpResolverType as O
_, model, x, kern, out = sys.argv
it = Interpreter(model_path=model, num_threads=1, experimental_op_resolver_type={"OPT": O.BUILTIN_WITHOUT_DEFAULT_DELEGATES, "XNN": O.AUTO}[kern]); it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], np.load(x)); it.invoke()
np.savez(out, **{str(d["index"]): it.get_tensor(d["index"]) for d in it.get_output_details()})
'''


def layers(f):
    """Per operation: difference between XNNPACK and built-in kernels, in quantisation steps."""
    from PIL import Image
    from tensorflow.lite.python import schema_py_generated as sch
    from tensorflow.lite.tools import flatbuffer_utils as fu
    pathlib.Path("/kaggle/working/layer.py").write_text(LAYER); xp = str(W / "x.npy")
    np.save(xp, common.letterbox(Image.open(VAL / f"{EVS['first'][0]:012d}.jpg").convert("RGB"))[0][None])
    m0 = fu.read_model(str(MOD[f])); g = m0.subgraphs[0]; code = {v: k for k, v in vars(sch.BuiltinOperator).items() if isinstance(v, int)}
    oc = lambda o: code.get(max(m0.operatorCodes[o.opcodeIndex].builtinCode, m0.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?")
    ops = [(i, oc(o), int(o.outputs[0])) for i, o in enumerate(g.operators)]; orig = [int(x) for x in g.outputs]
    info = {t: (g.tensors[t].name.decode()[-70:], [int(z) for z in g.tensors[t].shape], float(g.tensors[t].quantization.scale[0]) if g.tensors[t].quantization is not None and g.tensors[t].quantization.scale is not None and len(g.tensors[t].quantization.scale) else None) for _, _, t in ops}

    def cmp(extra, v):
        g.outputs = orig + [t for t in extra if t not in orig]; m0.signatureDefs = []; p = str(W / "cut.tflite"); fu.write_model(m0, p); a = {}
        for k in ("OPT", "XNN"):
            o = str(W / f"{k}.npz"); r = subprocess.run([PY, "/kaggle/working/layer.py", p, xp, k, o], capture_output=True, text=True, env={**os.environ, "LRT_DIR": lib(v)})
            if r.returncode: raise RuntimeError(r.stderr[-400:])
            a[k] = dict(np.load(o))
        z = {}
        for t in a["OPT"]:
            x, y = a["OPT"][t].astype(np.float64).ravel(), a["XNN"][t].astype(np.float64).ravel(); d = np.abs(x - y)
            z[int(t)] = [round(float(d.max()), 4), round(float(d.mean()), 4), round(float(np.corrcoef(x, y)[0, 1]), 4) if x.std() > 0 and y.std() > 0 else None]
        return z
    res = {"n_ops": len(ops), "orig_outputs": orig, "ops": [[i, n, t, *info[t]] for i, n, t in ops]}
    for v in ("2.1.2", "2.3.0"):
        base = cmp([], v); full = cmp([t for _, _, t in ops], v); res[v] = {"final_plain": {t: base[t] for t in orig}, "final_all_exposed": {t: full[t] for t in orig}, "all_exposed": [[i, n, *full[t]] for i, n, t in ops if t in full]}
        bad = [j for j, (i, n, t) in enumerate(ops) if t in full and full[t][2] is not None and full[t][2] < 0.95]
        pick = sorted(set(range(0, len(ops), 40 if PART == "smoke" else 8)) | (set(range(max(0, bad[0] - 6), min(len(ops), bad[0] + 7))) if bad else set())); one = []
        for j in pick:
            i, n, t = ops[j]
            try: z = cmp([t], v); one.append([i, n, *z[t], min((z[q][2] if z[q][2] is not None else 0) for q in orig)])
            except BaseException as e: one.append([i, n, repr(e)[-200:]])  # noqa: BLE001
        res[v]["one_exposed"] = one; report["layers_" + f] = res; save()
    return res


def minimal():
    """One-operation BATCH_MATMUL models (cause found on ARM: second matrix with a nonzero zero point)."""
    ok = [v for v in ["2.1.2"] + [v for v in VERS if v != "2.1.2"] if not lib_error(v)]; p = pathlib.Path("/kaggle/working/minimal_bmm.py"); p.write_text(MINI)
    r = subprocess.run([PY, str(p), str(LIB), str(W / "bmm"), str(OUT / "minimal_bmm.json"), *ok], capture_output=True, text=True); return {"tail": (r.stdout + r.stderr)[-6000:]}


def lib_error(v):
    try: lib(v)
    except RuntimeError as e: return str(e)


step("env312", env312)
if PART in ("versions", "smoke"): step("minimal", minimal)
step("float", lambda: fp32_torch_eval("first"))
if PART in ("versions", "smoke", "recheck"):
    for v in VERS:
        for k, f in enumerate(FILES):
            step(f"v|{v}|{f}|XNN", lambda: run(v, f, "XNN"))
            if k < 2: step(f"v|{v}|{f}|OPT", lambda: run(v, f, "OPT"))
if PART in ("trigger", "smoke"):
    for f in FILES:
        for name, bits, need in (("auto", None, None), ("AVX", "10", "avx"), ("AVX2", "20", "avx2"), ("AVX512", "40", "avx512f")):
            if need and need not in report["flags"]: report[f"path|{f}|{name}"] = {"error": "not on this processor"}; continue
            step(f"path|{f}|{name}", lambda: run("2.1.2", f, "OPT", {"RUY_PATHS": bits} if bits else None, "_" + name))
    for f in FILES[:2]: step("layers|" + f, lambda: layers(f) and {"ok": True})
report["total_wall_s"] = round(time.time() - T0, 1); save(); pathlib.Path("/kaggle/working/params.pt").unlink(missing_ok=True)
