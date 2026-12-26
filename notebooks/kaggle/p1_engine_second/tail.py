# ---- second detector for the engine check: docs/phases/p1-engine-second-detector.md
SMOKE = PART == "smoke"; SRC = next(p for p in base.rglob("calibrated_tanh.tflite")).parent; PY = "/kaggle/temp/py312/bin/python"; LIBS = pathlib.Path("/kaggle/temp/l")
MODE["m"] = "squash"; kind = "tanh"; RF = {tuple(j["cal"]): j for j in (json.loads(q.read_text()) for q in base.rglob("ranges_tanh.json"))}; R0 = next(j for c, j in RF.items() if len(c) == 8); report["range_files"] = [len(c) for c in RF]
GR[kind] = {"cal": (SRC / "calibrated_tanh.tflite").read_bytes(), "map": json.loads((SRC / "map.json").read_text()), "mer": R0["mer"]}
report["part"] = PART; report["cal_ids"] = R0["cal"]; assert R0["cal"] == CAL
SEL = all_ids[3400:3408] if SMOKE else all_ids[3400:3440]; TEST = all_ids[:8] if SMOKE else all_ids[:100]; assert not set(SEL) & set(TEST)
step("bias_and_tail_check", find_bias)
INFER2 = INFER.replace("from ai_edge_litert.interpreter import Interpreter, OpResolverType", "import os; sys.path.insert(0, os.environ['LRT_DIR'])\nfrom ai_edge_litert.interpreter import Interpreter, OpResolverType\nimport ai_edge_litert, hashlib; assert ai_edge_litert.__file__.startswith(os.environ['LRT_DIR']); HS = hashlib.sha1()") \
    .replace("experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES", "experimental_op_resolver_type={'XNN': OpResolverType.AUTO, 'OPT': OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}[os.environ['KERN']]") \
    .replace("it.invoke()\n", "it.invoke(); [HS.update(it.get_tensor(o['index']).tobytes()) for o in outs]\n").replace("json.dump(res, open(out, \"w\"))\n", "json.dump({'d': res, 'sha': HS.hexdigest(), 'parts': sum(o['op_name'] == 'DELEGATE' for o in it._get_ops_details())}, open(out, \"w\"))\n") \
    .replace("json.dump(sum((json.load(open(f\"{out}.part{k}\")) for k in range(4)), []), open(out, \"w\"))", "json.dump([json.load(open(f\"{out}.part{k}\")) for k in range(4)], open(out, \"w\"))")
assert all(s in INFER2 for s in ("LRT_DIR", "KERN", "HS.update", "'parts'", "json.dump([json.load"))
pathlib.Path("/kaggle/working/infer2.py").write_text(INFER2)


def env312():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True); u = [sys.executable, "-m", "uv"]
    subprocess.run([*u, "venv", "-q", "--python", "3.12", "/kaggle/temp/py312"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "torch==2.11.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "numpy==2.1.3", "pillow", "flatbuffers", "absl-py"], check=True)
    for v in ("1.4.0", "2.1.1", "2.1.2", "2.1.3", "2.3.0"): subprocess.run([*u, "pip", "install", "-q", "--python", PY, "--no-deps", "--target", str(LIBS / v), f"ai-edge-litert=={v}"], check=True)
    return {"ok": True}


def score(d, ids):
    if not d: return {"AP": 0.0, "n_dets": 0}
    e = LVISEval(gt, LVISResults(gt, d, max_dets=300), "bbox"); e.params.img_ids = ids; e.params.max_dets = 300; e.run(); return {**{k: round(100 * float(v), 2) for k, v in e.get_results().items() if k in ("AP", "AP50", "APr", "APc", "APf")}, "n_dets": len(d)}


def ev(name, ver, kern, ids, tag):
    import gzip
    for q in W.glob("d2.json*"): q.unlink()                                          # never score files left by an earlier run
    J = {"ids": ids, "paths": [str(path(i)) for i in ids], "cat_ids": cat_ids, "mode": "squash", "map": GR[kind]["map"], "params": str(W / "params.npz")}; (W / "j2.json").write_text(json.dumps(J)); out = W / "d2.json"; t0 = time.time()
    r = subprocess.run([PY, "/kaggle/working/infer2.py", str(OUT / f"{name}.tflite") if name != "float" else str(W / "float.tflite"), str(W / "j2.json"), str(out)], capture_output=True, text=True, env={**os.environ, "LRT_DIR": str(LIBS / ver), "KERN": kern})
    if not out.exists(): return {"ok": False, "error": (r.stdout + r.stderr)[-1500:]}
    p = json.loads(out.read_text()); d = sum((x["d"] for x in p), []); json.dump([[x["image_id"], x["category_id"], [round(z, 2) for z in x["bbox"]], round(x["score"], 4)] for x in d], gzip.open(OUT / f"dets_{tag}_{name}_{ver}_{kern}.json.gz", "wt"))
    return {"ok": True, **score(d, ids), "raw_sha": hashlib.sha1("".join(x["sha"] for x in p).encode()).hexdigest()[:12], "xnnpack_parts": p[0]["parts"], "s_per_image_4_workers": round((time.time() - t0) / len(ids), 2)}


def build():
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"])); g = m.subgraphs[0]; assert set(tstats(GR[kind]["cal"])) == set(GR[kind]["mer"]), "range names differ from the graph";  ops = [(OPN.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?"), nm(g.tensors[o.outputs[0]])) for o in g.operators]; allo = {n for _, n in ops}; r = {"ok": True}
    for f, keep in (("float", ()), ("A", ("CONV_2D", "FULLY_CONNECTED", "BATCH_MATMUL")), ("B", ("FULLY_CONNECTED", "BATCH_MATMUL")), ("C", ("BATCH_MATMUL",)), ("D", ("FULLY_CONNECTED",))):
        blob = requant(kind, GR[kind]["mer"], allo - {n for t, n in ops if t in keep}); (W / "float.tflite" if f == "float" else OUT / f"{f}.tflite").write_bytes(blob)
        q = fu.convert_bytearray_to_object(bytearray(blob)); h = q.subgraphs[0]; z = [(int(h.tensors[o.inputs[1]].type), int(h.tensors[o.inputs[1]].quantization.zeroPoint[0]) if h.tensors[o.inputs[1]].type == 9 else None) for o in h.operators if max(q.operatorCodes[o.opcodeIndex].builtinCode, q.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode) == sch.BuiltinOperator.BATCH_MATMUL]
        r[f] = {"MB": round(len(blob) / 1e6, 1), "sha1": hashlib.sha1(blob).hexdigest(), "bmm_int8": sum(t == 9 for t, _ in z), "bmm_int8_nonzero_second_zero_point": sum(bool(v) for t, v in z if t == 9), "float_ops": ops_summary(blob)["float_ops"]}
    return r


step("env312", env312); step("build", build)
fl = step("sel_float", lambda: ev("float", "2.3.0", "OPT", SEL, "sel"))["AP"]; pick = None
for f in "ABC":
    r = step(f"sel_{f}", lambda: ev(f, "2.3.0", "OPT", SEL, "sel"))
    if r.get("ok") and r["AP"] >= 0.5 * fl: pick = f; break
if SMOKE and not pick: pick = "C"
report["picked"] = pick; save(); print("PICKED", pick, flush=True)
if pick:
    PLAN = [(pick, "2.3.0", "OPT"), (pick, "2.1.2", "XNN"), (pick, "2.3.0", "XNN"), ("D", "2.3.0", "OPT"), ("D", "2.1.2", "XNN"), ("D", "2.3.0", "XNN"), (pick, "2.1.1", "XNN"), (pick, "2.1.3", "XNN"), (pick, "1.4.0", "XNN"), ("float", "2.3.0", "OPT")]
    for f, v, k in PLAN: step(f"test|{f}|{v}|{k}", lambda: ev(f, v, k, TEST, "test"))
for f in "ABC":
    if f != pick: (OUT / f"{f}.tflite").unlink(missing_ok=True)
print("DONE", report["wall_s"])
