# ---- diagnostic only (not a gate attempt, no recipe choice): where does INT8 lose the signal, and is the float-op route sound?
FL = {}
step("bias_and_tail_check", find_bias); MODE["m"] = "squash"
step("export_onnx", export_onnx); kind = "tanh"
step("float_build", lambda: build_float(kind))
FL[kind] = step("float_eval", lambda: tfl_eval(W / "tanh_float.tflite", kind))["AP"]
step("calibrate", lambda: calibrate(kind))
(OUT / "calibrated_tanh.tflite").write_bytes(GR[kind]["cal"]); (OUT / "map.json").write_text(json.dumps(GR[kind]["map"]))


def graph():
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"])); g = m.subgraphs[0]
    return g, [(OPN.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?"), nm(g.tensors[o.outputs[0]])) for o in g.operators]


G, OPS = graph()
allt = [nm(t) for t in G.tensors]; dup = {n: c for n, c in collections.Counter(allt).items() if c > 1}
report["duplicate_tensor_names"] = {"n": len(dup), "examples": list(dup)[:5]}


def tensors(blob, x):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_content=blob, num_threads=4, experimental_preserve_all_tensors=True, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); it.allocate_tensors()
    i = it.get_input_details()[0]; it.set_tensor(i["index"], x.transpose(0, 3, 1, 2) if int(i["shape"][1]) == 3 else x); it.invoke(); r = {}
    want = {n for _, n in OPS} - set(dup)
    for d in it.get_tensor_details():
        if d["name"] in want and d["name"] not in r:
            try: v = it.get_tensor(d["index"])
            except ValueError: continue
            s, z = d["quantization"]
            r[d["name"]] = ((v.astype(np.float32) - z) * s if v.dtype == np.int8 else v.astype(np.float32)).ravel()
    return r


XD = tin(EV[0], "squash")[0]; REF = tensors(GR[kind]["cal"], XD)


def trace(blob):
    q = tensors(blob, XD); o = []
    for k, (t, n) in enumerate(OPS):
        if n in REF and n in q and q[n].size == REF[n].size:
            a, b = REF[n], q[n]; a0, b0 = a - a.mean(), b - b.mean()
            o.append([k, t, n[-60:], round(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)), 4), round(float(((a - b) ** 2).mean() / (a0 ** 2).mean().clip(1e-12)), 4), round(float(np.abs(a).max()), 3), round(float(np.median(np.abs(a))), 4)])
    return o


ln = float_ops(kind, False, True)[0]; box = float_ops(kind, True, False)[0]; ev = {n for _, n in OPS}
pick = lambda *t: {n for a, n in OPS if a in t}
CASES = {"all_float_control": ("mer", ev), "base_mer": ("mer", set()), "base_minmax": ("glob", set()), "ln_mer": ("mer", ln | box), "ln_minmax": ("glob", ln | box),
         "ln_and_all_adds_float_mer": ("mer", ln | box | pick("ADD")), "only_dense_int8_mer": ("mer", ev - pick("FULLY_CONNECTED")), "only_dense_int8_minmax": ("glob", ev - pick("FULLY_CONNECTED"))}


def case(n):
    rg, deny = CASES[n]; blob = requant(kind, GR[kind][rg], deny); (W / "c.tflite").write_bytes(blob); tr = trace(blob)
    (OUT / f"trace_{n}.json").write_text(json.dumps(tr)); s = ops_summary(blob)
    r = {"ranges": rg, "n_float_ops": sum(s["float_ops"].values()), **tfl_eval(W / "c.tflite", kind)}
    r["keeps"] = round(r.get("AP", 0) / max(FL[kind], 1e-9), 3); r["first_ops_nmse_over_0.1"] = [t for t in tr if t[4] > 0.1][:8]; return r


for n in CASES: step("case_" + n, lambda n=n: case(n))
print("DONE", report["wall_s"])
