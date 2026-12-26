import sys; sys.path.insert(0, sys.argv[1]); from ai_edge_litert import schema_py_generated as sch; from ai_edge_litert.tools import flatbuffer_utils as fu
for f in sys.argv[2:]:
    m = fu.read_model(f); g = m.subgraphs[0]; code = {v: k for k, v in vars(sch.BuiltinOperator).items() if isinstance(v, int)}
    for i, o in enumerate(g.operators):
        c = m.operatorCodes[o.opcodeIndex]
        if code[max(c.builtinCode, c.deprecatedBuiltinCode)] != "BATCH_MATMUL": continue
        d = lambda t: (list(map(int, g.tensors[t].shape)), "const" if m.buffers[g.tensors[t].buffer].data is not None and len(m.buffers[g.tensors[t].buffer].data) else "input", "scales", len(g.tensors[t].quantization.scale), round(float(g.tensors[t].quantization.scale[0]), 6), "zp", int(g.tensors[t].quantization.zeroPoint[0]), "type", g.tensors[t].type)
        print(f.split("/")[-1], i, "adj", o.builtinOptions.adjX, o.builtinOptions.adjY, *[d(int(t)) for t in o.inputs], "->", d(int(o.outputs[0])))
