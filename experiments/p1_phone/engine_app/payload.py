"""payload.py LITERT_LIB MODEL_DIR IMAGE_BIN_DIR BMM_DIR OUT_DIR   Assets for the test app (OUT_DIR must not exist). Images: float32 letterboxed files, stored as uint8 (checked exact)."""
import glob, json, pathlib, shutil, sys
lib, md, ib, bmm, out = sys.argv[1:]; sys.path.insert(0, lib)
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert.tools import flatbuffer_utils as fu
O = pathlib.Path(out); (O / "bmm").mkdir(parents=True, exist_ok=False); M = []
for n in ("lvis_n8_s4_minmax", "lvis_n128_s4_mer"):
    f = f"{md}/{n}.tflite"; g = fu.read_model(f).subgraphs[0]; q = []
    for d in Interpreter(f).get_output_details():
        t = g.tensors[[o for o in g.operators if d["index"] in o.outputs][0].inputs[0]].quantization; assert len(t.scale) == 1; q.append((float(t.scale[0]), int(t.zeroPoint[0]), d["shape"].tolist()))
    M.append({"name": n, "scale": [x[0] for x in q], "zero": [x[1] for x in q], "shapes": [x[2] for x in q]}); shutil.copy(f, O)
IM = [p.stem for p in sorted(pathlib.Path(ib).glob("*.bin"))[:20]]
for i in IM:
    x = np.fromfile(f"{ib}/{i}.bin", np.float32); u = np.round(x * 255).astype(np.uint8); assert u.size == 640 * 640 * 3 and np.array_equal(u.astype(np.float32) / np.float32(255), x), i; u.tofile(O / f"{i}.u8")
B = sorted(pathlib.Path(p).stem for p in glob.glob(bmm + "/*.tflite")); assert len(B) == 48
for b in B:
    shutil.copy(f"{bmm}/{b}.tflite", O / "bmm"); z = np.load(f"{bmm}/{b}.npz")
    for k in "aby": z[k].astype(np.int8).tofile(O / "bmm" / f"{b}.{k}")
(O / "manifest.json").write_text(json.dumps({"models": M, "images": IM, "n_builtin": 5, "one_op": B})); print(IM[:4], sum(p.stat().st_size for p in O.rglob("*") if p.is_file()) / 1e6, "MB")
