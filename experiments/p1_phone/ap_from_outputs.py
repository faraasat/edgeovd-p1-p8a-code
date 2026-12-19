"""Post-run LVIS AP from the raw benchmark_model dumps pulled by run_samsung.sh (or, with --x86, the same AP from a CPU interpreter run).
Runs on the Mac or in the Colab venv: needs numpy, torch, torchvision, lvis, pillow (and ai-edge-litert only for --x86).
  python ap_from_outputs.py --bundle BUNDLE_DIR --params params.pt --common common.py --lvis lvis_v1_val.json --phone ~/research-store/edgeovd/p1_phone/<serial> [--out summary.json]
  python ap_from_outputs.py --bundle BUNDLE_DIR ... --x86 [--keep-ref 3]      (baseline AP on the same images; saves first K raw outputs to BUNDLE/ref/ for cosine checks)
common.py = the regen run's /content/p1regen/working/common.py (letterbox, hwc, tail, dets), so the float tail is identical to the stored x86 results.
Not run yet. Prints one row per model: n_ok, AP/AP50/APr/APc/APf, mean latency (phone), cosine vs x86 reference (first K images)."""
import argparse, importlib.util, json, pathlib, sys
import numpy as np, torch
for _a, _t in (("float", float), ("int", int), ("bool", bool)):  # lvis 0.5.3 uses removed numpy aliases
    if not hasattr(np, _a): setattr(np, _a, _t)

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True); ap.add_argument("--params", required=True); ap.add_argument("--common", required=True)
ap.add_argument("--lvis", required=True); ap.add_argument("--phone"); ap.add_argument("--x86", action="store_true")
ap.add_argument("--subset-of", help="with --x86: only images that have a phone output in this dir"); ap.add_argument("--keep-ref", type=int, default=3); ap.add_argument("--out")
a = ap.parse_args()
B = pathlib.Path(a.bundle); META = json.load(open(B / "meta.json")); IDS = META["images"]
spec = importlib.util.spec_from_file_location("common", a.common); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
from lvis import LVIS, LVISEval, LVISResults
gt = LVIS(a.lvis); cat_ids = sorted(gt.get_cat_ids()); P = torch.load(a.params)


def split(buf, shapes):
    o, ys = 0, []
    for s in shapes:
        n = int(np.prod(s)); y = np.squeeze(buf[o:o + n].reshape(s), 0).astype(np.float32); ys.append(C.hwc(y)); o += n
    assert o == len(buf), (o, len(buf)); return ys


def lvis_meta(i):  # letterbox geometry from the annotation file (no image read)
    inf = gt.imgs[i]; w, h = inf["width"], inf["height"]; r = min(640 / w, 640 / h); nw, nh = round(w * r), round(h * r)
    return r, (640 - nw) // 2, (640 - nh) // 2


def ap_of(dets, ids):
    if not dets: return {"AP": 0.0}
    res = LVISEval(gt, LVISResults(gt, dets, max_dets=300), "bbox"); res.params.img_ids = ids; res.run()
    return {k: round(v * 100, 2) for k, v in res.get_results().items() if k in ("AP", "AP50", "APr", "APc", "APf")}


def cos(u, v): return float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


rows, summary = [], {}
for m in META["models"]:
    n_ok, dets, ids_ok, cosv, lat = 0, [], [], [], []
    ref_dir = B / "ref" / m["label"]
    if a.x86:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        it = Interpreter(model_path=str(B / "models" / m["file"]), num_threads=4, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors(); inp = it.get_input_details()[0]["index"]; outs = it.get_output_details(); ref_dir.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(IDS):
        f = B / "images" / f"{i:012d}.bin"
        if a.x86 and a.subset_of and not (pathlib.Path(a.subset_of) / m["label"] / f"{i:012d}.bin").exists(): continue
        if a.x86:
            x = np.fromfile(f, dtype=np.float32).reshape(1, 640, 640, 3); it.set_tensor(inp, x); it.invoke()
            parts = [it.get_tensor(o["index"]).astype(np.float32) for o in outs]; buf = np.concatenate([p.ravel() for p in parts])
            if k < a.keep_ref: buf.tofile(ref_dir / f"{i:012d}.bin")
        else:
            p = pathlib.Path(a.phone) / m["label"] / f"{i:012d}.bin"
            if not p.exists() or p.stat().st_size != m["out_bytes"]: continue
            buf = np.fromfile(p, dtype=np.float32)
            if k < a.keep_ref and (ref_dir / f"{i:012d}.bin").exists(): cosv.append(cos(np.fromfile(ref_dir / f"{i:012d}.bin", dtype=np.float32), buf))
        r, px, py = lvis_meta(i)
        dets += C.dets(*C.tail(split(buf, m["outputs"]), P), i, r, px, py, cat_ids); ids_ok.append(i); n_ok += 1
    row = {"label": m["label"], "n_ok": n_ok, **ap_of(dets, ids_ok), "n_dets": len(dets)}
    if not a.x86:
        lf = pathlib.Path(a.phone) / f"{m['label']}.latency_us.txt"
        if lf.exists() and lf.read_text().split(): lat = [int(float(t)) for t in lf.read_text().split()]; row["latency_ms_mean"] = round(float(np.mean(lat)) / 1000, 1)
        if cosv: row["cos_vs_x86_min"] = round(min(cosv), 4)
    rows.append(row); print(json.dumps(row), flush=True)
summary = {"mode": "x86" if a.x86 else "phone", "n_images": len(IDS), "rows": rows}
if a.out: pathlib.Path(a.out).write_text(json.dumps(summary, indent=1))
