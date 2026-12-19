"""Build regen_run.py (Colab/Linux copy of the P1 range-study template) and regen_cfg.json for the four phone-check INT8 files.
No compute here beyond reading small JSON; run on any machine. Usage: python make_colab_script.py [--work /content/p1regen] [--no-eval]
The generated script is the SAME code that made the stored results (notebooks/kaggle/ovd_int8_v6_range/template_range.py), with only
path rewrites and four marked patches (keep .tflite files, skip pooled histograms, optional eval skip, record std-convert sha1)."""
import argparse, json, pathlib, re

R = pathlib.Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser(); ap.add_argument("--work", default="/content/p1regen"); ap.add_argument("--no-eval", action="store_true")
a = ap.parse_args()
T = (R / "notebooks/kaggle/ovd_int8_v6_range/template_range.py").read_text()
D = json.loads((R / "configs/ovd_int8_v6_calsize_draws.json").read_text())
PLAN = {  # draw -> estimators (all first-1000 images, OPT kernel = BUILTIN_WITHOUT_DEFAULT_DELEGATES, as in the stored range study)
    "lvis_n128_s7": ["minmax", "mer"],   # bad draw (minmax) + MER repair
    "lvis_n128_s9": ["minmax"],          # bad draw
    "lvis_n128_s0": ["minmax"],          # good (typical) draw, see RUNBOOK.md
}
cfgs = []
for name, ests in PLAN.items():
    d = D["draws"][name]; assert d["size"] == 128 and len(d["ids"]) == 128
    cfgs.append({"name": name, "draw": name, "pool": d["pool"], "size": 128, "seed": d["seed"], "ids": d["ids"],
                 "plan": [{"est": e, "set": "first", "resolver": "OPT"} for e in ests]})
CFG = {"shard": "p1phone", "model": "yolov8s-worldv2.pt", "n_eval": 1000, "fp32": [], "ev1000_sha1": D["ev1000_sha1"], "do_eval": not a.no_eval, "configs": cfgs}
W = a.work


def sub(old, new, count=1):
    global T
    assert T.count(old) == count, (old[:60], T.count(old))
    T = T.replace(old, new)


# patch 1: no pip inside the script (pinned venv is built by colab_setup.sh)
T, n = re.subn(r'pip\("ultralytics".*?"pillow"\)', "pass  # packages come from colab_setup.sh (pinned)", T, flags=re.S); assert n == 1
# patch 2: skip the pooled-histogram pass (only needed for p99.9/p99.99; does not touch minmax or mer)
sub("H, missing = pooled_hist(cal, ids, glob)", "H, missing = {}, []   # P1PHONE: histogram pass skipped")
# patch 3: keep the standard-convert file (this is the min/max draw file of the calibration-size study) and its sha1
sub("std_r = dump_ranges(pathlib.Path(std).read_bytes()); pathlib.Path(std).unlink()",
    "std_r = dump_ranges(pathlib.Path(std).read_bytes()); r['std_tflite_sha1'] = hashlib.sha1(pathlib.Path(std).read_bytes()).hexdigest(); "
    "__import__('shutil').copy(std, OUT / f\"{c['name']}_minmax_std.tflite\"); pathlib.Path(std).unlink()")
# patch 4: keep every estimator file; optional eval skip
sub("tfl = str(W / f\"{c['name']}_{e}.tflite\"); pathlib.Path(tfl).write_bytes(qb)",
    "tfl = str(W / f\"{c['name']}_{e}.tflite\"); pathlib.Path(tfl).write_bytes(qb); __import__('shutil').copy(tfl, OUT / f\"{c['name']}_{e}_requant.tflite\")")
sub("ra.update(ref_eval(tfl, pl[\"set\"], pl[\"resolver\"])); pathlib.Path(tfl).unlink()",
    "ra.update(ref_eval(tfl, pl[\"set\"], pl[\"resolver\"]) if CFG.get(\"do_eval\", True) else {\"eval_skipped\": True}); pathlib.Path(tfl).unlink()")
# paths
T = T.replace("/kaggle/temp", f"{W}/temp").replace("/kaggle/working", f"{W}/working").replace("/kaggle/input", f"{W}/input")
T = T.replace("__CFG__", json.dumps(CFG))
out = pathlib.Path(__file__).parent
(out / "regen_run.py").write_text(T); (out / "regen_cfg.json").write_text(json.dumps(CFG))
print("wrote regen_run.py", len(T), "bytes; do_eval", CFG["do_eval"])
