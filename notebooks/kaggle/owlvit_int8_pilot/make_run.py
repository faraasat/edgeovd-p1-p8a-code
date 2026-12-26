"""usage: make_run.py smoke|pilot  -> writes <tag>/run.py and <tag>/kernel-metadata.json"""
import json, pathlib, sys
H = pathlib.Path(__file__).parent; tag = sys.argv[1]; smoke = tag.startswith("smoke")
D = json.loads((H.parents[2] / "configs/ovd_int8_v6_calsize_draws.json").read_text()); ids = set()
def walk(o):
    if isinstance(o, dict): [walk(v) for v in o.values()]
    elif isinstance(o, list): [walk(v) for v in o]
    elif isinstance(o, int): ids.add(o)
walk(D["draws"])
cfg = {"tag": tag, "smoke": smoke, "n_eval": 8 if smoke else 200, "n_cal": 2 if smoke else 8, "ev1000_sha1": D["ev1000_sha1"], "study_cal_ids": sorted(ids)}
d = H / tag; d.mkdir(exist_ok=True)
src = (H / "template_pilot.py").read_text().replace("__CFG__", json.dumps(cfg)); compile(src, "run.py", "exec"); (d / "run.py").write_text(src)
n = f"edgeovd-owlvit-int8-{tag}"
(d / "kernel-metadata.json").write_text(json.dumps({"id": f"<kaggle-user>/{n}", "title": n, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true",
  "enable_gpu": "false", "enable_internet": "true", "dataset_sources": ["awsaf49/coco-2017-dataset", "alexanderyyy/lvis-v1-valid"], "competition_sources": [], "kernel_sources": []}))
print(tag, len(ids), "study calibration ids excluded")
