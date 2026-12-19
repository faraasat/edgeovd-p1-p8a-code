"""Download the 3 x 128 calibration images (COCO train2017, else val2017) listed in regen_cfg.json. Usage: python fetch_calib.py WORK"""
import json, pathlib, sys, urllib.request
W = pathlib.Path(sys.argv[1]); cfg = json.load(open(pathlib.Path(__file__).parent / "regen_cfg.json"))
ids = sorted({i for c in cfg["configs"] for i in c["ids"]})
for i in ids:
    n = f"{i:012d}.jpg"
    if (W / "input/coco/val2017" / n).exists() or (W / "input/coco/train2017" / n).exists(): continue
    for sp in ("train2017", "val2017"):
        try:
            urllib.request.urlretrieve(f"http://images.cocodataset.org/{sp}/{n}", W / "input/coco" / sp / n); break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise SystemExit(f"cannot fetch {n}: {last}")
print("calibration images ready:", len(ids))
