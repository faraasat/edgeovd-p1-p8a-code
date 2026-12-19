"""Rebuild img_order.json and names.json exactly as scripts/llmcv/cascade_detect.py did, then fetch the first 2,000 images."""
import json, pathlib, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ann, imgdir, out = sys.argv[1:4]
imgdir, out = pathlib.Path(imgdir), pathlib.Path(out)
imgdir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
val = json.loads(pathlib.Path(ann).read_text())
cats = sorted(val["categories"], key=lambda c: c["id"])
names = [c["name"].replace("_", " ") for c in cats]
ids = sorted(im["id"] for im in val["images"] if "/val2017/" in im["coco_url"])
rng = np.random.default_rng(0)
ids = [int(i) for i in rng.permutation(ids)]
(out / "names.json").write_text(json.dumps(names)); (out / "img_order.json").write_text(json.dumps(ids))
print("minival images", len(ids), "first", ids[:3], flush=True)
def get(iid):
    p = imgdir / f"{iid:012d}.jpg"
    for _ in range(6):
        if p.exists() and p.stat().st_size > 1000: return
        try: urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{iid:012d}.jpg", p)
        except OSError: time.sleep(2)
with ThreadPoolExecutor(8) as ex: list(ex.map(get, ids[:2000]))
print("images", len(list(imgdir.glob("*.jpg"))), flush=True)
