"""P1 generality: build the Open Images V7 validation arm (docs/research/meta/readiness/p1-generality-prereg.md).
usage: python prep_oi.py OI_META_DIR OUT_DIR
Writes OUT/oi_val_lvisfmt.json (LVIS-format GT for 2,000 images), names.json, img_order.json, sets.json, and downloads images
(CC BY 2.0, open-images-dataset S3 mirror) to OUT/imgs."""
import csv, json, pathlib, sys, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
MINB = int(sys.argv[3]) if len(sys.argv) > 3 else 5
meta, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
cls = [r for r in csv.reader(open(meta / "class-descriptions-boxable.csv"))]
mid2idx = {m: i for i, (m, n) in enumerate(cls)}; names = [n.lower() for m, n in cls]
hier = json.load(open(meta / "bbox_labels_600_hierarchy.json"))
parent = set()
def walk(n):
    subs = n.get("Subcategory", [])
    if subs and n["LabelName"] in mid2idx: parent.add(n["LabelName"])
    for s in subs: walk(s)
walk(hier)
leaf = [i for i, (m, n) in enumerate(cls) if m not in parent]
imgs = [r for r in csv.DictReader(open(meta / "validation-images-with-rotation.csv"))]
ok = sorted(r["ImageID"] for r in imgs if r["Rotation"] in ("", "0", "0.0"))
rng = np.random.default_rng(0)
ids = [ok[i] for i in rng.permutation(len(ok))[:2000]]
iid = {h: k + 1 for k, h in enumerate(ids)}
import PIL.Image as I  # sizes need the images; download first
(out / "imgs").mkdir(exist_ok=True)
def get(h):
    p = out / "imgs" / f"{h}.jpg"
    for _ in range(6):
        if p.exists() and p.stat().st_size > 1000: return
        try: urllib.request.urlretrieve(f"https://open-images-dataset.s3.amazonaws.com/validation/{h}.jpg", p); return
        except OSError: time.sleep(2)
with ThreadPoolExecutor(8) as ex: list(ex.map(get, ids))
size = {h: I.open(out / "imgs" / f"{h}.jpg").size for h in ids}
anns, boxcnt = [], {}
for r in csv.DictReader(open(meta / "validation-annotations-bbox.csv")):
    h = r["ImageID"]
    if h not in iid or r["LabelName"] not in mid2idx: continue
    w, hh = size[h]; c = mid2idx[r["LabelName"]]
    x0, x1, y0, y1 = float(r["XMin"]) * w, float(r["XMax"]) * w, float(r["YMin"]) * hh, float(r["YMax"]) * hh
    anns.append({"id": len(anns) + 1, "image_id": iid[h], "category_id": c + 1, "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0})
    sp = 0 if iid[h] <= 1000 else 1
    boxcnt[(c, sp)] = boxcnt.get((c, sp), 0) + 1
neg = {h: [] for h in ids}
for r in csv.DictReader(open(meta / "validation-annotations-human-imagelabels-boxable.csv")):
    if r["ImageID"] in neg and r["Confidence"] == "0" and r["LabelName"] in mid2idx: neg[r["ImageID"]].append(mid2idx[r["LabelName"]] + 1)
gt = {"images": [{"id": iid[h], "width": size[h][0], "height": size[h][1], "neg_category_ids": neg[h], "not_exhaustive_category_ids": []} for h in ids],
      "annotations": anns, "categories": [{"id": i + 1, "name": n, "frequency": "f"} for i, n in enumerate(names)]}
elig = [i for i in leaf if boxcnt.get((i, 0), 0) >= MINB and boxcnt.get((i, 1), 0) >= MINB]
print("eligible by threshold", {t: sum(1 for i in leaf if boxcnt.get((i,0),0)>=t and boxcnt.get((i,1),0)>=t) for t in (1,2,3,5)})
rs = np.random.default_rng(0); E = sorted(int(x) for x in rs.choice(elig, 80, replace=False))
rest = [i for i in range(len(names)) if i not in set(E)]
perms = {str(d): [int(x) for x in np.random.default_rng(100 + d).permutation(rest)] for d in range(3)}
(out / "oi_val_lvisfmt.json").write_text(json.dumps(gt)); (out / "names.json").write_text(json.dumps(names))
(out / "img_order.json").write_text(json.dumps([iid[h] for h in ids]))
(out / "sets.json").write_text(json.dumps({"E": E, "draw_perm": perms, "n_E": 80, "n_leaf": len(leaf), "n_eligible_leaf": len(elig), "oi_ids": ids}))
print("images", len(ids), "boxes", len(anns), "leaf", len(leaf), "eligible leaf", len(elig), "E", len(E))
