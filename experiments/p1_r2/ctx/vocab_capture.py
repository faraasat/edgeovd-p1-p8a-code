"""P8 vocab scaling (pre-registered in docs/phases/p8-vocab-scaling.md): YOLO-World S v2 with text vocabularies of
different sizes; per image, two decoding paths from ONE forward pass. Measurement only: ultralytics is AGPL and is
imported here only, never from src/.

  uv run --with ultralytics --with git+https://github.com/ultralytics/CLIP.git \
    python scripts/levers/vocab_capture.py CFG SETS.json IMG_ORDER.json IMGDIR EMB.npz OUTDIR [--lo=0] [--hi=1000] [--threads=4]

CFG = v80 | v{160,320,640}_d{0,1,2} | v1203. The vocabulary is E (80 evaluated classes, from SETS.json) plus the first
size-80 classes of draw d's permutation. Paths (both multi-label NMS, conf .001, IoU .7, max_det 1000):
  std  : NMS over all vocabulary classes, then keep detections of E classes.
  ctrl : drop non-E class scores BEFORE NMS (the neck was still conditioned on the full vocabulary).
Writes OUTDIR/<cfg>/<path>/dets_XXXXX.npz (shards of 100 images; pos = index in the order; cls = LVIS 0-based idx)."""
import json
import pathlib
import sys
import time

import numpy as np

SHARD = 100


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    cfg, sets_f, order_f, imgdir, emb_f, outdir = a
    lo, hi, threads = int(o.get("lo", 0)), int(o.get("hi", 1000)), int(o.get("threads", 4))
    maxdet = int(o.get("maxdet", 1000))  # P1 R2: 1000 reproduces the original runs; 10000 lifts the cap
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import nms as nmod
    from ultralytics.utils import ops

    sets = json.loads(pathlib.Path(sets_f).read_text())
    E = sets["E"]
    size = int(cfg.split("_")[0][1:])
    perm = sets["draw_perm"][cfg.split("_d")[1] if "_d" in cfg else "0"]
    extra = perm[: size - len(E)]
    V = E + extra  # vocabulary index -> LVIS idx; E occupies vocabulary positions 0..79
    assert len(V) == size and len(set(V)) == size
    ids = json.loads(pathlib.Path(order_f).read_text())
    names = json.loads((pathlib.Path(order_f).parent / "names.json").read_text())
    emb = np.load(emb_f)["name"]
    torch.set_num_threads(threads)

    def wrap(orig):
        def f(*aa, **k):
            k["multi_label"] = True
            return orig(*aa, **k)
        return f

    for mod in (ops, nmod):
        if hasattr(mod, "non_max_suppression"):
            mod.non_max_suppression = wrap(mod.non_max_suppression)
    stash = []
    orig_pp = DetectionPredictor.postprocess
    ne = len(E)

    def pp(self, preds, img, orig_imgs, **kw):
        full = orig_pp(self, preds, img, orig_imgs, **kw)
        t = preds[0] if isinstance(preds, (list, tuple)) else preds
        sl = torch.cat([t[:, :4], t[:, 4:4 + ne]], 1)  # E occupy the first ne vocabulary slots
        stash.append(orig_pp(self, sl, img, orig_imgs, **kw))
        return full

    DetectionPredictor.postprocess = pp
    yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt")
    yw.set_classes([names[i] for i in V])
    yw.model.txt_feats = torch.from_numpy(emb[V])[None].to(yw.model.txt_feats.dtype)  # == name prompt (cos>=.999 checked earlier)
    Va = np.array(V)
    out = pathlib.Path(outdir) / cfg
    for p in ("std", "ctrl"):
        (out / p).mkdir(parents=True, exist_ok=True)
    t0, times = time.time(), []
    for s in range(lo, hi, SHARD):
        if (out / "ctrl" / f"dets_{s:05d}.npz").exists():
            continue
        acc = {p: ([], [], [], []) for p in ("std", "ctrl")}
        for k in range(s, min(s + SHARD, hi)):
            t1 = time.perf_counter()
            stash.clear()
            r = yw.predict(str(pathlib.Path(imgdir) / f"{ids[k]:012d}.jpg"), imgsz=640, conf=0.001, iou=0.7,
                           max_det=maxdet, verbose=False, device="cpu")[0]
            times.append(time.perf_counter() - t1)
            for p, res in (("std", r), ("ctrl", stash[0][0])):
                b = res.boxes
                c = b.cls.cpu().numpy().astype(np.int64)
                m = c < ne if p == "std" else np.ones(len(c), bool)  # std: filter AFTER NMS
                acc[p][0].append(np.full(int(m.sum()), k, np.int32))
                acc[p][1].append(b.xyxy.cpu().numpy().astype(np.float32)[m])
                acc[p][2].append(b.conf.cpu().numpy().astype(np.float32)[m])
                acc[p][3].append(Va[c[m]].astype(np.int16))
        for p in ("std", "ctrl"):
            pos, box, sc, cl = (np.concatenate(x) for x in acc[p])
            np.savez_compressed(out / p / f"dets_{s:05d}.npz", pos=pos, box=box, score=sc, cls=cl)
        print(cfg, s + SHARD, hi, f"{time.time() - t0:.0f}s median {1000 * np.median(times):.0f}ms", flush=True)


if __name__ == "__main__":
    main()
