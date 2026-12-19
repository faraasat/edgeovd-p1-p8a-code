"""P8 prompt levers (pre-registered in docs/phases/p8-prompt-levers.md): text-prompt variants for YOLO-World S v2.
Measurement only: ultralytics and CLIP (AGPL / MIT) are imported here only, never from src/.

  embed:  uv run --with ultralytics --with git+https://github.com/ultralytics/CLIP.git \
            python scripts/levers/prompt_capture.py embed LVIS_VAL.json OUTDIR
  run:    uv run --with ultralytics --with git+https://github.com/ultralytics/CLIP.git \
            python scripts/levers/prompt_capture.py run VARIANT IMG_ORDER.json IMGDIR OUTDIR [--n=2000] [--threads=4]

`embed` writes OUTDIR/emb.npz (variants x 1203 x 512, unit norm) and a small check json (baseline vs ultralytics'
own set_classes embedding). `run` writes resumable shards OUTDIR/<variant>/dets_XXXXX.npz with detections of the
first --n images of the order (position = index in the order), multi-label NMS, conf .001, IoU .7, max_det 1000."""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

SHARD = 100
TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "a close-up photo of a {}", "a cropped photo of the {}",
    "a bright photo of a {}", "a low resolution photo of a {}", "a photo of a small {}",
]
VARIANTS = ["name", "photo", "syn", "def", "namedef", "tpl", "syntpl"]


def clean(s: str) -> str:
    return s.replace("_", " ")


def encode(clip, model, texts: list[str], bs: int = 64):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            tok = clip.tokenize(texts[i : i + bs], truncate=True)
            f = model.encode_text(tok).float()
            out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out)


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def cmd_embed(ann_path, out):
    import clip
    import torch
    import ultralytics

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cats = sorted(json.loads(pathlib.Path(ann_path).read_text())["categories"], key=lambda c: c["id"])
    names = [clean(c["name"]) for c in cats]
    syns = [list(dict.fromkeys(clean(s) for s in c["synonyms"])) for c in cats]
    defs = [c["def"] for c in cats]
    torch.set_num_threads(8)
    model, _ = clip.load("ViT-B/32", device="cpu")
    model.eval()
    E = {}
    E["name"] = encode(clip, model, names)
    E["photo"] = encode(clip, model, [f"a photo of a {n}" for n in names])
    flat = [(i, s) for i, ss in enumerate(syns) for s in ss]
    syn_e = encode(clip, model, [s for _, s in flat])
    idx = np.array([i for i, _ in flat])
    E["syn"] = unit(np.stack([syn_e[idx == i].mean(0) for i in range(len(names))]))
    E["def"] = encode(clip, model, defs)
    E["namedef"] = encode(clip, model, [f"{n}: {d}" for n, d in zip(names, defs, strict=True)])
    E["tpl"] = unit(np.stack([encode(clip, model, [t.format(n) for n in names]) for t in TEMPLATES]).mean(0))
    # syn x tpl: per synonym mean over templates, then mean over synonyms of a class
    st = np.stack([encode(clip, model, [t.format(s) for _, s in flat]) for t in TEMPLATES]).mean(0)
    st = unit(st)
    E["syntpl"] = unit(np.stack([st[idx == i].mean(0) for i in range(len(names))]))
    # baseline agreement with ultralytics' own text features
    yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt")
    yw.set_classes(names)
    ref = yw.model.txt_feats.detach().cpu().numpy()[0]
    cos = (ref * E["name"]).sum(1)
    chk = {"baseline_cos_min": float(cos.min()), "baseline_cos_mean": float(cos.mean()),
           "n_classes": len(names), "n_single_synonym": int(sum(len(s) == 1 for s in syns)),
           "n_syn_equal_name_only": int(sum(s == [n] for s, n in zip(syns, names, strict=True))),
           "cos_to_name_mean": {k: float((E[k] * E["name"]).sum(1).mean()) for k in E},
           "cos_to_name_rare_mean": {k: float((E[k] * E["name"]).sum(1)[[c["frequency"] == "r" for c in cats]].mean())
                                     for k in E}}
    # how many definitions exceed 77 tokens (truncation extent)
    n_long = 0
    for d in defs:
        try:
            clip.tokenize([d], truncate=False)
        except RuntimeError:
            n_long += 1
    chk["n_def_longer_than_77_tokens"] = n_long
    np.savez(out / "emb.npz", **{k: E[k] for k in VARIANTS})
    (out / "emb_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
    if chk["baseline_cos_min"] < 0.999:
        sys.exit("baseline embedding does not match ultralytics set_classes: abort (pre-registered)")


def cmd_run(variant, order_f, imgdir, outdir, n=2000, threads=4):
    import torch
    import ultralytics
    from ultralytics.utils import nms as nmod
    from ultralytics.utils import ops

    outdir = pathlib.Path(outdir)
    out = outdir / variant
    out.mkdir(parents=True, exist_ok=True)
    ids = json.loads(pathlib.Path(order_f).read_text())[:n]
    names = json.loads((pathlib.Path(order_f).parent / "names.json").read_text())
    E = np.load(outdir / "emb.npz")[variant]
    assert E.shape == (len(names), 512), E.shape
    torch.set_num_threads(threads)

    def wrap(orig):
        def f(*a, **k):
            k["multi_label"] = True
            return orig(*a, **k)

        return f

    for mod in (ops, nmod):
        if hasattr(mod, "non_max_suppression"):
            mod.non_max_suppression = wrap(mod.non_max_suppression)
    yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt")
    yw.set_classes(names)
    yw.model.txt_feats = torch.from_numpy(E)[None].to(yw.model.txt_feats.dtype)
    t0, times = time.time(), []
    for s in range(0, len(ids), SHARD):
        shard = out / f"dets_{s:05d}.npz"
        if shard.exists():
            continue
        pos, box, sc, cl = [], [], [], []
        for k in range(s, min(s + SHARD, len(ids))):
            t1 = time.perf_counter()
            r = yw.predict(str(pathlib.Path(imgdir) / f"{ids[k]:012d}.jpg"), imgsz=640, conf=0.001, iou=0.7,
                           max_det=1000, verbose=False, device="cpu")[0]
            times.append(time.perf_counter() - t1)
            b = r.boxes
            pos.append(np.full(len(b), k, np.int32))
            box.append(b.xyxy.cpu().numpy().astype(np.float32))
            sc.append(b.conf.cpu().numpy().astype(np.float32))
            cl.append(b.cls.cpu().numpy().astype(np.int16))
        np.savez_compressed(shard, pos=np.concatenate(pos), box=np.concatenate(box), score=np.concatenate(sc),
                            cls=np.concatenate(cl))
        print(variant, s + SHARD, len(ids), f"{time.time() - t0:.0f}s median {1000 * np.median(times):.0f}ms",
              flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
    if a[0] == "embed":
        cmd_embed(a[1], a[2])
    else:
        cmd_run(a[1], a[2], a[3], a[4], int(o.get("n", 2000)), int(o.get("threads", 4)))
