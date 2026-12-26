"""Prompt contrasts on random subsets. Rules: docs/phases/p8a-prompt-size-prereg.md. Free Kaggle T4 x2, private.
sizes.py            trial on 1,200 images, then all 13,000: inference on both GPUs, then the subset analysis"""
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "src")]
import driver

VAR = {"yw": ("photo", "def", "namedef", "tpl"), "owl": ("def", "namedef", "tpl")}


def job(a):
    from selection_large import Set, rank_by
    from evaluate import ap_masked, load_pool
    n, out, m, v, sizes = a
    meta = json.loads((pathlib.Path(out) / "meta.json").read_text())
    left, imgs = n, []
    for im in meta["images"]:
        im = dict(im)
        if im["set"] == "confirm":
            left -= 1
            im["set"] = "confirm" if left >= 0 else "rest"
        imgs.append(im)
    pool = load_pool(out, f"yw{v}", "iou0.7") if m == "yw" else load_pool(out, "owl", v)
    S = Set(json.loads(driver.find("lvis_v1_val.json").read_text()), {"images": imgs}, pool, "confirm")
    del pool
    from small_set_test import subsets
    W = subsets(S.n, sizes=sizes)
    r = rank_by(S.img, S.logit)[S.use]
    return m, v, {b: ap_masked(S.L, S.tp, S.ign, S.score, r < b, W) * 100 for b in (300, 1000)}


def analyse(n, out, dst, sizes):
    from multiprocessing import Pool
    from effect_shape import shape
    from small_set_test import exaggerated
    jobs = [(n, out, m, v, sizes) for m in VAR for v in ("name", *VAR[m])]
    ap = {}
    with Pool(2, maxtasksperchild=1) as p:
        for m, v, r in p.imap_unordered(job, jobs):
            ap[m, v] = r
            print("scored", m, v, flush=True)
    res = {"n": n, "sizes": sizes, "contrasts": {}}
    for m in VAR:
        for v in VAR[m]:
            for b in (300, 1000):
                d, base = ap[m, v][b] - ap[m, "name"][b], np.nanmean(ap[m, "name"][b], axis=1)
                dm = np.nanmean(d, axis=1)
                e = {"full_d": round(float(dm[0]), 3), "by_size": {}}
                for i, s in enumerate(sizes):
                    k = slice(1 + 40 * i, 41 + 40 * i)
                    e["by_size"][s] = {"d": round(float(dm[k].mean()), 3), "sd": round(float(dm[k].std(ddof=1)), 3),
                                       "S1": exaggerated(dm[k], dm[0], 1.2), "S2": exaggerated(dm[k] / base[k], dm[0] / base[0], 1.1)}
                e["shape"] = shape(d, slice(1 + 40 * sizes.index(1000), 41 + 40 * sizes.index(1000)))
                res["contrasts"][f"{m} {v} B{b}"] = e
    pathlib.Path(dst).write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def full(n, out, dst, sizes):
    t0, me = time.time(), [sys.executable, str(HERE / "driver.py")]
    a = subprocess.Popen([*me, "yw", str(n), out], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    subprocess.run([*me, "owl", str(n), out], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}, check=True)
    assert a.wait() == 0, "yw stage failed"
    print("inference done", round(time.time() - t0), "s", flush=True)
    analyse(n, out, dst, sizes)
    print("all done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    full(1200, "/kaggle/temp/trial", "/kaggle/working/trial.json", (500, 1000))
    full(13000, "/kaggle/temp/full", "/kaggle/working/prompt_sizes.json", (500, 1000, 2000, 4000, 8000))
