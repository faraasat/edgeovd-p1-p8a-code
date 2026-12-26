"""LLM-written prompts on both detectors (docs/phases/p8a-llm-prompts-prereg.md). Same stages as p8a_prompts/driver.py (packed as base.py)."""
import json
import pathlib
import sys

import numpy as np

import base

TXT = json.loads((base.HERE / "llm_texts.json").read_text())
base.YW = base.OWL = ("name", "syn", "lsyn", "ldesc", "lswap", "lrand")
PAIRS = [("lsyn", "name"), ("ldesc", "name"), ("ldesc", "lswap"), ("ldesc", "lrand"), ("lswap", "name"), ("lrand", "name"), ("lsyn", "syn")]


def texts(meta):
    assert meta["names"] == TXT["names"]
    return {"name": [[x] for x in meta["names"]], "syn": meta["syns"], **TXT["texts"]}


base.texts = texts


def pairs(dst):
    dst, out = pathlib.Path(dst), {}
    for m in ("yw", "owl"):
        R = {v: np.load(dst / f"{m}__{v}.npz") for v in base.YW}
        for a, b in PAIRS:
            for B in ("B300", "B1000"):
                d = R[a][B] - R[b][B]
                se = d[1:].std(0, ddof=1)
                out[f"{m} {a}-{b} {B}"] = {g: [round(float(d[0, i] + s * z * se[i]), 3) for s, z in ((0, 0), (-1, 1.96), (1, 1.96), (-1, 2.73), (1, 2.73))] for i, g in enumerate(("AP", "APr", "APc", "APf"))}
    (dst / "pairs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        for n, k in ((24, "trial"), (13000, "full")):
            base.full(n, f"/kaggle/temp/{k}", f"/kaggle/working/{k}")
            pairs(f"/kaggle/working/{k}")
    elif a[0] == "pairs":
        pairs(a[1])
    elif a[0] == "eval":
        base.evaluate_all(int(a[1]), a[2], a[3])
    elif a[0] == "yw":
        base.yw(int(a[1]), a[2])
    else:
        base.owl(int(a[1]), a[2], check=a[0] == "check")
