"""Compare a pulled Test Lab result dir against a reference dir of same-named .f32 samples
(reference = strided dump from TECNO/RTL adb run: every 61st float of the concatenated 6 outputs, same order).
usage: python compare_samples.py PULLED_DIR REF_DIR   -> per model: min/mean cosine, max abs diff."""
import sys, pathlib, collections, numpy as np
a, r = map(pathlib.Path, sys.argv[1:3]); res = collections.defaultdict(list)
for f in sorted(a.rglob("*.f32")):
    g = r / f.name
    if not g.exists(): continue
    x, y = np.fromfile(f, "<f4"), np.fromfile(g, "<f4"); n = min(len(x), len(y))
    x, y = x[:n].astype(np.float64), y[:n].astype(np.float64)
    res[f.name.split("__")[0]].append((x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12), np.abs(x - y).max()))
for m, v in res.items(): c = [t[0] for t in v]; print(m, "n", len(v), "cos min %.4f mean %.4f" % (min(c), np.mean(c)), "maxabs %.2f" % max(t[1] for t in v))
