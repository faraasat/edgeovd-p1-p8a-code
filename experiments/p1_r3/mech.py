"""P1 evidence round, experiment C (descriptive mechanism log, docs/research/meta/readiness/p1-experiments-prereg.md).
usage: python mech.py WORK OUT PAIRS N_IMG ; PAIRS = space separated size:seed:dirname, dirname under /vol/out holding yw_n{size}_s{seed}.json (stored per-tensor ranges).
For each draw and each of minmax and MER: quantised forward of the first N_IMG evaluation images with the stored ranges; per activation quantiser log the clipped fraction,
the noise-to-signal ratio (squared quantise-dequantise error over signal energy) and the range width over the median per-image width."""
import json, os, pathlib, re, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import quantsim as Q
WORK, OUT, PAIRS, NIMG = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3].split(), int(sys.argv[4])
dev = "cuda" if torch.cuda.is_available() else "cpu"
names = json.load(open(WORK / "in/names.json")); order = json.load(open(WORK / "in/img_order.json"))
import ultralytics
yw = ultralytics.YOLOWorld("yolov8s-worldv2.pt"); net = yw.model
emb = np.load(WORK / "in/emb.npz")["name"]
net.txt_feats = torch.from_numpy(emb)[None].to(net.txt_feats.dtype); net.model[-1].nc = len(names)
net.model[-1].no = len(names) + net.model[-1].reg_max * 4
net = net.fuse().eval().to(dev)
qm = Q.wrap(net, lambda n, m: isinstance(m, torch.nn.Conv2d), qout=lambda n: re.search(r"cv[23]\.\d\.2$", n) is not None)
stats = Q.all_stats(qm)


def prep(path):
    im = Image.open(path).convert("RGB"); w, h = im.size; r = min(640 / w, 640 / h); nw, nh = round(w * r), round(h * r)
    cv = Image.new("RGB", (640, 640), (114, 114, 114)); px, py = (640 - nw) // 2, (640 - nh) // 2
    cv.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    return torch.from_numpy(np.asarray(cv, dtype=np.float32).transpose(2, 0, 1) / 255)


import urllib.request, time
def fetch(iid):
    p = WORK / "va" / f"{iid:012d}.jpg"
    for _ in range(8):
        if p.exists() and p.stat().st_size > 1000: return p
        try: urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{iid:012d}.jpg", p)
        except OSError: time.sleep(2)
    raise RuntimeError(iid)
X = [prep(fetch(i)).to(dev) for i in order[:NIMG]]

REC = None
def call(self, x):
    if Q.ST.mode != "quant": return x
    r = self.rng[Q.ST.e]; y = Q.fakeq(x, r[0], r[1])
    if REC is not None:
        xf = x.detach().float(); a = REC.setdefault(self.name, {"clip": 0.0, "n": 0, "err": 0.0, "sig": 0.0, "wid": [], "rw": float((r[1] - r[0]).item())})
        a["clip"] += float(((xf < r[0]) | (xf > r[1])).sum().item()); a["n"] += xf.numel()
        a["err"] += float(((y.detach().float() - xf) ** 2).sum().item()); a["sig"] += float((xf ** 2).sum().item()); a["wid"].append(float((xf.max() - xf.min()).item()))
    return y
Q.Stat.__call__ = call

res = {}
for pr in PAIRS:
    size, seed, d = pr.split(":")
    st = json.load(open(f"/vol/out/{d}/yw_n{size}_s{seed}.json"))["ranges"]
    for s in stats:
        rr = st[s.name]["rng"]; s.rng = torch.tensor([rr[0], rr[1]], dtype=torch.float32, device=dev)
    for e, en in enumerate(("minmax", "mer")):
        REC = {}; Q.ST.mode = "quant"; Q.ST.e = e; Q.ST.ada = False
        with torch.no_grad():
            for x in X: net(x[None])
        Q.ST.mode = "fp32"
        L = {k: [v["clip"] / v["n"], v["err"] / max(v["sig"], 1e-30), v["rw"] / max(float(np.median(v["wid"])), 1e-12)] for k, v in REC.items()}
        c = np.array([v[0] for v in L.values()]); nsr = np.array([v[1] for v in L.values()]); rw = np.array([v[2] for v in L.values()])
        res[f"n{size}_s{seed}_{en}"] = {"n_tensors": len(L), "mean_clip": float(c.mean()), "max_clip": float(c.max()), "mean_log10_nsr": float(np.log10(np.maximum(nsr, 1e-12)).mean()),
                                        "max_nsr": float(nsr.max()), "mean_log2_relw": float(np.log2(rw).mean()), "layers": L}
        print(pr, en, {k: round(v, 5) for k, v in res[f"n{size}_s{seed}_{en}"].items() if k not in ("layers", "n_tensors")}, flush=True)
json.dump(res, open(OUT / "mech.json", "w"))
