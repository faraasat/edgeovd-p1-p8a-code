"""P1 round 2: simulated W8A8 post-training quantisation in PyTorch with pluggable activation-range estimators.
Weights: per-output-channel symmetric int8 (min/max), identical for every estimator and draw. Activations: per-tensor
asymmetric int8 on the INPUT of every wrapped Conv2d/Linear (plus the output of selected layers). Ranges come from one
calibration draw; one set of ranges per estimator, all evaluated on the same images in one pass.
Estimators (fixed in docs/research/meta/readiness/p1-round2-prereg.md, nothing tuned):
  minmax  global min/max over the draw (the converter default)
  mer     mean over images of the per-image min and max
  ema     debiased EMA (decay 0.9) of per-image min and max, images in sorted-id order
  p999    pooled 0.1/99.9 percentiles (16384-bin histogram over the global range)
  mse     range minimising the expected squared quantisation error (rounding noise plus clipping), 2-D grid search
  kl      entropy (KL) calibration over a 2-D grid of clip pairs (TensorRT-style, 256 levels)
Not simulated: integer accumulation, requantisation rounding, elementwise ops and attention matmuls stay float."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 16384
EST = ["minmax", "mer", "ema", "p999", "mse", "kl", "p9999"]
ACTIVE = set(EST)  # estimators whose ranges are actually computed (others get minmax, never evaluated)


class State:
    mode = "fp32"  # fp32 | pass1 | pass2 | quant
    e = 0
    ada = False   # use AdaRound-learned weights where available
    cap = False   # capture layer inputs/outputs for AdaRound


ST = State()


def fakeq(x, lo, hi):
    lo = torch.clamp(lo, max=0.0); hi = torch.clamp(hi, min=0.0)
    scale = (hi - lo).clamp_min(1e-12) / 255.0
    zp = torch.round(-128.0 - lo / scale)
    q = torch.clamp(torch.round(x / scale) + zp, -128, 127)
    return (q - zp) * scale


class Stat:
    """Observer and quantiser for one activation tensor."""

    def __init__(self, name):
        self.name = name; self.mins = []; self.maxs = []; self.hist = None; self.gmin = 0.0; self.gmax = 1.0
        self.rng = None  # tensor [len(EST), 2] on device

    def reset(self):
        self.mins = []; self.maxs = []; self.hist = None; self.rng = None

    def __call__(self, x):
        m = ST.mode
        if m == "pass1":
            self.mins.append(x.min().detach()); self.maxs.append(x.max().detach())
        elif m == "pass2":
            h = torch.histc(x.detach().float().flatten(), bins=NB, min=self.gmin, max=self.gmax).double()
            self.hist = h if self.hist is None else self.hist + h
        elif m == "quant":
            r = self.rng[ST.e]
            return fakeq(x, r[0], r[1])
        return x

    def finish_pass1(self):
        mn = torch.stack(self.mins).float().cpu().numpy(); mx = torch.stack(self.maxs).float().cpu().numpy()
        self.pmin, self.pmax = mn, mx
        self.gmin = float(min(mn.min(), 0.0)); self.gmax = float(max(mx.max(), 0.0))
        if self.gmax - self.gmin < 1e-9: self.gmax = self.gmin + 1e-6

    def finish_pass2(self, dev):
        h = self.hist.cpu().numpy()
        r = ranges(self.pmin, self.pmax, h, self.gmin, self.gmax)
        self.rng = torch.tensor(r, dtype=torch.float32, device=dev)
        self.hist = None


class QMod(nn.Module):
    def __init__(self, m, name, qout=False):
        super().__init__()
        self.m = m; self.lin = isinstance(m, nn.Linear)
        self.si = Stat(name + ".in"); self.so = Stat(name + ".out") if qout else None
        with torch.no_grad():
            w = m.weight.detach().clone(); flat = w.reshape(w.shape[0], -1)
            s = flat.abs().amax(1).clamp_min(1e-8) / 127.0
            self.register_buffer("wq", (torch.round(flat / s[:, None]).clamp(-127, 127) * s[:, None]).reshape_as(w))
            self.scale = s; self.wada = None; self.cx = []; self.cy = []

    @property
    def weight(self): return self.m.weight

    @property
    def bias(self): return self.m.bias

    def fwd(self, x, w):
        return F.linear(x, w, self.m.bias) if self.lin else self.m._conv_forward(x, w, self.m.bias)

    def forward(self, x):
        if ST.cap: self.capture(x)
        if ST.mode == "quant":
            y = self.fwd(self.si(x), self.wada if (ST.ada and self.wada is not None) else self.wq)
            return self.so(y) if self.so is not None else y
        y = self.fwd(self.si(x), self.m.weight)
        return self.so(y) if self.so is not None else y

    def capture(self, x):
        """AdaRound data: random input rows (fp32 inputs) and the fp32 layer output (no bias) on those rows."""
        with torch.no_grad():
            if self.lin:
                r = x.reshape(-1, x.shape[-1])
            else:
                m = self.m
                if m.groups != 1: return
                r = F.unfold(x, m.kernel_size, m.dilation, m.padding, m.stride)[0].t()
            k = min(ROWS_PER_IMG, r.shape[0]); idx = torch.randperm(r.shape[0], device=r.device, generator=GEN(r.device))[:k]
            self.cx.append(r[idx].half())

    def stats(self):
        return [self.si] + ([self.so] if self.so is not None else [])


ROWS_PER_IMG = 512; ROWS_CAP = 16384
_G = {}


def GEN(dev):
    if str(dev) not in _G: _G[str(dev)] = torch.Generator(device=dev); _G[str(dev)].manual_seed(1234)
    return _G[str(dev)]


def adaround_layer(q, iters=1000, lr=1e-2, lam=0.01, bs=1024):
    """AdaRound (Nagel et al. 2020), layer-wise, fp32 inputs, per-output-channel scales identical to the nearest-rounding
    weights. Learns a rectified-sigmoid soft rounding variable per weight minimising ||W_q X - W X||^2 plus the
    annealed regulariser; hard rounding at the end."""
    if not q.cx: return False
    X = torch.cat(q.cx)
    if X.shape[0] > ROWS_CAP: X = X[torch.randperm(X.shape[0], device=X.device, generator=GEN(X.device))[:ROWS_CAP]]
    q.cx = []
    w = q.m.weight.detach().float(); shp = w.shape; W = w.reshape(shp[0], -1); s = q.scale[:, None]
    zeta, gamma = 1.1, -0.1
    wf = W / s; fl = torch.floor(wf); rest = (wf - fl).clamp(1e-4, 1 - 1e-4)
    V = (-torch.log((zeta - gamma) / (rest - gamma) - 1)).clone().requires_grad_(True)
    opt = torch.optim.Adam([V], lr=lr); Xf = X.float()
    n = Xf.shape[0]
    for it in range(iters):
        idx = torch.randint(0, n, (min(bs, n),), device=X.device, generator=GEN(X.device)); x = Xf[idx]
        h = torch.clamp(torch.sigmoid(V) * (zeta - gamma) + gamma, 0, 1)
        Wq = (torch.clamp(fl + h, -127, 127)) * s
        rec = ((x @ Wq.t() - x @ W.t()) ** 2).sum(1).mean()
        t = it / iters
        if t < 0.2: reg = torch.zeros((), device=X.device)
        else:
            beta = 20 + (2 - 20) * (t - 0.2) / 0.8
            reg = (1 - (2 * (h - 0.5)).abs().pow(beta)).sum()
        loss = rec + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        h = (torch.sigmoid(V) * (zeta - gamma) + gamma >= 0.5).float()
        q.wada = (torch.clamp(fl + h, -127, 127) * s).reshape(shp).to(q.wq.dtype)
        q.flips = float((h != (rest >= 0.5).float()).float().mean())
    del Xf, X
    return True


def adaround_all(qmods, run_images):
    """capture fp32 inputs over the calibration images, then optimise each layer."""
    for q in qmods: q.cx = []; q.wada = None
    ST.mode = "fp32"; ST.cap = True; run_images(); ST.cap = False
    fl = []
    for q in qmods:
        if adaround_layer(q): fl.append(q.flips)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return float(np.mean(fl)) if fl else 0.0


def wrap(model, pred, qout=lambda n: False):
    """Replace every Conv2d/Linear whose qualified name satisfies pred by QMod. Returns the list of QMods."""
    out = []
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            full = f"{name}.{cn}" if name else cn
            if isinstance(ch, (nn.Conv2d, nn.Linear)) and pred(full, ch):
                q = QMod(ch, full, qout(full)).to(ch.weight.device)
                setattr(mod, cn, q); out.append(q)
    return out


def all_stats(qmods):
    return [s for q in qmods for s in q.stats()]


def calibrate(qmods, run_images, dev):
    """run_images(): iterate a forward pass over the calibration images (batch 1) in sorted-id order."""
    stats = all_stats(qmods)
    for s in stats: s.reset()
    ST.mode = "pass1"; run_images()
    for s in stats: s.finish_pass1()
    ST.mode = "pass2"; run_images()
    for s in stats: s.finish_pass2(dev)
    ST.mode = "fp32"
    return stats


def clamp0(lo, hi):
    return min(lo, 0.0), max(hi, 0.0)


def percentile(h, gmin, gmax, q):
    cdf = np.concatenate([[0.0], np.cumsum(h)]); cdf /= max(cdf[-1], 1.0)
    edges = np.linspace(gmin, gmax, NB + 1)
    return float(np.interp(q / 100.0, cdf, edges))


def mse_range(h, gmin, gmax):
    c = (np.arange(NB) + 0.5) * (gmax - gmin) / NB + gmin
    S0 = np.concatenate([[0], np.cumsum(h)]); S1 = np.concatenate([[0], np.cumsum(h * c)]); S2 = np.concatenate([[0], np.cumsum(h * c * c)])
    N = S0[-1]
    his = gmax * np.geomspace(0.01, 1.0, 60); los = (gmin * np.geomspace(0.01, 1.0, 60)) if gmin < 0 else np.array([0.0])
    best, br = np.inf, (gmin, gmax)
    for hi in his:
        ih = int(np.clip(np.searchsorted(c, hi), 0, NB))
        for lo in los:
            il = int(np.clip(np.searchsorted(c, lo), 0, NB))
            if il >= ih: continue
            d = max(hi - min(lo, 0.0), 1e-12) / 255.0
            inside = S0[ih] - S0[il]
            up = (S2[NB] - S2[ih]) - 2 * hi * (S1[NB] - S1[ih]) + hi * hi * (S0[NB] - S0[ih])
            dn = S2[il] - 2 * lo * S1[il] + lo * lo * S0[il]
            err = (d * d / 12.0) * inside + up + dn
            if err < best: best, br = err, (lo, hi)
    return br


def kl_range(h16, gmin, gmax):
    """TensorRT-style entropy calibration on a 2048-bin histogram (merged from the 16,384-bin one), 256 levels,
    candidate spans of at least 256 bins (12.5% of the range), 16 x 16 grid of clip fractions."""
    nb = 2048; h = h16.reshape(nb, -1).sum(1); bw = (gmax - gmin) / nb
    best, br = np.inf, (gmin, gmax)
    his = gmax * np.geomspace(0.125, 1.0, 16); los = (gmin * np.geomspace(0.125, 1.0, 16)) if gmin < 0 else np.array([0.0])
    for hi in his:
        for lo in los:
            il = max(int(np.floor((lo - gmin) / bw)), 0); ih = min(int(np.ceil((hi - gmin) / bw)), nb)
            if ih - il < 256: continue
            sub = h[il:ih].copy(); P = sub.copy()
            P[0] += h[:il].sum(); P[-1] += h[ih:].sum()
            if P.sum() <= 0: continue
            Q = np.zeros_like(sub)
            for g in np.array_split(np.arange(len(sub)), 256):
                v = sub[g]; nz = v > 0
                if nz.any(): Q[g[nz]] = v[nz].sum() / nz.sum()
            Qs = Q.sum()
            if Qs <= 0: continue
            Pn = P / P.sum(); Qn = Q / Qs; m = Pn > 0
            kl = np.sum(Pn[m] * np.log(Pn[m] / np.maximum(Qn[m], 1e-12)))
            if kl < best: best, br = kl, (lo, hi)
    return br


def ranges(pmin, pmax, h, gmin, gmax):
    out = {}
    out["minmax"] = (float(pmin.min()), float(pmax.max()))
    out["mer"] = (float(pmin.mean()), float(pmax.mean()))
    em_lo = em_hi = 0.0
    for t, (a, b) in enumerate(zip(pmin, pmax), 1):
        em_lo = 0.9 * em_lo + 0.1 * a; em_hi = 0.9 * em_hi + 0.1 * b
    out["ema"] = (em_lo / (1 - 0.9 ** len(pmin)), em_hi / (1 - 0.9 ** len(pmin)))
    out["p999"] = (percentile(h, gmin, gmax, 0.1), percentile(h, gmin, gmax, 99.9))
    out["p9999"] = (percentile(h, gmin, gmax, 0.01), percentile(h, gmin, gmax, 99.99))
    out["mse"] = mse_range(h, gmin, gmax) if "mse" in ACTIVE else out["minmax"]
    out["kl"] = kl_range(h, gmin, gmax) if "kl" in ACTIVE else out["minmax"]
    return [clamp0(*out[e]) for e in EST]
