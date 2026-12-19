"""End-to-end cascade: detector -> group-conditional conformal gate -> crop verifier -> final detections (P5).

Pure numpy (no torch / ultralytics). Pieces:

* ``Verifier`` protocol: anything with ``name``, ``mac_ms`` (measured per-call latency on the Mac CPU, used
  only by the cost model) and ``score(det_idx) -> raw score per detection`` (higher = more likely correct).
  ``CachedVerifier`` serves precomputed scores (CLIP / SigLIP crops); a feature-route verifier
  (``featverify.py``) only has to expose the same three members to be plugged in.
* ``LvisFast``: LVIS Fixed-AP evaluator (federated labels, 10 IoU thresholds, 101-point recall) that can
  re-match detections for any score vector and bootstrap over images with paired weights.
  Checked against the official ``lvis`` API in ``scripts/llmcv/cascade_validate_eval.py``.
* Calibration (``fit_logreg``, ``build_features``): per-group Platt for detector scores and a regularised
  logistic fusion of detector score and verifier score for escalated detections.
* ``run_fold``: gate (marginal / group / verifier-aware group / hierarchical / score-threshold / fixed group
  rule) fitted on a calibration half of the images, applied to the other half.
* Cost model: ``frame_cost`` (modelled phone ms and energy per frame).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

import numpy as np

from llmcv.conformal import (
    crc_threshold,
    hier_thresholds,
    mondrian_thresholds,
)

IOU_THR = np.linspace(0.5, 0.95, 10)
GROUPS = ("rare", "common", "frequent")
BIG_NEG = -np.inf


# --------------------------------------------------------------------------- verifier interface
class Verifier(Protocol):
    """Pluggable verifier. ``score`` receives indices into the flat detection arrays and returns one raw
    score per index (higher = the detector's predicted class is more likely right)."""

    name: str
    mac_ms: float

    def score(self, det_idx: np.ndarray) -> np.ndarray: ...


@dataclass
class CachedVerifier:
    """Verifier whose scores were computed offline (one value per detection, NaN = not computed)."""

    name: str
    mac_ms: float
    values: np.ndarray

    def score(self, det_idx: np.ndarray) -> np.ndarray:
        return self.values[np.asarray(det_idx)]


# --------------------------------------------------------------------------- LVIS fast evaluator
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


class LvisFast:
    """LVIS bbox evaluator over a fixed image list ``img_ids`` (detections carry the POSITION of their
    image in that list). Fixed-AP style: no per-image detection limit.

    LVIS rules reproduced: a detection of class c in image i is evaluated only if c is a positive
    (has a GT box) or negative category of i; unmatched detections are ignored (not FP) when c is in the
    image's not-exhaustive set; per class AP = mean over IoU 0.5:0.95 of the 101-point interpolated
    precision; classes with no GT in the evaluated images are skipped; AP / APr / APc / APf are means over
    classes with GT."""

    def __init__(self, ann: dict, img_ids: list[int]):
        cats = sorted(ann["categories"], key=lambda c: c["id"])
        self.cid2idx = {c["id"]: i for i, c in enumerate(cats)}
        self.n_cat = len(cats)
        self.freq = np.array([{"r": 0, "c": 1, "f": 2}[c["frequency"]] for c in cats])
        self.names = [c["name"].replace("_", " ") for c in cats]
        self.pos_of = {iid: k for k, iid in enumerate(img_ids)}
        self.n_img = len(img_ids)
        self.gt_boxes: dict[int, np.ndarray] = {}  # key img_pos * C + cat -> boxes xyxy
        elig, notex = set(), set()
        by = {}
        for a in ann["annotations"]:
            p = self.pos_of.get(a["image_id"])
            if p is None:
                continue
            c = self.cid2idx[a["category_id"]]
            x, y, w, h = a["bbox"]
            by.setdefault(p * self.n_cat + c, []).append([x, y, x + w, y + h])
        for k, v in by.items():
            self.gt_boxes[k] = np.array(v, np.float64)
            elig.add(k)
        for im in ann["images"]:
            p = self.pos_of.get(im["id"])
            if p is None:
                continue
            for c in im.get("neg_category_ids", []):
                elig.add(p * self.n_cat + self.cid2idx[c])
            for c in im.get("not_exhaustive_category_ids", []):
                notex.add(p * self.n_cat + self.cid2idx[c])
        self.elig_keys = np.array(sorted(elig), np.int64)
        self.notex = notex
        self.gt_key = np.array(sorted(self.gt_boxes), np.int64)
        self.gt_cnt = np.array([len(self.gt_boxes[k]) for k in self.gt_key])
        self._ready = False

    # ---- detections are registered once (IoU matrices are score independent)
    def set_detections(self, img: np.ndarray, cls: np.ndarray, box: np.ndarray) -> None:
        key = img.astype(np.int64) * self.n_cat + cls.astype(np.int64)
        self.det_key = key
        self.n_det = len(key)
        sel = np.nonzero(np.isin(key, self.elig_keys))[0]
        order = sel[np.argsort(key[sel], kind="stable")]
        ks = key[order]
        cut = np.r_[0, np.nonzero(ks[1:] != ks[:-1])[0] + 1, len(ks)]
        self.groups = []
        for a, b in pairwise(cut):
            idx = order[a:b]
            k = int(ks[a])
            g = self.gt_boxes.get(k)
            iou = box_iou(box[idx].astype(np.float64), g) if g is not None else None
            self.groups.append((k, idx, iou, k in self.notex))
        self.elig_det = sel
        self._ready = True

    def match(self, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """tp[T, n_det], ign[T, n_det] for the given scores (ineligible detections: tp False, ign True)."""
        T = len(IOU_THR)
        tp = np.zeros((T, self.n_det), bool)
        ign = np.ones((T, self.n_det), bool)
        for _k, idx, iou, notex in self.groups:
            order = np.argsort(-score[idx], kind="stable")
            idx_o = idx[order]
            if iou is None:  # negative category: every detection is a false positive (or ignored)
                ign[:, idx_o] = notex
                continue
            io = iou[order]
            ign[:, idx_o] = False
            for t, thr in enumerate(IOU_THR):
                used = np.zeros(io.shape[1], bool)
                th = min(thr, 1 - 1e-10)
                for d in range(len(idx_o)):
                    row = np.where(used, -1.0, io[d])
                    j = int(row.argmax())
                    if row[j] >= th:
                        used[j] = True
                        tp[t, idx_o[d]] = True
                    elif notex:
                        ign[t, idx_o[d]] = True
        return tp, ign

    def labels(self, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(correct, labelled) at IoU 0.5 under the P4 protocol rule."""
        tp, ign = self.match(score)
        return tp[0], ~ign[0]

    def ap(self, score: np.ndarray, weights: np.ndarray | None = None, cats_ap: bool = False):
        """APs for image-weight rows ``weights[B1, n_img]`` (default one row of ones). Returns
        array [B1, 4] = (AP, APr, APc, APf); with ``cats_ap`` also the per-class AP [B1, C]."""
        W = np.ones((1, self.n_img)) if weights is None else weights
        B1 = len(W)
        tp, ign = self.match(score)
        npos = np.zeros((B1, self.n_cat))
        gcat = self.gt_key % self.n_cat
        gimg = self.gt_key // self.n_cat
        for b in range(B1):
            npos[b] = np.bincount(gcat, weights=W[b, gimg] * self.gt_cnt, minlength=self.n_cat)
        sel = self.elig_det
        cat = (self.det_key[sel] % self.n_cat).astype(np.int64)
        o = np.lexsort((-score[sel], cat))  # class-major, score descending (stable)
        sel, cat = sel[o], cat[o]
        cut = np.r_[0, np.nonzero(cat[1:] != cat[:-1])[0] + 1, len(cat)]
        di = (self.det_key[sel] // self.n_cat).astype(np.int64)
        ap_c = np.zeros((B1, self.n_cat))
        seen = np.zeros(self.n_cat, bool)
        for a, b_ in pairwise(cut):
            c = int(cat[a])
            seen[c] = True
            w = W[:, di[a:b_]]  # [B1, n]
            acc = np.zeros(B1)
            for t in range(len(IOU_THR)):
                ok = ~ign[t, sel[a:b_]]
                is_tp = tp[t, sel[a:b_]] & ok
                is_fp = ~tp[t, sel[a:b_]] & ok
                ctp = np.cumsum(w * is_tp, axis=1)
                cfp = np.cumsum(w * is_fp, axis=1)
                rc = ctp / np.maximum(npos[:, c : c + 1], 1e-12)
                pr = ctp / np.maximum(ctp + cfp, 1e-12)
                pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                kk = np.minimum(np.floor(rc * 100 + 1e-9) + 1, 101)
                prev = np.concatenate([np.zeros((B1, 1)), kk[:, :-1]], axis=1)
                acc += ((kk - prev) * pr).sum(1) / 101.0
            ap_c[:, c] = acc / len(IOU_THR)
        have = npos > 0
        # classes with GT but no eligible detection: AP 0 (as in the official evaluator)
        ap_c = np.where(have, ap_c, np.nan)
        out = np.zeros((B1, 4))
        out[:, 0] = np.nanmean(ap_c, axis=1)
        for g in range(3):
            out[:, 1 + g] = np.nanmean(ap_c[:, self.freq == g], axis=1)
        return (out, ap_c) if cats_ap else out


def bootstrap_weights(n_img: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Row 0 = ones (point estimate); rows 1.. = multinomial image-resampling counts (paired across systems)."""
    rng = np.random.default_rng(seed)
    W = np.ones((n_boot + 1, n_img))
    for b in range(1, n_boot + 1):
        W[b] = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
    return W


def ci(a: np.ndarray, col: int = 0) -> tuple[float, float, float]:
    """(point, lo, hi) from a bootstrap array whose row 0 is the point estimate."""
    x = a[:, col] if a.ndim > 1 else a
    if len(x) < 2:
        return float(x[0]), float("nan"), float("nan")
    return float(x[0]), float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))


# --------------------------------------------------------------------------- calibration
def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: np.ndarray | float = 0.0, iters: int = 60) -> np.ndarray:
    """L2-penalised logistic regression by Newton steps (``l2`` per coefficient, 0 = unpenalised)."""
    _, d = X.shape
    lam = np.broadcast_to(np.asarray(l2, float), (d,)).copy()
    w = np.zeros(d)
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(lam) + 1e-8 * np.eye(d)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def det_features(score: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Per-group intercept + per-group slope on logit(detector score): a per-group Platt scaling."""
    ls = logit(score)
    cols = [(grp == g).astype(float) for g in range(3)] + [ls * (grp == g) for g in range(3)]
    return np.stack(cols, axis=1)


def fusion_features(score: np.ndarray, vz: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Intercept per group, shared slopes on logit(score) and the standardised verifier score, plus
    group-specific verifier slopes (rare, common) that are shrunk towards the shared one by L2."""
    ls = logit(score)
    r, c = (grp == 0).astype(float), (grp == 1).astype(float)
    cols = [r, c, (grp == 2).astype(float), ls, vz, vz * r, vz * c]
    return np.stack(cols, axis=1)


FUSION_L2 = np.array([0, 0, 0, 0.1, 0.1, 2.0, 2.0])
DET_L2 = np.array([0, 0, 0, 0.1, 0.1, 0.1])


@dataclass
class Calibrator:
    det_w: np.ndarray
    fus_w: np.ndarray
    v_mu: float
    v_sd: float

    def p_det(self, score, grp):
        return sigmoid(det_features(score, grp) @ self.det_w)

    def to_det_scale(self, p, grp):
        """Detector score with the same calibrated correctness probability ``p`` (inverse of ``p_det``), so
        escalated detections can be ranked against answered ones that keep their raw detector score."""
        a = self.det_w[grp]
        b = np.maximum(self.det_w[3 + grp], 0.2)
        return sigmoid((logit(p) - a) / b)

    def vz(self, v):
        return (v - self.v_mu) / self.v_sd

    def p_fused(self, score, v, grp):
        return sigmoid(fusion_features(score, self.vz(v), grp) @ self.fus_w)


def fit_calibrator(score, v, grp, correct, labelled, pool, l2_inter: float = 2.0) -> Calibrator:
    """Detector Platt on all labelled detections; fusion on labelled POOL detections (verifier scored)."""
    m = labelled
    det_w = fit_logreg(det_features(score[m], grp[m]), correct[m].astype(float), DET_L2)
    mp = labelled & pool & np.isfinite(v)
    mu, sd = float(v[mp].mean()), float(v[mp].std() + 1e-9)
    z = (v[mp] - mu) / sd
    l2 = FUSION_L2.copy()
    l2[5:] = l2_inter
    fus_w = fit_logreg(fusion_features(score[mp], z, grp[mp]), correct[mp].astype(float), l2)
    return Calibrator(det_w, fus_w, mu, sd)


# --------------------------------------------------------------------------- gates
GATES = ("marginal", "group", "group_va", "hier", "score_thr", "fixed_r", "fixed_rc", "all", "none")


def cap_per_image(esc: np.ndarray, img: np.ndarray, score: np.ndarray, cap: int) -> np.ndarray:
    """Keep at most ``cap`` flagged detections per image, preferring the highest detector scores (the most
    plausible candidates benefit most from a second opinion). Models a hard per-frame verifier budget."""
    idx = np.nonzero(esc)[0]
    out = np.zeros(len(esc), bool)
    if len(idx) == 0:
        return out
    o = idx[np.lexsort((-score[idx], img[idx]))]
    im = img[o]
    start = np.r_[0, np.nonzero(im[1:] != im[:-1])[0] + 1]
    rank = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    out[o[rank < cap]] = True
    return out


def gate_escalate(kind: str, D: dict, cal: np.ndarray, test: np.ndarray, calib: Calibrator, alpha: float,
                  v_accept_p: float = 0.5, n_min: int = 30, thr: float = 0.3,
                  cap: int | None = None) -> np.ndarray:
    """Boolean escalate mask over ALL detections (False outside ``test`` and outside the pool).

    cal / test: boolean masks over detections (image-disjoint). Thresholds use the pool + labelled
    detections of ``cal`` only. Doubt u = 1 - detector score; a detection is answered iff u <= tau(group).
    marginal  one pooled CRC threshold (the comparator).
    group     Mondrian CRC per predicted-class frequency group.
    group_va  verifier-aware: wrong detections that the verifier would ACCEPT when escalated count as errors at
              every tau (``floor``), the rest as before (docs/phases/p4-pilot.md).
    hier      per-class CRC when the class has >= n_min calibration images, else group, else pooled.
    score_thr non-conformal baseline: escalate pool detections with score < thr (no groups).
    fixed_r / fixed_rc  non-conformal baselines: escalate every pool detection of rare (and common) classes.
    all / none  verify all pool detections / nothing.
    ``cap`` (optional) limits escalations per image, highest detector score first."""
    pool = D["pool"]
    esc = np.zeros(len(pool), bool)
    cm = cal & pool & D["labelled"]
    img, grp, u = D["img"][cm], D["grp"][cm], 1.0 - D["score"][cm]
    err = ~D["correct"][cm]
    if kind == "all":
        esc = pool & test
    elif kind == "none":
        pass
    elif kind == "score_thr":
        esc = pool & test & (D["score"] < thr)
    elif kind == "fixed_r":
        esc = pool & test & (D["grp"] == 0)
    elif kind == "fixed_rc":
        esc = pool & test & (D["grp"] < 2)
    elif kind == "marginal":
        tau = crc_threshold(img, u, err, alpha)
        esc = pool & test & ((1.0 - D["score"]) > tau)
    elif kind == "group":
        tg = mondrian_thresholds(img, grp, u, err, alpha, 3)
        esc = pool & test & ((1.0 - D["score"]) > tg[D["grp"]])
    elif kind == "group_va":
        acc = calib.p_fused(D["score"][cm], D["v"][cm], grp) >= v_accept_p
        tg = np.full(3, BIG_NEG)
        for g in range(3):
            m = grp == g
            if m.any():
                tg[g] = crc_threshold(img[m], u[m], err[m] & ~acc[m], alpha, floor=err[m] & acc[m])
        esc = pool & test & ((1.0 - D["score"]) > tg[D["grp"]])
    elif kind == "hier":
        cell = D["cls"][cm]
        tau_cell = hier_thresholds(img, cell, grp, u, err, alpha, len(D["freq"]), 3, n_min=n_min)
        esc = pool & test & ((1.0 - D["score"]) > tau_cell[D["cls"]])
    else:
        raise ValueError(kind)
    if cap is not None:
        esc = cap_per_image(esc, D["img"], D["score"], cap)
    return esc


def final_scores(D: dict, esc: np.ndarray, calib: Calibrator, idx: np.ndarray) -> np.ndarray:
    """System score for detections ``idx``: answered detections keep their raw detector score (so a system
    with no escalation is exactly the detector); escalated ones get the verifier-fused calibrated probability
    expressed on the detector-score scale (``to_det_scale``), which keeps scores comparable inside a class
    across folds and between answered and escalated detections."""
    s = D["score"][idx].astype(float).copy()
    e = esc[idx]
    if e.any():
        ie = idx[e]
        s[e] = calib.to_det_scale(calib.p_fused(D["score"][ie], D["v"][ie], D["grp"][ie]), D["grp"][ie])
    return s


def make_folds(n_img: int, seed: int, k: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(n_img) % k


def run_system(D: dict, kind: str, alpha: float, fold_of_img: np.ndarray, calibs: list[Calibrator],
               **kw) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted system: for each fold f the calibrator / thresholds come from the OTHER folds' images.
    Returns (final score over all detections, escalate mask)."""
    fold = fold_of_img[D["img"]]
    score = np.zeros(len(fold))
    esc_all = np.zeros(len(fold), bool)
    for f, calib in enumerate(calibs):
        test = fold == f
        cal = ~test
        esc = gate_escalate(kind, D, cal, test, calib, alpha, **kw)
        idx = np.nonzero(test)[0]
        score[idx] = final_scores(D, esc, calib, idx)
        esc_all |= esc
    return score, esc_all


def fit_fold_calibrators(D: dict, fold_of_img: np.ndarray, **kw) -> list[Calibrator]:
    fold = fold_of_img[D["img"]]
    out = []
    for f in range(int(fold_of_img.max()) + 1):
        m = fold != f
        out.append(fit_calibrator(D["score"][m], D["v"][m], D["grp"][m], D["correct"][m],
                                  D["labelled"][m], D["pool"][m], **kw))
    return out


# --------------------------------------------------------------------------- cost model
PHONE_DET_MS = 479.0  # measured: INT8 (weight-only) YOLO-World S on the TECNO CE7j (phase-1 runbook)


def frame_cost(calls_per_img: float, verifier_mac_ms: float, factor: float, det_ms: float = PHONE_DET_MS,
               power_w: float = 3.0) -> dict:
    """Modelled phone cost per frame: detector (measured) + calls * (Mac CPU ms * ``factor``) (MODELLED; the
    phone verifier latency is not measured). Energy assumes constant ``power_w`` during compute (an assumption,
    not a measurement)."""
    ms = det_ms + calls_per_img * verifier_mac_ms * factor
    return {"ms": ms, "mJ": ms * power_w, "verifier_ms_assumed": verifier_mac_ms * factor}


def summarise_json(obj) -> str:
    return json.dumps(obj, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def concat_shards(files: list, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    parts = [np.load(f) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def pareto(calls: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated (fewer calls, higher gain) points."""
    from llmcv.conformal import pareto_front

    return pareto_front(np.asarray(calls, float), np.asarray(gain, float), maximise=True)
