"""Training-free image-level evidence rescoring (absent-class / background gate) for a detector's pool (P8).

Input is a post-NMS pool (flat arrays img, box, score, cls, image positions 0..n_img-1, sorted by image and by score
descending inside an image). Evidence comes only from the detector's own scores. Pure numpy.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def class_evidence(pool: dict, n_img: int, n_cls: int) -> np.ndarray:
    """L[i, c] = logit of the best pool score of class c in image i; classes without a detection get the
    image's minimum pool score (the pool is truncated, so this is an upper bound for them)."""
    img = pool["img"]
    cut = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1, len(img)]
    L = np.full((n_img, n_cls), _logit(np.float64(0.001)), np.float32)
    for a, b in pairwise(cut):
        i = int(img[a])
        s, c = pool["score"][a:b], pool["cls"][a:b]
        L[i] = _logit(np.float64(s.min()))
        # pool is score-descending, so the first occurrence of a class is its max
        u, first = np.unique(c, return_index=True)
        L[i, u] = _logit(s[first].astype(np.float64))
    return L


def class_ranks(L: np.ndarray) -> np.ndarray:
    """1-based rank of every class within each image by evidence (ties broken by class index)."""
    order = np.argsort(-L, axis=1, kind="stable")
    r = np.empty_like(order)
    rows = np.arange(L.shape[0])[:, None]
    r[rows, order] = np.arange(1, L.shape[1] + 1)[None, :]
    return r


def class_bias(L_tune: np.ndarray) -> np.ndarray:
    """Class prior mu_c = mean_i L[i, c] - grand mean (estimated on tune images only)."""
    m = L_tune.mean(0)
    return m - m.mean()


def rescore(pool: dict, L: np.ndarray, rank: np.ndarray, freq: np.ndarray, kind: str, **p) -> np.ndarray:
    """New detection scores (same length as pool) for variant ``kind``; 'base' returns the original."""
    img, c, s = pool["img"], pool["cls"], pool["score"].astype(np.float64)
    if kind == "base":
        return s
    r = rank[img, c]
    if kind == "rank":  # V1
        return s * np.where(r <= p["R"], 1.0, p["lam"])
    if kind == "softmax":  # V2
        z = (L - p["beta"] * p["mu"][None, :]) / p["T"]
        z = z - z.max(1, keepdims=True)
        lq = z - np.log(np.exp(z).sum(1, keepdims=True))  # log softmax over the vocabulary
        return s * np.exp(p["gamma"] * lq[img, c])
    if kind == "boost":  # V3
        m = 1.0 / (1.0 + np.exp(-L[img, c]))
        guard = (freq[c] == 0) & (m >= p["tau"]) & (r <= p.get("R", 20))
        return 1.0 / (1.0 + np.exp(-(_logit(s) + p["b"] * guard)))
    raise ValueError(kind)


def top_budget(pool: dict, score: np.ndarray, budget: int) -> np.ndarray:
    """Indices of the top-``budget`` detections per image by ``score``."""
    o = np.lexsort((-score, pool["img"]))
    img = pool["img"][o]
    cut = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1, len(img)]
    start = np.repeat(cut[:-1], np.diff(cut))
    rank = np.arange(len(o)) - start
    return o[rank < budget]


def bg_fp_rates(pool: dict, score: np.ndarray, n_img: int, n_cat: int, gt_key: np.ndarray,
                vneg_key: np.ndarray, ks=(10, 30)) -> dict:
    """Per-image share of the top-k detections (by ``score``) whose class has no GT in the image (absent) and
    whose (image, class) is a verified negative; arrays [n_img] per k."""
    o = np.lexsort((-score, pool["img"]))
    img = pool["img"][o].astype(np.int64)
    cls = pool["cls"][o].astype(np.int64)
    cut = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1, len(img)]
    rank = np.arange(len(o)) - np.repeat(cut[:-1], np.diff(cut))
    key = img * n_cat + cls
    absent = ~np.isin(key, gt_key)
    vneg = np.isin(key, vneg_key)
    out = {}
    for k in ks:
        m = rank < k
        n = np.bincount(img[m], minlength=n_img).clip(1)
        out[f"absent@{k}"] = np.bincount(img[m], weights=absent[m], minlength=n_img) / n
        out[f"vneg@{k}"] = np.bincount(img[m], weights=vneg[m], minlength=n_img) / n
    return out
