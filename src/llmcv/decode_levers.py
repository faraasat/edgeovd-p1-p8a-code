"""Zero-latency decoding / post-processing levers for a detector's raw candidates (P8). Pure numpy.

Pipeline per image: candidates (box, score, class; sorted by score) -> greedy NMS (per-class or class
agnostic, IoU threshold) -> a POOL of up to ``max_pool`` detections in score order -> a budget selector that
keeps ``B`` of them. Selectors change only WHICH detections survive; the score used for AP stays the
detector's own score (a class-level monotone rescaling would not change within-class ranking anyway).

Selectors (``select``): ``plain`` (top-B by score), ``offset`` (top-B by logit(score) + b[group], group =
LVIS frequency r/c/f), ``quota`` (reserve a share of B for the best rare / common detections), ``classcap``
(at most ``m`` per class in a first pass, the rest fills by score).
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

GROUP_NAMES = ("rare", "common", "frequent")


def nms(box: np.ndarray, score: np.ndarray, cls: np.ndarray, iou_thr: float,
        agnostic: bool = False, max_keep: int = 1000) -> np.ndarray:
    """Greedy NMS (suppress when IoU > ``iou_thr``, as torchvision / ultralytics). Returns indices into the
    inputs in descending score order, at most ``max_keep``. Per-class NMS uses a class offset so boxes of
    different classes never overlap."""
    n = len(score)
    if n == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(-score, kind="stable")
    b = box[order].astype(np.float64)
    if not agnostic:
        b = b + (cls[order].astype(np.float64) * 16384.0)[:, None]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive = np.arange(n)
    keep: list[int] = []
    while alive.size and len(keep) < max_keep:
        i = alive[0]
        keep.append(i)
        rest = alive[1:]
        if rest.size == 0:
            break
        lt = np.maximum(b[i, :2], b[rest, :2])
        rb = np.minimum(b[i, 2:], b[rest, 2:])
        wh = np.clip(rb - lt, 0, None)
        inter = wh[:, 0] * wh[:, 1]
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        alive = rest[iou <= iou_thr]
    return order[np.asarray(keep, np.int64)]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def rank_in_class(cls: np.ndarray) -> np.ndarray:
    """0-based rank of each detection within its class, input assumed sorted by score descending."""
    out = np.zeros(len(cls), np.int64)
    seen: dict[int, int] = {}
    for i, c in enumerate(cls.tolist()):
        out[i] = seen.get(c, 0)
        seen[c] = out[i] + 1
    return out


def select(score: np.ndarray, grp: np.ndarray, cls: np.ndarray, budget: int, kind: str = "plain",
           **p) -> np.ndarray:
    """Indices (into one image's pool, which is sorted by score descending) kept under ``budget``.

    kind / params: ``plain``; ``offset`` b=(b_rare, b_common, b_freq); ``quota`` q_r, q_c = fractions of the
    budget reserved for rare / common detections; ``classcap`` m = per-class cap of the first pass."""
    n = len(score)
    if n <= budget:
        return np.arange(n)
    if kind == "plain":
        return np.arange(budget)
    if kind == "offset":
        key = _logit(score) + np.asarray(p["b"], float)[grp]
        return np.sort(np.argsort(-key, kind="stable")[:budget])
    if kind == "quota":
        take = np.zeros(n, bool)
        for g, q in ((0, p.get("q_r", 0.0)), (1, p.get("q_c", 0.0))):
            k = round(q * budget)
            idx = np.nonzero(grp == g)[0][:k]
            take[idx] = True
        left = budget - int(take.sum())
        if left > 0:
            rest = np.nonzero(~take)[0][:left]
            take[rest] = True
        return np.nonzero(take)[0]
    if kind == "classcap":
        over = rank_in_class(cls) >= int(p["m"])
        key = np.lexsort((np.arange(n), over))  # first pass (not over cap) in score order, then the rest
        return np.sort(key[:budget])
    raise ValueError(kind)


def pool_from_candidates(cand: dict, iou: float, agnostic: bool, max_pool: int = 1000) -> dict:
    """Run NMS on every image of ``cand`` (flat arrays img, box, score, cls; img = position, sorted
    by image) and return the pool as flat arrays plus per-image offsets."""
    img = cand["img"]
    cut = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1, len(img)]
    keep, owner = [], []
    for a, b in pairwise(cut):
        k = nms(cand["box"][a:b], cand["score"][a:b], cand["cls"][a:b], iou, agnostic, max_pool)
        keep.append(k + a)
        owner.append(np.full(len(k), img[a]))
    k = np.concatenate(keep)
    return {"img": np.concatenate(owner), "box": cand["box"][k], "score": cand["score"][k],
            "cls": cand["cls"][k]}


def apply_selector(pool: dict, freq: np.ndarray, budget: int, kind: str = "plain",
                   thr: float = 0.0, **p) -> dict:
    """Apply a score threshold then ``select`` per image; returns the surviving detections (flat)."""
    img = pool["img"]
    cut = np.r_[0, np.nonzero(img[1:] != img[:-1])[0] + 1, len(img)]
    sel = []
    for a, b in pairwise(cut):
        s = pool["score"][a:b]
        n_ok = int((s >= thr).sum())  # pool is score-sorted, so these are the first n_ok
        c = pool["cls"][a : a + n_ok]
        k = select(s[:n_ok], freq[c], c, budget, kind, **p)
        sel.append(k + a)
    k = np.concatenate(sel) if sel else np.zeros(0, np.int64)
    return {key: v[k] for key, v in pool.items()}


def restricted_means(ap_c: np.ndarray, freq: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """[B1, 4] (AP, APr, APc, APf) from per-class AP restricted to classes where ``keep`` is True."""
    a = np.where(keep[None, :], ap_c, np.nan)
    out = np.zeros((len(a), 4))
    out[:, 0] = np.nanmean(a, axis=1)
    for g in range(3):
        out[:, 1 + g] = np.nanmean(a[:, freq == g], axis=1)
    return out
