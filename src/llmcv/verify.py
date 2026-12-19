"""LLMCV verification pilot helpers (docs/phases/llmcv-pilot.md). Pure numpy/stdlib, no model imports.

A verifier turns (image crop, candidate class list) into a score for the detector's predicted class.
Here: metrics (AUROC, precision at a fixed escalation budget), candidate-list construction from the
detector's own overlapping detections, crop geometry, and conversion of option logits into a score.
Model wrappers (CLIP, SigLIP, SmolVLM) live in scripts/llmcv/ so this module stays testable.
"""

from __future__ import annotations

import numpy as np

LETTERS = "ABCDEFGH"


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """AUROC of ``score`` for predicting label==True (rank formula, ties get average rank).
    Returns nan if one class is absent."""
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def precision_at_budget(score: np.ndarray, correct: np.ndarray, answer_frac: float) -> float:
    """Precision of the top ``answer_frac`` of detections by verifier score (the ones the system
    answers alone); the rest are escalated. answer_frac=1 is no escalation. nan if empty."""
    s = np.asarray(score, float)
    c = np.asarray(correct, bool)
    k = round(answer_frac * len(s))
    if k <= 0:
        return float("nan")
    idx = np.argsort(-s, kind="stable")[:k]
    return float(c[idx].mean())


def bootstrap_ci(fn, score, label, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI over detections of fn(score, label)."""
    rng = np.random.default_rng(seed)
    s, y = np.asarray(score), np.asarray(label)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        v = fn(s[i], y[i])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    lt = np.maximum(a[:2], b[:2])
    rb = np.minimum(a[2:], b[2:])
    inter = float(np.clip(rb - lt, 0, None).prod())
    ua = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def candidate_list(box, cls, boxes, classes, scores, k: int = 4, min_iou: float = 0.5):
    """Candidate class list for one detection: its predicted class first, then up to k-1 other
    classes taken from the detector's own detections overlapping it (IoU>=min_iou), best score first.
    Returns a list of class ids (unique)."""
    out = [int(cls)]
    order = np.argsort(-np.asarray(scores), kind="stable")
    for j in order:
        c = int(classes[j])
        if c in out:
            continue
        if iou(np.asarray(box, float), np.asarray(boxes[j], float)) >= min_iou:
            out.append(c)
            if len(out) >= k:
                break
    return out


def shuffle_options(cands: list[int], rng: np.random.Generator) -> tuple[list[int], int]:
    """Random option order (removes position bias); returns (options, index of cands[0])."""
    perm = rng.permutation(len(cands))
    opts = [cands[i] for i in perm]
    return opts, opts.index(cands[0])


def option_prob(logits: np.ndarray, target: int) -> float:
    """Softmax over option logits, probability of option ``target``."""
    z = np.asarray(logits, float)
    z = z - z.max()
    p = np.exp(z)
    return float(p[target] / p.sum())


def crop_box(box, w: int, h: int, context: float = 0.15, min_side: int = 16):
    """Integer crop (x0, y0, x1, y1) around xyxy ``box`` with fractional context padding, clipped to
    the image and at least ``min_side`` px wide/high (if the image allows)."""
    x0, y0, x1, y1 = [float(v) for v in box]
    pw, ph = (x1 - x0) * context, (y1 - y0) * context
    x0, x1, y0, y1 = x0 - pw, x1 + pw, y0 - ph, y1 + ph
    if x1 - x0 < min_side:
        cx = (x0 + x1) / 2
        x0, x1 = cx - min_side / 2, cx + min_side / 2
    if y1 - y0 < min_side:
        cy = (y0 + y1) / 2
        y0, y1 = cy - min_side / 2, cy + min_side / 2
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def fuse_rank(*scores: np.ndarray) -> np.ndarray:
    """Mean of per-score percentile ranks (scale-free fusion, e.g. detector score + verifier)."""
    out = 0.0
    for s in scores:
        s = np.asarray(s, float)
        r = np.argsort(np.argsort(s, kind="stable"), kind="stable") / max(len(s) - 1, 1)
        out = out + r
    return out / len(scores)
