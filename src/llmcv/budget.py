"""Budgeted verification (P5): choose which detections to verify under a hard cap of B calls per image.

Pure numpy; builds on ``llmcv.cascade`` (evaluator, calibrator, gates, cross-fit folds). Pre-registration:
``docs/phases/p5-budget.md``. A policy produces a priority per pool detection; the top B per image (among
test-half, pool, eligible detections) are verified and receive the fused score; the rest keep the detector score.
"""

from __future__ import annotations

import numpy as np

from llmcv.cascade import Calibrator, final_scores, gate_escalate, logit

IMG_COUNT_EDGES = (3, 10, 30, 100, 300)  # LVIS `image_count` bins: <=3, <=10, <=30, <=100, <=300, >300
POLICIES = ("random", "top_score", "rare_first", "rare_only", "group_gate", "vov", "vov_unw", "oracle")
VOV_LAMBDA = 10.0


# --------------------------------------------------------------------------- selection
def rank_in_image(img: np.ndarray, score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """0-based rank (highest score = 0) of each masked detection inside its image among masked ones;
    unmasked entries get a large rank."""
    out = np.full(len(img), 10**9, np.int64)
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return out
    o = idx[np.lexsort((-score[idx], img[idx]))]
    im = img[o]
    start = np.r_[0, np.nonzero(im[1:] != im[:-1])[0] + 1]
    out[o] = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    return out


def topk_per_image(priority: np.ndarray, eligible: np.ndarray, img: np.ndarray, budget: int) -> np.ndarray:
    """Boolean mask: for each image the ``budget`` eligible detections with the highest priority
    (ties broken by index, deterministic). Never exceeds ``budget`` per image."""
    r = rank_in_image(img, priority, eligible)
    return eligible & (r < budget)


# --------------------------------------------------------------------------- value-of-verification model
def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = VOV_LAMBDA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge with standardised columns and an unpenalised intercept. Returns (mu, sd, w) with w[0] = intercept."""
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    P = lam * np.eye(Z.shape[1])
    P[0, 0] = 0.0
    w = np.linalg.solve(Z.T @ Z + P, Z.T @ y)
    return mu, sd, w


def ridge_predict(model: tuple[np.ndarray, np.ndarray, np.ndarray], X: np.ndarray) -> np.ndarray:
    mu, sd, w = model
    return np.c_[np.ones(len(X)), (X - mu) / sd] @ w


def vov_features(score: np.ndarray, grp: np.ndarray, rank: np.ndarray, area: np.ndarray,
                 cnt_bin: np.ndarray) -> np.ndarray:
    """Features known before verification: detector score, group, class-frequency bin, within-image rank, box size."""
    ls = logit(score)
    lr = np.log1p(np.minimum(rank, 1000))
    la = np.log(np.maximum(area, 1e-6))
    cols = [ls, score, lr, la]
    cols += [(grp == g).astype(float) for g in range(3)]
    cols += [(cnt_bin == b).astype(float) for b in range(len(IMG_COUNT_EDGES) + 1)]
    cols += [(rank == k).astype(float) for k in range(5)] + [(rank >= 5).astype(float) * (rank < 20)]
    for g in range(3):
        m = (grp == g).astype(float)
        cols += [ls * m, lr * m, la * m]
    return np.stack(cols, axis=1)


def count_bin(image_count: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(IMG_COUNT_EDGES), image_count, side="left")


def brier_gain(y: np.ndarray, p_det: np.ndarray, p_fused: np.ndarray) -> np.ndarray:
    """Realised Brier improvement from verifying: (y-p_det)^2 - (y-p_fused)^2 (positive = verification helped)."""
    return (y - p_det) ** 2 - (y - p_fused) ** 2


def class_weight(cls: np.ndarray, n_gt_cal: np.ndarray) -> np.ndarray:
    """AP-aware weight 1/sqrt(max(#GT boxes of the class in the calibration images, 1))."""
    return 1.0 / np.sqrt(np.maximum(n_gt_cal[cls], 1))


def gt_counts_by_class(gt_key: np.ndarray, gt_cnt: np.ndarray, n_cat: int, img_mask: np.ndarray | None = None
                       ) -> np.ndarray:
    """#GT boxes per class, optionally restricted to images with ``img_mask[img_pos]``."""
    cat = gt_key % n_cat
    im = gt_key // n_cat
    w = gt_cnt.astype(float) if img_mask is None else gt_cnt * img_mask[im]
    return np.bincount(cat, weights=w, minlength=n_cat)


# --------------------------------------------------------------------------- policies
def fit_vov(D: dict, cal: np.ndarray, calib: Calibrator, ngt_cal: np.ndarray, weighted: bool = True):
    """Fit the value-of-verification ridge on labelled pool detections of the calibration images only."""
    m = cal & D["pool"] & D["labelled"]
    p_det = calib.p_det(D["score"][m], D["grp"][m])
    p_fus = calib.p_fused(D["score"][m], D["v"][m], D["grp"][m])
    g = brier_gain(D["correct"][m].astype(float), p_det, p_fus)
    if weighted:
        g = g * class_weight(D["cls"][m], ngt_cal)
    X = vov_features(D["score"][m], D["grp"][m], D["rank"][m], D["area"][m], D["cnt_bin"][D["cls"][m]])
    return ridge_fit(X, g)


def priorities(D: dict, policy: str, cal: np.ndarray, test: np.ndarray, calib: Calibrator, ngt_cal: np.ndarray,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(priority, eligible) over all detections; eligible = pool & test (& predicted gain > 0 for vov)."""
    n = len(D["score"])
    elig = D["pool"] & test
    s, g = D["score"], D["grp"]
    if policy == "random":
        pri = np.random.default_rng(seed).random(n)
    elif policy == "top_score":
        pri = s.copy()
    elif policy == "rare_first":
        pri = s + 2.0 * (g == 0) + 1.0 * (g == 1)
    elif policy == "rare_only":
        pri, elig = s.copy(), elig & (g == 0)
    elif policy == "group_gate":
        elig = gate_escalate("group", D, cal, test, calib, 0.2)
        pri = s.copy()
    elif policy in ("vov", "vov_unw"):
        model = fit_vov(D, cal, calib, ngt_cal, weighted=(policy == "vov"))
        idx = np.nonzero(elig)[0]
        pri = np.full(n, -np.inf)
        pred = ridge_predict(model, vov_features(s[idx], g[idx], D["rank"][idx], D["area"][idx],
                                                 D["cnt_bin"][D["cls"][idx]]))
        pri[idx] = pred
        elig = elig & (pri > 0)
    elif policy == "oracle":
        idx = np.nonzero(elig & D["labelled"])[0]
        pri = np.full(n, -np.inf)
        gain = brier_gain(D["correct"][idx].astype(float), calib.p_det(s[idx], g[idx]),
                          calib.p_fused(s[idx], D["v"][idx], g[idx])) * class_weight(D["cls"][idx], ngt_cal)
        pri[idx] = gain
        elig = elig & (pri > 0)
    else:
        raise ValueError(policy)
    return pri, elig


def run_budget(D: dict, policy: str, budgets: list[int], folds: np.ndarray, calibs: list[Calibrator],
               n_cat: int, gt_key: np.ndarray, gt_cnt: np.ndarray, seed: int = 0
               ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Cross-fitted policy for several budgets. Returns {B: (final score over all detections, escalate mask)}.
    Fold f is tested with the calibrator / VoV model fitted on the other fold only."""
    fold = folds[D["img"]]
    out = {b: (np.zeros(len(fold)), np.zeros(len(fold), bool)) for b in budgets}
    for f, calib in enumerate(calibs):
        test = fold == f
        cal = ~test
        ngt_cal = gt_counts_by_class(gt_key, gt_cnt, n_cat, folds != f)
        pri, elig = priorities(D, policy, cal, test, calib, ngt_cal, seed=seed + f)
        idx = np.nonzero(test)[0]
        for b in budgets:
            esc = topk_per_image(pri, elig, D["img"], b)
            out[b][0][idx] = final_scores(D, esc, calib, idx)
            out[b][1][:] |= esc
    return out


# --------------------------------------------------------------------------- summaries
def subset_mean(ap_c: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over classes in ``mask`` of per-class AP ``ap_c[B1, C]`` (NaN = class without GT, skipped)."""
    return np.nanmean(ap_c[:, mask], axis=1)


def percentile_ci(x: np.ndarray) -> tuple[float, float, float]:
    """(point = row 0, 2.5%, 97.5%) from bootstrap rows 1.. (NaN CI if only the point row)."""
    if len(x) < 2:
        return float(x[0]), float("nan"), float("nan")
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def class_attribution(ap0: np.ndarray, ap1: np.ndarray, ngt: np.ndarray, rare: np.ndarray, names: list[str],
                      small_gt: int = 2) -> dict:
    """Per-rare-class change (point estimates, rows 0 of per-class AP): counts, top-5 share, share from classes
    with <= ``small_gt`` GT boxes. ``rare`` = indices of rare classes with GT."""
    d = 100 * (ap1[rare] - ap0[rare])
    tot = float(d.sum())
    order = np.argsort(-d)
    small = ngt[rare] <= small_gt
    return {
        "n_rare_with_gt": len(rare), "improved": int((d > 1e-9).sum()), "worsened": int((d < -1e-9).sum()),
        "unchanged": int((np.abs(d) <= 1e-9).sum()), "sum_delta": tot, "n_small_gt": int(small.sum()),
        "sum_delta_small_gt": float(d[small].sum()), "sum_delta_large_gt": float(d[~small].sum()),
        "share_small_gt": float(d[small].sum() / tot) if abs(tot) > 1e-12 else None,
        "top5_share": float(d[order[:5]].sum() / tot) if tot > 1e-12 else None,
        "top5": [{"class": names[rare[i]], "n_gt": int(ngt[rare[i]]), "delta": float(d[i])} for i in order[:5]],
    }
