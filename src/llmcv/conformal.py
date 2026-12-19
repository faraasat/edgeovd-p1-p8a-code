"""Group-conditional conformal risk control for answer-vs-escalate gating of detections (P4).

Pure numpy. Protocol: docs/phases/p4-protocol.md section 5. Units are IMAGES: for a group g and
image x with m_g(x) >= 1 labelled detections of group g, the per-image loss is

    L_g(x; tau) = (1 / m_g(x)) * sum_{i in x, G(i)=g} 1[u_i <= tau and err_i]

(fraction of the image's group-g detections that are silent errors: answered, i.e. doubt score
u_i <= tau, yet wrong). L is non-decreasing in tau and in [0, 1]. Conformal risk control (CRC,
Angelopoulos et al. arXiv 2208.02814) picks

    tau_hat = sup{tau : (sum_x L_g(x; tau) + 1) / (n_g + 1) <= alpha_g}

and, under exchangeability of images within the group population, E[L_g(x_new; tau_hat)] <= alpha_g.
tau_hat = -inf (escalate everything) when the set is empty.

All detection arrays are flat and aligned: ``img`` (any hashable image id as int array), ``grp``
(int group id), ``u`` (doubt score, larger = more doubtful), ``err`` (bool, True = wrong).
Only LABELLED detections belong in these arrays (drop unlabelled ones upstream).
"""
from __future__ import annotations

import numpy as np

NEG_INF = -np.inf


def _per_image_weights(img: np.ndarray) -> tuple[np.ndarray, int]:
    """1 / m(image) per detection (m = detections of that image in this array) and #images."""
    uniq, inv, cnt = np.unique(img, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv], len(uniq)


def crc_threshold(img: np.ndarray, u: np.ndarray, err: np.ndarray, alpha: float,
                  floor: np.ndarray | None = None) -> float:
    """CRC threshold for ONE population (all arrays already restricted to it).

    Returns the largest candidate tau (a doubt value present in the data) whose adjusted
    empirical risk (S + 1) / (n + 1) is <= alpha, or -inf if none (including n == 0).
    ``floor`` (optional bool, aligned) marks errors that count at EVERY tau (e.g. wrong detections that a
    non-oracle verifier would accept even when escalated); the loss stays monotone in tau."""
    if len(u) == 0:
        return NEG_INF
    w, n = _per_image_weights(img)
    order = np.argsort(u, kind="stable")
    us = u[order]
    contrib = (w * err.astype(float))[order]
    cum = np.cumsum(contrib)
    base = 0.0 if floor is None else float((w * floor.astype(float)).sum())
    last = np.r_[us[1:] != us[:-1], True]       # evaluate only at the end of each tie block
    risk = (cum[last] + base + 1.0) / (n + 1.0)
    ok = np.nonzero(risk <= alpha)[0]
    if len(ok) == 0:
        return NEG_INF
    return float(us[last][ok[-1]])              # risk is non-decreasing, so the last ok is the sup


def mondrian_thresholds(img: np.ndarray, grp: np.ndarray, u: np.ndarray, err: np.ndarray,
                        alpha, n_groups: int | None = None) -> np.ndarray:
    """One CRC threshold per group. ``alpha`` is a scalar or a per-group sequence.
    Groups with no calibration images get -inf (escalate all)."""
    n_groups = int(grp.max()) + 1 if n_groups is None else n_groups
    alphas = np.broadcast_to(np.asarray(alpha, dtype=float), (n_groups,))
    tau = np.full(n_groups, NEG_INF)
    for g in range(n_groups):
        m = grp == g
        if m.any():
            tau[g] = crc_threshold(img[m], u[m], err[m], alphas[g])
    return tau


def marginal_threshold(img: np.ndarray, u: np.ndarray, err: np.ndarray, alpha: float) -> float:
    """Single pooled threshold (ignores groups): the comparator the group claim must beat."""
    return crc_threshold(img, u, err, alpha)


def evaluate_gate(img: np.ndarray, grp: np.ndarray, u: np.ndarray, err: np.ndarray,
                  tau_det: np.ndarray, n_groups: int, c_dev: float = 0.0, c_esc: float = 0.0,
                  c_err: float = 0.0) -> dict:
    """Gate with per-detection threshold ``tau_det`` (answer iff u <= tau_det) on a test set.

    Per group (key ``groups[g]``) and overall (``all``):
      n_img      images in the group population (>= 1 labelled detection of the group)
      silent_img mean over those images of the per-image silent-error fraction (the guaranteed
                 quantity); coverage = 1 - silent_img
      silent_pool  silent errors / detections (pooled, NOT the guaranteed quantity)
      esc_rate   fraction of detections escalated
      autonomy   fraction of correct detections answered without escalation
      ans_prec   answered-and-correct / answered (descriptive, NaN if nothing answered)
    plus cost per image = c_dev + escalations * c_esc + silent errors * c_err (all images)."""
    ans = u <= tau_det
    silent = ans & err
    out: dict = {"groups": {}}

    def stats(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"n_img": 0, "n_det": 0, "silent_img": float("nan"), "coverage": float("nan"),
                    "silent_pool": float("nan"), "esc_rate": float("nan"), "autonomy": float("nan"),
                    "ans_prec": float("nan")}
        w, n = _per_image_weights(img[mask])
        silent_img = float((w * silent[mask]).sum() / n)
        correct = ~err[mask]
        a = ans[mask]
        return {"n_img": int(n), "n_det": int(mask.sum()), "silent_img": silent_img,
                "coverage": 1.0 - silent_img, "silent_pool": float(silent[mask].mean()),
                "esc_rate": float((~a).mean()),
                "autonomy": float((a & correct).sum() / correct.sum()) if correct.any() else float("nan"),
                "ans_prec": float((a & correct).sum() / a.sum()) if a.any() else float("nan")}

    for g in range(n_groups):
        out["groups"][g] = stats(grp == g)
    out["all"] = stats(np.ones(len(u), dtype=bool))
    n_images = len(np.unique(img))
    out["cost_per_image"] = (c_dev + (c_esc * int((~ans).sum()) + c_err * int(silent.sum())) / max(n_images, 1))
    out["esc_per_image"] = int((~ans).sum()) / max(n_images, 1)
    out["silent_per_image"] = int(silent.sum()) / max(n_images, 1)
    return out


def split_images(img: np.ndarray, rng: np.random.Generator, frac_cal: float = 0.5):
    """Random image-level cal/test split -> boolean det masks (cal, test)."""
    uniq = np.unique(img)
    perm = rng.permutation(uniq)
    k = round(frac_cal * len(uniq))
    cal_ids = perm[:k]
    cal = np.isin(img, cal_ids)
    return cal, ~cal


def split_experiment(img, grp, u, err, alpha: float, n_groups: int, n_splits: int = 200,
                     seed: int = 0, frac_cal: float = 0.5, c_dev=0.0, c_esc=0.0, c_err=0.0) -> dict:
    """Repeat random image splits; compare marginal vs Mondrian-by-group (and optionally more
    schemes via the same pattern). Returns arrays of shape [n_splits, ...] for silent_img,
    esc_rate, autonomy per group plus overall, and tau values and cost."""
    rng = np.random.default_rng(seed)
    methods = ("marginal", "group")
    res = {m: {k: np.full((n_splits, n_groups + 1), np.nan) for k in
               ("silent_img", "esc_rate", "autonomy", "silent_pool")} for m in methods}
    for m in methods:
        res[m]["cost"] = np.full(n_splits, np.nan)
        res[m]["esc_per_image"] = np.full(n_splits, np.nan)
        res[m]["silent_per_image"] = np.full(n_splits, np.nan)
        res[m]["tau"] = np.full((n_splits, n_groups), np.nan)
    for r in range(n_splits):
        cal, te = split_images(img, rng, frac_cal)
        tau_m = marginal_threshold(img[cal], u[cal], err[cal], alpha)
        tau_g = mondrian_thresholds(img[cal], grp[cal], u[cal], err[cal], alpha, n_groups)
        for name, tau_det, tau_rec in (("marginal", np.full(te.sum(), tau_m), np.full(n_groups, tau_m)),
                                       ("group", tau_g[grp[te]], tau_g)):
            ev = evaluate_gate(img[te], grp[te], u[te], err[te], tau_det, n_groups, c_dev, c_esc, c_err)
            for g in range(n_groups):
                for k in ("silent_img", "esc_rate", "autonomy", "silent_pool"):
                    res[name][k][r, g] = ev["groups"][g][k]
            for k in ("silent_img", "esc_rate", "autonomy", "silent_pool"):
                res[name][k][r, n_groups] = ev["all"][k]
            res[name]["cost"][r] = ev["cost_per_image"]
            res[name]["esc_per_image"][r] = ev["esc_per_image"]
            res[name]["silent_per_image"][r] = ev["silent_per_image"]
            res[name]["tau"][r] = tau_rec
    return res


# ---------------------------------------------------------------------------------------------
# Post-hoc additions (2026-10-27, docs/phases/p4-pilot.md "post-hoc" section). Pre-registered
# thresholds are NOT changed by anything below.
# ---------------------------------------------------------------------------------------------
def ltt_threshold(img: np.ndarray, u: np.ndarray, err: np.ndarray, alpha: float, delta: float = 0.1) -> float:
    """High-probability variant (Learn-then-Test, fixed-sequence, Hoeffding p-value).

    Loss per image is in [0, 1] and non-decreasing in tau. Scan candidate tau upward; keep the largest tau
    such that for ALL candidates up to it, mean loss + sqrt(ln(1/delta) / (2 n)) <= alpha. Then
    P(R(tau_hat) <= alpha) >= 1 - delta over the calibration draw (risk R = population mean per-image loss).
    Vacuous (-inf) when n is too small: sqrt(ln(1/delta)/(2n)) >= alpha."""
    if len(u) == 0:
        return NEG_INF
    w, n = _per_image_weights(img)
    slack = float(np.sqrt(np.log(1.0 / delta) / (2.0 * n)))
    order = np.argsort(u, kind="stable")
    us = u[order]
    cum = np.cumsum((w * err.astype(float))[order])
    last = np.r_[us[1:] != us[:-1], True]
    ucb = cum[last] / n + slack
    ok = ucb <= alpha
    if not ok[0]:
        return NEG_INF
    bad = np.nonzero(~ok)[0]                    # monotone, so fixed-sequence stops at the first failure
    k = (bad[0] - 1) if len(bad) else len(ok) - 1
    return float(us[last][k])


def mondrian_thresholds_fn(img, grp, u, err, alpha, n_groups, fn=crc_threshold, **kw) -> np.ndarray:
    """Like mondrian_thresholds but with any single-population rule (crc_threshold or ltt_threshold)."""
    alphas = np.broadcast_to(np.asarray(alpha, dtype=float), (n_groups,))
    tau = np.full(n_groups, NEG_INF)
    for g in range(n_groups):
        m = grp == g
        if m.any():
            tau[g] = fn(img[m], u[m], err[m], alphas[g], **kw)
    return tau


def bin_groups(score: np.ndarray, edges) -> np.ndarray:
    """Alternative Mondrian groups: confidence bins with FIXED edges chosen before looking at data."""
    return np.searchsorted(np.asarray(edges, float), score, side="right")


def resample_images(img: np.ndarray, rng: np.random.Generator):
    """Bootstrap images with replacement. Returns (det_index, new_img_ids); duplicates get fresh ids."""
    uniq, inv = np.unique(img, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cnt = np.bincount(inv, minlength=len(uniq))
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    pick = rng.integers(0, len(uniq), len(uniq))
    c = cnt[pick]
    idx = order[np.repeat(start[pick] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())]
    return idx, np.repeat(np.arange(len(uniq)), c)


def shift_experiment(cal: dict, test: dict, alpha: float, n_groups: int, grp_key: str = "grp",
                     n_boot: int = 300, seed: int = 0, rule: str = "crc", delta: float = 0.1,
                     eval_key: str | None = None, n_eval_groups: int | None = None) -> dict:
    """Calibrate on ``cal`` (dict img, grp, u, err[, grp2...]) and evaluate on ``test`` (distribution shift:
    disjoint pools). Group thresholds from ``cal[grp_key]``; marginal = pooled. Evaluation groups default to the
    calibration groups; ``eval_key`` evaluates on another labelling of the same test detections (e.g. true-class
    frequency, with -1 = none) using the thresholds picked by detection (``test[grp_key]``).
    Row 0 = point estimate (no resampling); rows 1.. = joint bootstrap (cal and test images resampled
    independently, thresholds recomputed), giving CIs that include calibration uncertainty.
    Returns per method arrays silent_img/autonomy/esc_rate [n_boot+1, G+1] (last col = all)."""
    rng = np.random.default_rng(seed)
    G = n_groups if n_eval_groups is None else n_eval_groups
    fn = ltt_threshold if rule == "ltt" else crc_threshold
    kw = {"delta": delta} if rule == "ltt" else {}
    res = {m: {k: np.full((n_boot + 1, G + 1), np.nan) for k in ("silent_img", "autonomy", "esc_rate")}
           for m in ("marginal", "group")}
    for b in range(n_boot + 1):
        if b == 0:
            ci = np.arange(len(cal["u"])); ti = np.arange(len(test["u"]))
            cimg, timg = cal["img"], test["img"]
        else:
            ci, cimg = resample_images(cal["img"], rng)
            ti, timg = resample_images(test["img"], rng)
        cg, cu, ce = cal[grp_key][ci], cal["u"][ci], cal["err"][ci]
        tg, tu, te = test[grp_key][ti], test["u"][ti], test["err"][ti]
        tau_m = fn(cimg, cu, ce, alpha, **kw)
        tau_g = mondrian_thresholds_fn(cimg, cg, cu, ce, alpha, n_groups, fn, **kw)
        eg = tg if eval_key is None else test[eval_key][ti]
        for name, tau_det in (("marginal", np.full(len(tu), tau_m)), ("group", tau_g[tg])):
            ev = evaluate_gate(timg, np.where(eg < 0, G, eg) if eval_key else eg, tu, te, tau_det, G)
            for g in range(G):
                for k in ("silent_img", "autonomy", "esc_rate"):
                    res[name][k][b, g] = ev["groups"][g][k]
            for k in ("silent_img", "autonomy", "esc_rate"):
                res[name][k][b, G] = ev["all"][k]
    return res


def ci95(a: np.ndarray) -> tuple[float, float, float]:
    """(point = row 0, lo, hi) percentile bootstrap interval from rows 1.. ; NaN-safe."""
    return float(a[0]), float(np.nanpercentile(a[1:], 2.5)), float(np.nanpercentile(a[1:], 97.5))


def pareto_front(esc: np.ndarray, y: np.ndarray, maximise: bool = True) -> np.ndarray:
    """Indices of points not dominated when minimising ``esc`` and maximising (or minimising) ``y``."""
    order = np.lexsort((-y if maximise else y, esc))
    best = -np.inf if maximise else np.inf
    keep = []
    for i in order:
        if (maximise and y[i] > best) or (not maximise and y[i] < best):
            keep.append(i); best = y[i]
    return np.array(keep, dtype=int)


def gate_with_verifier(ans: np.ndarray, err: np.ndarray, vscore: np.ndarray | None,
                       v_thresh: float) -> dict:
    """End-to-end outcome per detection: answered -> kept as is; escalated -> kept iff the verifier accepts.
    ``vscore=None`` = oracle verifier (accepts exactly the correct detections). Returns keep mask and counts."""
    accept = (~err) if vscore is None else (vscore >= v_thresh)
    keep = ans | accept
    return {"keep": keep, "tp_kept": int((keep & ~err).sum()), "fp_kept": int((keep & err).sum()),
            "calls": int((~ans).sum())}


def lvis_style_ap(cat: np.ndarray, score: np.ndarray, tp: np.ndarray, labelled: np.ndarray, keep: np.ndarray,
                  n_gt: np.ndarray) -> np.ndarray:
    """Per-class cache-AP (101-point interpolated), LVIS federated style: unlabelled detections ignored; TP =
    matched, FP = labelled and unmatched; denominators n_gt[class] (classes with n_gt == 0 -> NaN).
    Approximation of the official evaluator (top-100 per image, cached image subset)."""
    C = len(n_gt)
    ap = np.full(C, np.nan)
    m = keep & labelled
    cat, score, tp = cat[m], score[m], tp[m]
    order = np.lexsort((-score, cat))
    cat, tp = cat[order], tp[order]
    bounds = np.searchsorted(cat, np.arange(C + 1))
    rg = np.linspace(0, 1, 101)
    for c in range(C):
        if n_gt[c] == 0:
            continue
        t = tp[bounds[c]:bounds[c + 1]].astype(float)
        if len(t) == 0:
            ap[c] = 0.0
            continue
        ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
        rec, prec = ctp / n_gt[c], ctp / (ctp + cfp)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, rg, side="left")
        ap[c] = float(np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0).mean())
    return ap


# ---------------------------------------------------------------------------------------------
# Post-hoc additions (2026-10-27, second pass): dual-view calibration, hierarchical fallback,
# verifier-aware (pipeline) risk. See docs/phases/p4-pilot.md.
# "pred view" = group of the PREDICTED class (what a query-side user sees; precision-type risk).
# "true view" = group of the TRUE class of the object (recall-type risk; needs true-class labels at
# calibration time only, never at test time). tgrp < 0 marks detections with no ground-truth object.
# ---------------------------------------------------------------------------------------------
def oracle_true_thresholds(img, grp, tgrp, u, err, alpha, n_groups):
    """Comparator that is NOT deployable: thresholds per TRUE group (detections with no GT object keep their
    predicted group). Returns (tau_true[n_groups], tau_pred_fallback[n_groups]) so the oracle gate can be applied
    to test detections whose true group is known."""
    g = np.where(tgrp >= 0, tgrp, grp)
    return mondrian_thresholds(img, g, u, err, alpha, n_groups)


def hier_thresholds(img, cell, parent, u, err, alpha, n_cells, n_parents, n_min=30):
    """HG-CRC-style hierarchy (our re-implementation of the recipe, not the authors' code): a CRC threshold per
    fine cell, falling back to the parent group's CRC threshold when the cell has fewer than ``n_min`` calibration
    images, and to the pooled threshold when the parent does too. Returns tau per cell (parent[cell] must be
    consistent: ``cell`` ids map to one parent each; pass the per-detection parent array)."""
    tau_pool = crc_threshold(img, u, err, alpha)
    tau_par = np.full(n_parents, tau_pool)
    for p in range(n_parents):
        m = parent == p
        if m.any() and len(np.unique(img[m])) >= n_min:
            tau_par[p] = crc_threshold(img[m], u[m], err[m], alpha)
    cell_parent = np.full(n_cells, -1)
    tau = np.zeros(n_cells)
    for c in range(n_cells):
        m = cell == c
        if m.any():
            cell_parent[c] = int(parent[m][0])
        tau[c] = tau_par[cell_parent[c]] if cell_parent[c] >= 0 else tau_pool
        if m.any() and len(np.unique(img[m])) >= n_min:
            tau[c] = crc_threshold(img[m], u[m], err[m], alpha)
    return tau


def dual_view_thresholds(img, grp, tgrp, u, err, alpha, n_groups):
    """Dual-view gate: the gate sees only the predicted group, but must keep BOTH views at their target. Per
    predicted group g: tau_g^pred (Mondrian CRC); per true group k: tau_k^true (CRC on detections whose true class
    is in k, one global threshold). Gate threshold tau_g = min(tau_g^pred, min_k tau_k^true). Because every loss
    is non-decreasing in tau, a smaller threshold only lowers each risk, so every view's CRC bound still holds
    for the group it was calibrated on (the bound for a group is a function of the same exchangeable images)."""
    tp = mondrian_thresholds(img, grp, u, err, alpha, n_groups)
    tt = np.full(n_groups, NEG_INF)
    for k in range(n_groups):
        m = tgrp == k
        if m.any():
            tt[k] = crc_threshold(img[m], u[m], err[m], alpha)
    return np.minimum(tp, tt.min())
