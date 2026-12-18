"""Multi-label metrics for Model A, plus a plate-level bootstrap for uncertainty."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def ap_per_class(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Average precision per class; NaN for classes with no positive in Y (AP undefined)."""
    out = np.full(Y.shape[1], np.nan)
    has_pos = Y.sum(0) > 0
    out[has_pos] = average_precision_score(Y[:, has_pos], P[:, has_pos], average=None)
    return out


def map_macro(Y: np.ndarray, P: np.ndarray) -> float:
    return float(np.nanmean(ap_per_class(Y, P)))


def f1_scores(Y: np.ndarray, P: np.ndarray, thr: float) -> dict[str, float]:
    pred = P >= thr
    tp, fp, fn = (pred & (Y == 1)).sum(0), (pred & (Y == 0)).sum(0), (~pred & (Y == 1)).sum(0)
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    has_pos = Y.sum(0) > 0
    per_class = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"f1_micro": float(micro), "f1_macro": float(per_class[has_pos].mean())}


def best_global_threshold(Y: np.ndarray, P: np.ndarray) -> tuple[float, float]:
    """The single threshold (shared by all classes) that maximises micro-F1."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_scores(Y, P, t)["f1_micro"] for t in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), float(scores[k])


def per_class_thresholds(Y: np.ndarray, P: np.ndarray, min_pos: int = 3) -> np.ndarray:
    """F1-max threshold per class; classes with < min_pos positives keep the best global one."""
    g_thr, _ = best_global_threshold(Y, P)
    thr = np.full(Y.shape[1], g_thr)
    grid = np.linspace(0.05, 0.95, 91)
    for c in range(Y.shape[1]):
        if Y[:, c].sum() >= min_pos:
            f1 = [f1_scores(Y[:, [c]], P[:, [c]], t)["f1_micro"] for t in grid]
            thr[c] = grid[int(np.argmax(f1))]
    return thr


def bootstrap_by_group(groups: np.ndarray, stat, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Resample whole groups (plates) with replacement and recompute `stat(index_array)`.

    Scans of one plate are near-copies, so resampling dishes independently would
    understate the uncertainty; resampling plates keeps them together.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        out[b] = stat(np.concatenate([members[g] for g in pick]))
    return out
