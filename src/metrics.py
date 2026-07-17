"""
Metrics for the three analyses:

  * performance / robustness  -> macro AUROC, macro AUPRC
  * calibration               -> Expected Calibration Error (ECE), macro
  * fairness                  -> subgroup AUROC and the worst-case gap
  * rank stability            -> Kendall tau, Spearman, pairwise inversions

All functions tolerate labels that are single-class in y_true (common when a
test subgroup is small): those labels are skipped and the macro is taken over
the valid ones.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import kendalltau, spearmanr


# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
def macro_auroc(Y_true: np.ndarray, Y_prob: np.ndarray) -> float:
    return _macro(Y_true, Y_prob, roc_auc_score)


def macro_auprc(Y_true: np.ndarray, Y_prob: np.ndarray) -> float:
    return _macro(Y_true, Y_prob, average_precision_score)


def _macro(Y_true, Y_prob, fn) -> float:
    scores = []
    for k in range(Y_true.shape[1]):
        yk = Y_true[:, k].astype(int)
        if yk.min() == yk.max():
            continue  # undefined for a single-class column
        scores.append(fn(yk, Y_prob[:, k]))
    return float(np.mean(scores)) if scores else float("nan")


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                               n_bins: int = 10) -> float:
    """Binary ECE with equal-width bins."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if sel.sum() == 0:
            continue
        conf = y_prob[sel].mean()
        acc = y_true[sel].mean()
        ece += (sel.sum() / n) * abs(acc - conf)
    return float(ece)


def macro_ece(Y_true: np.ndarray, Y_prob: np.ndarray, n_bins: int = 10) -> float:
    eces = [expected_calibration_error(Y_true[:, k], Y_prob[:, k], n_bins)
            for k in range(Y_true.shape[1])]
    return float(np.mean(eces))


# --------------------------------------------------------------------------- #
# Fairness
# --------------------------------------------------------------------------- #
def subgroup_auroc(Y_true: np.ndarray, Y_prob: np.ndarray,
                   group: np.ndarray) -> dict:
    """Macro AUROC within each subgroup, plus the worst-case gap.

    group: 1-D array of integer/string subgroup ids, length N.
    Returns {group_value: auroc, ..., 'gap': max-min}.
    """
    out = {}
    for g in np.unique(group):
        sel = group == g
        if sel.sum() < 20:        # too few samples to estimate reliably
            out[str(g)] = float("nan")
            continue
        out[str(g)] = macro_auroc(Y_true[sel], Y_prob[sel])
    valid = [v for v in out.values() if not np.isnan(v)]
    out["gap"] = float(max(valid) - min(valid)) if len(valid) >= 2 else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Rank stability
# --------------------------------------------------------------------------- #
def ranking_from_scores(score_dict: dict) -> list:
    """Encoder names ordered from best (highest score) to worst."""
    return [k for k, _ in sorted(score_dict.items(),
                                 key=lambda kv: kv[1], reverse=True)]


def rank_agreement(scores_a: dict, scores_b: dict) -> dict:
    """Compare two encoder->score mappings over their shared keys.

    Returns Kendall tau, Spearman rho, and the number of pairwise inversions
    (pairs whose relative order flips between A and B).
    """
    keys = [k for k in scores_a if k in scores_b]
    a = np.array([scores_a[k] for k in keys], dtype=float)
    b = np.array([scores_b[k] for k in keys], dtype=float)
    if len(keys) < 2:
        return {"kendall_tau": float("nan"), "spearman": float("nan"),
                "inversions": 0, "n": len(keys)}
    tau = kendalltau(a, b).statistic
    rho = spearmanr(a, b).statistic
    inversions = sum(1 for i, j in combinations(range(len(keys)), 2)
                     if np.sign(a[i] - a[j]) != np.sign(b[i] - b[j]))
    return {"kendall_tau": float(tau), "spearman": float(rho),
            "inversions": int(inversions), "n": len(keys)}
