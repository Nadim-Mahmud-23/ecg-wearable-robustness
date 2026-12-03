"""Metrics: discrimination (AUROC/AUPRC), calibration (ECE, Brier), operating-point
metrics (sensitivity, specificity, PPV, NPV at a threshold fixed on validation
data), subgroup gaps and rank agreement.  AUROC uses a fast rank formulation so
that 1000-replicate bootstraps over many conditions stay cheap."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import rankdata, kendalltau
from sklearn.metrics import average_precision_score


def auroc(y, p):
    y = np.asarray(y).astype(bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_class_auroc(Y, P):
    return np.array([auroc(Y[:, k], P[:, k]) for k in range(Y.shape[1])])


def macro_auroc(Y, P):
    v = per_class_auroc(Y, P)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def macro_auprc(Y, P):
    v = [average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])
         if 0 < Y[:, k].sum() < len(Y)]
    return float(np.mean(v)) if v else np.nan


def ece(y, p, n_bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def macro_ece(Y, P, n_bins=10):
    return float(np.mean([ece(Y[:, k], P[:, k], n_bins) for k in range(Y.shape[1])]))


def macro_brier(Y, P):
    return float(np.mean((np.asarray(P, float) - Y) ** 2))


def reliability_curve(y, p, n_bins=10):
    p = np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = bins == b
        if m.sum() >= 5:
            conf.append(p[m].mean())
            acc.append(np.mean(np.asarray(y)[m]))
            cnt.append(int(m.sum()))
    return np.array(conf), np.array(acc), np.array(cnt)


def operating_point(y, p, thr):
    y = np.asarray(y).astype(bool)
    pr = np.asarray(p) >= thr
    tp, fp = (pr & y).sum(), (pr & ~y).sum()
    fn, tn = (~pr & y).sum(), (~pr & ~y).sum()
    div = lambda a, b: float(a / b) if b > 0 else np.nan
    return {"sens": div(tp, tp + fn), "spec": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def macro_operating_point(Y, P, thr):
    rows = [operating_point(Y[:, k], P[:, k], thr[k]) for k in range(Y.shape[1])]
    return {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (fixed on validation data)."""
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return 0.5
    order = np.argsort(-p)
    ps, ys = np.asarray(p)[order], y[order]
    tpr = np.cumsum(ys) / ys.sum()
    fpr = np.cumsum(~ys) / (~ys).sum()
    j = np.argmax(tpr - fpr)
    return float(ps[j])


def subgroup_gap(Y, P, group, min_n=20):
    """SIGNED macro-AUROC difference AUROC(group == 1) - AUROC(group == 0) for a binary
    attribute (NaN labels excluded).  Signed rather than |max - min|: the absolute gap
    is biased upwards whenever estimates get noisier, which would make any shift look
    like it widens the gap."""
    g = np.asarray(group, dtype=float)
    m1, m0 = g == 1, g == 0
    if m1.sum() < min_n or m0.sum() < min_n:
        return np.nan
    return float(macro_auroc(Y[m1], P[m1]) - macro_auroc(Y[m0], P[m0]))


def rank_agreement(a: dict, b: dict):
    keys = [k for k in a if k in b]
    x = np.array([a[k] for k in keys])
    y = np.array([b[k] for k in keys])
    if len(keys) < 3:
        return {"kendall_tau": np.nan, "inversions": 0, "n": len(keys)}
    inv = sum(np.sign(x[i] - x[j]) != np.sign(y[i] - y[j]) for i, j in combinations(range(len(keys)), 2))
    return {"kendall_tau": float(kendalltau(x, y).statistic), "inversions": int(inv), "n": len(keys)}
