"""
Bootstrap confidence intervals and statistical rank-flip probabilities.

Everything here operates on *cached predictions* (probability matrices already
produced by the frozen encoders + linear probes), so no re-embedding is needed
and a full B=1000 bootstrap runs in seconds-to-minutes.

Two things are produced:

1. Percentile CIs for any metric (AUROC / AUPRC / ECE / subgroup gap), per
   encoder and per condition, via patient-grouped resampling of the test set.

2. Rank-flip probabilities: in each bootstrap replicate we re-rank the encoders
   by AUROC under a given corruption and record (a) which encoder wins and (b)
   pairwise orderings. This turns the headline point-estimate rank inversion
   ("handcrafted overtakes random_conv under baseline_wander") into a quantified
   probability P(handcrafted > random_conv).

Design choice: a single set of resampled indices is drawn per replicate and
*shared across all encoders/conditions* (a paired bootstrap). This is the correct
way to compare encoders -- they are judged on the same resampled patients each
replicate -- and it makes the pairwise rank probabilities meaningful.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import config as C
from . import metrics


# --------------------------------------------------------------------------- #
# Resampling
# --------------------------------------------------------------------------- #
def make_bootstrap_indices(n: int, patient_id: Optional[np.ndarray],
                           B: int, seed: int = C.SEED):
    """Yield B arrays of resampled row indices.

    If patient_id is given, resample *patients* with replacement and take all of
    each sampled patient's rows (grouped bootstrap); otherwise resample rows.

    The grouped path uses a vectorised "ragged gather" so a full B=1000 bootstrap
    over ~2000 patients runs in a second or two rather than minutes (no Python
    -level concatenation of thousands of tiny arrays per replicate).
    """
    rng = np.random.default_rng(seed)
    if patient_id is None:
        for _ in range(B):
            yield rng.integers(0, n, size=n)
        return
    patient_id = np.asarray(patient_id)
    order = np.argsort(patient_id, kind="stable")       # rows grouped by patient
    sorted_pid = patient_id[order]
    _, starts = np.unique(sorted_pid, return_index=True)
    sizes = np.diff(np.append(starts, len(sorted_pid)))  # rows per patient
    P = len(starts)
    for _ in range(B):
        sp = rng.integers(0, P, size=P)                  # sample patient positions
        sz = sizes[sp]
        st = starts[sp]
        total = int(sz.sum())
        within = np.arange(total) - np.repeat(np.cumsum(sz) - sz, sz)
        out_pos = np.repeat(st, sz) + within             # positions into `order`
        yield order[out_pos]


# --------------------------------------------------------------------------- #
# CI helpers
# --------------------------------------------------------------------------- #
def percentile_ci(values, lo_hi=C.BOOTSTRAP_CI):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    lo, hi = np.percentile(v, lo_hi)
    return float(v.mean()), float(lo), float(hi)


def _metric_fns():
    return {
        "auroc": metrics.macro_auroc,
        "auprc": metrics.macro_auprc,
        "ece": metrics.macro_ece,
    }


# --------------------------------------------------------------------------- #
# Core: bootstrap a set of encoder predictions under one condition
# --------------------------------------------------------------------------- #
def bootstrap_condition(Y: np.ndarray, preds_by_encoder: dict,
                        patient_id: Optional[np.ndarray],
                        which=("auroc", "auprc", "ece"),
                        B: int = C.BOOTSTRAP_B, seed: int = C.SEED):
    """Bootstrap CIs for each encoder under a single condition.

    preds_by_encoder: {encoder_name: prob matrix (N, K)}.
    Returns {encoder: {metric: (mean, lo, hi)}} plus the raw per-replicate AUROCs
    (needed for rank-flip analysis) under key '_auroc_samples'.
    """
    fns = _metric_fns()
    encs = list(preds_by_encoder)
    samples = {e: {m: [] for m in which} for e in encs}
    auroc_samples = {e: [] for e in encs}

    for idx in make_bootstrap_indices(len(Y), patient_id, B, seed):
        Yb = Y[idx]
        for e in encs:
            Pb = preds_by_encoder[e][idx]
            for m in which:
                val = fns[m](Yb, Pb)
                samples[e][m].append(val)
                if m == "auroc":
                    auroc_samples[e].append(val)

    out = {e: {m: percentile_ci(samples[e][m]) for m in which} for e in encs}
    out["_auroc_samples"] = auroc_samples
    return out


# --------------------------------------------------------------------------- #
# Rank-flip probabilities from paired AUROC samples
# --------------------------------------------------------------------------- #
def rank_flip_stats(auroc_samples: dict, clean_ranking: list):
    """From per-replicate AUROCs, compute rank-stability probabilities.

    auroc_samples: {encoder: [auroc_b for b in 1..B]}  (paired across encoders).
    clean_ranking: encoder order (best->worst) on clean data, for reference.

    Returns dict with:
      p_top[encoder]                 : P(encoder is the top-ranked under this cond)
      p_pairwise[(a, b)]             : P(a ranks above b)  for all ordered pairs
      p_winner_changes               : P(top encoder != clean top)
      p_ranking_changes              : P(full ranking != clean ranking)
    """
    encs = [e for e in auroc_samples if not e.startswith("_")]
    B = len(next(iter(auroc_samples.values())))
    mat = np.array([auroc_samples[e] for e in encs])       # (E, B)

    top_counts = {e: 0 for e in encs}
    pair_counts = {(a, b): 0 for a in encs for b in encs if a != b}
    winner_changes = 0
    ranking_changes = 0
    clean_top = clean_ranking[0]
    clean_order = [e for e in clean_ranking if e in encs]

    for b in range(B):
        col = mat[:, b]
        order = [encs[i] for i in np.argsort(-col)]        # best -> worst
        top_counts[order[0]] += 1
        if order[0] != clean_top:
            winner_changes += 1
        if order != clean_order:
            ranking_changes += 1
        rank_of = {e: r for r, e in enumerate(order)}
        for a in encs:
            for b2 in encs:
                if a != b2 and rank_of[a] < rank_of[b2]:
                    pair_counts[(a, b2)] += 1

    return {
        "p_top": {e: top_counts[e] / B for e in encs},
        "p_pairwise": {k: v / B for k, v in pair_counts.items()},
        "p_winner_changes": winner_changes / B,
        "p_ranking_changes": ranking_changes / B,
    }


# --------------------------------------------------------------------------- #
# Subgroup-gap bootstrap (fairness axis)
# --------------------------------------------------------------------------- #
def bootstrap_gap(Y: np.ndarray, prob: np.ndarray, group: np.ndarray,
                  patient_id: Optional[np.ndarray],
                  B: int = C.BOOTSTRAP_B, seed: int = C.SEED):
    """Bootstrap CI for a single subgroup AUROC gap (max-min over groups)."""
    gaps = []
    for idx in make_bootstrap_indices(len(Y), patient_id, B, seed):
        g = metrics.subgroup_auroc(Y[idx], prob[idx], group[idx])["gap"]
        gaps.append(g)
    return percentile_ci(gaps)
