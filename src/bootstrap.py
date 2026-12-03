"""Patient-grouped paired bootstrap.  One set of resampled indices per replicate
is shared by every encoder and condition, so differences (encoder A vs B,
condition vs clean) are paired."""
from __future__ import annotations

import numpy as np

from . import config as C


def grouped_indices(patient_id, B=C.BOOTSTRAP_B, seed=C.SEED):
    """List of B index arrays; patients resampled with replacement."""
    rng = np.random.default_rng(seed)
    pid = np.asarray(patient_id)
    order = np.argsort(pid, kind="stable")
    _, starts, sizes = np.unique(pid[order], return_index=True, return_counts=True)
    P = len(starts)
    out = []
    for _ in range(B):
        sp = rng.integers(0, P, P)
        sz, st = sizes[sp], starts[sp]
        within = np.arange(sz.sum()) - np.repeat(np.cumsum(sz) - sz, sz)
        out.append(order[np.repeat(st, sz) + within])
    return out


def ci(samples, point=None):
    v = np.asarray([x for x in samples if np.isfinite(x)])
    if not len(v):
        return (point, np.nan, np.nan)
    lo, hi = np.percentile(v, C.BOOTSTRAP_CI)
    return (point if point is not None else float(v.mean()), float(lo), float(hi))


def boot_stat(fn, idx_list):
    """fn(idx) -> float, evaluated on each replicate."""
    return np.array([fn(ix) for ix in idx_list])
