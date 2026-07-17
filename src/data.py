"""
Data loading for PTB-XL, plus a synthetic fallback with an identical interface.

Public entry point
------------------
load_dataset(use_synthetic=False, max_records=None, cache=True)
    -> X    : float32 array, shape (N, 12, 1000)   [leads x samples, 10 s @ 100 Hz]
       Y    : int8   array, shape (N, 5)           [multi-hot over SUPERCLASSES]
       meta : pandas.DataFrame with columns [age, sex, strat_fold]

get_splits(meta) -> dict(train=idx, val=idx, test=idx)

The synthetic path produces data with the *same shapes and columns* and with
label-correlated structure that is partly lead-specific, so probes score above
chance and the wearable corruptions actually degrade performance. Use it to
smoke-test your environment in ~1 minute before downloading the real data.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_dataset(use_synthetic: bool = False,
                 max_records: Optional[int] = None,
                 cache: bool = True):
    """Load PTB-XL (or synthetic data). Returns (X, Y, meta)."""
    if use_synthetic:
        return _make_synthetic(n=(max_records or 4000))

    tag = "full" if max_records is None else f"n{max_records}"
    x_path = C.DATA_PROCESSED / f"ptbxl_X_{tag}.npy"
    y_path = C.DATA_PROCESSED / f"ptbxl_Y_{tag}.npy"
    m_path = C.DATA_PROCESSED / f"ptbxl_meta_{tag}.csv"

    if cache and x_path.exists() and y_path.exists() and m_path.exists():
        print(f"Loading cached PTB-XL from {C.DATA_PROCESSED} ...")
        X = np.load(x_path)
        Y = np.load(y_path)
        meta = pd.read_csv(m_path)
        return X, Y, meta

    X, Y, meta = _load_ptbxl_raw(max_records=max_records)

    if cache:
        np.save(x_path, X)
        np.save(y_path, Y)
        meta.to_csv(m_path, index=False)
        print(f"Cached processed arrays to {C.DATA_PROCESSED}")
    return X, Y, meta


def get_splits(meta: pd.DataFrame) -> dict:
    """Standard PTB-XL split using the strat_fold column."""
    fold = meta["strat_fold"].to_numpy()
    train = np.where(np.isin(fold, C.TRAIN_FOLDS))[0]
    val = np.where(np.isin(fold, C.VAL_FOLDS))[0]
    test = np.where(np.isin(fold, C.TEST_FOLDS))[0]
    return {"train": train, "val": val, "test": test}


# --------------------------------------------------------------------------- #
# Real PTB-XL loader
# --------------------------------------------------------------------------- #
def _load_ptbxl_raw(max_records: Optional[int] = None):
    import wfdb
    from tqdm.auto import tqdm

    ptbxl_dir = C.PTBXL_DIR
    db_csv = ptbxl_dir / "ptbxl_database.csv"
    scp_csv = ptbxl_dir / "scp_statements.csv"
    if not db_csv.exists():
        raise FileNotFoundError(
            f"Could not find {db_csv}.\n"
            f"Download PTB-XL 1.0.3 and unzip it into {C.DATA_RAW} so that the "
            f"folder above exists. See README.md for the exact link/command.\n"
            f"(Or pass use_synthetic=True to smoke-test the pipeline.)"
        )

    print("Reading PTB-XL metadata ...")
    df = pd.read_csv(db_csv, index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    # Map SCP codes -> diagnostic superclass using the diagnostic statements.
    agg = pd.read_csv(scp_csv, index_col=0)
    agg = agg[agg["diagnostic"] == 1]

    def to_superclasses(scp_dict):
        out = set()
        for code in scp_dict:
            if code in agg.index:
                out.add(agg.loc[code, "diagnostic_class"])
        return out

    df["superclasses"] = df["scp_codes"].apply(to_superclasses)

    if max_records is not None:
        df = df.iloc[:max_records].copy()

    # Multi-hot labels over the 5 superclasses.
    Y = np.zeros((len(df), len(C.SUPERCLASSES)), dtype=np.int8)
    for i, classes in enumerate(df["superclasses"].to_numpy()):
        for c in classes:
            if c in C.SUPERCLASSES:
                Y[i, C.SUPERCLASSES.index(c)] = 1

    # Load the 100 Hz waveforms (filename_lr points at records100/...).
    print(f"Loading {len(df)} ECG records (100 Hz) via wfdb ...")
    sigs = np.zeros((len(df), C.SIGNAL_LENGTH, C.N_LEADS), dtype=np.float32)
    for i, rel in enumerate(tqdm(df["filename_lr"].to_numpy())):
        sig, _ = wfdb.rdsamp(str(ptbxl_dir / rel))
        # Guard against off-by-one length differences.
        L = min(sig.shape[0], C.SIGNAL_LENGTH)
        sigs[i, :L, :] = sig[:L, :C.N_LEADS]
    X = np.transpose(sigs, (0, 2, 1))  # -> (N, leads, samples)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Demographics for the fairness analysis.
    age = pd.to_numeric(df["age"], errors="coerce")
    age = age.fillna(age.median()).clip(lower=0, upper=95)
    sex = pd.to_numeric(df["sex"], errors="coerce").fillna(0).astype(int)  # 0=male,1=female
    # patient_id lets the bootstrap resample by patient (avoids leaking the same
    # patient across a resample). PTB-XL ships it directly.
    patient_id = pd.to_numeric(df["patient_id"], errors="coerce").fillna(-1).astype(int)
    meta = pd.DataFrame({
        "age": age.to_numpy(),
        "sex": sex.to_numpy(),
        "strat_fold": df["strat_fold"].to_numpy(),
        "patient_id": patient_id.to_numpy(),
    })
    return X, Y, meta


# --------------------------------------------------------------------------- #
# Synthetic fallback (same interface; label- and lead-specific structure)
# --------------------------------------------------------------------------- #
def _make_synthetic(n: int = 4000, seed: int = 0):
    """Generate synthetic 12-lead ECG-like data for smoke-testing.

    Design goals:
      * predictable-from-features labels (probes beat chance),
      * label cues distributed across *specific* leads, so the single-lead
        corruption removes real information (and different encoders degrade
        differently -> rank flips become observable),
      * a built-in subgroup performance gap (older patients are noisier),
        so the fairness analysis has something to surface.
    """
    rng = np.random.default_rng(seed)
    fs = C.SAMPLING_RATE
    L = C.SIGNAL_LENGTH
    t = np.arange(L) / fs  # seconds

    # ---- labels: independent Bernoulli, then guarantee >=1 positive ---------
    prev = np.array([0.45, 0.20, 0.22, 0.18, 0.12])  # NORM, MI, STTC, CD, HYP
    Y = (rng.random((n, 5)) < prev).astype(np.int8)
    none = Y.sum(1) == 0
    Y[none, 0] = 1  # default to NORM

    # ---- demographics -------------------------------------------------------
    age = rng.normal(60, 15, n).clip(18, 95)
    sex = (rng.random(n) < 0.52).astype(int)
    strat_fold = rng.integers(1, 11, n)

    # Lead groups that carry different cues.
    inferior = [1, 2, 5]            # II, III, aVF  -> MI ST-offset
    v_leads = [6, 7, 8, 9, 10, 11]  # V1..V6        -> HYP amplitude

    X = np.zeros((n, C.N_LEADS, L), dtype=np.float32)

    # A simple QRS-like spike train shared by all records (~75 bpm).
    qrs = np.zeros(L)
    for center in np.arange(0.4, t[-1], 0.8):
        idx = int(center * fs)
        if 0 <= idx < L:
            width = 3
            lo, hi = max(0, idx - width), min(L, idx + width)
            qrs[lo:hi] += np.hanning(hi - lo) * 1.2

    for i in range(n):
        noise_scale = 0.05 + 0.05 * (age[i] > C.AGE_SPLIT)  # older -> noisier
        base = qrs.copy()
        # STTC -> mid-frequency oscillation present in Lead I (survives single-lead)
        if Y[i, 2]:
            base_I = 0.25 * np.sin(2 * np.pi * 7.0 * t + rng.uniform(0, 6.28))
        else:
            base_I = np.zeros(L)
        # CD -> widened QRS-like low component, also in Lead I
        cd_component = (0.20 * np.sin(2 * np.pi * 2.5 * t)) if Y[i, 3] else np.zeros(L)

        for lead in range(C.N_LEADS):
            sig = base * rng.uniform(0.8, 1.2)
            sig = sig + rng.normal(0, noise_scale, L)
            if lead == C.LEAD_I_INDEX:
                sig = sig + base_I + cd_component
            if lead in inferior and Y[i, 1]:        # MI ST-offset in inferior leads
                sig = sig + 0.15 * np.sin(2 * np.pi * 0.4 * t) + 0.10
            if lead in v_leads and Y[i, 4]:         # HYP amplitude in V leads
                sig = sig * 1.6
            if Y[i, 0]:                              # NORM -> slightly cleaner
                sig = sig - 0.3 * rng.normal(0, noise_scale, L)
            X[i, lead] = sig

    meta = pd.DataFrame({"age": age, "sex": sex, "strat_fold": strat_fold})
    print(f"Generated SYNTHETIC dataset: X={X.shape}, Y={Y.shape} "
          f"(prevalence per class = {Y.mean(0).round(3).tolist()})")
    return X.astype(np.float32), Y, meta
