"""
Chapman-Shaoxing loader (external-validation dataset), mirroring src/data.py.

Source
------
PhysioNet "ecg-arrhythmia" v1.0.0 -- the 12-lead ECG database of Zheng et al.
(2020), distributed as 500 Hz WFDB records in physical units (mV). The release
combines the Chapman-Shaoxing cohort with the later Ningbo cohort; the original
Chapman-Shaoxing records are the first block (record ids JS00001-JS10646). We
isolate that subset by default (see CHAPMAN_ID_MAX) and verify the isolation by
its signature rhythm distribution (Chapman-Shaoxing is markedly sinus-brady
-cardia heavy), logging the counts so the choice is auditable.

Label space
-----------
The four rhythm super-classes of Zheng et al. (2020): SB, SR, AFIB, GSVT, mapped
from the record's Dx SNOMED-CT codes via config.CHAPMAN_SNOMED_TO_CLASS. This is
a *different* label space from PTB-XL's diagnostic superclasses -- exactly the
point: we test whether the robustness protocol's findings replicate on an
independent corpus with different labels. We keep records carrying exactly one of
the four rhythm classes (single-label), represented multi-hot for pipeline
compatibility.

Public API (identical shape-contract to src.data)
-------------------------------------------------
load_chapman(max_records=None, cache=True)
    -> X    : float32 (N, 12, 1000)   [12-lead, 10 s @ 100 Hz, mV]
       Y    : int8    (N, 4)          [multi-hot over CHAPMAN_CLASSES]
       meta : DataFrame [age, sex, patient_id, split]
get_splits(meta) -> dict(train=idx, val=idx, test=idx)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config as C

# Chapman-Shaoxing is the first block of the combined release. JS ids run
# JS00001..JS10646 for Chapman; the remainder (JS10647+) is Ningbo.
CHAPMAN_ID_MAX = 10646


# --------------------------------------------------------------------------- #
# Locate the download
# --------------------------------------------------------------------------- #
def _find_chapman_dir() -> Optional[Path]:
    if not C.DATA_RAW.exists():
        return None
    hits = sorted(C.DATA_RAW.rglob("WFDBRecords"))
    if hits:
        return hits[0].parent
    return None


def _record_number(rec_id: str) -> Optional[int]:
    """'JS01557' -> 1557 (None if it doesn't match the JS scheme)."""
    if not rec_id.startswith("JS"):
        return None
    try:
        return int(rec_id[2:])
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Header parsing
# --------------------------------------------------------------------------- #
def _parse_header(hea_path: Path):
    """Return dict(age, sex, dx_codes) parsed from a WFDB .hea, or None."""
    age, sex, dx = None, None, []
    try:
        for line in hea_path.read_text().splitlines():
            if line.startswith("#Age:"):
                v = line.split(":", 1)[1].strip()
                age = float(v) if v not in ("", "NaN", "Unknown") else None
            elif line.startswith("#Sex:"):
                sex = line.split(":", 1)[1].strip().lower()
            elif line.startswith("#Dx:"):
                dx = [c.strip() for c in line.split(":", 1)[1].split(",") if c.strip()]
    except Exception:
        return None
    return {"age": age, "sex": sex, "dx": dx}


def _rhythm_class(dx_codes) -> Optional[str]:
    """Map Dx SNOMED codes to a single Chapman rhythm super-class.

    Returns the class if exactly one distinct rhythm super-class is present
    among the codes, else None (record dropped -- ambiguous / no rhythm label).
    """
    found = {C.CHAPMAN_SNOMED_TO_CLASS[c] for c in dx_codes
             if c in C.CHAPMAN_SNOMED_TO_CLASS}
    if len(found) == 1:
        return next(iter(found))
    return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_chapman(max_records: Optional[int] = None, cache: bool = True,
                 chapman_only: bool = True):
    tag = "full" if max_records is None else f"n{max_records}"
    tag += "_chapman" if chapman_only else "_all"
    x_path = C.DATA_PROCESSED / f"chapman_X_{tag}.npy"
    y_path = C.DATA_PROCESSED / f"chapman_Y_{tag}.npy"
    m_path = C.DATA_PROCESSED / f"chapman_meta_{tag}.csv"

    if cache and x_path.exists() and y_path.exists() and m_path.exists():
        print(f"Loading cached Chapman from {C.DATA_PROCESSED} ...")
        return np.load(x_path), np.load(y_path), pd.read_csv(m_path)

    X, Y, meta = _load_chapman_raw(max_records=max_records,
                                   chapman_only=chapman_only)
    if cache:
        np.save(x_path, X)
        np.save(y_path, Y)
        meta.to_csv(m_path, index=False)
        print(f"Cached processed Chapman arrays to {C.DATA_PROCESSED}")
    return X, Y, meta


def _load_chapman_raw(max_records: Optional[int] = None,
                      chapman_only: bool = True):
    import wfdb
    from scipy.signal import decimate
    from tqdm.auto import tqdm

    root = _find_chapman_dir()
    if root is None:
        raise FileNotFoundError(
            f"Could not find a 'WFDBRecords' folder under {C.DATA_RAW}.\n"
            f"Download the PhysioNet ecg-arrhythmia v1.0.0 dataset there "
            f"(see RUN_SUMMARY.md / README).")
    wfdb_dir = root / "WFDBRecords"
    print(f"Scanning Chapman headers under {wfdb_dir} ...")

    hea_files = sorted(wfdb_dir.rglob("*.hea"))
    # --- pass 1: parse headers, select eligible records ---------------------
    rows = []
    dropped = {"no_single_rhythm": 0, "not_chapman": 0, "bad_header": 0}
    for hea in hea_files:
        rec_id = hea.stem
        num = _record_number(rec_id)
        if chapman_only and (num is None or num > CHAPMAN_ID_MAX):
            dropped["not_chapman"] += 1
            continue
        info = _parse_header(hea)
        if info is None:
            dropped["bad_header"] += 1
            continue
        cls = _rhythm_class(info["dx"])
        if cls is None:
            dropped["no_single_rhythm"] += 1
            continue
        rows.append({"path": str(hea.with_suffix("")), "rec_id": rec_id,
                     "num": num, "rhythm": cls,
                     "age": info["age"], "sex": info["sex"]})

    df = pd.DataFrame(rows).sort_values("rec_id").reset_index(drop=True)
    if max_records is not None:
        df = df.iloc[:max_records].reset_index(drop=True)
    print(f"Eligible records: {len(df)}  (dropped: {dropped})")
    print("Rhythm distribution:",
          df["rhythm"].value_counts().reindex(C.CHAPMAN_CLASSES).to_dict())

    # --- pass 2: load waveforms, resample 500 -> 100 Hz ---------------------
    n = len(df)
    X = np.zeros((n, C.N_LEADS, C.SIGNAL_LENGTH), dtype=np.float32)
    keep = np.ones(n, dtype=bool)
    print(f"Loading {n} Chapman waveforms (500 Hz -> 100 Hz) via wfdb ...")
    for i, path in enumerate(tqdm(df["path"].to_numpy())):
        try:
            sig, fields = wfdb.rdsamp(path)          # (5000, 12) mV @ 500 Hz
        except Exception:
            keep[i] = False
            continue
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        fs = float(fields.get("fs", 500))
        factor = int(round(fs / C.SAMPLING_RATE))    # 500/100 = 5
        if factor > 1:
            sig = decimate(sig, factor, axis=0)      # -> (~1000, 12)
        # conform to exactly SIGNAL_LENGTH samples
        L = min(sig.shape[0], C.SIGNAL_LENGTH)
        rec = np.zeros((C.SIGNAL_LENGTH, C.N_LEADS), dtype=np.float32)
        rec[:L, :] = sig[:L, :C.N_LEADS]
        X[i] = rec.T                                 # (12, 1000)

    X = X[keep]
    df = df.iloc[keep].reset_index(drop=True)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # --- labels (multi-hot, single active class) ----------------------------
    Y = np.zeros((len(df), len(C.CHAPMAN_CLASSES)), dtype=np.int8)
    for i, cls in enumerate(df["rhythm"].to_numpy()):
        Y[i, C.CHAPMAN_CLASSES.index(cls)] = 1

    # --- demographics + patient-grouped split -------------------------------
    age = pd.to_numeric(df["age"], errors="coerce")
    age = age.fillna(age.median()).clip(lower=0, upper=95)
    sex_map = {"male": 0, "m": 0, "female": 1, "f": 1}
    sex = df["sex"].map(lambda s: sex_map.get(str(s).lower(), 0)).astype(int)
    # Chapman is one ECG per patient -> patient_id == record number.
    patient_id = df["num"].to_numpy()
    split = _assign_split(len(df), patient_id, seed=C.SEED)

    meta = pd.DataFrame({
        "age": age.to_numpy(),
        "sex": sex.to_numpy(),
        "patient_id": patient_id,
        "split": split,
    })
    print(f"Chapman loaded: X={X.shape}, Y={Y.shape} "
          f"(prevalence per class = {Y.mean(0).round(3).tolist()})")
    return X, Y, meta


def _assign_split(n: int, patient_id: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic patient-grouped train/val/test assignment."""
    rng = np.random.default_rng(seed)
    patients = np.unique(patient_id)
    rng.shuffle(patients)
    f = C.CHAPMAN_SPLIT_FRACS
    n_tr = int(f["train"] * len(patients))
    n_va = int(f["val"] * len(patients))
    assign = {}
    for j, p in enumerate(patients):
        assign[p] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
    return np.array([assign[p] for p in patient_id])


def get_splits(meta: pd.DataFrame) -> dict:
    s = meta["split"].to_numpy()
    return {"train": np.where(s == "train")[0],
            "val": np.where(s == "val")[0],
            "test": np.where(s == "test")[0]}
