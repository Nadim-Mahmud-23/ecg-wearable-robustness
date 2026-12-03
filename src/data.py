"""
Dataset loaders (v2): PTB-XL (500 Hz), Chapman-Shaoxing (500 Hz) and the
PhysioNet/CinC 2017 AliveCor single-lead recordings, all conformed to the
canonical 10 s / 500 Hz / mV representation and cached as float16 .npy.

Every loader returns (X, Y, meta):
    X    float16/float32 (N, C, 5000)   C = 12 (PTB-XL, Chapman) or 1 (CinC 2017)
    Y    int8 (N, K) multi-hot
    meta DataFrame with at least [age, sex, patient_id, split]; missing age/sex
         are kept as NaN (never imputed) so they can be excluded from the
         subgroup analysis.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _cache_paths(tag):
    return (C.DATA_PROCESSED / f"{tag}_X.npy", C.DATA_PROCESSED / f"{tag}_Y.npy",
            C.DATA_PROCESSED / f"{tag}_meta.csv")


def _load_cache(tag, mmap=True):
    xp, yp, mp = _cache_paths(tag)
    if xp.exists() and yp.exists() and mp.exists():
        return (np.load(xp, mmap_mode="r" if mmap else None), np.load(yp),
                pd.read_csv(mp))
    return None


def _save_cache(tag, X, Y, meta):
    xp, yp, mp = _cache_paths(tag)
    np.save(xp, X.astype(np.float16))
    np.save(yp, Y)
    meta.to_csv(mp, index=False)


def _conform(sig, n_leads):
    """(L, leads) -> (leads, SIGNAL_LENGTH), right-pad/truncate, NaN -> 0."""
    sig = np.nan_to_num(np.asarray(sig, dtype=np.float32))
    out = np.zeros((n_leads, C.SIGNAL_LENGTH), dtype=np.float32)
    L = min(sig.shape[0], C.SIGNAL_LENGTH)
    out[:, :L] = sig[:L, :n_leads].T
    return out


def _read_12lead(path):
    import wfdb
    sig, fields = wfdb.rdsamp(path)
    assert int(fields["fs"]) == C.FS, (path, fields["fs"])
    return _conform(sig, 12)


def _read_chapman(path):
    """Chapman .mat + .hea reader (some headers carry malformed dates that the
    wfdb header parser rejects, so the gain/baseline are parsed directly)."""
    from scipy.io import loadmat
    lines = Path(path + ".hea").read_text().splitlines()
    n_sig, fs = int(lines[0].split()[1]), int(lines[0].split()[2])
    assert fs == C.FS and n_sig == 12, (path, fs, n_sig)
    gains, bases = [], []
    for ln in lines[1:1 + n_sig]:
        tok = ln.split()
        g = tok[2].split("/")[0]
        gains.append(float(g.split("(")[0]))
        bases.append(float(g.split("(")[1].rstrip(")")) if "(" in g else float(tok[4]))
    raw = loadmat(path + ".mat")["val"].astype(np.float32)          # (12, L)
    sig = (raw - np.array(bases)[:, None]) / np.array(gains)[:, None]
    return _conform(sig.T, 12)


def _parallel_read(fn, paths, workers=8):
    from tqdm.auto import tqdm
    out = np.zeros((len(paths), 12, C.SIGNAL_LENGTH), dtype=np.float16)
    with ProcessPoolExecutor(workers) as ex:
        for i, x in enumerate(tqdm(ex.map(fn, paths, chunksize=64), total=len(paths))):
            out[i] = x
    return out


def get_splits(meta: pd.DataFrame) -> dict:
    s = meta["split"].to_numpy()
    return {k: np.where(s == k)[0] for k in ("train", "val", "test")}


# --------------------------------------------------------------------------- #
# PTB-XL
# --------------------------------------------------------------------------- #
def load_ptbxl(cache=True):
    tag = "ptbxl500"
    if cache and (c := _load_cache(tag)) is not None:
        return c
    d = C.PTBXL_DIR
    df = pd.read_csv(d / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    agg = pd.read_csv(d / "scp_statements.csv", index_col=0)
    agg = agg[agg["diagnostic"] == 1]
    df["sup"] = df["scp_codes"].apply(
        lambda s: {agg.loc[c, "diagnostic_class"] for c in s if c in agg.index})
    n_all = len(df)
    # Benchmark convention (Strodthoff et al. 2021): drop records without any
    # diagnostic superclass.
    df = df[df["sup"].apply(len) > 0].copy()
    print(f"PTB-XL: {n_all} records, {n_all - len(df)} without a diagnostic "
          f"superclass dropped -> {len(df)}")
    Y = np.zeros((len(df), len(C.SUPERCLASSES)), dtype=np.int8)
    for i, s in enumerate(df["sup"]):
        for c in s:
            Y[i, C.SUPERCLASSES.index(c)] = 1
    paths = [str(d / p) for p in df["filename_hr"]]
    X = _parallel_read(_read_12lead, paths)
    age = pd.to_numeric(df["age"], errors="coerce")
    age = age.where(age < 300)            # 300 = de-identified >89 y in PTB-XL
    sex = pd.to_numeric(df["sex"], errors="coerce")      # 0 male, 1 female
    fold = df["strat_fold"].to_numpy()
    split = np.where(np.isin(fold, C.TRAIN_FOLDS), "train",
                     np.where(np.isin(fold, C.VAL_FOLDS), "val", "test"))
    meta = pd.DataFrame({"ecg_id": df.index.to_numpy(), "age": age.to_numpy(),
                         "sex": sex.to_numpy(), "patient_id": df["patient_id"].astype(int).to_numpy(),
                         "split": split})
    if cache:
        _save_cache(tag, X, Y, meta)
    return _load_cache(tag) if cache else (X, Y, meta)


# --------------------------------------------------------------------------- #
# Chapman-Shaoxing (PhysioNet ecg-arrhythmia 1.0.0, records JS00001-JS10646)
# --------------------------------------------------------------------------- #
def _parse_header(hea: Path):
    age = sex = None
    dx = []
    for line in hea.read_text().splitlines():
        if line.startswith("#Age:"):
            v = line.split(":", 1)[1].strip()
            try:
                age = float(v)
            except ValueError:
                age = None
        elif line.startswith("#Sex:"):
            sex = line.split(":", 1)[1].strip().lower()
        elif line.startswith("#Dx:"):
            dx = [c.strip() for c in line.split(":", 1)[1].split(",") if c.strip()]
    return age, sex, dx


def load_chapman(cache=True):
    tag = "chapman500"
    if cache and (c := _load_cache(tag)) is not None:
        return c
    root = C.CHAPMAN_DIR / "WFDBRecords"
    rows, dropped = [], {"not_chapman": 0, "no_single_rhythm": 0, "unreadable": 0}
    for hea in sorted(root.rglob("JS*.hea")):
        num = int(hea.stem[2:])
        if num > C.CHAPMAN_ID_MAX:
            dropped["not_chapman"] += 1
            continue
        try:
            if len(hea.read_text().splitlines()[0].split()) not in (4, 6):   # corrupt record line
                raise ValueError("malformed record line")
            age, sex, dx = _parse_header(hea)
        except Exception:
            dropped["unreadable"] += 1
            continue
        found = {C.CHAPMAN_SNOMED_TO_CLASS[c] for c in dx if c in C.CHAPMAN_SNOMED_TO_CLASS}
        if len(found) != 1:
            dropped["no_single_rhythm"] += 1
            continue
        rows.append(dict(path=str(hea.with_suffix("")), num=num, rhythm=found.pop(),
                         age=age, sex=sex))
    df = pd.DataFrame(rows).sort_values("num").reset_index(drop=True)
    print(f"Chapman: {len(df)} eligible; dropped {dropped}")
    print("Rhythm counts:", df["rhythm"].value_counts().reindex(C.CHAPMAN_CLASSES).to_dict())
    X = _parallel_read(_read_chapman, df["path"].tolist())
    Y = np.zeros((len(df), len(C.CHAPMAN_CLASSES)), dtype=np.int8)
    for i, r in enumerate(df["rhythm"]):
        Y[i, C.CHAPMAN_CLASSES.index(r)] = 1
    sex = df["sex"].map({"male": 0, "m": 0, "female": 1, "f": 1})   # unknown -> NaN
    # one ECG per patient -> patient_id = record number; patient-grouped split
    rng = np.random.default_rng(C.SEED)
    pats = df["num"].to_numpy().copy()
    rng.shuffle(pats)
    n_tr = int(C.CHAPMAN_SPLIT_FRACS["train"] * len(pats))
    n_va = int(C.CHAPMAN_SPLIT_FRACS["val"] * len(pats))
    assign = {p: ("train" if j < n_tr else "val" if j < n_tr + n_va else "test")
              for j, p in enumerate(pats)}
    meta = pd.DataFrame({"rec_id": df["num"].to_numpy(), "age": df["age"].to_numpy(),
                         "sex": sex.to_numpy(), "patient_id": df["num"].to_numpy(),
                         "split": df["num"].map(assign).to_numpy()})
    if cache:
        _save_cache(tag, X, Y, meta)
    return _load_cache(tag) if cache else (X, Y, meta)


# --------------------------------------------------------------------------- #
# PhysioNet/CinC Challenge 2017 (AliveCor, single lead, 300 Hz)
# --------------------------------------------------------------------------- #
def _read_cinc(path):
    import wfdb
    from scipy.signal import resample_poly
    sig, fields = wfdb.rdsamp(path)
    x = np.nan_to_num(sig[:, 0].astype(np.float64))
    x = resample_poly(x, 5, 3)                       # 300 -> 500 Hz
    L = C.SIGNAL_LENGTH
    out = np.zeros(L, dtype=np.float32)
    if len(x) >= L:                                  # centre 10 s crop
        s = (len(x) - L) // 2
        out[:] = x[s:s + L]
    else:                                            # pad short records (<10 s)
        out[:len(x)] = x
    return out, len(sig) / C.CINC_FS


def load_cinc2017(cache=True):
    tag = "cinc2017"
    if cache and (c := _load_cache(tag)) is not None:
        return c
    d = C.CINC2017_DIR
    ref = pd.read_csv(d / "REFERENCE-v3.csv", header=None, names=["rec", "label"])
    paths = [str(d / "training2017" / r) for r in ref["rec"]]
    from tqdm.auto import tqdm
    X = np.zeros((len(ref), 1, C.SIGNAL_LENGTH), dtype=np.float16)
    dur = np.zeros(len(ref))
    with ProcessPoolExecutor(8) as ex:
        for i, (x, du) in enumerate(tqdm(ex.map(_read_cinc, paths, chunksize=64), total=len(paths))):
            X[i, 0] = x
            dur[i] = du
    labs = list(C.CINC_CLASSES)
    Y = np.zeros((len(ref), len(labs)), dtype=np.int8)
    for i, l in enumerate(ref["label"]):
        Y[i, labs.index(l)] = 1
    meta = pd.DataFrame({"rec": ref["rec"], "label": ref["label"], "duration_s": dur,
                         "age": np.nan, "sex": np.nan,
                         "patient_id": np.arange(len(ref)), "split": "test"})
    print("CinC 2017 label counts:", ref["label"].value_counts().to_dict(),
          f"| <10 s records: {(dur < 10).sum()}")
    if cache:
        _save_cache(tag, X, Y, meta)
    return _load_cache(tag) if cache else (X, Y, meta)


# --------------------------------------------------------------------------- #
# MIT-BIH Noise Stress Test Database (bw, em, ma), resampled 360 -> 500 Hz
# --------------------------------------------------------------------------- #
def load_nstdb():
    """Return {name: (2, T) float32 noise at 500 Hz in mV}."""
    import wfdb
    from scipy.signal import resample_poly
    out = {}
    for name in ("bw", "em", "ma"):
        sig, f = wfdb.rdsamp(str(C.NSTDB_DIR / name))
        assert int(f["fs"]) == 360
        x = resample_poly(sig.astype(np.float64), 25, 18, axis=0).T   # 360*25/18 = 500
        out[name] = (x - x.mean(1, keepdims=True)).astype(np.float32)
    return out


LOADERS = {"ptbxl": load_ptbxl, "chapman": load_chapman}
CLASSES = {"ptbxl": C.SUPERCLASSES, "chapman": C.CHAPMAN_CLASSES}
