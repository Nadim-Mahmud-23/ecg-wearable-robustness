"""
Central configuration for the ECG-FM wearable-robustness study.

Everything that you might want to tweak (paths, the corruption grid, the
diagnostic label set, the train/val/test fold assignment) lives here so the
notebook and the modules stay clean.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# PROJECT_ROOT is the repository root (the folder that contains src/, data/, ...)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"           # you put PTB-XL here
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"  # cached .npy lives here
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"       # cached encoder embeddings
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

for _d in (DATA_PROCESSED, EMBEDDINGS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# The PTB-XL 1.0.3 download unpacks to a folder named like this. Depending on
# *how* you download (website ZIP vs `wget` mirror) the exact folder can differ,
# so we auto-detect: we look for the folder under data/raw that contains
# ptbxl_database.csv. If detection fails we fall back to the canonical name
# (and the loader prints a clear message telling you where it looked).
_PTBXL_DEFAULT = DATA_RAW / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"


def _find_ptbxl_dir():
    if (_PTBXL_DEFAULT / "ptbxl_database.csv").exists():
        return _PTBXL_DEFAULT
    if DATA_RAW.exists():
        hits = sorted(DATA_RAW.rglob("ptbxl_database.csv"))
        if hits:
            return hits[0].parent
    return _PTBXL_DEFAULT


PTBXL_DIR = _find_ptbxl_dir()

# --------------------------------------------------------------------------- #
# Signal / dataset constants (PTB-XL, 100 Hz version)
# --------------------------------------------------------------------------- #
SAMPLING_RATE = 100          # Hz  (we use the records100/ low-rate version)
SIGNAL_LENGTH = 1000         # samples = 10 s @ 100 Hz
N_LEADS = 12
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_I_INDEX = 0             # index of Lead I (used for the single-lead corruption)

# The 5 standard PTB-XL diagnostic superclasses (multi-label).
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Standard PTB-XL evaluation split based on the `strat_fold` column (1..10).
TRAIN_FOLDS = list(range(1, 9))   # folds 1-8
VAL_FOLDS = [9]
TEST_FOLDS = [10]

# --------------------------------------------------------------------------- #
# Wearable-style corruption grid
# --------------------------------------------------------------------------- #
# Each corruption maps to a list of (severity_name, severity_value) pairs.
# Severity values are interpreted inside src/corruptions.py.
CORRUPTION_GRID = {
    "single_lead":     [("mild", 0.0), ("moderate", 0.0), ("severe", 0.0)],  # always Lead-I only; severity unused
    "baseline_wander": [("mild", 0.05), ("moderate", 0.15), ("severe", 0.30)],   # drift amplitude (mV)
    "powerline":       [("mild", 0.02), ("moderate", 0.05), ("severe", 0.10)],   # 50 Hz amplitude (mV)
    "emg_motion":      [("mild", 0.02), ("moderate", 0.06), ("severe", 0.12)],   # HF burst amplitude (mV)
    "gaussian":        [("mild", 0.01), ("moderate", 0.03), ("severe", 0.06)],   # white-noise std (mV)
    "lowpass_resample":[("mild", 50.0), ("moderate", 30.0), ("severe", 15.0)],   # effective bandwidth (Hz)
}

# For the single-lead corruption all three severities are identical, so by
# default we only evaluate it once. Set EVAL_SINGLE_LEAD_ONCE = False to keep
# all three (useful if you want a uniform grid for plotting).
EVAL_SINGLE_LEAD_ONCE = True

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 1234

# RandomConvEncoder has random frozen weights, so its results depend on the
# seed. We re-run it over these seeds to report mean +/- std and check whether
# the rank-inversion findings are seed-robust (SEED first, then four others).
RANDOM_CONV_SEEDS = [1234, 7, 21, 2024, 31337]

# --------------------------------------------------------------------------- #
# Bootstrap (confidence intervals + rank-flip probabilities)
# --------------------------------------------------------------------------- #
BOOTSTRAP_B = 1000            # number of resamples
BOOTSTRAP_CI = (2.5, 97.5)    # percentile CI bounds

# --------------------------------------------------------------------------- #
# Foundation-model encoder
# --------------------------------------------------------------------------- #
HUBERT_REPO_ID = "Edoardo-BS/hubert-ecg-small"

# --------------------------------------------------------------------------- #
# Chapman-Shaoxing (external-validation dataset)
# --------------------------------------------------------------------------- #
# Loaded from the PhysioNet "ecg-arrhythmia" 1.0.0 release (500 Hz WFDB, mV),
# resampled to 100 Hz and conformed to the canonical 10 s / 12-lead tensor.
# The 4 rhythm super-classes follow Zheng et al. (2020, Scientific Data).
CHAPMAN_CLASSES = ["SB", "SR", "AFIB", "GSVT"]
# SNOMED-CT rhythm code -> Chapman super-class (Zheng et al. 2020 grouping).
CHAPMAN_SNOMED_TO_CLASS = {
    "426177001": "SB",     # Sinus bradycardia
    "426783006": "SR",     # Sinus rhythm (normal)
    "427393009": "SR",     # Sinus irregularity  (grouped with SR)
    "164889003": "AFIB",   # Atrial fibrillation
    "164890007": "AFIB",   # Atrial flutter      (grouped with AFIB)
    "427084000": "GSVT",   # Sinus tachycardia
    "426761007": "GSVT",   # Supraventricular tachycardia
    "713422000": "GSVT",   # Atrial tachycardia
    "233896004": "GSVT",   # AVNRT
    "233897008": "GSVT",   # AVRT
    "195101003": "GSVT",   # Wandering atrial pacemaker / SA-AV wandering rhythm
}
# Patient-grouped random split fractions (Chapman has no canonical folds).
CHAPMAN_SPLIT_FRACS = {"train": 0.8, "val": 0.1, "test": 0.1}

# --------------------------------------------------------------------------- #
# Subgroup definitions for the fairness analysis
# --------------------------------------------------------------------------- #
# Age is split at this threshold into two clinically meaningful bins.
AGE_SPLIT = 60   # < 60  vs  >= 60
