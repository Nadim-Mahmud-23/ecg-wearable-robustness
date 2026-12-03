"""
Central configuration for the ECG wearable-robustness study (v2, JE revision).

v2 changes vs the v1 (BSPC) protocol (kept under results/v1_bspc/):
  * canonical signal is 12-lead / 500 Hz / 10 s / mV (was 100 Hz), so every
    encoder can apply its authors' preprocessing at the native rate and mains
    interference can be simulated without aliasing;
  * noise is real recorded noise from the MIT-BIH Noise Stress Test Database
    (baseline wander, electrode motion, muscle artefact) plus 50/60 Hz mains and
    white noise, all specified as signal-to-noise ratio (dB);
  * single-lead analysis has two scenarios: "matched" (probe trained on the same
    lead configuration it is tested on, the clinically realistic case) and
    "naive" (probe trained on 12-lead, applied to single-lead input);
  * real-device validation on PhysioNet/CinC 2017 (AliveCor handheld, lead I).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = PROJECT_ROOT.parent / "third_party"
WEIGHTS_DIR = THIRD_PARTY / "weights"

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR = Path(os.environ.get("ECG_EMBEDDINGS_DIR", PROJECT_ROOT / "embeddings"))
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

for _d in (DATA_PROCESSED, EMBEDDINGS_DIR, FIGURES_DIR, TABLES_DIR, PREDICTIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _find(marker: str, default: Path) -> Path:
    if (default / marker).exists():
        return default
    if DATA_RAW.exists():
        hits = sorted(DATA_RAW.rglob(marker))
        if hits:
            return hits[0].parent
    return default


PTBXL_DIR = _find("ptbxl_database.csv", DATA_RAW / "ptb-xl-1.0.3")
CHAPMAN_DIR = DATA_RAW / "ecg-arrhythmia-1.0.0"
CINC2017_DIR = DATA_RAW / "challenge-2017"
NSTDB_DIR = DATA_RAW / "nstdb"

# --------------------------------------------------------------------------- #
# Canonical signal
# --------------------------------------------------------------------------- #
FS = 500                     # Hz
SIGNAL_LENGTH = 5000         # 10 s
N_LEADS = 12
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_INDEX = {n: i for i, n in enumerate(LEAD_NAMES)}

# Lead configurations evaluated.  "12lead" is the clinical reference; lead I is
# what wrist/handheld devices record; lead II approximates chest patches.
LEAD_CONFIGS = {"12lead": list(range(12)), "leadI": [0], "leadII": [1]}

# --------------------------------------------------------------------------- #
# Label spaces
# --------------------------------------------------------------------------- #
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
TRAIN_FOLDS, VAL_FOLDS, TEST_FOLDS = list(range(1, 9)), [9], [10]

CHAPMAN_CLASSES = ["SB", "SR", "AFIB", "GSVT"]
CHAPMAN_SNOMED_TO_CLASS = {
    "426177001": "SB",     # sinus bradycardia
    "426783006": "SR",     # sinus rhythm
    "427393009": "SR",     # sinus irregularity (grouped with SR, Zheng 2020)
    "164889003": "AFIB",   # atrial fibrillation
    "164890007": "AFIB",   # atrial flutter (grouped with AFIB)
    "427084000": "GSVT",   # sinus tachycardia
    "426761007": "GSVT",   # supraventricular tachycardia
    "713422000": "GSVT",   # atrial tachycardia
    "233896004": "GSVT",   # AVNRT
    "233897008": "GSVT",   # AVRT
    "195101003": "GSVT",   # wandering atrial pacemaker
}
CHAPMAN_ID_MAX = 10646
CHAPMAN_SPLIT_FRACS = {"train": 0.8, "val": 0.1, "test": 0.1}

# CinC 2017 (AliveCor KardiaMobile, single lead ~ lead I, 300 Hz)
CINC_FS = 300
CINC_CLASSES = {"N": "Normal", "A": "AF", "O": "Other", "~": "Noisy"}

# --------------------------------------------------------------------------- #
# Corruption grid (applied to the TEST split only)
# --------------------------------------------------------------------------- #
SNR_LEVELS_DB = [12, 6, 0]
NOISE_TYPES = ["bw", "em", "ma", "pl50", "pl60", "white"]   # NSTDB bw/em/ma + mains + white
LOWPASS_HZ = [40, 25, 15]
REALISATION_SNR_DB = 6        # extra noise realisations are drawn at this SNR
REALISATION_TYPES = ["em", "ma"]
N_EXTRA_REALISATIONS = 2      # -> 3 realisations in total at REALISATION_SNR_DB
# Composite "wearable" conditions: single lead + motion/muscle noise
COMPOSITE = [("leadI", "em", 12), ("leadI", "ma", 12), ("leadI", "em", 6)]

# --------------------------------------------------------------------------- #
# Reproducibility / statistics
# --------------------------------------------------------------------------- #
SEED = 1234
RANDOM_CONV_SEEDS = [1234, 7, 21, 2024, 31337]
XRESNET_SEEDS = [1234, 7, 21]
BOOTSTRAP_B = 1000
BOOTSTRAP_CI = (2.5, 97.5)
PROBE_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
AGE_SPLIT = 60
MIN_AUROC_FOR_FAIRNESS = 0.70
# Probes are fitted on a fixed random subset of each training split (compute
# budget for the foundation models); validation and test splits are complete.
PROBE_TRAIN_N = 4000

# Encoders evaluated on the full noise grid vs only clean / lead / device conditions
GRID_ENCODERS = ["handcrafted", "raw_downsample", "random_conv", "random_conv_s7",
                 "random_conv_s21", "random_conv_s2024", "random_conv_s31337",
                 "xresnet1d50", "xresnet1d50_s7", "xresnet1d50_s21",
                 "hubert_small", "ecgfounder_12lead"]
LEAD_ENCODERS = ["hubert_small_zero", "hubert_small_leadpool", "ecgfounder_1lead", "st_mem"]

# --------------------------------------------------------------------------- #
# Foundation-model weights (pinned)
# --------------------------------------------------------------------------- #
HUBERT_REVISIONS = {
    "Edoardo-BS/hubert-ecg-small": "eca1c5af82da493a86a2bf0a89733234c9c3617d",
    "Edoardo-BS/hubert-ecg-base": "8ffa1ad3593366ca45f5351d75317d4ff8f14465",
}
ECGFOUNDER_12 = WEIGHTS_DIR / "ecgfounder" / "12_lead_ECGFounder.pth"
ECGFOUNDER_1 = WEIGHTS_DIR / "ecgfounder" / "1_lead_ECGFounder.pth"
STMEM_ENCODER = WEIGHTS_DIR / "st_mem_encoder.pth"
