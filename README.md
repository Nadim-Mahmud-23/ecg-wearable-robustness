# Clean 12-lead ECG benchmarks vs single-lead, noisy and real wearable recordings — code and results

## Summary

This repository evaluates whether the **ranking, discrimination and calibration of
pretrained ECG models on clean 12-lead recordings predict their behaviour on
single-lead, noisy and real wearable recordings**.

- **Models (frozen feature extractors):** three ECG foundation models
  (**ECGFounder** 12-lead and single-lead, **HuBERT-ECG**, **ST-MEM**), a supervised
  **xresnet1d50** trained on PTB-XL (3 seeds), **random convolutional** (ROCKET-style,
  5 seeds) features, **handcrafted** features, and a raw-waveform floor.
- **Data (500 Hz):** PTB-XL (5 diagnostic superclasses), Chapman-Shaoxing (4 rhythm
  classes), and real **AliveCor** single-lead recordings from the PhysioNet/CinC
  Challenge 2017 (AF vs normal).
- **Test conditions:** lead I / lead II only; recorded MIT-BIH NSTDB baseline wander,
  electrode motion and muscle artefact, 50/60 Hz mains and white noise at 12 / 6 / 0 dB
  SNR; low-pass 40 / 25 / 15 Hz; lead I + noise.
- **Two single-lead deployment scenarios:** the 12-lead classifier reused unchanged
  ("naive"), and a classifier developed on the same single lead ("matched").
- **Outcomes:** macro and per-class AUROC, AUPRC, sensitivity / specificity / PPV / NPV at
  a validation-fixed threshold, ECE / Brier / reliability diagrams, sex and age subgroup
  gaps (paired Δgap), and rank agreement (Kendall τ), all with a **patient-grouped paired
  bootstrap** (B = 1000).

The code and results accompany a manuscript submitted to the *Journal of
Electrocardiology*. Version 1 of the study (100 Hz, four encoders) is kept for the record
in `results/v1_bspc/`.

## Repository contents

- **`src/`**
  - `config.py` — paths, label sets, splits, condition grid, seeds, pinned revisions
  - `data.py` — PTB-XL, Chapman-Shaoxing, CinC 2017 and NSTDB loaders (500 Hz, cached)
  - `corruptions.py` — lead reduction, NSTDB / synthetic noise at a target SNR, low-pass
  - `encoders.py` — all feature extractors, each with its authors' preprocessing
  - `xresnet.py`, `train_xresnet.py` — supervised xresnet1d50 reference model
  - `extract.py` — idempotent, condition-major embedding extraction (`embeddings/`)
  - `probes.py` — logistic classifier with validation-selected C and Youden thresholds
  - `metrics.py`, `bootstrap.py` — metrics and the patient-grouped paired bootstrap
  - `evaluate.py` — scenarios, tables, rankings, subgroup analysis, CinC 2017 analysis
  - `figures.py` — manuscript and supplementary figures (300 dpi PNG + PDF)
  - `report.py` — `results/RESULTS_DIGEST.md` (every number quoted in the manuscript) and the
    LaTeX tables (`table1.tex`, `supp_tables.tex`)
- **`run_experiments.py`** — one-command driver for all steps.
- **`scripts/`** — `download_data.sh` (all four PhysioNet databases),
  `train_xresnet_seeds.sh` (the three xresnet1d50 seeds), and two chaining helpers
  (`extract_xresnet_after_training.sh`, `finish_after_extract.sh`) used for the unattended run.
- **`results/`** — `tables/*.csv`, `figures/*.{png,pdf}`, `RESULTS_DIGEST.md`,
  `summary_v2.json`; `v1_bspc/` holds the version-1 outputs and code.

Not included: datasets, model weights and cached embeddings (see below).

## Installation

```bash
pip install -r requirements.txt
```

Developed with Python 3.14 on macOS / Apple Silicon (MPS); runs on CPU or CUDA.

## Data and weights (download separately)

| Resource | Source | Place under |
|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | `data/raw/` |
| Chapman-Shaoxing (`ecg-arrhythmia` 1.0.0) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/raw/` |
| CinC 2017 training set | https://physionet.org/content/challenge-2017/1.0.0/ | `data/raw/` |
| MIT-BIH NSTDB 1.0.0 | https://physionet.org/content/nstdb/1.0.0/ | `data/raw/` |
| HuBERT-ECG small (CC BY-NC 4.0) | Hugging Face `Edoardo-BS/hubert-ecg-small` (auto-download, pinned revision) | — |
| ECGFounder 12-lead and 1-lead checkpoints + `net1d.py` | https://github.com/PKUDigitalHealth/ECGFounder | `../third_party/ECGFounder`, `../third_party/weights/ecgfounder/` |
| ST-MEM encoder + code | https://github.com/bakqui/ST-MEM | `../third_party/ST-MEM`, `../third_party/weights/st_mem_encoder.pth` |

The loaders locate each dataset by its index file anywhere under `data/raw/`.
Processed caches go to `data/processed/`.

## Reproduce

```bash
python run_experiments.py                       # data -> xresnet -> extract -> evaluate -> figures
python run_experiments.py --steps evaluate figures
python run_experiments.py --B 200               # quicker bootstrap for a smoke run
python -m src.report                            # results digest + LaTeX tables
```

Extraction is idempotent and resumable (atomic writes; cached embeddings are reused).

## Reproducibility notes

- Seeds: global `1234`; random-convolution seeds `[1234, 7, 21, 2024, 31337]`;
  xresnet1d50 seeds `[1234, 7, 21]`; noise draws are seeded per condition.
- Classifier development set: a fixed random subset of 4,000 training recordings per
  database (`data/processed/*_probe_train_idx.npy`); validation and test sets in full.
- Splits: PTB-XL folds 1–8 / 9 / 10; Chapman-Shaoxing patient-grouped 80/10/10 (seed 1234).
- Bootstrap: B = 1000 patient-grouped resamples shared across models and conditions;
  percentile 95% CIs.
- HuBERT-ECG revision: `eca1c5af82da493a86a2bf0a89733234c9c3617d`.

## License

Code: MIT (see `LICENSE`). Datasets and model weights carry their own licences
(PhysioNet licences; HuBERT-ECG CC BY-NC 4.0; ECGFounder and ST-MEM per their repositories).

## Citation

```bibtex
@unpublished{dipu2026wearable,
  author = {Nadim Mahmud Dipu},
  title  = {Does performance on clean 12-lead ECG predict performance on single-lead,
            noisy and real wearable recordings? An evaluation of pretrained ECG models},
  note   = {Manuscript submitted},
  year   = {2026}
}
```
