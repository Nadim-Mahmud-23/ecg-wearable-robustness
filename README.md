# Does the foundation-model leaderboard survive the wrist? — code and results

## Summary

This repository contains a compute-light protocol for evaluating **frozen ECG
encoders under wearable-style distribution shift**. Four encoders — the
self-supervised foundation model **HuBERT-ECG**, a **random convolutional**
(ROCKET-style) encoder, a **handcrafted** statistical/spectral encoder, and a
**raw down-sampled** baseline — are each frozen (forward pass only). A single
linear probe is trained once on *clean* 12-lead training data and reused
everywhere; the test signals are then subjected to wearable-style corruptions
(single-lead, baseline wander, powerline hum, EMG/motion, Gaussian noise,
band-limited low-pass). We measure **rank stability**, **calibration**, and
**subgroup fairness** on **PTB-XL** and, for external validation, on
**Chapman-Shaoxing**, and quantify every result with **patient-grouped bootstrap
95% confidence intervals** and **bootstrap rank-flip probabilities**. This code
and these results accompany a manuscript **under review at *Biomedical Signal
Processing and Control* (2026)**.

The headline finding: the foundation model **tops the clean 12-lead leaderboard
on both datasets but collapses to near-chance under the single-lead wearable
shift** (PTB-XL 0.875 → 0.498; Chapman 0.981 → 0.504), i.e. worse than the simple
`random_conv` and `handcrafted` baselines — *the clean leaderboard does not
survive the wrist*.

## Repository contents

- **`src/`** — the pipeline, as small importable modules:
  - `config.py` (paths, label sets, splits, corruption grid, seeds, Chapman SNOMED map),
    `data.py` (PTB-XL loader), `data_chapman.py` (Chapman-Shaoxing loader),
    `corruptions.py` (wearable-style corruptions), `encoders.py` (the four frozen
    encoders incl. `HubertECGEncoder`), `probes.py` (linear probe),
    `metrics.py` (AUROC/AUPRC/ECE, subgroup gaps, rank stats),
    `embedding_cache.py` (idempotent on-disk embedding cache),
    `bootstrap.py` (patient-grouped CIs + rank-flip probabilities),
    `pipeline.py` (predictions per dataset), `analysis.py` (tables + figures),
    `run_summary.py` (RUN_SUMMARY generator), `utils.py`.
- **`run_experiments.py`** — one-command driver: runs both datasets × four
  encoders, computes CIs and the multi-seed sweep, and writes all tables,
  figures, and `RUN_SUMMARY.md`.
- **`results/`** — the exact outputs behind the paper:
  - `tables/*_{ptbxl,chapman}.csv` — `clean_performance`, `corruption_sweep`,
    `rank_stability`, `calibration`, `fairness`, `random_conv_multiseed`
    (with bootstrap CIs and rank-flip probabilities);
  - `figures/0?_*_{ptbxl,chapman}.png` — `00_data_summary`, `01_robustness_heatmap`,
    `02_rank_stability`, `03_calibration`, `04_fairness`, `05_clean_auroc_with_CI`,
    `06_rank_flip_bootstrap`;
  - `summary_metrics.json` — every reported number, machine-readable.
- **`RUN_SUMMARY.md`** — handoff document: environment, exact preprocessing per
  encoder, the HuBERT-ECG sanity gate, and a plain-English account of the findings.
- **`notebooks/ecg_fm_wearable_robustness.ipynb`** — a quick 3-encoder walkthrough
  (the full study lives in `run_experiments.py`).

> **Not included** (by design): the datasets, the HuBERT-ECG weights, and the
> cached embeddings. See the sections below to obtain them locally.

## Installation

```bash
pip install -r requirements.txt
```

Developed and run with **Python 3.14** on macOS/Apple-Silicon (MPS); it also runs
on CPU or CUDA. `requirements.txt` pins the exact versions used for the paper.
`biosppy` + `peakutils` are required only for the HuBERT-ECG band-pass filter.

## Data (download separately)

The datasets are large, public, and licensed for redistribution by their
providers — **download them yourself; this repo does not ship them.**

- **PTB-XL 1.0.3** — https://physionet.org/content/ptb-xl/1.0.3/
  (the 100 Hz `records100/` version is what the code uses).
- **Chapman-Shaoxing** — from the PhysioNet **`ecg-arrhythmia` v1.0.0** release
  (https://physionet.org/content/ecg-arrhythmia/1.0.0/). The code isolates the
  Chapman-Shaoxing block (record ids `JS00001–JS10646`) and verifies it against
  the published rhythm-class counts.

Place both anywhere under **`data/raw/`**; the loaders auto-detect them by
searching for `ptbxl_database.csv` and the `WFDBRecords/` folder, e.g.:

```
data/raw/ptb-xl-1.0.3/                 (contains ptbxl_database.csv, records100/, ...)
data/raw/ecg-arrhythmia-1.0.0/         (contains WFDBRecords/, ConditionNames_SNOMED-CT.csv, ...)
```

Processed `.npy` caches are written to `data/processed/` on first run.

## Foundation model

**HuBERT-ECG** is **not** bundled here. It is downloaded automatically from
Hugging Face — **`Edoardo-BS/hubert-ecg-small`** — on first use and loaded as a
**frozen feature extractor** (`AutoModel.from_pretrained(..., trust_remote_code=True)`,
`.eval()`, all parameters `requires_grad=False`; forward pass under
`torch.no_grad()`, embeddings = mean-pooled last hidden state, dim 512). The
preprocessing is an exact port of the model's own repository pipeline
(band-pass 0.05–47 Hz → resample 500 Hz → per-lead min-max [-1, 1] → 5 s crop →
flatten → decimate to 6000 samples). HuBERT-ECG weights are licensed
**CC BY-NC 4.0** (non-commercial); we link to them rather than rehosting.

## Reproduce

```bash
python run_experiments.py            # both datasets, four encoders, B=1000 bootstrap
```

This extracts (and disk-caches, under `embeddings/`) each encoder's embeddings,
trains the clean linear probes, runs the corruption sweep on the test split,
bootstraps confidence intervals and rank-flip probabilities, runs the 5-seed
random-encoder sweep, and writes:

- `results/tables/*_{ptbxl,chapman}.csv` — six tables per dataset,
- `results/figures/0?_*_{ptbxl,chapman}.png` — seven figures per dataset,
- `results/summary_metrics.json` and `RUN_SUMMARY.md`.

Extraction is **idempotent** — cached embeddings are reused, so re-runs are fast
and resumable. Useful flags: `--datasets ptbxl`, `--bootstrap 200` (fewer
resamples for a quick check), `--no-multiseed`.

## Reproducibility notes

- **Seed:** `1234` (Python/NumPy/Torch).
- **random_conv multi-seed sweep:** seeds `[1234, 7, 21, 2024, 31337]`.
- **Bootstrap:** `B = 1000` patient-grouped resamples; 95% percentile CIs
  `[2.5, 97.5]`.
- **HuBERT-ECG revision (pinned):** Hugging Face commit
  `eca1c5af82da493a86a2bf0a89733234c9c3617d` of `Edoardo-BS/hubert-ecg-small`.
- **Splits:** PTB-XL standard folds (1–8 train / 9 val / 10 test); Chapman a
  patient-grouped 80/10/10 split. Age split for fairness at 60.
- Full environment (platform, library versions, runtime) is recorded in
  `RUN_SUMMARY.md`.

## License

This **code** is released under the **MIT License** (see `LICENSE`). The
**datasets** (PTB-XL, Chapman-Shaoxing / PhysioNet) and the **HuBERT-ECG
weights** (CC BY-NC 4.0) are **not** covered by this license and carry their own
terms — obtain and use them under their respective licenses.

## Citation

If you use this code or results, please cite the accompanying manuscript:

```bibtex
@unpublished{dipu2026wrist,
  author = {Nadim Mahmud Dipu},
  title  = {Does the foundation-model leaderboard survive the wrist?
            Rank stability, calibration, and fairness of frozen ECG encoders
            under wearable-style distribution shift},
  note   = {Under review, Biomedical Signal Processing and Control},
  year   = {2026},
  school = {BRAC University}
}
```

> Citation details are a placeholder pending acceptance (author **Nadim Mahmud
> Dipu**, BRAC University; **under review, BSPC, 2026**).
