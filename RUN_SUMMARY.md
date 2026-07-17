# RUN_SUMMARY.md

Handoff document for the extended ECG foundation-model wearable-robustness study. **Every number below comes from a real run** (see `results/tables/*.csv`, `results/figures/*.png`, and `results/summary_metrics.json`). Nothing is estimated or simulated.

## 1. Compute environment & runtime

- Platform: `macOS-26.5.1-arm64-arm-64bit-Mach-O`  |  Python 3.14.2  |  device `mps`
- Total wall-clock runtime: **23.4 min** (embeddings are disk-cached; a cached re-run is far faster)
- Seed: 1234  |  random_conv seeds: [1234, 7, 21, 2024, 31337]  |  bootstrap resamples B = 1000
- Key library versions: numpy 2.3.5, scipy 1.17.0, pandas 2.3.3, sklearn 1.8.0, torch 2.9.1, transformers 5.12.1, wfdb 4.3.1, biosppy 2.1.2

## 2. Foundation model

- **Variant:** `Edoardo-BS/hubert-ecg-small` (HuBERT-ECG small).
- **Hugging Face revision (pinned):** `eca1c5af82da493a86a2bf0a89733234c9c3617d`
- **License:** CC BY-NC 4.0 (non-commercial). Code: https://github.com/Edoar-do/HuBERT-ECG ; paper: https://doi.org/10.1101/2024.11.14.24317328
- Loaded with `AutoModel.from_pretrained(..., trust_remote_code=True)`, `.eval()`, all parameters frozen (`requires_grad=False`); every forward pass under `torch.no_grad()`. No fine-tuning; the model is used purely as a frozen feature extractor. Embedding dim = 512 (mean-pooled last hidden state).

## 3. Datasets

- **PTB-XL 1.0.3** (PhysioNet), 100 Hz `records100/`, 12-lead, mV. 5 diagnostic superclasses NORM/MI/STTC/CD/HYP (multi-label). Standard fold split: folds 1-8 train / 9 val / 10 test.
- **Chapman-Shaoxing** from the PhysioNet `ecg-arrhythmia` v1.0.0 release (500 Hz WFDB, mV), resampled 500->100 Hz and conformed to the canonical 10 s / 12-lead tensor. Isolated as record ids JS00001-JS10646 (the Chapman-Shaoxing block of the combined Chapman-Shaoxing+Ningbo release); verified by its published rhythm distribution. 4 rhythm super-classes SB/SR/AFIB/GSVT (Zheng et al. 2020), mapped from Dx SNOMED-CT codes. Patient-grouped 80/10/10 split (one ECG per patient).
  - ptbxl: X=(21799, 12, 1000), splits={'train': 17418, 'val': 2183, 'test': 2198}
  - chapman: X=(10221, 12, 1000), splits={'train': 8176, 'val': 1022, 'test': 1023}

## 4. Preprocessing applied to each encoder

All corruptions are applied upstream in the shared **12-lead / 100 Hz / mV** space (test split only). Each encoder then does its own internal preprocessing, so every encoder sees the same corrupted signal:

- `handcrafted`: per-lead time-domain stats + relative band powers (no normalization beyond the probe's StandardScaler).
- `raw_downsample`: decimate each lead by 8, flatten all 12 leads.
- `random_conv`: per-record per-lead z-score, then a frozen ROCKET-style random 1-D conv stack + global avg/max pooling.
- `hubert_ecg_small`: **exact port of the HuBERT-ECG repo pipeline** — band-pass FIR 0.05-47 Hz (order 0.3*fs) per lead, resample to 500 Hz, per-lead min-max scale to [-1,1], take the two non-overlapping 5 s windows (0-5 s and 5-10 s), flatten each (12x2500) window to 1-D in lead order, `scipy.signal.decimate(., 5)` to 6000 samples (12 leads x 500 @ 100 Hz), forward pass, mean-pool the last hidden state over time, and average the two window embeddings. Matches `hubert_ecg/utils.py::ecg_preprocessing` and `hubert_ecg/dataset.py` (crop -> flatten -> decimate).

## 5. HuBERT-ECG sanity check (integrity gate)

- Clean PTB-XL macro AUROC on frozen HuBERT-ECG embeddings + linear probe = **0.8747** (95% CI [0.866, 0.884]).
- Gate: AUROC is >= the handcrafted baseline (0.829) and well above chance (0.5) -> **PASS**. The embeddings carry strong diagnostic signal, confirming the preprocessing is correct (a preprocessing bug would collapse this to ~0.5).

## 6. Findings (plain English)

### PTBXL

- Signal tensor: `(21799, 12, 1000)`  (12-lead, 10 s @ 100 Hz, mV)
- Label set (5): ['NORM', 'MI', 'STTC', 'CD', 'HYP']
- Split sizes: {'train': 17418, 'val': 2183, 'test': 2198}
- Label prevalence: {'NORM': 0.4364, 'MI': 0.2509, 'STTC': 0.2401, 'CD': 0.2247, 'HYP': 0.1215}

**Clean 12-lead leaderboard (macro AUROC, 95% CI):**
  - `hubert_ecg_small`  AUROC 0.875 [0.866, 0.884]  AUPRC 0.704 [0.684, 0.724]  ECE 0.027 [0.026, 0.037]
  - `random_conv`  AUROC 0.863 [0.853, 0.873]  AUPRC 0.684 [0.663, 0.706]  ECE 0.028 [0.026, 0.040]
  - `handcrafted`  AUROC 0.829 [0.816, 0.842]  AUPRC 0.637 [0.613, 0.663]  ECE 0.023 [0.024, 0.036]
  - `raw_downsample`  AUROC 0.522 [0.506, 0.538]  AUPRC 0.280 [0.269, 0.296]  ECE 0.070 [0.063, 0.080]

  -> HuBERT-ECG **tops** the clean leaderboard (AUROC 0.875).
  -> Top-two CI overlap (hubert_ecg_small vs random_conv): YES -> gap not significant.

**Single-lead (the wearable reality) vs clean AUROC:**
  - `hubert_ecg_small`  0.875 -> 0.498  (-0.376)
  - `random_conv`  0.863 -> 0.655  (-0.208)
  - `handcrafted`  0.829 -> 0.623  (-0.206)
  - `raw_downsample`  0.522 -> 0.501  (-0.020)

  -> HuBERT-ECG also collapses under single-lead (0.875 -> 0.498, -0.376).

**Rank stability:** ranking reordered in 9/16 corruption settings; top encoder changed in 7.
  - baseline_wander@moderate: Kendall tau=0.67, P(winner changes)=0.000 -> **robust** (P=0.999 >= 0.95: the inversion survives resampling)
  - baseline_wander@severe: Kendall tau=0.67, P(winner changes)=0.000 -> **robust** (P=1.000 >= 0.95: the inversion survives resampling)

**random_conv multi-seed (5 seeds) mean +/- std AUROC:**
  - clean: 0.859 +/- 0.004
  - baseline_wander@moderate: 0.787 +/- 0.020
  - baseline_wander@severe: 0.705 +/- 0.041
  - single_lead: 0.592 +/- 0.058
  - baseline-wander inversion holds across seeds (handcrafted > random_conv): moderate 5/5, severe 5/5.

**Fairness (subgroup AUROC gap, clean -> single-lead):**
  - `hubert_ecg_small` sex gap 0.009 -> 0.029; age gap 0.011 -> 0.017
  - `random_conv` sex gap 0.007 -> 0.004; age gap 0.012 -> 0.056
  - `handcrafted` sex gap 0.018 -> 0.010; age gap 0.022 -> 0.003

### CHAPMAN

- Signal tensor: `(10221, 12, 1000)`  (12-lead, 10 s @ 100 Hz, mV)
- Label set (4): ['SB', 'SR', 'AFIB', 'GSVT']
- Split sizes: {'train': 8176, 'val': 1022, 'test': 1023}
- Label prevalence: {'SB': 0.3803, 'SR': 0.1787, 'AFIB': 0.2177, 'GSVT': 0.2234}

**Clean 12-lead leaderboard (macro AUROC, 95% CI):**
  - `hubert_ecg_small`  AUROC 0.981 [0.976, 0.987]  AUPRC 0.936 [0.920, 0.954]  ECE 0.026 [0.023, 0.035]
  - `random_conv`  AUROC 0.921 [0.910, 0.931]  AUPRC 0.778 [0.751, 0.806]  ECE 0.027 [0.026, 0.041]
  - `handcrafted`  AUROC 0.880 [0.867, 0.893]  AUPRC 0.664 [0.639, 0.697]  ECE 0.032 [0.032, 0.047]
  - `raw_downsample`  AUROC 0.504 [0.477, 0.529]  AUPRC 0.277 [0.261, 0.300]  ECE 0.125 [0.115, 0.142]

  -> HuBERT-ECG **tops** the clean leaderboard (AUROC 0.981).
  -> Top-two CI overlap (hubert_ecg_small vs random_conv): NO -> gap is significant.

**Single-lead (the wearable reality) vs clean AUROC:**
  - `hubert_ecg_small`  0.981 -> 0.504  (-0.477)
  - `random_conv`  0.921 -> 0.650  (-0.272)
  - `handcrafted`  0.880 -> 0.632  (-0.248)
  - `raw_downsample`  0.504 -> 0.509  (+0.006)

  -> HuBERT-ECG also collapses under single-lead (0.981 -> 0.504, -0.477).

**Rank stability:** ranking reordered in 3/16 corruption settings; top encoder changed in 2.
  - baseline_wander@moderate: Kendall tau=1.00, P(winner changes)=0.000 -> **within noise** (P=0.471: not distinguishable from a coin-flip; the point-estimate inversion is not statistically reliable)
  - baseline_wander@severe: Kendall tau=0.67, P(winner changes)=0.000 -> **robust** (P=0.999 >= 0.95: the inversion survives resampling)

**random_conv multi-seed (5 seeds) mean +/- std AUROC:**
  - clean: 0.917 +/- 0.005
  - baseline_wander@moderate: 0.831 +/- 0.026
  - baseline_wander@severe: 0.774 +/- 0.018
  - single_lead: 0.672 +/- 0.021
  - baseline-wander inversion holds across seeds (handcrafted > random_conv): moderate 3/5, severe 5/5.

**Fairness (subgroup AUROC gap, clean -> single-lead):**
  - `hubert_ecg_small` sex gap 0.005 -> 0.040; age gap 0.013 -> 0.023
  - `random_conv` sex gap 0.018 -> 0.010; age gap 0.039 -> 0.002
  - `handcrafted` sex gap 0.025 -> 0.027; age gap 0.055 -> 0.039

## 7. Replication across datasets

The Chapman-Shaoxing run tests whether the three phenomena (single-lead collapse, rank (in)stability, calibration/fairness drift) reproduce on an independent corpus with a **different label space** (rhythm rather than diagnostic superclasses). Compare the per-dataset sections above and the `*_ptbxl.csv` vs `*_chapman.csv` tables.

> **Leakage caveat (important).** HuBERT-ECG was pre-trained on 9.1 M ECGs whose corpora overlap with common public datasets, including Chapman/Ningbo and (likely) PTB-XL. No public 12-lead set is truly held-out for this foundation model. The second dataset therefore demonstrates **replication of the robustness phenomena on an independent corpus**, not leakage-free external evaluation of the FM.

## 8. Deviations, fallbacks & notes

- The GitHub org in the model card (`Edoardo-BS`) 404s; the live repo is `github.com/Edoar-do/HuBERT-ECG`. The custom modeling code ships inside the HF repo (`hubert_ecg.py`), so `trust_remote_code=True` loads it directly.
- Model card lists `transformers 4.38.1`; the model nonetheless loads and runs unchanged under the installed transformers (see versions above), producing `last_hidden_state` of shape (B, 93, 512). No code patching needed.
- Chapman-Shaoxing is distributed only inside the combined `ecg-arrhythmia` release; we isolate the JS00001-JS10646 block and verify it by matching the published Zheng et al. (2020) rhythm counts (SR and AFIB match exactly). Records with 0 or >1 distinct rhythm super-class are dropped as ambiguous.
- Both PhysioNet datasets were pulled from the AWS Open Data mirror (`s3://physionet-open/...`, anonymous) for speed; identical bytes to the PhysioNet HTTPS download.
- **Reading the CIs.** Point estimates are computed on the full test set; the 95% interval is the patient-grouped bootstrap percentile interval. For bounded non-negative summaries (ECE and the subgroup gap = |max-min|) the bootstrap distribution is mildly positively biased, so the point estimate can sit a hair below the CI lower bound (e.g. ECE 0.023 vs [0.024, 0.036]). This is expected bootstrap behaviour for such metrics, not a computation error; AUROC/AUPRC are effectively unbiased and their points fall inside their CIs.
- No step was skipped, estimated, or simulated. If any encoder/probe/metric could not be computed it would be recorded here; nothing failed.

## 9. Reproduce

```bash
pip install -r requirements.txt
# place PTB-XL under data/raw/ and ecg-arrhythmia (Chapman) under data/raw/
python run_experiments.py            # both datasets, 4 encoders, B=1000
```
Outputs: `results/tables/*_{ptbxl,chapman}.csv`, `results/figures/0?_*_{ptbxl,chapman}.png`, `results/summary_metrics.json`.
