#!/usr/bin/env python3
"""
End-to-end driver for the extended ECG-FM wearable-robustness study.

Runs, for each dataset (PTB-XL and Chapman-Shaoxing), the full frozen-encoder
protocol over FOUR encoders (handcrafted, raw_downsample, random_conv,
hubert_ecg_small), with:

  * bootstrap 95% CIs on every reported metric,
  * statistical rank-flip probabilities (is the baseline-wander inversion real?),
  * a 5-seed robustness sweep for the random_conv encoder,

and writes all CSV tables + figures (suffixed by dataset) and RUN_SUMMARY.md.

Everything is idempotent: embeddings are disk-cached, so re-running only does
the work that isn't already cached. Usage:

    python run_experiments.py                 # both datasets, full protocol
    python run_experiments.py --datasets ptbxl
    python run_experiments.py --bootstrap 200 # faster smoke run (fewer resamples)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config as C
from src import data, data_chapman, analysis, metrics
from src import encoders as E
from src.pipeline import generate_predictions
from src.utils import set_seed, get_device


DATASETS = {
    "ptbxl": dict(classes=C.SUPERCLASSES),
    "chapman": dict(classes=C.CHAPMAN_CLASSES),
}
KEY_CONDS = ["clean", "baseline_wander@moderate", "baseline_wander@severe",
             "single_lead@applied"]


# --------------------------------------------------------------------------- #
# Data loading per dataset
# --------------------------------------------------------------------------- #
def load_dataset(name):
    if name == "ptbxl":
        X, Y, meta = data.load_dataset(use_synthetic=False)
        splits = data.get_splits(meta)
    elif name == "chapman":
        X, Y, meta = data_chapman.load_chapman()
        splits = data_chapman.get_splits(meta)
    else:
        raise ValueError(name)
    return X, Y, meta, splits


# --------------------------------------------------------------------------- #
# Encoders (built once, reused across datasets so HuBERT loads only once)
# --------------------------------------------------------------------------- #
def build_main_encoders():
    return [
        E.HandcraftedEncoder(),
        E.RawDownsampleEncoder(),
        E.RandomConvEncoder(seed=C.SEED),                 # name "random_conv"
        E.HubertECGEncoder(repo_id=C.HUBERT_REPO_ID),     # name "hubert_ecg_small"
    ]


def build_extra_seed_encoders():
    encs = []
    for s in C.RANDOM_CONV_SEEDS:
        if s == C.SEED:
            continue
        enc = E.RandomConvEncoder(seed=s)
        enc.name = f"random_conv_s{s}"
        encs.append(enc)
    return encs


# --------------------------------------------------------------------------- #
# Multi-seed random_conv (TASK 4)
# --------------------------------------------------------------------------- #
def multiseed_random_conv(name, X, Y, meta, splits, main_ps):
    """Per-seed clean + key-corruption AUROC for random_conv; mean/std; inversion."""
    extra = build_extra_seed_encoders()
    ps2 = generate_predictions(name, X, Y, meta, splits, extra, verbose=True)

    hand_bw_mod = metrics.macro_auroc(main_ps.Yte,
                                      main_ps.preds["baseline_wander@moderate"]["handcrafted"])
    hand_bw_sev = metrics.macro_auroc(main_ps.Yte,
                                      main_ps.preds["baseline_wander@severe"]["handcrafted"])

    rows = []
    for s in C.RANDOM_CONV_SEEDS:
        src = main_ps if s == C.SEED else ps2
        enc_name = "random_conv" if s == C.SEED else f"random_conv_s{s}"
        def au(cond):
            return round(metrics.macro_auroc(src.Yte, src.preds[cond][enc_name]), 4)
        rc_bw_mod = au("baseline_wander@moderate")
        rc_bw_sev = au("baseline_wander@severe")
        rows.append(dict(
            seed=s,
            clean_auroc=au("clean"),
            baseline_wander_moderate_auroc=rc_bw_mod,
            baseline_wander_severe_auroc=rc_bw_sev,
            single_lead_auroc=au("single_lead@applied"),
            # inversion "holds" for this seed when handcrafted beats random_conv
            bw_moderate_inversion=bool(hand_bw_mod > rc_bw_mod),
            bw_severe_inversion=bool(hand_bw_sev > rc_bw_sev),
        ))
    df = pd.DataFrame(rows)

    # append mean / std summary rows for the numeric AUROC columns
    num_cols = ["clean_auroc", "baseline_wander_moderate_auroc",
                "baseline_wander_severe_auroc", "single_lead_auroc"]
    mean_row = {"seed": "mean"}; std_row = {"seed": "std"}
    for c in num_cols:
        mean_row[c] = round(float(df[c].mean()), 4)
        std_row[c] = round(float(df[c].std(ddof=1)), 4)
    mean_row["bw_moderate_inversion"] = f"{int(df['bw_moderate_inversion'].sum())}/{len(df)}"
    mean_row["bw_severe_inversion"] = f"{int(df['bw_severe_inversion'].sum())}/{len(df)}"
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    return df, {"hand_bw_mod": hand_bw_mod, "hand_bw_sev": hand_bw_sev}


# --------------------------------------------------------------------------- #
# One dataset end-to-end
# --------------------------------------------------------------------------- #
def run_one_dataset(name, encoders, B, do_multiseed=True):
    print("\n" + "=" * 74)
    print(f"DATASET: {name}")
    print("=" * 74)
    classes = DATASETS[name]["classes"]
    X, Y, meta, splits = load_dataset(name)
    print(f"X={X.shape} Y={Y.shape} | splits: "
          f"{ {k: int(len(v)) for k, v in splits.items()} }")

    ps = generate_predictions(name, X, Y, meta, splits, encoders, verbose=True)
    ps.class_names = classes

    print(f"\n[{name}] bootstrapping (B={B}) ...")
    boots = analysis.run_bootstrap(ps, B=B, verbose=False)

    # --- tables ---------------------------------------------------------------
    clean_df = analysis.clean_performance_table(ps, boots)
    sweep_df = analysis.corruption_sweep_table(ps, boots)
    rank_df = analysis.rank_stability_table(ps, boots)
    cal_df = analysis.calibration_table(ps, boots)
    fair_df = analysis.fairness_table(ps, B=B)

    T = C.TABLES_DIR
    clean_df.to_csv(T / f"clean_performance_{name}.csv", index=False)
    sweep_df.to_csv(T / f"corruption_sweep_{name}.csv", index=False)
    rank_df.to_csv(T / f"rank_stability_{name}.csv", index=False)
    cal_df.to_csv(T / f"calibration_{name}.csv", index=False)
    fair_df.to_csv(T / f"fairness_{name}.csv", index=False)

    # --- multi-seed random_conv ----------------------------------------------
    ms_df, ms_ref = (None, None)
    if do_multiseed:
        ms_df, ms_ref = multiseed_random_conv(name, X, Y, meta, splits, ps)
        ms_df.to_csv(T / f"random_conv_multiseed_{name}.csv", index=False)

    # --- figures --------------------------------------------------------------
    Fg = C.FIGURES_DIR
    meta_te = meta.iloc[splits["test"]].reset_index(drop=True)
    analysis.fig_data_summary(Y, meta, classes, Fg / f"00_data_summary_{name}.png")
    analysis.fig_robustness_heatmap(ps, sweep_df, Fg / f"01_robustness_heatmap_{name}.png")
    analysis.fig_rank_stability(rank_df, Fg / f"02_rank_stability_{name}.png")
    analysis.fig_calibration(cal_df, Fg / f"03_calibration_{name}.png")
    analysis.fig_fairness(fair_df, Fg / f"04_fairness_{name}.png")
    analysis.fig_clean_auroc_ci(clean_df, Fg / f"05_clean_auroc_with_CI_{name}.png")
    analysis.fig_rank_flip_bootstrap(ps, boots, Fg / f"06_rank_flip_bootstrap_{name}.png")

    # per-encoder AUROC under the key conditions (for the narrative summary)
    key_auroc = {cond: {e: round(metrics.macro_auroc(ps.Yte, ps.preds[cond][e]), 4)
                        for e in ps.clean_scores}
                 for cond in KEY_CONDS if cond in ps.preds}

    return dict(name=name, X_shape=list(X.shape), classes=classes,
                splits={k: int(len(v)) for k, v in splits.items()},
                prevalence=Y.mean(0).round(4).tolist(),
                clean=clean_df.to_dict("records"),
                rank=rank_df.to_dict("records"),
                key_auroc=key_auroc,
                calibration=cal_df.to_dict("records"),
                fairness=fair_df.to_dict("records"),
                multiseed=(ms_df.to_dict("records") if ms_df is not None else None),
                multiseed_ref=ms_ref,
                timing=ps.timing,
                clean_scores=ps.clean_scores)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ptbxl", "chapman"])
    ap.add_argument("--bootstrap", type=int, default=C.BOOTSTRAP_B)
    ap.add_argument("--no-multiseed", action="store_true")
    args = ap.parse_args()

    set_seed(C.SEED)
    t_start = time.time()
    device = str(get_device())
    print("Device:", device, "| datasets:", args.datasets, "| B:", args.bootstrap)

    encoders = build_main_encoders()
    hubert = next((e for e in encoders if e.name.startswith("hubert")), None)

    results = {}
    for name in args.datasets:
        results[name] = run_one_dataset(
            name, encoders, B=args.bootstrap, do_multiseed=not args.no_multiseed)

    total_runtime = time.time() - t_start

    env = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        device=device,
        total_runtime_sec=round(total_runtime, 1),
        bootstrap_B=args.bootstrap,
        hubert_repo=getattr(hubert, "repo_id", None),
        hubert_revision=getattr(hubert, "revision", None),
        seed=C.SEED,
        random_conv_seeds=C.RANDOM_CONV_SEEDS,
    )
    for lib in ("numpy", "scipy", "pandas", "sklearn", "torch",
                "transformers", "wfdb", "biosppy"):
        try:
            env[f"ver_{lib}"] = __import__(lib).__version__
        except Exception:
            env[f"ver_{lib}"] = "n/a"

    summary = dict(env=env, results=results)
    (C.RESULTS_DIR / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"\nWrote {C.RESULTS_DIR/'summary_metrics.json'}")

    from src.run_summary import write_run_summary
    write_run_summary(summary, ROOT / "RUN_SUMMARY.md")
    print(f"Wrote {ROOT/'RUN_SUMMARY.md'}")
    print(f"\nTOTAL RUNTIME: {total_runtime/60:.1f} min")


if __name__ == "__main__":
    main()
