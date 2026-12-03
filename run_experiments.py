#!/usr/bin/env python3
"""
End-to-end driver for the v2 study (Journal of Electrocardiology revision).

Steps (each idempotent; cached artefacts are reused):
  1. data      load / cache PTB-XL, Chapman-Shaoxing, CinC 2017, NSTDB
  2. xresnet   train the supervised xresnet1d50 baseline (3 seeds) on PTB-XL folds 1-8
  3. extract   frozen-encoder embeddings for every required (dataset, split, condition)
  4. evaluate  probes, scenarios, patient-grouped paired bootstrap, tables
  5. figures   manuscript and supplementary figures
  6. report    results digest (every quoted number) and LaTeX tables

    python run_experiments.py                    # everything
    python run_experiments.py --steps evaluate figures
    python run_experiments.py --B 200            # quicker bootstrap for a smoke run
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src import config as C

PY = sys.executable


def sh(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([PY, "-m", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+",
                    default=["data", "xresnet", "extract", "evaluate", "figures", "report"])
    ap.add_argument("--B", type=int, default=C.BOOTSTRAP_B)
    ap.add_argument("--xresnet-epochs", type=int, default=12)
    a = ap.parse_args()

    if "data" in a.steps:
        from src import data as D
        for name in ("ptbxl", "chapman", "cinc2017"):
            D.LOADERS[name]() if name in D.LOADERS else D.load_cinc2017()
        D.load_nstdb()
    if "xresnet" in a.steps:
        for seed in C.XRESNET_SEEDS:
            if not (C.WEIGHTS_DIR / f"xresnet1d50_ptbxl_s{seed}.pt").exists():
                sh("src.train_xresnet", "--seed", str(seed), "--epochs", str(a.xresnet_epochs))
    if "extract" in a.steps:
        sh("src.extract", "--datasets", "ptbxl", "chapman", "cinc",
           "--encoders", *C.GRID_ENCODERS, *C.LEAD_ENCODERS)
    if "evaluate" in a.steps:
        sh("src.evaluate", "--B", str(a.B))
    if "figures" in a.steps:
        sh("src.figures")
    if "report" in a.steps:
        sh("src.report")


if __name__ == "__main__":
    main()
