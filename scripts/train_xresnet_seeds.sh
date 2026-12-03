#!/bin/sh
cd "$(dirname "$0")/.."
PY="$PWD/.venv/bin/python"
for s in 1234 7 21; do "$PY" -m src.train_xresnet --seed $s --epochs 12 || exit 1; done
