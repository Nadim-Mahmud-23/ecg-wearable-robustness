#!/bin/sh
# Wait for the three xresnet1d50 seeds to finish training, then extract their embeddings.
cd "$(dirname "$0")/.."
W=../third_party/weights
while pgrep -f "src.train_xresnet" >/dev/null || pgrep -f "train_xresnet_seeds.sh|run_xresnet.sh" >/dev/null; do sleep 30; done
for s in 1234 7 21; do [ -f "$W/xresnet1d50_ptbxl_s$s.pt" ] || { echo "MISSING weights seed $s"; exit 1; }; done
"$PWD/.venv/bin/python" -m src.extract --datasets ptbxl chapman cinc \
    --encoders xresnet1d50 xresnet1d50_s7 xresnet1d50_s21
echo XRESNET_EXTRACT_DONE
