#!/bin/sh
# After the main extraction exits: verify the cache, evaluate Chapman + CinC 2017, rebuild digest and figures.
cd "$(dirname "$0")/.."
PY="$PWD/.venv/bin/python"
while pgrep -f "src.extract --datasets" >/dev/null; do sleep 20; done
"$PY" - <<'PYEOF' || exit 1
import sys; sys.path.insert(0, ".")
from src import extract as X, evaluate as E
miss = [(d, s, c, e) for d in ("chapman", "cinc") for e in E.ALL_ENC for s, c in X.required(d, e)
        if X.applicable(e, c) and not X.exists(d, s, c, e)]
print("MISSING", len(miss), miss[:8]) if miss else print("CACHE COMPLETE")
sys.exit(1 if miss else 0)
PYEOF
"$PY" -m src.evaluate --datasets chapman && "$PY" -m src.report && "$PY" -m src.figures && echo ALL_DONE
