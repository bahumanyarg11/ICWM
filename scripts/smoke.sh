#!/bin/bash
# CPU-only end-to-end plumbing check: data generation -> training -> evaluation -> planning ->
# search -> tables and figures, at tiny scale.  Numbers it produces are NOT results.
#   scripts/smoke.sh            reactor only (about 6 minutes on 4 cores)
#   scripts/smoke.sh torax      reactor and TORAX (needs `pip install -e .[torax]`, about 15 minutes)
set -euo pipefail
cd "$(dirname "$0")/.."
export ICWM_ROOT=${ICWM_ROOT:-$PWD/runs/smoke}
WORKERS=${WORKERS:-$(nproc)}
CONFIGS="configs/smoke/reactor.yaml"
[ "${1:-}" = "torax" ] && CONFIGS="$CONFIGS configs/smoke/torax.yaml"
for CONFIG in $CONFIGS; do
  for STAGE in gen train eval tasks oracle plan search; do
    W=1; case $STAGE in gen|oracle) W=$WORKERS ;; esac
    echo "=== $CONFIG : $STAGE"
    python -m icwm.cli run $STAGE -c $CONFIG --workers $W | { grep -v "^\[train\]" || true; }   # pipefail: fails iff python fails
  done
  python -m icwm.cli status -c $CONFIG
done
python -m icwm.cli analyze -c $CONFIGS
python - <<'PY'
import json, os, sys, glob
root = os.environ["ICWM_ROOT"] + "/results_smoke"
man = json.load(open(root + "/manifest.json"))
assert man["smoke"] is True
for name, exp in man["experiments"].items():
    tabs = glob.glob(f"{root}/{name}/tables/*.tex"); figs = glob.glob(f"{root}/{name}/figures/*.pdf")
    assert len(tabs) >= 8 and len(figs) >= 7, (name, len(tabs), len(figs))
    assert abs(exp["cf"]["persistence"]["step"]["ree"]["value"] - 1.0) < 1e-6      # known answer
    assert exp["plan"]["models"], "no planning results"
    print(f"smoke OK: {name}: {len(exp['cf'])} models, {len(tabs)} tables, {len(figs)} figures")
print("Smoke pipeline passed. These numbers are plumbing checks, not results.")
PY
