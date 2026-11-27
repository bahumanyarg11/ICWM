#!/bin/bash
# Build the Python environment on Delta (x86_64, NVIDIA A40/A100/H200).  Run once on a login node:
#   PROJECT=bbka bash slurm/setup_env_delta.sh
# Unverified from here (see README "What is not verified"): module names are taken from the NCSA
# documentation as of November 2026; if `module load` fails, run `module spider miniforge` and
# set PYTHON_MODULE in slurm/site.env.
set -euo pipefail
export SYSTEM=delta
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/slurm/site.env"
module reset
module load "$PYTHON_MODULE"
python --version
python -m venv "$ICWM_VENV"
source "$ICWM_VENV/bin/activate"
pip install --upgrade pip
# PyPI's Linux x86_64 torch wheel bundles its own CUDA runtime; no CUDA module is needed.
pip install -e "$REPO[torax,dev]"
python - <<'PY'
import torch, jax, torax, icwm
print("torch", torch.__version__, "| cuda build:", torch.version.cuda, "| jax", jax.__version__, "| torax", torax.__version__)
print("GPU visible on this node:", torch.cuda.is_available(), "(False is expected on a login node)")
PY
cd "$REPO" && python -m pytest -q -x tests
echo "Environment ready: $ICWM_VENV"
