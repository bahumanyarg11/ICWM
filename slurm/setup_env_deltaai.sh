#!/bin/bash
# Build the Python environment on DeltaAI (aarch64, NVIDIA GH200).  Run once on a login node:
#   PROJECT=bbka bash slurm/setup_env_deltaai.sh
# DeltaAI is ARM: wheels differ from Delta.  PyTorch comes from the system module
# (python/miniforge3_pytorch/<version>, built for GH200) and the venv is layered on top of it with
# --system-site-packages, which is the recipe in the NCSA documentation.
# UNVERIFIED: whether `pip install jax jaxlib torax` works on aarch64 here.  CPU-only JAX wheels for
# Linux aarch64 exist on PyPI, but this was not tested.  The script reports the outcome; if TORAX
# does not install, run the fusion domain's simulator stages (gen, tasks, oracle, plan, search) on
# Delta and use DeltaAI only for `train` and `eval`, or run everything on Delta.
set -euo pipefail
export SYSTEM=deltaai
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/slurm/site.env"
module load "$PYTHON_MODULE"
set +u; conda activate base 2>/dev/null || { source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate base; }; set -u
python - <<'PY'
import platform, torch
print("machine:", platform.machine(), "| torch", torch.__version__, "| cuda build:", torch.version.cuda)
PY
python -m venv --system-site-packages "$ICWM_VENV"
source "$ICWM_VENV/bin/activate"
pip install --upgrade pip
pip install -e "$REPO[dev]"              # torch is taken from the module, not reinstalled
if pip install "torax==2.0.0" "jax==0.12.1" "jaxlib==0.12.1" "fusion_surrogates==0.4.8"; then
  python -c "import torax, jax; print('TORAX', torax.__version__, 'with JAX', jax.__version__, 'on', jax.devices())"
  TORAX_OK=1
else
  echo "WARNING: TORAX did not install on aarch64. Fusion simulator stages must run on Delta." >&2
  TORAX_OK=0
fi
cd "$REPO" && python -m pytest -q -x tests
echo "Environment ready: $ICWM_VENV (TORAX available: $TORAX_OK)"
