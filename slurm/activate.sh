# Activate the icwm environment inside a job or an interactive shell.
#   SYSTEM=delta source slurm/site.env && source slurm/activate.sh
if [ "$SYSTEM" = "delta" ]; then module reset >/dev/null 2>&1; fi
module load "$PYTHON_MODULE"
if [ "$SYSTEM" = "deltaai" ]; then
  # The DeltaAI PyTorch module must be loaded *before* the venv built on top of it is activated.
  conda activate base 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate base
fi
source "$ICWM_VENV/bin/activate"
mkdir -p "$ICWM_ROOT" "$ICWM_JAX_CACHE"
