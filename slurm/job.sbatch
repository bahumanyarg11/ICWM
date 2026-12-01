#!/bin/bash
# Generic worker for every stage.  Submitted by slurm/submit.sh; do not call sbatch on it directly.
#   args: SYSTEM STAGE STRIDE WORKERS CONFIG [CONFIG ...]
# Checkpoint-and-requeue: Slurm sends SIGUSR1 three minutes before the time limit (and SIGTERM on
# preemption).  Training catches it, writes its checkpoint and exits with code 85; every other
# stage is restart-safe by construction (finished pieces are skipped).  In both cases the job is
# put back in the queue and continues where it stopped.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@180
SYSTEM=$1; STAGE=$2; STRIDE=$3; WORKERS=$4; shift 4
REPO=${ICWM_REPO:?ICWM_REPO not set}
source "$REPO/slurm/site.env"
source "$REPO/slurm/activate.sh"
cd "$REPO"
export ICWM_GIT_COMMIT=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
[ "$WORKERS" -gt 1 ] && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "[job] $(date) host=$(hostname) system=$SYSTEM stage=$STAGE task=$TASK stride=$STRIDE restart=${SLURM_RESTART_COUNT:-0}"

if [ "$STAGE" = "analyze" ]; then
  CMD=(python -m icwm.cli analyze -c "$@")
else
  CMD=(python -m icwm.cli run "$STAGE" -c "$1" --task-id "$TASK" --task-stride "$STRIDE" --workers "$WORKERS")
fi
# Run Python as a direct child so that the signals trapped below reach it (not a wrapper shell).
GOT_SIGNAL=0
"${CMD[@]}" &
PID=$!
trap 'GOT_SIGNAL=1; kill -USR1 $PID 2>/dev/null' USR1
trap 'GOT_SIGNAL=1; kill -TERM $PID 2>/dev/null' TERM
wait $PID; RC=$?
# `wait` returns early (status > 128) when a trap fires; wait again for the child's real exit status
for _ in 1 2 3 4 5; do
  [ $GOT_SIGNAL -eq 1 ] || break
  wait $PID 2>/dev/null; R2=$?
  [ $R2 -eq 127 ] && break                 # already reaped: RC holds the real status
  RC=$R2
  kill -0 $PID 2>/dev/null || break
done

if [ $RC -eq 85 ] || { [ $RC -ne 0 ] && [ $GOT_SIGNAL -eq 1 ]; }; then
  if [ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUE" ]; then
    JOB=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}; JOB=${JOB:-$SLURM_JOB_ID}
    echo "[job] time limit or preemption: requeueing $JOB"
    scontrol requeue "$JOB"
    exit 0
  fi
  echo "[job] giving up after $MAX_REQUEUE requeues" >&2
fi
echo "[job] $(date) exit code $RC"
exit $RC
