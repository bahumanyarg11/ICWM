#!/bin/bash
# Submit the whole pipeline (or some stages) with job dependencies.
#
#   PROJECT=bbka slurm/submit.sh delta configs/reactor/main.yaml
#   PROJECT=bbka slurm/submit.sh delta configs/torax/main.yaml train eval      # only these stages
#   PROJECT=bbka slurm/submit.sh delta configs/sweeps/reactor_data_size.yaml
#   DRY_RUN=1 slurm/submit.sh delta configs/reactor/main.yaml                   # print sbatch lines only
#
# Dependency graph (afterok):
#   gen -> train -> eval --------------------------\
#   gen -> tasks -> oracle -> plan (also needs train) -> analyze
#                 \-> search (also needs train; CPU) -/
# Re-running is always safe: finished work is skipped, and stages with nothing left are not submitted.
set -euo pipefail
export SYSTEM=${1:?usage: submit.sh <delta|deltaai> <config.yaml> [stage ...]}
CONFIG=${2:?config file}
shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd)
export ICWM_REPO=$REPO
set +u                                   # module/conda shell functions are not `set -u` clean
source "$REPO/slurm/site.env"
[ "$PROJECT" = "CHANGE_ME" ] && { echo "Set PROJECT (in slurm/site.env or the environment)." >&2; exit 1; }
source "$REPO/slurm/activate.sh"
set -u
cd "$REPO"
ALL="gen train eval tasks oracle plan search analyze"
STAGES=${*:-$ALL}
NAME=$(basename "$(dirname "$CONFIG")")-$(basename "$CONFIG" .yaml)
LOGS=$ICWM_ROOT/logs/$NAME
mkdir -p "$LOGS"
declare -A JOB DEPS
DEPS=([gen]="" [train]="gen" [eval]="train" [tasks]="gen" [oracle]="tasks" [plan]="train oracle" [search]="train tasks"
      [analyze]="eval plan search")

for STAGE in $ALL; do
  case " $STAGES " in *" $STAGE "*) ;; *) continue ;; esac
  read -r _ KIND TIME CPUS MEM MAXARR <<<"$(echo "$STAGES_TABLE" | awk -v s="$STAGE" '$1==s')"
  if [ "$STAGE" = "analyze" ]; then N=1
  else
    N=$(python -m icwm.cli count "$STAGE" -c "$CONFIG")
    LEFT=$(python -m icwm.cli todo "$STAGE" -c "$CONFIG")
    if [ "$N" -eq 0 ] || [ -z "$LEFT" ]; then echo "[submit] $STAGE: nothing to do"; continue; fi
  fi
  STRIDE=$(( N < MAXARR ? N : MAXARR ))
  if [ "$KIND" = "gpu" ]; then
    RES="--account=$ACCOUNT_GPU --partition=$PARTITION_GPU $GPU_FLAGS --cpus-per-task=$CPUS_GPU --mem=$MEM_GPU"; WORKERS=1
  else
    RES="--account=$ACCOUNT_CPU --partition=$PARTITION_CPU --cpus-per-task=$CPUS --mem=$MEM"; WORKERS=$CPUS
    # stages that are a single process per unit gain nothing from a worker pool
    case "$STAGE" in tasks|analyze) WORKERS=1 ;; esac
  fi
  DEP=""
  for D in ${DEPS[$STAGE]}; do [ -n "${JOB[$D]:-}" ] && DEP="$DEP:${JOB[$D]}"; done
  [ -n "$DEP" ] && DEP="--dependency=afterok$DEP"
  CMD="sbatch --parsable --job-name=icwm-$NAME-$STAGE --time=$TIME $RES --array=0-$((STRIDE-1))%$ARRAY_THROTTLE \
       --output=$LOGS/$STAGE-%A_%a.out $DEP --export=ALL,ICWM_REPO=$REPO,PROJECT=$PROJECT \
       $REPO/slurm/job.sbatch $SYSTEM $STAGE $STRIDE $WORKERS $CONFIG"
  if [ -n "${DRY_RUN:-}" ]; then echo $CMD; JOB[$STAGE]="<$STAGE>"; continue; fi
  JOB[$STAGE]=$($CMD | cut -d';' -f1)
  echo "[submit] $STAGE: job ${JOB[$STAGE]} ($N units over $STRIDE array tasks, $KIND, $TIME)"
done
echo "[submit] logs: $LOGS    progress: python -m icwm.cli status -c $CONFIG"
