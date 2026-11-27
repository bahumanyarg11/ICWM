# ICWM: do physical world models get interventions right?

Code for the ICWM 2027 submission *"Do physical world models get interventions right? Exact counterfactual
tests on fusion and fission simulators"* (deadline 22 December 2026 AoE).
Proposal: [docs/icwm_proposal.pdf](docs/icwm_proposal.pdf).

**This README is the runbook for running the experiments on NCSA Delta.** Follow sections 1 to 6 in order.
Nothing in this repository is a result yet: no experiment has been run at scale.

| Read this | For |
|---|---|
| [docs/novelty_and_positioning.md](docs/novelty_and_positioning.md) | literature check, formal metric definitions, regret decomposition, coverage guarantees, reviewer attack points |
| [docs/decisions.md](docs/decisions.md) | every choice made without the author, with its reason |
| [docs/compute_budget.md](docs/compute_budget.md) | cost estimate per stage (to be replaced by pilot timings) |

## What the pipeline does

Two simulators that can be re-run exactly from any saved state: **TORAX** (tokamak core transport, pinned
to 2.0.0) and our own **fission reactor model** (point kinetics, iodine/xenon, lumped thermal hydraulics).
For each, world models are trained on random action programmes and then tested against the simulator:

| Stage | What it does | Runs on |
|---|---|---|
| `gen` | random action programmes plus counterfactual branches from saved states, in shards | CPU |
| `train` | persistence, linear DMDc, multi-step MLP, deep Koopman, probabilistic ensembles (MLP, GRU), RSSM, transformer, neural operators | GPU |
| `eval` | forecast error, counterfactual error, relative effect error, direction and size of the response, action ranking | GPU |
| `tasks` | control tasks: exact start states and references, cached | CPU |
| `oracle` | reference plans found with the simulator itself | CPU |
| `plan` | plan inside each model, replay in the simulator; exploitation gap; pessimism baselines; conformal tubes with coverage checks | GPU |
| `search` | worst-case search for each model's largest error against random testing | CPU |
| `analyze` | every table (LaTeX), every figure (PDF) and `manifest.json` | CPU |

Every stage is a list of independent *units* (a shard, a model-seed pair, ...). A finished unit leaves a
marker file and is skipped on re-run, so every command below is safe to repeat.

## 1. Set up (once, on a Delta login node)

```bash
git clone git@github.com:bahumanyarg11/ICWM.git
```

```bash
cd ICWM
```

Find your allocation's four-letter project code:

```bash
accounts
```

Build the environment. This creates a virtual environment under `/projects/<PROJECT>/$USER`, installs
PyTorch, the pinned TORAX and this package, and runs the unit tests (about a minute):

```bash
PROJECT=bbka bash slurm/setup_env_delta.sh
```

Replace `bbka` with your code here and in every command below, or set `PROJECT` once in
[slurm/site.env](slurm/site.env). That file is the only place with accounts, partitions, paths, time
limits and array sizes. Results go to `/work/hdd/<PROJECT>/$USER/icwm` (`ICWM_ROOT`).

If `module load` fails in the setup script, run `module spider miniforge` and put the name it shows into
`PYTHON_MODULE` in `slurm/site.env`.

## 2. Check the plumbing (15 minutes, one CPU node, no GPU)

```bash
srun --account=bbka-delta-cpu --partition=cpu-interactive --cpus-per-task=8 --mem=16g --time=00:45:00 --pty bash
```

```bash
export SYSTEM=delta PROJECT=bbka && source slurm/site.env && source slurm/activate.sh
```

```bash
ICWM_ROOT=$ICWM_ROOT/smoke scripts/smoke.sh torax
```

This runs both domains end to end at toy scale and ends with `Smoke pipeline passed`. **Its numbers are
plumbing checks, not results**; its tables and figures are stamped "SMOKE TEST".

## 3. Pilot (measures real timings before spending the allocation)

The pilot configs use the same per-unit sizes as the full runs (shard size, training steps, model sizes,
planner budget) with few units. Submit both:

```bash
PROJECT=bbka slurm/submit.sh delta configs/reactor/pilot.yaml
```

```bash
PROJECT=bbka slurm/submit.sh delta configs/torax/pilot.yaml
```

Watch progress (from a shell where the environment is activated as in step 2):

```bash
python -m icwm.cli status -c configs/reactor/pilot.yaml
```

When both are done, print measured hours per stage projected onto the full runs:

```bash
python scripts/timings.py --pilot configs/reactor/pilot.yaml --full configs/reactor/main.yaml
```

```bash
python scripts/timings.py --pilot configs/torax/pilot.yaml --full configs/torax/main.yaml
```

Then:
1. put the numbers into [docs/compute_budget.md](docs/compute_budget.md) in place of the estimates;
2. adjust the time limits in the `STAGES_TABLE` of `slurm/site.env` (a unit should fit in a third of its limit);
3. if the total is over budget, use the trimmed configs in section 5.

The pilot is also the first run of the GPU code paths and of the Slurm scripts (see "What is not verified").
Look at one training log (`$ICWM_ROOT/logs/reactor-pilot/train-*.out`): validation error should fall, and
`DONE.json` in a model directory (`$ICWM_ROOT/models/...`) should say `"device": "cuda"`.

## 4. Full pipeline

```bash
PROJECT=bbka slurm/submit.sh delta configs/reactor/main.yaml
```

```bash
PROJECT=bbka slurm/submit.sh delta configs/torax/main.yaml
```

Each call submits all stages as Slurm arrays with `afterok` dependencies:

```
gen -> train -> eval ------------------------\
gen -> tasks -> oracle -> plan (needs train) --> analyze
              \-> search (needs train) ------/
```

Then the ablation sweeps (they reuse the main runs' data and, where training is unchanged, their models, so
submit them after the main runs have at least finished `gen`):

```bash
for s in configs/sweeps/*.yaml; do PROJECT=bbka slurm/submit.sh delta $s; done
```

| Sweep file | Ablation |
|---|---|
| `reactor_data_size`, `torax_data_size` | training-set size |
| `reactor_model_size` | model size |
| `reactor_horizon` | planning horizon (error growth over prediction horizon is in the main run) |
| `reactor_cf_training` | with / without counterfactual branches in training, at matched simulated transitions |
| `reactor_planner_budget`, `torax_planner_budget` | planner budget and planner type (CEM, MPPI) |
| `reactor_calibration` | conformal variants, level, calibration-set size |
| `reactor_partial_obs` | hidden state (only plant instrumentation observed) |
| (main run) | intervention magnitude and distance from the training action distribution |

Useful options: `DRY_RUN=1 slurm/submit.sh ...` prints the `sbatch` lines without submitting;
`slurm/submit.sh delta <config> train eval` submits only those stages.

**The decision point of the proposal** (do counterfactual scores rank models differently from forecast
scores?) is `tables/tab_rank.tex`: rank agreement with a bootstrap interval. It needs only `gen`, `train`,
`eval`:

```bash
python -m icwm.cli analyze -c configs/reactor/main.yaml --allow-partial
```

## 5. If compute or time runs short

One domain, three learned models, three seeds, about half the cost:

```bash
PROJECT=bbka slurm/submit.sh delta configs/reactor/trimmed.yaml
```

`configs/torax/trimmed.yaml` is the fusion equivalent. Sweeps to drop first are listed in
`docs/compute_budget.md`.

## 6. Tables, figures, manifest

One command regenerates everything from whatever has finished (activate the environment first):

```bash
python -m icwm.cli analyze -c configs/reactor/main.yaml configs/torax/main.yaml configs/sweeps/*.yaml
```

Output in `$ICWM_ROOT/results/`:

```
manifest.json                       every number with its confidence interval, config hash, git commit
reactor_main/tables/*.tex           torax_main/tables/*.tex
reactor_main/figures/*.pdf          torax_main/figures/*.pdf
sweeps/tables/tab_sweep_*.tex       sweeps/figures/fig_sweep_*.pdf
```

| File | Content |
|---|---|
| `tab_models`, `tab_models_detail` | forecast error; relative effect error, counterfactual error, gain, direction per intervention type |
| `tab_rank` | rank agreement between forecast, counterfactual and planning scores (the decision point) |
| `tab_planning` | predicted vs. true objective of model-found plans; regret = gap - bias + opt |
| `tab_fix`, `tab_fix_per_model` | every planner variant: regret, recovered fraction, violations, coverage |
| `tab_coverage` | tube coverage on random programmes (in / out of range) and on the planner's own plans |
| `tab_search` | worst-case search vs. random testing |
| `tab_mpc`, `tab_compute` | closed-loop control; measured training time, causality probe, action ranking |
| `fig_forecast_vs_effect`, `fig_error_growth`, `fig_dose_response`, `fig_distance`, `fig_effect_scatter` | counterfactual results |
| `fig_exploitation`, `fig_fix`, `fig_coverage`, `fig_search` | planning, the fix, coverage, search |

No number in the paper should be typed by hand: take it from `manifest.json` or `\input` the table.
Add `--allow-partial` to analyse while jobs are still running.

## Resuming and failures

- **Re-submit.** Any `slurm/submit.sh` call can be repeated at any time. Finished units are skipped; stages
  with nothing left are not submitted.
- **Time limits and preemption.** Jobs get SIGUSR1 three minutes before their limit. Training writes a
  checkpoint (`last.pt`, also every 500 steps) and the job requeues itself, continuing with exactly the
  batches it would have seen; other stages requeue and skip what is done. After `MAX_REQUEUE` (6) requeues a
  job stops. This makes `PARTITION_CPU=cpu-preempt` / `PARTITION_GPU=gpuA40x4-preempt` (half price) usable.
- **A failed array task blocks the stages after it** (`squeue` shows `DependencyNeverSatisfied`). Read
  `$ICWM_ROOT/logs/<config>/<stage>-<job>_<task>.out`, fix the cause, `scancel` the blocked jobs, re-run
  `slurm/submit.sh`.
- **Status:** `python -m icwm.cli status -c <config>` prints completed / total units per stage.
- **"holds partial results of a different configuration":** a planning or search directory was started with
  other settings. Change `name:` in the config or delete the directory named in the message.
- **Provenance:** each model directory has `run.json` (full config, git commit, seed, host, Slurm ids) and
  `log.jsonl`; each shard has a log with timing and dropped-branch counts.

## Running without Slurm

Everything the launchers do is `python -m icwm.cli run <stage> -c <config>`:

```bash
pip install -e ".[torax,dev]"
```

```bash
pytest -q
```

```bash
scripts/smoke.sh torax
```

`python -m icwm.cli run gen -c configs/reactor/main.yaml --workers 16` runs a stage on one machine;
`key=value` arguments override config entries (`train.steps=1000`).

## DeltaAI

DeltaAI is ARM (aarch64, GH200) and has no CPU partition; Delta is the recommended system for the whole
pipeline. To train there anyway: `PROJECT=bbka bash slurm/setup_env_deltaai.sh`, then
`slurm/submit.sh deltaai <config> train eval`, with `ICWM_ROOT` on a filesystem both systems see. The setup
script reports whether TORAX installs on aarch64; if it does not, keep `gen`, `tasks`, `oracle`, `plan` and
`search` of the fusion domain on Delta. Do not mix systems within the simulator-facing stages of one config:
bit-exact replay is only guaranteed on one architecture.

## What is verified, and what is not

**Verified on the machine this was written on (4 CPU cores, no GPU, Python 3.13):**

- 86 unit tests pass (5 of them need TORAX): reactor physics against analytic results (inhour equation, prompt jump, xenon peak,
  energy balance) and an independent stiff solver; bit-for-bit branching for the reactor and TORAX; split
  leakage; metrics with known answers; conformal coverage on synthetic data; planner against a known
  optimum; time alignment end to end using a linear system that the linear model represents exactly;
  bit-compatible training resume after an interruption.
- TORAX 2.0.0 installs from PyPI and runs here; snapshot, restore and replay are bit-for-bit identical.
- The smoke pipeline (`scripts/smoke.sh torax`) runs both domains from data generation to figures
  (14 minutes on 4 cores here; about 45 minutes on a GitHub-hosted runner, where CI runs it on every push).
- A local learning check (320 reactor trajectories, 2,500 training steps on CPU, one seed): every
  architecture reaches a validation rollout error of 0.02-0.04 against 0.60 for persistence, so the models
  and training loop do learn. This is a plumbing check at toy scale, not a result.
- The Slurm job wrapper's checkpoint-and-requeue logic, with a stand-in for `scontrol`, and the submit
  driver in dry-run mode.

**Not verified. Treat the first run of each as a test:**

1. **Anything on a GPU.** Mixed precision, device placement and memory at full planner batch sizes have
   never executed. If planning runs out of memory, lower `plan.rollout_chunk`. `train.compile: true`
   (torch.compile) is untested and off.
2. **The Slurm scripts on a real cluster.** Partition and account names, module names, memory flags and
   `scontrol requeue` from inside a job follow the NCSA documentation as found through web search in
   November 2026; the documentation site itself could not be opened from the build machine. Not confirmed:
   the Python module name on Delta (`miniforge3-python`), whether Delta still wants `--constraint=scratch`,
   job-array size limits, whether compute nodes can reach PyPI (the setup script runs on a login node).
3. **DeltaAI entirely**, in particular TORAX/JAX on aarch64 and CPU-only jobs on `ghx4`.
4. **TORAX at scale.** About 2,000 control intervals were simulated here. Failure rates of the solver on
   wide-range programmes over 700k intervals are unknown; failures are retried or dropped and counted in
   the shard logs. Check `n_branches_dropped` and `n_retried` after the pilot.
5. **All compute numbers involving a GPU** (docs/compute_budget.md).
6. **The task designs at scale.** Constraint limits were set from a 24-trajectory TORAX sample and a small
   reactor sample so that they are active on some tasks; confirm with the pilot that the oracle's violation
   rate is near zero and that planners are not trivially perfect (`tab_planning`).
7. **The literature check** was done from search snippets, not by reading the papers; arXiv and the
   conference site were unreachable. See section 9 of the novelty note for what to re-read.
8. **KOMODO** is a documented stub, not an adapter.

## Repository layout

```
src/icwm/
  sims/        base interface, reactor.py, torax_sim.py, toy.py (tests), komodo.py (stub)
  data/        generate.py (programmes, branches, shards), dataset.py (splits, normaliser, windows)
  models/      nets.py (all architectures), train.py (shared loop), base.py
  eval/        metrics.py (definitions, bootstrap, rank agreement), counterfactual.py (stage)
  planning/    planner.py (CEM, MPPI), tasks.py (cost, constraints), run.py (tasks, oracle, plan stages)
  conformal/   core.py (quantiles, tubes, selection adjustment, Learn-then-Test)
  search/      run.py (worst-case search)
  analysis/    load.py, stats.py (every number), report.py (tables, figures, manifest)
  pipeline.py  stage -> units          cli.py  command line          paths.py  where artefacts live
configs/       reactor/, torax/ (main, pilot, trimmed), sweeps/, smoke/
slurm/         site.env, submit.sh, job.sbatch, setup_env_delta.sh, setup_env_deltaai.sh, activate.sh
scripts/       smoke.sh, timings.py
tests/         unit and end-to-end tests
```

## Rules for results

Smoke and pilot outputs are never results. A number goes into the paper only from a `manifest.json` whose
`smoke` field is `false`. Report the dropped-branch and retry counts, and the unverified items above that
remain unverified at submission.
