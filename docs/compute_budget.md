# Compute budget

**Status: estimates.** CPU numbers are extrapolated from timings measured on the 4-core, CPU-only machine
the code was written on (Delta's EPYC 7763 cores should be comparable or faster per core). **No GPU
timing has been measured**: every GPU number below is an order-of-magnitude guess from model size and
must be replaced by the pilot (README, step 3). `scripts/timings.py` prints the replacement table.

## Measured here (CPU)

| Quantity | Value |
|---|---|
| Reactor, one control interval (60 ROS2 sub-steps), single state | 5.5 ms |
| Reactor, one control interval for a batch of 256 states | 0.10 s |
| TORAX, one control interval (Newton-Raphson, QLKNN, 25 cells) | 0.10 s (training programmes), 0.14 s (wide-range programmes) |
| TORAX, compile per process | about 25 s (about 9 s with the persistent JAX cache) |
| TORAX, 3 worker processes on 4 cores | about 0.13 s per interval each |

## Main runs

Unit counts are `icwm count <stage> -c <config>`; an hour of CPU means one core.

| Stage | Reactor (`configs/reactor/main.yaml`) | TORAX (`configs/torax/main.yaml`) | Resource |
|---|---|---|---|
| gen | 10,000 trajectories, about 3.4 M intervals: **6 h** | 5,000 trajectories, about 0.7 M intervals: **25-35 h** | CPU |
| train | 9 models x 5 seeds, 30k steps: **5-10 h** (guess) | 10 models x 5 seeds: **8-15 h** (guess) | GPU |
| eval | 45 units, minutes each: **< 1 h** (guess) | **< 1 h** (guess) | GPU |
| tasks | 500 task states: **0.2 h** | 200 task states + reference programmes: **0.5-1 h** | CPU |
| oracle | 250 tasks x CEM 256 x 25 in the simulator: **5-6 h** | reference programme replay: **0.1 h** | CPU |
| plan | 8 models x 5 seeds, about 35 planner runs each: **10-25 h** (guess) | 9 x 5: **15-30 h** GPU (guess) plus about 2 core-hours of replay per unit on the job's own cores | GPU |
| search | 40 units x 40 states x 2,048 rollouts: **15-20 h** | 15 units x 10 states x 512 rollouts x 20 intervals: **50-60 h** | CPU |
| analyze | minutes | minutes | CPU |
| **Total** | **about 30 CPU-h, 15-35 GPU-h** | **about 80-100 CPU-h, 25-45 GPU-h** | |

## Sweeps

Each reactor sweep trains at most five models x three seeds per variant and plans with two variants.
Variants that do not change training reuse the main run's models; task sets and oracles are shared where
the task is unchanged.

| Sweep | New training | Planning units | GPU-h (guess) |
|---|---|---|---|
| reactor_data_size | 3 variants x 15 | 60 | 8-15 |
| reactor_model_size | 2 variants x 12 | 45 | 6-12 |
| reactor_horizon | none | 60 (plus 3 new oracles, 15 CPU-h) | 4-8 |
| reactor_cf_training | 3 variants x 15 | 45 | 8-15 |
| reactor_planner_budget | none | 75 | 6-15 |
| reactor_calibration | none | 105 | 8-15 |
| reactor_partial_obs | 1 variant x 18 (plus 2 CPU-h of data) | 36 | 5-10 |
| torax_data_size | 2 variants x 15 | 45 | 8-15 |
| torax_planner_budget | none | 45 | 5-12 |
| **Total** | | | **about 60-115** |

**Everything: about 100-200 GPU-hours and 150-250 CPU-hours**, against the proposal's 50-150 GPU-hours and
"a few hundred" CPU-hours. On `gpuA40x4` (charge factor 0.5) that is 50-100 service units of GPU time.
If the pilot shows the upper end, drop sweeps in this order: `torax_planner_budget`, `reactor_model_size`,
`reactor_partial_obs`.

## Trimmed fallback ("one domain, three models")

`configs/reactor/trimmed.yaml`: persistence, DMDc, probabilistic-ensemble MLP, transformer, neural operator;
three seeds; six planner variants; 150 tasks. Reuses the main dataset. **About 20 CPU-h and 6-15 GPU-h**
(guess), i.e. well under half of the reactor main run plus sweeps. `configs/torax/trimmed.yaml` is the
equivalent for the fusion domain (2,000 trajectories: about 12 CPU-h of data, 5-12 GPU-h).

## Where the estimates are weakest

1. Training throughput on the GPU (nothing measured).
2. Planning with recurrent models and the RSSM at 128k parallel rollouts (memory may force a smaller
   `plan.rollout_chunk`; the transformer uses a key/value cache and should be cheap).
3. TORAX failure rate on wide-range programmes at scale: each failing interval can cost up to about 15 s.
   None failed in 16 pilot episodes here, but the prototype saw failures with rougher programmes.
