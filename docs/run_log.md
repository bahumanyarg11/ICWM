# ICWM 2027 Project Info & Experiment Run Log

Target venue: **ICWM 2027** (International Conference on World Models, [icwm.cc](https://icwm.cc/))  
Submission deadline: **22 December 2026 (AoE)** — 9 pages max (references & appendices excluded), single-blind, public immediately on OpenReview.  
Branch: `main` (Draft PR #1).

---

## 1. Team & Proposal Sign-Off (Decisions from Proposal Section 7)

| Item | Decision (28 Nov 2026) |
|---|---|
| **Direction for ICWM 2027** | Approved. |
| **Authors** | Bahumanya R G, Samrendra Roy, Kazuma Kobayashi, Prof. Syed Bahauddin Alam (open to additional lab members joining). |
| **Fission simulator (KOMODO / GPWR)** | KOMODO is not available; GPWR (3KeyMaster full-scope PWR on local Windows workstation `G:\GPWR_Package_v2`) has a verified Python API (`GPWRPlant`) and deterministic `snap`/`reset` at up to ~4x real-time (`set_fast_time(4)`), which is too slow for 10k training trajectories / CEM loops. **Main fission domain stays the validated 14-state lumped PWR ODE (`src/icwm/sims/reactor.py`).** GPWR is reserved as an optional post-main high-fidelity appendix verification (~10–20 counterfactual branches on Windows) if time permits after Delta/DeltaAI runs finish. |
| **Fusion simulator (TORAX)** | **TORAX 2.0.0** (`iterhybrid_rampup`, QLKNN transport, Newton-Raphson solver, 25 radial cells) via `src/icwm/sims/torax_sim.py`. |
| **Compute budget** | Approved up to 200+ GPU hours. Active NCSA balances verified on 28 Nov 2026: **10,571 CPU-h** on Delta (`bgeh-delta-cpu`) + **2,103 GH200 GPU-h** on DeltaAI (`bgeh-dtai-gh`). |

---

## 2. Verified 2026 Literature Check (Supplement to `docs/novelty_and_positioning.md` Section 9)

Checked on 28 Nov 2026 against primary arXiv/conference pages:

| Paper | Confirmed Scope | Overlap / Positioning |
|---|---|---|
| **ActTime** (`arXiv:2610.25764`) | Action-conditioned time-series world modeling across **building energy, traffic management, greenhouse climate, and inventory**. Evaluates factual prediction, intervention fidelity, offline decisions, and closed-loop planning; reports high model-ranking reversal rates. | **Zero domain overlap** with fusion/fission. Cite for ranking-reversal precedent; distinguish via stiff nonlinear PDE/ODE physics, hard safety constraints, exact regret decomposition, worst-case search, and planner-in-the-loop LTT guarantees. |
| **From Forecasting to Feedback** (`arXiv:2611.03690`) | Learned dynamics for closed-loop PPO magnetic control calibrated to **EXL-50U**. | **Not TORAX**; no exact counterfactual branching, no REE metric, no conformal fix. Cite as fusion motivation. |
| **Counterfactual World Models: JEPAs That Reason About "What If"** (`arXiv:2610.02860`) | Residual reuse in JEPAs to answer counterfactual queries under unobserved disturbances. | Different focus (latent JEPA inference under noise vs. multi-architecture physical simulator audit + planning). |
| **Calibrated for Which Policy?** (`arXiv:2610.35877`, Mittal & Gupta) | Weighted conformal calibration for fixed world models under policy intervention (verified in Lean 4). | Implemented as baseline (`cp_ens_weighted`). |
| **Pixels to Proofs** (`arXiv:2606.15594`, Nath et al.) | Parallel conformal robust MPC in latent world models. | Cited prior work on conformal MPC. |
| **Conformal Orbit-Valid Trust Horizons (HALT)** (`arXiv:2606.24946`, Wang) | Split-conformal trust horizons for equivariant world models. | Implemented as closed-loop baseline (`cp_ens_horizon`). |

---

## 3. Cluster Infrastructure & Environment Setup (Verified 28 Nov 2026)

Hybrid execution across **NCSA Delta** (x86_64 CPU) and **NCSA DeltaAI** (aarch64 GH200 GPU) over shared storage:

| Component | Value |
|---|---|
| **CPU cluster & account** | NCSA Delta (`dt-login03.delta.ncsa.illinois.edu`), `bgeh-delta-cpu` (**10,571 CPU-h** balance; Delta GPU `bhqp-delta-gpu` has 0 h left) |
| **GPU cluster & account** | NCSA DeltaAI (`gh-login01.delta.ncsa.illinois.edu`), `bgeh-dtai-gh` (**2,103 GH200 GPU-h** balance; also `bhqp-dtai-gh`: 97 h) |
| **Shared repo path** | `/projects/bgeh/sroy6/ICWM` (on `/projects/bgeh`: ~180 GB free) |
| **Shared data/results root (`ICWM_ROOT`)** | `/work/hdd/begc/sroy6/icwm` (~287 GB free; `/work/hdd/bgeh` is over hard quota at 1.178T / 1.074T and must not be used) |
| **Delta venv (x86_64)** | `/projects/bgeh/sroy6/icwm-venv-delta` — `miniforge3-python` (Python 3.12.11), `torch 2.15.0+cu132`, `jax 0.12.1`, `torax 2.0.0`, `fusion_surrogates 0.4.8` — **86/86 pytest passed (130.8s)** |
| **DeltaAI venv (aarch64 / GH200)** | `/projects/bgeh/sroy6/icwm-venv-deltaai` — `python/miniforge3_pytorch/2.10.0` (Python 3.12.9), `torch 2.10.0+cu129`, `jax 0.12.1` (CPU), `torax 2.0.0`, `fusion_surrogates 0.4.8` — **86/86 pytest passed (70.3s), `TORAX available: 1`** |
| **Stage split** | **Delta CPU:** `gen`, `tasks`, `oracle`, `search`, `analyze` · **DeltaAI GH200 GPU:** `train`, `eval`, `plan` (cross-architecture `TaskSet` snapshot import verified on `gh152` for both Reactor and TORAX) |

---

## 4. Code Fixes Verified Before Main Runs (Commit `3b090a3`)

1. **`configs/torax/pilot.yaml`:** Raised `n_traj: 200 -> 350` so reserving 25 calibration tasks does not exhaust all calibration trajectories before open-loop conformal fitting.
2. **`configs/torax/main.yaml`:** Lowered `rs_none` / `rs_cp_select` `population: 64 -> 32` so Proposition 3 needs >= 320 valid OOD calibration rollouts instead of 640 (preventing `q = inf`).
3. **`src/icwm/planning/run.py`:** Fixed `Predictor` and `run_plan` so native ensembles (`pe_mlp`, `pe_gru`) use their own 5 internal members in a single forward pass instead of loading all 5 seeds (25 -> 5 networks; ~5-6x faster planning and ~4x less VRAM).
4. **`src/icwm/utils/io.py`:** Guarded `signal.SIGUSR1` for Windows compatibility.
5. **Local RTX 5070 CUDA smoke test:** Full 8-stage `configs/smoke/reactor.yaml` passed on `device=cuda` with AMP (`81/81` non-TORAX pytest passed locally; GitHub Actions CI run `#46182148663` passed green in 40m43s on Linux + TORAX 2.0.0).

---

## 5. Measured Timings & Verification Results (Pilot — NOT Paper Results)

Verified end-to-end on DeltaAI GH200 node `gh152` (job `3691833`, `ghx4-interactive`) using data/tasks generated on Delta x86_64:

| Domain | Stage | Unit | Measured Wall Time (GH200 `gh152`) | Notes (Pilot Verification Only — `smoke: true`) |
|---|---|---|---|---|
| **Reactor pilot** | `train` | `pe_mlp` s0 (30k steps) | **101.9 s** (~625 steps/s) | `device=cuda`, `amp=True`, `best_val=0.00277` (step 29k) |
| **Reactor pilot** | `eval` | `pe_mlp` s0 (1,144 branches) | **1.3 s** | `forecast_nrmse=0.00326` vs. `cf_nrmse=0.05944` (**18.3x gap**) |
| **Reactor pilot** | `plan` | `pe_mlp` s0 (20 test / 30 cal tasks, 14 variants + MPC) | **33.4 s** (`n_members=5`) | `box` `J_true=0.245` vs. `none` `1.286`; `cp_ens_ltt` certified at 90% cov (`J_true=8.84` vs. `cp_const=147.5`) |
| **TORAX pilot** | `train` | `pe_mlp` s0 (30k steps) | **119.5 s** (~550 steps/s) | `device=cuda`, `amp=True`, `best_val=0.2185` (step 11k) |
| **TORAX pilot** | `eval` | `pe_mlp` s0 | **1.4 s** | Clean on GH200 |
| **TORAX pilot** | `plan` | `pe_mlp` s0 (10 test / 25 cal tasks, 8 TORAX replay workers) | **310.2 s** (~5.2 min) | **0.0% simulator failure** across all CEM variants; `cp_const_ltt` certified (100% cov); `box` `J_true=11.60` vs. `none` `17.16` |

Full JSON archive of these pilot verification outputs: [results/pilot_gh200_verify/summary.json](../results/pilot_gh200_verify/summary.json).

---

## 6. Main Dataset Provenance (Completed 28 Nov 2026 on NCSA Delta)

| Dataset | Shards | Trajectories | Valid Branches | Retried Traj | Dropped Branches | Sum Shard Time | Wall-Clock (25 x 16c) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`reactor_v1`** (`configs/reactor/main.yaml`) | 100 / 100 | 10,000 | 39,600 | 1 (0.01%) | 0 (0.00%) | 35,225 s | ~10 min |
| **`torax_v1`** (`configs/torax/main.yaml`) | 200 / 200 | 5,000 | 18,334 | 157 (3.14%) | 335 (1.79%) | 107,288 s | ~24 min |

---

## 7. Full Model Training Results (Completed 2026-11-30 / 12-01 on DeltaAI GH200s)

All **140 full 30k-step models** (`reactor/main` 45 + `torax/main` 50 + `sweeps/reactor_cf_training` 45) finished with **exit `0:0` and zero errors**, consuming only **~41 GH200 GPU-hours total** (`2,060 / 2,101` GH200 hours remaining). Full per-seed archive: [results/training_summary_2026-12-01.json](../results/training_summary_2026-12-01.json).

### Main Validation Forecast NRMSE (Mean ± SD over 5 Seeds)

| Architecture | Reactor Main (`40`-step val NRMSE) | Reactor GH200 Time | TORAX Main (`20`-step val NRMSE) | TORAX GH200 Time |
|---|---:|---:|---:|---:|
| `pe_gru` | **0.0016 ± 0.0001** | 18.5 min | 0.1679 ± 0.0005 | 16.1 min |
| `transformer` | 0.0022 ± 0.0002 | 4.8 min | 0.2268 ± 0.0535 | 5.3 min |
| `mlp_ms` | 0.0025 ± 0.0002 | 4.8 min | 0.1673 ± 0.0016 | 4.5 min |
| `pe_mlp` | 0.0032 ± 0.0001 | 1.8 min | 0.2568 ± 0.0214 | 2.0 min |
| `koopman` | 0.0038 ± 0.0008 | 3.6 min | 0.1704 ± 0.0018 | 3.7 min |
| `rssm` | 0.0053 ± 0.0003 | 52.3 min | **0.1662 ± 0.0005** | 41.6 min |
| `tno` | 0.0059 ± 0.0001 | 3.8 min | 0.2173 ± 0.0080 | 3.8 min |
| `fno` (spatial) | — | — | 0.1667 ± 0.0010 | 12.9 min |
| `linear` (DMDc) | 0.0602 ± 0.0000 | <1 s | 0.3099 ± 0.0000 | <1 s |
| `persistence` | 0.6197 ± 0.0000 | <1 s | 0.7357 ± 0.0000 | <1 s |

---

## 8. First Real Paper Results (`smoke: false`, `n_boot: 2000`, 5 Seeds — Partial Before `plan` Completes)

Generated on NCSA Delta (`24847340`) via `icwm analyze --allow-partial -c configs/reactor/main.yaml configs/torax/main.yaml configs/sweeps/reactor_cf_training.yaml` (`3m 30s`). All tables, vector PDF figures, and [results/manifest.json](../results/manifest.json) are archived in `results/`.

### 8.1 Bug Fix Found During `analyze`
- Actuator clipping in `src/icwm/data/generate.py` records continuous applied magnitudes (`mag`), which caused `np.unique(np.round(abs(mag), 3))` in `src/icwm/analysis/stats.py` to generate **1,248** dose-response groups per model on `reactor/main` (`938` single, `310` step) and **847** on `torax/main` instead of 4–5 levels (causing >30 min hangs and noisy `n=1` points in `fig_dose_response.pdf`).
- Fixed via `_magnitude_bins()` in `src/icwm/analysis/stats.py` (log-midpoint binning around dominant nominal levels labeled by mean applied size), sliced masking before `cluster_sums`, cached/vectorized `bootstrap` & `rank_agreement_bootstrap` in `src/icwm/eval/metrics.py`, `OPENBLAS_NUM_THREADS` in `slurm/job.sbatch`, and a regression test in `tests/test_metrics.py`.

### 8.2 Headline Rank-Reversal Results (`tab_rank.tex`)

| Comparison | Reactor Main (9 models) Kendall $\tau$ / Spearman $\rho$ | TORAX Main (10 models) Kendall $\tau$ / Spearman $\rho$ |
|---|---:|---:|
| Forecast vs. REE (`seq_train`, in-range) | **1.00** `[0.89, 1.00]` / **1.00** `[0.97, 1.00]` | **1.00** `[0.82, 1.00]` / **1.00** `[0.90, 1.00]` |
| Forecast vs. REE (`single`) | **0.61** `[0.56, 0.78]` / **0.73** `[0.65, 0.87]` | **0.56** `[0.29, 0.64]` / **0.72** `[0.39, 0.78]` |
| Forecast vs. REE (`step`) | **0.61** `[0.39, 0.78]` / **0.75** `[0.53, 0.92]` | **0.64** `[0.33, 0.73]` / **0.77** `[0.41, 0.81]` |
| Forecast vs. CF (`step`) | **0.61** `[0.44, 0.83]` / **0.75** `[0.55, 0.93]` | **0.33** `[0.02, 0.73]` / **0.47** `[-0.01, 0.81]` |
| Forecast vs. REE (`seq_ood`, out-of-range) | **0.50** `[0.22, 0.50]` / **0.57** `[0.33, 0.63]` | **0.42** `[0.20, 0.51]` / **0.62** `[0.32, 0.67]` |
| Forecast vs. CF (`seq_ood`, out-of-range) | **0.22** `[0.11, 0.44]` / **0.33** `[0.18, 0.50]` | **0.47** `[0.20, 0.51]` / **0.66** `[0.32, 0.67]` |

Key architecture reversals:
- **Reactor:** `Transformer` is #2 in held-out forecast (`0.00244`) yet worst among learned models in OOD sequence REE (`0.0504`, **4.0× worse** than `MLP (multi-step)` at `0.0126`) and Top-1 action ranking (`0.88` vs. `0.98` for Koopman/PE-GRU/RSSM/TNO).
- **TORAX:** `FNO` (spatial neural operator) ties for #2 in forecast (`0.207`), yet explodes on interventions (`REE single = 2.51`, `step = 1.73`, `seq_ood = 5.24` — >5× worse than ignoring the action).
- **Causality probe:** `TNO` (temporal neural operator) shows measurable acausal leakage (`0.031` Reactor, `0.092` TORAX), while every causal architecture measures `0.000`.

### 8.3 Worst-Case Adversarial Search Inside the Training Box (`tab_search.tex`)
- **Reactor (`40/40` complete, 512 rollouts/state, strictly inside training box):** Guided search finds errors **22×–139× larger** than random testing max (`PE-GRU`: typical `0.00127` → guided `0.380` [`69.6×`]; `Transformer`: `0.00212` → `0.412` [`74.4×`]; `MLP (multi-step)`: `0.00222` → `0.409` [`71.4×`]; `PE-MLP`: `0.00284` → `1.25` [`139×`]).
- **TORAX (partial `6/15` complete, 128 rollouts/state):** `PE-MLP`: typical `0.138` → guided `20.9` (`36.3×` random max); `Transformer`: `0.0642` → `7.67` (`55.6×` random max).

### 8.4 Counterfactual-Branch Training Sweep (`sweeps/tables/tab_sweep_reactor_cf_training.tex`)
- Adding counterfactual training branches (`with_branches`) reduces forecast variance (`Transformer`: `0.0206 -> 0.00264`, `PE-MLP`: `0.0689 -> 0.0147`), but leaves out-of-range counterfactual error (`CF out of range`) largely unchanged (`MLP`: `0.0142 -> 0.0141`, `Transformer`: `0.0652 -> 0.0606`, `TNO`: `0.0273 -> 0.0277`).

---

## 8b. TORAX v1 results are superseded — re-run needed (2 Dec 2026)

**Do not use `results/torax_main/` from 1 Dec.** Cause and fix are in `docs/decisions.md` D-06b: q on the
inner grid cells diverges in current holes (up to 4.9e6 in a regenerated sample), so one branch carried
99.9 % of the squared effect in the `single` category and every model showed REE = 1. The "FNO explodes on
interventions" reading in 8.2 rests on those numbers and should not be quoted. Reactor results are unaffected.

What changed in the code: the TORAX observation is now iota = 1/q on the grid (`sim.q_profile: iota`),
profile cells pinned by a boundary condition get a scale floor (`train.profile_std_floor: 0.05`), datasets
are renamed `torax_v2`, and the planning task tracks `iota` instead of `q`. Checked locally on macOS/arm64:
`tests/test_torax.py` 6/6 with TORAX 2.0.0, the other tests 84 passed. Not yet run: TORAX training,
planning or any Slurm job with the new observation.

To do on the clusters (nothing from v1 is reused; new paths are created automatically):
1. Cancel the queued/running v1 TORAX jobs: `torax/main` `plan` (`3691959`) and `search` (`24842253`),
   `sweeps/torax_data_size` (`3695031`, `3695033`, `3695034`), `sweeps/torax_planner_budget` (`3709037`).
2. Pilot first (catches anything the local check could not): the usual `configs/torax/pilot.yaml` pipeline.
3. Delta: `slurm/submit.sh delta configs/torax/main.yaml gen tasks oracle`
4. DeltaAI: `slurm/submit.sh deltaai configs/torax/main.yaml train eval plan`
5. Delta: `slurm/submit.sh delta configs/torax/main.yaml search analyze`
6. After `analyze`, check `effect_top1pct_share` per category in `results/manifest.json`; values near 1
   would mean a few branches still decide the numbers.
7. Resubmit the two TORAX sweeps.

## 9. Live Slurm Job Tracker (Last updated: 2026-12-01 15:05 CST)

| Domain | Stage | Cluster | Job ID | Units / Tasks | Status |
|---|---|---|---|---|---|
| `reactor/main` | `gen` / `tasks` / `oracle` | Delta | `24731297` / `324` / `325` | 100 / 1 / 25 | **DONE** |
| `reactor/main` | `train` / `eval` | DeltaAI | `3691792` / `3708298` | 45 / 45 | **DONE** |
| `reactor/main` | `search` | Delta (`cpu`) | `24842252` | 40 / 40 | **DONE** |
| `reactor/main` | `plan` | DeltaAI (`ghx4`) | `3691891` | 40 / 16 (3h) | **PENDING** (Priority — unblocked) |
| `torax/main` | `gen` / `tasks` / `oracle` | Delta | `24731326` / `351` / `355` | 200 / 1 / 4 | **DONE** |
| `torax/main` | `train` / `eval` | DeltaAI | `3691840` / `3708298` | 50 / 50 | **DONE** |
| `torax/main` | `search` | Delta (`cpu`) | `24842253` | 6 / 15 done (11 running) | **RUNNING** |
| `torax/main` | `plan` | DeltaAI (`ghx4`) | `3691959` | 45 / 16 (3h) | **PENDING** (Priority — unblocked) |
| `sweeps/reactor_cf_training` | `train` / `eval` | DeltaAI | `3695023` / `3708298` | 45 / 45 | **DONE** |
| `sweeps/reactor_cf_training` | `plan` | DeltaAI (`ghx4`) | `3695025` | 45 / 16 | **PENDING** (Priority — unblocked) |
| `sweeps/reactor_data_size` | `train` → `eval` + `plan` | DeltaAI (`ghx4`) | `3695026` → `027` + `028` | 15/60 done (n7000 reused) | **PENDING** (Priority — unblocked) |
| `sweeps/reactor_calibration` | `plan` | DeltaAI (`ghx4`) | `3695029` | 105 / 16 | **PENDING** (Priority — unblocked) |
| `sweeps/reactor_horizon` | `tasks` → `oracle` | Delta (`cpu`) | `24842348` → `24842350` | 3/4 tasks, 25/100 oracle | **PENDING** |
| `sweeps/reactor_horizon` | `plan` | DeltaAI (`ghx4`) | `3695030` | 60 / 16 | **PENDING** (Priority — unblocked) |
| `sweeps/reactor_partial_obs` | `gen` / `tasks` → `oracle` | Delta (`cpu`) | `24842353` (oracle) | 140/140 gen, 2/2 tasks, 25/50 oracle | **PENDING** (unblocked) |
| `sweeps/reactor_partial_obs` | `train` → `eval` | DeltaAI (`ghx4`) | `3709029` → `3709032` | 18/36 done (full reused) | **PENDING** |
| `sweeps/reactor_planner_budget` | `plan` | DeltaAI (`ghx4`) | `3709036` | 75 / 16 | **PENDING** |
| `sweeps/torax_planner_budget` | `plan` | DeltaAI (`ghx4`) | `3709037` | 45 / 16 | **PENDING** |
| `sweeps/reactor_model_size` | `train` → `eval` → `plan` | DeltaAI (`ghx4`) | `3709038` → `039` → `040` | 39 / 39 / 45 | **PENDING** |
| `sweeps/torax_data_size` | `train` → `eval` + `plan` | DeltaAI (`ghx4`) | `3695031` → `033` + `034` | 15/45 done (n3500 reused) | **PENDING** (Priority — unblocked) |

### Next stages after DeltaAI `plan` + sweep jobs complete
1. Submit `sweeps/reactor_partial_obs` `plan` on DeltaAI once `oracle` (`24842353`) finishes.
2. Re-run full `icwm analyze` (without `--allow-partial`) across `configs/reactor/main.yaml`, `configs/torax/main.yaml`, and all completed `configs/sweeps/*.yaml` to add `tab_planning`, `tab_fix`, `tab_coverage`, `tab_mpc`, `fig_exploitation`, `fig_fix`, `fig_coverage`, and full `torax/main` `tab_search`.
3. Update `results/` and `docs/run_log.md` and push final paper tables/figures to GitHub.
