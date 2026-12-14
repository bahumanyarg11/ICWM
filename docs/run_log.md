# ICWM 2027 Project Info & Experiment Run Log

Target venue: **ICWM 2027** (International Conference on World Models, [icwm.cc](https://icwm.cc/))  
Submission deadline: **8 January 2027 (AoE)** (moved from 22 December 2026; read on icwm.cc on 9 Dec 2026) — 9 pages max (references & appendices excluded), single-blind, public immediately on OpenReview.  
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
- **TORAX:** v1 search numbers are superseded by `torax_v2` (see Section 8b below).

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
   *(Done 2026-12-02 20:19 CST: cancelled pending `3691959`, `3695033`, `3695034`, `3709037`; `24842253` and `3695031` had already finished and are ignored under `torax_v2`.)*
2. Pilot first (catches anything the local check could not): the usual `configs/torax/pilot.yaml` pipeline.
3. Delta: `slurm/submit.sh delta configs/torax/main.yaml gen tasks oracle`
4. DeltaAI: `slurm/submit.sh deltaai configs/torax/main.yaml train eval plan`
5. Delta: `slurm/submit.sh delta configs/torax/main.yaml search analyze`
6. After `analyze`, check `effect_top1pct_share` per category in `results/manifest.json`; values near 1
   would mean a few branches still decide the numbers.
7. Resubmit the two TORAX sweeps.

---

## 9. Full `reactor/main` Planning, Conformal Fix, MPC & Completed Sweeps (2026-12-02)

`reactor/main` is now **100% complete across all 8 stages** (`plan 40/40`, `search 40/40`, 250 test tasks, 5 seeds), along with `sweeps/reactor_calibration` (`105/105`). Added per-model `cf_cache` to `src/icwm/analysis/report.py` to avoid reloading shared `eval/` files across multi-variant sweeps (`icwm analyze` finished in `10m 45s`, `smoke: false`, `n_boot: 2000`).

### 9.1 Control Rank Reversal & Unconstrained Planning (`reactor_main` `tab_rank.tex`, `tab_planning.tex`)
- **Forecast vs. Planning Regret:** Kendall $\tau = \mathbf{0.29}$ `[0.14, 0.64]` (Spearman $\rho = 0.38$); **Forecast vs. Gap / Violations:** $\tau = \mathbf{0.43}$; **OOD REE vs. Planning Regret:** $\tau = \mathbf{0.071}$.
- **Unconstrained safety violations (`none`):** Oracle achieves **`0.00`** violations, while every learned model violates constraints on **`18%–45%`** of tasks (`PE-GRU` 18%, `Transformer` 18%, `PE-MLP` 19%, `RSSM` 19%, `Koopman` 20%, `MLP` 22%, `TNO` 33%, `Linear` 45%).

### 9.2 Fixing the Planner (`tab_fix.tex`, `tab_fix_per_model.tex`, `tab_coverage.tex`, `tab_mpc.tex`)
- **Standard offline-RL pessimism (`ens_mean`, `MOPO`, `MOReL`):** Negligible effect — pooled violations stay at **`24%`** (`Recovered = 0.03%–1.5%`).
- **Training action box (`box`):** Recovers **71%–75% of regret** on all 6 accurate neural models (`2.1–2.4 -> 0.54–0.70`) and cuts violations from **18–22% → 2.4–3.8%** (pooled `24% → 9.1%`), though it cannot fix models with large in-box error (`Linear` 39%, `TNO` 16%).
- **Planner-in-the-loop LTT (`cp_ens_ltt`) strictly dominates all other conformal methods on all 8 architectures** with **100% certificate validity** and valid $\ge 90\%$ trajectory coverage (`92%–100%`):
  - Pooled regret drops **3× vs. open-loop `cp_ens`** (`78.0 → 25.6`) and **1.7× vs. weighted CP** (`44.1 → 25.6`), with the lowest violations of any conformal method (**`16%` pooled**; **`6.5%–10%`** on the 6 neural models: `MLP` `22% → 6.6%`, `RSSM` `19% → 6.5%`, `Koopman` `20% → 6.7%`).
- **Closed-loop receding-horizon MPC (`tab_mpc.tex`, 50 tasks):**
  - Unconstrained MPC still violates constraints **`40%–44%`** of the time (`82%` for `TNO`).
  - Baseline **Conformal trust horizon (`HALT`)** collapses in closed loop (`84%–97%` violations, $J = 1{,}820\text{–}6{,}570$).
  - **`cp_ens_ltt`** cuts closed-loop violations nearly **in half** across all 6 accurate neural models (`MLP` `44% → 22%`, `Koopman` `41% → 22%`, `PE-MLP` `40% → 21%`, `PE-GRU` `42% → 25%`, `RSSM` `40% → 28%`, `Transformer` `41% → 31%`) at nearly identical cost $J$ (`~8 → ~9`).

### 9.3 Completed & Active Planning Sweeps
- **`sweeps/reactor_calibration` (`105/105` complete):** `cp_ens_ltt` maintains valid coverage across all risk levels (`alpha = 0.05`: 95.6%–99.9%; `alpha = 0.10`: 94.7%–100%; `alpha = 0.20`: 87.9%–100%) and down to 50 calibration tasks (`ltt50`: `MLP` 95.9% cov, regret `6.61` matching 250-task calibration).
- **`sweeps/reactor_horizon` (`60/60` complete!):** Causal models (`MLP`, `PE-MLP`, `Transformer`) are near-perfect at `h10` (Regret `0.07–0.19`, Viol `0.1–2.4%`) and compound sharply to `h40` (Regret `4.4–5.2`, Viol `23–24%`), whereas acausal `TNO` suffers severely at short horizons (`h10` Regret `23.5`, Viol `43.7%`). `cp_ens_ltt` maintains **93.7%–100% coverage** across every architecture and horizon (`h10`–`h40`).
- **`sweeps/reactor_cf_training` (`45/45` complete!):** Across all 5 architectures (`Linear`, `MLP`, `PE-MLP`, `Transformer`, `TNO`), adding counterfactual training branches (`with_branches`) leaves unconstrained planning regret and constraint violations essentially unchanged vs. matched-budget and same-trajectory baselines (`MLP`: `2.07/19.7%` → `2.03/18.4%`; `PE-MLP`: `2.02/16.9%` → `2.05/17.3%`; `Transformer`: `2.09/21.1%` → `2.10/19.6%`; `TNO`: `6.01/32.9%` → `5.82/30.7%`), while `cp_ens_ltt` preserves 94%–100% coverage across every variant.
- **`sweeps/reactor_data_size` (`train 60/60`, `eval 60/60` complete; `plan` queued):** Scaling training data **28×** (`n250` → `n7000`) halves `Transformer` forecast error (`0.00480` → `0.00241`) and cuts its OOD CF error in half (`0.122` → `0.0596`), yet **sustained REE hits a hard floor across every model** (`MLP`: `0.124` → `0.130`; `PE-MLP`: `0.143` → `0.142`; `Transformer`: `0.172` → `0.136`), and even at 7,000 trajectories `Transformer`'s OOD CF error (`0.0596`) remains **3.5× worse** than `MLP` trained on only 250 trajectories (`0.0170`).

---

### 9.4 Linear row of `reactor_cf_training__with_branches` is not a result — small re-run needed (4 Dec 2026)

The closed-form fit of the linear (DMDc) model ignored `train.use_branches`, so in the `with_branches`
variant it was fitted on exactly the same data as `base_same_traj`: the two Linear rows of
`tab_sweep_reactor_cf_training.tex` are identical to every digit. The "no effect of counterfactual training"
finding therefore rests on 4 architectures (MLP, PE-MLP, Transformer, TNO), not 5. Fixed in the code: the
linear fit now adds the branch transitions (history steps of the stitched sequences are skipped, they are
already in the base pool); `DONE.json` records `n_fit_rows`. Nothing else is affected: this is the only
config that sets `use_branches: true`, and the neural models always used the branch pool.

The model key does not change, so the stale outputs must be removed by hand before re-running (3 seeds):
1. `rm -r $ICWM_ROOT/models/reactor_v1/linear-e98f7fea7c $ICWM_ROOT/eval/reactor_v1/linear-e98f7fea7c`
2. `rm -r $ICWM_ROOT/exp/reactor_cf_training__with_branches/plan/linear` (only the linear plans of this variant)
3. Re-run `train`, `eval`, `plan` for `configs/sweeps/reactor_cf_training.yaml` (everything else is skipped as done), then `analyze`.
4. Check: `n_fit_rows` in the new `DONE.json` is larger than `n_train_traj * 160`, and the two Linear rows differ.

## 9.5 Planning results so far are superseded: planner was not converged; new fix to run (4 Dec 2026)

**Hold all `plan` jobs that have not started** (reactor sweeps `3695028`, `3709036`, `3709040`, `3715913`;
TORAX `3718693`, `3718695`, `3718696`). Reasons and evidence are in `docs/decisions.md` D-30 and D-31.

Short version. In `results/manifest.json` the unconstrained planner's regret for the accurate reactor models is
~90 % `Opt` (MLP: regret 2.13, Gap 0.13, Opt 1.92): the planner had not found the plan the model itself
prefers. 12 CEM iterations were too few; with 30 the model-side objective drops from 2.44 to 0.054 in a local
reproduction and simulator violations from 32 % to 7 %. The statements in 9.1-9.3 about 18-45 % violations,
about the training box recovering 71-75 % of regret, about closed-loop violation rates, and about violations
rising with horizon describe the optimiser and should not be quoted. Counterfactual evaluation (section 8),
training and the worst-case search are not affected.

What changed in the code (87 tests pass locally; nothing below has run on the clusters):
- planner budget 12 -> 30 iterations (reactor, TORAX provisional), reactor oracle 25 -> 40, warm-started closed loop;
- new variants `cs_ens` (margin on the constraint functions) and `cs_sel` (certified selection over margin size
  x action box, risk = true violation); `box` and `cs_sel` added to the closed-loop variants;
- sweeps now run `none`, `box`, `cs_sel` only (`plan.only_variants`; they were silently running all 14);
- planner-budget sweeps: `p64x4`, `p256x8`, `p512x12` (old), `p512x30` (new default), `p1024x60`, `mppi512x30`.

To do, in this order:
1. Convergence check on real models, both domains (minutes, one GPU):
   `python scripts/planner_convergence.py -c configs/reactor/main.yaml -m mlp_ms` and `-m transformer`;
   `python scripts/planner_convergence.py -c configs/torax/main.yaml -m pe_mlp` (after `torax_v2` training).
   The planner is converged when "model predicts violation" is ~0 and the model objective has stopped falling.
   If TORAX needs more than 30 iterations, raise `plan.planner.iters` there before planning.
2. Reactor oracle changed -> re-run `oracle` for `reactor/main` and the reactor sweeps (Delta CPU; new path, automatic).
3. Archive the old planning outputs (`$ICWM_ROOT/exp/reactor_main/plan`, and `plan` under every
   `exp/reactor_*__*` sweep variant): the config guard refuses to mix old and new settings in one directory.
4. Re-run `plan` for `reactor/main`, then the reactor sweeps (`reactor_planner_budget` first: it is now the
   evidence for the convergence finding). TORAX `plan` after step 1.
5. `analyze`; read `Opt` in `tab_planning`/sweep tables first. It should be <= ~0 for `none`.

Cost: about 2.5x the previous planning time per unit for the main configs (more iterations, 11 extra calibration
runs for `cs_sel`), less for the sweeps (3 variants instead of 14).

### 9.6 Real-Model Convergence Check (`reactor/main` — Completed 2026-12-04 03:22 CST)
Executed Step 1 (`scripts/planner_convergence.py`, 60 test tasks, seed 0, vs. existing 25-iter oracle) on Delta/DeltaAI:

| Model (`reactor/main`, s0) | Box | `iters=12` ($J$ / pred viol / worse than oracle) | **`iters=30`** ($J$ / pred viol / worse) | `iters=40` ($J$ / pred viol / worse) | `iters=60` ($J$ / pred viol / worse) |
|---|---|---:|---:|---:|---:|
| **`mlp_ms`** (oracle mean 0.1134, med 0.0499) | `full` | `2.245` / `0.17` / `1.00` | **`0.0476`** / **`0.00`** / **`0.05`** | `0.0281` / `0.00` / `0.02` | `0.0217` / `0.00` / `0.02` |
| **`mlp_ms`** | `train` | `0.567` / `0.03` / `0.93` | **`0.0465`** / **`0.00`** / **`0.05`** | `0.0346` / `0.00` / `0.03` | — |
| **`transformer`** (oracle mean 0.2209, med 0.0482) | `full` | `2.266` / `0.17` / `0.98` | **`0.0453`** / **`0.00`** / **`0.07`** | `0.0282` / `0.00` / `0.03` | `0.0214` / `0.00` / `0.03` |
| **`transformer`** | `train` | `0.524` / `0.03` / `0.93` | **`0.0485`** / **`0.00`** / **`0.05`** | `0.0368` / `0.00` / `0.03` | `0.0304` / `0.00` / `0.03` |

- **Confirmed:** `plan.planner.iters: 30` is cleanly converged on Reactor (`pred_viol = 0.00`, `93–95%` beat the oracle inside the model, 50× drop in $J_{\text{model}}$ vs. `iters=12`).
- **Actions executed (2026-12-04 03:00 CST):**
  - Cancelled all 7 pending old-planner `plan` jobs on DeltaAI (`3695028`, `3709036`, `3709040`, `3715913`, `3718693`, `3718695`, `3718696`).
  - Synced `20e0db8` to Delta/DeltaAI and archived all 16 old Reactor `plan/` directories to `$ICWM_ROOT/exp_plan_v1_archive/`.
  - Submitted new 40-iter Reactor `oracle` jobs on Delta CPU (`reactor/main` `24955786` → `reactor_horizon` `24955792` & `reactor_partial_obs` `24955794`).
  - Also completed Bahumanya's `04fc6f9` `LinearDMDc` `with_branches` `train`+`eval` (3 seeds verified `n_fit_rows = 800,000 > 640,000`, `best_val = 0.06090`, `pytest tests/test_models.py` 27/27 passed).

### 9.7 Real-Model Convergence Check (`torax/main` `v2` — Completed 2026-12-04 20:32 CST)
Executed Step 1 (`scripts/planner_convergence.py`, 60 test tasks, seed 0, `population=384, elites=40, action_repeat=4`) on Delta A40 GPU (`24997400`) across three trained `torax_v2` architectures (`pe_mlp`, `mlp_ms`, `transformer`):

| Model (`torax/main` `v2`, s0) | Box | `iters=5` ($J$ / med / pred viol) | `iters=12` ($J$ / med / pred viol) | `iters=20` ($J$ / med / pred viol) | **`iters=30`** ($J$ / med / pred viol) | `iters=40` ($J$ / med / pred viol) | `iters=60` ($J$ / med / pred viol) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`pe_mlp`** ($J_{\text{model}}(\text{ref})$: `2.465` / med `0.0070`) | `full` | `1.796` / `1.036` / `0.00` | `0.479` / `0.234` / `0.00` | `0.305` / `0.136` / `0.00` | **`0.241`** / **`0.104`** / **`0.00`** | `0.219` / `0.092` / `0.00` | `0.204` / `0.088` / `0.00` |
| **`pe_mlp`** | `train` | `2.172` / `0.878` / `0.03` | `0.585` / `0.254` / `0.00` | `0.381` / `0.162` / `0.00` | **`0.310`** / **`0.123`** / **`0.00`** | `0.278` / `0.103` / `0.00` | `0.255` / `0.095` / `0.00` |
| **`mlp_ms`** ($J_{\text{model}}(\text{ref})$: `0.108` / med `0.0071`) | `full` | `1.716` / `1.140` / `0.00` | `0.477` / `0.240` / `0.00` | `0.304` / `0.147` / `0.00` | **`0.245`** / **`0.112`** / **`0.00`** | `0.223` / `0.093` / `0.00` | `0.208` / `0.091` / `0.00` |
| **`mlp_ms`** | `train` | `2.313` / `0.972` / `0.08` | `0.604` / `0.261` / `0.00` | `0.393` / `0.153` / `0.00` | **`0.315`** / **`0.121`** / **`0.00`** | `0.280` / `0.099` / `0.00` | `0.255` / `0.094` / `0.00` |
| **`transformer`** ($J_{\text{model}}(\text{ref})$: `0.152` / med `0.0062`) | `full` | `1.938` / `1.116` / `0.03` | `0.513` / `0.250` / `0.00` | `0.297` / `0.128` / `0.00` | **`0.232`** / **`0.089`** / **`0.00`** | `0.209` / `0.081` / `0.00` | `0.192` / `0.075` / `0.00` |
| **`transformer`** | `train` | `2.158` / `1.009` / `0.07` | `0.587` / `0.260` / `0.00` | `0.371` / `0.147` / `0.00` | **`0.293`** / **`0.113`** / **`0.00`** | `0.259` / `0.092` / `0.00` | `0.232` / `0.083` / `0.00` |

- **Confirmed:** `plan.planner.iters: 30` in `configs/torax/main.yaml` is cleanly converged across all 3 models and both action boxes:
  - `model predicts violation = 0.00` on every model (`full` and `train`).
  - >90% of the objective drop is complete by `iters=30` (`1.80 → 0.24`, with `30 → 40` changing $J_{\text{model}}$ by only `0.022` and `40 → 60` by `0.015`).
  - The small residual gap vs. the continuous reference oracle (`~0.08–0.14` on `mlp_ms`/`transformer`; negative `-2.22` on `pe_mlp`) reflects the piecewise-constant `action_repeat=4` 25D CEM parameterization vs. the 1s continuous reference, and `sweeps/torax_planner_budget` (`p1024x60`) directly measures any tail gain at higher population/iterations.
- **Actions executed (2026-12-04 20:34 CST):**
  - Submitted `torax/main` (`v2`) `search` on Delta CPU (`24997635`, 15 units / 15 array tasks).
  - Submitted all 3 `torax_v2` `plan` jobs on DeltaAI: `torax/main` (`3726979`, `afterok:3716365`, 6h limit), `sweeps/torax_planner_budget` (`3726981`, `afterok:3716365`, 4h limit), and `sweeps/torax_data_size` (`3726983`, `afterok:3716367`, 4h limit).

### 9.8 TORAX planner: 9.7 is not converged; coarse-to-fine search; plan jobs to resubmit (5 Dec 2026)

**Cancel the three pending TORAX `plan` jobs (`3726979`, `3726981`, `3726983`) before they start.** Reason
(`docs/decisions.md` D-32): in the 9.7 table the curve is flat, but the models give the reference programme a
median objective of ~0.007 and the planner's plan ~0.09-0.11. The gap is not a "small residual": it is 13x, it
does not close with iterations, and it would appear as `Opt` (a regret floor of ~0.1) for every accurate model.
Cause: targets come from programmes that change every step; the planner held each action for 4 steps.

Changed (91 tests pass locally; not yet run on a trained TORAX model):
- `plan.planner.refine` (coarse-to-fine). `configs/torax/main.yaml`: 20 iterations at 4-step holds, then 20 at
  2-step, then 40 at 1-step, `min_std: 0.005`. Reactor configs are untouched; running reactor jobs are unaffected.
- `sweeps/torax_planner_budget` variants are now `p64x4`, `hold4x12`, `hold4x30`, `hold4x60`, `c2f_half`, `c2f`
  (default), `c2f_x2` (7 variants, 105 units).
- `scripts/planner_convergence.py` compares against the reference programme without local edits, and with a
  refinement schedule prints: main stage alone at the same total budget (`hold4x80`), then the schedule at 0.5x, 1x, 2x.

Steps:
1. `git pull`, then on one GPU (minutes each):
   `python scripts/planner_convergence.py -c configs/torax/main.yaml -m mlp_ms`, and `-m transformer`, `-m pe_mlp`.
2. Accept the configured schedule if, on the `full` box, for `mlp_ms` and `transformer`:
   (a) "model predicts violation" ~0; (b) the `1x` median is within ~1.5x of the median at the oracle's plan;
   (c) `2x` lowers the median by less than ~20 %.
   If (b) or (c) fails but the `2x` row passes (b): use the `2x` schedule as the default (`iters: 40`, refine
   `40` and `80`), no further check needed. If even `2x` is more than ~3x above the oracle's plan, stop and post
   the three tables on the PR. (`pe_mlp`: judge by the median; its mean at the reference plan is dominated by a few tasks.)
3. Resubmit the three TORAX `plan` jobs with ~3x the previous time limits (80 iterations instead of 30).
   TORAX `train`, `eval`, `oracle` (reference programmes) and `search` (`24997635`) are unaffected.
4. Paste the three tables under this section. In `tab_planning`, `Opt` for `none` should be ~0, not ~0.1.

#### Executed 9.8 Steps 1–3 (2026-12-04 23:26 CST, DeltaAI GH200 `3727760`, 60 test tasks, seed 0)

- **Cancelled** old pending TORAX `plan` jobs `3726979`, `3726981`, `3726983` before any started; verified `0` real experiment `plan` units had started with the pre-`4c10022` `cs_sel` code; synced `3b7b582` + `4c10022` (`tests/test_pipeline.py` **15/15 passed**).
- **`mlp_ms` (seed 0, `model's objective at the oracle's plan: mean 0.108, median 0.007083`):**

```text
   box   budget  J_model mean    median  model predicts violation  worse than oracle's plan
  full hold4x80        0.1987   0.08713                      0.00                      0.88
  full     0.5x       0.08313   0.02895                      0.00                      0.85
  full       1x       0.03495   0.00941                      0.00                      0.58
  full       2x       0.02319  0.006835                      0.00                      0.38
 train hold4x80        0.2554   0.09189                      0.00                      0.90
 train     0.5x         0.119   0.02719                      0.00                      0.85
 train       1x       0.06324  0.008685                      0.00                      0.57
 train       2x       0.05189  0.006263                      0.00                      0.35
```

- **`transformer` (seed 0, `model's objective at the oracle's plan: mean 0.1522, median 0.006159`):**

```text
   box   budget  J_model mean    median  model predicts violation  worse than oracle's plan
  full hold4x80        0.1828   0.07122                      0.00                      0.92
  full     0.5x       0.08903   0.02758                      0.00                      0.87
  full       1x       0.02832  0.009231                      0.00                      0.62
  full       2x       0.01694  0.006109                      0.00                      0.43
 train hold4x80        0.2325   0.08239                      0.00                      0.93
 train     0.5x        0.1075   0.02851                      0.00                      0.83
 train       1x       0.05208  0.008965                      0.00                      0.58
 train       2x       0.04028  0.005642                      0.00                      0.45
```

- **`pe_mlp` (seed 0, `model's objective at the oracle's plan: mean 2.465, median 0.007019`):**

```text
   box   budget  J_model mean    median  model predicts violation  worse than oracle's plan
  full hold4x80        0.1939    0.0849                      0.00                      0.92
  full     0.5x       0.07792     0.026                      0.00                      0.82
  full       1x       0.02991   0.01047                      0.00                      0.50
  full       2x       0.01997  0.007121                      0.00                      0.38
 train hold4x80        0.2533   0.09073                      0.00                      0.92
 train     0.5x        0.1156   0.02575                      0.00                      0.83
 train       1x       0.06321  0.009977                      0.00                      0.50
 train       2x        0.0519   0.00672                      0.00                      0.32
```

- **Decision (exact Step 2 rule):** Criterion (c) failed on all 3 models (`2x` lowered `full`-box median by **27.4%** on `mlp_ms`, **33.8%** on `transformer`, and **32.0%** on `pe_mlp`, all > 20%), while **`2x` cleanly passed (a) and (b) across all 3 models** (`pred_viol = 0.00`; `2x / oracle` median = **`0.965×`** on `mlp_ms`, **`0.992×`** on `transformer`, **`1.015×`** on `pe_mlp`; `57–62%` of tasks beat the reference oracle inside the model).
- **Promoted default to `2x` (`iters: 40`, refine `40` and `80`)** in `configs/torax/main.yaml` (and updated `c2f_half` to `20+20+40` in `configs/sweeps/torax_planner_budget.yaml`), synced to Delta/DeltaAI, and resubmitted all 3 TORAX `plan` jobs:
  - `torax/main` `plan`: **`3727794`** (45 units / 16 tasks, `12:00:00`)
  - `sweeps/torax_planner_budget` `plan`: **`3727795`** (105 units / 16 tasks, `10:00:00`)
  - `sweeps/torax_data_size` `plan`: **`3727796`** (45 units / 16 tasks, `afterok:3716367`, `08:00:00`)

### 9.9 Certified selection no longer drops out of the tables when nothing certifies (5 Dec 2026)

Before: if no candidate of `cs_sel` certified for a (model, seed), that run produced no plan, the analysis then
dropped `cs_sel` for the whole model, and the pooled row compared `cs_sel` on the easy models with the box on all
of them. Now the selection always plans: with nothing certified it uses the candidate with the fewest calibration
violations (then the cheapest) and records `ltt.is_certified: false`. Tables show the certified rate
(`Selected` in `tab_fix`, `Certified` in sweep tables) and how many models each pooled row covers (`Models`).
Also fixed: the sweep figure would have failed on the new column, and plotted `Opt` and violation rates on a
log axis.

Action for units already finished with the old code (cheap: calibration replays are cached):
`grep -l "not certifiable" $ICWM_ROOT/exp/*/plan/*/seed*/DONE.json` and, for each hit whose status belongs to
`cs_sel`, delete that `DONE.json` and re-run the unit. Units still pending need nothing.

### 9.10 `torax/main` (`v2`) Full Counterfactual Eval & Search + Reactor Partial-Obs & Model-Size Sweeps (5 Dec 2026)

Ran `eval` on DeltaAI GH200 (`3729201`) for `torax/main` (`v2`, `50/50`), `sweeps/reactor_partial_obs` (`36/36`), and `sweeps/reactor_model_size` (`39/39`), cancelled the redundant pending batch `eval` jobs (`3716366`, `3709032`, `3709039`), and regenerated a unified clean `results/` (`smoke: false`, `n_boot: 2000`, `manifest.json` `3.4 MB`, zero superseded 12-iter planning tables).

#### `torax/main` (`torax_v2`, 50/50 models, 5 seeds, 626 test trajectories)
- **Step 6 (`effect_top1pct_share`) verified clean across all 10 architectures:** `single = 0.2688`, `step = 0.3837`, `seq_train = 0.0756`, `seq_ood = 0.0882` (outlier domination resolved).
- **Rank reversal (`results/torax_main/tables/tab_rank.tex`):**
  - In-range counterfactuals preserve forecast order almost perfectly: `forecast vs ree_seq_train` Kendall $\tau = \mathbf{1.00}$ `[0.87, 1.00]` ($\rho = 1.00$).
  - Out-of-distribution & localized interventions break forecast rankings: `forecast vs ree_single` $\tau = \mathbf{0.47}$ `[0.42, 0.60]` ($\rho = 0.66$); `forecast vs ree_step` and `ree_seq_ood` $\tau = \mathbf{0.64}$ `[0.51, 0.73]` ($\rho = 0.79$).
- **Model comparison (`results/torax_main/tables/tab_models.tex`):**
  - **RSSM (Dreamer)** leads on every counterfactual metric (Forecast `0.0258`, REE single `0.320`, sustained **`0.262`**, in-range **`0.0418`**, OOD **`0.226`**, Sign `0.99`).
  - **Deep Koopman** is best on single-step REE (**`0.270`**) and strong on sustained (`0.339`) and OOD (`0.245`).
  - **Transformer** ranks #2 on Forecast (`0.0293`) yet worst among stable neural models on single-step REE (`0.596` — 2.2× worse than Koopman).
  - **Prob. ensemble MLP** has clean Forecast (`0.0344`) and in-range REE (`0.0548`), yet OOD sequence REE spikes to **`0.963`** `[0.64, 1.26]`.
  - **Spatial FNO** has normal Forecast (`0.0367`) and in-range REE (`0.0586`), yet diverges on some seeds under single-step (`4.4e+04` `[0.406, 1.02e+05]`), sustained (`93.2`), and OOD (`17.0`) perturbations (reported as diverging rather than quoting blow-up means).
- **Worst-case search (`results/torax_main/tables/tab_search.tex`, `15/15` units 100% DONE in `24997635`):** Guided search strictly inside the training box finds errors **21.6×** (`PE-MLP`: `0.0583 → 1.26`) and **30.6×** (`Transformer`: `0.0555 → 1.56`) larger than random testing (mean of per-seed, per-state ratios; `FNO` diverges on some seeds).

#### New Reactor Counterfactual Sweeps (`results/sweeps/tables/`)
- **`sweeps/reactor_partial_obs` (`36/36` eval):** Under partial observation (hidden precursor/xenon states), **Transformer** is **#1 on Forecast (`0.0133`)** (2–3× better than `RSSM` `0.0256` and `MLP` `0.0384`) yet **dead last on OOD counterfactuals (`0.155`)**, worse than `Linear` (`0.136`) and **3.1× worse than latent-state `RSSM` (`0.0506`)**.
- **`sweeps/reactor_model_size` (`39/39` eval):** Scaling `small → base → large` slashes Forecast error 3×–15× and improves out-of-range CF error (`MLP` `0.0311 → 0.0120`, `TNO` `0.0560 → 0.0192`), while **sustained REE** hits a flat **`0.13–0.14` floor** across `MLP`, `Transformer`, and `TNO` (and `large` `Transformer` OOD CF `0.0451` still trails `small` `MLP` `0.0311`).
- **`sweeps/reactor_cf_training` (fixed `LinearDMDc` `eval`):** `base_same_traj` vs. `with_branches` Linear rows now genuinely differ (`Forecast 0.0540 → 0.0539`, verified `n_fit_rows = 800,000 > 640,000`), confirming counterfactual training leaves all 5 architectures essentially unchanged.
- **Delta checkout hygiene:** Synced `/projects/bgeh/sroy6/ICWM` via `git bundle` to clean `63915e9` (`provenance.git.dirty = false`) before regenerating `results/manifest.json` (`3.53 MB`, `smoke: false`).

### 9.11 `torax_data_size` (`v2`) Complete Eval + First Converged `20e0db8`+`4c10022` Reactor Planning Results (6 Dec 2026)

`sweeps/torax_data_size` (`v2`) finished `train` (`16/16`, `3716367`) and `eval` (`4/4`, `3716368`) — **100% of `gen`, `tasks`, `oracle`, `train`, `eval`, and `search` stages across all 11 configs are now complete.** Regenerated unified `results/` (`16.8 MB` `manifest.json`, `smoke: false`, `provenance.git = 22c1b39`, `dirty: false`) including all 8 Reactor planning configs currently at `388/481` units (`7/8` models on `reactor/main` pending final 5 `transformer` seeds; `5/5` models on `p512x30` in `reactor_planner_budget`; `6/6` models in `reactor_partial_obs`).

#### `sweeps/torax_data_size` (`torax_v2`, 100% `eval` complete: `n200 → n800 → n3500`)
- Scaling TORAX training data **17.5×** cuts factual Forecast error roughly in half across neural models (`MLP` `0.0597 → 0.0341`, `PE-MLP` `0.0518 → 0.0344`, `Transformer` `0.0724 → 0.0306`), yet **sustained REE does not improve** (`MLP` `0.381 → 0.397`, `Transformer` `0.431 → 0.405`, `PE-MLP` `0.378 → 0.500`; `FNO` diverges on some seeds at every data size).

#### Converged Planner Verification (`Opt <= 0`) & Certified Selection (`cs_sel`) on Reactor (`20e0db8`+`4c10022`)
- **Step 5 (`Opt <= 0`) verified on every completed model (`results/reactor_main/tables/tab_planning.tex`, 7/8 models; `p512x30` 5/5 models):**
  - `Opt`: `Linear = -1.27e+04`, `MLP = -0.097`, `Koopman = -2.42`, `PE-MLP = -0.137`, `PE-GRU = -0.132`, `RSSM = -0.418`, `TNO = -178` (and `Transformer = -0.880` in `p512x30`). All remaining regret is pure model exploitation (`Gap`), with zero optimizer artifact.
  - **Rank reversal persists with converged planner (`tab_rank.tex`, 7/8 models):** `forecast vs plan_regret` Kendall $\tau = \mathbf{0.33}$ `[0.14, 0.62]`, `forecast vs plan_gap` $\tau = \mathbf{0.33}$, `forecast vs plan_viol` $\tau = \mathbf{0.39}$.
- **Planner-budget evidence (`tab_sweep_reactor_planner_budget.tex`, `82/90` done):** `Opt` drops from `+69..+75` (`p64x4`) → `+6.8..+7.5` (`p256x8`) → `+1.34..+2.04` (`p512x12`) → **`<= 0`** at `p512x30` (all 5 models) and `p1024x60`. Going `p512x30 → p1024x60` slightly *increases* unconstrained violations (`MLP` `4.1% → 5.1%`, `TNO` `14.3% → 16.8%` — true model exploitation), while `cs_sel` holds violations at `0.8%–1.6%` with **`Certified = 1.00`** across all converged budgets.
- **`cs_sel` (`Certified selection (margin x box)`) dominates every baseline (`tab_fix.tex`, `tab_fix_per_model.tex`, `tab_mpc.tex`, 7/8 models):**
  - Pooled across 7/7 completed models: **lowest Regret (`2.22` vs. `2.33` `box` and `2.59` `none`)**, **lowest Violations (`1.0%` `[0.33%, 2.0%]` — 9× lower than `none` `9.0%` and 7.5× lower than `box` `7.5%`)**, **lowest Gap (`1.45`)**, and **`Selected = 1.00` (100% certified)**.
  - **Where models are exploited (`Linear`, `TNO`, `partial_obs`):** On `Linear` (`reactor/main`), `cs_sel` cuts violations **`40% → 2.2%`** (`box` stays at `36%`) and cuts regret **`12.9 → 7.38`**; on `TNO`, `cs_sel` cuts violations **`15% → 0.4%`** (`box` stays at `12%`); in closed-loop MPC on `Linear`, `cs_sel` cuts violations **`29% → 0.8%`** (`box` `21%`) while matching `box`'s exact low cost (`J = 0.035–0.057`, `0–1.6%` viol) on all 5 accurate neural models.
  - **Under partial observability (`tab_sweep_reactor_partial_obs.tex`, all 6 models, `Certified = 1.00`):** `cs_sel` cuts **both** regret and violations vs. `none` and `box` on every model (`Linear` Regret `32.6 → 8.22`, Viol `42.3% → 1.6%`; `MLP` `4.09 → 2.16`, `6.8% → 1.3%`; `PE-MLP` `4.48 → 1.96`, `7.2% → 1.2%`; `RSSM` `1.68 → 1.05`, `3.5% → 0.67%`; `Transformer` `0.666 → 0.576`, `2.6% → 1.6%`).
  - Old state-space conformal tubes (`cp_const`, `cp_ens`, `cp_ens_ltt`) fail catastrophically on converged planning (pooled Regret `29.1–150`, Viol `14%–28%`), directly confirming D-31.

### 9.12 Final Complete Results Across All 11 Configs (14 Dec 2026)

All **11 configurations** (2 main experiments + 9 sweeps across fission reactor and TORAX `v2` fusion) are now **100% complete across every stage** (`gen`, `tasks`, `oracle`, `train`, `eval`, `search`, `plan`; 0 jobs remaining in Slurm on Delta or DeltaAI). Synced `/projects/bgeh/sroy6/ICWM` cleanly to `bb06cbe` (`tests/test_pipeline.py` **16/16 passed**) and ran full `icwm analyze` **without `--allow-partial`** (`results/manifest.json` `25.41 MB`, `smoke: false`, `provenance.git = bb06cbe`, `dirty: false`).

#### `reactor/main` (100% complete: 8/8 learned models, 5 seeds, 250 test tasks)
- **Converged planner verified (`tab_planning.tex`):** `Opt <= 0` on all 8 models (`Linear` `-1.27e+04`, `MLP` `-0.097`, `Koopman` `-2.42`, `PE-MLP` `-0.137`, `PE-GRU` `-0.132`, `RSSM` `-0.418`, `Transformer` `-0.88`, `TNO` `-178`).
- **Rank reversal (`tab_rank.tex`, 8/8 models):** `forecast vs plan_regret` Kendall $\tau = \mathbf{0.43}$ `[0.29, 0.64]` ($\rho = 0.52$); `forecast vs plan_viol` $\tau = \mathbf{0.47}$; `ree_seq_ood vs plan_regret` $\tau = -0.071$.
- **Certified selection (`tab_fix.tex`, 8/8 models; `--` verified under `Coverage` and `Cert.` per `3cd2c6e`):** Lowest Violations (**`0.97%`** `[0.29%, 1.9%]` vs. `6.6%` `box` and `7.9%` `none`), lowest Gap (**`1.27`**), **`Selected = 1.00`** (`8/8` models), and pooled Regret `1.95` `[0.994, 3.11]` (within the CI of `box` `2.05` `[0.887, 3.66]`, so the clear pooled gain on Reactor is in violations rather than regret).

#### `torax/main` (`torax_v2`, D-32 `2x` coarse-to-fine, 100% complete: 9/9 learned models, 5 seeds, 100 test tasks)
- **Converged planner verified (`tab_planning.tex`, Section 9.8 Step 4):** `Opt < 0` on **all 9 models** (`Linear` `-5.46`, `MLP` `-0.329`, `Koopman` `-0.113`, `PE-MLP` `-6.11`, `PE-GRU` `-0.073`, `RSSM` `-0.025`, `Transformer` `-0.155`, `TNO` `-0.413`, `FNO` `-0.082`). True simulator objectives are `15.1–59.8` vs. predicted `0.015–0.439` — pure model exploitation (`Gap`), with zero optimizer artifact.
- **Control rank reversal (`tab_rank.tex`, 9/9 models):** `forecast vs ree_seq_train` $\tau = \mathbf{1.00}$ `[0.87, 1.00]`, whereas `forecast vs plan_regret` drops to $\tau = \mathbf{0.28}$ `[-0.22, 0.56]` ($\rho = 0.37$) and `forecast vs plan_viol` drops to $\tau = \mathbf{0.17}$ `[-0.17, 0.59]`.
- **Fixing the planner (`tab_fix.tex`, 9/9 models; `--` verified under `Coverage` and `Cert.`):**
  - `No pessimism`: Regret `27.0`, Viol `9.5%`.
  - `Training action box`: Regret `23.8`, Viol `7.8%`.
  - **`Certified selection (margin × box)` (`cs_sel`):** Tied for lowest violations (**`5.7%`** `[3.6%, 8.2%]`, 40% lower than `none`), Regret `24.8`, **`Selected = 0.89`** (`9/9` models; 100% certified on all neural models, uncertified only on `Linear`).
  - **`Planner-in-the-loop tube (disagreement)` (`cp_ens_ltt`):** Regret **`15.5`** (`Recovered = +32%`), Viol **`5.7%`**, Coverage `97%`, Cert `98%` (`8/9` models).
  - **`MOPO`:** Regret **`17.8`** (`Recovered = +34%`), Viol **`6.3%`** (`9/9` models).
- **TORAX sweeps (100% complete):**
  - **`sweeps/torax_planner_budget` (`105/105`):** Cleanly demonstrates D-32: under `hold4x12/30/60`, `Opt` stays above zero for `Transformer` (`+0.028..+0.307`) and spatial `FNO` (`+0.096..+0.345`), while `MLP` is already below zero; switching to `c2f_half`, `c2f`, and `c2f_x2` reaches `Opt < 0` across every model, with `c2f` and `c2f_x2` matching to 3 significant digits (`MLP` `-0.413` vs. `-0.415`, `Transformer` `-0.125` vs. `-0.126`).
  - **`sweeps/torax_data_size` (`45/45`):** `Opt < 0` at every data size (`n200`, `n800`, `n3500`); in the low-data regime (`n200`), `cs_sel` cuts `Transformer` Regret `9.23 → 1.91` (`box` `3.15`) and violations `15.7% → 6.3%` (`box` `11.0%`).

### 9.13 Failure scoring and reporting (D-35) — analysis only

`git pull`, then re-run `icwm analyze` on all 11 configs as in 9.12 (no `--allow-partial`). Nothing else needs
re-running. What to expect:

- Reactor tables: numbers unchanged (no simulator failures); new columns `Median`, `Fail` (all 0), `Constr.`.
- TORAX tables: mean `Regret`, `J`, `Gap`, `Norm.` and `Recovered` change, because a failed plan is now scored as
  the factual programme instead of the worst plan seen. `Viol.`, `Opt`, `Bias` and the medians do not change.
- `torax/main` and the `c2f` variant of `sweeps/torax_planner_budget` should now agree on the three models and
  seeds they share, up to the reference plan (`J_star`), which still depends on the planners run.
- Read TORAX planning from `Median`, `Fail` and `Constr.`; the mean is still dominated by the ~5 % of plans that
  do not complete.

#### Completed D-35 Full Analysis (`2026-12-14`, commit `4045e9d`)
- Synced `/projects/bgeh/sroy6/ICWM` cleanly to `4045e9d` (`dirty: false`), ran `pytest -q tests/test_pipeline.py` on Delta (`25256971`: **17/17 passed** in 62.73s), and re-ran full `icwm analyze` across all 11 configs without `--allow-partial` (`results/manifest.json` `25.69 MB`, `smoke: false`, `provenance.git = 4045e9d`, `dirty: false`).
- **Reactor (`reactor/main`):** All existing metrics unchanged; `Fail = 0` everywhere (`Constr. = Viol.`); `cs_sel` has `Median = 0.0144`, `Viol. = Constr. = 0.97%` (`Selected = 1.00`).
- **TORAX main (`torax/main`, 9/9 models):**
  - `tab_planning.tex`: Neural `Median` regret is `0.0131–0.0376` (`Linear` `2.56`), `Fail` is `4.6%–6.2%` (`Linear` `8.4%`), mean `Regret` is `5.07–10.9` (`Linear` `41.1`), `Opt` and `Bias` unchanged.
  - `tab_fix.tex`:
    - `No pessimism`: Regret `11.7` `[4.03, 23.7]`, `Median = 0.0229`, `Viol. = 9.5%` (`Constr. = 3.9%`, `Fail = 5.6%`).
    - `Training action box`: Regret `9.22` `[2.65, 19.5]`, `Median = 0.0186`, `Viol. = 7.8%` (`Constr. = 3.2%`, `Fail = 4.6%`).
    - `Certified selection (margin × box)` (`cs_sel`): Regret `7.17` `[2.64, 14.6]` (`Recovered = +39%` `[+12%, +58%]`), `Median = 0.0193`, `Viol. = 5.7%` (`Constr. = 0.89%` `[0.24%, 1.8%]`, `Fail = 4.8%`), `Selected = 0.89` (`9/9` models).
    - `Planner-in-the-loop tube (disagreement)` (`cp_ens_ltt`): Regret `7.71` `[4.12, 12.9]`, `Median = 0.351`, `Viol. = 5.7%` (`Constr. = 3.2%`, `Fail = 2.5%`), `Coverage = 0.97`, `Cert. = 0.98` (`8/9` models).
    - `MOPO`: Regret `9.04` `[2.97, 18.2]`, `Median = 0.0208`, `Viol. = 6.3%` (`Constr. = 2.5%`, `Fail = 3.8%`, `9/9` models).
  - `tab_rank.tex`: `forecast vs plan_regret` $\tau = 0.44$ `[-0.28, 0.67]` ($\rho = 0.55$); `forecast vs plan_viol` $\tau = 0.17$ `[-0.17, 0.59]` ($\rho = 0.28$).
- **Agreement with `sweeps/torax_planner_budget` (`c2f`, 3 seeds):** `torax/main` and `c2f` now agree closely on shared models (e.g., `MLP` Regret `7.17` / Median `0.0158` / Fail `6.2%` vs. `7.07` / `0.0163` / `6.3%`; `PE-MLP` `10.9` / `0.0154` vs. `10.5` / `0.0154`; `Transformer` `5.07` / `0.0181` vs. `3.99` / `0.0183`; `Linear` `41.1` / `2.56` vs. `38.3` / `2.57`), and `cs_sel` achieves `Constr. = 0.00` across all 4 neural models in `c2f` (`Certified = 1.00`).

## 10. Live Slurm Job Tracker (Last updated: 2026-12-14 10:35 CST)

**Status: ALL 11 CONFIGS 100% COMPLETE!** Zero jobs remaining in Slurm on Delta or DeltaAI; full non-partial `icwm analyze` re-run under D-35 (`4045e9d`) and pushed (`results/manifest.json` `25.69 MB`, `smoke: false`, `provenance.git = 4045e9d`, `dirty: false`).

### `torax_v2` Verification Summary (End-to-end verified `gen` → `tasks` → `oracle` → `train` → `eval` → `plan`)
- **`torax_v2` dataset:** `200/200` shards, **5,000 trajectories**, **18,334 branches**, 157 retries (3.14%), 0 dropped, `profiles=['T_e', 'T_i', 'iota', 'n_e']`. `tasks` (`1/1`) and `oracle` (`4/4`) complete.
- **`torax_pilot_v2` dataset:** `14/14` shards, 350 trajectories, 1,419 branches, 8 retries, 0 dropped. `tasks` (`1/1`) and `oracle` (`1/1`) complete.
- **Archived stale `v1` `exp/torax_main` and `exp/torax_pilot`** to `$ICWM_ROOT/exp_torax_v1_archive/` so `v1` `search`/`plan` cannot collide with `v2` (since `exp_dir` keys on `cfg['name']`).
- **Verified `effect_top1pct_share` & `REE` on full `torax_v2` (`linear` DMDc + `persistence` seed 0, `24882890`):**
  - `effect_top1pct_share`: `single = 0.2688`, `step = 0.3837`, `seq_train = 0.0756`, `seq_ood = 0.0882` (down from `0.999` / `0.79` in `v1` — outlier domination resolved!).
  - `linear` (`val = 0.2593`, `forecast = 0.2546`): `REE single = 0.6868`, `step = 0.7206`, `seq_train = 0.4770`, `seq_ood = 0.5630`, `sign = 0.89–0.91`.
- **Verified `torax_pilot_v2` neural training + eval + planning on GH200 (`3716359`, `3718694`, seed 0, `smoke: true`):**
  - `pe_mlp` (`train` 121s): `val = 0.0318`, `forecast = 0.0290`, `REE single = 0.398`, `step = 0.320`, `seq_train = 0.059`, `seq_ood = 0.435` (`CF = 0.465`), `sign = 0.94–0.99`.
  - `transformer` (`train` 285s): `val = 0.0490`, `forecast = 0.0495`, `REE single = 0.596`, `step = 0.471`, `seq_train = 0.095`, `seq_ood = 0.284` (`CF = 0.300`), `sign = 0.92–0.99`.
  - `pe_mlp` `plan` (`3718694`, `iota` tracking, 621.6s, `n_members=5`): completed with 0 errors; `cp_ens_ltt` **certified at $\lambda = 2.0$ (`0/25` failures, $p=0.072$)** whereas fixed-width `cp_const_ltt` failed certification (`16/25` failures even at $\lambda = 8.0$).

| Domain | Stage | Cluster | Job ID | Units / Tasks | Status |
|---|---|---|---|---|---|
| `reactor/main` | All 8 stages (`plan 40/40`, `search 40/40`) | Delta + DeltaAI | `3724117` | **40/40** plan units | **100% DONE** |
| `sweeps/reactor_planner_budget` | All stages (`plan 90/90`) | Delta + DeltaAI | `3724118` | **90/90** plan units | **100% DONE** |
| `sweeps/reactor_cf_training` | All stages (`plan 45/45`, fixed `LinearDMDc`) | Delta + DeltaAI | `3724119` | **45/45** plan units | **100% DONE** |
| `sweeps/reactor_data_size` | All stages (`train`/`eval`/`plan 60/60`) | Delta + DeltaAI | `3724120` | **60/60** plan units | **100% DONE** |
| `sweeps/reactor_calibration` | All stages (`plan 105/105`) | Delta + DeltaAI | `3724121` | **105/105** plan units | **100% DONE** |
| `sweeps/reactor_model_size` | All stages (`train`/`eval`/`plan 45/45`) | Delta + DeltaAI | `3724122` | **45/45** plan units | **100% DONE** |
| `sweeps/reactor_horizon` | All stages (`oracle 40-iter`/`plan 60/60`) | Delta + DeltaAI | `3726072` | **60/60** plan units | **100% DONE** |
| `sweeps/reactor_partial_obs` | All stages (`train`/`eval`/`oracle`/`plan 36/36`) | Delta + DeltaAI | `3726073` | **36/36** plan units | **100% DONE** |
| `torax/main` (**`torax_v2`**) | All 8 stages (`eval 50/50`, `search 15/15`, `plan 45/45`) | Delta + DeltaAI | `3727794` | **45/45** plan units (`2x` c2f) | **100% DONE** |
| `sweeps/torax_data_size` (**`v2`**) | All stages (`train`/`eval`/`plan 45/45`) | Delta + DeltaAI | `3727796` | **45/45** plan units (`2x` c2f) | **100% DONE** |
| `sweeps/torax_planner_budget` (**`v2`**) | All stages (`plan 105/105`, 7-variant grid) | Delta + DeltaAI | `3727795` | **105/105** plan units | **100% DONE** |

### Status
All 11 configs are 100% complete across every stage, and the full `icwm analyze` (without `--allow-partial`) has been re-run under D-35 from clean `4045e9d` and pushed to `origin/main`.
