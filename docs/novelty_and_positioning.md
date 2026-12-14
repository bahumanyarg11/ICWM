# Novelty and positioning

Literature check done on 27 November 2026 for the ICWM 2027 submission
"Do physical world models get interventions right? Exact counterfactual tests on fusion and fission simulators".

## Bottom line

**The idea is not already done as a whole, but three of its four ingredients now have 2026 precedents, and one
claim in the proposal is no longer true.** No paper was found that combines (a) exact simulator-branched
counterfactual evaluation of several learned-dynamics architectures, (b) the plan-in-model / replay-in-simulator
exploitation gap and (c) a calibrated fix, on physical or energy-system simulators; nothing was found on learned
models of TORAX or of a point-kinetics/xenon reactor. What has changed since the proposal was written:

1. "Counterfactual ability is largely unmeasured" is now only defensible for **scientific and energy-system
   state-space models**. For robotics, driving and video there are a dozen 2026 papers, two of them with
   exact simulator-state forks (arXiv:2610.02860; arXiv:2608.11601). The claim must be narrowed.
2. "Forecast accuracy does not predict control" has a direct fusion precedent (arXiv:2611.03690, the
   proposal's ref. [4]) and several process-control ones. Our contribution there is breadth and statistical
   strength, not the observation itself.
3. **The fix is the weakest novelty claim.** Conformal calibration of world models under policy change
   (arXiv:2610.35877), conformal trust horizons (HALT, NeurIPS 2026; arXiv:2606.24946) and conformal robust MPC
   in a latent world model (arXiv:2606.15594) all appeared in 2026. Plain split-conformal tubes on random
   rollouts would be seen as incremental, and their guarantee does not even hold for planner-chosen actions.

The design was adapted accordingly (section 7): the paper is positioned as an **exact audit** with formally
defined metrics, an **exact decomposition** of planner regret, and a fix whose distinguishing element is
**planner-in-the-loop calibration with a guarantee that survives the planner's own distribution shift**, which
is only possible because the simulator can be re-run. Coverage is *measured on the planner's own plans against
exact ground truth*, which the robotics papers generally cannot do.

**How this was verified, and its limit.** `arxiv.org`, `icwm.cc` and `docs.ncsa.illinois.edu` were not
reachable from the machine this was prepared on. Every paper below was confirmed through web-search result
snippets of the primary pages (title and arXiv id, usually authors and date), not by reading the paper.
Before any of these is cited in the submission, **open the abstract page and check the claim**. Items marked
*unverified* could not be confirmed at all. Nothing below is cited from memory unless it says so.

## 1. The proposal's references

| # | Reference | Exists | Does it say what the proposal claims? |
|---|---|---|---|
| 1 | Citrin et al., TORAX, arXiv:2406.06718 | yes | Yes. Note for the paper: TORAX's turbulent transport (QLKNN) is itself a neural surrogate, so our "ground truth" is the simulator, not the plasma. Say so. |
| 2 | Mouchamps et al., Gym-TORAX, arXiv:2510.11283 | yes | Yes (RL environment around TORAX, no learned model). Now also in *Software Impacts* 27 (2026). It pins `torax==1.4.*`. |
| 3 | Steiner et al., IGNITE, arXiv:2610.02515 | yes | Yes (world model trained on DIII-D data). Author list seen second-hand only. |
| 4 | G. Shi et al., "From forecasting to feedback", arXiv:2611.03690 | yes | Mostly. Snippets say **magnetic** control on a free-boundary Grad-Shafranov solver; "shape control" was not confirmed. Its evidence is thin (one policy, one realisation per condition), which is the gap we fill. |
| 5 | J. Zhang et al., driving counterfactuals, arXiv:2608.11601 | yes | Yes (CARLA re-run, factual / counterfactual / null arms). It also proposes a fix for frozen models. |
| 6 | Y. Shi et al., arXiv:2608.04653 | yes | Existence confirmed through a third-party index only. Read before citing. |
| 7 | Motamed et al., Physics-IQ, arXiv:2501.09038 | yes | Yes. Now WACV 2026. |
| 8 | Survey of world-model benchmarks, arXiv:2609.29669 | yes | The finding ("counterfactual capability is nearly unmeasured", 160 benchmarks) is confirmed. The author name "G. Jena" is *unverified*. |
| 9 | Lin, Oncken, Agarwal, Ann. Nucl. Energy 2024 | yes | DOI and authors confirmed; volume 200 *unverified*. |
| 10 | Beja-Battais et al., arXiv:2604.05566 | yes | **Needs rewording.** The surrogate only warm-starts the nonlinear MPC, which is then re-optimised in the full model. It is an *anti-exploitation design*, not "MPC on a learned model". It supports our point; cite it that way. |
| 11 | Lee et al., arXiv:2512.23292 | yes | Yes (a policy, KOMODO as testbed). The title changed between versions; first author is Yoonpyo Lee. |
| 12 | Roy et al., arXiv:2610.07529 | yes | Yes. Method: a short **gradient** search from a jittered box centre on a differentiable optics model, compared with Monte-Carlo and Sobol sampling at equal budget; metric is the ratio of searched to random maximum error (1.08-3.10x). Exact optimiser *unverified*. |
| 13 | Kobayashi et al., arXiv:2507.11574 | yes | Yes. Method: one DeepONet with Monte-Carlo dropout, split-conformal calibration per query point. Static sensing only: no rollouts, no policy shift. The exact score is *unverified*. |

All thirteen exist. Corrections needed in the paper: [4] "magnetic control", [8] author, [9] volume, [10] wording.

## 2. Closest prior work

**Exact counterfactual / action-response evaluation.**
- arXiv:2610.02860 (NeurIPS 2026 workshop): exact simulator-state forks to evaluate JEPA world models on
  deformable physics; "low latent prediction error does not establish that a world model distinguishes the
  consequences of its actions". Same protocol idea; pixel/latent models, toy physics, no planner gap, no fix.
- arXiv:2608.11601 and BranchDrive, arXiv:2609.27275: CARLA re-runs for driving models.
- arXiv:2611.15009: time-series foundation models on a synthetic generator with "exact" counterfactual ground
  truth. Our title phrase is therefore not unique; keep it but do not sell the phrase.
- "Can time-series foundation models serve as simulators for process control?" (NeurIPS 2026 workshop) and
  arXiv:2610.06447: response fidelity, forecast accuracy and closed-loop MPC measured together, on linear toy
  processes / a heat pump with zero-shot foundation models. Closest in spirit to our three measurements.
- ActTime, arXiv:2610.25764: action-conditioned time-series model on "four simulator-grounded controlled
  systems". Which systems is *unverified*: **check for overlap before submission.**
- "Prediction fidelity is not decision fidelity" (NeurIPS 2026) and AD-WM, arXiv:2609.30264: action-ranking and
  regret metrics for robot world models. We adopt an action-ranking metric (section 3).
- Position paper arXiv:2606.15032: an evaluation ladder with "interventional action fidelity" (L4), outcome
  fidelity (L5), policy-ranking agreement (L6). Our measurements (i)-(iii) are instances of L4-L6; cite and
  position against it.

**Forecast accuracy versus control.** Lambert et al., "Objective mismatch in model-based RL",
arXiv:2002.04523; arXiv:2611.03690 (fusion, magnetic control); arXiv:2609.02811 (open-loop rollouts rank
models differently from closed-loop behaviour).

**Model exploitation and pessimism.** PETS (arXiv:1805.12114), MBPO (1906.08253), MOPO (2005.13239), MOReL
(2005.05951), COMBO (2102.08363), Diffuser (2205.09991, whose motivation is exactly that trajectory optimisers
find adversarial inputs of learned models). ROMBRL (arXiv:2505.13709, ICML 2026) benchmarks robust offline
model-based RL on tokamak tasks and should be cited.

**Conformal prediction for rollouts and planning.** Weighted conformal under covariate shift
(arXiv:1904.06019); adaptive conformal inference (2106.00170); conformal prediction regions for trajectories
in planning (2210.10254; 2304.01075; 2212.00278); conformal off-policy prediction (2206.04405; 2206.06711);
Learn-then-Test and conformal risk control (from memory: Angelopoulos et al. 2021/2022; *check ids*).
2026 work that overlaps the fix: **arXiv:2610.35877** (weighted conformal calibration of a fixed world model
under policy change; ordinary 90% sets cover 55% under the strongest shift), **HALT** (NeurIPS 2026;
state-dependent conformal trust horizons), **arXiv:2606.15594** (conformal robust MPC in a latent world
model), arXiv:2606.24946, and the "policy update breaks exchangeability" line (arXiv:2511.11567; 2511.10586).

**Learned dynamics in the two domains.** Fusion: Abbate et al. (Nucl. Fusion 2021), Char et al. (L4DC 2023),
Wang et al. (arXiv:2502.12327), TokaMind (arXiv:2602.15084), IGNITE. Fission: Lin et al. 2024, Beja-Battais et
al. 2026, Kobayashi & Alam (arXiv:2308.07523), arXiv:2604.07292. **No learned model of TORAX, and no
counterfactual evaluation of a reactor-transient model, was found.**

## 3. Formal definitions (implemented in `src/icwm/eval/metrics.py`)

Let the simulator be a deterministic map `x_{t+1} = F(x_t, a_t)` with observation `s_t = g(x_t)`. A world
model `M` predicts `ŝ_{t+1:t+H} = M(s_{t-K+1:t}, a_{t-K+1:t-1}; a_{t:t+H-1})` from `K` past observations.
A *branch point* is a state `x_t` reached by a held-out trajectory. From it:

- the **factual** actions `a` (the trajectory's own continuation) give `s` and the model's `ŝ`;
- an **intervention** replaces them by `a'` and the simulator is re-run from the saved `x_t`, giving `s'`; the
  model is rolled out from the *same* context, giving `ŝ'`.

Interventions are *single* (`a'_t = a_t + δ e_j`, later actions unchanged), *sustained* (`a'_{t+h} = a_{t+h} + δ e_j`
for all `h`), or a *whole new sequence* drawn from the training programme distribution or from a wider one.

All norms are root-mean-square over observation dimensions after dividing each by its training standard
deviation.

| Quantity | Definition |
|---|---|
| forecast error | `E_F(h) = ‖ŝ_{t+h} − s_{t+h}‖` |
| counterfactual error | `E_CF(h) = ‖ŝ'_{t+h} − s'_{t+h}‖` |
| true and predicted effect | `Δ_h = s'_{t+h} − s_{t+h}`, `Δ̂_h = ŝ'_{t+h} − ŝ_{t+h}` |
| effect error | `E_Δ(h) = ‖Δ̂_h − Δ_h‖` |
| relative effect error | `REE = sqrt( Σ E_Δ² / Σ ‖Δ‖² )` (ratio of sums over branches and lead times) |
| response gain | `sqrt( Σ ‖Δ̂‖² / Σ ‖Δ‖² )` |
| direction | `cos(Δ̂_h, Δ_h)`; sign agreement over dimensions with `|Δ| > τ` |
| action ranking | Spearman correlation, across the alternative actions at one branch point, between predicted and true effect on a key variable; top-1 agreement |
| causality probe | predicted effect at lead times *before* the intervention (must be zero) |

Three properties make these the right objects:

1. **REE has a built-in reference.** A model that ignores the action has `Δ̂ = 0`, hence `REE = 1` exactly
   (tested). `REE ≥ 1` means the predicted response is no better than predicting none.
2. **Effect error is not forecast error.** Any error common to the factual and the intervened rollout cancels
   in `Δ̂ − Δ` (tested): a model can forecast badly and respond correctly, or forecast well because the
   response is small compared with the state and still have `REE ≈ 1`. This is the precise sense in which
   held-out forecasting does not measure what control needs.
3. **Counterfactual equals interventional here.** The simulator is deterministic and its full state is
   restored exactly, so there is no exogenous noise to abduct: the unit-level counterfactual "what would this
   trajectory have done under `a'`" coincides with the interventional query `do(a')` from `x_t`. We use
   "counterfactual" in that sense and say so (reviewers on the causality track will check; arXiv:2608.11601
   makes the abduction distinction explicit). Branching exactness is tested bit-for-bit for both simulators.

**The decision point** (do the two scores rank models differently?) is a rank-agreement statistic: Kendall
`τ_b` and Spearman `ρ` between the forecast-error ranking and the REE / counterfactual / planner-regret
rankings across architectures, with a bootstrap over test trajectories (shared across models) and seeds
(`rank_agreement_bootstrap`). A confidence interval that excludes 1 is the headline; one that does not is
reported as such, and the planner results then carry the paper as the proposal anticipated.

## 4. Planner loss: an exact decomposition (implemented in `analysis/stats.py::plan_arrays`)

A task is an initial state, a reference to track and path constraints; `J(a)` is the objective of an action
sequence evaluated in the simulator (tracking cost plus constraint penalty) and `Ĵ_M(a)` the same functional
evaluated on the model's rollout. Let `a_M` be the plan found by optimising `Ĵ_M` and `a*` a reference plan
found with the simulator. Then, exactly,

```
J(a_M) − J(a*)  =  [J(a_M) − Ĵ_M(a_M)]  −  [J(a*) − Ĵ_M(a*)]  +  [Ĵ_M(a_M) − Ĵ_M(a*)]
     regret              Gap                      Bias                    Opt
```

- **Gap** is the model's optimism about the plan *it selected*: the exploitation term.
- **Bias** is the same quantity at a plan the model did *not* select: ordinary model error on a comparable
  action sequence. Because `a*` was not chosen by looking at `M`, there is no selection effect in it.
- **Opt ≤ 0** whenever the planner optimised `Ĵ_M` at least as well as `a*` does; a positive value flags
  planner failure rather than model failure.

`Gap − Bias` therefore isolates what selection adds on top of honest model error: the optimiser's curse
(Smith & Winkler 2006, from memory) made measurable because both terms are evaluated against exact ground
truth. The identity is asserted in the test suite, and on a system where the model is exact the Gap is zero
(tested). The reference plan is the simulator-planned oracle; regret in the tables is taken against the best
plan known for the task (oracle or any replayed plan), so it is non-negative by construction.

The link to the lab's worst-case search (arXiv:2610.07529) is direct: a planner is a targeted search for
action sequences on which the model's predicted cost is low, and where the model is wrong in the optimistic
direction those are the sequences it returns. The search stage measures the size of the model error a
targeted search finds relative to random testing at equal simulator budget; the planning stage measures what
that costs.

## 5. The conformal planner and what is guaranteed (implemented in `conformal/core.py`, `planning/run.py`)

**Tube.** For a rollout with errors `e[h,d] = |ŝ[h,d] − s[h,d]|` and a positive scale `σ[h,d]`, the score is
`R = max_{h, d ∈ D_task} e[h,d]/σ[h,d]`, with `D_task` the tracked and constrained variables. With `q̂` the
`⌈(n+1)(1−α)⌉`-th smallest of `n` calibration scores, the tube is `|s[h,d] − ŝ[h,d]| ≤ q̂ σ[h,d]` for all `h, d`.
The scale is either the per-(lead, variable) error quantile from a disjoint fitting half (`const`), the
disagreement of an ensemble plus a floor (`ens`), or `const` inflated by the distance of the visited
(state, action) pairs from the training data (`knn`).

**Planner.** The planner minimises the worst case inside the tube: tracking error `|ŝ − ref| + q̂σ`, and every
constraint tightened by the radius of the quantity it limits.

**Proposition 1 (open-loop coverage).** If the test rollout `(x, a)` is exchangeable with the calibration
rollouts, and model and scale were fitted on other data, the tube holds simultaneously for all lead times
and task variables with probability at least `1 − α`. *(Standard split-conformal argument.)*

**Proposition 2 (certificate).** On the event that the tube covers the true trajectory of a plan `a`:
`J(a) ≤ Ĵ_pess(a)`, and every constraint satisfied in tightened form is satisfied by the true system. *(Triangle
inequality for the tracking term; linearity for the constraints. Tested.)* So wherever coverage holds, the
exploitation gap with respect to the pessimistic objective is non-positive.

**Where Proposition 1 fails.** A planner's output is not exchangeable with random rollouts: it is selected,
using the model, from many candidates, and selection favours sequences on which the model errs optimistically.
Coverage on planner-chosen sequences can be far below `1 − α`; we measure by how much (table `tab_coverage`).
Three statements survive, in increasing strength:

**Proposition 3 (selection among N draws).** If the plan is chosen, by any rule, among `N` candidate sequences
each drawn from the calibration action distribution given the state, then calibrating at level `α/N` gives
coverage `≥ 1 − α` for the chosen plan. *(Union bound over candidates; needs `n ≥ N/α − 1` calibration rollouts.
Tested on synthetic data.)* This covers random shooting from the programme distribution (variant
`rs_cp_select`) and nothing more: CEM and MPPI sample later iterations from a model-dependent distribution.

**Proposition 3' (bounded shift).** If the distribution `Q` of (state, plan) pairs satisfies `dQ/dP ≤ ρ` with
respect to the calibration distribution `P`, miscoverage is at most `ρα`. Weighted conformal prediction
(variant `cp_ens_weighted`) estimates the ratio instead of bounding it; its guarantee is only as good as the
estimate, and the ratio is unbounded for an optimiser that concentrates. This is the approach of
arXiv:2610.35877 and is included as the reference method.

**Proposition 4 (planner in the loop).** Fix the model, the scale and a finite grid `Λ`. For `λ ∈ Λ` let `π_λ` be
the whole pipeline "plan with tube radius `λ q̂ σ`, then execute", and `L_λ ∈ {0,1}` the event that the true
trajectory of its plan leaves that tube. Run every `π_λ` on `m` calibration *tasks* that are i.i.d. with the test
tasks and independent of everything used to build `π_λ`, replaying each plan in the simulator; test
`H_λ: E[L_λ] > α` with the exact binomial p-value, from the largest `λ` downward, stopping at the first
non-rejection at level `δ`. Then with probability at least `1 − δ` over the calibration tasks, the smallest
certified `λ̂` satisfies `E[L_λ̂] ≤ α` on new tasks. *(Learn-then-Test with fixed-sequence testing; the loss need
not be monotone in `λ`.)* By Proposition 2 the same holds for "the true objective exceeds the pessimistic one"
and for constraint violation of feasible tightened plans.

Proposition 4 is the one that matters, and it is specific to our setting. It makes no exchangeability
assumption on action sequences: the planner's reaction to the bound is part of the object being calibrated.
It requires executing candidate plans in the true system at calibration time, which is exactly what an
exactly re-runnable simulator provides and what offline robot data does not. In the implementation the
open-loop tube and the planner-in-the-loop test use disjoint calibration trajectories.

**Limits to state in the paper.** The guarantee is marginal over tasks, not per task; it is PAC (`δ`), not
almost sure; it covers the task distribution it was calibrated on, not new targets or constraint sets; it
covers open-loop plans (the closed-loop MPC pipeline could be calibrated the same way but is not here); and
it certifies coverage, not optimality: an over-wide tube is valid and useless, which is why regret recovered
is reported next to coverage. With `m` tasks nothing can be certified unless `(1−α)^m ≤ δ` (22 tasks at
`α = δ = 0.1`).

## 6. Weakest points a reviewer would attack, and the answer built in

| Attack | Answer in the design |
|---|---|
| "Known: forecast ≠ control (objective mismatch, arXiv:2611.03690)." | We do not claim the observation. We claim a controlled measurement: exact ground truth, eight to nine architectures, five seeds, bootstrap intervals, two domains, and a metric (REE) with a built-in reference. State the precedents in the introduction. |
| "The ground truth is a simulator (and TORAX's transport is a neural net)." | Say it. The claim is about learned models of a *given* dynamical system, which is what a planner uses; the simulator being imperfect does not change whether its learned copy responds correctly. |
| "Your reactor model is a toy." | It is a standard lumped model validated against the inhour equation, prompt jump, the xenon peak and an independent stiff solver. A point-kinetics model that learned models already get wrong is a stronger result, not a weaker one. KOMODO is future work. |
| "A linear model would do on a 14-dimensional ODE." | DMDc is in the comparison (with delay embedding under partial observability), with persistence as the zero-response reference. |
| "Conformal planning is not new (HALT, 2610.35877, 2606.15594)." | Agreed and cited. Trust horizons and weighted conformal are *baselines* here. What is new is the planner-in-the-loop guarantee (Prop. 4) and exact measurement of coverage on planner-chosen sequences. |
| "Split-conformal coverage does not hold under planner shift." | That is one of our measured results, and Props. 3-4 state what does hold. |
| "The effect of pessimism is confounded with ensembling." | `ens_mean` (ensemble mean, no penalty) and `box` (stay in the training action range) are separate variants; pessimistic variants keep the mean of the model under test. |
| "The oracle is not optimal." | Regret is against the best plan known; the oracle and the model planners share the optimiser, and the fraction of tasks on which the oracle is best is reported. In the fusion domain the target is the trajectory of a hidden programme, so zero tracking error is attainable by construction. |
| "Penalty weights were tuned on test tasks." | Every tunable (MOPO weight, MOReL threshold, tube scaling) is selected on calibration tasks and frozen. MOPO is given the same simulator access as our calibration. |
| "Out-of-distribution is undefined." | Interventions are graded by size (multiples of a reference step), by whether they leave the training action box, and by nearest-neighbour distance to training (state, action) pairs. |
| "Models were selected on forecast error." | Deliberately: that is the standard pipeline being audited. Said explicitly. |
| "Random programmes are not what a plant does." | The reactor task is a load-following manoeuvre with rate and temperature limits; programmes are piecewise holds and ramps within actuator rate limits. |
| "The temporal neural operator is acausal, a strawman." | It is the standard operator formulation (programme to trajectory). We measure the acausal response and also include a causal spatial operator in the fusion domain. |

Two things that could sink the headline and are checked first: (1) forecast and counterfactual rankings may
agree (the 8 December decision point; the rank table gives the answer with an interval), and (2) all models
may be accurate enough at this data size that planners lose nothing. The data-size and planner-budget sweeps
exist to locate the regime where the gap opens rather than to hope for it.

## 7. Changes folded into the implementation

| Conclusion | Where |
|---|---|
| Formal counterfactual metrics with a reference value | `eval/metrics.py`, tests in `tests/test_metrics.py` |
| Action-ranking metric (decision fidelity) | `analysis/stats.py::action_ranking` |
| Causality probe for non-autoregressive models | `eval/counterfactual.py` (`pre_steps`) |
| Graded distance from the training distribution | branch magnitudes, in/out-of-box sequences, kNN distance |
| Linear and persistence lower bounds; multi-step MLP and deep Koopman as simple strong baselines | `models/nets.py` |
| Exact regret decomposition | `analysis/stats.py::plan_arrays`, `tab_planning`, `fig_exploitation` |
| Pessimism baselines reviewers expect: MOPO penalty, MOReL cut-off, training-box constraint, ensemble mean, conformal trust horizon, weighted conformal | `planning/run.py::Variant`, config `plan.variants` |
| Coverage statements and their tests; planner-in-the-loop calibration | `conformal/core.py`, `tests/test_conformal.py` |
| Coverage measured on planner plans, not only on random rollouts | `tab_coverage`, `fig_coverage` |
| Worst-case search against random testing at equal budget, with a model-guided variant where the simulator has no gradient | `search/run.py` |
| Reachable-by-construction targets where an oracle search is too expensive | `planning/run.py::TaskSet.build` |

Not implemented, worth a sentence in the paper or a follow-up: the exact action Jacobian of TORAX (it is
differentiable) against the model's Jacobian; TD-MPC2 (its world model has no observation decoder, so state
counterfactuals cannot be scored; the multi-step latent baselines here are its nearest decodable analogues);
zero-shot time-series foundation models; plan-in-surrogate-then-polish-in-simulator (ref. [10]) as an upper
reference; calibration of the closed-loop MPC pipeline.

## 8. The call for papers

Read on the official page `icwm.cc/call-for-papers/` on 9 December 2026. The dates moved after the first version
of this note (the deadline was 22 December 2026):

- **Confirmed:** deadline 8 January 2027 (AoE); two-phase review (early rejections 20 January 2027, reviews
  9 February, rebuttal 9-16 February, decisions 2 March, camera-ready 23 March); conference 24-26 May 2027,
  New York; 9 pages for the main paper, references and appendices excluded; single-blind, on OpenReview, public
  at submission; at least one author must review; archival; no
  template required; camera-ready at most 10 pages; dual submission allowed; scope includes "learned
  simulators and models of physical interactions", "planning and control", "world-model evaluation,
  benchmarks, and theory".
- **Not confirmed (the proposal states them):** the 9-page limit; single-blind review; OpenReview; immediate
  public posting; the topic headings "Identifiability, causality, and counterfactual reasoning" and
  "Benchmarks, datasets, and evaluation"; any reproducibility requirement.
- A third-party deadline tracker listed a provisional 30 November deadline. **Re-read the official page.**

## 9. To re-check in the week before submission

1. Open and read: arXiv:2611.03690, 2610.02860, 2610.35877, 2606.15594, 2610.25764 (which four systems?), HALT.
2. Search again for learned models of TORAX and for counterfactual evaluation of reactor surrogates.
3. Confirm the unverified bibliographic details in section 1 and the arXiv ids of Learn-then-Test, conformal
   risk control, DMDc and the optimiser's-curse reference, which are cited here from memory.
4. Confirm the call-for-papers items in section 8.
