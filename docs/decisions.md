# Decisions made without the author

The author was offline while this repository was built. Every choice that was not dictated by the proposal
is listed here with its reason, so it can be reversed. Each one is a config value or a small, local piece of
code. "Measured here" means on the 4-core, CPU-only machine the repository was built on.

## Scope and framing

**D-01. The paper is positioned as an exact audit plus a planner-in-the-loop guarantee, not as "conformal
planning".** The literature check (docs/novelty_and_positioning.md) found 2026 papers on conformal calibration
of world models under policy shift, conformal trust horizons and conformal MPC in a latent world model. Those
methods are therefore implemented as baselines, and the element kept as ours is calibration of the whole
plan-then-execute pipeline (Learn-then-Test), which needs a re-runnable simulator.

**D-02. "Counterfactual" is used for "re-run from the saved state under a different action".** With a
deterministic simulator and exact state restore this coincides with the interventional query; the note
states this explicitly because causality reviewers will check the term.

## Simulators

**D-03. TORAX is pinned to 2.0.0 (with jax/jaxlib 0.12.1, fusion_surrogates 0.4.8).** 2.0.0 is the current
release and the only one tested. The adapter uses `torax.experimental.make_step_fn`, which is not a stable
API; the adapter refuses to run on any other version rather than fail obscurely. (Gym-TORAX pins 1.4.x and was
not used.) Python 3.13 was used here.

**D-04. TORAX scenario: the shipped ITER-hybrid ramp-up example, QLKNN transport, Newton-Raphson solver, 25
cells, 1 s control interval.** Newton-Raphson costs about 0.10-0.14 s per interval (measured here) against
about 8 ms for the linear solver, but the linear solver has no convergence check and gave visibly different
trajectories at this step size (core T_e 24.6 vs 28.9 keV after 20 s in the prototype). The ground truth should
be the converged solve. `sim.solver: linear` remains available if compute is short. Consequence to state in
the paper: TORAX's turbulent transport is itself a neural surrogate.

**D-05. KOMODO is a documented stub** (`src/icwm/sims/komodo.py`). It was not available here and its input
and restart conventions could not be checked. The stub lists exactly what an adapter must provide.

**D-06. Seven TORAX actuators; the plasma current is commanded as a ramp rate.** Multi-MA jumps of the current
within one interval break the solver. Commanding dI_p/dt in [-0.5, 0.5] MA/s (integrated by the adapter, with
end stops at 3 and 15 MA) makes every action in the box executable as given, so there is no hidden clipping
between what a model is told and what the simulator does. The same design is used for the reactor rods
(speed command, position is state).

**D-06b. The TORAX observation carries the rotational transform iota = 1/q on the grid, not q (2 Dec 2026).**
The first full dataset (`torax_v1`) observed q on the 25 cells. When the core current density collapses (a
current hole) q on the inner cells diverges: in a regenerated sample of 146 test trajectories q reached
4.9e6 on cell 2, and 0.7 % of all states had a cell above q = 20. These are ordinary programmes, not solver
failures, and every value is finite, so nothing was dropped. Because all metrics are sums of squares in
units of the training standard deviation, one such branch decided the result: in the `single` category a
single branch carried 99.9 % of the true-effect energy (effect RMS 495 against a per-branch median of
0.013), which is why the first TORAX tables showed REE = 1 and identical CF errors for every model. With
iota the same sample gives an effect RMS of 0.05 with 4 % in the largest branch; out-of-range sequences go
from 79 % in one branch to 6 %. iota is the quantity the flux equation actually evolves and it goes
smoothly to zero where q diverges. The scalars `q95` and `q_min` are bounded and stay as they are (the
planning constraint on `q_min` is unchanged). `sim.q_profile: q` restores the old layout for reading v1.

A second, smaller cause is handled in the normaliser: cells pinned by a boundary condition (the pedestal-top
temperature is exactly 1 keV in 99.9 % of states, standard deviation 0.014 keV) turned rare small
excursions into 40 "standard deviations". `train.profile_std_floor: 0.05` floors the scale of each profile
cell at 5 % of its profile's RMS scale. It is set only in the TORAX configs, so reactor model keys and
results are unchanged.

Consequences: datasets are renamed `torax_v2` (and `*_pilot_v2`, `*_trimmed_v2`, `smoke_torax_v2`), so
data, models, tasks and evaluations are regenerated under new paths and nothing from v1 is reused by
accident. The planning task tracks the iota profile with scale 0.015 (the same tolerance relative to the
profile's spread as 0.2 was for q). The analysis now records `effect_top1pct_share` per category in the
manifest so that a category decided by a handful of branches is visible. All TORAX numbers pushed on
1 Dec 2026 (`results/torax_main/`) are superseded; the reactor numbers are not affected.

**D-07. Reactor model.** Six-group point kinetics, iodine/xenon, one fuel and one coolant node, rod bank with
S-shaped integral worth, coolant flow and inlet temperature with first-order lags; parameters are typical
lumped PWR values (3000 MWth, beta = 650 pcm, Lambda = 20 microseconds, Doppler -2.5 pcm/K, moderator
-20 pcm/K, equilibrium xenon worth about 2.15 %). "Rod bank" lumps rods and boron: total worth 3 %.
Three actions (rod speed, flow setpoint, inlet-temperature setpoint). Control interval 30 s, so prompt and
fast delayed dynamics are sub-step, delayed groups and thermal lags are resolved, and xenon drifts over an
episode (initial iodine/xenon are randomised by +-30 % so that drift matters).

**D-08. Reactor integrator: fixed-step L-stable Rosenbrock (ROS2), 0.5 s sub-step, analytic Jacobian, batched
NumPy.** Fixed steps make trajectories a pure function of (state, actions), so branching is bit-for-bit
exact, and batching lets the oracle planner evaluate hundreds of candidates at once. Accuracy against SciPy
Radau at tight tolerance: 1.5e-4 relative over a 20-minute manoeuvre (5e-5 at 0.25 s). Matrix-vector products
use `einsum` instead of BLAS because BLAS selects kernels by array shape, which made a row's result depend on
the batch size at the 1e-16 level; with `einsum` single and batched rollouts agree bit-for-bit (tested).

**D-09. No scram or protection system in the reactor model.** A trip would add a discontinuity that dominates
the error statistics. Programme ranges keep the plant inside a sane envelope instead (tested).

**D-10. Failed simulations.** A TORAX trajectory that fails is regenerated from the next deterministic
sub-seed (up to 8 times); a failed branch is dropped and counted in the shard log. This selects against
action programmes the solver cannot follow; the counts are recorded so the paper can report them.

## Data

**D-11. Action programmes are piecewise holds and rate-limited moves, not white noise.** White-noise actions
killed half of the TORAX episodes in the prototype and are not what an operator does. The "train"
distribution stays inside a sub-box of the physical action range; the "ood" distribution uses the full range
and (TORAX) twice the rate. The sub-box is what "inside / outside the training action distribution" means.

**D-12. Interventions.** Single-step, sustained, and whole-sequence, sized in multiples of a reference step
(a quarter of the training range of the actuator), sign random, flipped if a hard limit would cancel it.
The size actually applied after clipping is what is stored.

**D-13. Splits are by trajectory, decided by a hash of (seed, trajectory id): 70 / 5 / 12.5 / 12.5 %
train / val / calib / test.** Branches live in the split of their trajectory. Test and calibration
trajectories get the full branch battery; training trajectories get one in-distribution sequence branch,
used only by the "train on branches" ablation.

**D-14. Simulator states are not stored in the dataset.** Any state can be rebuilt by replaying the
trajectory from its seed; the task stage does this once, checks that the replay reproduces the stored
observations, and caches the states. This keeps the dataset simulator-agnostic and doubles as an integrity
check.

**D-15. Data sizes.** Reactor: 10,000 trajectories of 160 steps (as in the proposal). TORAX: 5,000
trajectories of 60 steps with branches, about 700k simulated intervals, about 25-35 CPU-hours; the proposal's
150 CPU-hours leaves room to double this.

## Models and training

**D-16. Models.** As proposed: probabilistic ensembles (MLP, GRU), an RSSM, a small causal transformer, a
neural operator. Added: persistence and linear DMDc as lower bounds, a multi-step-trained MLP and a deep
Koopman model as simple strong baselines. The neural operator is the programme-to-trajectory operator along
time (works in both domains; non-causal by construction, which the evaluation probes), plus a causal
spatial FNO on the radial grid for TORAX. TD-MPC2 is not included: its world model has no observation
decoder, so state counterfactuals cannot be scored.

**D-16a. Two fixes found by a local learning check** (320 reactor trajectories, 2,500 steps on CPU; a
plumbing check, not a result). (i) The probabilistic ensembles are trained with beta-NLL (beta = 0.5):
with the plain Gaussian NLL their rollout error was about eight times that of the deterministic MLP after
the same number of steps, the known failure of NLL to fit the mean where predicted variance is large.
(ii) The Koopman model decodes the *change* from the starting observation and re-encodes every
`rollout_train` steps: with an absolute decoder and free-running latent dynamics it was worse than
persistence. After both, every architecture reached a validation error of 0.02-0.04 against 0.60 for
persistence in that check.

**D-17. Model selection uses validation forecast error.** That is the standard pipeline the paper audits.
All models share the optimiser, schedule, context length (8 observations) and number of steps.

**D-18. Ensemble disagreement for non-ensemble architectures comes from the other seeds of the same
architecture.** This gives every architecture the same pessimism baselines without extra training. The mean
prediction stays that of the model under test, so pessimism is not confounded with ensembling
(`ens_mean` isolates the latter).

**D-19. Predictions pass through float32.** Simulators are float64; models and their inputs are float32 for
GPU speed. Agreement with an exact model is therefore about 1e-7 in normalised units, far below any model
error.

**D-20. Transformer context covers context + rollout horizon and equals its training window.** Otherwise
positions beyond the training window would be used untrained (caught in review). Rollouts use a key/value
cache; without it planning with the transformer would have dominated the GPU budget.

## Evaluation, planning, the fix

**D-21. Relative effect error is a ratio of sums**, so branches with a tiny true effect do not dominate.

**D-22. Tasks.** Reactor: follow a power ramp to a random level between 55 and 102 % with limits on
overpower, power rate, hot-leg and fuel temperature. TORAX: track the T_e and q profiles of a *hidden
reference programme* simulated from the task state, with limits on Greenwald fraction, q_min >= 2 and
internal inductance (values set from a pilot dataset so that each limit is active on some tasks). Tasks
start only from states that satisfy the level constraints with a margin.

**D-23. Oracle.** Reactor: the same CEM planner run in the simulator (batched). TORAX: the hidden reference
programme, whose tracking error is zero by construction, because a simulator search would cost about an hour
per task. Regret is measured against the best plan known per task (oracle or any replayed plan).

**D-24. The planner searches the full physical action box by default.** Restricting it to the training box
is one of the baselines (`box`), not the default: a planner must be allowed to leave the data to exploit a
model.

**D-25. Open-loop plan-then-replay is the headline protocol; closed-loop MPC is reported for two variants.**
The exploitation gap is only well defined for a plan the model fully predicted; feedback partly hides it.

**D-25a. The trust-horizon baseline is evaluated in closed loop only.** A plan cut at its trust horizon
is meant to be re-planned there; replayed open loop, its untrusted tail is executed blindly (with a rate
actuator it runs away), which a local check confirmed. It therefore appears in `tab_mpc`, not `tab_fix`.

**D-25b. A plan "violates" a constraint when its worst violation exceeds a tenth of the constraint's
scale** (`plan.task.viol_tol`, e.g. 0.1 % power). Constraints are penalties and good plans graze them;
counting any positive overshoot would label a 1e-5 excursion a violation. The mean worst violation is
reported as well, and the oracle's own violation rate is printed in the caption of `tab_planning`.

**D-26. Constraint handling by penalty** (weight 100 on linear + quadratic violation). The same functional
scores model rollouts and simulator replays, so J is comparable across them.

**D-27. Tunables of the baselines are chosen on calibration tasks** with simulator replay (the same access
our calibration uses), then frozen.

**D-28. The selection-adjusted tube (Prop. 3) is calibrated on rollouts drawn like the planner's candidates:**
same programme distribution and the same feasibility filter on start states. The match is close but not
exact (tasks take one state per trajectory, calibration branches up to two); stated in the note.

**D-29. Simulator failure during replay counts as the worst plan seen for that task and as a violation.**

**D-30. Worst-case search uses CEM, not gradients.** The lab's method is gradient-based on a differentiable
model; the reactor simulator has no gradients and TORAX gradients through the adapter were not set up. A
"guided" variant starts the search where the models disagree most, which is the closest gradient-free
analogue. Search runs inside the training action box by default (worst case *within* the data's support).

**D-30. The planner must be converged before any planning number is read (4 Dec 2026).** The first reactor
runs used CEM with 512 candidates and 12 iterations. In the pushed `reactor_main` manifest the regret of the
unconstrained planner for the accurate models is almost entirely the `Opt` term of the decomposition
(MLP: regret 2.13 = Gap 0.13 + Opt 1.92 - Bias(-0.08)): the model itself rates the oracle's plan better than the
plan its own planner returned. A local reproduction (1,200 trajectories, MLP trained 4,000 steps, 60 tasks, not a
result) shows the cause directly, with no simulator involved: at 12 iterations the planner's plan has model
objective 2.44 and the model predicts a violation on 27 % of tasks; at 30 iterations 0.054 and 0 %; at 40
(1,024 candidates) 0.026. Replayed in the simulator, the unconstrained planner goes from regret 2.57 and 32 %
violations to 0.17 and 7 %. So the "18-45 % violations" of the first tables measured the optimiser, not the
models, and the training action box helped mainly because a smaller box is easier to search (box: regret 0.65
at 12 iterations, 0.08 at 30). The closed loop was worse: 256 candidates, 5 iterations, cold start every re-plan.

Changes: `plan.planner.iters` 12 -> 30 (reactor; provisional for TORAX), reactor oracle 25 -> 40 iterations (the
model-based plan beat the oracle on half the tasks at 30 iterations, so the oracle was slightly short too),
closed loop warm-starts each re-plan from the rest of the previous plan (`warm_start`, `first_iters`),
`scripts/planner_convergence.py` prints the convergence table for a trained model, and the planner-budget
sweeps keep the old budget as one of their points. The sweep tables now print `Opt`. All planning results
computed with the old budget (reactor main, calibration, horizon, cf_training) are superseded; counterfactual
evaluation, search and training are unaffected.

**D-31. The fix is a calibrated margin on the constraints plus certified selection of the planner (4 Dec 2026).**
Why the state tube lost: (i) it inflates the tracking cost by the tube radius, so the planner trades tracking
for low disagreement; (ii) it tightens a rate limit by `r_t + r_{t-1}` although consecutive errors nearly
cancel, and with a limit of 0.025 per step and a reference ramp of 0.02 the tightened problem is infeasible
for any useful plan; (iii) once infeasible, the penalty trades one constraint against another and true
violations go *up* with the tube size. With a converged planner the smallest tube on the LTT grid still costs
11-26 in objective against 0.15 without it (local run, calibration tasks).

The replacement keeps the same two-level argument and changes what it is applied to:
1. *Constraint-space margin* (`space: constraint`, `ConTube`): the split-conformal score is the one-sided
   error of each constraint function, `(g_true - g_pred)_+ / sigma`, with `sigma` the member spread of `g` plus a
   floor. Constraints are tightened by `q * sigma`; the cost stays nominal.
2. *Certified selection* (`calib: ltt, risk: violation, select: bonferroni`): candidates are margin sizes
   (including zero) crossed with action boxes (`boxes: [full, train]`). Each is run through the whole
   plan-then-replay pipeline on the calibration tasks; a candidate is certified if the binomial p-value of its
   *violation count* is below delta / m. With probability 1 - delta every certified candidate has violation
   probability <= alpha on new tasks, planner reaction included, so the cheapest certified candidate on the
   calibration tasks is chosen. Bonferroni replaces fixed-sequence testing because the risk is not monotone
   in the margin (point iii). The training box is a member of the family, so whenever it certifies the
   selection is at least as cheap on the calibration tasks, and it carries a guarantee the box alone lacks.

Local evidence (same caveats; calibration tasks, 80 per model): with the member-scaled margin at half the
conformal quantile the MLP has 0 violations at objective 0.27 (0.15 with no margin), the ensemble MLP 0
violations at 0.30 (0.53 and 3.7 % violations with no margin): the margin costs roughly 0.1 where the state
tube cost 11-26. **Not yet measured: the selected planner on held-out test tasks, against the box, on any
model.** The local runs were stopped when the laptop ran out of memory and disk. For accurate reactor models
the expected outcome is that zero margin already certifies; the method earns its place where models are
genuinely exploited (linear, TNO, small data, partial observation, TORAX).

**D-32. TORAX plans are searched coarse-to-fine, down to one action per step (5 Dec 2026).** The convergence
check on the trained `torax_v2` models (run log 9.7) is flat after 30 iterations but flat at the wrong level: the
models give the reference programme a median objective of 0.006-0.007 and the planner's own plan 0.09-0.11 at 30
iterations and 0.075-0.09 at 60. The models rate a plan they were shown about 13 times better than anything the
planner can find. The reason is the plan class, not the iteration count: the TORAX targets are produced by
programmes that ramp every step with segment boundaries at arbitrary steps (`TORAXSim.sample_programme`), and
the planner held each action for 4 steps. No amount of search over 4-step holds reaches such a target. Left
alone, every accurate TORAX model would carry a regret floor of about 0.1 that is `Opt`, not model error: the
reactor mistake (D-30) in a milder form. The reactor is not affected: there the oracle is the same planner with
the same 3-step holds run in the simulator, so the plan class of the reference and of the model-based planner
coincide.

Fix: `plan.planner.refine`, a list of stages run after the main search, each started from the best plan so far
at a finer `action_repeat` (`planner.plan`). TORAX: 20 iterations at 4-step holds, 20 at 2, 40 at 1
(`min_std` 0.005 so the last stage can settle). Each stage evaluates the plan it starts from, so the objective
never rises; closed-loop re-plans, which start from the previous fine plan, run once at the finest resolution.
A cold search at one action per step was rejected: 100 dimensions from a flat start converges slower than
coarse-to-fine at equal cost. On a stand-in with the TORAX dimensions (20 steps, 5 actuators, targets from
ramp-and-hold programmes, tracking tolerance set so that 4-step holds sit 13 times above the reference plan, as
measured) the 20+20+40 schedule ends within 10 % of the reference plan's objective, with plans as smooth as the
reference (step-to-step RMS 0.085 vs 0.089); 4-step holds stay at 13 times after 60 iterations. **The stand-in
is not a TORAX model: the check that counts is `scripts/planner_convergence.py` on the trained models**, which
now compares against reference-programme oracles and states the acceptance rule. `sweeps/torax_planner_budget`
keeps the hold-only budgets as the evidence. Cost: 80 instead of 30 iterations per plan.

## Engineering

**D-31. Models are stored under a hash of everything that affects training**, experiments under their name.
Sweep variants that only change planning reuse trained models; task sets and oracles are shared the same way.
A planning or search directory refuses to continue with a different configuration.

**D-32. Units are packed into array tasks** (array task i runs units i, i+N, ...), because most units are
minutes long. Search is a CPU stage (its cost is simulator rollouts); planning is a GPU stage whose TORAX
replays run on a worker pool so the GPU does not idle.

**D-33. Delta is the primary system; DeltaAI is optional.** DeltaAI is aarch64 and TORAX/JAX on it was not
tested; all models are small enough for A40s.

**D-34. Smoke and pilot configs carry `smoke: true`**, which stamps every table caption, figure and the
manifest, and sends output to `results_smoke`.

**D-35. A plan on which the simulator fails is scored as the factual programme of its task**, and counted as a
violation. Before, it was scored as the worst plan any planner produced for that task, so the mean regret of a
planner depended on which other planners were run beside it: the same TORAX configuration gave a mean regret of
29.8 in `torax/main` (13 planners) and 0.7 in `sweeps/torax_planner_budget` (3 planners). About 5 % of planned
TORAX programmes do not complete, against 0 % on the reactor, so TORAX means were a failure count times an
arbitrary penalty. The new score is fixed per task (normalised regret 1). Tables also report the failure rate
(`Fail`), the median regret, which a few failures do not move, and the completed plans that break a constraint
(`Constr.`, with `Viol. = Constr. + Fail`). `Viol.` is unchanged: it is the quantity the selection certifies, and
calibration already counted a failure as a violation. Reactor numbers do not change (no failures). Analysis only:
no stage needs re-running.
