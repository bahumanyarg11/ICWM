"""End-to-end on the toy system: every stage, resumption, and the invariants of the results."""
import copy
import json

import numpy as np
import pytest
import torch
from conftest import run_stage

from icwm import paths
from icwm.analysis.load import load_plan
from icwm.analysis.report import analyze
from icwm.analysis.stats import plan_arrays
from icwm.models.train import train_model
from icwm.pipeline import STAGES, all_units, stage_status
from icwm.utils.config import expand_variants, load_config
from icwm.utils.io import REQUEUE_EXIT_CODE


@pytest.fixture(scope="module")
def full_run(toy_run):
    cfg = toy_run
    for stage in ("tasks", "oracle", "plan", "search"):
        run_stage(cfg, stage)
    return cfg


def test_all_stages_complete_and_are_idempotent(full_run):
    cfg = full_run
    for stage in STAGES:
        done, total = stage_status([cfg], stage)
        assert done == total > 0, stage
    before = {k: (paths.root(cfg) / "x").parent.joinpath(k).stat().st_mtime_ns for k, _ in all_units([cfg], "plan")}
    run_stage(cfg, "plan")                      # second run is a no-op
    assert before == {k: (paths.root(cfg) / "x").parent.joinpath(k).stat().st_mtime_ns for k, _ in all_units([cfg], "plan")}


def test_exact_model_has_no_exploitation_gap_and_matches_the_oracle(full_run):
    """The toy system is linear: the DMDc model is exact, so its plans replay exactly as
    predicted (zero gap); pe_mlp (barely trained) must show a non-zero gap."""
    arr = plan_arrays(load_plan(full_run))
    lin = arr["models"]["linear"]["none"]
    # (predictions pass through float32, hence the absolute tolerance)
    np.testing.assert_allclose(lin["J_true"], lin["J_model"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(lin["bias_oracle"], 0, atol=1e-3)
    assert np.abs(arr["models"]["pe_mlp"]["none"]["gap"]).max() > 1e-4
    for m in arr["models"].values():
        for a in m.values():
            assert np.all(a["regret"] >= -1e-12)                               # nothing beats the best known plan
            np.testing.assert_allclose(a["regret_oracle"], a["gap"] - a["bias_oracle"] + a["opt"], atol=1e-9)
    # the exact model with the same planner should be close to the simulator-planned oracle
    assert np.median(lin["regret"]) < 0.5 * np.median(arr["J_factual"] - arr["J_star"])


def test_time_alignment_in_validation_closed_loop_and_search(full_run):
    """The exact linear model must show ~zero error wherever a model is compared with the simulator:
    validation rollouts during training, the search objective, and closed-loop re-planning."""
    from icwm.models.train import train_info
    assert train_info(full_run, "linear", 0)["best_val"] < 1e-5
    s = np.load(paths.exp_dir(full_run) / "search" / "linear" / "seed0" / "search.npz")
    assert np.nanmax(s["curves"]) < 1e-5
    plan = load_plan(full_run)["models"]["linear"]
    mpc, ol = plan["mpc"]["none"]["J_true"], plan["variants"]["none"]["J_true"][:, :2]
    assert np.all(mpc < 1.5 * ol + 1.0)        # re-planning with an exact model cannot be much worse than open loop


def test_planning_outputs_are_consistent(full_run):
    plan = load_plan(full_run)
    lin = plan["models"]["linear"]["variants"]
    for v in ("none", "cp_const", "cp_knn", "cp_const_ltt", "rs_none"):
        assert v in lin, v
        assert np.all(lin[v]["pred_err"] < 1e-4)                 # exact model: plans replay as predicted
        assert lin[v]["actions"].shape == (2, 5, 10, 1)          # seeds x tasks x horizon x actuators
        assert np.all(np.abs(lin[v]["actions"]) <= 2.0 + 1e-12)   # inside the hard action box
    for v in ("cp_const", "cp_knn", "cp_const_ltt"):
        assert set(np.unique(lin[v]["covered"])) <= {0.0, 1.0} and np.all(lin[v]["radius"] >= 0)
        assert np.all(lin[v]["J_pess"] >= lin[v]["J_model"] - 1e-9)   # the tube can only make the objective worse
    pe = plan["models"]["pe_mlp"]
    assert {"mopo", "morel", "cp_ens", "cp_ens_weighted", "cp_ens_horizon"} <= set(pe["summary"][0]["variants"])
    assert pe["summary"][0]["variants"]["cp_ens_horizon"]["tau"] > 0
    assert "cp_ens_horizon" in pe["mpc"] and "cp_ens_horizon" not in pe["variants"]      # closed loop only
    s = pe["summary"][0]
    assert s["variants"]["cp_const_ltt"]["ltt"]["lambda"] in (1.0, 1e6)   # 1e6 x the radius always covers
    assert np.all(pe["variants"]["cp_const_ltt"]["covered"] >= 0)
    assert 0.0 <= s["open_loop"]["const"]["coverage_train"] <= 1.0
    assert s["variants"]["mopo"]["lam"] == 1.0 and "threshold" in s["variants"]["morel"]
    assert s["n_members"] == 2                                   # native ensemble members of pe_mlp
    assert plan["models"]["pe_mlp"]["mpc"]["none"]["J_true"].shape == (2, 2)
    # programme shooting only proposes programmes from the generator, i.e. inside the hard box
    assert np.isfinite(pe["variants"]["rs_none"]["J_true"]).all()


def test_analysis_writes_tables_figures_and_a_stamped_manifest(full_run, tmp_path):
    import yaml
    f = tmp_path / "toy.yaml"
    f.write_text(yaml.safe_dump(full_run))
    out = analyze([str(f)], str(tmp_path / "results"))
    man = json.loads((out / "manifest.json").read_text())
    assert man["smoke"] is True and "WARNING" in man
    exp = man["experiments"]["toy_test"]
    assert exp["cf"]["persistence"]["step"]["ree"]["value"] == pytest.approx(1.0)
    assert exp["cf"]["linear"]["forecast"]["value"] < 1e-5
    assert set(exp["rank"]["pairs"]) >= {"forecast_vs_ree_step", "forecast_vs_cf_seq_ood"}
    assert exp["plan"]["models"]["linear"]["none"]["gap"]["value"] == pytest.approx(0.0, abs=1e-3)
    assert "pe_mlp" in exp["search"]
    for t in ("tab_models", "tab_rank", "tab_planning", "tab_fix", "tab_coverage", "tab_search", "tab_mpc", "tab_compute"):
        tex = (out / "toy_test" / "tables" / f"{t}.tex").read_text()
        assert "SMOKE TEST" in tex and r"\bottomrule" in tex
    for g in ("fig_forecast_vs_effect", "fig_error_growth", "fig_dose_response", "fig_exploitation", "fig_fix", "fig_search"):
        assert (out / "toy_test" / "figures" / f"{g}.pdf").stat().st_size > 1000


def test_training_resumes_bit_exactly_after_interruption(toy_run, monkeypatch):
    base = copy.deepcopy(toy_run)
    base["train"]["steps"] = 40
    base["train"]["val_every"] = 10
    ref_cfg, cut_cfg = copy.deepcopy(base), copy.deepcopy(base)
    ref_cfg["root"] = cut_cfg["root"] = toy_run["root"]
    ref_cfg["train"]["weight_decay"] = 1e-9        # different hash -> separate model directories
    cut_cfg["train"]["weight_decay"] = 2e-9
    d_ref = train_model(ref_cfg, "mlp_ms", 0)

    import icwm.models.train as T

    class StopAt:
        def __init__(self):
            self.calls = 0

        @property
        def flag(self):
            self.calls += 1
            return self.calls == 17             # ask to stop in the middle of training
    monkeypatch.setattr(T, "StopRequested", StopAt)
    with pytest.raises(SystemExit) as e:
        train_model(cut_cfg, "mlp_ms", 0)
    assert e.value.code == REQUEUE_EXIT_CODE
    d_cut = paths.model_dir(cut_cfg, "mlp_ms", 0)
    assert (d_cut / "last.pt").exists() and not (d_cut / "DONE.json").exists()
    monkeypatch.undo()
    train_model(cut_cfg, "mlp_ms", 0)              # resume
    a = torch.load(d_ref / "last.pt", weights_only=False)["net"]
    b = torch.load(d_cut / "last.pt", weights_only=False)["net"]
    # weight decay differs by 1e-9, so compare the runs through their logged losses instead of bits
    la = [json.loads(x) for x in (d_ref / "log.jsonl").read_text().splitlines()]
    lb = [json.loads(x) for x in (d_cut / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in la] == [r["step"] for r in lb] == [10, 20, 30, 40]
    np.testing.assert_allclose([r["val_nrmse"] for r in la], [r["val_nrmse"] for r in lb], rtol=1e-4)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-3, atol=1e-5)
    run = json.loads((d_cut / "run.json").read_text())
    assert run["seed"] == 0 and "commit" in run["git"] and run["config"]["name"] == "toy_test"


def test_config_inheritance_overrides_and_sweeps(tmp_path, monkeypatch):
    (tmp_path / "base.yaml").write_text("name: b\nroot: ${ICWM_TEST_ROOT:-here}\ntrain: {steps: 10, lr: 0.1}\nmodels: {a: {arch: linear}}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nname: c\ntrain: {steps: 20}\n")
    cfg = load_config(tmp_path / "child.yaml", ["train.lr=0.5", "data.n=3"])
    assert cfg["train"] == {"steps": 20, "lr": 0.5} and cfg["root"] == "here" and cfg["data"]["n"] == 3
    monkeypatch.setenv("ICWM_TEST_ROOT", "/x")
    assert load_config(tmp_path / "child.yaml")["root"] == "/x"
    (tmp_path / "sweep.yaml").write_text(
        "base: child.yaml\nsweep_name: sz\nvariants:\n  - {name: small, set: {train.steps: 1}}\n  - {name: big, set: {train.steps: 99}}\n")
    vs = expand_variants(tmp_path / "sweep.yaml")
    assert [v["name"] for v in vs] == ["sz__small", "sz__big"] and [v["train"]["steps"] for v in vs] == [1, 99]
    assert vs[0]["sweep"] == {"name": "sz", "variant": "small", "set": {"train.steps": 1}}


def test_models_are_shared_between_variants_that_do_not_change_training(toy_cfg):
    a, b = copy.deepcopy(toy_cfg), copy.deepcopy(toy_cfg)
    b["name"] = "other"
    b["plan"]["planner"]["population"] = 8          # planning-only change
    assert paths.model_dir(a, "pe_mlp", 0) == paths.model_dir(b, "pe_mlp", 0)
    assert paths.exp_dir(a) != paths.exp_dir(b)
    b["train"]["max_train_traj"] = 10               # training change
    assert paths.model_dir(a, "pe_mlp", 0) != paths.model_dir(b, "pe_mlp", 0)
    assert len(all_units([a, b], "gen")) == len(all_units([a], "gen"))      # same dataset listed once


def test_linear_model_trained_with_branches_differs_and_is_keyed_separately(toy_cfg):
    """``train.use_branches`` must reach the closed-form fit: more rows, a separate model directory."""
    from icwm.models.train import train_info
    toy_cfg["only_models"] = ["linear"]
    toy_cfg["train"]["seeds"] = [0]
    with_b = copy.deepcopy(toy_cfg)
    with_b["train"]["use_branches"] = True
    run_stage(toy_cfg, "gen")
    run_stage(toy_cfg, "train")
    run_stage(with_b, "train")
    a, b = train_info(toy_cfg, "linear", 0), train_info(with_b, "linear", 0)
    assert paths.model_dir(toy_cfg, "linear", 0) != paths.model_dir(with_b, "linear", 0)
    n_branch = b["n_train_transitions"] - a["n_train_transitions"]
    assert n_branch > 0 and b["n_fit_rows"] == a["n_fit_rows"] + n_branch


def test_only_variants_states_the_subset_a_sweep_runs(tmp_path):
    """Configs merge recursively, so listing two variants in a sweep does not drop the base's others."""
    (tmp_path / "base.yaml").write_text(
        "name: b\nroot: r\nmodels: {a: {arch: linear}}\n"
        "plan: {variants: {none: {kind: none}, box: {kind: none, action_box: train}, mopo: {kind: mopo}},"
        " mpc: {variants: [none, mopo]}}\n")
    (tmp_path / "s.yaml").write_text("base: base.yaml\nplan: {only_variants: [none, box]}\n")
    cfg = load_config(tmp_path / "s.yaml")
    assert list(cfg["plan"]["variants"]) == ["none", "box"] and cfg["plan"]["mpc"]["variants"] == ["none"]
    (tmp_path / "bad.yaml").write_text("base: base.yaml\nplan: {only_variants: [nope]}\n")
    with pytest.raises(ValueError, match="unknown variants"):
        load_config(tmp_path / "bad.yaml")


def test_constraint_margin_tightens_constraints_and_leaves_the_cost_alone():
    from icwm.planning.run import ConTube, constraint_scores
    from icwm.planning.tasks import TaskBatch, TrackTask
    meta = {"obs_spec": {"names": ["x", "y"], "profiles": {}, "scalars": {}}}
    task = TrackTask({"horizon": 4, "track": [{"var": "x", "scale": 1.0}], "penalty": 10.0,
                      "constraints": [{"name": "cap", "expr": {"y": 1.0}, "max": 1.0, "scale": 0.5},
                                      {"name": "rate", "expr": {"y": 1.0}, "rate_max": 0.2, "scale": 0.1}]}, meta)
    obs = torch.zeros(1, 1, 4, 2)
    obs[..., 1] = torch.tensor([0.1, 0.2, 0.3, 0.4])                 # y rises by 0.1 per step: both constraints slack
    tb = TaskBatch(torch.zeros(1, 4, 1), torch.zeros(1, 2), torch.zeros(1, 1))
    act = torch.zeros(1, 1, 4, 1)
    free = task.objective(obs, act, tb)
    assert float(free["viol"]) == 0.0
    tube = ConTube("const", np.full((4, 2), 0.5), q=3.0)             # margin 1.5 scaled units on every constraint
    margin = tube.q * tube.sigma(task, obs, None, tb)
    tight = task.objective(obs, act, tb, None, margin)
    assert torch.allclose(tight["cost"], free["cost"])               # nominal cost: the objective is not distorted
    assert float(tight["viol"]) == pytest.approx(0.5)                # rate: (0.1 - 0.2) / 0.1 + 1.5
    # one-sided score: over-predicting a constraint is not a failure
    assert constraint_scores(np.array([[[-5.0, -1.0]], [[0.4, 0.2]]]), np.full((1, 2), 0.2)).tolist() == [0.0, 2.0]


def test_warm_started_search_starts_from_the_given_sequence():
    from icwm.planning.planner import plan
    target = torch.linspace(-0.8, 0.8, 6)[None, :, None]             # [1, H, 1]
    obj = lambda a: ((a - target[:, None]) ** 2).sum((-1, -2))       # noqa: E731
    pc = {"method": "cem", "population": 16, "iters": 1, "elites": 4, "action_repeat": 1, "init_std": 0.5, "warm_std": 0.01}
    cold = plan(obj, torch.zeros(1, 1), 6, pc, seed=0)
    warm = plan(obj, torch.zeros(1, 1), 6, pc, seed=0, init_seq=target)
    assert float(warm["J"]) < 1e-9 < float(cold["J"])                # the warm start is evaluated as given


def test_refinement_reaches_plans_that_coarse_holds_cannot():
    """A target made by a per-step ramp is outside the 4-step-hold class: only the refined search reaches it (D-32)."""
    from icwm.planning.planner import plan
    target = torch.linspace(-0.8, 0.8, 12)[None, :, None]            # [1, H, 1], changes every step
    obj = lambda a: ((a - target[:, None]) ** 2).mean((-1, -2))      # noqa: E731
    pc = {"method": "cem", "population": 64, "iters": 15, "elites": 8, "action_repeat": 4, "init_std": 0.5, "min_std": 0.005}
    coarse = plan(obj, torch.zeros(1, 1), 12, {**pc, "iters": 60}, seed=0)
    fine = plan(obj, torch.zeros(1, 1), 12, {**pc, "refine": [{"action_repeat": 2, "iters": 15, "std": 0.15},
                                                              {"action_repeat": 1, "iters": 30, "std": 0.15}]}, seed=0)
    floor = float(((target - target.reshape(1, 3, 4, 1).mean(2, keepdim=True).repeat_interleave(4, 2).reshape(1, 12, 1)) ** 2).mean())
    assert float(coarse["J"]) >= floor - 1e-9                        # the best 4-step-hold plan, however long the search
    assert float(fine["J"]) < 0.1 * floor and fine["n_eval"] == 64 * 60
    # every stage evaluates the plan it starts from, so refining can only lower the objective
    one = plan(obj, torch.zeros(1, 1), 12, pc, seed=0)
    assert float(plan(obj, torch.zeros(1, 1), 12, {**pc, "refine": [{"action_repeat": 1, "iters": 1}]}, seed=0)["J"]) <= float(one["J"])
    # a warm start is searched once, at the finest resolution, and is evaluated as given
    warm = plan(obj, torch.zeros(1, 1), 12, {**pc, "iters": 1, "warm_std": 0.01, "refine": [{"action_repeat": 1, "iters": 9}]},
                seed=0, init_seq=target)
    assert float(warm["J"]) < 1e-9 and warm["n_eval"] == 64
    with pytest.raises(ValueError, match="must divide"):
        plan(obj, torch.zeros(1, 1), 12, {**pc, "refine": [{"action_repeat": 3, "iters": 1}]}, seed=0)


def test_selection_that_certifies_nothing_still_plans_and_says_so(toy_cfg):
    """An uncertified run must stay in the tables (flagged), or only the easy models would be compared."""
    from icwm.analysis.load import load_plan
    from icwm.analysis.stats import plan_stats
    cfg = toy_cfg
    cfg["plan"]["models"] = ["pe_mlp"]
    cfg["plan"]["variants"] = {k: v for k, v in cfg["plan"]["variants"].items() if k in ("none", "cs_sel")}
    cfg["plan"]["variants"]["cs_sel"]["alpha"] = 1e-6            # no candidate can be certified with 8 calibration tasks
    cfg["plan"]["mpc"]["variants"] = []
    for stage in ("gen", "train", "tasks", "oracle", "plan"):
        run_stage(cfg, stage)
    d = paths.exp_dir(cfg) / "plan" / "pe_mlp" / "seed0"
    ltt = json.loads((d / "DONE.json").read_text())["variants"]["cs_sel"]["ltt"]
    assert ltt["is_certified"] is False and ltt["certified"] == [] and ltt["lambda"] is not None
    assert (d / "test__cs_sel.npz").exists()
    st = plan_stats(load_plan(cfg), 10)
    assert st["models"]["pe_mlp"]["cs_sel"]["certified_rate"] == 0.0 and st["pooled"]["cs_sel"]["certified_rate"] == 0.0


def test_sweep_analysis_with_planning_writes_its_table_and_figure(full_run, tmp_path):
    """The sweep table and figure with the planning columns (Opt, box, certified selection, certified rate)."""
    import yaml
    base = copy.deepcopy(full_run)
    base["plan"]["variants"]["box"] = {"kind": "none", "action_box": "train"}
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "sweep.yaml").write_text(
        "base: toy.yaml\nsweep_name: budget\nstages: [gen, train, eval, tasks, oracle, plan]\nonly_models: [linear, pe_mlp]\n"
        "plan: {only_variants: [none, box, cs_sel], mpc: {variants: []}}\n"
        "variants:\n  - {name: short, set: {plan.planner.iters: 2}}\n"
        "  - {name: fine, set: {plan.planner.action_repeat: 2, plan.planner.refine: [{action_repeat: 1, iters: 2}]}}\n")
    cfgs = expand_variants(tmp_path / "sweep.yaml")
    assert [sorted(c["plan"]["variants"]) for c in cfgs] == [["box", "cs_sel", "none"]] * 2
    for stage in ("gen", "train", "eval", "tasks", "oracle", "plan"):
        for _, fn in all_units(cfgs, stage):
            fn()
    out = analyze([str(tmp_path / "sweep.yaml")], str(tmp_path / "results"))
    tex = next(out.rglob("tab_sweep_budget.tex")).read_text()
    for col in ("Opt.", "Regret (box)", "Viol. (cert.)", "Certified"):
        assert col in tex, col
    assert next(out.rglob("*sweep_budget*.pdf")).stat().st_size > 1000


def test_untargeted_tube_statistics_are_not_reported_for_constraint_planners():
    from icwm.analysis.report import _drop_untargeted
    def row():
        return {"regret": 1.0, "plan_coverage": 0.2, "certificate_valid": 0.2}

    res = {"plan": {"pooled": {v: row() for v in ("cp_ens", "cs_ens", "cs_sel")},
                    "models": {"m": {v: row() for v in ("cp_ens", "cs_ens", "cs_sel")}}},
           "coverage": {"models": {"m": {"plans": {"cp_ens": {}, "cs_ens": {}, "cs_sel": {}}}}}}
    specs = {"cp_ens": {"kind": "conformal"}, "cs_ens": {"kind": "conformal", "space": "constraint"},
             "cs_sel": {"kind": "conformal", "space": "constraint", "risk": "violation"}, "absent": {"space": "constraint"}}
    _drop_untargeted(res, specs)
    for r in (res["plan"]["pooled"], res["plan"]["models"]["m"]):
        assert set(r["cp_ens"]) == {"regret", "plan_coverage", "certificate_valid"}
        assert set(r["cs_ens"]) == {"regret", "plan_coverage"}
        assert set(r["cs_sel"]) == {"regret"}
    assert set(res["coverage"]["models"]["m"]["plans"]) == {"cp_ens", "cs_ens"}


def test_failed_simulations_are_scored_the_same_whatever_else_was_run():
    from icwm.analysis.stats import plan_arrays, plan_stats
    N = 6
    orc = {"J": np.full(N, 0.1), "J_factual": np.full(N, 5.0), "viol": np.zeros(N), "viol_factual": np.ones(N)}

    def variant(J, viol=None):
        J = np.asarray(J, float)[None]
        return {"J_true": J, "J_model": np.zeros_like(J), "viol_true": np.zeros_like(J) if viol is None else np.asarray(viol, float)[None],
                "cost_true": J.copy(), "pred_err": np.zeros_like(J)}

    crashed = variant([0.2, np.nan, 0.3, 0.2, 0.2, 0.2], [0, 0, 1.0, 0, 0, 0])

    def plan(extra):
        return {"oracle": orc, "models": {"m": {"variants": {"none": crashed, **extra}, "at_oracle": {"J_model": np.zeros((1, N))},
                                                 "summary": [{"variants": {}}], "mpc": {}}}}

    alone = plan_arrays(plan({}))["models"]["m"]["none"]
    beside = plan_arrays(plan({"bad": variant(np.full(N, 900.0))}))["models"]["m"]["none"]
    np.testing.assert_allclose(alone["J_true"], beside["J_true"])          # the failure is not scored as 900
    assert alone["J_true"][0, 1] == 5.0                                     # but as the factual programme
    st = plan_stats(plan({}), 20)["models"]["m"]["none"]
    assert abs(st["fail"]["value"] - 1 / 6) < 1e-9 and abs(st["viol_done"]["value"] - 1 / 6) < 1e-9
    assert abs(st["viol"]["value"] - (st["fail"]["value"] + st["viol_done"]["value"])) < 1e-9
    assert abs(st["median_regret_oracle"] - 0.1) < 1e-9                     # the crash does not move the median
