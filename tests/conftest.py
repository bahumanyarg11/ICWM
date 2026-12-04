import copy

import numpy as np
import pytest
import torch

from icwm.pipeline import all_units

torch.set_num_threads(2)

TOY = {
    "name": "toy_test",
    "sim": {"name": "toy"},
    "data": {
        "name": "toy_v1", "seed": 7, "n_traj": 60, "traj_len": 40, "shard_size": 20,
        "splits": {"train": 0.5, "val": 0.1, "calib": 0.2, "test": 0.2},
        "branch": {
            "horizon": 10, "min_t": 8,
            "points_per_traj": {"train": 1, "val": 0, "calib": 2, "test": 2},
            "kinds": {
                "train": [{"kind": "seq", "dist": "train"}],
                "calib": [{"kind": "seq", "dist": "train"}, {"kind": "seq", "dist": "ood"}],
                "test": [{"kind": "single", "mag": 1.0}, {"kind": "single", "mag": 2.0}, {"kind": "step", "mag": 1.0},
                         {"kind": "seq", "dist": "train"}, {"kind": "seq", "dist": "ood"}],
            },
        },
    },
    "train": {"seeds": [0, 1], "steps": 60, "batch": 32, "lr": 2e-3, "weight_decay": 0.0, "warmup": 5, "grad_clip": 1.0,
              "window": 8, "context": 3, "val_every": 20, "val_horizon": 10, "val_windows": 64, "ckpt_every": 10,
              "amp": False, "compile": False, "use_branches": False, "max_train_traj": None, "device": "cpu"},
    "models": {
        "persistence": {"arch": "persistence"},
        "linear": {"arch": "linear", "ridge": 1e-12},
        "mlp_ms": {"arch": "mlp_ms", "hidden": 16, "layers": 1, "rollout_train": 4},
        "pe_mlp": {"arch": "pe_mlp", "ensemble": 2, "hidden": 16, "layers": 1},
    },
    "eval": {"split": "test", "horizon": 10, "pre_steps": 2, "sign_tau": 1e-6, "key_vars": ["pos"], "knn_ref": 200, "batch": 512},
    "plan": {
        "seed": 0, "n_tasks": 5, "n_calib_tasks": 8, "models": ["linear", "pe_mlp"],
        "task": {"horizon": 10, "track": [{"var": "pos", "scale": 0.1, "target": {"range": [-0.5, 0.5]}}],
                 "action_smooth": 0.0, "penalty": 100.0,
                 "constraints": [{"name": "speed", "expr": {"vel": 1.0}, "max": 3.0, "scale": 0.1}]},
        "planner": {"method": "cem", "population": 64, "iters": 4, "elites": 8, "action_repeat": 1, "init_std": 0.5,
                    "action_box": "full"},
        "oracle": {"method": "cem", "population": 64, "iters": 6, "elites": 8, "action_repeat": 1, "init_std": 0.5, "chunk": 5},
        "conformal": {"alpha": 0.2, "delta": 0.5, "calib_dist": ["train", "ood"], "floor": 0.1, "knn_ref": 100},
        "variants": {
            "none": {"kind": "none"},
            "mopo": {"kind": "mopo", "lambdas": [1.0]},
            "morel": {"kind": "morel", "quantile": 0.9},
            "cp_const": {"kind": "conformal", "scale": "const", "calib": "open"},
            "cp_ens": {"kind": "conformal", "scale": "ens", "calib": "open"},
            "cp_knn": {"kind": "conformal", "scale": "knn", "calib": "open"},
            "cp_ens_weighted": {"kind": "conformal", "scale": "ens", "calib": "weighted"},
            "cp_ens_horizon": {"kind": "conformal", "scale": "ens", "calib": "open", "mode": "horizon", "tau_quantile": 0.5,
                               "mpc_only": True},
            "cp_const_ltt": {"kind": "conformal", "scale": "const", "calib": "ltt", "lambdas": [1.0, 1e6]},
            "cs_ens": {"kind": "conformal", "space": "constraint", "scale": "ens", "calib": "open"},
            "cs_sel": {"kind": "conformal", "space": "constraint", "scale": "const", "calib": "ltt", "risk": "violation",
                       "select": "bonferroni", "lambdas": [0.5], "boxes": ["full", "train"]},   # 2 candidates: certifiable with 8 tasks
            "rs_none": {"kind": "none", "planner": {"method": "programme", "population": 4, "dist": "ood"}},
            "rs_cp_select": {"kind": "conformal", "scale": "const", "calib": "selection",
                             "planner": {"method": "programme", "population": 2, "dist": "ood"}},
        },
        "mpc": {"variants": ["none", "cp_ens_horizon", "cs_sel"], "n_tasks": 2, "replan_every": 2,
                "planner": {"population": 32, "iters": 2, "first_iters": 3, "warm_start": True, "warm_std": 0.2}},
    },
    "search": {"seed": 0, "n_states": 2, "horizon": 10, "budget": 16, "population": 8, "action_repeat": 1, "box": "train",
               "models": ["linear", "pe_mlp"]},
    "analysis": {"n_boot": 20},
    "smoke": True,
}


@pytest.fixture()
def toy_cfg(tmp_path):
    cfg = copy.deepcopy(TOY)
    cfg["root"] = str(tmp_path / "runs")
    return cfg


def run_stage(cfg, stage):
    for _, fn in all_units([cfg], stage):
        fn()


@pytest.fixture(scope="session")
def toy_run(tmp_path_factory):
    """Toy experiment run once through data generation, training and evaluation."""
    cfg = copy.deepcopy(TOY)
    cfg["root"] = str(tmp_path_factory.mktemp("toy") / "runs")
    for stage in ("gen", "train", "eval"):
        run_stage(cfg, stage)
    return cfg


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
