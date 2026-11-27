"""Where every artefact lives.  All paths derive from the config, so stages find each
other's outputs without passing file names around.

Models are keyed by a hash of everything that influences training (simulator, dataset,
architecture, training settings), not by the experiment name.  Sweep variants that only
change evaluation or planning therefore reuse the already-trained models automatically.
"""
from __future__ import annotations

from pathlib import Path

from icwm.utils.config import config_hash, merge


def root(cfg: dict) -> Path:
    return Path(cfg["root"])


def data_dir(cfg: dict) -> Path:
    return root(cfg) / "data" / cfg["data"]["name"]


def model_cfg(cfg: dict, mname: str) -> dict:
    """Architecture config with its per-model training overrides split off."""
    m = dict(cfg["models"][mname])
    m.pop("train", None)
    return m


def train_cfg(cfg: dict, mname: str) -> dict:
    return merge(cfg["train"], cfg["models"][mname].get("train") or {})


def model_key(cfg: dict, mname: str) -> str:
    t = {k: v for k, v in train_cfg(cfg, mname).items() if k not in ("seeds", "device", "compile", "ckpt_every")}
    return f"{mname}-{config_hash([cfg['sim'], cfg['data'], model_cfg(cfg, mname), t])}"


def model_dir(cfg: dict, mname: str, seed: int) -> Path:
    return root(cfg) / "models" / cfg["data"]["name"] / model_key(cfg, mname) / f"seed{seed}"


def eval_dir(cfg: dict, mname: str, seed: int) -> Path:
    key = config_hash(cfg["eval"])
    return root(cfg) / "eval" / cfg["data"]["name"] / model_key(cfg, mname) / f"seed{seed}" / f"eval-{key}"


def task_dir(cfg: dict) -> Path:
    """Task sets (states, references) depend only on data and task definition: shared by variants."""
    pc = cfg["plan"]
    ctx = max(int(train_cfg(cfg, m)["context"]) for m in cfg["models"])
    key = config_hash([cfg["sim"], cfg["data"], pc["task"], pc["n_tasks"], pc.get("n_calib_tasks"), ctx])
    return root(cfg) / "tasks" / cfg["data"]["name"] / key


def oracle_dir(cfg: dict) -> Path:
    pc = cfg["plan"]
    return task_dir(cfg) / f"oracle-{config_hash([pc['oracle'], pc.get('seed', 0)])}"


def exp_dir(cfg: dict) -> Path:
    """Planning / search / conformal results of one experiment (or sweep variant)."""
    return root(cfg) / "exp" / cfg["name"]


def results_dir(cfg: dict) -> Path:
    return root(cfg) / "results"
