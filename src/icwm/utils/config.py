"""YAML configs with inheritance, dotted overrides and environment expansion.

A config file may contain ``base: other.yaml`` (path relative to the file); the
base is loaded first and the file is merged on top (dicts merge recursively,
everything else replaces).  ``${VAR}`` / ``${VAR:-default}`` are expanded from
the environment.  Command-line overrides are ``a.b.c=value`` with YAML-typed
values.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        def sub(m: re.Match) -> str:
            val = os.environ.get(m.group(1), m.group(2))
            if val is None:
                raise KeyError(f"environment variable {m.group(1)} is not set and has no default")
            return val
        return _ENV.sub(sub, v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def merge(a: dict, b: dict) -> dict:
    """Return ``a`` updated recursively with ``b`` (inputs are not modified)."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if p not in d or not isinstance(d[p], dict):
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    d: Any = cfg
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def load_raw(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is not None:
        cfg = merge(load_raw((path.parent / base).resolve()), cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str] | dict | None) -> dict:
    cfg = copy.deepcopy(cfg)
    if not overrides:
        return cfg
    if isinstance(overrides, dict):
        items = list(overrides.items())
    else:
        items = []
        for o in overrides:
            if "=" not in o:
                raise ValueError(f"override '{o}' is not of the form key=value")
            k, v = o.split("=", 1)
            items.append((k, yaml.safe_load(v)))
    for k, v in items:
        set_dotted(cfg, k, v)
    return cfg


def finalize(cfg: dict) -> dict:
    """Environment expansion and the ``only_models`` / ``plan.only_variants`` filters (keep sweep files short).

    Configs merge recursively, so a sweep that lists two planner variants under ``plan.variants``
    still inherits every variant of its base.  ``plan.only_variants`` states the subset to run.
    """
    cfg = _expand(cfg)
    keep = (cfg.get("plan") or {}).get("only_variants")
    if keep:
        missing = [k for k in keep if k not in cfg["plan"]["variants"]]
        if missing:
            raise ValueError(f"plan.only_variants names unknown variants: {missing}")
        cfg["plan"]["variants"] = {k: v for k, v in cfg["plan"]["variants"].items() if k in keep}
        if cfg["plan"].get("mpc", {}).get("variants"):
            cfg["plan"]["mpc"]["variants"] = [k for k in cfg["plan"]["mpc"]["variants"] if k in keep]
    only = cfg.get("only_models")
    if only:
        cfg["models"] = {k: v for k, v in cfg["models"].items() if k in only}
        for sec in ("plan", "search"):
            if cfg.get(sec, {}).get("models"):
                cfg[sec]["models"] = [m for m in cfg[sec]["models"] if m in only]
    return cfg


def load_config(path: str | Path, overrides: list[str] | dict | None = None) -> dict:
    return finalize(apply_overrides(load_raw(path), overrides))


def expand_variants(path: str | Path, overrides: list[str] | None = None) -> list[dict]:
    """Expand a config or a sweep file into a list of concrete experiment configs.

    A sweep file has ``variants: [{name: ..., set: {dotted.key: value}}, ...]``;
    each variant becomes ``base config + set`` with ``name = <sweep>__<variant>``.
    A plain config yields a single-element list.
    """
    raw = load_raw(path)
    variants = raw.pop("variants", None)
    if not variants:
        return [finalize(apply_overrides(raw, overrides))]
    out = []
    sweep_name = raw.get("sweep_name", Path(path).stem)
    for v in variants:
        c = apply_overrides(raw, v.get("set", {}))
        c["name"] = f"{sweep_name}__{v['name']}"
        c["sweep"] = {"name": sweep_name, "variant": v["name"], "set": v.get("set", {})}
        out.append(finalize(apply_overrides(c, overrides)))
    names = [c["name"] for c in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate variant names in {path}")
    return out


def config_hash(cfg: Any) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]
