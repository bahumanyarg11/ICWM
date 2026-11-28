"""Crash-safe file output, run provenance and seeding helpers."""
from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode())


def write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=True, default=_json_default))


def read_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_npz(path: str | Path, **arrays: Any) -> None:
    """Atomic ``np.savez_compressed`` (write to a temp file, fsync, rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def append_jsonl(path: str | Path, row: dict) -> None:
    """Append one JSON row; a single ``write`` call keeps rows whole on a crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL rows, ignoring a truncated final line left by a crash."""
    rows: list[dict] = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                                  cwd=Path(__file__).resolve().parent).stdout.strip()
        except Exception:
            return ""
    commit = run("rev-parse", "HEAD") or os.environ.get("ICWM_GIT_COMMIT", "unknown")
    return {"commit": commit, "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def provenance(cfg: dict | None = None, **extra: Any) -> dict:
    """Everything needed to trace a result back to code, config, seed and machine."""
    info: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": git_info(),
        "host": platform.node(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "argv": sys.argv,
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    info["numpy"] = np.__version__
    if cfg is not None:
        info["config"] = cfg
    info.update(extra)
    return info


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def rng_for(*key: int | str) -> np.random.Generator:
    """Independent, order-free RNG stream for a tuple key (strings are hashed stably)."""
    import zlib
    ints = [k if isinstance(k, int) else zlib.crc32(str(k).encode()) for k in key]
    return np.random.default_rng(np.random.SeedSequence([int(i) & 0xFFFFFFFF for i in ints]))


class StopRequested:
    """Turns SIGUSR1/SIGTERM (Slurm pre-timeout / preemption) into a polite flag.

    Long loops poll ``stop.flag`` after each unit of work, write their
    checkpoint and exit with :data:`REQUEUE_EXIT_CODE` so the Slurm wrapper
    requeues the job.
    """

    def __init__(self) -> None:
        self.flag = False
        for name in ("SIGUSR1", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                signal.signal(sig, self._handler)
            except (ValueError, OSError):  # not in main thread
                pass

    def _handler(self, signum: int, frame: Any) -> None:
        print(f"[icwm] received signal {signum}: will checkpoint and stop", flush=True)
        self.flag = True


REQUEUE_EXIT_CODE = 85
