"""Command line entry point.

    icwm count   <stage> -c CONFIG [key=value ...]        number of work units (Slurm array size)
    icwm run     <stage> -c CONFIG [--task-id I] [...]    run one unit, or all units in order
    icwm analyze -c CONFIG [CONFIG ...] [--out DIR]       tables, figures and the results manifest
    icwm status  -c CONFIG                                completed / total units per stage
    icwm todo    <stage> -c CONFIG                        incomplete unit ids as a Slurm array spec ("0-3,7")

CONFIG may be an experiment config or a sweep file with ``variants``.  ``--task-id``
defaults to ``$SLURM_ARRAY_TASK_ID``; ``--workers N`` runs units in N processes
(CPU stages only).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from icwm.pipeline import STAGES, all_units
from icwm.utils.config import expand_variants


def _pin_worker(counter) -> None:
    """Pin each pool worker to one core.  JAX ignores thread-count flags, so CPU affinity is the
    only way to stop N TORAX workers from each using every core."""
    with counter.get_lock():
        k = counter.value
        counter.value += 1
    try:
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[k % len(cores)]})
    except (AttributeError, OSError):
        pass
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _run_unit(args_tuple) -> str:
    config, overrides, stage, i = args_tuple
    key, fn = all_units(expand_variants(config, overrides), stage)[i]
    fn()
    return key


def _ranges(ids: list[int]) -> str:
    """[0, 1, 2, 5, 7, 8] -> "0-2,5,7-8" (empty string if nothing is left to do)."""
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="icwm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("count", "run", "todo"):
        p = sub.add_parser(name)
        p.add_argument("stage", choices=STAGES)
        p.add_argument("-c", "--config", required=True)
        p.add_argument("overrides", nargs="*")
        if name == "run":
            p.add_argument("--task-id", type=int, default=None)
            p.add_argument("--task-stride", type=int, default=None,
                           help="run units task-id, task-id+stride, ... (pack several units into one array task)")
            p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("status")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("overrides", nargs="*")
    p = sub.add_parser("analyze")
    p.add_argument("-c", "--config", required=True, nargs="+")
    p.add_argument("--out", default=None)
    p.add_argument("--allow-partial", action="store_true", help="analyse whatever has finished")
    p.add_argument("--set", dest="overrides", nargs="*", default=[])
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        from icwm.analysis.report import analyze
        analyze(args.config, args.out, args.overrides, allow_partial=args.allow_partial)
        return 0

    cfgs = expand_variants(args.config, args.overrides)
    if args.cmd == "count":
        print(len(all_units(cfgs, args.stage)))
        return 0
    if args.cmd == "todo":
        import os as _os
        ids = [i for i, (k, _) in enumerate(all_units(cfgs, args.stage)) if not _os.path.exists(k)]
        print(_ranges(ids))
        return 0
    if args.cmd == "status":
        from icwm.pipeline import stage_status
        for stage in STAGES:
            done, total = stage_status(cfgs, stage)
            print(f"{stage:8s} {done:5d} / {total:5d}")
        return 0

    us = all_units(cfgs, args.stage)
    task_id = args.task_id
    if task_id is None and os.environ.get("SLURM_ARRAY_TASK_ID"):
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if task_id is not None:
        todo = list(range(task_id, len(us), args.task_stride)) if args.task_stride is not None else [task_id]
        if task_id >= len(us):
            print(f"[icwm] task id {task_id} >= {len(us)} units: nothing to do")
            return 0
    else:
        todo = list(range(len(us)))
    t0 = time.time()
    if args.workers > 1 and len(todo) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(args.workers, initializer=_pin_worker, initargs=(ctx.Value("i", 0),))
        try:
            for key in pool.imap_unordered(_run_unit, [(args.config, args.overrides, args.stage, i) for i in todo]):
                print(f"[icwm] done {key}", flush=True)
            pool.close()                    # graceful shutdown: let workers finish their bookkeeping
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
    else:
        for i in todo:
            key, fn = us[i]
            print(f"[icwm] {args.stage} unit {i + 1}/{len(us)}: {key}", flush=True)
            fn()
    print(f"[icwm] {args.stage}: {len(todo)} unit(s) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
