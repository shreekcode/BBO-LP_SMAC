"""Sweep the experiment matrix by launching ``run_experiment.py`` subprocesses.

Each run is a fresh process so SMAC/Dask state never leaks between cells (and the
cosmetic Dask-teardown delay doesn't compound).

Examples
--------
    # synthetic sweep
    python experiments/run_grid.py --target cosines --acq UCB \
        --batch-sizes 1 2 5 10 --seeds 0 1 2 --n-trials 120

    # RF-on-OpenML sweep (needs network for the dataset)
    python experiments/run_grid.py --target rf --task-id 31 --acq UCB \
        --batch-sizes 1 5 10 --seeds 0 1 2 --walltime 600
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "run_experiment.py"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="cosines", choices=["branin", "cosines", "gsobol", "rf"])
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--task-id", type=int, default=31)
    p.add_argument("--n-folds", type=int, default=3)
    p.add_argument("--acq", default="UCB", choices=["EI", "UCB"])
    p.add_argument("--methods", nargs="+", default=["seq", "lp", "topk", "random"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[2, 5, 10])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-trials", type=int, default=120)
    p.add_argument("--walltime", type=float, default=None)
    p.add_argument("--sync", action="store_true",
                   help="pass --sync to every run (strictly synchronous batches)")
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


def build_cmd(args, method, batch_size, seed):
    cmd = [
        sys.executable, str(RUN),
        "--target", args.target,
        "--method", method,
        "--acq", args.acq,
        "--batch-size", str(batch_size),
        "--seed", str(seed),
        "--out", args.out,
    ]
    if args.walltime is not None:
        cmd += ["--walltime", str(args.walltime)]
    else:
        cmd += ["--n-trials", str(args.n_trials)]
    if args.target == "gsobol":
        cmd += ["--dim", str(args.dim)]
    if args.target == "rf":
        cmd += ["--task-id", str(args.task_id), "--n-folds", str(args.n_folds)]
    if args.sync:
        cmd += ["--sync"]
    return cmd


def main(argv=None):
    args = parse_args(argv)
    jobs = []
    for method in args.methods:
        sizes = [1] if method == "seq" else args.batch_sizes
        for batch_size in sizes:
            for seed in args.seeds:
                jobs.append((method, batch_size, seed))

    print(f"Launching {len(jobs)} runs for target={args.target} acq={args.acq}")
    for i, (method, batch_size, seed) in enumerate(jobs, 1):
        cmd = build_cmd(args, method, batch_size, seed)
        print(f"[{i}/{len(jobs)}] {method} nb={batch_size} seed={seed}")
        subprocess.run(cmd, check=False)
    print("GRID DONE")


if __name__ == "__main__":
    main()
