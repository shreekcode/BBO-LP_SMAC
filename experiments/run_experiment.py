"""Run a single batch-BO configuration and save its incumbent trajectory.

Primary engine: SMAC's native parallel loop (``facade.optimize()`` with
``n_workers = batch_size`` -> Dask runner). This is the genuine "batch BO
integrated into SMAC" path and measures the headline metric, incumbent quality
vs. wall-clock.

Examples
--------
    python experiments/run_experiment.py --target cosines --method lp  --acq UCB --batch-size 5 --seed 0 --n-trials 120
    python experiments/run_experiment.py --target cosines --method seq --acq UCB --batch-size 1 --seed 0 --n-trials 120
    python experiments/run_experiment.py --target gsobol --dim 5 --method lp --batch-size 10 --walltime 300
    python experiments/run_experiment.py --target rf --task-id 31 --method lp --batch-size 10 --walltime 600

Use ``experiments/run_grid.py`` (or a shell loop) to sweep the full matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
# Make the package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smac import Scenario  # noqa: E402

from bbo_lp_smac.facade import BatchLPFacade  # noqa: E402
from bbo_lp_smac.sync_driver import optimize_synchronous  # noqa: E402
from bbo_lp_smac.trajectory import TrajectoryCallback  # noqa: E402
from bbo_lp_smac import targets  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run one batch-BO experiment.")
    p.add_argument("--target", default="cosines",
                   choices=["branin", "cosines", "gsobol", "rf"])
    p.add_argument("--dim", type=int, default=2, help="dimension for gsobol")
    p.add_argument("--task-id", type=int, default=31, help="OpenML task id for rf")
    p.add_argument("--n-folds", type=int, default=3, help="CV folds for rf")
    p.add_argument("--method", default="lp", choices=["lp", "topk", "random", "seq"])
    p.add_argument("--acq", default="UCB", choices=["EI", "UCB"])
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-trials", type=int, default=120)
    p.add_argument("--walltime", type=float, default=None,
                   help="wall-clock budget in seconds (overrides n-trials if set)")
    p.add_argument("--n-workers", type=int, default=None,
                   help="parallel workers (default: batch_size, or 1 for seq)")
    p.add_argument("--L-mode", default="grad", choices=["grad", "data"])
    p.add_argument("--ucb-beta", type=float, default=4.0,
                   help="LCB beta; kappa = sqrt(beta) (paper used kappa=2 -> beta=4)")
    p.add_argument("--sync", action="store_true",
                   help="strictly synchronous batches (barrier: evaluate all nb, "
                        "then refit) instead of SMAC's pipelined-async loop")
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


def build_target(args):
    if args.target == "gsobol":
        return targets.get_target("gsobol", d=args.dim, seed=args.seed)
    if args.target == "rf":
        return targets.get_target("rf", task_id=args.task_id, n_folds=args.n_folds, seed=args.seed)
    return targets.get_target(args.target, seed=args.seed)


def main(argv=None):
    args = parse_args(argv)
    cs, fn, meta = build_target(args)

    batch_size = 1 if args.method == "seq" else args.batch_size
    n_workers = args.n_workers if args.n_workers is not None else batch_size

    tag = f"{args.target}"
    if args.target == "gsobol":
        tag += f"d{args.dim}"
    if args.target == "rf":
        tag += f"t{args.task_id}"
    run_name = f"{args.method}_{args.acq}_nb{batch_size}_seed{args.seed}"

    out_dir = Path(args.out) / f"{tag}_{args.acq}" / f"nb{batch_size}_seed{args.seed}" / f"wall{args.walltime if args.walltime is not None else 'inf'}" /  f"trial{args.n_trials if args.n_trials is not None else 'inf'}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario = Scenario(
        cs,
        n_trials=args.n_trials if args.walltime is None else 10_000_000,
        walltime_limit=args.walltime if args.walltime is not None else float("inf"),
        n_workers=n_workers,
        deterministic=True,
        seed=args.seed,
        output_directory=str(out_dir / "smac3" / run_name),
    )

    traj = TrajectoryCallback()
    smac = BatchLPFacade(
        scenario,
        fn,
        batch_size=batch_size,
        acquisition=args.acq,
        method=args.method,
        L_mode=args.L_mode,
        ucb_beta=(args.ucb_beta if args.acq == "UCB" else None),
        callbacks=[traj],
        overwrite=True,
    )

    t0 = time.time()
    if args.sync:
        incumbent = optimize_synchronous(
            smac,
            batch_size,
            n_trials=args.n_trials if args.walltime is None else None,
            walltime=args.walltime,
        )
    else:
        incumbent = smac.optimize()
    wall = time.time() - t0
    best_cost = smac.runhistory.get_cost(incumbent)

    # Save trajectory CSV.
    csv_path = out_dir / f"{run_name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["walltime", "n_trials", "cost", "incumbent_cost"])
        w.writeheader()
        w.writerows(traj.rows)

    # Save run metadata.
    meta_out = {
        "target": args.target, "tag": tag, "method": args.method, "acq": args.acq,
        "batch_size": batch_size, "n_workers": n_workers, "seed": args.seed,
        "n_trials": len(traj.rows), "walltime": wall, "best_cost": best_cost,
        "sync": args.sync, "target_meta": meta, "cpu_count": os.cpu_count(),
    }
    with open(out_dir / f"{run_name}.json", "w") as f:
        json.dump(meta_out, f, indent=2, default=str)

    print(f"[{run_name}] best_cost={best_cost:.5f}  n_trials={len(traj.rows)}  wall={wall:.1f}s  -> {csv_path}")
    return meta_out


if __name__ == "__main__":
    main()
    # Results are already on disk. Skip SMAC's slow (~60s) Dask-client __del__
    # teardown, which otherwise dominates the wall-clock of a grid sweep.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
