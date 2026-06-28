"""SMAC smoke test: run a trivial HPO sequentially and in parallel.

Confirms (a) the SMAC install works end-to-end and (b) the Dask parallel runner
engages when ``n_workers > 1`` *before* we add any BBO-LP code. Run with:

    conda run -n bbo_lp python scripts/smoke_test.py
"""

from __future__ import annotations

import os
import time

from ConfigSpace import ConfigurationSpace, Float
from smac import HyperparameterOptimizationFacade, Scenario


def quadratic(config, seed: int = 0) -> float:
    # Simple bowl with optimum at the origin; tiny sleep simulates eval cost.
    time.sleep(0.05)
    return float(config["x"] ** 2 + config["y"] ** 2)


def build_space() -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=0)
    cs.add([Float("x", (-5.0, 5.0)), Float("y", (-5.0, 5.0))])
    return cs


def run(n_workers: int, n_trials: int = 40) -> float:
    cs = build_space()
    scenario = Scenario(
        cs,
        n_trials=n_trials,
        n_workers=n_workers,
        deterministic=True,
        output_directory=f"smac3_output/smoke_w{n_workers}",
    )
    smac = HyperparameterOptimizationFacade(scenario, quadratic, overwrite=True)
    t0 = time.time()
    incumbent = smac.optimize()
    dt = time.time() - t0
    cost = smac.runhistory.get_cost(incumbent)
    print(f"[n_workers={n_workers}] best cost={cost:.5f}  wall={dt:.1f}s")
    return dt


if __name__ == "__main__":
    print("os.cpu_count() =", os.cpu_count())
    t_seq = run(n_workers=1)
    t_par = run(n_workers=4)
    print(f"\nsequential={t_seq:.1f}s  parallel(4)={t_par:.1f}s  speedup={t_seq / t_par:.2f}x")
    print("SMOKE TEST OK")
