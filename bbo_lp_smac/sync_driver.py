from __future__ import annotations

import time

from ConfigSpace import Configuration

from smac.facade.abstract_facade import AbstractFacade


def optimize_synchronous(
    smac: AbstractFacade,
    batch_size: int,
    *,
    n_trials: int | None = None,
    walltime: float | None = None,
) -> Configuration | list[Configuration]:
    #Run a synchronous batch optimization loop with the given SMAC facade.
    opt = smac.optimizer
    runner = opt._runner

    t0 = time.time()
    for cb in opt._callbacks:
        cb.on_start(opt)

    n_done = 0
    while True:
        if n_trials is not None and n_done >= n_trials:
            break
        if walltime is not None and (time.time() - t0) >= walltime:
            break

        # Drain a full penalized batch from one surrogate fit.
        infos = []
        for _ in range(batch_size):
            try:
                infos.append(smac.ask())
            except StopIteration:
                break
        if not infos:
            break

        # Submit the whole batch in parallel.
        for info in infos:
            runner.submit_trial(info)

        # Barrier: block until *every* submitted trial has returned.
        results = []
        while runner.is_running():
            runner.wait()
            results.extend(runner.iter_results())
        results.extend(runner.iter_results())  # drain any already-done tail

        # Tell all results (fires callbacks + triggers the next-round refit).
        for info, value in results:
            smac.tell(info, value)
            n_done += 1

    for cb in opt._callbacks:
        cb.on_end(opt)

    if smac.scenario.count_objectives() == 1:
        return opt.intensifier.get_incumbent()
    return opt.intensifier.get_incumbents()
