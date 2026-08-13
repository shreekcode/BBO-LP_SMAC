"""Strictly-synchronous batch driver for :class:`BatchLPFacade`.

SMAC's native ``facade.optimize()`` runs a *pipelined-asynchronous* loop: the
moment one worker finishes it asks for and submits a fresh trial, so the ``nb``
members of a batch are never all "in flight" at the same time. That breaks the
core assumption behind local penalization (González et al. 2016), whose batch is
constructed as if all ``nb`` points were pending simultaneously.

This driver restores that assumption with a **barrier**:

1. ``ask()`` ``nb`` times. With ``ConfigSelector(retrain_after=nb)`` this drains
   the whole penalized batch from a *single* surrogate fit — no refit mid-batch.
2. ``submit_trial`` all ``nb`` at once (n_workers == nb → true parallel eval).
3. **Wait for every one of them to return** (the barrier).
4. ``tell()`` all ``nb`` results, which triggers the refit for the next round.

It reuses SMAC's runner (Dask when ``n_workers > 1``, serial otherwise) and the
facade's ``ask``/``tell`` — no component is reimplemented.
"""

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
    """Drive ``smac`` with strictly synchronous batches of ``batch_size``.

    Exactly one of ``n_trials`` / ``walltime`` should bound the run (both may be
    given; whichever is hit first stops the loop). Returns the incumbent(s),
    matching :meth:`AbstractFacade.optimize`.
    """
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

        # 1) Drain a full penalized batch from one surrogate fit.
        infos = []
        for _ in range(batch_size):
            try:
                infos.append(smac.ask())
            except StopIteration:
                break
        if not infos:
            break

        # 2) Submit the whole batch in parallel.
        for info in infos:
            runner.submit_trial(info)

        # 3) Barrier: block until *every* submitted trial has returned.
        results = []
        while runner.is_running():
            runner.wait()
            results.extend(runner.iter_results())
        results.extend(runner.iter_results())  # drain any already-done tail

        # 4) Tell all results (fires callbacks + triggers the next-round refit).
        for info, value in results:
            smac.tell(info, value)
            n_done += 1

    for cb in opt._callbacks:
        cb.on_end(opt)

    if smac.scenario.count_objectives() == 1:
        return opt.intensifier.get_incumbent()
    return opt.intensifier.get_incumbents()
