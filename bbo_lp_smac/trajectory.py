"""A SMAC callback that records the incumbent-vs-wall-clock trajectory.

This is the data behind the primary metric ("best value found within a fixed
wall-clock budget"). After ``optimize()`` returns, read ``callback.rows``.
"""

from __future__ import annotations

import time
from typing import Any

from smac.callback.callback import Callback


def _as_scalar(cost) -> float:
    if isinstance(cost, (list, tuple)):
        return float(cost[0])
    return float(cost)


class TrajectoryCallback(Callback):
    """Logs ``(walltime, n_trials, cost, incumbent_cost)`` after every evaluation."""

    def __init__(self) -> None:
        self._t0: float | None = None
        self._n = 0
        self._best = float("inf")
        self.rows: list[dict[str, Any]] = []

    def on_start(self, smbo) -> None:
        self._t0 = time.time()

    def on_tell_end(self, smbo, info, value) -> bool | None:
        if self._t0 is None:
            self._t0 = time.time()
        cost = _as_scalar(value.cost)
        self._n += 1
        if cost < self._best:
            self._best = cost
        self.rows.append(
            {
                "walltime": time.time() - self._t0,
                "n_trials": self._n,
                "cost": cost,
                "incumbent_cost": self._best,
            }
        )
        return None
