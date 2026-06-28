"""Baseline batch maximizers for ablation against local penalization.

* :class:`TopKMaximizer` — the naive "evaluate the top-``nb`` peaks of the
  acquisition" strategy. Because the peaks cluster around the same mode, the
  batch collapses (paper §1 / slide 12). This isolates the value of penalization.
* :class:`RandomBatchMaximizer` — first element maximizes the acquisition, the
  rest are random (the paper's ``Rand`` baseline).

Both reuse the same candidate pool as :class:`LocalPenalizationMaximizer` and,
like it, drop the random interleaving so the batch is exactly what we intend.
"""

from __future__ import annotations

import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace

from smac.acquisition.function.abstract_acquisition_function import (
    AbstractAcquisitionFunction,
)
from smac.acquisition.maximizer.abstract_acquisition_maximizer import (
    AbstractAcquisitionMaximizer,
)
from smac.acquisition.maximizer.local_and_random_search import LocalAndSortedRandomSearch
from smac.random_design.abstract_random_design import AbstractRandomDesign

from bbo_lp_smac.local_penalization_maximizer import build_candidate_pool


class _BatchMaximizerBase(AbstractAcquisitionMaximizer):
    """Shared plumbing: wrap a base search and drop random interleaving."""

    def __init__(
        self,
        configspace: ConfigurationSpace,
        acquisition_function: AbstractAcquisitionFunction | None = None,
        *,
        batch_size: int = 1,
        challengers: int = 10000,
        local_search_iterations: int = 10,
        pool_random: int = 2000,
        seed: int = 0,
    ):
        super().__init__(configspace, acquisition_function, challengers, seed)
        self._batch_size = int(batch_size)
        self._pool_random = int(pool_random)
        self._base = LocalAndSortedRandomSearch(
            configspace,
            acquisition_function,
            challengers=challengers,
            local_search_iterations=local_search_iterations,
            seed=seed,
        )

    @property
    def acquisition_function(self) -> AbstractAcquisitionFunction | None:  # noqa: D102
        return self._acquisition_function

    @acquisition_function.setter
    def acquisition_function(self, acquisition_function: AbstractAcquisitionFunction) -> None:
        self._acquisition_function = acquisition_function
        if getattr(self, "_base", None) is not None:
            self._base.acquisition_function = acquisition_function

    def maximize(
        self,
        previous_configs: list[Configuration],
        n_points: int | None = None,
        random_design: AbstractRandomDesign | None = None,
    ):
        # No random interleaving: the batch must be exactly our selection.
        return super().maximize(previous_configs, n_points=n_points, random_design=None)


class TopKMaximizer(_BatchMaximizerBase):
    """Naive top-``nb`` of the unpenalised acquisition (diversity ablation).

    Uses the same union pool (local optima + dense random sample) as the LP
    maximizer, then takes the highest-acquisition points — which cluster around
    the best mode, demonstrating the collapse the penalizer avoids.
    """

    def _maximize(self, previous_configs, n_points):
        if self._batch_size <= 1 or self._acquisition_function is None:
            return self._base._maximize(previous_configs, n_points)
        pool_cfgs, acq = build_candidate_pool(
            self._base, self._acquisition_function, self._configspace,
            previous_configs, n_points, self._pool_random,
        )
        order = np.argsort(acq)[::-1]
        return [(float(acq[i]), pool_cfgs[i]) for i in order]


class RandomBatchMaximizer(_BatchMaximizerBase):
    """First element maximises acquisition; remaining ``nb-1`` are random (``Rand``)."""

    def _maximize(self, previous_configs, n_points):
        if self._batch_size <= 1 or self._acquisition_function is None:
            return self._base._maximize(previous_configs, n_points)
        pool_cfgs, acq = build_candidate_pool(
            self._base, self._acquisition_function, self._configspace,
            previous_configs, n_points, self._pool_random,
        )
        order = list(np.argsort(acq)[::-1])
        best_i = order[0]
        n_random = max(0, self._batch_size - 1)
        sampled = self._configspace.sample_configuration(n_random) if n_random else []
        randoms = list(sampled) if isinstance(sampled, list) else [sampled]
        randoms = [(float("nan"), r) for r in randoms]
        tail = [(float(acq[i]), pool_cfgs[i]) for i in order[1:]]
        return [(float(acq[best_i]), pool_cfgs[best_i])] + randoms + tail
