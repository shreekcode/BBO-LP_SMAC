from __future__ import annotations

from typing import Any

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
from smac.utils.configspace import convert_configurations_to_array
from smac.utils.logging import get_logger

from bbo_lp_smac import penalizer as P

logger = get_logger(__name__)

#cap the sample used for the (O(n^2)) Lipschitz estimate so it stays cheap.
_MAX_L_SAMPLE = 512


def build_candidate_pool(
    base: LocalAndSortedRandomSearch,
    acquisition_function: AbstractAcquisitionFunction,
    configspace: ConfigurationSpace,
    previous_configs: list[Configuration],
    n_points: int,
    n_random: int,
) -> tuple[list[Configuration], np.ndarray]:
    #Build a candidate pool of local optima + random samples.
    base_pairs = base._maximize(previous_configs, n_points)
    cfgs: list[Configuration] = [c for _, c in base_pairs]
    if n_random > 0:
        sampled = configspace.sample_configuration(n_random)
        cfgs += list(sampled) if isinstance(sampled, list) else [sampled]
    acq = np.asarray(acquisition_function(cfgs), dtype=float).ravel()
    return cfgs, acq


class LocalPenalizationMaximizer(AbstractAcquisitionMaximizer):
    def __init__(
        self,
        configspace: ConfigurationSpace,
        acquisition_function: AbstractAcquisitionFunction | None = None,
        *,
        batch_size: int = 1,
        challengers: int = 10000,
        local_search_iterations: int = 10,
        L_mode: str = "grad",
        M_mode: str = "mean",
        lipschitz_quantile: float | None = None,
        pool_random: int = 2000,
        interleave_random: bool = False,
        seed: int = 0,
    ):
        super().__init__(configspace, acquisition_function, challengers, seed)
        self._batch_size = int(batch_size)
        self._L_mode = L_mode
        self._M_mode = M_mode
        self._lipschitz_quantile = lipschitz_quantile
        self._pool_random = int(pool_random)
        self._interleave_random = interleave_random

        #Reused, unmodified candidate generator.
        self._base = LocalAndSortedRandomSearch(
            configspace,
            acquisition_function,
            challengers=challengers,
            local_search_iterations=local_search_iterations,
            seed=seed,
        )

        #Diagnostics from the most recent selection (used by tests/plots).
        self.last_batch_info: dict[str, Any] = {}


    @property
    def acquisition_function(self) -> AbstractAcquisitionFunction | None:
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
        #Yield configs in penalised-batch order; drop random interleaving by default.
        rd = random_design if self._interleave_random else None
        return super().maximize(previous_configs, n_points=n_points, random_design=rd)

    # The batch selection itself
    def _maximize(
        self,
        previous_configs: list[Configuration],
        n_points: int,
    ) -> list[tuple[float, Configuration]]:
        #1) Candidate pool (local optima + random) with uniform acquisition values.
        if self._batch_size <= 1 or self._acquisition_function is None:
            return self._base._maximize(previous_configs, n_points)

        pool_cfgs, acq = build_candidate_pool(
            self._base,
            self._acquisition_function,
            self._configspace,
            previous_configs,
            n_points,
            self._pool_random,
        )
        model = self._acquisition_function.model
        if model is None or len(pool_cfgs) == 0:
            return self._base._maximize(previous_configs, n_points)

        X = convert_configurations_to_array(pool_cfgs)

        mean, var = model.predict_marginalized(X)
        mean = np.asarray(mean, dtype=float).ravel()
        var = np.asarray(var, dtype=float).ravel()
        mean_max = -mean  #maximisation convention: f = -cost

        #2) Estimate M̂ and L̂.
        M = self._estimate_M(mean, model, previous_configs)
        L = self._estimate_L(X, mean, model, previous_configs)

        #3) Maximisation-penalisation loop.
        a = P.softplus(acq).astype(float)
        n_select = min(self._batch_size, len(pool_cfgs))
        chosen: list[int] = []
        for _ in range(n_select):
            i = int(np.argmax(a))
            chosen.append(i)
            dist = P.distances_to(X[i], X)
            phi = P.local_penalizer(dist, mu_j=mean_max[i], var_j=var[i], L=L, M=M)
            a = a * phi
            a[i] = -np.inf

        chosen_set = set(chosen)
        batch = [(float(acq[i]), pool_cfgs[i]) for i in chosen]
        #Fallback tail: remaining pool by descending acquisition.
        order = np.argsort(acq)[::-1]
        tail = [(float(acq[i]), pool_cfgs[i]) for i in order if i not in chosen_set]

        self.last_batch_info = {
            "batch_size": n_select,
            "L": float(L),
            "M": float(M),
            "chosen_idx": chosen,
            "pool_size": len(pool_cfgs),
        }
        return batch + tail

    # M̂ / L̂ helpers
    def _estimate_M(self, pool_mean, model, previous_configs) -> float:
        if self._M_mode == "obs" and len(previous_configs) > 0:
            X_obs = convert_configurations_to_array(previous_configs)
            obs_mean = model.predict_marginalized(X_obs)[0].ravel()
            return P.max_in_maximization_convention(pred_mean_costs=obs_mean, mode="mean")
        return P.max_in_maximization_convention(pred_mean_costs=pool_mean, mode="mean")

    def _estimate_L(self, X_pool, pool_mean, model, previous_configs) -> float:
        if self._L_mode == "data" and len(previous_configs) >= 2:
            X_obs = convert_configurations_to_array(previous_configs)
            y_obs = model.predict_marginalized(X_obs)[0].ravel()
            return P.estimate_lipschitz_data(X_obs, y_obs, quantile=self._lipschitz_quantile)

        #"grad" (default): finite differences of the surrogate mean over a pool
        #subsample (cheap, robust even with few observations).
        n = X_pool.shape[0]
        if n > _MAX_L_SAMPLE:
            idx = self._rng.choice(n, size=_MAX_L_SAMPLE, replace=False)
            return P.estimate_lipschitz_grad(X_pool[idx], pool_mean[idx])
        return P.estimate_lipschitz_grad(X_pool, pool_mean)
