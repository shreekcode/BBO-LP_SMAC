"""``BatchLPFacade`` — a SMAC facade pre-wired for batch BO via local penalization.

It subclasses :class:`HyperparameterOptimizationFacade` (RF surrogate, EI default,
Dask runner when ``n_workers > 1``) and only swaps in:

* the batch acquisition maximizer (``lp`` / ``topk`` / ``random`` / ``seq``), and
* ``ConfigSelector(retrain_after=batch_size)`` so the surrogate is refit once per
  batch (Algorithm 1: "fit once, then penalise ``nb`` times").

Everything else — model, intensifier, runner, runhistory — is stock SMAC.

Usage::

    scenario = Scenario(cs, n_trials=200, n_workers=nb, deterministic=True)
    smac = BatchLPFacade(scenario, target, batch_size=nb, acquisition="UCB", method="lp")
    incumbent = smac.optimize()

For *strictly synchronous* batches (evaluate all ``nb``, then refit), use the
ask/tell driver in :mod:`experiments.run_experiment` instead; the ``optimize()``
path above is SMAC's native (pipelined-asynchronous) parallel loop.
"""

from __future__ import annotations

from typing import Callable

from smac.acquisition.function.confidence_bound import LCB
from smac.acquisition.function.expected_improvement import EI
from smac.facade.hyperparameter_optimization_facade import HyperparameterOptimizationFacade
from smac.scenario import Scenario

from bbo_lp_smac.baselines import RandomBatchMaximizer, TopKMaximizer
from bbo_lp_smac.local_penalization_maximizer import LocalPenalizationMaximizer

_METHODS = {"lp", "topk", "random", "seq"}


def make_acquisition(acquisition: str, ucb_beta: float | None, scenario: Scenario):
    """Build an EI or UCB(LCB) acquisition function."""
    name = acquisition.upper()
    if name == "EI":
        return HyperparameterOptimizationFacade.get_acquisition_function(scenario)
    if name in ("UCB", "LCB"):
        if ucb_beta is not None:
            # LCB uses mu - sqrt(beta)*sigma, so paper's kappa = sqrt(beta).
            return LCB(beta=ucb_beta, update_beta=False)
        return LCB()
    raise ValueError(f"unknown acquisition {acquisition!r} (use 'EI' or 'UCB')")


def make_maximizer(
    method: str,
    scenario: Scenario,
    *,
    batch_size: int,
    challengers: int,
    L_mode: str,
    M_mode: str,
    lipschitz_quantile: float | None,
):
    """Build the batch acquisition maximizer for the requested method."""
    method = method.lower()
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r} (one of {_METHODS})")
    if method == "seq":
        return None  # fall back to the facade's default single-point maximizer
    common = dict(
        batch_size=batch_size,
        challengers=challengers,
        seed=scenario.seed,
    )
    if method == "lp":
        return LocalPenalizationMaximizer(
            scenario.configspace,
            L_mode=L_mode,
            M_mode=M_mode,
            lipschitz_quantile=lipschitz_quantile,
            **common,
        )
    if method == "topk":
        return TopKMaximizer(scenario.configspace, **common)
    return RandomBatchMaximizer(scenario.configspace, **common)


class BatchLPFacade(HyperparameterOptimizationFacade):
    """HPO facade pre-configured for batch BO via local penalization."""

    def __init__(
        self,
        scenario: Scenario,
        target_function: Callable | str,
        *,
        batch_size: int = 1,
        acquisition: str = "EI",
        method: str = "lp",
        challengers: int = 10000,
        L_mode: str = "grad",
        M_mode: str = "mean",
        lipschitz_quantile: float | None = None,
        ucb_beta: float | None = None,
        **kwargs,
    ):
        acq = make_acquisition(acquisition, ucb_beta, scenario)
        maximizer = make_maximizer(
            method,
            scenario,
            batch_size=batch_size,
            challengers=challengers,
            L_mode=L_mode,
            M_mode=M_mode,
            lipschitz_quantile=lipschitz_quantile,
        )
        # Refit the surrogate once per batch (nb=1 -> true sequential BO).
        config_selector = self.get_config_selector(
            scenario, retrain_after=max(1, batch_size)
        )
        super().__init__(
            scenario,
            target_function,
            acquisition_function=acq,
            acquisition_maximizer=maximizer,
            config_selector=config_selector,
            **kwargs,
        )
