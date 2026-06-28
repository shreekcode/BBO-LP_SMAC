"""Batch Bayesian Optimization via Local Penalization (BBO-LP) for SMAC3.

This package adds batch configuration proposal to SMAC3 by porting the
maximization-penalization strategy of:

    González, Dai, Hennig & Lawrence (2016),
    "Batch Bayesian Optimization via Local Penalization", AISTATS.

SMAC3 itself is used unmodified, as an installed dependency. We only subclass
its public extension points:

    * ``LocalPenalizationMaximizer`` subclasses ``AbstractAcquisitionMaximizer``
      and replaces the single-point argmax with a greedy diverse batch.
    * ``BatchLPFacade`` subclasses ``HyperparameterOptimizationFacade`` and wires
      the maximizer in, with ``ConfigSelector(retrain_after=batch_size)`` so the
      surrogate is refit once per batch, and ``Scenario(n_workers=batch_size)``
      so SMAC's Dask runner evaluates the batch in parallel.

The penalizer math (``penalizer.py``) is surrogate-agnostic: it only needs the
posterior mean/variance the model already exposes via ``predict_marginalized``,
an estimated Lipschitz constant, and an estimated maximum.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "penalizer",
    "local_penalization_maximizer",
    "baselines",
    "facade",
    "targets",
]
