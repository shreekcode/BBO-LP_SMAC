"""Core scientific check: given the *same* trained surrogate, local penalization
produces a more diverse batch than naive top-k.

Needs SMAC installed -> run in the ``bbo_lp`` env. Skipped automatically if SMAC
is unavailable so the lightweight ``test_penalizer`` suite still runs anywhere.
"""

from __future__ import annotations

import numpy as np
import pytest

smac = pytest.importorskip("smac")

from smac.acquisition.function.expected_improvement import EI  # noqa: E402
from smac.model.random_forest.random_forest import RandomForest  # noqa: E402
from smac.utils.configspace import convert_configurations_to_array  # noqa: E402

from bbo_lp_smac.baselines import RandomBatchMaximizer, TopKMaximizer  # noqa: E402
from bbo_lp_smac.local_penalization_maximizer import (  # noqa: E402
    LocalPenalizationMaximizer,
)
from bbo_lp_smac import targets  # noqa: E402


def _mean_pairwise_distance(configs) -> float:
    X = convert_configurations_to_array(list(configs))
    n = len(X)
    if n < 2:
        return 0.0
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    iu = np.triu_indices(n, k=1)
    return float(d[iu].mean())


def _trained_setup(nb: int):
    cs = targets.cosines_space(seed=0)
    fn = targets.cosines
    rng = np.random.default_rng(0)

    # A handful of observations to give the surrogate some structure.
    configs = cs.sample_configuration(25)
    X = convert_configurations_to_array(configs)
    Y = np.array([[fn(c)] for c in configs], dtype=float)

    model = RandomForest(cs, seed=0)
    model.train(X, Y)

    acq = EI()
    acq.update(model=model, eta=float(Y.min()), num_data=len(configs), X=X)

    common = dict(batch_size=nb, challengers=2000, pool_random=1500, seed=0)
    lp = LocalPenalizationMaximizer(cs, **common)
    topk = TopKMaximizer(cs, **common)
    rand = RandomBatchMaximizer(cs, **common)
    for m in (lp, topk, rand):
        m.acquisition_function = acq
    return cs, configs, lp, topk, rand


def test_lp_batch_more_diverse_than_topk():
    nb = 8
    cs, configs, lp, topk, rand = _trained_setup(nb)
    n_points = 2000

    lp_batch = [c for _, c in lp._maximize(configs, n_points)][:nb]
    topk_batch = [c for _, c in topk._maximize(configs, n_points)][:nb]

    div_lp = _mean_pairwise_distance(lp_batch)
    div_topk = _mean_pairwise_distance(topk_batch)

    assert len(lp_batch) == nb
    # The whole point of penalization: a more spread-out batch than top-k.
    assert div_lp > div_topk, f"LP diversity {div_lp:.4f} !> top-k {div_topk:.4f}"


def test_lp_batch_has_distinct_configs():
    nb = 10
    cs, configs, lp, topk, rand = _trained_setup(nb)
    lp_batch = [c for _, c in lp._maximize(configs, 2000)][:nb]
    # No exact duplicates within the batch.
    arrs = {tuple(np.round(c.get_array(), 8)) for c in lp_batch}
    assert len(arrs) == nb


def test_lp_records_diagnostics():
    nb = 5
    cs, configs, lp, topk, rand = _trained_setup(nb)
    lp._maximize(configs, 2000)
    info = lp.last_batch_info
    assert info["batch_size"] == nb
    assert info["L"] > 0
    assert np.isfinite(info["M"])
