"""Target functions and their configuration spaces.

Two stages:

* **Synthetic** (fast, no network): ``branin``, ``cosines``, ``gsobol`` — cheap,
  multi-modal functions to validate batch diversity and reproduce the paper
  qualitatively. All are written in SMAC's *minimisation* convention.
* **Headline**: ``rf_cv_error`` — sklearn ``RandomForestClassifier`` cross-
  validation error on an OpenML task. Built so the per-eval callable is
  picklable (module-level function + ``functools.partial``) and therefore safe
  to ship to Dask workers.

Every target has signature ``f(config, seed=0) -> float`` (lower is better) and a
matching ``*_space()`` returning a ``ConfigurationSpace``.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable

import numpy as np
from ConfigSpace import (
    Categorical,
    ConfigurationSpace,
    EqualsCondition,
    Float,
    Integer,
)


# --------------------------------------------------------------------------- #
# Synthetic: Branin (2-D, three global minima ~ 0.397887)
# --------------------------------------------------------------------------- #
def branin_space(seed: int = 0) -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=seed)
    cs.add([Float("x0", (-5.0, 10.0)), Float("x1", (0.0, 15.0))])
    return cs


def branin(config, seed: int = 0) -> float:
    x0, x1 = config["x0"], config["x1"]
    a, b, c = 1.0, 5.1 / (4 * math.pi**2), 5.0 / math.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * math.pi)
    return float(a * (x1 - b * x0**2 + c * x0 - r) ** 2 + s * (1 - t) * math.cos(x0) + s)


# --------------------------------------------------------------------------- #
# Synthetic: Cosines (2-D, multi-modal; GPyOpt's cosines, minimisation form)
# --------------------------------------------------------------------------- #
def cosines_space(seed: int = 0) -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=seed)
    cs.add([Float("x0", (0.0, 1.0)), Float("x1", (0.0, 1.0))])
    return cs


def cosines(config, seed: int = 0) -> float:
    u = 1.6 * config["x0"] - 0.5
    v = 1.6 * config["x1"] - 0.5
    g = u**2 + v**2 - 0.3 * math.cos(3 * math.pi * u) - 0.3 * math.cos(3 * math.pi * v)
    # GPyOpt maximises (1 - g); SMAC minimises, so return -(1 - g) = g - 1.
    return float(g - 1.0)


# --------------------------------------------------------------------------- #
# Synthetic: gSobol (d-dimensional, multi-modal; minimisation)
# --------------------------------------------------------------------------- #
def gsobol_space(d: int = 2, seed: int = 0) -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=seed)
    cs.add([Float(f"x{i}", (0.0, 1.0)) for i in range(d)])
    return cs


def gsobol(config, seed: int = 0, a: float = 1.0) -> float:
    xs = [config[k] for k in sorted(config.keys(), key=lambda s: int(s[1:]))]
    prod = 1.0
    for x in xs:
        prod *= (abs(4.0 * x - 2.0) + a) / (1.0 + a)
    return float(prod)


# --------------------------------------------------------------------------- #
# Headline: sklearn RandomForest on an OpenML task
# --------------------------------------------------------------------------- #
def rf_space(seed: int = 0) -> ConfigurationSpace:
    """Mixed numeric + categorical + conditional space (exercises the distance
    heuristic over a realistic AC configuration space)."""
    cs = ConfigurationSpace(seed=seed)
    n_estimators = Integer("n_estimators", (10, 200), default=100)
    max_depth = Integer("max_depth", (1, 30), default=10)
    max_features = Float("max_features", (0.1, 1.0), default=0.5)
    min_samples_split = Integer("min_samples_split", (2, 20), default=2)
    min_samples_leaf = Integer("min_samples_leaf", (1, 20), default=1)
    criterion = Categorical("criterion", ["gini", "entropy"], default="gini")
    bootstrap = Categorical("bootstrap", [True, False], default=True)
    max_samples = Float("max_samples", (0.3, 1.0), default=0.8)
    cs.add(
        [
            n_estimators,
            max_depth,
            max_features,
            min_samples_split,
            min_samples_leaf,
            criterion,
            bootstrap,
            max_samples,
        ]
    )
    # max_samples is only active when bootstrap is True (a real conditional).
    cs.add(EqualsCondition(max_samples, bootstrap, True))
    return cs


# Per-process dataset cache so parallel Dask workers don't reload every eval.
_DATA_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _load_openml_task(task_id: int) -> tuple[np.ndarray, np.ndarray]:
    if task_id in _DATA_CACHE:
        return _DATA_CACHE[task_id]
    import openml  # imported lazily; only needed for the headline experiments
    import pandas as pd

    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(
        target=dataset.default_target_attribute, dataset_format="dataframe"
    )
    # Encode categoricals -> numeric; impute NaNs simply (RF-friendly).
    X = pd.get_dummies(X, dummy_na=True)
    X = X.fillna(X.median(numeric_only=True)).to_numpy(dtype=float)
    y = pd.Series(y).astype("category").cat.codes.to_numpy()
    _DATA_CACHE[task_id] = (X, y)
    return X, y


def rf_cv_error(config, seed: int = 0, task_id: int = 31, n_folds: int = 3) -> float:
    """Cross-validation error (1 - accuracy) of an RF on an OpenML task."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    X, y = _load_openml_task(task_id)
    params = dict(config)
    if not params.get("bootstrap", True):
        params.pop("max_samples", None)  # invalid when bootstrap is False
    clf = RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(1.0 - scores.mean())


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def get_target(name: str, **kwargs) -> tuple[ConfigurationSpace, Callable, dict]:
    """Return ``(configspace, target_fn, meta)`` for a named target.

    Examples
    --------
    >>> cs, fn, meta = get_target("branin")
    >>> cs, fn, meta = get_target("gsobol", d=5)
    >>> cs, fn, meta = get_target("rf", task_id=31, n_folds=3)
    """
    name = name.lower()
    seed = kwargs.get("seed", 0)
    if name == "branin":
        return branin_space(seed), branin, {"dim": 2, "optimum": 0.397887}
    if name == "cosines":
        return cosines_space(seed), cosines, {"dim": 2}
    if name == "gsobol":
        d = int(kwargs.get("d", 2))
        return gsobol_space(d, seed), partial(gsobol, a=kwargs.get("a", 1.0)), {"dim": d}
    if name == "rf":
        task_id = int(kwargs.get("task_id", 31))
        n_folds = int(kwargs.get("n_folds", 3))
        fn = partial(rf_cv_error, task_id=task_id, n_folds=n_folds)
        return rf_space(seed), fn, {"task_id": task_id, "n_folds": n_folds}
    raise ValueError(f"unknown target {name!r}")
