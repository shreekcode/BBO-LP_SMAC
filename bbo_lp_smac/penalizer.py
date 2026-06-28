"""Core BBO-LP math: the local penalizer ``φ(x; x_j)`` and estimators for the
Lipschitz constant ``L̂`` and the function maximum ``M̂``.

This module is **surrogate-agnostic** and **stateless**: every function takes
plain NumPy arrays / scalars. It knows nothing about SMAC. The SMAC glue lives
in :mod:`bbo_lp_smac.local_penalization_maximizer`.

Convention
----------
The penalizer is derived in the paper for **maximising** ``f`` (González et al.,
2016, §2.1). All quantities here therefore use the *maximisation* convention:

    * ``mu_j``   : posterior mean of ``f`` at the chosen point ``x_j``
    * ``M``      : (estimated) global maximum of ``f``
    * ``var_j``  : posterior variance at ``x_j`` (sign-invariant)
    * ``L``      : a valid Lipschitz constant (sign-invariant)

SMAC *minimises* a cost ``c``. The mapping is ``f = -c``, hence the caller must
pass ``mu_j = -mean_cost(x_j)`` and ``M = -min_cost`` (see
:func:`max_in_maximization_convention`). ``L`` and ``var_j`` are unchanged
because ``|f(a)-f(b)| = |c(a)-c(b)|`` and variance ignores the sign.

Closed form (paper Eq. 6 / Proposition 1)::

    φ(x; x_j) = 0.5 * erfc(-z),
    z = ( L * ||x_j - x|| - M + mu_j ) / sqrt(2 * var_j)
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfc

# A small floor to keep variances/distances/Lipschitz away from zero.
_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Acquisition transformation
# --------------------------------------------------------------------------- #
def softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable soft-plus ``g(z) = ln(1 + e^z)``.

    Used to keep the acquisition strictly positive without moving its maxima,
    so that multiplying by penalizers ``0 <= φ <= 1`` is well-defined
    (paper §2: ``g`` is a positive, monotone transform of ``α``).
    """
    x = np.asarray(x, dtype=float)
    # log1p(exp(-|x|)) + max(x, 0) avoids overflow for large |x|.
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


# --------------------------------------------------------------------------- #
# Distances
# --------------------------------------------------------------------------- #
def distances_to(x_j: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Euclidean distance from a single point ``x_j`` to every row of ``X``.

    ``X`` is expected to be the SMAC-encoded design matrix
    (``convert_configurations_to_array``), where numerical hyperparameters are
    normalised to ``[0, 1]`` and inactive ones are imputed to their defaults, so
    a plain L2 distance matches what the surrogate sees.
    """
    x_j = np.asarray(x_j, dtype=float).reshape(1, -1)
    X = np.asarray(X, dtype=float)
    return np.linalg.norm(X - x_j, axis=1)


# --------------------------------------------------------------------------- #
# The local penalizer
# --------------------------------------------------------------------------- #
def local_penalizer(
    dist: np.ndarray,
    mu_j: float,
    var_j: float,
    L: float,
    M: float,
) -> np.ndarray:
    """Local penalizer ``φ(x; x_j)`` evaluated at candidates with given distances.

    Parameters
    ----------
    dist:
        ``||x_j - x||`` for every candidate ``x`` (1-D array).
    mu_j, var_j:
        Posterior mean / variance of ``f`` at ``x_j`` (maximisation convention).
    L:
        Valid Lipschitz constant (``> 0``).
    M:
        Estimated global maximum of ``f``.

    Returns
    -------
    np.ndarray
        ``φ`` in ``[0, 1]`` for every candidate. Close to ``x_j`` ⇒ ``φ ≈ 0``
        (suppress); far away ⇒ ``φ ≈ 1`` (no effect); monotone non-decreasing
        in ``dist``.
    """
    dist = np.asarray(dist, dtype=float)
    sigma_j = np.sqrt(max(float(var_j), _EPS))
    L = max(float(L), _EPS)
    z = (L * dist - M + mu_j) / (np.sqrt(2.0) * sigma_j)
    phi = 0.5 * erfc(-z)
    # erfc already maps to (0, 2); the 0.5 factor gives (0, 1). Clip for safety.
    return np.clip(phi, 0.0, 1.0)


def exclusion_radius(mu_j: float, L: float, M: float) -> float:
    """Radius ``r_j = (M - f(x_j)) / L`` of the exclusion ball (paper Eq. 5).

    Returned for diagnostics/plots only; the penalizer itself is the smooth,
    GP-aware version of this hard ball.
    """
    return max(float(M) - float(mu_j), 0.0) / max(float(L), _EPS)


# --------------------------------------------------------------------------- #
# Estimating M̂ (the maximum) and L̂ (the Lipschitz constant)
# --------------------------------------------------------------------------- #
def max_in_maximization_convention(
    costs: np.ndarray | None = None,
    pred_mean_costs: np.ndarray | None = None,
    mode: str = "mean",
) -> float:
    """Estimate ``M̂`` (maximum of ``f = -cost``) for SMAC's minimisation setting.

    Parameters
    ----------
    costs:
        Observed costs ``c`` (lower is better).
    pred_mean_costs:
        Predicted mean costs over the candidate pool (used by ``mode="mean"``).
    mode:
        ``"mean"`` ⇒ ``M̂ = -min(pred_mean_costs)`` (paper's ``max_X µ_n``);
        ``"obs"``  ⇒ ``M̂ = -min(costs)``           (paper's rougher ``max_i y_i``).

    Returns
    -------
    float
        ``M̂`` already in the maximisation convention (i.e. ``-min cost``).
    """
    if mode == "mean":
        source = pred_mean_costs if pred_mean_costs is not None else costs
    elif mode == "obs":
        source = costs if costs is not None else pred_mean_costs
    else:
        raise ValueError(f"unknown M-estimation mode: {mode!r}")
    if source is None or len(source) == 0:
        raise ValueError("max_in_maximization_convention: no values provided")
    return float(-np.min(np.asarray(source, dtype=float)))


def estimate_lipschitz_data(
    X: np.ndarray,
    y: np.ndarray,
    quantile: float | None = None,
    floor: float = 1e-6,
) -> float:
    """Estimate ``L̂`` from observed ``(x, y)`` pairs (no gradient needed).

    ``L̂ = max_{i≠j} |y_i - y_j| / ||x_i - x_j||`` (the empirical max slope), or a
    high ``quantile`` of those slopes for robustness to noise. Sign-invariant, so
    ``y`` may be either cost or ``-cost``.

    The paper prefers a *small but valid* ``L`` (larger exclusion ⇒ more diverse
    batches). The max-slope estimate is a lower bound on the true ``L∇`` over the
    sampled points; the quantile variant trades validity for diversity.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    if n < 2:
        return floor
    # Pairwise distances and |Δy| over the upper triangle.
    diff = X[:, None, :] - X[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    dy = np.abs(y[:, None] - y[None, :])
    iu, ju = np.triu_indices(n, k=1)
    d = dists[iu, ju]
    dyv = dy[iu, ju]
    valid = d > _EPS
    if not np.any(valid):
        return floor
    slopes = dyv[valid] / d[valid]
    L = np.quantile(slopes, quantile) if quantile is not None else slopes.max()
    return float(max(L, floor))


def estimate_lipschitz_grad(
    X_grid: np.ndarray,
    mu_grid: np.ndarray,
    floor: float = 1e-6,
) -> float:
    """Optional finite-difference ``L̂`` from surrogate-mean predictions on a grid.

    Approximates ``L∇ = max_x ||∇ µ(x)||`` (paper's GP-LCA, but model-free: the
    caller supplies the predicted means). Useful when the RF mean is smoother
    than the raw data slopes. Returns the max nearest-neighbour finite-difference
    slope of ``mu_grid`` over ``X_grid``.
    """
    X_grid = np.asarray(X_grid, dtype=float)
    mu = np.asarray(mu_grid, dtype=float).ravel()
    n = len(mu)
    if n < 2:
        return floor
    best = floor
    # Nearest-neighbour slope per point (O(n^2); grid pools are small).
    for i in range(n):
        d = np.linalg.norm(X_grid - X_grid[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        if d[j] > _EPS:
            best = max(best, abs(mu[i] - mu[j]) / d[j])
    return float(max(best, floor))
