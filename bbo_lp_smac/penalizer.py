from __future__ import annotations

import numpy as np
from scipy.special import erfc

# A small floor to keep variances/distances/Lipschitz away from zero.
_EPS = 1e-12

# Acquisition transformation
def softplus(x: np.ndarray) -> np.ndarray:
    #Softplus activation (smooth ReLU) for transforming acquisition values.
    x = np.asarray(x, dtype=float)
    # log1p(exp(-|x|)) + max(x, 0) avoids overflow for large |x|.
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))

# Distances
def distances_to(x_j: np.ndarray, X: np.ndarray) -> np.ndarray:
    #Compute ||x_j - x|| for every candidate x in X.
    x_j = np.asarray(x_j, dtype=float).reshape(1, -1)
    X = np.asarray(X, dtype=float)
    return np.linalg.norm(X - x_j, axis=1)

# The local penalizer
def local_penalizer(
    dist: np.ndarray,
    mu_j: float,
    var_j: float,
    L: float,
    M: float,
) -> np.ndarray:
    #Compute the local penalizer.
    dist = np.asarray(dist, dtype=float)
    sigma_j = np.sqrt(max(float(var_j), _EPS))
    L = max(float(L), _EPS)
    z = (L * dist - M + mu_j) / (np.sqrt(2.0) * sigma_j)
    phi = 0.5 * erfc(-z)
    # erfc already maps to (0, 2); the 0.5 factor gives (0, 1). Clip for safety.
    return np.clip(phi, 0.0, 1.0)


def exclusion_radius(mu_j: float, L: float, M: float) -> float:
    #Compute the exclusion radius for a penalized batch.
    return max(float(M) - float(mu_j), 0.0) / max(float(L), _EPS)


# Estimating M̂ (the maximum) and L̂ (the Lipschitz constant)
def max_in_maximization_convention(
    costs: np.ndarray | None = None,
    pred_mean_costs: np.ndarray | None = None,
    mode: str = "mean",
) -> float:
    # Estimate the maximum cost (for penalization) from observed or predicted costs.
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
    # Optional L̂ from the raw data slopes (paper's RF-LCA).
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
    # Optional L̂ from the surrogate's predicted mean (paper's GP-LCA).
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
