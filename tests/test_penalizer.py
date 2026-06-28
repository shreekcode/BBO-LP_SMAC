"""Unit tests for the surrogate-agnostic BBO-LP math (``bbo_lp_smac.penalizer``).

These need only numpy + scipy, so they run without SMAC installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from bbo_lp_smac import penalizer as P


# --------------------------------------------------------------------------- #
# softplus
# --------------------------------------------------------------------------- #
def test_softplus_basic_values():
    assert P.softplus(0.0) == pytest.approx(np.log(2.0))
    # large positive -> ~ identity; large negative -> ~ 0
    assert P.softplus(50.0) == pytest.approx(50.0, abs=1e-6)
    assert P.softplus(-50.0) == pytest.approx(0.0, abs=1e-6)


def test_softplus_no_overflow():
    out = P.softplus(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(out))
    assert out[2] == pytest.approx(1000.0, abs=1e-6)


def test_softplus_is_monotone_and_positive():
    xs = np.linspace(-20, 20, 200)
    ys = P.softplus(xs)
    assert np.all(ys > 0)
    assert np.all(np.diff(ys) > 0)


# --------------------------------------------------------------------------- #
# distances
# --------------------------------------------------------------------------- #
def test_distances_to():
    X = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
    d = P.distances_to(np.array([0.0, 0.0]), X)
    assert d == pytest.approx([0.0, 5.0, 1.0])


# --------------------------------------------------------------------------- #
# local penalizer: range, monotonicity, limits
# --------------------------------------------------------------------------- #
def test_phi_in_unit_interval():
    dist = np.linspace(0, 20, 100)
    phi = P.local_penalizer(dist, mu_j=0.0, var_j=1.0, L=1.0, M=3.0)
    assert np.all(phi >= 0.0) and np.all(phi <= 1.0)


def test_phi_monotone_nondecreasing_in_distance():
    dist = np.linspace(0, 20, 200)
    phi = P.local_penalizer(dist, mu_j=0.0, var_j=1.0, L=1.0, M=3.0)
    assert np.all(np.diff(phi) >= -1e-12)


def test_phi_suppresses_near_and_frees_far():
    # close to x_j -> strong suppression; far away -> no effect
    near = P.local_penalizer(np.array([0.0]), mu_j=-5.0, var_j=1.0, L=1.0, M=3.0)[0]
    far = P.local_penalizer(np.array([1e3]), mu_j=-5.0, var_j=1.0, L=1.0, M=3.0)[0]
    assert near < 0.5
    assert far == pytest.approx(1.0, abs=1e-6)


def test_phi_stronger_exclusion_when_point_is_far_below_max():
    # A point whose mean is far below M should exclude more strongly at its centre
    # than a near-optimal point (paper: f(x_j) near M -> small ball).
    d0 = np.array([0.0])
    phi_far_below = P.local_penalizer(d0, mu_j=-10.0, var_j=1.0, L=1.0, M=3.0)[0]
    phi_near_opt = P.local_penalizer(d0, mu_j=2.9, var_j=1.0, L=1.0, M=3.0)[0]
    assert phi_far_below < phi_near_opt


def test_exclusion_radius_grows_when_point_far_from_max():
    r_near = P.exclusion_radius(mu_j=2.9, L=1.0, M=3.0)
    r_far = P.exclusion_radius(mu_j=-10.0, L=1.0, M=3.0)
    assert r_far > r_near
    # larger L shrinks the ball
    assert P.exclusion_radius(mu_j=-10.0, L=10.0, M=3.0) < r_far


# --------------------------------------------------------------------------- #
# M̂ estimation incl. SMAC minimisation -> maximisation mapping
# --------------------------------------------------------------------------- #
def test_M_obs_is_negative_min_cost():
    costs = np.array([0.3, 0.1, 0.5])
    assert P.max_in_maximization_convention(costs=costs, mode="obs") == pytest.approx(-0.1)


def test_M_mean_uses_predicted_means():
    pred = np.array([0.2, 0.05, 0.4])
    M = P.max_in_maximization_convention(pred_mean_costs=pred, mode="mean")
    assert M == pytest.approx(-0.05)


# --------------------------------------------------------------------------- #
# L̂ estimation
# --------------------------------------------------------------------------- #
def test_lipschitz_data_recovers_linear_slope():
    x = np.linspace(0, 1, 11).reshape(-1, 1)
    y = 3.0 * x.ravel()  # exact slope 3
    L = P.estimate_lipschitz_data(x, y)
    assert L == pytest.approx(3.0, rel=1e-6)


def test_lipschitz_data_sign_invariant():
    x = np.linspace(0, 1, 11).reshape(-1, 1)
    y = 3.0 * x.ravel()
    assert P.estimate_lipschitz_data(x, y) == pytest.approx(
        P.estimate_lipschitz_data(x, -y)
    )


def test_lipschitz_quantile_is_smaller_than_max():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, size=(40, 2))
    y = rng.normal(size=40)  # noisy -> spread of slopes
    L_max = P.estimate_lipschitz_data(x, y)
    L_q = P.estimate_lipschitz_data(x, y, quantile=0.9)
    assert L_q <= L_max


def test_lipschitz_grad_on_smooth_line():
    x = np.linspace(0, 1, 21).reshape(-1, 1)
    mu = 2.0 * x.ravel()
    assert P.estimate_lipschitz_grad(x, mu) == pytest.approx(2.0, rel=1e-6)


# --------------------------------------------------------------------------- #
# End-to-end 1-D selection mechanic (the "right side" sign check)
# --------------------------------------------------------------------------- #
def test_penalization_shifts_argmax_to_second_mode():
    """Two equal acquisition peaks at -5 and +5. After committing to one peak,
    the penalized acquisition's argmax must move to the *other* peak."""
    grid = np.linspace(-10, 10, 401).reshape(-1, 1)

    def bump(centre):
        return np.exp(-0.5 * ((grid.ravel() - centre) / 1.0) ** 2)

    acq = bump(-5.0) + bump(5.0)
    a = P.softplus(acq)

    i1 = int(np.argmax(a))
    x1 = grid[i1]
    assert x1 == pytest.approx(-5.0, abs=0.2) or x1 == pytest.approx(5.0, abs=0.2)

    dist = P.distances_to(x1, grid)
    # mean well below max -> a real exclusion ball of radius ~ (M-mu)/L = 2
    a = a * P.local_penalizer(dist, mu_j=0.0, var_j=1.0, L=1.0, M=2.0)

    x2 = grid[int(np.argmax(a))]
    assert abs(x2 - x1) > 5.0  # jumped to the other mode
