"""
Tests of C3b: the torch posterior (inference.classical.
posterior_torch) against the NumPy one of C3a, its gradient, and
the NUTS sampler (inference.classical.nuts) on a known target.
"""

import numpy as np
import pytest

from isointercept.inference.classical import nuts
from isointercept.inference.classical.mcmc import (
    effective_size,
    log_posterior,
    split_rhat,
)
from isointercept.inference.classical.posterior_torch import (
    Posterior,
    Scaling,
)
from isointercept.inference.classical.ranging import starting_attributable
from isointercept.observers.ground import observer_state
from isointercept.simulate.astrometry import observe


MU  = 1.32712440018e11    # km^3/s^2
AU  = 1.495978707e8       # km


@pytest.fixture(scope="module")
def arc():
    """
    Two pairs a night over three nights of an inbound hyperbola,
    without noise, and its torch posterior.
    """
    t0  = 61000.2
    mjd = np.array([t0 - 3, t0 - 3 + 0.02, t0, t0 + 0.02,
                    t0 + 3, t0 + 3 + 0.02])
    X0  = np.array([2.0 * AU, 0.5 * AU, 0.3 * AU, -25.0, 10.0, 3.0])
    ra, dec = observe(X0[:3], X0[3:], t0, mjd, MU)
    tc  = mjd[len(mjd) // 2]
    sc  = Scaling(starting_attributable(mjd, ra, dec, tc), len(mjd),
                  (mjd[-1] - mjd[0]) * 86400.0)
    return mjd, ra, dec, tc, sc, Posterior(mjd, ra, dec, tc, sc, MU)


def random_u(rng, n):
    return np.column_stack([rng.uniform(-1, 1.5, n),
                            rng.uniform(-30, 30, n),
                            rng.normal(0, 3, (n, 4))])


def test_posterior_matches_numpy(arc):
    """
    The torch log p of u equals the NumPy log p of C3a at the
    same orbit plus log(rho / 1 au), the Jacobian of rho_dot ->
    rho_dot / rho: a different likelihood, prior or light time
    would show as a difference far above round-off.
    """
    mjd, ra, dec, tc, sc, post = arc
    u     = random_u(np.random.default_rng(0), 50)
    lp, _ = post.log_prob_grad(u)
    R, R_dot = (s[0] for s in observer_state(np.array([tc])))
    lp_np = log_posterior(sc.to_theta(u), R, R_dot, tc, mjd, ra, dec, MU)

    ok = np.isfinite(lp_np)
    assert ok.sum() > 40
    assert np.array_equal(ok, np.isfinite(lp))
    diff = lp[ok] - lp_np[ok] - u[ok, 0]
    assert np.max(np.abs(diff) / (1 + np.abs(lp_np[ok]))) < 1e-9


def test_scaling_round_trip(arc):
    """
    to_u undoes to_theta. The angles are about 6 rad in units of
    1e-7 rad, so round-off in u is about 1e-8.
    """
    sc = arc[4]
    u  = random_u(np.random.default_rng(1), 20)
    assert np.allclose(sc.to_u(sc.to_theta(u)), u, rtol=0, atol=1e-6)


def test_posterior_gradient(arc):
    """
    The autograd gradient matches central differences; a wrong
    sign in the chain through rho_dot = u_1 rho would not.
    """
    post = arc[5]
    u    = random_u(np.random.default_rng(2), 10)
    _, g = post.log_prob_grad(u)
    h    = 1e-6
    for j in range(6):
        e  = np.zeros(6)
        e[j] = h
        fd = (post.log_prob_grad(u + e)[0]
              - post.log_prob_grad(u - e)[0]) / (2 * h)
        scale = np.abs(g).max(axis=1) + 1
        assert np.max(np.abs(fd - g[:, j]) / scale) < 1e-5


def test_nuts_recovers_correlated_gaussian():
    """
    On a 6-d Gaussian with correlations and variances spread
    over ten orders of magnitude, started three sigma off, NUTS
    returns the mean to 0.05 sigma and the variances to 10 %,
    with split R-hat below 1.01: a wrong leapfrog, U-turn test or
    metric would bias them.
    """
    rng = np.random.default_rng(3)
    d   = 6
    A   = rng.normal(size=(d, d))
    s   = 10.0 ** np.arange(-5, 1)
    C   = (A @ A.T + 0.1 * np.eye(d)) * np.outer(s, s)
    P   = np.linalg.inv(C)
    m   = np.arange(d, dtype=float)

    def log_prob_grad(x):
        z = x - m
        return -0.5 * np.einsum("ki,ij,kj->k", z, P, z), -z @ P

    K     = 8
    sd    = np.sqrt(np.diag(C))
    x0    = m + 3 * sd * rng.normal(size=(K, d))
    Minv0 = np.repeat(np.diag(4 * sd**2)[None], K, axis=0)
    keep, info = nuts.sample(log_prob_grad, x0, Minv0, rng, 400, 600)

    flat = keep.reshape(-1, d)
    assert np.all(np.abs(flat.mean(axis=0) - m) / sd < 0.05)
    assert np.all(np.abs(flat.var(axis=0) / sd**2 - 1) < 0.1)
    assert max(split_rhat(keep[:, :, j]) for j in range(d)) < 1.01
    assert min(effective_size(keep[:, :, j]) for j in range(d)) > 1000
    assert info["divergences"] == 0
