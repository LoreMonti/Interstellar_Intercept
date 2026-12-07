"""
Tests for the MCMC posterior (C3).
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.mcmc import (
    adaptive_metropolis,
    effective_size,
    log_posterior,
    mcmc,
    split_rhat,
)
from isointercept.inference.classical.ranging import attributable, ranging
from isointercept.observers.ground import observer_state
from isointercept.simulate.cadence import simulate_arc


MU_SUN = 1.32712440018e11    # km^3/s^2
AU     = 1.495978707e8       # km

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])
T0 = 58051.0

# 'Oumuamua, three nights from Oct 23 2017, with noise
MJD, RA, DEC = simulate_arc(np.random.default_rng(0), R0, V0, T0, 22.08,
                            58049, 3, MU_SUN)


def truth_at(t):
    """
    True heliocentric state of 'Oumuamua at time t, (6,).
    """
    r, v = propagate(R0[None], V0[None],
                     np.array([(t - T0) * 86400]), MU_SUN)
    return np.concatenate([r[0], v[0]])


def weighted_quantiles(x, w, q):
    """
    Quantiles q (fractions) of x under the weights w.
    """
    order = np.argsort(x)
    cum   = np.cumsum(w[order])
    return x[order][np.searchsorted(cum, q)]


def test_diagnostics_on_known_chains():
    """
    Independent draws: R-hat 1 and effective size equal to the
    number of draws. Chains with shifted means: R-hat well
    above 1. A wrong between-chain term, or an autocorrelation
    sum that did not stop, would fail one of them.
    """
    rng = np.random.default_rng(0)
    iid = rng.normal(size=(32, 3000))

    assert abs(split_rhat(iid) - 1) < 0.005
    assert 0.9 < effective_size(iid) / iid.size < 1.1

    shifted = iid + 0.5 * np.arange(32)[:, None]
    assert split_rhat(shifted) > 2


def test_sampler_recovers_a_hard_gaussian():
    """
    A correlated Gaussian in 6-D whose scales span 12 orders of
    magnitude, like ranging coordinates, started 3 sigma off:
    after warm-up the samples must give its mean and spread to
    a few per cent of sigma, and converged chains.
    """
    rng  = np.random.default_rng(0)
    sd   = np.array([1, 10, 1e-6, 1e-6, 1e-12, 1e-12])
    corr = 0.9**np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    cov  = corr * np.outer(sd, sd)
    prec = np.linalg.inv(cov)
    mean = np.array([3, -20, 1, 0.5, 1e-9, -2e-9])

    def log_prob(x):
        d = x - mean
        return -0.5 * np.einsum("mi,ij,mj->m", d, prec, d)

    x0 = mean + 3 * rng.normal(size=(32, 6)) * sd
    keep, acc = adaptive_metropolis(log_prob, x0, 4 * np.diag(sd**2),
                                    rng, 3000, 3000)
    s = keep.reshape(-1, 6)

    assert 0.15 < acc < 0.35
    assert np.all(np.abs(s.mean(axis=0) - mean) < 0.05 * sd)
    assert np.all(np.abs(s.std(axis=0) / sd - 1) < 0.05)
    assert max(split_rhat(keep[:, :, j]) for j in range(6)) < 1.01


def test_sampler_crosses_between_two_peaks():
    """
    Two unit Gaussians in 6-D, 30 sigma apart, with weights 0.7
    and 0.3, chains started half on each. A random walk never
    crosses and would return 0.5 / 0.5; the chain-difference
    jumps must give the true weights.
    """
    rng   = np.random.default_rng(0)
    shift = np.array([30.0, 0, 0, 0, 0, 0])

    def log_prob(x):
        return np.logaddexp(
            np.log(0.7) - 0.5 * np.sum(x**2, axis=1),
            np.log(0.3) - 0.5 * np.sum((x - shift)**2, axis=1))

    x0 = rng.normal(size=(32, 6)) + shift * (np.arange(32) % 2)[:, None]
    keep, _ = adaptive_metropolis(log_prob, x0, np.eye(6), rng,
                                  3000, 6000)

    assert abs(np.mean(keep[:, :, 0] > 15) - 0.3) < 0.04


def test_log_posterior_matches_ranging():
    """
    At the ranging nodes the log posterior must be -Q/2 + log rho
    (the same likelihood and prior as ranging), and -inf outside
    the prior box.
    """
    t0, rho, rho_dot, _, X, Q, _ = ranging(MJD, RA, DEC, MU_SUN)
    R, R_dot = (s[0] for s in observer_state(np.array([t0])))

    i     = np.argsort(Q)[:5]
    A     = np.array([attributable(x, R, R_dot)[0] for x in X[i]])
    theta = np.column_stack([np.log(rho[i]), rho_dot[i], A])
    lp    = log_posterior(theta, R, R_dot, t0, MJD, RA, DEC, MU_SUN)

    assert np.allclose(lp, -0.5 * Q[i] + np.log(rho[i]), atol=1e-6)

    outside = theta[:1].copy()
    outside[0, 0] = np.log(20 * AU)
    assert log_posterior(outside, R, R_dot, t0, MJD, RA, DEC,
                         MU_SUN)[0] == -np.inf


def test_three_night_posterior_agrees_with_ranging_and_truth():
    """
    On three nights of 'Oumuamua the chains must converge, the
    true distance must lie inside the 95 % interval, and the
    5, 50, 95 % quantiles of rho must agree with ranging, an
    independent computation of the same posterior on a grid,
    to a small fraction of the interval width.
    """
    t0, theta, _, info = mcmc(MJD, RA, DEC, MU_SUN,
                              np.random.default_rng(1))
    rho = np.exp(theta[:, 0])

    R     = observer_state(np.array([t0]))[0][0]
    t_rho = np.linalg.norm(truth_at(t0)[:3] - R)

    q_mcmc = np.percentile(rho, [5, 50, 95])
    _, g_rho, _, w, _, _, _ = ranging(MJD, RA, DEC, MU_SUN)
    q_grid = weighted_quantiles(g_rho, w, [0.05, 0.5, 0.95])
    width  = q_mcmc[2] - q_mcmc[0]

    assert info["rhat"] < 1.02
    assert info["ess"] > 1000
    assert q_mcmc[0] < t_rho < q_mcmc[2]
    assert np.all(np.abs(q_mcmc - q_grid) < 0.05 * width)
