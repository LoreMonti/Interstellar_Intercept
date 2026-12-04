"""
Tests for differential correction (least-squares orbit and
covariance).
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.least_squares import fit_orbit
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import SIGMA, simulate_arc


MU_SUN = 1.32712440018e11    # km^3/s^2

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])
T0 = 58051.0

# 'Oumuamua, five nights from Oct 23 2017: ten observation times
MJD, _, _ = simulate_arc(np.random.default_rng(0), R0, V0, T0, 22.08,
                         58049, 5, MU_SUN)
RA_TRUE, DEC_TRUE = observe(R0, V0, T0, MJD, MU_SUN)


def true_state(t2):
    """
    True state of 'Oumuamua at the fit epoch t2.
    """
    r, v = propagate(R0[None], V0[None],
                     np.array([(t2 - T0) * 86400]), MU_SUN)
    return np.concatenate([r[0], v[0]])


def test_noiseless_arc_is_fitted_exactly():
    """
    Without noise the fit, started from Gauss's ~6e4 km guess,
    must land on the true state: error far inside the
    covariance and residuals near zero.
    """
    x, P, t2 = fit_orbit(MJD, RA_TRUE, DEC_TRUE, MU_SUN)
    e = x - true_state(t2)

    assert np.linalg.norm(e[:3]) < 10      # km, against ~3e4 sigma
    assert e @ np.linalg.solve(P, e) < 1e-4


def test_covariance_is_calibrated():
    """
    Over 100 noisy arcs the squared Mahalanobis distance
    d^2 = e^T P^-1 e of the true state must follow a chi-square
    with 6 degrees of freedom: mean 6 (standard error 0.35
    here) and 95 % of the cases below 12.59. A covariance off by
    a factor (residuals not divided by SIGMA, cos dec missing)
    would move the mean far from 6.
    """
    rng = np.random.default_rng(1)
    d2  = []
    for _ in range(100):
        ra  = RA_TRUE + SIGMA / np.cos(DEC_TRUE) * rng.normal(size=10)
        dec = DEC_TRUE + SIGMA * rng.normal(size=10)

        x, P, t2 = fit_orbit(MJD, ra, dec, MU_SUN)
        e = x - true_state(t2)
        d2.append(e @ np.linalg.solve(P, e))

    d2 = np.array(d2)
    assert 5.0 < np.mean(d2) < 7.0
    assert np.mean(d2 < 12.59) > 0.88
