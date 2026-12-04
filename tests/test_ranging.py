"""
Tests for systematic ranging.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.ranging import (
    fit_attributables,
    predict,
    ranging,
    residuals,
    states,
    unit_vectors,
    weights,
)
from isointercept.observers.ground import observer_state
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import SIGMA, simulate_arc


MU_SUN = 1.32712440018e11    # km^3/s^2
AU     = 1.495978707e8       # km

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])
T0 = 58051.0

# 'Oumuamua, two nights from Oct 23 2017
MJD, _, _ = simulate_arc(np.random.default_rng(0), R0, V0, T0, 22.08,
                         58049, 2, MU_SUN)
RA_TRUE, DEC_TRUE = observe(R0, V0, T0, MJD, MU_SUN)
T_REF = MJD[len(MJD) // 2]


def truth_at(t):
    """
    True heliocentric state of 'Oumuamua at time t, (6,).
    """
    r, v = propagate(R0[None], V0[None],
                     np.array([(t - T0) * 86400]), MU_SUN)
    return np.concatenate([r[0], v[0]])


def attributable_of(X, R, R_dot):
    """
    Exact inverse of states: attributable, rho and rho_dot of a
    state X seen from (R, R_dot).
    """
    rho_vec = X[:3] - R
    rho     = np.linalg.norm(rho_vec)
    u       = rho_vec / rho
    ra, dec = np.arctan2(u[1], u[0]), np.arcsin(u[2])
    rho_dot = u @ (X[3:] - R_dot)

    # angular part of the relative velocity, divided by rho
    w = (X[3:] - R_dot - rho_dot * u) / rho
    _, u_ra, u_dec = unit_vectors(np.array([ra]), np.array([dec]))
    ra_dot  = w @ u_ra[0] / np.cos(dec)**2
    dec_dot = w @ u_dec[0]

    return np.array([ra, dec, ra_dot, dec_dot]), rho, rho_dot


def test_predict_matches_observe():
    """
    The batched prediction must agree with simulate.astrometry
    for every orbit of the batch, to far below the noise.
    """
    X = np.stack([truth_at(T0), truth_at(T0) * 1.01])
    ra, dec = predict(X, T0, MJD, MU_SUN)

    for k in range(2):
        ra_k, dec_k = observe(X[k, :3], X[k, 3:], T0, MJD, MU_SUN)
        d_ra = np.mod(ra[k] - ra_k + np.pi, 2 * np.pi) - np.pi
        assert np.max(np.abs(d_ra)) < 1e-6 * SIGMA
        assert np.max(np.abs(dec[k] - dec_k)) < 1e-6 * SIGMA


def test_states_rebuilds_the_true_state():
    """
    Attributable, rho and rho_dot of the true state must give it
    back. A missing cos dec in du/dra, or angular rates in the
    wrong slot, would put the velocity off by km/s.
    """
    R, R_dot = (s[0] for s in observer_state(np.array([T_REF])))
    X_true   = truth_at(T_REF)
    A, rho, rho_dot = attributable_of(X_true, R, R_dot)

    X = states(A[None], np.array([rho]), np.array([rho_dot]), R, R_dot)

    assert np.linalg.norm(X[0, :3] - X_true[:3]) < 1e-6      # km
    assert np.linalg.norm(X[0, 3:] - X_true[3:]) < 1e-12     # km/s


def test_residuals_are_sky_angles_in_sigma():
    """
    Observed ra moved by 1 SIGMA on the sky (SIGMA / cos dec in
    ra) and dec by 2 SIGMA: computed minus observed must be -1
    and -2. Without cos dec the ra residual would be off by
    1 / cos dec.
    """
    R, R_dot = (s[0] for s in observer_state(np.array([T_REF])))
    A, rho, rho_dot = attributable_of(truth_at(T_REF), R, R_dot)

    res = residuals(A[None], np.array([rho]), np.array([rho_dot]),
                    R, R_dot, T_REF, MJD,
                    RA_TRUE + SIGMA / np.cos(DEC_TRUE),
                    DEC_TRUE + 2 * SIGMA, MU_SUN)[0]

    n = len(MJD)
    assert np.allclose(res[:n], -1, atol=1e-4)
    assert np.allclose(res[n:], -2, atol=1e-4)


def test_fit_at_the_true_range_finds_the_truth():
    """
    Noiseless angles, rho and rho_dot held at their true values,
    attributable started 2 arcsec and 10 % off: the fit must
    reach Q ~ 0 and the true attributable.
    """
    R, R_dot = (s[0] for s in observer_state(np.array([T_REF])))
    A_true, rho, rho_dot = attributable_of(truth_at(T_REF), R, R_dot)

    A_start = A_true * np.array([1, 1, 1.1, 0.9]) + [1e-5, -1e-5, 0, 0]
    A, Q = fit_attributables(A_start[None], np.array([rho]),
                             np.array([rho_dot]), R, R_dot, T_REF,
                             MJD, RA_TRUE, DEC_TRUE, MU_SUN, 12)

    assert Q[0] < 1e-4
    assert np.all(np.abs(A[0, :2] - A_true[:2]) < 0.01 * SIGMA)


def test_weights_cut_fast_orbits():
    """
    Two nodes with the same cost: one bound, one with v_inf far
    above V_INF_MAX. The fast one must get no weight.
    """
    r = np.array([AU, 0, 0])
    X = np.array([np.concatenate([r, [0, 30.0, 0]]),
                  np.concatenate([r, [0, 400.0, 0]])])

    w = weights(np.array([AU, AU]), np.array([5.0, 5.0]), X, MU_SUN)

    assert w[0] == 1.0 and w[1] == 0.0


def test_two_night_posterior_covers_the_truth():
    """
    Noiseless two-night arc of 'Oumuamua: the true (rho,
    rho_dot) must lie inside the 95 % highest-weight region,
    and the posterior must be wide (C1 gives one orbit here,
    ranging a range of distances).
    """
    t0, rho, _, w, _, Q = ranging(MJD, RA_TRUE, DEC_TRUE, MU_SUN)

    R, R_dot = (s[0] for s in observer_state(np.array([t0])))
    A_true, t_rho, t_rho_dot = attributable_of(truth_at(t0), R, R_dot)

    # log weight the truth would get as a node, as in weights
    _, Q_t = fit_attributables(A_true[None], np.array([t_rho]),
                               np.array([t_rho_dot]), R, R_dot, t0,
                               MJD, RA_TRUE, DEC_TRUE, MU_SUN, 4)
    log_w_truth = -0.5 * Q_t[0] + np.log(t_rho)
    log_w_nodes = -0.5 * Q + np.log(rho)

    level = w[log_w_nodes > log_w_truth].sum()

    assert level < 0.95
    assert np.ptp(rho[w > 1e-3 * w.max()]) > 0.01 * AU
