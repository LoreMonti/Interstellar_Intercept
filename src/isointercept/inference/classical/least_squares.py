"""
Differential correction: least-squares orbit from all the
observations, with its covariance.

Gauss's method gives a starting state from three observations
with an approximate model. Here the state at the epoch t2 is
corrected so that the exact model (observe, with light time)
fits every observation, by Gauss-Newton iterations:

    P  = (J^T J)^-1,    dx = -P J^T r,

where r are the sky residuals divided by the noise SIGMA and J
their Jacobian. Because the residuals are in units of SIGMA, P
is directly the covariance of the fitted state.

References: Curtis, Orbital Mechanics for Engineering Students,
ch. 5; Vallado, Fundamentals of Astrodynamics and Applications,
ch. 10.
"""

import numpy as np

from isointercept.inference.classical.gauss import gauss
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import SIGMA


MAX_ITER   = 30      # Gauss-Newton iterations
MAX_HALVE  = 15      # step halvings before calling it a minimum
STEP_TOL   = 1e-3    # stop when every |dx_k| < STEP_TOL sqrt(P_kk)
FD_STEP    = 1e-7    # finite-difference step, relative to |r|, |v|


# --- Residuals ---


def residuals(x, t0, mjd, ra, dec, mu):
    """
    Sky residuals, computed minus observed, in units of SIGMA:
    first all ra residuals (times cos dec, so that they are
    angles on the sky), then all dec residuals.

    x   : array (6,), heliocentric state (r, v) at t0 (km, km/s)
    t0  : float, epoch of x as MJD in TDB
    mjd : array (N,), observation times as MJD in TDB
    ra  : array (N,), observed right ascensions (rad)
    dec : array (N,), observed declinations (rad)
    mu  : float, gravitational parameter of the Sun (km^3/s^2)

    Returns res: array (2N,), dimensionless.
    """
    ra_calc, dec_calc = observe(x[:3], x[3:], t0, mjd, mu)

    # ra difference wrapped to (-pi, pi]: 359.99 vs 0.01 deg is small
    d_ra  = np.mod(ra_calc - ra + np.pi, 2 * np.pi) - np.pi
    d_dec = dec_calc - dec

    return np.concatenate([d_ra * np.cos(dec), d_dec]) / SIGMA


def jacobian(x, t0, mjd, ra, dec, mu):
    """
    Jacobian of the residuals by central differences, one
    column per state component. The step is FD_STEP times |r|
    for positions (~20 km) and times |v| for velocities, so that
    a small component does not get a tiny step.

    Same arguments as residuals.

    Returns J: array (2N, 6).
    """
    h = np.empty(6)
    h[:3] = FD_STEP * np.linalg.norm(x[:3])
    h[3:] = FD_STEP * np.linalg.norm(x[3:])

    J = np.zeros((2 * len(mjd), 6))
    for k in range(6):
        x_plus      = np.copy(x)
        x_minus     = np.copy(x)
        x_plus[k]  += h[k]
        x_minus[k] -= h[k]

        res_plus  = residuals(x_plus, t0, mjd, ra, dec, mu)
        res_minus = residuals(x_minus, t0, mjd, ra, dec, mu)

        J[:, k] = (res_plus - res_minus) / (2 * h[k])

    return J


# --- Gauss-Newton ---


def differential_correction(x0, t0, mjd, ra, dec, mu):
    """
    Gauss-Newton from x0 to the least-squares state.

    A step that raises the cost |r|^2 is halved; if no halving
    helps, the cost is already at its minimum (the noise stops
    it from going lower) and the loop ends. The loop also ends
    when every step component is below STEP_TOL times its own
    standard deviation: chasing metres inside an uncertainty of
    thousands of km would never end.

    x0 : array (6,), starting state at t0 (km, km/s)
    other arguments as in residuals.

    Returns x, P, cost: array (6,), fitted state; array (6, 6),
    its covariance; float, the final |r|^2.
    """
    x    = np.asarray(x0, dtype=np.float64)
    res  = residuals(x, t0, mjd, ra, dec, mu)
    cost = res @ res

    for _ in range(MAX_ITER):
        J  = jacobian(x, t0, mjd, ra, dec, mu)
        P  = np.linalg.inv(J.T @ J)
        dx = -P @ (J.T @ res)

        # halve the step until the cost does not rise
        step     = 1.0
        improved = False
        for _ in range(MAX_HALVE):
            try:
                res_new = residuals(x + step * dx, t0, mjd, ra, dec, mu)
                improved = res_new @ res_new <= cost
            except RuntimeError:
                improved = False    # unphysical state: Kepler failed
            if improved:
                break
            step = step / 2
        if not improved:
            break

        x    = x + step * dx
        res  = res_new
        cost = res @ res

        if np.all(np.abs(step * dx) < STEP_TOL * np.sqrt(np.diag(P))):
            break

    # covariance at the final state
    J = jacobian(x, t0, mjd, ra, dec, mu)
    P = np.linalg.inv(J.T @ J)

    return x, P, cost


def fit_orbit(mjd, ra, dec, mu):
    """
    Orbit of one object from all its observations: Gauss's
    method on the first, middle and last observation, then
    differential correction from each candidate; the candidate
    with the lowest final cost wins.

    mjd, ra, dec, mu: as in residuals.

    Returns x, P, t2: array (6,), state at t2 (km, km/s);
    array (6, 6), its covariance; float, the epoch t2 (MJD TDB),
    the time of the middle observation.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    n   = len(mjd)
    idx = [0, n // 2, n - 1]
    candidates, t2 = gauss(mjd[idx], ra[idx], dec[idx], mu)

    best = None
    for r2, v2 in candidates:
        x0 = np.concatenate([r2, v2])
        try:
            x, P, cost = differential_correction(x0, t2, mjd, ra, dec,
                                                 mu)
        except RuntimeError:
            continue    # this candidate leads to an unphysical orbit
        if best is None or cost < best[2]:
            best = (x, P, cost)

    if best is None:
        raise RuntimeError("no Gauss candidate could be corrected")

    return best[0], best[1], t2
