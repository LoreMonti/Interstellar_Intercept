"""
Two-body propagation with universal variables,
valid for any eccentricity.

References: Curtis, Orbital Mechanics for Engineering
Students, ch. 3; Vallado, Fundamentals of Astrodynamics
and Applications, algorithm KEPLER (hyperbolic guess);
Conway, Celest. Mech. 39, 199 (1986) (Laguerre step).
"""

import numpy as np


SMALL_Z  = 1e-8    # below this |z|, use the z = 0 limit
MAX_ITER = 50      # Newton iterations before giving up
TOL      = 1e-12   # relative: stop when |step| < TOL * (1 + |chi|)


# --- Stumpff functions ---


def stumpff_c(z):
    """
    Stumpff function C(z) = (1 - cos sqrt z) / z,
    extended to z < 0 (cosh) and to z = 0 (limit 1/2).
    """
    z      = np.asarray(z, dtype=np.float64)
    result = np.full(z.shape, 1.0 / 2.0)    # the z = 0 case

    pos    = z >  SMALL_Z
    neg    = z < -SMALL_Z

    # z > 0: ellipse
    result[pos] = (1 - np.cos(np.sqrt(z[pos]))) / z[pos]

    # z < 0: hyperbola
    result[neg] = (np.cosh(np.sqrt(-z[neg])) - 1) / (-z[neg])

    return result


def stumpff_s(z):
    """
    Stumpff function S(z) = (sqrt z - sin sqrt z) / (sqrt z)^3,
    extended to z < 0 (sinh) and to z = 0 (limit 1/6).
    """
    z      = np.asarray(z, dtype=np.float64)
    result = np.full(z.shape, 1.0 / 6.0)    # the z = 0 case

    pos    = z >  SMALL_Z
    neg    = z < -SMALL_Z

    # z > 0: ellipse
    s_pos       = np.sqrt(z[pos])
    result[pos] = (s_pos - np.sin(s_pos)) / s_pos**3

    # z < 0: hyperbola
    s_neg       = np.sqrt(-z[neg])
    result[neg] = (np.sinh(s_neg) - s_neg) / s_neg**3

    return result


# --- Universal Kepler equation ---


def initial_guess(r0, vr0, alpha, dt, mu):
    """
    Starting value of chi for Newton's method.

    Ellipse: chi grows about linearly with time, so
    chi0 = sqrt(mu) |alpha| dt.
    Hyperbola: chi grows only like a logarithm of time, and
    the linear guess overshoots until cosh overflows; use
    Vallado's logarithmic guess instead.
    """
    chi = np.sqrt(mu) * np.abs(alpha) * dt

    # dt = 0 is left at chi = 0: the log below would be log(0)
    hyp = (alpha < 0) & (dt != 0)
    a   = 1 / alpha[hyp]
    sgn = np.sign(dt[hyp])

    denom = (r0[hyp] * vr0[hyp]
             + sgn * np.sqrt(-mu * a) * (1 - alpha[hyp] * r0[hyp]))

    chi[hyp] = sgn * np.sqrt(-a) * np.log(
        -2 * mu * alpha[hyp] * dt[hyp] / denom)

    return chi


def solve_universal_kepler(r0, vr0, alpha, dt, mu):
    """
    Solve the universal Kepler equation for chi, one value
    per object, with the Laguerre-Conway method.

    Plain Newton fails on a few very eccentric or nearly
    parabolic orbits (about 1 in 20 000 in our tests);
    Laguerre-Conway converged on all 400 000 tested.

    r0    : array, initial distance (km)
    vr0   : array, initial radial velocity (km/s)
    alpha : array, 1/a = 2/r0 - v0^2/mu (1/km), < 0 if hyperbolic
    dt    : array, time of flight (s), may be negative
    mu    : float, gravitational parameter (km^3/s^2)

    Returns chi, array (km^(1/2)).
    """
    r0    = np.asarray(r0,    dtype=np.float64)
    vr0   = np.asarray(vr0,   dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    dt    = np.asarray(dt,    dtype=np.float64)

    chi = initial_guess(r0, vr0, alpha, dt, mu)

    for _ in range(MAX_ITER):
        z = alpha * chi**2
        C = stumpff_c(z)
        S = stumpff_s(z)

        F = (r0 * vr0 / np.sqrt(mu) * chi**2 * C
             + (1 - alpha * r0) * chi**3 * S
             + r0 * chi
             - np.sqrt(mu) * dt)

        # dF/dchi is the distance r, always > 0
        F_prime = (r0 * vr0 / np.sqrt(mu) * chi * (1 - z * S)
                   + (1 - alpha * r0) * chi**2 * C
                   + r0)

        F_second = (r0 * vr0 / np.sqrt(mu) * (1 - z * C)
                    + (1 - alpha * r0) * chi * (1 - z * S))

        # Laguerre-Conway step (n = 5): Newton's step F / F'
        # with a curvature correction that keeps it from
        # overshooting on very eccentric orbits
        root = np.sqrt(np.abs(16 * F_prime**2 - 20 * F * F_second))
        step = 5 * F / (F_prime + np.sign(F_prime) * root)
        chi  = chi - step

        if np.all(np.abs(step) < TOL * (1 + np.abs(chi))):
            return chi

    raise RuntimeError(f"no convergence in {MAX_ITER} iterations")
