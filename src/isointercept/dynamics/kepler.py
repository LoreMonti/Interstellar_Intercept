"""
Two-body propagation with universal variables,
valid for any eccentricity.

References: Curtis, Orbital Mechanics for Engineering
Students, ch. 3; Vallado, Fundamentals of Astrodynamics
and Applications, algorithm KEPLER (hyperbolic guess);
Conway, Celest. Mech. 39, 199 (1986) (Laguerre step).
"""

import numpy as np


SMALL_Z  = 1e-2    # below this |z|, use the Taylor series
MAX_ITER = 50      # Newton iterations before giving up
TOL      = 1e-12   # relative: stop when |step| < TOL * (1 + |chi|)


# --- Stumpff functions ---


def stumpff_c(z):
    """
    Stumpff function C(z) = (1 - cos sqrt z) / z,
    extended to z < 0 (cosh).

    Near z = 0 the closed form subtracts two nearly equal
    numbers and loses digits as eps / z (1e-8 at z = 2e-8), so
    for |z| < SMALL_Z the Taylor series is used; its first
    neglected term is below 1e-18 there.
    """
    z      = np.asarray(z, dtype=np.float64)
    result = (1 / 2 - z / 24 + z**2 / 720 - z**3 / 40320
              + z**4 / 3628800)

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
    extended to z < 0 (sinh); Taylor series for |z| < SMALL_Z,
    as in stumpff_c.
    """
    z      = np.asarray(z, dtype=np.float64)
    result = (1 / 6 - z / 120 + z**2 / 5040 - z**3 / 362880
              + z**4 / 39916800)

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
    the linear guess overshoots until cosh overflows; Vallado's
    logarithmic guess fixes long times. It is an asymptotic
    form, though: for short times it can be far too large or
    even have the wrong sign (chi0 = +1.8e4 against a solution
    of -235 at r0 = 2.6 au, dt = -3 d), and the iteration then
    diverges. For short times dchi/dt = sqrt(mu) / r gives
    chi0 = sqrt(mu) dt / r0; take the smaller of the two in
    size, with the sign of dt.
    """
    chi = np.sqrt(mu) * np.abs(alpha) * dt

    # dt = 0 is left at chi = 0: the log below would be log(0)
    hyp = (alpha < 0) & (dt != 0)
    a   = 1 / alpha[hyp]
    sgn = np.sign(dt[hyp])

    denom = (r0[hyp] * vr0[hyp]
             + sgn * np.sqrt(-mu * a) * (1 - alpha[hyp] * r0[hyp]))

    # a negative log argument gives NaN, which fmin ignores
    with np.errstate(invalid="ignore", divide="ignore"):
        chi_log = np.sqrt(-a) * np.log(
            -2 * mu * alpha[hyp] * dt[hyp] / denom)
    chi_short = np.sqrt(mu) * dt[hyp] / r0[hyp]

    chi[hyp] = sgn * np.fmin(np.abs(chi_short), np.abs(chi_log))

    return chi


def solve_universal_kepler(r0, vr0, alpha, dt, mu):
    """
    Solve the universal Kepler equation for chi, one value
    per object, with the Laguerre-Conway method.

    Plain Newton fails on a few very eccentric or nearly
    parabolic orbits (about 1 in 20 000 in our tests);
    Laguerre-Conway converged on all 400 000 tested.

    Near perihelion F' = r is small and even Laguerre's step
    can land far beyond the root (chi = -2.2e6 against -5.2e4
    on a fast hyperbola propagated back 264 days through
    perihelion), from where cosh makes the way back too slow.
    Since F' = r > 0, F is increasing and its sign tells on
    which side of the root chi lies: the solver keeps a bracket
    [lo, hi] for each object, bisects when the step leaves it,
    and while one side is still open limits the step to
    max(|chi|, sqrt(mu) |dt| / r0).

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

    chi  = initial_guess(r0, vr0, alpha, dt, mu)
    done = np.zeros(chi.shape, dtype=bool)

    # bracket of the root, and the largest step while it is open
    lo  = np.full(chi.shape, -np.inf)
    hi  = np.full(chi.shape,  np.inf)
    cap = np.sqrt(mu) * np.abs(dt) / r0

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
        conv = np.abs(step) < TOL * (1 + np.abs(chi))

        # F is increasing: F < 0 means chi is below the root
        lo = np.where(F < 0, np.maximum(lo, chi), lo)
        hi = np.where(F > 0, np.minimum(hi, chi), hi)

        # one side still open: no jump larger than chi's scale
        limit = np.maximum(np.abs(chi), cap)
        new   = np.clip(chi - step, chi - limit, chi + limit)

        # step out of the bracket (or onto its ends): bisect.
        # Not once converged: there the sign of F is round-off
        closed = np.isfinite(lo) & np.isfinite(hi)
        out    = closed & ((new <= lo) | (new >= hi)) & ~conv
        new[out] = 0.5 * (lo[out] + hi[out])

        # objects already converged keep their chi: on far
        # hyperbolas round-off makes the step jitter just
        # above TOL, and one of them would block the batch
        chi[~done] = new[~done]
        done       = done | conv

        if np.all(done):
            return chi

    raise RuntimeError(f"no convergence in {MAX_ITER} iterations")


# --- Propagation ---


def propagate(r0, v0, dt, mu):
    """
    Propagate a two-body orbit with universal variables.

    r0 : array (N, 3), initial positions (km)
    v0 : array (N, 3), initial velocities (km/s)
    dt : array (N,), times of flight (s), may be negative
    mu : float, gravitational parameter (km^3/s^2)

    Returns r, v: arrays (N, 3), final positions (km) and
    velocities (km/s).
    """
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    dt = np.asarray(dt, dtype=np.float64)

    r0_norm = np.linalg.norm(r0, axis=1)
    v0_norm = np.linalg.norm(v0, axis=1)
    vr0     = np.sum(r0 * v0, axis=1) / r0_norm
    alpha   = 2 / r0_norm - v0_norm**2 / mu

    # one chi per object
    chi = solve_universal_kepler(r0_norm, vr0, alpha, dt, mu)

    z = alpha * chi**2
    C = stumpff_c(z)
    S = stumpff_s(z)

    f = 1 - chi**2 / r0_norm * C
    g = dt - chi**3 / np.sqrt(mu) * S

    r = f[:, None] * r0 + g[:, None] * v0
    r_norm = np.linalg.norm(r, axis=1)

    f_dot = np.sqrt(mu) / (r_norm * r0_norm) * chi * (z * S - 1)
    g_dot = 1 - chi**2 / r_norm * C

    v = f_dot[:, None] * r0 + g_dot[:, None] * v0

    return r, v
