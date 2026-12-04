"""
Systematic ranging: a posterior over orbits from a short arc.

Two or three nights of angles fix where the object is on the
sky and how fast it moves there, the attributable
A = (ra, dec, ra_dot, dec_dot) at an epoch t0, but hardly its
distance rho from the observer and radial velocity rho_dot. A
single least-squares orbit then picks one point of a long,
curved valley and its covariance is meaningless.

Ranging covers the unknown pair (rho, rho_dot) with a grid. At
each node the attributable is fitted to all observations, so
every node is a full orbit with chi^2 cost Q, and gets the
weight

    w ~ exp(-Q / 2) * prior(rho, rho_dot).

The prior keeps hyperbolic orbits up to v_inf = V_INF_MAX (the
one used for asteroids, Scout's, does not admit them). Where
the posterior is narrower than a grid cell, the grid is
refined around the nodes that carry the weight.

Reference: Farnocchia, Chesley, Micheli, Systematic ranging and
late warning asteroid impacts, Icarus (2015),
doi:10.1016/j.icarus.2015.05.032.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.observers.ground import observer_state
from isointercept.simulate.astrometry import C_LIGHT
from isointercept.simulate.cadence import SIGMA


AU        = 1.495978707e8   # km
DAY       = 86400.0         # s
RHO_MIN   = 0.003 * AU      # nearest distance tried (km)
RHO_MAX   = 10 * AU         # farthest distance tried (km)
RHOD_MAX  = 100.0           # largest |rho_dot| tried (km/s)
N_RHO     = 60              # coarse grid, log rho
N_RHOD    = 61              # coarse grid, rho_dot
N_FINE    = 41              # refined grid, per axis
N_EFF_MIN = 200             # refine until this many nodes count
MAX_REF   = 5               # largest number of refinements
KEEP_MASS = 0.9999          # weight kept inside the refined box
V_INF_MAX = 200.0           # prior: v_inf above this ruled out (km/s)
N_ITER    = 12              # Gauss-Newton iterations, coarse grid
N_ITER_WS = 4               # same, refined grid (warm start)
MAX_HALVE = 8               # step halvings before keeping A
LIGHT_IT  = 3               # light-time iterations

FD_STEPS  = np.array([1e-7, 1e-7, 1e-12, 1e-12])  # rad, rad, rad/s, rad/s
MAX_STEP  = np.array([1e-3, 1e-3, 1e-7, 1e-7])    # same units


# --- Prediction ---


def predict(X, t0, mjd, mu):
    """
    Right ascension and declination of K orbits at N times,
    seen from Rubin, corrected for light time: the batched
    version of simulate.astrometry.observe.

    X   : array (K, 6), heliocentric states at t0 (km, km/s)
    t0  : float, epoch of X as MJD in TDB
    mjd : array (N,), observation times as MJD in TDB
    mu  : float, gravitational parameter of the Sun (km^3/s^2)

    Returns ra, dec: arrays (K, N), in radians.
    """
    K, N = len(X), len(mjd)

    # all K * N (orbit, time) pairs, orbit-major
    r0    = np.repeat(X[:, :3], N, axis=0)
    v0    = np.repeat(X[:, 3:], N, axis=0)
    dt    = np.tile((mjd - t0) * DAY, K)
    obs_r = np.tile(observer_state(mjd)[0], (K, 1))

    # light time: the light seen at t left the object at t - tau
    tau = np.zeros(K * N)
    for _ in range(LIGHT_IT):
        r, _ = propagate(r0, v0, dt - tau, mu)
        rho  = r - obs_r
        tau  = np.linalg.norm(rho, axis=1) / C_LIGHT

    ra  = np.arctan2(rho[:, 1], rho[:, 0])
    dec = np.arcsin(rho[:, 2] / np.linalg.norm(rho, axis=1))

    return ra.reshape(K, N), dec.reshape(K, N)


# --- From attributable and range to state ---


def unit_vectors(ra, dec):
    """
    Line-of-sight unit vector and its derivatives.

    ra, dec : arrays (K,), in radians

    Returns u, u_ra, u_dec: arrays (K, 3), the direction u and
    its partial derivatives du/dra, du/ddec. Note that du/dra
    has length cos dec, not 1.
    """
    cos_d, sin_d = np.cos(dec), np.sin(dec)
    cos_a, sin_a = np.cos(ra),  np.sin(ra)

    u     = np.stack([cos_d * cos_a,  cos_d * sin_a, sin_d], axis=1)
    u_ra  = np.stack([-cos_d * sin_a, cos_d * cos_a, 0 * ra], axis=1)
    u_dec = np.stack([-sin_d * cos_a, -sin_d * sin_a, cos_d], axis=1)

    return u, u_ra, u_dec


def states(A, rho, rho_dot, R, R_dot):
    """
    Heliocentric states from attributables and ranges.

        r = R + rho u,
        v = R_dot + rho_dot u + rho (ra_dot u_ra + dec_dot u_dec).

    A       : array (K, 4), attributables (ra, dec, ra_dot,
              dec_dot) at t0 (rad, rad/s)
    rho     : array (K,), distances from the observer (km)
    rho_dot : array (K,), radial velocities (km/s)
    R       : array (3,), observer's heliocentric position at t0
    R_dot   : array (3,), observer's heliocentric velocity at t0

    Returns X: array (K, 6), states (km, km/s).
    """
    ra, dec, ra_dot, dec_dot = A.T
    u, u_ra, u_dec = unit_vectors(ra, dec)

    r = R + rho[:, None] * u
    v = (R_dot + rho_dot[:, None] * u
         + rho[:, None] * (ra_dot[:, None] * u_ra
                           + dec_dot[:, None] * u_dec))

    return np.concatenate([r, v], axis=1)


def attributable(X, R, R_dot):
    """
    Exact inverse of states, for one state: the attributable,
    rho and rho_dot of X seen from (R, R_dot). Used to place a
    known orbit (the truth, in tests and studies) on the
    ranging plane.

    X        : array (6,), heliocentric state (km, km/s)
    R, R_dot : arrays (3,), observer's position and velocity

    Returns A, rho, rho_dot: array (4,) (rad, rad/s), and two
    floats (km, km/s).
    """
    rho_vec = X[:3] - R
    rho     = np.linalg.norm(rho_vec)
    u       = rho_vec / rho
    ra      = np.arctan2(u[1], u[0])
    dec     = np.arcsin(u[2])
    rho_dot = u @ (X[3:] - R_dot)

    # angular part of the relative velocity, divided by rho;
    # u_ra has length cos dec, hence the cos^2
    w = (X[3:] - R_dot - rho_dot * u) / rho
    _, u_ra, u_dec = unit_vectors(np.array([ra]), np.array([dec]))
    ra_dot  = w @ u_ra[0] / np.cos(dec)**2
    dec_dot = w @ u_dec[0]

    return np.array([ra, dec, ra_dot, dec_dot]), rho, rho_dot


# --- Fit of the attributables ---


def residuals(A, rho, rho_dot, R, R_dot, t0, mjd, ra, dec, mu):
    """
    Sky residuals of K orbits, computed minus observed, in units
    of SIGMA: first the ra residuals (times cos dec), then the
    dec residuals, as in least_squares.residuals.

    Returns res: array (K, 2N), dimensionless.
    """
    X = states(A, rho, rho_dot, R, R_dot)
    ra_calc, dec_calc = predict(X, t0, mjd, mu)

    # ra difference wrapped to (-pi, pi]
    d_ra  = np.mod(ra_calc - ra + np.pi, 2 * np.pi) - np.pi
    d_dec = dec_calc - dec

    return np.concatenate([d_ra * np.cos(dec), d_dec], axis=1) / SIGMA


def fit_attributables(A, rho, rho_dot, R, R_dot, t0, mjd, ra, dec,
                      mu, n_iter):
    """
    Gauss-Newton on the attributable of every node, rho and
    rho_dot held fixed, all nodes at once.

    J^T J mixes angles and angular rates and its entries span
    nine orders of magnitude, so it is scaled by its diagonal
    d before solving: M = J^T J / (d d^T). A step that does not
    lower Q is halved, up to MAX_HALVE times, node by node.

    A      : array (K, 4), starting attributables
    n_iter : int, Gauss-Newton iterations
    (other arguments as in residuals)

    Returns A, Q: arrays (K, 4) and (K,), fitted attributables
    and their cost Q = sum of squared residuals.
    """
    args = (rho, rho_dot, R, R_dot, t0, mjd, ra, dec, mu)
    K    = len(A)
    A    = A.copy()

    for _ in range(n_iter):
        res = residuals(A, *args)
        Q   = np.sum(res**2, axis=1)

        # Jacobian by central differences, (K, 2N, 4)
        J = np.zeros(res.shape + (4,))
        for j in range(4):
            e = np.zeros(4)
            e[j] = FD_STEPS[j]
            J[:, :, j] = (residuals(A + e, *args)
                          - residuals(A - e, *args)) / (2 * FD_STEPS[j])

        JTJ = np.einsum("kni,knj->kij", J, J)
        g   = np.einsum("kni,kn->ki", J, res)

        # scaled normal equations
        d    = np.sqrt(np.einsum("kii->ki", JTJ)) + 1e-300
        M    = JTJ / (d[:, :, None] * d[:, None, :]) + 1e-12 * np.eye(4)
        step = np.linalg.solve(M, (g / d)[..., None])[..., 0] / d
        step = np.clip(step, -MAX_STEP, MAX_STEP)

        # accept the step where Q falls, else halve it
        accepted = np.zeros(K, dtype=bool)
        for _ in range(MAX_HALVE):
            A_try     = A - step
            Q_try     = np.sum(residuals(A_try, *args)**2, axis=1)
            better    = (Q_try < Q) & ~accepted
            A[better] = A_try[better]
            accepted |= better
            if np.all(accepted):
                break
            step[accepted] = 0
            step = step / 2

    Q = np.sum(residuals(A, *args)**2, axis=1)
    return A, Q


# --- Weights ---


def weights(rho, Q, X, mu):
    """
    Normalised posterior weights of the grid nodes.

    The prior is uniform in rho and rho_dot, cut at v_inf =
    V_INF_MAX; the grid is uniform in log rho, so each node
    stands for a cell of size d rho = rho d(log rho), and the
    weight carries a factor rho.

    rho : array (K,), distances (km)
    Q   : array (K,), costs
    X   : array (K, 6), states (km, km/s)
    mu  : float, gravitational parameter (km^3/s^2)

    Returns w: array (K,), sum 1.
    """
    E     = (0.5 * np.sum(X[:, 3:]**2, axis=1)
             - mu / np.linalg.norm(X[:, :3], axis=1))
    v_inf = np.sqrt(np.maximum(2 * E, 0))

    # ruled-out nodes get log w = -inf, so exactly zero weight
    allowed = v_inf < V_INF_MAX
    log_w   = np.full(len(rho), -np.inf)
    log_w[allowed] = -0.5 * Q[allowed] + np.log(rho[allowed])

    w = np.exp(log_w - log_w.max())
    return w / w.sum()


# --- Ranging ---


def starting_attributable(mjd, ra, dec, t0):
    """
    Attributable at t0 from a polynomial fit of the angles in
    time: degree 2 if there are at least 4 observations, else
    degree 1.

    Returns A0: array (4,), (ra, dec, ra_dot, dec_dot) in rad
    and rad/s.
    """
    t     = mjd - t0
    deg   = min(2, len(mjd) - 2)
    p_ra  = np.polyfit(t, np.unwrap(ra), deg)
    p_dec = np.polyfit(t, dec, deg)

    return np.array([np.polyval(p_ra, 0),
                     np.polyval(p_dec, 0),
                     np.polyval(np.polyder(p_ra), 0) / DAY,
                     np.polyval(np.polyder(p_dec), 0) / DAY])


def grid_nodes(log_rho, rho_dot):
    """
    All (rho, rho_dot) pairs of a grid, rho-major.

    Returns rho, rho_dot: arrays (len(log_rho) * len(rho_dot),).
    """
    L, V = np.meshgrid(log_rho, rho_dot, indexing="ij")
    return np.exp(L.ravel()), V.ravel()


def ranging(mjd, ra, dec, mu):
    """
    Systematic ranging of one short arc.

    1. Coarse grid over log rho in [RHO_MIN, RHO_MAX] and
       rho_dot in [-RHOD_MAX, RHOD_MAX]; at each node the
       attributable is fitted from the polynomial guess.
    2. While fewer than N_EFF_MIN nodes count (n_eff =
       1 / sum w^2), a finer N_FINE x N_FINE grid is laid over
       the box holding KEEP_MASS of the weight, one old cell
       wider on each side, and fitted starting from the
       attributable of the old node next to each new one.

    mjd     : array (N,), observation times as MJD in TDB
    ra, dec : arrays (N,), observed angles (rad)
    mu      : float, gravitational parameter (km^3/s^2)

    Returns t0, rho, rho_dot, w, X, Q: the epoch (MJD), and
    per node the distance (km), radial velocity (km/s), weight,
    heliocentric state at t0 (km, km/s) and cost.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    t0       = mjd[len(mjd) // 2]
    R, R_dot = (s[0] for s in observer_state(np.array([t0])))
    fixed    = (t0, mjd, ra, dec, mu)

    # 1. coarse grid
    log_rho = np.linspace(np.log(RHO_MIN), np.log(RHO_MAX), N_RHO)
    rd_axis = np.linspace(-RHOD_MAX, RHOD_MAX, N_RHOD)
    rho, rho_dot = grid_nodes(log_rho, rd_axis)

    A0   = starting_attributable(mjd, ra, dec, t0)
    A, Q = fit_attributables(np.tile(A0, (len(rho), 1)), rho, rho_dot,
                             R, R_dot, *fixed, N_ITER)
    X = states(A, rho, rho_dot, R, R_dot)
    w = weights(rho, Q, X, mu)

    # 2. refinement
    for _ in range(MAX_REF):
        if 1 / np.sum(w**2) >= N_EFF_MIN:
            break

        d_log = log_rho[1] - log_rho[0]
        d_rd  = rd_axis[1] - rd_axis[0]

        # nodes holding KEEP_MASS of the weight
        order = np.argsort(w)[::-1]
        n     = np.searchsorted(np.cumsum(w[order]), KEEP_MASS) + 1
        keep  = order[:n]

        new_log = np.linspace(np.log(rho[keep]).min() - d_log,
                              np.log(rho[keep]).max() + d_log, N_FINE)
        new_rd  = np.linspace(rho_dot[keep].min() - d_rd,
                              rho_dot[keep].max() + d_rd, N_FINE)
        new_rho, new_rho_dot = grid_nodes(new_log, new_rd)

        # warm start: attributable of the old node next to each
        i_log = np.clip(np.searchsorted(log_rho, np.log(new_rho)),
                        0, len(log_rho) - 1)
        i_rd  = np.clip(np.searchsorted(rd_axis, new_rho_dot),
                        0, len(rd_axis) - 1)
        A_start = A[i_log * len(rd_axis) + i_rd]

        log_rho, rd_axis = new_log, new_rd
        rho, rho_dot     = new_rho, new_rho_dot

        A, Q = fit_attributables(A_start, rho, rho_dot, R, R_dot,
                                 *fixed, N_ITER_WS)
        X = states(A, rho, rho_dot, R, R_dot)
        w = weights(rho, Q, X, mu)

    return t0, rho, rho_dot, w, X, Q
