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
one used for asteroids, Scout's, does not admit them).

From three nights on the posterior is a ridge far narrower than
any fixed grid, so the nodes follow it: full orbit fits from
every distance find its peaks, and the axis in rho is refined
where the weight is.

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
N_MODE    = 13              # distances laid across each peak
N_Z       = 31              # rho_dot nodes at each distance
Z_MAX     = 6.0             # half-width covered, in sigma
Q_DROP    = 60.0            # cost above the best one that is ignored
MAX_CELL  = 1 / 40          # split rho cells with more weight than this
N_SPLIT   = 4               # parts a heavy cell is split into
MAX_REF   = 12              # largest number of refinements
V_INF_MAX = 200.0           # prior: v_inf above this ruled out (km/s)
N_ITER    = 12              # Gauss-Newton iterations, cold start
N_ITER_WS = 6               # same, warm start
N_ITER_6D = 60              # same, full orbit fit
Q_TOL     = 1e-5            # a fit stops when Q falls by less
BAD_RES   = 1e10            # residual of an orbit Kepler cannot solve
MAX_HALVE = 8               # damping increases per iteration
LM_START  = 1e-3            # Levenberg-Marquardt damping, start
LM_UP     = 10.0            # damping factor after a rejected step
LM_DOWN   = 3.0             # damping factor after an accepted step
LIGHT_IT  = 3               # light-time iterations

# attributable: rad, rad, rad/s, rad/s; rho_dot: km/s; log rho
FD_STEPS  = np.array([1e-7, 1e-7, 1e-12, 1e-12, 1e-5, 1e-6])
MAX_STEP  = np.array([1e-2, 1e-2, 1e-6, 1e-6, 50.0, 0.3])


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

    An orbit the Kepler solver cannot propagate gets BAD_RES in
    every entry, so that fits and samplers reject it.

    Returns res: array (K, 2N), dimensionless.
    """
    X = states(A, rho, rho_dot, R, R_dot)
    try:
        ra_calc, dec_calc = predict(X, t0, mjd, mu)
    except RuntimeError:
        # isolate the bad orbits by halving the batch
        K = len(X)
        if K == 1:
            return np.full((1, 2 * len(mjd)), BAD_RES)
        return np.concatenate([
            residuals(A[i], rho[i], rho_dot[i], R, R_dot, t0, mjd, ra,
                      dec, mu)
            for i in (slice(0, K // 2), slice(K // 2, K))])

    # ra difference wrapped to (-pi, pi]
    d_ra  = np.mod(ra_calc - ra + np.pi, 2 * np.pi) - np.pi
    d_dec = dec_calc - dec

    return np.concatenate([d_ra * np.cos(dec), d_dec], axis=1) / SIGMA


def gauss_newton(p, cost_fn, fd_steps, max_step, n_iter):
    """
    Levenberg-Marquardt for many independent least-squares
    problems at once, one parameter vector per row.

    J^T J mixes angles, angular rates and velocities, with
    entries over nine orders of magnitude, so it is scaled by
    its diagonal d: M = J^T J / (d d^T). Along the ridge of a
    short arc it is also nearly singular, and the plain
    Gauss-Newton step is huge in one combination of parameters;
    a cap on the step then either turns it off the descent
    direction (cap per component) or makes it tiny (uniform
    cap), and the fit stalls. So each problem carries a damping
    lambda: the step solves (M + lambda I) step = g, lambda falls
    by LM_DOWN when Q falls and rises by LM_UP otherwise, up to
    MAX_HALVE tries per iteration. max_step stays as a safety
    limit, applied to the whole step. A problem is left alone once
    a step lowers Q by less than Q_TOL, or no step lowers it.

    p        : array (K, n), starting parameters
    cost_fn  : function (p, idx) -> residuals (len(idx), m) of
               the problems idx at parameters p (len(idx), n)
    fd_steps : array (n,), central-difference steps
    max_step : array (n,), largest step per parameter
    n_iter   : int, iterations

    Returns p, Q, JTJ: arrays (K, n), (K,) and (K, n, n), the
    fitted parameters, their cost and the normal matrix there.
    """
    K, n = p.shape
    p    = p.copy()
    lam  = np.full(K, LM_START)
    all_ = np.arange(K)

    def residuals_and_jacobian(p, idx):
        res = cost_fn(p, idx)
        J   = np.zeros(res.shape + (n,))
        for j in range(n):
            e = np.zeros(n)
            e[j] = fd_steps[j]
            J[:, :, j] = ((cost_fn(p + e, idx) - cost_fn(p - e, idx))
                          / (2 * fd_steps[j]))
        return res, J

    live = all_
    for _ in range(n_iter):
        if len(live) == 0:
            break
        res, J = residuals_and_jacobian(p[live], live)
        Q   = np.sum(res**2, axis=1)
        JTJ = np.einsum("kmi,kmj->kij", J, J)
        g   = np.einsum("kmi,km->ki", J, res)

        d = np.sqrt(np.einsum("kii->ki", JTJ)) + 1e-300
        M = JTJ / (d[:, :, None] * d[:, None, :])

        drop = np.zeros(len(live))          # fall of Q, 0 if rejected
        todo = np.arange(len(live))
        for _ in range(MAX_HALVE):
            idx  = live[todo]
            step = np.linalg.solve(
                M[todo] + lam[idx, None, None] * np.eye(n),
                (g[todo] / d[todo])[..., None])[..., 0] / d[todo]

            # safety limit on the whole step, direction kept
            over = np.max(np.abs(step) / max_step, axis=1)
            step = step / np.maximum(over, 1)[:, None]

            p_try = p[idx] - step
            Q_try = np.sum(cost_fn(p_try, idx)**2, axis=1)
            good  = Q_try < Q[todo]

            p[idx[good]]     = p_try[good]
            lam[idx[good]]  /= LM_DOWN
            lam[idx[~good]] *= LM_UP
            drop[todo[good]] = (Q[todo] - Q_try)[good]
            todo = todo[~good]
            if len(todo) == 0:
                break

        live = live[drop > Q_TOL]

    res, J = residuals_and_jacobian(p, all_)
    return p, np.sum(res**2, axis=1), np.einsum("kmi,kmj->kij", J, J)


def covariance(JTJ):
    """
    Inverse of the normal matrices (K, n, n), through the same
    diagonal scaling as gauss_newton.
    """
    d = np.sqrt(np.einsum("kii->ki", JTJ)) + 1e-300
    D = d[:, :, None] * d[:, None, :]
    return np.linalg.inv(JTJ / D + 1e-12 * np.eye(JTJ.shape[1])) / D


def fit_attributables(A, rho, rho_dot, R, R_dot, t0, mjd, ra, dec,
                      mu, n_iter):
    """
    Fit of the attributable of every node, rho and rho_dot held
    fixed, all nodes at once (gauss_newton).

    A      : array (K, 4), starting attributables
    n_iter : int, Gauss-Newton iterations
    (other arguments as in residuals)

    Returns A, Q: arrays (K, 4) and (K,), fitted attributables
    and their cost Q = sum of squared residuals.
    """
    def cost(A, i):
        return residuals(A, rho[i], rho_dot[i], R, R_dot, t0, mjd, ra,
                         dec, mu)

    A, Q, _ = gauss_newton(A, cost, FD_STEPS[:4], MAX_STEP[:4], n_iter)
    return A, Q


def fit_ridge(A, rho_dot, rho, R, R_dot, t0, mjd, ra, dec, mu, n_iter):
    """
    Fit of the attributable and rho_dot together at each fixed
    rho: the point of the ridge of the posterior at that
    distance.

    On three nights the posterior in (rho, rho_dot) is a ridge
    so thin and diagonal that a grid with a fixed rho_dot step
    misses it: at a given rho only a narrow band of rho_dot
    fits. Fitting rho_dot finds the band at every rho.

    A       : array (K, 4), starting attributables
    rho_dot : array (K,), starting radial velocities (km/s)
    rho     : array (K,), fixed distances (km)
    (other arguments as in residuals)

    Returns A, rho_dot, Q, sigma, slope: the fitted attributables
    (K, 4) and radial velocities (K,), the cost (K,), the width
    of rho_dot across the ridge, sigma = sqrt(P_55) with
    P = (J^T J)^-1 (K,), and how A moves with rho_dot across
    the ridge, slope = P_A5 / P_55 (K, 4).
    """
    def cost(p, i):
        return residuals(p[:, :4], rho[i], p[:, 4], R, R_dot, t0, mjd,
                         ra, dec, mu)

    p0 = np.column_stack([A, rho_dot])
    p, Q, JTJ = gauss_newton(p0, cost, FD_STEPS[:5], MAX_STEP[:5],
                             n_iter)
    P = covariance(JTJ)

    sigma = np.sqrt(P[:, 4, 4])
    slope = P[:, :4, 4] / P[:, 4, 4][:, None]

    return p[:, :4], p[:, 4], Q, sigma, slope


def fit_peaks(A, rho_dot, log_rho, R, R_dot, t0, mjd, ra, dec, mu):
    """
    Fit of the whole orbit, (A, rho_dot, log rho), from many
    starting distances: the peaks of the likelihood.

    Two neighbouring distances of the coarse grid can both miss
    a thin peak that lies between them, and a wrong one elsewhere
    then looks better. Letting rho move too removes that: each
    start slides down to the bottom of its own valley.

    A, rho_dot, log_rho : arrays (K, 4), (K,), (K,), starts
    (other arguments as in residuals)

    Returns p, Q, sigma, slope: the distinct peaks inside the
    prior box and within Q_DROP of the best, as arrays (m, 6)
    (A, rho_dot, log rho) and (m,); the width in log rho (m,);
    and how (A, rho_dot) move with log rho (m, 5).
    """
    def cost(p, i):
        # exp limited: far outside the box the value is not used
        rho = np.exp(np.clip(p[:, 5], -50, 50))
        return residuals(p[:, :4], rho, p[:, 4], R, R_dot, t0, mjd,
                         ra, dec, mu)

    p0 = np.column_stack([A, rho_dot, log_rho])
    p, Q, JTJ = gauss_newton(p0, cost, FD_STEPS, MAX_STEP, N_ITER_6D)
    P     = covariance(JTJ)
    sigma = np.sqrt(P[:, 5, 5])
    slope = P[:, :5, 5] / P[:, 5, 5][:, None]

    X      = states(p[:, :4], np.exp(np.clip(p[:, 5], -50, 50)),
                    p[:, 4], R, R_dot)
    inside = ((p[:, 5] > np.log(RHO_MIN)) & (p[:, 5] < np.log(RHO_MAX))
              & (np.abs(p[:, 4]) < RHOD_MAX)
              & (v_infinity(X, mu) < V_INF_MAX))

    # best first; drop those within one sigma of a better one
    peaks = []
    for i in np.argsort(Q):
        if (inside[i] and (not peaks or Q[i] < Q[peaks[0]] + Q_DROP)
                and all(abs(p[i, 5] - p[j, 5]) > sigma[j]
                        for j in peaks)):
            peaks.append(i)

    return p[peaks], Q[peaks], sigma[peaks], slope[peaks]


# --- Weights ---


def v_infinity(X, mu):
    """
    Hyperbolic excess speed of states (K, 6), 0 if bound (km/s).
    """
    E = (0.5 * np.sum(X[:, 3:]**2, axis=1)
         - mu / np.linalg.norm(X[:, :3], axis=1))
    return np.sqrt(np.maximum(2 * E, 0))


def weights(rho, Q, X, mu, cell=1.0):
    """
    Normalised posterior weights of the grid nodes.

    The prior is uniform in rho and rho_dot inside [RHO_MIN,
    RHO_MAX], cut at v_inf = V_INF_MAX. Each node stands for a
    cell of area d rho d rho_dot = rho d(log rho) d rho_dot, so
    the weight carries rho and cell = d(log rho) d rho_dot.

    rho  : array (K,), distances (km)
    Q    : array (K,), costs
    X    : array (K, 6), states (km, km/s)
    mu   : float, gravitational parameter (km^3/s^2)
    cell : array (K,) or float, d(log rho) d rho_dot of each cell

    Returns w: array (K,), sum 1.
    """
    v_inf = v_infinity(X, mu)

    # ruled-out nodes get log w = -inf, so exactly zero weight
    cell    = np.broadcast_to(cell, rho.shape)
    allowed = ((v_inf < V_INF_MAX) & np.isfinite(Q)
               & (rho > RHO_MIN) & (rho < RHO_MAX))
    log_w   = np.full(len(rho), -np.inf)
    log_w[allowed] = (-0.5 * Q[allowed] + np.log(rho[allowed])
                      + np.log(cell[allowed]))

    if not np.any(allowed):
        raise RuntimeError("no grid node is allowed by the prior")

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


def rho_dot_interval(A, rho, rho_dot, sigma, R, R_dot, mu):
    """
    Range of rho_dot to cover at each distance: Z_MAX sigma
    around the ridge, cut to the prior (|rho_dot| < RHOD_MAX and
    v_inf < V_INF_MAX). The ridge itself may lie outside the
    prior while its flank inside still carries weight.

    Returns lo, hi: arrays (K,); hi <= lo where nothing is left.
    """
    # |v|^2 = |v0 + rho_dot u|^2 < V_INF_MAX^2 + 2 mu / r
    X    = states(A, rho, 0 * rho, R, R_dot)
    u    = unit_vectors(A[:, 0], A[:, 1])[0]
    b    = np.sum(X[:, 3:] * u, axis=1)
    v2   = V_INF_MAX**2 + 2 * mu / np.linalg.norm(X[:, :3], axis=1)
    disc = b**2 - np.sum(X[:, 3:]**2, axis=1) + v2
    half = np.sqrt(np.maximum(disc, 0))

    lo = np.maximum.reduce([rho_dot - Z_MAX * sigma, -b - half,
                            np.full(len(rho), -RHOD_MAX)])
    hi = np.minimum.reduce([rho_dot + Z_MAX * sigma, -b + half,
                            np.full(len(rho), RHOD_MAX)])
    return lo, hi


def cross_ridge(log_rho, r_A, r_rd, r_Q, r_sig, r_slope, q_max, R,
                R_dot, t0, mjd, ra, dec, mu):
    """
    N_Z values of rho_dot across the ridge at each distance, at
    the middle of equal cells, with the attributable fitted at
    each. r_Q is the lowest cost of its row, so rows above q_max
    are skipped (Q = inf).

    log_rho : array (n,); r_A ... r_slope : output of fit_ridge

    Returns rho_dot, h, A, Q: arrays (n, N_Z), (n,), (n, N_Z, 4)
    and (n, N_Z); h is the cell width in rho_dot.
    """
    rho    = np.exp(log_rho)
    lo, hi = rho_dot_interval(r_A, rho, r_rd, r_sig, R, R_dot, mu)

    h  = np.maximum(hi - lo, 0) / N_Z
    rd = lo[:, None] + h[:, None] * (np.arange(N_Z) + 0.5)
    A  = (r_A[:, None]
          + r_slope[:, None] * (rd - r_rd[:, None])[..., None])
    Q  = np.full(rd.shape, np.inf)

    use = np.flatnonzero((h > 0) & (r_Q < q_max))
    if len(use) > 0:
        a, q = fit_attributables(A[use].reshape(-1, 4),
                                 np.repeat(rho[use], N_Z),
                                 rd[use].ravel(), R, R_dot, t0, mjd, ra,
                                 dec, mu, N_ITER_WS)
        A[use] = a.reshape(-1, N_Z, 4)
        Q[use] = q.reshape(-1, N_Z)

    return rd, h, A, Q


def add_rows(log_rho, start, q_max, fixed):
    """
    New distances of the grid: the ridge fitted from start
    (n, 5), (A, rho_dot), then crossed.

    Returns a tuple of columns: log_rho, the output of fit_ridge,
    the output of cross_ridge.
    """
    r = fit_ridge(start[:, :4], start[:, 4], np.exp(log_rho), *fixed,
                  N_ITER_WS)
    return log_rho, *r, *cross_ridge(log_rho, *r, q_max, *fixed)


def ridge_moments(cols, w):
    """
    Centre and spread of the posterior at each distance, from
    the node weights w (n, N_Z); where a row has no weight, the
    fitted ridge, kept inside the prior box.

    Returns the dict described in ranging.
    """
    axis, r_A, r_rd, _, r_sig, r_slope, rd, _, A, _ = cols

    ridge = {"log_rho": axis, "A": r_A.copy(), "slope": r_slope.copy(),
             "rho_dot": np.clip(r_rd, -RHOD_MAX, RHOD_MAX),
             "sigma": np.minimum(r_sig, RHOD_MAX)}

    for i in np.flatnonzero(np.sum(w > 0, axis=1) > 2):
        p    = w[i] / w[i].sum()
        mean = p @ rd[i]
        A_m  = p @ A[i]
        var  = p @ (rd[i] - mean)**2
        if var > 0:
            ridge["rho_dot"][i] = mean
            ridge["A"][i]       = A_m
            ridge["sigma"][i]   = np.sqrt(var)
            ridge["slope"][i]   = (p * (rd[i] - mean)) @ (A[i] - A_m) / var

    return ridge


def ranging(mjd, ra, dec, mu):
    """
    Systematic ranging of one short arc, on a grid that follows
    the ridge of the posterior.

    1. Coarse grid, N_RHO values of log rho in [RHO_MIN,
       RHO_MAX] times N_RHOD of rho_dot in [-RHOD_MAX,
       RHOD_MAX]; the attributable is fitted at each node.
    2. Ridge: at each log rho, rho_dot is fitted together with
       the attributable, starting from the best node of that
       row (fit_ridge).
    3. Peaks: from each of these points the whole orbit is
       fitted, rho included (fit_peaks). N_MODE distances are
       laid across every peak and join the axis.
    4. At each distance, N_Z values of rho_dot cover the ridge
       inside the prior (rho_dot_interval), with the attributable
       fitted at each.
    5. Cells of the log rho axis holding more than MAX_CELL of
       the weight are split in N_SPLIT, until none is left.

    The final axis is uneven; each node is weighted by its cell.

    mjd     : array (N,), observation times as MJD in TDB
    ra, dec : arrays (N,), observed angles (rad)
    mu      : float, gravitational parameter (km^3/s^2)

    Returns t0, rho, rho_dot, w, X, Q, ridge: the epoch (MJD);
    per node the distance (km), radial velocity (km/s), weight,
    heliocentric state at t0 (km, km/s) and cost; and the ridge,
    a dict of arrays over the log rho axis: "log_rho", and at
    each distance the mean "rho_dot" and "A" (n, 4) of the
    posterior, the spread "sigma" of rho_dot and the "slope"
    dA/drho_dot (n, 4).
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    t0       = mjd[len(mjd) // 2]
    R, R_dot = (s[0] for s in observer_state(np.array([t0])))
    fixed    = (R, R_dot, t0, mjd, ra, dec, mu)

    # 1. coarse grid
    axis    = np.linspace(np.log(RHO_MIN), np.log(RHO_MAX), N_RHO)
    rd_axis = np.linspace(-RHOD_MAX, RHOD_MAX, N_RHOD)
    L, V    = np.meshgrid(axis, rd_axis, indexing="ij")
    rho, rho_dot = np.exp(L.ravel()), V.ravel()

    A0   = starting_attributable(mjd, ra, dec, t0)
    A, Q = fit_attributables(np.tile(A0, (len(rho), 1)), rho, rho_dot,
                             *fixed, N_ITER)

    # 2. ridge, from the best allowed node of each row
    allowed = v_infinity(states(A, rho, rho_dot, R, R_dot), mu) < V_INF_MAX
    score   = np.where(allowed, Q, np.inf).reshape(N_RHO, N_RHOD)
    best    = np.arange(N_RHO) * N_RHOD + np.argmin(score, axis=1)
    rows    = fit_ridge(A[best], rho_dot[best], np.exp(axis), *fixed,
                        N_ITER)

    # 3. peaks, and distances across each of them
    peaks, p_Q, p_sig, p_slope = fit_peaks(rows[0], rows[1], axis,
                                           *fixed)
    q_max = min(score.min(), p_Q.min(initial=np.inf)) + Q_DROP
    grid  = [(axis, *rows, *cross_ridge(axis, *rows, q_max, *fixed))]

    for p, sig, slope in zip(peaks, p_sig, p_slope):
        d = sig * np.linspace(-Z_MAX, Z_MAX, N_MODE)
        d = d[(p[5] + d > axis[0]) & (p[5] + d < axis[-1])]
        grid.append(add_rows(p[5] + d, p[:5] + d[:, None] * slope,
                             q_max, fixed))

    # 4-5. weights, and splitting of the heavy cells
    for k in range(MAX_REF + 1):
        # one array per column, all rows in order of distance
        cols  = [np.concatenate(c) for c in zip(*grid)]
        order = np.argsort(cols[0])
        cols  = [c[order] for c in cols]
        grid  = [tuple(cols)]
        axis, r_A, r_rd, _, _, _, rd, h, A, Q = cols

        n       = len(axis)
        gap     = np.diff(axis)
        width   = 0.5 * (np.append(gap, 0) + np.append(0, gap))
        rho     = np.repeat(np.exp(axis), N_Z)
        rho_dot = rd.ravel()
        X = states(A.reshape(-1, 4), rho, rho_dot, R, R_dot)
        w = weights(rho, Q.ravel(), X, mu, np.repeat(width * h, N_Z))

        # weight of the cell between two neighbouring distances
        row   = w.reshape(n, N_Z).sum(axis=1)
        dens  = row / np.maximum(width, 1e-300)
        mass  = 0.5 * (dens[1:] + dens[:-1]) * gap
        heavy = np.flatnonzero(mass > MAX_CELL)
        if len(heavy) == 0 or k == MAX_REF:
            break

        f   = np.arange(1, N_SPLIT) / N_SPLIT
        new = (axis[heavy, None] + gap[heavy, None] * f).ravel()
        old = np.column_stack([r_A, r_rd])
        start = np.column_stack([np.interp(new, axis, old[:, j])
                                 for j in range(5)])
        grid.append(add_rows(new, start, q_max, fixed))

    ridge = ridge_moments(cols, w.reshape(n, N_Z))

    return t0, rho, rho_dot, w, X, Q.ravel(), ridge
