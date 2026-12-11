"""
From a short arc to the numbers a network sees, and from the
orbit to the numbers it learns (N1-N3).

An arc is a set of up to MAX_OBS observations, padded to that
length with a mask. Each method may see only its first n nights
(cut), and the orbit is described at the epoch t0 of the middle
observation of the cut, as ranging and MCMC do.

Inputs. Everything is measured from the middle observation, so
that the same motion seen in another part of the sky or another
month gives the same numbers:

    per observation (OBS_DIM = 8):
        t - t0                       (days / 10)
        x, y                         (10 deg) orthographic
                                     projection of the direction
                                     about the middle observation
                                     (bounded: arcs of ten nights
                                     can sweep tens of degrees)
        dx, dy                       residuals from a straight
                                     line fitted in time to x, y,
                                     asinh of arcsec: the
                                     curvature of the motion, a
                                     few arcsec on two nights,
                                     which is what fixes rho
        (R - R0)                     (0.1 au) the observer's
                                     displacement (parallax)
    per arc (CTX_DIM = 10):
        u0                           line of sight at t0
        R0, R0_dot                   observer at t0 (au, 30 km/s)
        number of observations / MAX_OBS
    with curvature=True (N1b), per arc CURV_DIM = 4 more:
        c_x, c_y                     t^2 coefficients of a
                                     weighted parabola fitted in
                                     time to x, y (asinh of
                                     arcsec per (10 days)^2)
        sigma_cx, sigma_cy           their standard errors under
                                     the astrometric noise
                                     (log10 of the same unit,
                                     clipped to [-3, 6])
    with laplace=True (N2b), per arc LAP_DIM = 4 more:
        asinh(g), ok                 g = |R0| / rho_L, Laplace's
                                     closed-form distance from the
                                     motion at t0 (see laplace),
                                     and 1 where it exists, else
                                     0 and 0
        b_x, b_y                     angular rates of the same fit
                                     (asinh of deg/day / 0.5)
    The curvature is what fixes rho on arcs of three nights or
    more, but it is about one part in 10^4 of the arc: a mean of
    per-observation features recovers it poorly (N1 came out 6 to
    26 times wider than the exact posterior), so N1b is given the
    least-squares fit, and its error so that it knows how far to
    trust it (on two nights it is barely constrained).
    Even so the networks learn rho from it only to about 20 % in
    a short run: turning curvature into distance to 0.1 % is a
    precise regression across the observer's geometry. N2b is
    given the answer of Laplace's method instead, one number that
    already holds that physics, and models only its correction.

Targets. theta = (log(rho / au), asinh(w / 10), xi0, eta0,
asinh(alpha_dot cos delta / 0.5), asinh(delta_dot / 0.5)) at
t0: the geometric orbit seen from Rubin; w = rho_dot / rho in
(km/s) / au, as in C3b; its direction as a gnomonic offset
(arcsec) from the middle observation, about 20 arcsec of light
time at most; its angular rates in deg/day. w and the rates have
heavy tails (w from -700 to +600 for close objects, against a
spread of 20), which asinh folds in while staying linear near
zero. The model standardizes theta once more.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.simulate.discovery import START


AU      = 1.495978707e8     # km
DAY     = 86400.0           # s
DEG     = np.pi / 180
ARCSEC  = DEG / 3600
MAX_OBS = 20                # 10 nights, a pair each
OBS_DIM = 8
CTX_DIM = 10
CURV_DIM = 4                # extra per-arc inputs of N1b
SIGMA   = 0.1 * ARCSEC      # astrometric noise per coordinate
LAP_DIM = 4                 # extra per-arc inputs of N2b
LAPLACE_DEGREE = 5          # highest degree of the fits in laplace()
G_MIN   = 1e-3              # g = R / rho below this: no usable distance
REF_SCALE = 0.01            # N2b target: asinh((ln rho - ln rho_L) / this)
MU_AU   = 2.9591220828e-4   # Sun, au^3 / day^2


# --- Arcs as padded arrays ---


def pad_arcs(obj, n_arcs, *cols):
    """
    Arrays in a row (one entry per observation, obj the arc of
    each, sorted by arc and time) to padded arrays (n_arcs,
    MAX_OBS), with a mask (True where there is an observation).
    """
    count = np.bincount(obj, minlength=n_arcs)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    pos   = np.arange(len(obj)) - start[obj]
    mask  = np.zeros((n_arcs, MAX_OBS), dtype=bool)
    mask[obj, pos] = True
    out = []
    for c in cols:
        a = np.zeros((n_arcs, MAX_OBS), dtype=c.dtype)
        a[obj, pos] = c
        out.append(a)
    return mask, out


def night_rank(mjd, mask):
    """
    Observing night of each observation, counted from 0 within
    its arc (as discovery.first_nights counts them).
    """
    night = np.floor(mjd - START + 0.5)
    new   = np.zeros_like(mask)
    new[:, 1:] = (night[:, 1:] != night[:, :-1]) & mask[:, 1:]
    return np.cumsum(new, axis=1)


def cut(rank, mask, n):
    """
    The first n nights of each arc (all of it if it has fewer),
    and the index of its middle observation, the epoch t0.
    n is one number, or one per arc.
    """
    n     = np.broadcast_to(n, (len(mask),))
    keep  = mask & (rank < n[:, None])
    count = keep.sum(axis=1)
    return keep, count // 2


# --- Geometry ---


def tangent_basis(u):
    """
    East and north unit vectors at directions u (..., 3).
    """
    east  = np.stack([-u[..., 1], u[..., 0], np.zeros(u.shape[:-1])],
                     axis=-1)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    north = np.cross(u, east)
    return east, north


def unit(ra, dec):
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra),
                     np.sin(dec)], axis=-1)


def gnomonic(s, u0, east, north):
    """
    Gnomonic coordinates (rad) of directions s about u0.
    """
    w = np.sum(s * u0, axis=-1)
    return (np.sum(s * east, axis=-1) / w,
            np.sum(s * north, axis=-1) / w)


# --- Inputs ---


def curvature(dt, px, py, w):
    """
    Weighted least-squares parabola a + b t + c t^2 fitted to px
    and py (rad) against dt (10 days), over the points with w = 1.

    Returns (K, CURV_DIM): asinh(c_x), asinh(c_y) in arcsec per
    (10 days)^2, and log10 of their standard errors under noise
    SIGMA, clipped to [-3, 6].
    """
    tm = (w * dt).sum(axis=1, keepdims=True) / w.sum(axis=1, keepdims=True)
    t  = dt - tm
    A  = np.stack([np.ones_like(t), t, t**2], axis=-1) * w[..., None]
    N  = np.einsum("kij,kil->kjl", A, A)
    # a tiny ridge keeps two-night arcs (two clusters of times)
    # invertible; their curvature error then comes out huge
    Ninv = np.linalg.inv(N + 1e-12 * np.eye(3))
    c = [np.einsum("kjl,kl->kj", Ninv, np.einsum("kij,ki->kj", A, p))[:, 2]
         for p in (px, py)]
    sig = SIGMA * np.sqrt(Ninv[:, 2, 2])
    lsig = np.clip(np.log10(sig / ARCSEC), -3, 6)
    return np.column_stack([np.arcsinh(c[0] / ARCSEC),
                            np.arcsinh(c[1] / ARCSEC), lsig, lsig])


def nights(mjd, w):
    """
    Number of distinct nights among the points with w = 1 (K,):
    one more than the gaps over 0.3 days between sorted times.
    """
    t = np.sort(np.where(w > 0, mjd, np.inf), axis=1)
    with np.errstate(invalid="ignore"):
        gap = np.diff(t, axis=1) > 0.3
    return 1 + (gap & np.isfinite(t[:, 1:])).sum(axis=1)


def laplace(dt, px, py, rel, w, R0, east, north, n_nights,
            max_degree=LAPLACE_DEGREE, iters=3):
    """
    Closed-form distance of Laplace's method, from the motion on
    the sky at t0 (dt = 0).

    With r = R + rho u, the observer R and the line of sight u,
    the dot product of r'' = -mu r / r^3 with u x u' removes
    rho' and rho'' and leaves

        rho (u x u') . u'' = -(u x u') . R'' - mu (u x u') . R / r^3,

    where u' and u'' are the velocity and twice the t^2
    coefficient of a polynomial fitted in time to px, py, and R''
    the same coefficient of the same polynomial fitted to the
    observer's track: Rubin's acceleration (the Sun and the
    Earth's rotation) sampled as the arc is. r = |R0 + rho u|
    needs rho, so it is iterated a few times from r = infinity.
    The degree is the number of nights less three, at least 2 and
    at most max_degree: a parabola misses the change of the
    curvature on long arcs, a high degree amplifies the noise. On
    3000 training arcs the median error of ln rho is 0.2 % on
    three nights (degree 2), 0.15 % on five (2), 0.09 % on seven
    (4) and 0.05 % on ten (5); the degree of one less than the
    nights gave 0.26 %, 0.28 % and 0.08 % on five, seven and ten.

    dt  : (K, N) time from t0 (10 days); px, py (rad) projections
    rel : (K, N, 3) observer position from R0 (au)
    w   : (K, N) 1 where kept; R0 (K, 3) au; east, north (K, 3)

    Returns g = |R0| / rho (K,), nan where the motion has no
    usable curvature, and the rates b_x, b_y (rad per 10 days).
    """
    deg = np.clip(n_nights - 3, 2, max_degree)
    pw  = np.arange(max_degree + 1)
    A   = dt[..., None] ** pw * (pw <= deg[:, None, None]) * w[..., None]
    N   = np.einsum("kij,kil->kjl", A, A)
    # the unused powers are zero columns: a unit diagonal keeps N
    # invertible and their coefficients at zero
    N  += np.where(pw <= deg[:, None], 1e-12, 1.0)[:, :, None] * np.eye(len(pw))
    Ninv = np.linalg.inv(N)

    def fit(y):
        return np.einsum("kjl,kl->kj", Ninv, np.einsum("kij,ki->kj", A, y))

    cx, cy = fit(px), fit(py)
    Rdd = 2 * np.stack([fit(rel[..., i])[:, 2] for i in range(3)], axis=1)
    bx, by, ax, ay = cx[:, 1], cy[:, 1], 2 * cx[:, 2], 2 * cy[:, 2]

    def cross(v):       # (u x u') . v, with u x u' = b_x north - b_y east
        return bx * np.sum(v * north, axis=1) - by * np.sum(v * east, axis=1)

    mu  = MU_AU * 100           # au^3 / (10 days)^2
    num = -cross(Rdd)
    sun = cross(R0)
    den = bx * ay - by * ax
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = num / den
        u0 = np.cross(east, north)
        for _ in range(iters):
            r = np.linalg.norm(R0 + np.clip(rho, 1e-3, None)[:, None] * u0,
                               axis=1)
            rho = (num - mu * sun / np.maximum(r, 0.05)**3) / den
        g = np.linalg.norm(R0, axis=1) / rho
    g = np.where(np.isfinite(g) & (g > G_MIN), g, np.nan)
    return g, bx, by


def lap_inputs(g, bx, by):
    """
    Per-arc inputs (K, LAP_DIM) of N2b: asinh(g), a flag for a
    usable g (else 0 and 0), and the rates as asinh of deg/day / 0.5.
    """
    ok = np.isfinite(g)
    rate = 1 / (10 * DEG)       # rad / 10 days -> deg / day
    return np.column_stack([np.where(ok, np.arcsinh(np.nan_to_num(g)), 0.0),
                            ok.astype(float),
                            np.arcsinh(bx * rate / 0.5),
                            np.arcsinh(by * rate / 0.5)])


def ref_log_rho(ctx):
    """
    ln(rho_L / au) of Laplace's distance, from the per-arc inputs
    of N2b (numpy or torch, (..., CTX_DIM + CURV_DIM + LAP_DIM)),
    and the flag where it exists: rho_L = |R0| / g.
    """
    lib = torch_or_numpy(ctx)
    i = CTX_DIM + CURV_DIM
    ok = ctx[..., i + 1] > 0.5
    R = lib.sqrt((ctx[..., 3:6] ** 2).sum(-1))
    g = lib.sinh(ctx[..., i])
    ref = lib.log(R) - lib.log(lib.where(ok, g, 1.0 + 0 * g))
    return lib.where(ok, ref, 0 * ref), ok


def torch_or_numpy(a):
    if type(a).__module__.startswith("torch"):
        import torch
        return torch
    return np


def inputs(mjd, ra, dec, obs_r, obs_v, keep, mid, curvature_fit=False,
           laplace_fit=False):
    """
    Network inputs of K arcs cut by keep, with t0 at index mid.

    mjd, ra, dec : arrays (K, MAX_OBS), times (MJD) and angles
    obs_r, obs_v : arrays (K, MAX_OBS, 3), observer (km, km/s)
    keep         : boolean (K, MAX_OBS), observations seen
    mid          : int array (K,), index of the middle one

    Returns x, ctx, t0, u0: per-observation inputs (K, MAX_OBS,
    OBS_DIM), zero where not kept; per-arc inputs (K, CTX_DIM,
    + CURV_DIM with curvature_fit, + LAP_DIM with laplace_fit);
    and the epoch (K,) and line of sight (K, 3) they refer to.
    """
    k   = np.arange(len(mid))
    t0  = mjd[k, mid]
    u0  = unit(ra[k, mid], dec[k, mid])
    R0  = obs_r[k, mid]
    Rd0 = obs_v[k, mid]
    east, north = tangent_basis(u0)

    s  = unit(ra, dec)
    px = np.sum(s * east[:, None], axis=-1)
    py = np.sum(s * north[:, None], axis=-1)
    dt = (mjd - t0[:, None]) / 10

    # straight line in time fitted to px, py over the kept points
    w   = keep.astype(float)
    n   = w.sum(axis=1, keepdims=True)
    tm  = (w * dt).sum(axis=1, keepdims=True) / n
    var = (w * (dt - tm)**2).sum(axis=1, keepdims=True)
    res = []
    for p in (px, py):
        pm    = (w * p).sum(axis=1, keepdims=True) / n
        slope = (w * (dt - tm) * (p - pm)).sum(axis=1, keepdims=True) / var
        res.append(np.arcsinh((p - pm - slope * (dt - tm)) / ARCSEC))

    x = np.concatenate([
        dt[..., None],
        (px / (10 * DEG))[..., None], (py / (10 * DEG))[..., None],
        res[0][..., None], res[1][..., None],
        (obs_r - R0[:, None]) / (0.1 * AU)], axis=-1)
    x = np.where(keep[..., None], x, 0.0)

    ctx = np.concatenate([u0, R0 / AU, Rd0 / 30.0,
                          (keep.sum(axis=1) / MAX_OBS)[:, None]], axis=1)
    if curvature_fit:
        ctx = np.concatenate([ctx, curvature(dt, px, py, w)], axis=1)
    if laplace_fit:
        rel = np.where(keep[..., None], obs_r - R0[:, None], 0.0) / AU
        g, bx, by = laplace(dt, px, py, rel, w, R0 / AU, east, north,
                            nights(mjd, w))
        ctx = np.concatenate([ctx, lap_inputs(g, bx, by)], axis=1)
    return x, ctx, t0, u0


# --- Targets ---


def targets(X, R0, Rd0, u0):
    """
    theta (K, 6) of heliocentric states X (K, 6) at t0, seen
    from the observer (R0, Rd0), about the line of sight u0.
    """
    rel   = X[:, :3] - R0
    v_rel = X[:, 3:] - Rd0
    rho   = np.linalg.norm(rel, axis=1)
    s     = rel / rho[:, None]
    rho_dot = np.sum(s * v_rel, axis=1)

    east, north = tangent_basis(u0)
    xi, eta = gnomonic(s, u0, east, north)

    # angular velocity of the direction, on the sky at s
    s_dot = (v_rel - rho_dot[:, None] * s) / rho[:, None]
    e_s, n_s = tangent_basis(s)
    rate = DAY / DEG

    return np.column_stack([
        np.log(rho / AU),
        np.arcsinh(rho_dot / (rho / AU) / 10),
        xi / ARCSEC, eta / ARCSEC,
        np.arcsinh(np.sum(s_dot * e_s, axis=1) * rate / 0.5),
        np.arcsinh(np.sum(s_dot * n_s, axis=1) * rate / 0.5)])


def states(theta, R0, Rd0, u0):
    """
    Inverse of targets: heliocentric states (K, 6) from theta.
    """
    rho     = AU * np.exp(theta[:, 0])
    rho_dot = 10 * np.sinh(theta[:, 1]) * rho / AU

    east, north = tangent_basis(u0)
    xi, eta = theta[:, 2] * ARCSEC, theta[:, 3] * ARCSEC
    s = u0 + xi[:, None] * east + eta[:, None] * north
    s = s / np.linalg.norm(s, axis=1)[:, None]

    e_s, n_s = tangent_basis(s)
    rate  = DEG / DAY
    s_dot = 0.5 * (np.sinh(theta[:, 4, None]) * e_s
                   + np.sinh(theta[:, 5, None]) * n_s) * rate

    r = R0 + rho[:, None] * s
    v = Rd0 + rho_dot[:, None] * s + rho[:, None] * s_dot
    return np.concatenate([r, v], axis=1)


def true_states(r_p, v_p, t_p, t0, mu):
    """
    Heliocentric states (K, 6) at t0 of objects given at
    perihelion.
    """
    r, v = propagate(r_p, v_p, (t0 - t_p) * DAY, mu)
    return np.concatenate([r, v], axis=1)
