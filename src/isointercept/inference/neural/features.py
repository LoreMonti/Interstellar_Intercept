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
    The curvature is what fixes rho on arcs of three nights or
    more, but it is about one part in 10^4 of the arc: a mean of
    per-observation features recovers it poorly (N1 came out 6 to
    26 times wider than the exact posterior), so N1b is given the
    least-squares fit, and its error so that it knows how far to
    trust it (on two nights it is barely constrained).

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


def inputs(mjd, ra, dec, obs_r, obs_v, keep, mid, curvature_fit=False):
    """
    Network inputs of K arcs cut by keep, with t0 at index mid.

    mjd, ra, dec : arrays (K, MAX_OBS), times (MJD) and angles
    obs_r, obs_v : arrays (K, MAX_OBS, 3), observer (km, km/s)
    keep         : boolean (K, MAX_OBS), observations seen
    mid          : int array (K,), index of the middle one

    Returns x, ctx, t0, u0: per-observation inputs (K, MAX_OBS,
    OBS_DIM), zero where not kept; per-arc inputs (K, CTX_DIM,
    or CTX_DIM + CURV_DIM with curvature_fit);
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
