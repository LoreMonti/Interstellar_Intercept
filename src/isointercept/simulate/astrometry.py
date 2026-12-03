"""
Astrometric observations of one object from the Rubin site.

The light reaching the telescope at time t left the object at
t - tau, with tau = |rho| / c: the object is seen where it was,
not where it is. tau is found by iteration; each pass shrinks
its error by v/c ~ 1e-4, so three passes are enough.

Positions are astrometric, as published by the Minor Planet
Center: they are measured against nearby stars, which share
the annual aberration, so no aberration correction is applied.
Light deflection by the Sun (~0.004 arcsec at 90 deg) is
ignored.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.observers.ground import observer_state


C_LIGHT = 299792.458    # km/s
DAY     = 86400.0       # s


# --- Astrometry ---


def observe(r0, v0, t0, mjd, mu):
    """
    Right ascension and declination of one object, seen from
    Rubin, corrected for light time.

    r0  : array (3,), heliocentric position at t0 (km)
    v0  : array (3,), heliocentric velocity at t0 (km/s)
    t0  : float, epoch of r0, v0 as MJD in TDB
    mjd : array (N,), observation times as MJD in TDB
    mu  : float, gravitational parameter of the Sun (km^3/s^2)

    Returns ra, dec: arrays (N,), in radians, ra in [0, 2 pi).
    """
    r0  = np.asarray(r0,  dtype=np.float64)
    v0  = np.asarray(v0,  dtype=np.float64)
    mjd = np.asarray(mjd, dtype=np.float64)
    n   = len(mjd)

    obs_r, _ = observer_state(mjd)

    # the same object at every time: propagate wants (N, 3)
    obj_r0 = np.tile(r0, (n, 1))
    obj_v0 = np.tile(v0, (n, 1))
    dt     = (mjd - t0) * DAY

    # light time: tau appears on both sides, so iterate
    tau = np.zeros(n)
    for _ in range(3):
        obj_r, _ = propagate(obj_r0, obj_v0, dt - tau, mu)
        rho      = obj_r - obs_r
        tau      = np.linalg.norm(rho, axis=1) / C_LIGHT

    dist = np.linalg.norm(rho, axis=1)
    ra   = np.mod(np.arctan2(rho[:, 1], rho[:, 0]), 2 * np.pi)
    dec  = np.arcsin(rho[:, 2] / dist)

    return ra, dec
