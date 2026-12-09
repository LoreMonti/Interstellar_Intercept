"""
Brightness and visibility of an object seen from Rubin.

An object is kept only if it is bright enough (V below the
single-visit limit), high enough above the horizon, and the
Sun is below the horizon by more than nautical twilight.
Brightness uses the H, G magnitude system of the Minor Planet
Center (Bowell et al., in Asteroids II, 1989).
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.observers.ground import observer_state, zenith
from isointercept.simulate.astrometry import observe


V_LIMIT     = 24.5               # Rubin single-visit limit (V)
ALT_MIN     = np.radians(30)     # object altitude: airmass < 2
SUN_ALT_MAX = np.radians(-12)    # Sun altitude: nautical twilight
G_SLOPE     = 0.15               # slope parameter, MPC default
AU          = 1.495978707e8      # km

# cadence: one night every NIGHT_GAP days, two visits 30 min
# apart (an LSST tracklet), within 4 h of local midnight
NIGHT_GAP = 3                           # days
MIDNIGHT  = 4.72 / 24                   # Rubin local midnight, UTC days
SIGMA     = 0.1 * np.pi / (180 * 3600)  # astrometric noise, 0.1 arcsec

# H, G phase function, Bowell et al. 1989
A1, B1 = 3.33, 0.63
A2, B2 = 1.87, 1.22


# --- Brightness ---


def apparent_magnitude(H, obj_r, obs_r):
    """
    Apparent V magnitude of an object lit by the Sun:
        V = H + 5 log10(r Delta) - 2.5 log10(phase term),
    with r, Delta in au and the phase angle phi between the
    directions object -> Sun and object -> observer.

    H     : float, absolute magnitude
    obj_r : array (N, 3), heliocentric object positions (km)
    obs_r : array (N, 3), heliocentric observer positions (km)

    Returns V: array (N,).
    """
    to_sun = -obj_r
    to_obs = obs_r - obj_r
    r      = np.linalg.norm(to_sun, axis=1)
    delta  = np.linalg.norm(to_obs, axis=1)

    cos_phi = np.sum(to_sun * to_obs, axis=1) / (r * delta)
    phi     = np.arccos(np.clip(cos_phi, -1, 1))

    phi1  = np.exp(-A1 * np.tan(phi / 2)**B1)
    phi2  = np.exp(-A2 * np.tan(phi / 2)**B2)
    phase = (1 - G_SLOPE) * phi1 + G_SLOPE * phi2

    # near phi = 180 deg (the object between Sun and observer)
    # the phase term underflows to 0 and V to +inf: correctly
    # invisible, so the warning is silenced
    with np.errstate(divide="ignore"):
        return (H + 5 * np.log10(r / AU * delta / AU)
                - 2.5 * np.log10(phase))


# --- Visibility ---


def is_visible(mjd, obj_r, obs_r, H):
    """
    Whether Rubin can see the object at each time: bright
    enough, high enough, and at night. Light time is ignored
    here: it moves the object by arcseconds, far below what
    these cuts can notice.

    mjd   : array (N,), times as MJD in TDB
    obj_r : array (N, 3), heliocentric object positions (km)
    obs_r : array (N, 3), heliocentric observer positions (km)
    H     : float, absolute magnitude

    Returns visible: boolean array (N,).
    """
    up = zenith(mjd)

    # object altitude: sin(alt) = rho_hat . up
    rho     = obj_r - obs_r
    rho_hat = rho / np.linalg.norm(rho, axis=1)[:, None]
    alt     = np.arcsin(np.sum(rho_hat * up, axis=1))

    # Sun altitude: the Sun is at -obs_r from the observer
    sun_hat = -obs_r / np.linalg.norm(obs_r, axis=1)[:, None]
    sun_alt = np.arcsin(np.sum(sun_hat * up, axis=1))

    V = apparent_magnitude(H, obj_r, obs_r)

    return (V < V_LIMIT) & (alt > ALT_MIN) & (sun_alt < SUN_ALT_MAX)


# --- Simulated observations ---


def simulate_arc(rng, r0, v0, t0, H, first_night, n_nights, mu):
    """
    Rubin observations of one object: one night every
    NIGHT_GAP days, and in each night the first two visible
    slots 30 min apart. Nights without such a pair give no
    data. Angles include light time and Gaussian noise of
    SIGMA on the sky (divided by cos dec for ra).

    rng         : np.random.Generator
    r0          : array (3,), heliocentric position at t0 (km)
    v0          : array (3,), heliocentric velocity at t0 (km/s)
    t0          : float, epoch of r0, v0 as MJD in TDB
    H           : float, absolute magnitude
    first_night : int, MJD of the first night
    n_nights    : int, number of nights tried
    mu          : float, gravitational parameter (km^3/s^2)

    Returns mjd, ra, dec: arrays (N,), times as MJD in TDB and
    noisy angles in radians.
    """
    # 17 slots per night, every 30 min from -4 h to +4 h
    nights  = first_night + NIGHT_GAP * np.arange(n_nights)
    offsets = np.arange(-8, 9) * 0.5 / 24
    slots   = nights[:, None] + MIDNIGHT + offsets[None, :]
    flat    = slots.ravel()

    # visibility at every slot (no light time needed here)
    dt       = (flat - t0) * 86400
    obj_r, _ = propagate(np.tile(r0, (len(flat), 1)),
                         np.tile(v0, (len(flat), 1)), dt, mu)
    obs_r, _ = observer_state(flat)
    vis      = is_visible(flat, obj_r, obs_r, H)
    vis      = vis.reshape(n_nights, len(offsets))

    # first pair of consecutive visible slots in each night
    pair     = vis[:, :-1] & vis[:, 1:]
    has_pair = pair.any(axis=1)
    k        = pair.argmax(axis=1)

    rows   = np.nonzero(has_pair)[0]
    first  = slots[rows, k[rows]]
    second = slots[rows, k[rows] + 1]
    mjd    = np.sort(np.concatenate([first, second]))

    # true angles, with light time
    ra, dec = observe(r0, v0, t0, mjd, mu)

    # noise of SIGMA on the sky
    dec_obs = dec + SIGMA * rng.normal(size=len(mjd))
    ra_obs  = ra + SIGMA / np.cos(dec) * rng.normal(size=len(mjd))
    ra_obs  = np.mod(ra_obs, 2 * np.pi)

    return mjd, ra_obs, dec_obs
