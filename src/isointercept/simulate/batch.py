"""
Many simulated discoveries at once: the training data of the
neural methods.

The same simulation as simulate.discovery (prior, LSST-like
cadence, visibility, discovery rule, light time, noise), batched
over objects. One discovery there takes about 0.3 s, almost all
of it spent asking astropy where Rubin is at each of the 2074
time slots of the year. The slots are the same for every object,
so the Survey class computes the observer, the zenith and the Sun
once; an object then costs only its own propagation, about
2 ms. A million training arcs need about three million draws
(two in three objects never become bright enough), a few hours
on one core instead of ten days.

The output has the format of the benchmark (studies/2_inference/
make_benchmark.py): truth per object, observations in a row with
the index of their object.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.observers.ground import observer_state, zenith
from isointercept.population.prior import perihelion_state, sample_v_inf
from isointercept.simulate.astrometry import C_LIGHT
from isointercept.simulate.cadence import (
    ALT_MIN,
    MIDNIGHT,
    NIGHT_GAP,
    SIGMA,
    SUN_ALT_MAX,
    V_LIMIT,
    apparent_magnitude,
)
from isointercept.simulate.discovery import (
    H_MAX,
    H_MIN,
    N_KEEP,
    N_NIGHTS,
    START,
    TP_MARGIN,
    linked_nights,
)


DAY    = 86400.0    # s
N_SLOT = 17         # slots per night, every 30 min from -4 h to +4 h


class Survey:
    """
    The fixed time grid of the survey year and everything about
    it that does not depend on the object: slot times (MJD TDB),
    observer positions (km), zenith directions, and whether the
    Sun is low enough. Built once (about one second). The
    observer velocities (km/s) are kept for the neural methods,
    which describe an orbit as seen from Rubin.
    """

    def __init__(self):
        nights  = START + NIGHT_GAP * np.arange(N_NIGHTS)
        offsets = np.arange(-8, 9) * 0.5 / 24
        self.slots = (nights[:, None] + MIDNIGHT + offsets).ravel()

        self.obs_r, self.obs_v = observer_state(self.slots)
        self.up       = zenith(self.slots)
        sun_hat  = -self.obs_r / np.linalg.norm(self.obs_r, axis=1)[:, None]
        sun_alt  = np.arcsin(np.sum(sun_hat * self.up, axis=1))
        self.dark = sun_alt < SUN_ALT_MAX


def sample_objects(rng, n, mu):
    """
    n objects from the prior, as simulate.discovery.sample_object.

    Returns r_p, v_p (n, 3), t_p, H (n,).
    """
    v_inf    = sample_v_inf(rng, n)
    r_p, v_p = perihelion_state(rng, v_inf, mu)
    t_p = START + rng.uniform(-TP_MARGIN, 365 + TP_MARGIN, n)
    H   = rng.uniform(H_MIN, H_MAX, n)
    return r_p, v_p, t_p, H


def visible(survey, r_p, v_p, t_p, H, mu):
    """
    Visibility of B objects at every slot, as cadence.is_visible.

    Returns vis: boolean array (B, N_NIGHTS, N_SLOT).
    """
    B, S = len(H), len(survey.slots)
    dt   = ((survey.slots[None, :] - t_p[:, None]) * DAY).ravel()
    obj_r, _ = propagate(np.repeat(r_p, S, axis=0),
                         np.repeat(v_p, S, axis=0), dt, mu)
    obs_r = np.tile(survey.obs_r, (B, 1))
    up    = np.tile(survey.up, (B, 1))

    rho     = obj_r - obs_r
    rho_hat = rho / np.linalg.norm(rho, axis=1)[:, None]
    alt     = np.arcsin(np.sum(rho_hat * up, axis=1))
    V       = apparent_magnitude(np.repeat(H, S), obj_r, obs_r)

    vis = ((V < V_LIMIT) & (alt > ALT_MIN)
           & np.tile(survey.dark, B))
    return vis.reshape(B, N_NIGHTS, N_SLOT)


def kept_slots(vis_one):
    """
    Slot indices of the discovered arc of one object, as
    discovery.discover: the first visible pair of each night,
    the first linked run of nights, at most N_KEEP of them.
    Returns None if the object is not discovered.
    """
    pair     = vis_one[:, :-1] & vis_one[:, 1:]
    has_pair = pair.any(axis=1)
    rows     = np.flatnonzero(has_pair)
    if len(rows) == 0:
        return None

    # night numbers as discover computes them from the times
    night = NIGHT_GAP * rows
    run   = linked_nights(night)
    if run is None:
        return None
    rows = rows[np.isin(night, run[:N_KEEP])]

    k = pair[rows].argmax(axis=1)
    first = rows * N_SLOT + k
    return np.sort(np.concatenate([first, first + 1]))


def angles(survey, slot, r0, v0, t0, mu):
    """
    True ra, dec (rad) of objects at given slots, with light time,
    as astrometry.observe. One row per observation.

    slot   : int array (M,), slot of each observation
    r0, v0 : arrays (M, 3), state of its object at t0
    t0     : array (M,), epoch of that state (MJD TDB)
    """
    obs_r = survey.obs_r[slot]
    dt    = (survey.slots[slot] - t0) * DAY
    tau   = np.zeros(len(slot))
    for _ in range(3):
        obj_r, _ = propagate(r0, v0, dt - tau, mu)
        rho      = obj_r - obs_r
        tau      = np.linalg.norm(rho, axis=1) / C_LIGHT

    dist = np.linalg.norm(rho, axis=1)
    ra   = np.mod(np.arctan2(rho[:, 1], rho[:, 0]), 2 * np.pi)
    dec  = np.arcsin(rho[:, 2] / dist)
    return ra, dec


def discover_batch(rng, survey, r_p, v_p, t_p, H, mu, noise=True):
    """
    Discovered arcs of B objects.

    Returns found, obj, slot, mjd, ra, dec: indices of the
    discovered objects in the batch (K,), and for their
    observations in a row the index in found (M,), the slot,
    time (MJD TDB) and angles (rad, noisy unless noise=False).
    """
    vis = visible(survey, r_p, v_p, t_p, H, mu)

    found, obj, slot = [], [], []
    for b in range(len(H)):
        s = kept_slots(vis[b])
        if s is None:
            continue
        obj.append(np.full(len(s), len(found)))
        found.append(b)
        slot.append(s)

    found = np.array(found, dtype=int)
    if len(found) == 0:
        e = np.array([])
        return found, e.astype(int), e.astype(int), e, e, e

    obj  = np.concatenate(obj)
    slot = np.concatenate(slot)
    src  = found[obj]
    ra, dec = angles(survey, slot, r_p[src], v_p[src], t_p[src], mu)

    if noise:
        dec_n = dec + SIGMA * rng.normal(size=len(dec))
        ra    = np.mod(ra + SIGMA / np.cos(dec) * rng.normal(size=len(ra)),
                       2 * np.pi)
        dec   = dec_n

    return found, obj, slot, survey.slots[slot], ra, dec
