"""
Simulated discoveries of interstellar objects by Rubin.

An object is drawn from the prior population, given a time of
perihelion and an absolute magnitude, and observed for one year
with the LSST-like cadence of simulate.cadence. It counts as
discovered at the first run of at least MIN_NIGHTS nights with
a visible pair, no two in a row more than MAX_GAP days apart:
pairs months apart would not be linked to the same object. The
arc ends with the run, or after N_KEEP nights, so that every
method can later be given the first 2, 3, 5 or 10 nights of the
same arc.

Simplification: H is uniform in [H_MIN, H_MAX]. Real
populations have many more faint objects, but the detected
ones are dominated by the bright end anyway; a size
distribution comes with the Otautahi-Oxford model.
"""

import numpy as np

from isointercept.population.prior import perihelion_state, sample_v_inf
from isointercept.simulate.cadence import simulate_arc


START      = 61000.0    # MJD of the first survey night (Nov 2025)
N_NIGHTS   = 122        # nights tried: one every 3 days for a year
N_KEEP     = 10         # observing nights kept after discovery
MIN_NIGHTS = 2          # fewest nights for a discovery (4 points)
MAX_GAP    = 15.0       # days: longest gap between linked nights
H_MIN      = 15.0       # absolute magnitude range
H_MAX      = 23.0
TP_MARGIN  = 180.0      # days: perihelion up to this far outside


# --- Population ---


def sample_object(rng, mu):
    """
    One interstellar object from the prior population, with a
    time of perihelion around the survey year so that it can be
    found inbound, near perihelion or outbound.

    rng : np.random.Generator
    mu  : float, gravitational parameter of the Sun (km^3/s^2)

    Returns r_p, v_p, t_p, H: arrays (3,), perihelion position
    (km) and velocity (km/s); float, time of perihelion (MJD
    TDB); float, absolute magnitude.
    """
    v_inf    = sample_v_inf(rng, 1)
    r_p, v_p = perihelion_state(rng, v_inf, mu)

    t_p = START + rng.uniform(-TP_MARGIN, 365 + TP_MARGIN)
    H   = rng.uniform(H_MIN, H_MAX)

    return r_p[0], v_p[0], t_p, H


# --- Discovery ---


def linked_nights(nights):
    """
    The first run of at least MIN_NIGHTS nights in which
    consecutive nights are at most MAX_GAP days apart. Isolated
    nights before it are dropped, and so is all that follows the
    next longer gap.

    nights : array (n,), night numbers in increasing order

    Returns run: array, the nights of that run, or None if there
    is none.
    """
    breaks = np.flatnonzero(np.diff(nights) > MAX_GAP) + 1
    for run in np.split(nights, breaks):
        if len(run) >= MIN_NIGHTS:
            return run
    return None


def discover(rng, r_p, v_p, t_p, H, mu):
    """
    Observe one object for a year and keep the first N_KEEP
    observing nights after discovery.

    rng, mu      : as in sample_object
    r_p, v_p, t_p, H : the object, as sample_object returns it

    Returns mjd, ra, dec: arrays (M,), times (MJD TDB) and noisy
    angles (rad), or None if no MIN_NIGHTS nights with a visible
    pair can be linked (linked_nights).
    """
    mjd, ra, dec = simulate_arc(rng, r_p, v_p, t_p, H, START,
                                N_NIGHTS, mu)

    # night number: visits fall near 4.7 h UT, so + 0.5 keeps
    # the two visits of a pair on the same night
    night  = np.floor(mjd - START + 0.5)
    nights = linked_nights(np.unique(night))
    if nights is None:
        return None

    keep = np.isin(night, nights[:N_KEEP])

    return mjd[keep], ra[keep], dec[keep]


def first_nights(mjd, ra, dec, n):
    """
    The part of an arc made of its first n observing nights:
    how a method is given 2, 3, 5 or 10 nights of the same arc.

    mjd, ra, dec : arrays (M,), one discovered arc
    n            : int, number of nights to keep

    Returns mjd, ra, dec: arrays, the first n nights.
    """
    night  = np.floor(mjd - START + 0.5)
    nights = np.unique(night)
    keep   = night <= nights[min(n, len(nights)) - 1]

    return mjd[keep], ra[keep], dec[keep]
