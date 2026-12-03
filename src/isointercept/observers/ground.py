"""
Position and velocity of a ground observer relative to the
Sun, with ICRF axes: the same frame as dynamics.kepler.

The observer is the Rubin Observatory (MPC code X05). Earth
and Sun come from the JPL ephemeris DE440s (Park et al.,
AJ 161, 105, 2021); the file is downloaded once by astropy
and then read from its cache.
"""

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    EarthLocation,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
from astropy.time import Time


RUBIN_LON    = -70.7494 * u.deg    # east longitude
RUBIN_LAT    = -30.2446 * u.deg    # geodetic latitude
RUBIN_HEIGHT = 2647 * u.m          # above the WGS84 ellipsoid


# --- Observer state ---


def observer_state(mjd_tdb):
    """
    Heliocentric position and velocity of the Rubin site.

    The site is the sum of two vectors: Earth relative to the
    Sun, and the site relative to Earth's centre (about
    6400 km, turning at about 0.4 km/s with Earth's rotation).

    mjd_tdb : array (N,), times as MJD in the TDB scale

    Returns r, v: arrays (N, 3), positions (km) and
    velocities (km/s).
    """
    t = Time(mjd_tdb, format="mjd", scale="tdb")

    # Earth and Sun relative to the solar-system barycentre
    with solar_system_ephemeris.set("de440s"):
        earth_r, earth_v = get_body_barycentric_posvel("earth", t)
        sun_r,   sun_v   = get_body_barycentric_posvel("sun", t)

    # site relative to Earth's centre
    site           = EarthLocation.from_geodetic(
        RUBIN_LON, RUBIN_LAT, RUBIN_HEIGHT)
    site_r, site_v = site.get_gcrs_posvel(t)

    # astropy gives shape (3, N): .T turns it into (N, 3)
    r = (earth_r - sun_r + site_r).xyz.to(u.km).value.T
    v = (earth_v - sun_v + site_v).xyz.to(u.km / u.s).value.T

    return r, v


def zenith(mjd_tdb):
    """
    Unit vector pointing to the zenith of the Rubin site.

    Taken as the direction of the site seen from Earth's
    centre: it differs from the true (geodetic) vertical by
    at most 0.2 deg, harmless for a 30 deg altitude cut.

    mjd_tdb : array (N,), times as MJD in the TDB scale

    Returns up: array (N, 3), unit vectors, ICRS axes.
    """
    t    = Time(mjd_tdb, format="mjd", scale="tdb")
    site = EarthLocation.from_geodetic(
        RUBIN_LON, RUBIN_LAT, RUBIN_HEIGHT)

    site_r, _ = site.get_gcrs_posvel(t)
    up        = site_r.xyz.to(u.km).value.T

    return up / np.linalg.norm(up, axis=1)[:, None]
