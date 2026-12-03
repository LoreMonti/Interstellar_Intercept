"""
Tests for brightness and visibility, against JPL Horizons
(1I/'Oumuamua from Rubin, X05, on 2017 Oct 25, hourly).
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.observers.ground import observer_state, zenith
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import (
    SIGMA,
    apparent_magnitude,
    is_visible,
    simulate_arc,
)


MU_SUN = 1.32712440018e11    # km^3/s^2
H_OUMUAMUA = 22.08

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])


def oumuamua_hourly():
    """
    Object and observer positions every hour of Oct 25.
    Horizons times are UT, ours TDB: 69 s apart, negligible.
    """
    mjd      = 58051.0 + np.arange(24) / 24
    dt       = (mjd - 58051.0) * 86400
    obj_r, _ = propagate(np.tile(R0, (24, 1)), np.tile(V0, (24, 1)),
                         dt, MU_SUN)
    obs_r, _ = observer_state(mjd)
    return mjd, obj_r, obs_r


def test_magnitude_matches_horizons():
    """
    Horizons gives V = 21.712, 21.779, 21.844 at 0, 6, 12 h.
    Distances left in km instead of au would add ~82 mag.
    """
    _, obj_r, obs_r = oumuamua_hourly()

    V = apparent_magnitude(H_OUMUAMUA, obj_r, obs_r)

    assert np.allclose(V[[0, 6, 12]], [21.712, 21.779, 21.844],
                       atol=0.005)


def test_visibility_matches_horizons():
    """
    Horizons altitude is above 30 deg from 0 to 6 h (30.8 deg
    at 6 h, 18.7 at 7 h) and the Sun is below -12 deg at 0 h:
    visible exactly at hours 0-6. At 23 h the altitude is only
    28.3 deg, and in daytime the object is never visible.
    """
    mjd, obj_r, obs_r = oumuamua_hourly()

    visible = is_visible(mjd, obj_r, obs_r, H_OUMUAMUA)

    expected = np.zeros(24, dtype=bool)
    expected[:7] = True
    assert np.array_equal(visible, expected)


def test_faint_object_is_never_visible():
    """
    The same geometry with H = 30 gives V ~ 29.7: too faint.
    """
    mjd, obj_r, obs_r = oumuamua_hourly()

    assert not np.any(is_visible(mjd, obj_r, obs_r, 30.0))


def test_zenith_is_unit_and_at_site_latitude():
    """
    The zenith is a unit vector whose declination is the
    geocentric latitude of Rubin, about -30.1 deg.
    """
    up = zenith(58051.0 + np.linspace(0, 1, 10))

    assert np.allclose(np.linalg.norm(up, axis=1), 1.0)
    dec = np.degrees(np.arcsin(up[:, 2]))
    assert np.allclose(dec, -30.08, atol=0.1)


def test_arc_pairs_follow_the_cadence():
    """
    Five nights of 'Oumuamua, one every 3 days: two visits per
    night, 30 min apart, the first pair after twilight
    (0.72 h UT, consistent with the Horizons altitudes).
    """
    mjd, ra, dec = simulate_arc(np.random.default_rng(0), R0, V0,
                                58051.0, H_OUMUAMUA, 58049, 5,
                                MU_SUN)

    assert len(mjd) == len(ra) == len(dec) == 10
    gaps = np.diff(mjd)
    assert np.allclose(gaps[0::2], 0.5 / 24)
    assert np.allclose(gaps[1::2], 3 - 0.5 / 24)
    assert np.allclose((mjd[:2] % 1) * 24, [0.72, 1.22])


def test_noise_has_the_right_size():
    """
    Over 400 arcs the sky error is SIGMA (0.1 arcsec) both in
    dec and in ra * cos(dec), within 5 %. Noise not scaled by
    SIGMA would be about 2e6 times larger.
    """
    rng   = np.random.default_rng(1)
    first = simulate_arc(rng, R0, V0, 58051.0, H_OUMUAMUA, 58049,
                         5, MU_SUN)
    ra_true, dec_true = observe(R0, V0, 58051.0, first[0], MU_SUN)

    d_ra, d_dec = [], []
    for _ in range(400):
        _, ra, dec = simulate_arc(rng, R0, V0, 58051.0,
                                  H_OUMUAMUA, 58049, 5, MU_SUN)
        d_ra.append((ra - ra_true) * np.cos(dec_true))
        d_dec.append(dec - dec_true)

    assert abs(np.std(d_dec) / SIGMA - 1) < 0.05
    assert abs(np.std(d_ra) / SIGMA - 1) < 0.05


def test_faint_object_gives_no_data():
    """
    With H = 30 no night has a visible pair: empty arrays.
    """
    mjd, ra, dec = simulate_arc(np.random.default_rng(2), R0, V0,
                                58051.0, 30.0, 58049, 5, MU_SUN)

    assert len(mjd) == len(ra) == len(dec) == 0
