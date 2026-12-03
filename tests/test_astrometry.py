"""
Tests for the astrometric observations.

Reference values from JPL Horizons, so the tests run offline
once DE440s is in astropy's cache.
"""

import numpy as np

from isointercept.simulate.astrometry import observe


MU_SUN = 1.32712440018e11    # km^3/s^2
AU     = 1.495978707e8       # km
ARCSEC = np.pi / (180 * 3600)


def angle_errors(ra, dec, ra_ref, dec_ref):
    """
    Sky errors in arcsec; ra wrapped to (-pi, pi] and scaled
    by cos(dec), so 359.99 deg against 0.01 deg is small.
    """
    dra = np.mod(ra - ra_ref + np.pi, 2 * np.pi) - np.pi
    return (dra * np.cos(dec_ref) / ARCSEC,
            (dec - dec_ref) / ARCSEC)


def test_oumuamua_matches_horizons():
    """
    1I/'Oumuamua seen from Rubin (X05), 2017 Oct 23-27, from
    its Horizons state on Oct 25 (JPL#16). Horizons adds the
    planets and a non-gravitational force; over +-2 days they
    move it by less than 0.05 arcsec. Without the light-time
    correction the error would be about 20 arcsec. The last
    date crosses ra = 360 deg.
    """
    r0  = [1.858154937534548e8, 7.489462109555319e7,
           3.574798909833158e7]
    v0  = [41.42575209997117, 2.291692741411083,
           16.72624069521949]
    mjd = np.array([58049.0, 58050.0, 58052.0, 58053.0])

    ra_ref  = np.radians([8.302002223, 5.643179875,
                          1.546767633, 359.951591891])
    dec_ref = np.radians([4.227532909, 4.460690274,
                          4.812826049, 4.949605988])

    ra, dec = observe(r0, v0, 58051.0, mjd, MU_SUN)
    e_ra, e_dec = angle_errors(ra, dec, ra_ref, dec_ref)

    assert np.max(np.abs(e_ra))  < 0.1
    assert np.max(np.abs(e_dec)) < 0.1


def test_north_pole_object():
    """
    An object 100 au above the Sun's north pole, seen from
    Earth about 1 au off the axis: dec is 90 deg minus about
    1/100 rad (0.57 deg), within the 0.92-1.0 au spread of
    Earth's distance from the axis.
    """
    _, dec = observe([0, 0, 100 * AU], [0, 0, 30.0], 60000.0,
                     np.array([60000.0]), MU_SUN)

    assert 89.40 < np.degrees(dec[0]) < 89.48


def test_output_shapes_and_ranges():
    """
    N times give N angles, ra in [0, 2 pi), dec in
    [-pi/2, pi/2].
    """
    mjd     = 60000 + np.linspace(0, 30, 40)
    ra, dec = observe([2 * AU, -AU, 0.5 * AU], [10.0, 20.0, -5.0],
                      60000.0, mjd, MU_SUN)

    assert ra.shape == (40,)
    assert dec.shape == (40,)
    assert np.all((ra >= 0) & (ra < 2 * np.pi))
    assert np.all(np.abs(dec) <= np.pi / 2)
