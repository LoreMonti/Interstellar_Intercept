"""
Tests for the ground observer.

The reference values come from JPL Horizons, so the test runs
offline once DE440s is in astropy's cache.
"""

import numpy as np

from isointercept.observers.ground import observer_state


AU = 1.495978707e8    # km


def test_matches_horizons():
    """
    Rubin (X05) relative to the Sun, ICRF axes, from JPL
    Horizons (Sun seen from X05, sign flipped), at
    2023-02-25 00:00 and 12:00 TDB. A missing Sun offset
    (barycentre instead of Sun) would be off by ~1e6 km, a
    missing site by ~6400 km.
    """
    r_ref = -np.array([
        [1.350375880634208e8, -5.571035413528862e7,
         -2.414515975802039e7],
        [1.355819797776279e8, -5.461555138731041e7,
         -2.367527927260118e7],
    ])
    v_ref = -np.array([
        [13.09229459188083, 24.99326154035731, 10.85504930445764],
        [12.05279900556661, 25.18071646712063, 10.89867275167882],
    ])

    r, v = observer_state(np.array([60000.0, 60000.5]))

    assert np.max(np.abs(r - r_ref)) < 1.0      # km
    assert np.max(np.abs(v - v_ref)) < 1e-4     # km/s


def test_site_distance_from_earth_centre():
    """
    The site part alone is Earth's radius at latitude -30 deg
    plus the height: about 6375 km, whatever the time.
    """
    from astropy.coordinates import EarthLocation

    from isointercept.observers import ground

    site = EarthLocation.from_geodetic(
        ground.RUBIN_LON, ground.RUBIN_LAT, ground.RUBIN_HEIGHT)
    d = np.sqrt(site.x**2 + site.y**2 + site.z**2).to("km").value

    assert abs(d - 6375) < 5


def test_shapes_and_earth_distance():
    """
    N times give arrays (N, 3); over a year the distance from
    the Sun stays between perihelion and aphelion.
    """
    mjd  = 60000 + np.linspace(0, 365, 50)
    r, v = observer_state(mjd)

    assert r.shape == (50, 3)
    assert v.shape == (50, 3)
    d = np.linalg.norm(r, axis=1) / AU
    assert np.all((d > 0.983) & (d < 1.017))
