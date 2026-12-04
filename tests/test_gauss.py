"""
Tests for Gauss's method of initial orbit determination.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.gauss import gauss
from isointercept.observers.ground import observer_state
from isointercept.simulate.astrometry import observe


MU_SUN = 1.32712440018e11    # km^3/s^2

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])
T0 = 58051.0


def errors(spacing):
    """
    Position and velocity errors of the best candidate for
    three noiseless observations of 'Oumuamua, `spacing` days
    apart, centred on T0 (where the true state is known).
    """
    mjd     = T0 + spacing * np.array([-1.0, 0.0, 1.0])
    ra, dec = observe(R0, V0, T0, mjd, MU_SUN)
    cands, t2 = gauss(mjd, ra, dec, MU_SUN)

    assert t2 == T0
    dr = [np.linalg.norm(r - R0) for r, _ in cands]
    k  = int(np.argmin(dr))
    return dr[k], np.linalg.norm(cands[k][1] - V0), len(cands)


def test_oumuamua_one_candidate_close_to_truth():
    """
    Two days apart: one physical root only (the others are the
    Earth itself or behind the observer), within 1e5 km and
    0.2 km/s, good enough to start differential correction.
    """
    dr, dv, n = errors(2.0)

    assert n == 1
    assert dr < 1e5
    assert dv < 0.2


def geometric_angles(mjd):
    """
    Angles without light time, the model Gauss's method assumes.
    """
    obj_r, _ = propagate(np.tile(R0, (3, 1)), np.tile(V0, (3, 1)),
                         (mjd - T0) * 86400, MU_SUN)
    obs_r, _ = observer_state(mjd)
    rho      = obj_r - obs_r
    ra  = np.arctan2(rho[:, 1], rho[:, 0])
    dec = np.arcsin(rho[:, 2] / np.linalg.norm(rho, axis=1))
    return ra, dec


def test_error_shrinks_with_the_arc():
    """
    Without light time the only error is the truncation of the
    Lagrange series, of order tau^2: halving the spacing must
    cut the velocity error by about four (measured: 0.0230,
    0.0058, 0.0014 km/s at 4, 2, 1 days). A wrong coefficient
    in f, g or in rho1, rho3 breaks this scaling.
    """
    dv = []
    for spacing in [2.0, 1.0]:
        mjd      = T0 + spacing * np.array([-1.0, 0.0, 1.0])
        ra, dec  = geometric_angles(mjd)
        cands, _ = gauss(mjd, ra, dec, MU_SUN)
        assert len(cands) == 1
        dv.append(np.linalg.norm(cands[0][1] - V0))

    assert 3.5 < dv[0] / dv[1] < 4.5


def test_light_time_sets_the_error_floor():
    """
    With light time in the data, which Gauss ignores, the error
    stops shrinking with the arc: about 5e4-7e4 km and 0.05-0.08
    km/s from 0.5 to 4 days. Differential correction, which
    includes light time, removes it.
    """
    for spacing in [0.5, 1.0, 2.0, 4.0]:
        dr, dv, _ = errors(spacing)
        assert 3e4 < dr < 1e5
        assert 0.02 < dv < 0.2


def test_candidates_are_in_front_of_the_observer():
    """
    Every candidate lies along the observed direction at a
    positive distance from Rubin.
    """
    mjd     = T0 + np.array([-2.0, 0.0, 2.0])
    ra, dec = observe(R0, V0, T0, mjd, MU_SUN)
    cands, _ = gauss(mjd, ra, dec, MU_SUN)
    obs_r, _ = observer_state(mjd)

    direction = np.array([np.cos(dec[1]) * np.cos(ra[1]),
                          np.cos(dec[1]) * np.sin(ra[1]),
                          np.sin(dec[1])])
    for r2, _ in cands:
        assert np.dot(r2 - obs_r[1], direction) > 0
