"""
End-to-end test of the simulator: noiseless observations must
determine the orbit they came from.

A least-squares fit of the six state components to the
simulated angles, started 1 % away from the truth, must return
to the truth. This catches any inconsistency between the
pieces (frames, units, light time, times) that the unit tests
of each piece cannot see.
"""

import numpy as np
from scipy.optimize import least_squares

from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import simulate_arc


MU_SUN = 1.32712440018e11    # km^3/s^2
AU     = 1.495978707e8       # km

R0 = np.array([1.858154937534548e8, 7.489462109555319e7,
               3.574798909833158e7])
V0 = np.array([41.42575209997117, 2.291692741411083,
               16.72624069521949])
T0 = 58051.0


def residuals(x, mjd, ra, dec):
    """
    Sky residuals in radians for the state x = (r / au, v / 30):
    scaled so that all six unknowns are of order one.
    """
    r = x[:3] * AU
    v = x[3:] * 30.0
    ra_fit, dec_fit = observe(r, v, T0, mjd, MU_SUN)
    d_ra = np.mod(ra_fit - ra + np.pi, 2 * np.pi) - np.pi
    return np.concatenate([d_ra * np.cos(dec), dec_fit - dec])


def test_noiseless_arc_recovers_the_orbit():
    """
    'Oumuamua over 5 nights (10 observations): the fit returns
    the true state to better than 1e-6 relative, and the
    residuals vanish.
    """
    mjd, _, _ = simulate_arc(np.random.default_rng(0), R0, V0, T0,
                             22.08, 58049, 5, MU_SUN)
    ra, dec   = observe(R0, V0, T0, mjd, MU_SUN)

    truth = np.concatenate([R0 / AU, V0 / 30.0])
    start = truth * (1 + 0.01 * np.random.default_rng(1).normal(
        size=6))

    fit = least_squares(residuals, start, args=(mjd, ra, dec),
                        x_scale=1.0, xtol=1e-14, ftol=1e-14,
                        gtol=1e-14)

    assert np.max(np.abs(fit.fun)) < 1e-12
    assert np.max(np.abs(fit.x / truth - 1)) < 1e-6
