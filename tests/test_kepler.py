"""
Tests for the universal-variable two-body propagator.

Each test checks a value known independently of the code:
a hand calculation, a limit, or a continuity requirement.
"""

import numpy as np

from isointercept.dynamics.kepler import (
    solve_universal_kepler,
    stumpff_c,
    stumpff_s,
)


# --- Stumpff functions ---


def test_stumpff_known_values():
    """
    z = 1 and z = -1 give sqrt|z| = 1, so the values follow
    from cos 1, sin 1, cosh 1, sinh 1 by hand.
    """
    z = np.array([1.0, -1.0])

    expected_c = [1 - np.cos(1.0), np.cosh(1.0) - 1]
    expected_s = [1 - np.sin(1.0), np.sinh(1.0) - 1]

    assert np.allclose(stumpff_c(z), expected_c, rtol=1e-14)
    assert np.allclose(stumpff_s(z), expected_s, rtol=1e-14)


def test_stumpff_limit_at_zero():
    """
    At z = 0 the functions tend to 1/2 and 1/6; a tiny z must
    give the limit exactly, not a value spoilt by cancellation.
    """
    z = np.array([0.0, 1e-10, -1e-10])

    assert np.allclose(stumpff_c(z), 1 / 2, rtol=1e-15)
    assert np.allclose(stumpff_s(z), 1 / 6, rtol=1e-15)


def test_stumpff_continuous_across_threshold():
    """
    Just inside and just outside the threshold the values must
    agree: a jump here would make Newton's method misbehave.
    The Taylor series gives C = 1/2 - z/24, S = 1/6 - z/120.
    """
    for z in [1.01e-8, -1.01e-8]:
        assert np.isclose(stumpff_c(z), 1 / 2 - z / 24, rtol=1e-7)
        assert np.isclose(stumpff_s(z), 1 / 6 - z / 120, rtol=1e-7)


def test_stumpff_large_arguments_finite():
    """
    Hyperbolic orbits can give large negative z: the result
    must stay finite and positive, never nan.
    """
    z = np.array([-50.0, -400.0, 50.0, 400.0])

    assert np.all(np.isfinite(stumpff_c(z)))
    assert np.all(np.isfinite(stumpff_s(z)))
    assert np.all(stumpff_c(z) > 0)
    assert np.all(stumpff_s(z) > 0)


# --- Universal Kepler equation ---


MU_SUN = 1.32712440018e11    # km^3/s^2
AU     = 1.495978707e8       # km


def residual(r0, vr0, alpha, dt, chi):
    """
    F(chi), divided by its scale: zero at the solution.
    """
    z = alpha * chi**2
    F = (r0 * vr0 / np.sqrt(MU_SUN) * chi**2 * stumpff_c(z)
         + (1 - alpha * r0) * chi**3 * stumpff_s(z)
         + r0 * chi
         - np.sqrt(MU_SUN) * dt)
    return F / (np.sqrt(MU_SUN) * np.abs(dt) + r0)


def test_circle_quarter_period():
    """
    On a circle chi = sqrt(a) * (angle swept): a quarter
    period gives sqrt(a) * pi / 2.
    """
    a = np.array([AU])
    T = 2 * np.pi * np.sqrt(a**3 / MU_SUN)

    chi = solve_universal_kepler(a, [0.0], 1 / a, T / 4, MU_SUN)

    assert np.allclose(chi, np.sqrt(a) * np.pi / 2, rtol=1e-12)


def test_zero_time_gives_zero_chi():
    """
    No time elapsed, no motion: chi = 0, for both conic types.
    """
    r0    = np.array([AU, AU])
    alpha = np.array([1 / AU, -1 / AU])

    chi = solve_universal_kepler(r0, [5.0, 5.0], alpha, [0.0, 0.0],
                                 MU_SUN)

    assert np.allclose(chi, 0.0, atol=1e-9)


def test_interstellar_range_converges():
    """
    Hyperbolic orbits like an interstellar object's (v_inf from
    0.5 to 90 km/s, 0.1 to 30 au, up to 10 years either way),
    including nearly parabolic ones where plain Newton failed.
    """
    rng = np.random.default_rng(1)
    n   = 20000

    r0    = rng.uniform(0.1, 30, n) * AU
    v_inf = rng.uniform(0.5, 90, n)
    v0    = np.sqrt(2 * MU_SUN / r0 + v_inf**2)
    vr0   = v0 * rng.uniform(-1, 1, n)
    alpha = 2 / r0 - v0**2 / MU_SUN
    dt    = rng.uniform(-3.2e8, 3.2e8, n)

    chi = solve_universal_kepler(r0, vr0, alpha, dt, MU_SUN)

    assert np.all(alpha < 0)
    assert np.max(np.abs(residual(r0, vr0, alpha, dt, chi))) < 1e-10


def test_many_revolutions_ellipse_converges():
    """
    Eccentric ellipses over up to 95 years, many periods: the
    case where Newton overshot.
    """
    rng = np.random.default_rng(2)
    n   = 20000

    r0    = rng.uniform(0.1, 30, n) * AU
    v0    = rng.uniform(1, 90, n)
    vr0   = v0 * rng.uniform(-1, 1, n)
    alpha = 2 / r0 - v0**2 / MU_SUN
    dt    = rng.uniform(-3e9, 3e9, n)

    chi = solve_universal_kepler(r0, vr0, alpha, dt, MU_SUN)

    assert np.max(np.abs(residual(r0, vr0, alpha, dt, chi))) < 1e-10
