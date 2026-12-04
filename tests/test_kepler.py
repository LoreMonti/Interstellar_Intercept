"""
Tests for the universal-variable two-body propagator.

Each test checks a value known independently of the code:
a hand calculation, a limit, or a continuity requirement.
"""

import numpy as np
import pytest

from isointercept.dynamics.kepler import (
    propagate,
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


def test_stumpff_accurate_near_zero():
    """
    Against 40-digit arithmetic (mpmath) for |z| from 1e-12 to
    10: relative error below 1e-13 everywhere. With the closed
    form used down to |z| = 1e-8, cancellation gave 4e-9 at
    z = 2e-8, enough to stall the solver on 30-minute steps.
    """
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 40

    z = np.concatenate([np.logspace(-12, 1, 200),
                        -np.logspace(-12, 1, 200)])
    exact_c, exact_s = [], []
    for zi in z:
        s = mpmath.sqrt(abs(zi))
        if zi > 0:
            exact_c.append(float((1 - mpmath.cos(s)) / zi))
            exact_s.append(float((s - mpmath.sin(s)) / s**3))
        else:
            exact_c.append(float((mpmath.cosh(s) - 1) / -zi))
            exact_s.append(float((mpmath.sinh(s) - s) / s**3))

    assert np.max(np.abs(stumpff_c(z) / exact_c - 1)) < 1e-13
    assert np.max(np.abs(stumpff_s(z) / exact_s - 1)) < 1e-13


def test_short_step_converges():
    """
    The case that stalled before the series: a hyperbola at
    1.46 au propagated by 30 minutes (|z| ~ 5e-8).
    """
    chi = solve_universal_kepler([217910056.73300692],
                                 [41.001801222016695],
                                 [-5.266993641150723e-09],
                                 [1799.9999995809048], MU_SUN)

    assert np.isfinite(chi[0])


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


def test_fast_hyperbola_short_time_converges():
    """
    Two orbits met by systematic ranging: v_inf about 65 km/s,
    a few days either way. Vallado's logarithmic guess gave
    chi0 = +1.8e4 (wrong sign) and +1.8e4 (80 times too large)
    against solutions of -235 and +221, and the iteration
    diverged.
    """
    r0    = np.array([2.6379012496712964, 2.884]) * AU
    vr0   = np.array([-69.2263, -72.28])
    alpha = 1 / (np.array([-0.21522624383232966, -0.1921]) * AU)
    dt    = np.array([-3.0104423118302615, 2.958]) * 86400

    chi = solve_universal_kepler(r0, vr0, alpha, dt, MU_SUN)

    assert np.all(np.sign(chi) == np.sign(dt))
    assert np.max(np.abs(residual(r0, vr0, alpha, dt, chi))) < 1e-10


def test_through_perihelion_converges():
    """
    A fast hyperbola (a = -4.3 au) propagated back 264 days
    through perihelion, met by systematic ranging. F' = r is
    small at perihelion and Laguerre's step jumped to chi =
    -2.2e6 against a root at -52043; the bracket brings it
    back.
    """
    r0    = np.array([201987155.85637373])
    vr0   = np.array([38.16792312947096])
    alpha = np.array([-1.5489054092295414e-09])
    dt    = np.array([-22840480.753311396])

    chi = solve_universal_kepler(r0, vr0, alpha, dt, MU_SUN)

    assert chi[0] == pytest.approx(-52043.346, abs=1e-2)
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


# --- Propagation ---


def random_states(rng, n):
    """
    Random states from 0.1 to 30 au with speeds up to 90 km/s:
    ellipses and hyperbolas mixed.
    """
    r0 = rng.normal(size=(n, 3))
    v0 = rng.normal(size=(n, 3))
    r0 = r0 / np.linalg.norm(r0, axis=1)[:, None]
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    r0 = r0 * rng.uniform(0.1, 30, n)[:, None] * AU
    v0 = v0 * rng.uniform(1, 90, n)[:, None]
    return r0, v0


def test_propagate_circle_quarter_period():
    """
    A quarter turn on a circle moves (a, 0, 0) to (0, a, 0)
    and turns the velocity from +y to -x.
    """
    a  = AU
    vc = np.sqrt(MU_SUN / a)
    T  = 2 * np.pi * np.sqrt(a**3 / MU_SUN)

    r, v = propagate([[a, 0, 0]], [[0, vc, 0]], [T / 4], MU_SUN)

    assert np.allclose(r / a, [[0, 1, 0]], atol=1e-12)
    assert np.allclose(v / vc, [[-1, 0, 0]], atol=1e-12)


def test_propagate_conserves_energy_and_momentum():
    """
    Two-body motion conserves the energy v^2/2 - mu/r and the
    angular momentum r x v: a wrong sign or factor in f, g,
    fdot or gdot breaks one of them.
    """
    rng    = np.random.default_rng(3)
    r0, v0 = random_states(rng, 5000)
    dt     = rng.uniform(-3.2e8, 3.2e8, 5000)

    r, v = propagate(r0, v0, dt, MU_SUN)

    def energy(r, v):
        return (np.sum(v**2, axis=1) / 2
                - MU_SUN / np.linalg.norm(r, axis=1))

    e0 = energy(r0, v0)
    h0 = np.cross(r0, v0)

    assert np.allclose(energy(r, v), e0, rtol=1e-9)
    assert np.allclose(np.cross(r, v), h0,
                       rtol=1e-9, atol=1e-9 * np.max(np.abs(h0)))


def test_propagate_forward_then_back():
    """
    Propagating by +dt and then by -dt must return the
    starting state. The bound is 1e-8, not 1e-12: orbits that
    graze the Sun (0.04 au at 84 km/s) amplify the round-off
    of chi, and the worst case loses about 3e-9 (60 m).
    """
    rng    = np.random.default_rng(4)
    r0, v0 = random_states(rng, 5000)
    dt     = rng.uniform(-3.2e8, 3.2e8, 5000)

    r, v   = propagate(r0, v0, dt, MU_SUN)
    r1, v1 = propagate(r, v, -dt, MU_SUN)

    scale_r = np.linalg.norm(r0, axis=1)[:, None]
    scale_v = np.linalg.norm(v0, axis=1)[:, None]
    assert np.max(np.abs(r1 - r0) / scale_r) < 1e-8
    assert np.max(np.abs(v1 - v0) / scale_v) < 1e-7
