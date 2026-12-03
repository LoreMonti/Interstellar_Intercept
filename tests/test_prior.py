"""
Tests for the prior population of interstellar objects.
"""

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.population.prior import (
    Q_MAX,
    perihelion_state,
    sample_v_inf,
)


MU_SUN = 1.32712440018e11    # km^3/s^2


def test_v_inf_statistics_and_apex():
    """
    G-star kinematics seen from the Sun: median speed near
    34 km/s, and objects arrive on average from the solar
    apex (ra ~ 267 deg, dec ~ +23 deg). A wrong sign of the
    Sun's motion would send them from the antapex instead.
    """
    v = sample_v_inf(np.random.default_rng(0), 200000)
    s = np.linalg.norm(v, axis=1)

    assert v.shape == (200000, 3)
    assert 33 < np.median(s) < 35

    radiant = -np.mean(v / s[:, None], axis=0)
    radiant = radiant / np.linalg.norm(radiant)
    ra  = np.degrees(np.arctan2(radiant[1], radiant[0])) % 360
    dec = np.degrees(np.arcsin(radiant[2]))
    assert abs(ra - 267) < 10
    assert abs(dec - 23) < 10


def test_perihelion_geometry_and_energy():
    """
    At perihelion r is perpendicular to v and q <= Q_MAX; the
    energy v^2/2 - mu/r equals v_inf^2/2 for every object.
    """
    rng   = np.random.default_rng(1)
    v_inf = sample_v_inf(rng, 50000)
    r, v  = perihelion_state(rng, v_inf, MU_SUN)

    rn = np.linalg.norm(r, axis=1)
    vn = np.linalg.norm(v, axis=1)
    s  = np.linalg.norm(v_inf, axis=1)

    assert np.all(rn <= Q_MAX * (1 + 1e-12))
    assert np.max(np.abs(np.sum(r * v, axis=1)) / (rn * vn)) < 1e-12

    energy = vn**2 / 2 - MU_SUN / rn
    assert np.allclose(energy, s**2 / 2, rtol=1e-9)


def test_no_gravity_limit():
    """
    With a negligible mu the orbit is a straight line: speed
    v_inf along v_inf, perihelion perpendicular to it.
    """
    rng   = np.random.default_rng(2)
    v_inf = sample_v_inf(rng, 1000)
    r, v  = perihelion_state(rng, v_inf, 1e-6)

    assert np.allclose(v, v_inf, rtol=1e-8, atol=1e-8)
    cos = np.sum(r * v_inf, axis=1) / (
        np.linalg.norm(r, axis=1) * np.linalg.norm(v_inf, axis=1))
    assert np.max(np.abs(cos)) < 1e-8


def test_backward_propagation_recovers_v_inf():
    """
    Propagated back by ~1 million years, the velocity tends to
    v_inf: the perihelion direction formulas are right. The
    residual shrinks as 1/t; the slowest objects (~2 km/s)
    converge last, about 3e-4 here.
    """
    rng   = np.random.default_rng(3)
    v_inf = sample_v_inf(rng, 2000)
    r, v  = perihelion_state(rng, v_inf, MU_SUN)

    _, v_far = propagate(r, v, np.full(2000, -3e13), MU_SUN)

    s   = np.linalg.norm(v_inf, axis=1)[:, None]
    err = np.linalg.norm(v_far - v_inf, axis=1) / s[:, 0]
    assert np.max(err) < 1e-3
