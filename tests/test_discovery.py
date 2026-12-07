"""
Tests for simulated discoveries.
"""

import numpy as np

from isointercept.simulate.discovery import (
    N_KEEP,
    START,
    discover,
    first_nights,
    linked_nights,
    sample_object,
)


MU_SUN = 1.32712440018e11    # km^3/s^2


def discovered_arcs(n):
    """
    The first n discovered arcs from a fixed seed.
    """
    rng  = np.random.default_rng(5)
    arcs = []
    while len(arcs) < n:
        arc = discover(rng, *sample_object(rng, MU_SUN), MU_SUN)
        if arc is not None:
            arcs.append(arc)
    return arcs


def test_arcs_are_cut_to_pairs_on_n_keep_nights():
    """
    Every arc has 2 to N_KEEP nights, exactly two visits 30 min
    apart on each, in time order.
    """
    for mjd, ra, dec in discovered_arcs(20):
        night = np.floor(mjd - START + 0.5)
        n_per_night = np.unique(night, return_counts=True)[1]

        assert 2 <= len(n_per_night) <= N_KEEP
        assert np.all(n_per_night == 2)
        assert np.all(np.diff(mjd) > 0)
        assert np.allclose(np.diff(mjd)[0::2], 0.5 / 24)
        assert len(ra) == len(dec) == len(mjd)


def test_linked_nights_stop_at_long_gaps():
    """
    A lone night 264 days before the others is dropped (it once
    made a "two-night" arc of 264 days); an arc stops at a
    200-day gap; a gap of exactly 15 days is still linked, 16
    is not; lone nights only give no discovery.
    """
    def linked(*nights):
        run = linked_nights(np.array(nights, dtype=float))
        return None if run is None else run.tolist()

    assert linked(0, 264, 267, 270) == [264, 267, 270]
    assert linked(0, 3, 203, 206, 209) == [0, 3]
    assert linked(0, 15) == [0, 15]
    assert linked(0, 16) is None
    assert linked(0, 100, 200) is None
    assert linked() is None


def test_faint_object_is_not_discovered():
    """
    H = 35 is far below the V = 24.5 limit anywhere near the
    Sun: no discovery.
    """
    rng = np.random.default_rng(6)
    r_p, v_p, t_p, _ = sample_object(rng, MU_SUN)

    assert discover(rng, r_p, v_p, t_p, 35.0, MU_SUN) is None


def test_first_nights_keeps_whole_nights():
    """
    first_nights(n) keeps 2 n points (n pairs), and asking for
    more nights than the arc has returns the whole arc.
    """
    mjd, ra, dec = discovered_arcs(1)[0]
    n_total = len(mjd) // 2

    for n in range(1, n_total + 1):
        m, r, d = first_nights(mjd, ra, dec, n)
        assert len(m) == len(r) == len(d) == 2 * n
        assert np.array_equal(m, mjd[:2 * n])

    m, _, _ = first_nights(mjd, ra, dec, n_total + 5)
    assert len(m) == len(mjd)
