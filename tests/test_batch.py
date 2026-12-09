"""
Tests of the batched simulator (simulate.batch): it must give
exactly the arcs of simulate.discovery, which the benchmark
uses, so that the neural methods train on the same simulator
they are tested on.
"""

import numpy as np
import pytest

from isointercept.simulate import batch
from isointercept.simulate.astrometry import observe
from isointercept.simulate.cadence import SIGMA
from isointercept.simulate.discovery import discover, sample_object


MU = 1.32712440018e11    # km^3/s^2


@pytest.fixture(scope="module")
def objects():
    """
    60 prior objects, and the arcs discover finds for them.
    """
    rng  = np.random.default_rng(8)
    objs = [sample_object(rng, MU) for _ in range(60)]
    arcs = [discover(rng, *o, MU) for o in objs]
    r_p, v_p, t_p, H = (np.array(x) for x in zip(*objs))
    return r_p, v_p, t_p, H, arcs


def test_same_arcs_as_discover(objects):
    """
    The same objects are discovered, at the same times, and the
    noiseless angles equal astrometry.observe: a slot off by one,
    a night linked differently or a missing light-time pass would
    break the equality.
    """
    r_p, v_p, t_p, H, arcs = objects
    found, obj, _, mjd, ra, dec = batch.discover_batch(
        None, batch.Survey(), r_p, v_p, t_p, H, MU, noise=False)

    expected = [k for k, a in enumerate(arcs) if a is not None]
    assert len(expected) >= 10
    assert list(found) == expected

    for i, k in enumerate(found):
        m = obj == i
        assert np.array_equal(mjd[m], arcs[k][0])
        ra0, dec0 = observe(r_p[k], v_p[k], t_p[k], mjd[m], MU)
        assert np.max(np.abs(ra[m] - ra0)) < 1e-6 * SIGMA
        assert np.max(np.abs(dec[m] - dec0)) < 1e-6 * SIGMA


def test_noise_has_the_right_size(objects):
    """
    The noisy angles differ from the noiseless ones by SIGMA on
    the sky in each coordinate (ra times cos dec).
    """
    r_p, v_p, t_p, H, _ = objects
    survey = batch.Survey()
    args   = (survey, r_p, v_p, t_p, H, MU)
    _, _, _, _, ra0, dec0 = batch.discover_batch(None, *args, noise=False)

    rng = np.random.default_rng(9)
    d_ra, d_dec = [], []
    for _ in range(20):
        _, _, _, _, ra, dec = batch.discover_batch(rng, *args)
        d_ra.append((np.mod(ra - ra0 + np.pi, 2 * np.pi) - np.pi)
                    * np.cos(dec0))
        d_dec.append(dec - dec0)

    for d in (np.concatenate(d_ra), np.concatenate(d_dec)):
        assert abs(d.std() / SIGMA - 1) < 0.05
        assert abs(d.mean()) < 0.05 * SIGMA
