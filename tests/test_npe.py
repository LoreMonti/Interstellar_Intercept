"""
Tests of N1: the inputs and targets (inference.neural.features)
and the model (inference.neural.npe).
"""

import numpy as np
import pytest
import torch

from isointercept.inference.neural import features as F
from isointercept.inference.neural.npe import NPE, TrainingArcs
from isointercept.simulate import batch
from isointercept.simulate.discovery import first_nights


MU = 1.32712440018e11    # km^3/s^2


@pytest.fixture(scope="module")
def arcs():
    """
    Simulated discoveries from 300 prior objects, as training
    arcs, and the raw rows they come from.
    """
    rng    = np.random.default_rng(12)
    survey = batch.Survey()
    objs   = batch.sample_objects(rng, 300, MU)
    found, obj, slot, mjd, ra, dec = batch.discover_batch(rng, survey,
                                                          *objs, MU)
    data = {"r_p": objs[0][found], "v_p": objs[1][found],
            "t_p": objs[2][found], "H": objs[3][found], "obj": obj,
            "slot": slot, "mjd": mjd, "ra": ra, "dec": dec}
    return TrainingArcs(data, survey, MU), data


def test_cut_matches_first_nights(arcs):
    """
    The cut keeps the same observations that the classical
    methods get from first_nights, and t0 is their middle one.
    """
    ta, data = arcs
    for n in (2, 3, 5, 10):
        keep, mid = F.cut(ta.rank, ta.mask, n)
        for k in range(ta.K):
            m = data["obj"] == k
            ref = first_nights(data["mjd"][m], data["ra"][m],
                               data["dec"][m], n)[0]
            assert np.array_equal(ta.mjd[k][keep[k]], ref)
            assert ta.mjd[k, mid[k]] == ref[len(ref) // 2]


def test_targets_round_trip(arcs):
    """
    states(targets(X)) = X: a wrong unit or sign in theta would
    move the state by much more than a metre.
    """
    ta, _ = arcs
    idx = np.arange(ta.K)
    *_, (t0, R0, Rd0, u0) = ta.batch(idx, 3)
    X  = F.true_states(*(a[idx] for a in ta.truth), t0, MU)
    X2 = F.states(F.targets(X, R0, Rd0, u0), R0, Rd0, u0)
    assert np.max(np.abs(X2[:, :3] - X[:, :3])) < 1e-3       # km
    assert np.max(np.abs(X2[:, 3:] - X[:, 3:])) < 1e-9       # km/s


def test_inputs_are_bounded(arcs):
    """
    No input above about ten in size, on any cut: long arcs that
    sweep tens of degrees must not blow up the projection.
    """
    ta, _ = arcs
    for n in (2, 10):
        x, _, ctx, theta, _ = ta.batch(np.arange(ta.K), n)
        assert x.abs().max() < 20 and ctx.abs().max() < 20
        assert torch.isfinite(theta).all()


@pytest.mark.parametrize("encoder", ["deepsets", "transformer"])
def test_encoder_ignores_order_and_padding(arcs, encoder):
    """
    The arc summary is the same whatever the order of the
    observations and whatever sits in the padded slots.
    """
    ta, _ = arcs
    torch.manual_seed(0)
    model = NPE(np.zeros(6), np.ones(6), encoder=encoder).eval()
    x, mask, ctx, _, _ = ta.batch(np.arange(8), 3)
    h = model.encoder(x, mask, ctx)

    perm = torch.randperm(x.shape[1])
    junk = torch.where(mask[..., None], x, torch.randn_like(x))
    assert torch.allclose(model.encoder(x[:, perm], mask[:, perm], ctx), h,
                          atol=1e-5)
    assert torch.allclose(model.encoder(junk, mask, ctx), h, atol=1e-5)


def test_flow_learns_a_known_density():
    """
    On a toy problem with a known answer, theta ~ N(m(ctx), s^2)
    in each coordinate, training brings the loss to the entropy
    of the true density: log q is a normalized density in the
    units of theta, standardization included.
    """
    torch.manual_seed(1)
    rng  = np.random.default_rng(1)
    s    = np.array([0.1, 1.0, 10.0, 0.5, 2.0, 0.05])
    mean = np.array([1.0, -2.0, 30.0, 0.0, 5.0, 0.2])
    model = NPE(mean, 3 * s, transforms=2, hidden=(64, 64))
    opt   = torch.optim.Adam(model.parameters(), lr=3e-3)

    def draw(n):
        ctx = rng.uniform(-1, 1, (n, F.CTX_DIM))
        m   = mean + np.outer(ctx[:, 0], s)
        th  = m + s * rng.normal(size=(n, 6))
        x   = np.zeros((n, F.MAX_OBS, F.OBS_DIM))
        mask = np.zeros((n, F.MAX_OBS), dtype=bool)
        mask[:, :4] = True
        f32 = torch.float32
        return (torch.as_tensor(th, dtype=f32), torch.as_tensor(x, dtype=f32),
                torch.as_tensor(mask), torch.as_tensor(ctx, dtype=f32))

    for _ in range(800):
        th, x, mask, ctx = draw(256)
        loss = -model.log_prob(th, x, mask, ctx).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        th, x, mask, ctx = draw(20000)
        nll = -model.log_prob(th, x, mask, ctx).mean().item()
    entropy = 0.5 * 6 * np.log(2 * np.pi * np.e) + np.log(s).sum()
    assert abs(nll - entropy) < 0.1


def test_curvature_fit_recovers_a_parabola():
    """
    On points lying exactly on a + b t + c t^2, the fit returns c,
    and its error matches the spread of c over noisy copies: a
    wrong factor in either would mislead N1b about the distance.
    """
    rng = np.random.default_rng(4)
    dt  = np.tile(np.array([-0.4, -0.398, 0.0, 0.002, 0.4, 0.402]), (1, 1))
    w   = np.ones_like(dt)
    c   = 300 * F.ARCSEC
    p   = 0.01 + 0.002 * dt + c * dt**2
    out = F.curvature(dt, p, p, w)
    assert np.isclose(np.sinh(out[0, 0]), 300, rtol=1e-6)

    noisy = p + F.SIGMA * rng.normal(size=(4000, dt.shape[1]))
    fits  = np.sinh(F.curvature(np.repeat(dt, 4000, 0), noisy, noisy,
                                np.ones_like(noisy))[:, 0])
    assert np.isclose(fits.std(), 10**out[0, 2], rtol=0.05)


def test_laplace_distance_matches_the_truth(arcs):
    """
    Laplace's closed form gives rho to a fraction of a percent on
    most arcs of three nights or more: a wrong sign of the
    observer's acceleration, a missing factor 2 on the curvature or
    a wrong unit of mu would put it off by tens of percent.
    """
    ta, _ = arcs
    lap = TrainingArcs.__new__(TrainingArcs)
    lap.__dict__.update(ta.__dict__, curvature=True, laplace=True)
    for n in (3, 5, 10):
        _, _, ctx, theta, _ = lap.batch(np.arange(ta.K), n)
        ref, ok = F.ref_log_rho(ctx)
        assert ok.float().mean() > 0.95
        err = (ref - theta[:, 0])[ok].abs()
        assert err.median() < 0.005 and err.quantile(0.75) < 0.02


def test_relative_target_round_trip_and_jacobian(arcs):
    """
    external(internal(theta)) = theta, and the log Jacobian of
    the map matches a finite difference: without it log_prob would
    not be a density in ln rho, and coverage levels would be wrong.
    """
    ta, _ = arcs
    lap = TrainingArcs.__new__(TrainingArcs)
    lap.__dict__.update(ta.__dict__, curvature=True, laplace=True)
    _, _, ctx, theta, _ = lap.batch(np.arange(ta.K), 5)
    theta, ctx = theta.double(), ctx.double()
    inner, logj = NPE.internal(theta, ctx)
    assert torch.allclose(NPE.external(inner, ctx), theta, atol=1e-10)
    h = 1e-6
    up = theta.clone()
    up[:, 0] += h
    fd = (NPE.internal(up, ctx)[0][:, 0] - inner[:, 0]) / h
    ok = F.ref_log_rho(ctx)[1]
    assert torch.allclose(logj[ok], fd[ok].log(), atol=1e-4)
    assert torch.equal(logj[~ok], torch.zeros_like(logj[~ok]))
