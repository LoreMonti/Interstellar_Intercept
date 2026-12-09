"""
Tests of the differentiable propagator (dynamics.kepler_torch):
same values as the NumPy propagator, and gradients that match
finite differences, also across the Taylor branch of the
Stumpff functions and through perihelion.
"""

import numpy as np
import torch

from isointercept.dynamics import kepler, kepler_torch


AU    = 1.495978707e8       # km
MU    = 1.32712440018e11    # km^3/s^2
DAY   = 86400.0             # s


def random_states(rng, n):
    """
    Random states from 0.1 to 30 au and 1 to 90 km/s, as in
    test_kepler: ellipses and hyperbolas in every direction.
    """
    r0 = rng.normal(size=(n, 3))
    v0 = rng.normal(size=(n, 3))
    r0 = r0 / np.linalg.norm(r0, axis=1)[:, None]
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    r0 = r0 * rng.uniform(0.1, 30, n)[:, None] * AU
    v0 = v0 * rng.uniform(1, 90, n)[:, None]
    return r0, v0


def torch_propagate(r0, v0, dt):
    """
    The torch propagator on NumPy arrays, as NumPy arrays.
    """
    r, v = kepler_torch.propagate(torch.as_tensor(r0),
                                  torch.as_tensor(v0),
                                  torch.as_tensor(dt), MU)
    return r.detach().numpy(), v.detach().numpy()


def test_values_match_numpy():
    """
    On 20 000 random orbits over +-10 years the torch values
    equal the NumPy ones to round-off: the two share the root
    chi, and the Newton step added for the gradient moves it only
    by F / r, which is round-off (largest 5e-12 relative).
    """
    rng    = np.random.default_rng(4)
    r0, v0 = random_states(rng, 20000)
    dt     = rng.uniform(-3.2e8, 3.2e8, 20000)

    r_np, v_np = kepler.propagate(r0, v0, dt, MU)
    r_t,  v_t  = torch_propagate(r0, v0, dt)

    err_r = np.linalg.norm(r_t - r_np, axis=1) / np.linalg.norm(r_np, axis=1)
    err_v = np.linalg.norm(v_t - v_np, axis=1) / np.linalg.norm(v_np, axis=1)
    assert err_r.max() < 1e-11
    assert err_v.max() < 1e-11


def jacobian_error(r0, v0, dt):
    """
    Largest relative difference between the autograd Jacobian
    of (r, v) with respect to (r0, v0, dt) and central finite
    differences, column by column. Steps are 1e-6 of the scale
    of each input (km, km/s, s), so that round-off and the
    second-order error both stay near 1e-9.
    """
    x0 = np.concatenate([r0, v0, dt[:, None]], axis=1)   # (N, 7)
    h  = 1e-6 * np.concatenate([
        np.repeat(np.linalg.norm(r0, axis=1)[:, None], 3, axis=1),
        np.repeat(np.linalg.norm(v0, axis=1)[:, None], 3, axis=1),
        np.abs(dt)[:, None]], axis=1)

    def out(x):
        r, v = kepler_torch.propagate(x[:, :3], x[:, 3:6], x[:, 6], MU)
        return torch.cat([r, v], dim=1)                  # (N, 6)

    x   = torch.as_tensor(x0).requires_grad_(True)
    y   = out(x)
    jac = np.stack([torch.autograd.grad(y[:, i].sum(), x,
                                        retain_graph=True)[0].numpy()
                    for i in range(6)], axis=1)          # (N, 6, 7)

    worst = 0.0
    with torch.no_grad():
        for j in range(7):
            step       = np.zeros_like(x0)
            step[:, j] = h[:, j]
            plus  = out(torch.as_tensor(x0 + step)).numpy()
            minus = out(torch.as_tensor(x0 - step)).numpy()
            fd    = (plus - minus) / (2 * h[:, j])[:, None]
            col   = jac[:, :, j]
            # in natural units: output block size per input scale.
            # A column that is nearly zero (dv/dr0 over one hour)
            # cannot be compared with itself: finite differences
            # leave a round-off of 1e-10 of the output there
            for blk in (slice(0, 3), slice(3, 6)):
                y_scale = np.linalg.norm(plus[:, blk], axis=1)
                scale   = y_scale / (h[:, j] * 1e6)
                diff    = np.linalg.norm(col[:, blk] - fd[:, blk], axis=1)
                worst   = max(worst, (diff / scale).max())
    return worst


def test_gradient_matches_finite_differences():
    """
    The implicit-function gradient of chi, carried through f, g,
    f_dot and g_dot, agrees with finite differences on random
    orbits over +-100 days. A missing term of dchi/dx (say,
    forgetting that F depends on alpha) would show as an error
    of order one, not 1e-6.
    """
    rng    = np.random.default_rng(5)
    r0, v0 = random_states(rng, 500)
    dt     = rng.uniform(-100, 100, 500) * DAY
    assert jacobian_error(r0, v0, dt) < 1e-5


def test_gradient_on_short_arcs_and_through_perihelion():
    """
    Short times put z = alpha chi^2 inside the Taylor branch of
    the Stumpff functions (|z| < 1e-2), and a hyperbola
    propagated across perihelion has small r = dF/dchi in the
    implicit derivative: both are where a sloppy gradient breaks.
    """
    rng    = np.random.default_rng(6)
    r0, v0 = random_states(rng, 200)
    dt     = rng.uniform(-1, 1, 200) * 3600.0
    assert jacobian_error(r0, v0, dt) < 1e-5

    # inbound hyperbola at 1 au, 43 km/s, crossing perihelion
    r0 = np.array([[AU, 0.0, 0.0]] * 4)
    v0 = np.array([[-40.0, 15.0, 5.0]] * 4)
    dt = np.array([20.0, 40.0, 60.0, 90.0]) * DAY
    r, _ = kepler.propagate(r0, v0, dt, MU)
    assert 2 / AU - np.sum(v0[0]**2) / MU < 0                 # hyperbola
    assert np.linalg.norm(r, axis=1).min() < 0.5 * AU         # passed close
    assert jacobian_error(r0, v0, dt) < 1e-5
