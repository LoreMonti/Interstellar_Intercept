"""
The posterior of a short-arc orbit in PyTorch, with its
gradient: the target of the NUTS sampler (C3b).

It is the posterior of C3a (inference.classical.mcmc.
log_posterior), written again on the differentiable propagator
(dynamics.kepler_torch): same ranging coordinates

    theta = (log rho, rho_dot, ra, dec, ra_dot, dec_dot) at t0,

same likelihood (sky residuals with light time, in units of
SIGMA), same prior (uniform in rho, rho_dot and the attributable,
inside the ranging box, v_inf below V_INF_MAX), and the Jacobian
log rho of the change from rho to log rho:

    log p(theta | data) = -Q(theta) / 2 + log rho + const.

The sampler works in scaled coordinates u (see Scaling), which
bring every coordinate to order one and replace rho_dot with
rho_dot / rho. On two nights the spread of rho_dot grows about in
proportion to rho along the ridge (6 km/s at 2.8 au, 13 km/s at
6 au for benchmark object 0), a funnel that forced NUTS into tiny
steps; rho_dot / rho, a rate like the angular ones, has about the
same spread everywhere. The change adds log rho to log p:

    log p(u | data) = -Q / 2 + 2 log rho + const.
"""

import numpy as np
import torch

from isointercept.dynamics import kepler_torch
from isointercept.inference.classical.ranging import (
    LIGHT_IT,
    RHO_MAX,
    RHO_MIN,
    RHOD_MAX,
    V_INF_MAX,
)
from isointercept.observers.ground import observer_state
from isointercept.simulate.astrometry import C_LIGHT
from isointercept.simulate.cadence import SIGMA


DAY = 86400.0    # s


AU  = 1.495978707e8  # km


class Scaling:
    """
    The map between theta and the sampler's coordinates u:

        u_0 = log(rho / 1 au),
        u_1 = (rho_dot / 1 km/s) / (rho / 1 au),
        u_k = (A_k - A0_k) / scale_k,   k = 2..5,

    with A0 the attributable from a polynomial fit of the angles
    and scale the size of the posterior at fixed range:
    SIGMA / sqrt(N) for the angles, that over the arc length for
    the rates.
    """

    def __init__(self, A0, n_obs, span):
        ang = SIGMA / np.sqrt(n_obs)
        self.center = np.concatenate([[np.log(AU), 0.0], A0])
        self.scale  = np.array([1.0, 1.0, ang, ang, ang / span,
                                ang / span])

    def to_theta(self, u):
        theta = self.center + u * self.scale
        theta[:, 1] = u[:, 1] * np.exp(u[:, 0])
        return theta

    def to_u(self, theta):
        u = (theta - self.center) / self.scale
        u[:, 1] = theta[:, 1] / np.exp(u[:, 0])
        return u


class Posterior:
    """
    Log posterior of one arc and its gradient, for a batch of K
    points in the scaled coordinates u.

    mjd, ra, dec : arrays (N,), observations (MJD TDB, rad)
    t0           : float, epoch of theta (MJD TDB)
    scaling      : Scaling
    mu           : float, gravitational parameter (km^3/s^2)
    """

    def __init__(self, mjd, ra, dec, t0, scaling, mu):
        f64 = torch.float64
        self.mu  = mu
        self.N   = len(mjd)
        self.dt  = torch.as_tensor((mjd - t0) * DAY, dtype=f64)
        self.ra  = torch.as_tensor(ra,  dtype=f64)
        self.dec = torch.as_tensor(dec, dtype=f64)
        self.obs = torch.as_tensor(observer_state(mjd)[0], dtype=f64)
        R, R_dot = observer_state(np.array([t0]))
        self.R     = torch.as_tensor(R[0],     dtype=f64)
        self.R_dot = torch.as_tensor(R_dot[0], dtype=f64)
        self.center = torch.as_tensor(scaling.center, dtype=f64)
        self.scale  = torch.as_tensor(scaling.scale,  dtype=f64)

    def to_theta(self, u):
        """
        Scaling.to_theta on a tensor, differentiably.
        """
        theta = self.center + u * self.scale
        rd    = u[:, 1] * u[:, 0].exp()
        return torch.cat([theta[:, :1], rd[:, None], theta[:, 2:]],
                         dim=1)

    def states(self, theta):
        """
        Heliocentric states (K, 6) from theta (K, 6), as
        ranging.states.
        """
        rho     = theta[:, 0].exp()
        rho_dot = theta[:, 1]
        ra, dec, ra_dot, dec_dot = theta[:, 2:].T
        cd, sd = dec.cos(), dec.sin()
        ca, sa = ra.cos(),  ra.sin()
        u     = torch.stack([cd * ca,  cd * sa, sd], dim=1)
        u_ra  = torch.stack([-cd * sa, cd * ca, 0 * ra], dim=1)
        u_dec = torch.stack([-sd * ca, -sd * sa, cd], dim=1)
        r = self.R + rho[:, None] * u
        v = (self.R_dot + rho_dot[:, None] * u
             + rho[:, None] * (ra_dot[:, None] * u_ra
                               + dec_dot[:, None] * u_dec))
        return torch.cat([r, v], dim=1)

    def q(self, X):
        """
        Chi^2 of the sky residuals of K states.
        """
        return (self.residuals(X)**2).sum(dim=1)

    def residuals(self, X):
        """
        Sky residuals (K, 2N) of K states, with light time, in
        units of SIGMA (as ranging.predict and ranging.residuals).
        Raises RuntimeError if Kepler's equation fails for any.
        """
        K, N = len(X), self.N
        r0  = X[:, :3].repeat_interleave(N, dim=0)
        v0  = X[:, 3:].repeat_interleave(N, dim=0)
        dt  = self.dt.repeat(K)
        obs = self.obs.repeat(K, 1)

        tau = torch.zeros_like(dt)
        for _ in range(LIGHT_IT):
            r, _ = kepler_torch.propagate(r0, v0, dt - tau, self.mu)
            rho  = r - obs
            tau  = rho.norm(dim=1) / C_LIGHT

        ra  = torch.atan2(rho[:, 1], rho[:, 0]).reshape(K, N)
        dec = torch.asin(rho[:, 2] / rho.norm(dim=1)).reshape(K, N)

        d_ra  = torch.remainder(ra - self.ra + np.pi, 2 * np.pi) - np.pi
        d_dec = dec - self.dec
        return torch.cat([d_ra * self.dec.cos(), d_dec], dim=1) / SIGMA

    def inside(self, theta, X):
        """
        The prior support: ranging box and v_inf cut.
        """
        rho = theta[:, 0].exp()
        E   = (0.5 * (X[:, 3:]**2).sum(dim=1)
               - self.mu / X[:, :3].norm(dim=1))
        v_inf = (2 * E).clamp(min=0).sqrt()
        return ((rho > RHO_MIN) & (rho < RHO_MAX)
                & (theta[:, 1].abs() < RHOD_MAX)
                & (theta[:, 3].abs() < np.pi / 2)
                & (v_inf < V_INF_MAX))

    def log_prob_grad(self, u):
        """
        Log posterior of u (up to a constant) and its gradient at K
        points u: arrays (K,) and (K, 6). Points outside the prior,
        or where Kepler's equation fails, get -inf and a zero
        gradient; the sampler rejects them.
        """
        u     = torch.as_tensor(u, dtype=torch.float64)
        theta = self.to_theta(u)
        with torch.no_grad():
            ok = self.inside(theta, self.states(theta))
        lp   = np.full(len(u), -np.inf)
        grad = np.zeros(u.shape)
        idx  = torch.nonzero(ok).flatten()
        self._fill(u, idx, lp, grad)
        return lp, grad

    def _fill(self, u, idx, lp, grad):
        """
        Evaluate the points idx, halving the batch around an orbit
        that Kepler's equation cannot propagate (as
        ranging.residuals), which is then left at -inf.
        """
        if len(idx) == 0:
            return
        x = u[idx].clone().requires_grad_(True)
        theta = self.to_theta(x)
        try:
            val = (-0.5 * self.q(self.states(theta)) + theta[:, 0]
                   + x[:, 0])
        except RuntimeError:
            if len(idx) == 1:
                return
            half = len(idx) // 2
            self._fill(u, idx[:half], lp, grad)
            self._fill(u, idx[half:], lp, grad)
            return
        (g,) = torch.autograd.grad(val.sum(), x)
        good = torch.isfinite(val) & torch.isfinite(g).all(dim=1)
        i    = idx[good].numpy()
        lp[i]   = val[good].detach().numpy()
        grad[i] = g[good].numpy()

    def jacobian(self, u):
        """
        Residuals (K, 2N) and their Jacobian (K, 2N, 6) with
        respect to u, for K points inside the prior. Raises
        RuntimeError if Kepler's equation fails for any.
        """
        x   = torch.as_tensor(u, dtype=torch.float64).requires_grad_(True)
        res = self.residuals(self.states(self.to_theta(x)))
        J   = torch.stack([torch.autograd.grad(res[:, i].sum(), x,
                                               retain_graph=True)[0]
                           for i in range(res.shape[1])], dim=1)
        return res.detach().numpy(), J.numpy()
