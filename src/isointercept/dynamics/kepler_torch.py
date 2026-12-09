"""
Differentiable two-body propagation in PyTorch, for samplers
that need the gradient of the posterior (NUTS, C3b).

The value comes from the NumPy solver of dynamics.kepler: chi is
the root of the universal Kepler equation F(chi, x) = 0, where x
stands for (r0, v0, dt). Differentiating the iterations would be
slow and would follow the path of the solver, not the root. The
implicit function theorem gives the derivative of the root
directly,

    dchi/dx = -(dF/dx) / (dF/dchi),    dF/dchi = r > 0,

and one Newton step taken from the converged root with r held
constant,

    chi = chi* - F(chi*, x) / r(chi*),

leaves the value unchanged (F(chi*) = 0 to round-off) while its
gradient is exactly the one above. Everything after chi (the
Lagrange coefficients f, g, f_dot, g_dot) is ordinary torch code.
Only first derivatives are exact, which is all NUTS needs.
"""

import torch

from isointercept.dynamics.kepler import SMALL_Z, solve_universal_kepler


# --- Stumpff functions ---


def _branches(z):
    """
    Masks of the ellipse, hyperbola and Taylor regions, and
    |z| clamped away from zero, so that no branch of torch.where
    produces inf or NaN (whose gradient would leak through the
    mask as NaN).
    """
    pos = z > SMALL_Z
    neg = z < -SMALL_Z
    a   = torch.where(pos | neg, z.abs(), torch.ones_like(z))
    return pos, neg, a


def stumpff_c(z):
    """
    C(z) = (1 - cos sqrt z) / z, cosh for z < 0, Taylor series
    for |z| < SMALL_Z; as dynamics.kepler.stumpff_c.
    """
    pos, neg, a = _branches(z)
    s      = a.sqrt()
    taylor = (1 / 2 - z / 24 + z**2 / 720 - z**3 / 40320
              + z**4 / 3628800)
    c_pos  = (1 - torch.cos(s)) / a
    c_neg  = (torch.cosh(s) - 1) / a
    return torch.where(pos, c_pos, torch.where(neg, c_neg, taylor))


def stumpff_s(z):
    """
    S(z) = (sqrt z - sin sqrt z) / (sqrt z)^3, sinh for z < 0,
    Taylor series for |z| < SMALL_Z; as dynamics.kepler.stumpff_s.
    """
    pos, neg, a = _branches(z)
    s      = a.sqrt()
    taylor = (1 / 6 - z / 120 + z**2 / 5040 - z**3 / 362880
              + z**4 / 39916800)
    s_pos  = (s - torch.sin(s)) / s**3
    s_neg  = (torch.sinh(s) - s) / s**3
    return torch.where(pos, s_pos, torch.where(neg, s_neg, taylor))


# --- Propagation ---


def propagate(r0, v0, dt, mu):
    """
    Propagate a two-body orbit, differentiably in r0, v0 and dt.

    r0 : tensor (N, 3), initial positions (km), float64
    v0 : tensor (N, 3), initial velocities (km/s), float64
    dt : tensor (N,), times of flight (s), may be negative
    mu : float, gravitational parameter (km^3/s^2)

    Returns r, v: tensors (N, 3), final positions (km) and
    velocities (km/s).
    """
    sq_mu   = mu**0.5
    r0_norm = r0.norm(dim=1)
    vr0     = (r0 * v0).sum(dim=1) / r0_norm
    alpha   = 2 / r0_norm - (v0 * v0).sum(dim=1) / mu

    # the root, found without gradient by the NumPy solver
    chi_star = torch.as_tensor(solve_universal_kepler(
        *(x.detach().cpu().numpy() for x in (r0_norm, vr0, alpha, dt)),
        mu), dtype=r0.dtype, device=r0.device)

    def kepler_f(chi):
        z = alpha * chi**2
        C = stumpff_c(z)
        S = stumpff_s(z)
        F = (r0_norm * vr0 / sq_mu * chi**2 * C
             + (1 - alpha * r0_norm) * chi**3 * S
             + r0_norm * chi
             - sq_mu * dt)
        r = (r0_norm * vr0 / sq_mu * chi * (1 - z * S)
             + (1 - alpha * r0_norm) * chi**2 * C
             + r0_norm)
        return F, r

    # one Newton step from the root: the value of chi stays,
    # its gradient becomes -(dF/dx) / r (implicit function)
    F, r_star = kepler_f(chi_star)
    chi = chi_star - F / r_star.detach()

    z = alpha * chi**2
    C = stumpff_c(z)
    S = stumpff_s(z)

    f = 1 - chi**2 / r0_norm * C
    g = dt - chi**3 / sq_mu * S

    r      = f[:, None] * r0 + g[:, None] * v0
    r_norm = r.norm(dim=1)

    f_dot = sq_mu / (r_norm * r0_norm) * chi * (z * S - 1)
    g_dot = 1 - chi**2 / r_norm * C

    v = f_dot[:, None] * r0 + g_dot[:, None] * v0

    return r, v

