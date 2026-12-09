"""
MCMC posterior of a short-arc orbit with NUTS (C3b): the
independent check of C3a.

C3a starts its chains from systematic ranging and moves along
the ridge that ranging has mapped, so if ranging missed a peak,
C3a could miss it too. C3b shares only the posterior with them
(posterior_torch, the same density as mcmc.log_posterior) and
nothing of the way it is explored:

1. Starts: N_CHAINS distances drawn uniformly in log rho over
   the whole ranging box, radial velocities uniformly in
   +-RHOD_START, and the attributable of a polynomial fit of the
   angles. No ranging grid.
2. Each start descends to the nearest peak by Levenberg-
   Marquardt on the full six coordinates, with the exact
   Jacobian of the residuals. On three nights the starts often
   find a second, lower peak (density 1e-3 to 1e-12 of the main
   one, at another distance). NUTS cannot move between peaks,
   so the chains would split by the size of each peak's basin,
   not by its weight. Each peak is therefore weighed by its
   Laplace mass, p(peak) sqrt(det Sigma) with Sigma = (J^T J)^-1,
   and peaks with less than 1/MASS_RATIO of the total are
   dropped.
3. The chains are shared among the kept peaks by mass, at least
   two each, and NUTS (inference.classical.nuts) runs from there,
   each chain's mass matrix started at its Laplace covariance and
   then adapted to its own samples. Split R-hat is computed
   within each peak, and the returned samples are drawn from the
   peaks in proportion to their Laplace mass.

NUTS follows the gradient along the curved ridge without being
told where it is, but no Hamiltonian trajectory crosses a gap
of near-zero density between two peaks: where two peaks both
hold weight, their relative weight comes from the Laplace
approximation, not from the chains.
"""

import numpy as np

from isointercept.inference.classical import nuts
from isointercept.inference.classical.mcmc import effective_size, split_rhat
from isointercept.inference.classical.posterior_torch import (
    Posterior,
    Scaling,
)
from isointercept.inference.classical.ranging import (
    RHO_MAX,
    RHO_MIN,
    starting_attributable,
)


N_CHAINS   = 16       # chains run together
N_WARM     = 500      # warm-up iterations per chain
N_KEEP     = 1000     # kept iterations per chain
RHOD_START = 50.0     # km/s: starting radial velocities within +-
N_LM       = 60       # Levenberg-Marquardt iterations of the starts
MASS_RATIO = 1000.0   # peaks with less than 1/this of the mass dropped
SAME_PEAK  = 0.02     # starts this close in log rho share a peak
PRIOR_VAR  = np.array([9.0, 400.0])  # Laplace guess: u_0, u_1
DAY        = 86400.0  # s


def descend(post, u, rng):
    """
    Levenberg-Marquardt from K starts u (K, 6) to the nearest
    peak of log p. Returns the points, their log p, and the
    Gauss-Newton matrices J^T J (K, 6, 6) there.
    """
    K   = len(u)
    lp, _ = post.log_prob_grad(u)
    lam = np.full(K, 1e-3)
    JTJ = np.repeat(np.eye(6)[None], K, axis=0)

    for _ in range(N_LM):
        ok = np.isfinite(lp)
        res, J = jacobian_safe(post, u, ok)
        JTJ[ok] = np.einsum("kni,knj->kij", J[ok], J[ok])
        grad = np.einsum("kni,kn->ki", J, res)
        grad[:, 0] -= 2.0          # d(-2 log rho)/du_0, times 1/2

        A    = JTJ + lam[:, None, None] * np.eye(6) * (
            1 + np.einsum("kii->ki", JTJ)[:, None, :])
        step = -np.linalg.solve(A, grad[:, :, None])[:, :, 0]
        step[~ok] = 0.0

        lp_new, _ = post.log_prob_grad(u + step)
        better = ok & (lp_new > lp)
        u   = np.where(better[:, None], u + step, u)
        lp  = np.where(better, lp_new, lp)
        lam = np.where(better, lam / 3, lam * 10)
        lam = np.clip(lam, 1e-9, 1e9)

    return u, lp, JTJ


def jacobian_safe(post, u, ok):
    """
    Residuals and Jacobian at the points ok, one by one where
    the batch fails; zero elsewhere.
    """
    K = len(u)
    n = 2 * post.N
    res, J = np.zeros((K, n)), np.zeros((K, n, 6))
    idx = np.flatnonzero(ok)
    try:
        res[idx], J[idx] = post.jacobian(u[idx])
    except RuntimeError:
        for i in idx:
            try:
                res[[i]], J[[i]] = post.jacobian(u[[i]])
            except RuntimeError:
                pass
    return res, J


def mcmc_nuts(mjd, ra, dec, mu, rng, n_warm=N_WARM, n_keep=N_KEEP):
    """
    NUTS posterior of one short arc, started without ranging.

    mjd, ra, dec : arrays (N,), observations (MJD TDB, rad)
    mu           : float, gravitational parameter (km^3/s^2)
    rng          : np.random.Generator
    n_warm       : int, warm-up iterations per chain
    n_keep       : int, kept iterations per chain

    Returns t0, theta, info: the epoch (MJD, the same as ranging
    uses); about N_CHAINS * n_keep samples in ranging coordinates
    (log rho, rho_dot, ra, dec, ra_dot, dec_dot); and a dict with
    the largest split R-hat and smallest effective sample size
    within any peak over the six coordinates, the divergences,
    the mean tree depth and acceptance, and the distances (km)
    and Laplace weights of the kept peaks.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    t0   = mjd[len(mjd) // 2]
    A0   = starting_attributable(mjd, ra, dec, t0)
    span = (mjd[-1] - mjd[0]) * DAY
    sc   = Scaling(A0, len(mjd), span)
    post = Posterior(mjd, ra, dec, t0, sc, mu)

    # 1. starts over the whole box, attributable from the angles
    K     = N_CHAINS
    theta = np.tile(sc.center, (K, 1))
    theta[:, 0] = rng.uniform(np.log(RHO_MIN), np.log(RHO_MAX), K)
    theta[:, 1] = rng.uniform(-RHOD_START, RHOD_START, K)
    u = sc.to_u(theta)

    # 2. down to the nearest peak, and the peaks found
    u, lp, JTJ = descend(post, u, rng)
    if not np.isfinite(lp).any():
        raise RuntimeError("no start reached the prior support")

    # Laplace covariance, with a weak prior on the two
    # coordinates the data may not fix (log rho, rho_dot / rho),
    # and Laplace mass of each peak: p(peak) sqrt(det cov)
    reg   = np.diag(np.concatenate([1 / PRIOR_VAR, np.full(4, 1e-6)]))
    Minv0 = np.linalg.inv(JTJ + reg)
    log_m = lp + 0.5 * np.linalg.slogdet(Minv0)[1]

    kept, w = sort_peaks(u, lp, log_m)

    # 3. chains on each kept peak, in proportion to its mass but
    # at least two (for R-hat), started around it
    count = np.maximum(2, np.round(w * K)).astype(int)
    while count.sum() > K:
        count[np.argmax(count)] -= 1
    group = np.repeat(np.arange(len(kept)), count)
    src   = kept[group]
    x0    = u[src].copy()
    Minv0 = Minv0[src]
    jit   = np.einsum("kij,kj->ki", np.linalg.cholesky(Minv0),
                      0.3 * rng.standard_normal(x0.shape))
    ok    = np.isfinite(post.log_prob_grad(x0 + jit)[0])
    x0[ok] += jit[ok]

    # 4. NUTS
    keep, info = nuts.sample(post.log_prob_grad, x0, Minv0, rng, n_warm,
                             n_keep)

    # R-hat within each peak, and samples drawn across peaks in
    # proportion to their mass
    rhat, ess = 1.0, np.inf
    parts     = []
    for g in range(len(kept)):
        c    = keep[group == g]
        rhat = max(rhat, *(split_rhat(c[:, :, j]) for j in range(6)))
        ess  = min(ess, *(effective_size(c[:, :, j]) for j in range(6)))
        flat = c.reshape(-1, 6)
        n    = round(w[g] * K * n_keep)
        parts.append(flat[rng.choice(len(flat), size=n,
                                     replace=n > len(flat))])
    theta = sc.to_theta(np.concatenate(parts))

    return t0, theta, {"rhat": rhat, "ess": ess,
                       "divergences": info["divergences"],
                       "depth": float(info["depth"].mean()),
                       "acceptance": float(info["acceptance"].mean()),
                       "peaks": np.exp(sc.to_theta(u[kept])[:, 0]),
                       "weights": w}


def sort_peaks(u, lp, log_m):
    """
    Group the descended starts into peaks and keep those that
    hold more than 1 / MASS_RATIO of the Laplace mass.

    u     : array (K, 6), descended starts
    lp    : array (K,), their log p
    log_m : array (K,), their log Laplace mass

    Returns kept, w: one representative start per kept peak, and
    the kept peaks' normalised masses.
    """
    order = np.argsort(-np.where(np.isfinite(lp), lp, -np.inf))
    reps  = []
    for i in order:
        if not np.isfinite(lp[i]):
            continue
        if not any(abs(u[i, 0] - u[r, 0]) < SAME_PEAK
                   and abs(lp[i] - lp[r]) < 1.0 for r in reps):
            reps.append(i)

    reps = np.array(reps)
    m    = log_m[reps]
    keep = m > m.max() - np.log(MASS_RATIO)
    w    = np.exp(m[keep] - m[keep].max())
    return reps[keep], w / w.sum()
