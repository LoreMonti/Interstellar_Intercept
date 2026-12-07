"""
MCMC posterior of a short-arc orbit (C3, gradient-free version).

The orbit at the mid-arc epoch t0 is written in the coordinates
of systematic ranging,

    theta = (log rho, rho_dot, ra, dec, ra_dot, dec_dot),

and sampled from

    log p(theta | data) = -Q(theta) / 2 + log rho + const,

with Q the chi^2 of the sky residuals and the same prior as
ranging: uniform in rho, rho_dot and the attributable, cut at
v_inf = V_INF_MAX and to the ranging box. The term log rho is
the Jacobian of the change from rho to log rho.

In these coordinates the posterior is close to Gaussian except
along (rho, rho_dot), which ranging has already mapped. So the
chains start from ranging nodes and move by adaptive
random-walk Metropolis: Gaussian proposals with the covariance
of the chains themselves, learned during warm-up and then
frozen, so that the kept samples come from a fixed Markov chain.
Some arcs have two separate peaks in rho, which no random walk
crosses: every JUMP_EVERY steps a chain moves instead by the
difference between two other chains (differential evolution),
which carries it from one peak to the other, or by the
difference between two ranging nodes, which works also for a
chain alone on its peak.
Half of the chains start from the ranging weights flattened to
the power TEMPER, wider than the posterior, so that chains that
agree after starting far apart are evidence of convergence
(split R-hat, Gelman et al.).

References: Haario, Saksman, Tamminen, Bernoulli 7, 223 (2001)
(adaptive Metropolis); ter Braak, Statistics and Computing 16,
239 (2006) (differential evolution); Gelman et al., Bayesian Data Analysis,
3rd ed., CRC Press (2013), ch. 11 (R-hat, effective sample
size).
"""

import numpy as np

from isointercept.inference.classical.ranging import (
    RHO_MAX,
    RHO_MIN,
    RHOD_MAX,
    V_INF_MAX,
    ranging,
    residuals,
    states,
)
from isointercept.observers.ground import observer_state
from isointercept.simulate.cadence import SIGMA


N_CHAINS   = 32       # chains run together (vectorized)
N_WARM     = 3000     # warm-up steps per chain, adaptation on
N_KEEP     = 10000    # kept steps per chain, adaptation off
ADAPT_EVERY = 100     # warm-up steps between covariance updates
TARGET_ACC = 0.25     # acceptance aimed at (0.234 optimal, d large)
JUMP_EVERY = 2        # one step in this many is a chain-difference jump
SHIFT_EVERY = 5       # one jump in this many uses ranging nodes instead
LP_GAP     = 10.0     # warm-up: chains this far below the median log
                      # density sit on a negligible peak, restarted
TEMPER     = 0.1      # power of the ranging weights, wide starts
RHAT_MAX   = 1.01     # convergence: split R-hat below this
DAY        = 86400.0  # s


# --- Diagnostics ---


def split_rhat(chains):
    """
    Split R-hat of one parameter: each chain is cut in two
    halves, and the spread between half-chain means is compared
    with the spread within them. Close to 1 when all chains
    sample the same distribution; above 1.01 means not yet.

    chains : array (M, T), M chains of T steps

    Returns rhat: float.
    """
    T    = chains.shape[1]
    half = T // 2
    x    = np.concatenate([chains[:, :half], chains[:, half:2 * half]])

    n     = x.shape[1]
    means = x.mean(axis=1)
    W     = x.var(axis=1, ddof=1).mean()            # within chains
    B     = n * means.var(ddof=1)                   # between chains
    var   = (n - 1) / n * W + B / n

    return np.sqrt(var / W)


def effective_size(chains):
    """
    Effective sample size of one parameter over all chains: the
    number of independent draws worth the same, from the
    autocorrelation summed up to its first negative pair
    (Geyer's initial positive sequence).

    chains : array (M, T)

    Returns ess: float.
    """
    M, T = chains.shape
    x    = chains - chains.mean(axis=1, keepdims=True)

    # autocorrelation of each chain by FFT, averaged over chains
    f   = np.fft.rfft(x, n=2 * T, axis=1)
    acf = np.fft.irfft(f * np.conj(f), axis=1)[:, :T].mean(axis=0)
    rho = acf / acf[0]

    # sum pairs rho[2k] + rho[2k+1] while they stay positive
    tau = -1.0
    for k in range(0, T - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        tau += 2 * pair

    return M * T / tau


# --- Sampler ---


def adaptive_metropolis(log_prob, x0, cov0, rng, n_warm, n_keep,
                        shifts=None):
    """
    Random-walk Metropolis for M chains at once, with the
    proposal covariance adapted during warm-up.

    Proposal: x' = x + s L z, z ~ N(0, I), L L^T = C. Every
    ADAPT_EVERY warm-up steps C becomes the covariance of the
    second half of the warm-up so far (all chains pooled), and
    the scale s is pushed towards TARGET_ACC acceptance. After
    warm-up C and s are frozen.

    A chain alone on a negligible peak could stay there for good,
    with no other chain to jump with. So in the first half of the
    warm-up, after each window, a chain whose mean log density is
    more than LP_GAP below the median of the chains restarts from
    one of the others (outlier removal, as in the DREAM sampler).
    A peak as wide as the main one and e^-10 as high holds less
    than 1e-4 of the mass.

    Every JUMP_EVERY steps the proposal is x' = x + x_a - x_b,
    plus a tiny random step, with a and b two different chains of
    the other half of the set. Only one half moves at a time, so
    the chains it borrows from are fixed and the proposal is
    symmetric. If shifts is given, one jump in SHIFT_EVERY is
    x' = x + shifts(M) instead.

    log_prob : function, array (M, d) -> array (M,), log density
               up to a constant (-inf outside the support)
    x0       : array (M, d), starting points (finite log_prob)
    cov0     : array (d, d), starting proposal covariance
    rng      : np.random.Generator
    n_warm   : int, warm-up steps
    n_keep   : int, kept steps
    shifts   : function, int M -> array (M, d) of random
               displacements, with a distribution symmetric about
               zero that does not depend on x

    Returns samples, acc: array (M, n_keep, d), the kept states,
    and the acceptance rate of the random-walk steps after
    warm-up.
    """
    M, d = x0.shape
    x    = x0.copy()
    lp   = log_prob(x)

    # scale the covariance by its diagonal before Cholesky: the
    # parameters differ by up to 12 orders of magnitude
    scale = 2.38 / np.sqrt(d)
    cov   = cov0
    warm  = np.zeros((n_warm, M, d))
    keep  = np.zeros((M, n_keep, d))
    n_acc = 0

    def cholesky(c):
        sd = np.sqrt(np.diag(c))
        corr = c / np.outer(sd, sd) + 1e-10 * np.eye(d)
        return sd[:, None] * np.linalg.cholesky(corr)

    L = cholesky(cov)
    acc_window = 0
    lp_window  = np.zeros(M)
    walks = ADAPT_EVERY - ADAPT_EVERY // JUMP_EVERY   # per window

    def metropolis(prop, move):
        """Accept or reject prop for the chains in move."""
        lp_prop = log_prob(prop)

        # a proposal of zero probability is never taken; one of
        # positive probability always beats a current point of zero
        diff   = np.full(len(move), -np.inf)
        finite = np.isfinite(lp_prop)
        diff[finite] = lp_prop[finite] - lp[move][finite]
        accept = np.log(rng.uniform(size=len(move))) < diff
        x[move[accept]]  = prop[accept]
        lp[move[accept]] = lp_prop[accept]
        return accept.sum()

    half   = M // 2
    groups = [(np.arange(half), half, M - half),     # movers, and the
              (np.arange(half, M), 0, half)]         # others' first, count
    n_walk = 0

    for t in range(n_warm + n_keep):
        step = scale * np.einsum("mj,ij->mi", rng.normal(size=(M, d)), L)
        jump = t % JUMP_EVERY == 0
        hits = 0
        if jump and shifts is not None and t // JUMP_EVERY % SHIFT_EVERY == 1:
            metropolis(x + shifts(M) + 1e-3 * step, np.arange(M))
        elif jump:
            for move, first, count in groups:
                a = rng.integers(count, size=len(move))
                b = (a + rng.integers(1, count, size=len(move))) % count
                metropolis(x[move] + x[first + a] - x[first + b]
                           + 1e-3 * step[move], move)
        else:
            hits = metropolis(x + step, np.arange(M))

        if t < n_warm:
            warm[t]     = x
            acc_window += hits
            lp_window  += lp / ADAPT_EVERY

            if (t + 1) % ADAPT_EVERY == 0:
                rate  = acc_window / (M * walks)
                scale = scale * np.exp(rate - TARGET_ACC)
                acc_window = 0

                low = lp_window < np.median(lp_window) - LP_GAP
                if t < n_warm // 2 and np.any(low):
                    new     = rng.choice(np.flatnonzero(~low), low.sum())
                    x[low]  = x[new]
                    lp[low] = lp[new]
                lp_window = np.zeros(M)

                pooled = warm[(t + 1) // 2:t + 1].reshape(-1, d)
                cov    = np.cov(pooled, rowvar=False)
                L      = cholesky(cov)
        else:
            keep[:, t - n_warm] = x
            n_acc  += hits
            n_walk += not jump

    return keep, n_acc / (M * n_walk)


# --- Posterior of an orbit ---


def log_posterior(theta, R, R_dot, t0, mjd, ra, dec, mu):
    """
    Log posterior of orbits in ranging coordinates, up to a
    constant: -Q/2 + log rho, -inf outside the prior.

    theta : array (M, 6), (log rho, rho_dot, ra, dec, ra_dot,
            dec_dot) at t0 (km, km/s, rad, rad/s)
    (other arguments as in ranging.residuals)

    Returns lp: array (M,).
    """
    rho     = np.exp(theta[:, 0])
    rho_dot = theta[:, 1]
    A       = theta[:, 2:]
    lp      = np.full(len(theta), -np.inf)

    # prior: the ranging box and the v_inf cut
    inside = ((rho > RHO_MIN) & (rho < RHO_MAX)
              & (np.abs(rho_dot) < RHOD_MAX)
              & (np.abs(A[:, 1]) < np.pi / 2))
    X      = states(A, rho, rho_dot, R, R_dot)
    E      = (0.5 * np.sum(X[:, 3:]**2, axis=1)
              - mu / np.linalg.norm(X[:, :3], axis=1))
    inside &= np.sqrt(np.maximum(2 * E, 0)) < V_INF_MAX

    ok = np.flatnonzero(inside)
    if len(ok) == 0:
        return lp

    res = residuals(A[ok], rho[ok], rho_dot[ok], R, R_dot, t0, mjd, ra,
                    dec, mu)
    Q   = np.sum(res**2, axis=1)

    lp[ok] = -0.5 * Q + theta[ok, 0]
    return lp


def mcmc(mjd, ra, dec, mu, rng, n_warm=N_WARM, n_keep=N_KEEP):
    """
    MCMC posterior of one short arc.

    On short arcs the posterior is a thin, curved ridge: as rho
    changes, the best rho_dot and attributable move along a
    curve, and a random walk with one fixed covariance cannot
    follow it (in plain ranging coordinates the chains stayed
    where they started, split R-hat 4.8). Ranging has mapped
    that ridge: at each distance the mean rho_dot* and A* of the
    posterior, the spread sigma of rho_dot and the slope
    s = dA/drho_dot. So the chains move in

        phi = (log rho, z, dA),
        rho_dot = rho_dot*(log rho) + sigma(log rho) z,
        A       = A*(log rho) + s(log rho) sigma z + dA,

    interpolated linearly in log rho. In phi the ridge is
    straight and equally wide everywhere (on two nights sigma
    grows tenfold with rho). The map is triangular and its
    Jacobian is sigma(log rho), which multiplies the density.

    1. Systematic ranging gives the nodes, their weights and the
       ridge.
    2. Half of the chains start at nodes drawn by weight, half
       by weight^TEMPER (wider). The starting covariance is the
       weighted covariance of the nodes in phi plus, for dA, the
       spread of the
       attributable at fixed range, a fraction of SIGMA.
    3. Adaptive Metropolis on log_posterior, in phi.

    mjd, ra, dec : arrays (N,), observations (MJD TDB, rad)
    mu           : float, gravitational parameter (km^3/s^2)
    rng          : np.random.Generator
    n_warm       : int, warm-up steps per chain
    n_keep       : int, kept steps per chain

    Returns t0, theta, X, info: the epoch (MJD); samples
    (N_CHAINS * n_keep, 6) in ranging coordinates (log rho,
    rho_dot, ra, dec, ra_dot, dec_dot) and their states (km,
    km/s); and a dict with the acceptance rate, the largest
    split R-hat and the smallest effective sample size over the
    six sampled coordinates.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    ra  = np.asarray(ra,  dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)

    # 1. ranging and its ridge
    t0, rho, rho_dot, w, X, _, ridge = ranging(mjd, ra, dec, mu)
    R, R_dot = (s[0] for s in observer_state(np.array([t0])))

    axis = ridge["log_rho"]

    curves = np.column_stack([ridge["rho_dot"], ridge["sigma"],
                              ridge["A"], ridge["slope"]])

    def on_ridge(log_rho):
        c = np.column_stack([np.interp(log_rho, axis, c)
                             for c in curves.T])
        return c[:, 0], c[:, 1], c[:, 2:6], c[:, 6:]

    def to_theta(phi):
        rd, sig, A, s = on_ridge(phi[:, 0])
        d_rd = sig * phi[:, 1]
        return np.column_stack([phi[:, 0], rd + d_rd,
                                A + s * d_rd[:, None] + phi[:, 2:]])

    def to_phi(theta):
        rd, sig, A, s = on_ridge(theta[:, 0])
        d_rd = theta[:, 1] - rd
        return np.column_stack([theta[:, 0], d_rd / sig,
                                theta[:, 2:] - A - s * d_rd[:, None]])

    # the nodes in phi; their ra on one branch with the ridge
    A_nodes = ranging_attributables(X, R, R_dot)
    A_nodes[:, 0] = (ridge["A"][0, 0]
                     + np.mod(A_nodes[:, 0] - ridge["A"][0, 0] + np.pi,
                              2 * np.pi) - np.pi)
    nodes = to_phi(np.column_stack([np.log(rho), rho_dot, A_nodes]))

    # 2. starting points: by weight, and by flattened weight
    w_wide = w**TEMPER
    w_wide = w_wide / w_wide.sum()
    half   = N_CHAINS // 2
    pick   = np.concatenate([
        rng.choice(len(w), size=half, p=w),
        rng.choice(len(w), size=N_CHAINS - half, p=w_wide),
    ])
    x0 = nodes[pick]

    mean = w @ nodes
    cov0 = np.einsum("ki,kj,k->ij", nodes - mean, nodes - mean, w)

    # add the spread of A at fixed range, which the nodes do not
    # have: angles ~ SIGMA / sqrt(N), rates ~ that
    # over the arc length
    span = (mjd[-1] - mjd[0]) * DAY
    sig  = SIGMA / np.sqrt(len(mjd))
    cov0 = cov0 + np.diag([0, 0,
                           sig**2, sig**2,
                           (sig / span)**2, (sig / span)**2])

    # 3. sampling in phi
    def log_prob(phi):
        return (log_posterior(to_theta(phi), R, R_dot, t0, mjd, ra,
                              dec, mu)
                + np.log(np.interp(phi[:, 0], axis, ridge["sigma"])))

    # jumps between two nodes drawn from the same distribution, so
    # symmetric; sqrt(w) visits the small peaks more often
    p_jump = np.sqrt(w) / np.sqrt(w).sum()

    def shifts(m):
        i, j = rng.choice(len(w), size=(2, m), p=p_jump)
        return nodes[i] - nodes[j]

    keep, acc = adaptive_metropolis(log_prob, x0, cov0, rng,
                                    n_warm, n_keep, shifts)

    rhat = max(split_rhat(keep[:, :, j]) for j in range(6))
    ess  = min(effective_size(keep[:, :, j]) for j in range(6))

    theta = to_theta(keep.reshape(-1, 6))
    X     = states(theta[:, 2:], np.exp(theta[:, 0]), theta[:, 1],
                   R, R_dot)

    return t0, theta, X, {"acceptance": acc, "rhat": rhat, "ess": ess}


def ranging_attributables(X, R, R_dot):
    """
    Attributables of many states seen from (R, R_dot): the
    batched inverse of ranging.states.

    X : array (K, 6), states (km, km/s)

    Returns A: array (K, 4), (ra, dec, ra_dot, dec_dot).
    """
    rho_vec = X[:, :3] - R
    rho     = np.linalg.norm(rho_vec, axis=1)
    u       = rho_vec / rho[:, None]
    ra      = np.arctan2(u[:, 1], u[:, 0])
    dec     = np.arcsin(u[:, 2])
    rho_dot = np.sum(u * (X[:, 3:] - R_dot), axis=1)

    w = (X[:, 3:] - R_dot - rho_dot[:, None] * u) / rho[:, None]
    cos_d, sin_d = np.cos(dec), np.sin(dec)
    cos_a, sin_a = np.cos(ra),  np.sin(ra)
    u_ra  = np.stack([-cos_d * sin_a, cos_d * cos_a, 0 * ra], axis=1)
    u_dec = np.stack([-sin_d * cos_a, -sin_d * sin_a, cos_d], axis=1)

    ra_dot  = np.sum(w * u_ra, axis=1) / cos_d**2
    dec_dot = np.sum(w * u_dec, axis=1)

    return np.column_stack([ra, dec, ra_dot, dec_dot])
