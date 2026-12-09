"""
The No-U-Turn Sampler, run on K chains at once (C3b).

Hamiltonian Monte Carlo moves a point x with a momentum p under
H(x, p) = -log p(x) + p^T M^-1 p / 2, by leapfrog steps

    p <- p + (eps/2) grad log p(x),
    x <- x + eps M^-1 p,
    p <- p + (eps/2) grad log p(x),

which follow the gradient, so a trajectory can cross a long
posterior in one iteration where a random walk would need
thousands of steps. NUTS chooses the length of each trajectory
itself: it doubles it, forward or backward in time at random,
until the two ends start to come back towards each other (the
U-turn), and draws the next point from the whole trajectory with
probability exp(-H) (the multinomial variant).

The K chains are advanced in lockstep: each doubling makes the
same number of leapfrog steps for every chain, so the posterior
is evaluated on all K points at once, and a chain whose tree has
already stopped simply ignores the rest. Each chain has its own
step size and mass matrix, so that chains on different peaks of
the posterior adapt to their own peak.

Warm-up follows Stan: step size by dual averaging towards a mean
acceptance TARGET, and a dense mass matrix M^-1 equal to the
chain's own covariance, estimated in windows of doubling length.

References: Hoffman, Gelman, J. Mach. Learn. Res. 15, 1593
(2014) (NUTS, dual averaging); Betancourt, A conceptual
introduction to Hamiltonian Monte Carlo, arXiv:1701.02434 (2017)
(multinomial sampling, generalized U-turn criterion).
"""

import numpy as np


TARGET     = 0.8      # mean acceptance aimed at during warm-up
MAX_DEPTH  = 8        # largest tree: 2^8 leapfrog steps
DIVERGENCE = 1000.0   # energy error that ends a trajectory
INIT_BUF   = 75       # warm-up: step size only, before the metric
TERM_BUF   = 50       # warm-up: step size only, after the metric
WINDOW     = 25       # first metric window; each next one doubles
SHRINK     = 5.0      # weight of the prior guess in a new metric
GAMMA, T0, KAPPA = 0.05, 10.0, 0.75   # dual-averaging constants


# --- Trajectories ---


class Point:
    """
    Positions, momenta, log densities and gradients of K chains.
    """

    def __init__(self, x, p, lp, g):
        self.x, self.p, self.lp, self.g = x, p, lp, g

    def where(self, mask, other):
        """
        This point where mask is True, other elsewhere.
        """
        m1, m2 = mask[:, None], mask
        return Point(np.where(m1, self.x, other.x),
                     np.where(m1, self.p, other.p),
                     np.where(m2, self.lp, other.lp),
                     np.where(m1, self.g, other.g))


def kinetic(p, Minv):
    return 0.5 * np.einsum("ki,kij,kj->k", p, Minv, p)


def leapfrog(pt, step, Minv, log_prob_grad):
    """
    One leapfrog step of size step (K,), negative to go back.
    """
    p = pt.p + 0.5 * step[:, None] * pt.g
    x = pt.x + step[:, None] * np.einsum("kij,kj->ki", Minv, p)
    lp, g = safe(log_prob_grad, x)
    p = p + 0.5 * step[:, None] * g
    return Point(x, p, lp, g)


def safe(log_prob_grad, x):
    """
    log_prob_grad with NaN or infinite values (a trajectory that
    has run off to infinity) turned into log p = -inf, gradient 0.
    """
    with np.errstate(all="ignore"):
        lp, g = log_prob_grad(x)
    bad = ~(np.isfinite(lp) & np.isfinite(g).all(axis=1))
    lp  = np.where(bad, -np.inf, lp)
    g   = np.where(bad[:, None], 0.0, g)
    return lp, g


def no_u_turn(p_a, p_b, rho, Minv):
    """
    True while the trajectory from a to b still extends: the
    summed momentum rho points forward at both ends.
    """
    return ((np.einsum("ki,kij,kj->k", rho, Minv, p_a) > 0)
            & (np.einsum("ki,kij,kj->k", rho, Minv, p_b) > 0))


class Tree:
    """
    A subtree of 2^depth points of each chain: its first and last
    points in the order built, the proposal drawn from it, log of
    the summed weight exp(-H + H0), summed momentum, whether it
    must stop, whether it diverged, and acceptance statistics for warm-up.
    """

    def __init__(self, first, last, prop, logw, rho, stop, div, acc, n):
        self.first, self.last, self.prop = first, last, prop
        self.logw, self.rho, self.stop = logw, rho, stop
        self.div, self.acc, self.n = div, acc, n


def build(end, direction, depth, step, Minv, H0, log_prob_grad, rng):
    """
    Build a subtree of 2^depth leapfrog steps from end, in
    direction (K,) = +1 or -1, by recursive doubling.
    """
    if depth == 0:
        new = leapfrog(end, direction * step, Minv, log_prob_grad)
        with np.errstate(invalid="ignore", over="ignore"):
            H  = -new.lp + kinetic(new.p, Minv)
            dH = np.where(np.isfinite(H), H - H0, np.inf)
        acc = np.exp(np.minimum(0, -dH))
        div = dH > DIVERGENCE
        return Tree(new, new, new, -dH, new.p, div, div, acc,
                    np.ones(len(H0)))

    a = build(end, direction, depth - 1, step, Minv, H0, log_prob_grad,
              rng)
    b = build(a.last, direction, depth - 1, step, Minv, H0,
              log_prob_grad, rng)

    logw = np.logaddexp(a.logw, b.logw)
    with np.errstate(invalid="ignore"):
        take = np.log(rng.random(len(H0))) < b.logw - logw
    prop = b.prop.where(take, a.prop)
    rho  = a.rho + b.rho

    # the whole subtree, and its two halves joined across the
    # middle (Stan's extra checks), must not turn back
    turn = ~(no_u_turn(a.first.p, b.last.p, rho, Minv)
             & no_u_turn(a.first.p, b.first.p, a.rho + b.first.p, Minv)
             & no_u_turn(a.last.p, b.last.p, a.last.p + b.rho, Minv))
    stop = a.stop | b.stop | turn

    joined = Tree(a.first, b.last, prop, logw, rho, stop,
                  a.div | b.div, a.acc + b.acc, a.n + b.n)

    # a chain whose first half stopped keeps that half alone
    keep_a = a.stop
    return Tree(joined.first,
                a.last.where(keep_a, joined.last),
                a.prop.where(keep_a, joined.prop),
                np.where(keep_a, a.logw, logw),
                np.where(keep_a[:, None], a.rho, rho),
                np.where(keep_a, True, stop),
                np.where(keep_a, a.div, joined.div),
                np.where(keep_a, a.acc, joined.acc),
                np.where(keep_a, a.n, joined.n))


def nuts_step(pt, step, Minv, chol_M, log_prob_grad, rng):
    """
    One NUTS iteration for K chains.

    pt     : Point, current state (its p is ignored)
    step   : array (K,), step sizes
    Minv   : array (K, d, d), inverse mass matrices
    chol_M : array (K, d, d), Cholesky factors of M

    Returns the new Point, mean acceptance (K,), tree depth (K,)
    and divergence flags (K,).
    """
    K, d = pt.x.shape
    p    = np.einsum("kij,kj->ki", chol_M, rng.standard_normal((K, d)))
    cur  = Point(pt.x, p, pt.lp, pt.g)
    H0   = -cur.lp + kinetic(p, Minv)

    left, right, prop = cur, cur, cur
    logw  = np.zeros(K)
    rho   = p.copy()
    done  = np.zeros(K, dtype=bool)
    acc   = np.zeros(K)
    n     = np.zeros(K)
    depth = np.zeros(K, dtype=int)
    div   = np.zeros(K, dtype=bool)

    for j in range(MAX_DEPTH):
        direction = np.where(rng.random(K) < 0.5, -1.0, 1.0)
        fwd = direction > 0
        end = right.where(fwd, left)
        sub = build(end, direction, j, step, Minv, H0, log_prob_grad,
                    rng)

        live = ~done
        acc  = np.where(live, acc + sub.acc, acc)
        n    = np.where(live, n + sub.n, n)
        div  |= live & sub.div
        depth = np.where(live, j + 1, depth)

        grow = live & ~sub.stop
        # biased progressive sampling: favour the new half
        with np.errstate(invalid="ignore"):
            take = grow & (np.log(rng.random(K)) < sub.logw - logw)
        prop = sub.prop.where(take, prop)
        logw = np.where(grow, np.logaddexp(logw, sub.logw), logw)
        rho  = np.where(grow[:, None], rho + sub.rho, rho)
        right = sub.last.where(grow & fwd, right)
        left  = sub.last.where(grow & ~fwd, left)

        done |= live & sub.stop
        done |= grow & ~no_u_turn(left.p, right.p, rho, Minv)
        if done.all():
            break

    return prop, acc / np.maximum(n, 1), depth, div


# --- Warm-up and sampling ---


def metric(Minv):
    """
    Cholesky factors of M = (M^-1)^-1, for drawing momenta.
    """
    return np.linalg.cholesky(np.linalg.inv(Minv))


def first_step(pt, Minv, log_prob_grad, rng):
    """
    A starting step size per chain: halve or double from 0.1
    until one leapfrog step's acceptance crosses 1/2.
    """
    K, d  = pt.x.shape
    chol  = metric(Minv)
    step  = np.full(K, 0.1)
    for _ in range(30):
        p   = np.einsum("kij,kj->ki", chol, rng.standard_normal((K, d)))
        cur = Point(pt.x, p, pt.lp, pt.g)
        new = leapfrog(cur, step, Minv, log_prob_grad)
        with np.errstate(invalid="ignore"):
            dH = ((-new.lp + kinetic(new.p, Minv))
                  - (-cur.lp + kinetic(p, Minv)))
        ok = np.isfinite(dH) & (dH < np.log(2))
        step = np.where(ok, step * 2, step / 2)
        if not ok.any() and (step < 1e-8).all():
            break
    return step / 2


def windows(n_warm):
    """
    Ends of the metric windows of the warm-up, Stan-style: after
    INIT_BUF iterations, windows of WINDOW, 2 WINDOW, ..., the
    last one stretched to TERM_BUF before the end.
    """
    ends, start, size = [], INIT_BUF, WINDOW
    last = n_warm - TERM_BUF
    while start + size < last:
        nxt = start + size
        if nxt + 2 * size > last:
            nxt = last
        ends.append(nxt)
        start, size = nxt, 2 * size
    return ends, INIT_BUF


def sample(log_prob_grad, x0, Minv0, rng, n_warm, n_keep):
    """
    NUTS on K chains.

    log_prob_grad : function, x (K, d) -> (log p (K,), gradient
                    (K, d)); -inf where x is not allowed
    x0            : array (K, d), starting points (finite log p)
    Minv0         : array (K, d, d), starting inverse mass
                    matrices (a guess of each chain's covariance)
    rng           : np.random.Generator
    n_warm        : int, warm-up iterations (adaptation on)
    n_keep        : int, kept iterations

    Returns keep, info: samples (K, n_keep, d) and a dict with
    the step sizes, mean acceptance, mean tree depth and number of
    divergences of the kept iterations.
    """
    K, d = x0.shape
    lp, g = safe(log_prob_grad, x0)
    pt    = Point(x0, np.zeros_like(x0), lp, g)
    Minv  = Minv0.copy()
    chol  = metric(Minv)

    ends, win_start = windows(n_warm)
    buf = []

    def restart_dual(step):
        return {"mu": np.log(10 * step), "h": np.zeros(K),
                "lx": np.zeros(K), "lxbar": np.zeros(K), "t": 0}

    step = first_step(pt, Minv, log_prob_grad, rng)
    da   = restart_dual(step)

    for i in range(n_warm):
        pt, a, _, _ = nuts_step(pt, step, Minv, chol, log_prob_grad, rng)

        # dual averaging of log step size
        da["t"] += 1
        t = da["t"]
        da["h"]  = (1 - 1 / (t + T0)) * da["h"] + (TARGET - a) / (t + T0)
        da["lx"] = da["mu"] - np.sqrt(t) / GAMMA * da["h"]
        w = t**-KAPPA
        da["lxbar"] = w * da["lx"] + (1 - w) * da["lxbar"]
        step = np.exp(da["lx"])

        if i >= win_start:
            buf.append(pt.x)
        if i + 1 in ends:
            # the chain's own covariance, shrunk towards its own
            # diagonal while it has few samples. Not towards the
            # identity, as Stan does: here variances span twelve
            # orders of magnitude, and a fixed 1e-3 would swamp
            # the narrow directions
            s  = np.stack(buf, axis=1)                  # (K, n, d)
            m  = len(buf)
            c  = s - s.mean(axis=1, keepdims=True)
            cov = np.einsum("kni,knj->kij", c, c) / (m - 1)
            diag = np.einsum("kii->ki", cov)
            Minv = ((m / (m + SHRINK)) * cov
                    + (SHRINK / (m + SHRINK))
                    * diag[:, :, None] * np.eye(d))
            chol = metric(Minv)
            buf  = []
            step = first_step(pt, Minv, log_prob_grad, rng)
            da   = restart_dual(step)

    step = np.exp(da["lxbar"])

    keep  = np.empty((K, n_keep, d))
    acc   = np.zeros(K)
    depth = np.zeros(K)
    n_div = 0
    for i in range(n_keep):
        pt, a, dp, dv = nuts_step(pt, step, Minv, chol, log_prob_grad,
                                  rng)
        keep[:, i] = pt.x
        acc   += a / n_keep
        depth += dp / n_keep
        n_div += int(dv.sum())

    return keep, {"step": step, "acceptance": acc, "depth": depth,
                  "divergences": n_div}
