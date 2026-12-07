"""
Coverage of C3 (MCMC) on the benchmark, against arc length, and
its agreement with C2 (systematic ranging) arc by arc.

Calibration: the level of the truth is the fraction of samples
with a higher posterior density than the truth itself (the
highest-density region in all six coordinates); a calibrated
method has it below 0.95 in 95 % of the arcs and a median of
0.5. Agreement: for each arc, the difference between the C3 and
C2 medians of rho, in units of the C3 90 % interval width.
Convergence: the largest split R-hat and the smallest effective
sample size over the six coordinates.

Run from the repository root, after make_benchmark.py:

    python studies/2_inference/coverage_c3.py

Writes studies/2_inference/results/coverage_c3.md. Takes about
70 minutes on 9 cores. The time per arc is measured before,
one arc at a time, on the first N_TIMED objects.
"""

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.mcmc import log_posterior, mcmc
from isointercept.inference.classical.ranging import attributable, ranging
from isointercept.observers.ground import observer_state
from isointercept.simulate.discovery import first_nights


MU_SUN    = 1.32712440018e11    # km^3/s^2
DAY       = 86400.0             # s
N_OBJECTS = 100                 # first objects of the benchmark
N_TIMED   = 3                   # arcs timed one by one
N_PROC    = 9                   # arcs run in parallel
N_LEVEL   = 4000                # samples used for the level
NIGHTS    = [2, 3, 5]
SEED      = 7
BENCHMARK = Path("data/benchmark.npz")
OUT       = Path("studies/2_inference/results/coverage_c3.md")


def true_state(b, k, t):
    """
    True heliocentric state (6,) of benchmark object k at time t.
    """
    r, v = propagate(b["r_p"][k][None], b["v_p"][k][None],
                     np.array([(t - b["t_p"][k]) * DAY]), MU_SUN)
    return np.concatenate([r[0], v[0]])


def arc(b, k, n):
    """
    First n nights of the arc of object k.
    """
    m = b["obj"] == k
    return first_nights(b["mjd"][m], b["ra"][m], b["dec"][m], n)


def weighted_median(x, w):
    """
    Median of x under the weights w.
    """
    order = np.argsort(x)
    return x[order][np.searchsorted(np.cumsum(w[order]), 0.5)]


def one_arc(b, k, n, rng):
    """
    Level of the truth, C3-C2 median shift, R-hat and effective
    size for object k on its first n nights.
    """
    mjd, ra, dec = arc(b, k, n)
    t0, theta, _, info = mcmc(mjd, ra, dec, MU_SUN, rng)

    R, R_dot = (s[0] for s in observer_state(np.array([t0])))
    args     = (R, R_dot, t0, mjd, ra, dec, MU_SUN)

    A, t_rho, t_rho_dot = attributable(true_state(b, k, t0), R, R_dot)
    t_theta = np.concatenate([[np.log(t_rho), t_rho_dot], A])

    # ra of the truth on the branch of the samples
    t_theta[2] = (theta[0, 2]
                  + np.mod(t_theta[2] - theta[0, 2] + np.pi, 2 * np.pi)
                  - np.pi)

    pick  = rng.choice(len(theta), size=N_LEVEL, replace=False)
    lp    = log_posterior(theta[pick], *args)
    lp_t  = log_posterior(t_theta[None], *args)[0]
    level = np.mean(lp > lp_t)

    rho     = np.exp(theta[:, 0])
    q5, q50, q95 = np.percentile(rho, [5, 50, 95])
    _, g_rho, _, w, _, _, _ = ranging(mjd, ra, dec, MU_SUN)
    shift = (q50 - weighted_median(g_rho, w)) / (q95 - q5)

    return level, shift, info["rhat"], info["ess"]


def job(k_n):
    """
    one_arc for (object, nights), in a worker process, with a
    random stream of its own.
    """
    k, n = k_n
    return one_arc(np.load(BENCHMARK), k, n,
                   np.random.default_rng([SEED, n, k]))


def main():
    rows = []

    for n in NIGHTS:
        start = time.time()
        for k in range(N_TIMED):
            job((k, n))
        sec = (time.time() - start) / N_TIMED

        with Pool(N_PROC) as pool:
            out = pool.map(job, [(k, n) for k in range(N_OBJECTS)],
                           chunksize=1)
        level, shift, rhat, ess = np.array(out).T

        for k in np.flatnonzero((rhat > 1.01) | (np.abs(shift) > 0.05)):
            print(f"  object {k}, {n} nights: R-hat {rhat[k]:.3f}, "
                  f"shift {shift[k]:.3f}, level {level[k]:.3f}")

        rows.append((n, np.mean(level < 0.95), np.median(level),
                     np.median(np.abs(shift)), np.max(np.abs(shift)),
                     np.mean(rhat < 1.01), np.max(rhat), np.min(ess),
                     sec))
        print(rows[-1], flush=True)

    lines = [
        f"C3 (MCMC) on the first {N_OBJECTS} benchmark objects.",
        "",
        ("| Nights | Inside 95 % | Median level | C3-C2 median shift "
         "(median, max) | R-hat < 1.01 | Largest R-hat | Smallest ESS "
         "| Time per arc |"),
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, inside, med, s_med, s_max, ok, r_max, e_min, sec in rows:
        lines.append(f"| {n} | {100 * inside:.0f} % | {med:.2f} "
                     f"| {s_med:.3f}, {s_max:.3f} | {100 * ok:.0f} % "
                     f"| {r_max:.3f} | {e_min:.0f} | {sec:.1f} s |")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
