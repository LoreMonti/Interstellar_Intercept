"""
C3b (NUTS, started without ranging) against C3a (adaptive
Metropolis, started from ranging), arc by arc.

C3a is the reference posterior of the benchmark, and C3b is its
independent check: it shares the posterior density but neither
the starts nor the moves. For each arc the 5, 50 and 95 %
quantiles of rho are compared, as differences in units of the
C3a 90 % interval width.

Objects: the first N_FIRST of the benchmark, plus those where C3
had trouble (EXTRA: object 27, on which an earlier C2 settled on
a false peak; 79, which C3a needed jumps to converge on;
50, 53 and 73, its least converged arcs on three nights).

Run from the repository root, after make_benchmark.py:

    python studies/2_inference/compare_c3b.py

Writes studies/2_inference/results/compare_c3b.md. Takes about
15 minutes on 9 cores. Two nights are left out: there NUTS mixes
too slowly along the long ridge to be a check (see the README),
and each arc takes over 20 minutes on one core.
"""

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from isointercept.inference.classical.mcmc import mcmc
from isointercept.inference.classical.mcmc_nuts import mcmc_nuts
from isointercept.simulate.discovery import first_nights


MU_SUN    = 1.32712440018e11    # km^3/s^2
N_FIRST   = 15                  # first objects of the benchmark
EXTRA     = [27, 79, 50, 53, 73]
NIGHTS    = [3, 5]
N_PROC    = 9                   # arcs run in parallel
SEED      = 11
BENCHMARK = Path("data/benchmark.npz")
OUT       = Path("studies/2_inference/results/compare_c3b.md")


def arc(b, k, n):
    """
    First n nights of the arc of object k.
    """
    m = b["obj"] == k
    return first_nights(b["mjd"][m], b["ra"][m], b["dec"][m], n)


def job(k_n):
    """
    Quantile differences, C3b diagnostics and both run times for
    object k on its first n nights.
    """
    torch.set_num_threads(1)
    k, n = k_n
    b    = np.load(BENCHMARK)
    mjd, ra, dec = arc(b, k, n)

    start = time.time()
    _, theta_b, info = mcmc_nuts(mjd, ra, dec, MU_SUN,
                                 np.random.default_rng([SEED, n, k]))
    t_b = time.time() - start

    start = time.time()
    _, theta_a, _, _ = mcmc(mjd, ra, dec, MU_SUN,
                            np.random.default_rng([SEED, n, k, 1]))
    t_a = time.time() - start

    q_a = np.percentile(np.exp(theta_a[:, 0]), [5, 50, 95])
    q_b = np.percentile(np.exp(theta_b[:, 0]), [5, 50, 95])
    d   = (q_b - q_a) / (q_a[2] - q_a[0])

    return (*d, info["rhat"], info["divergences"], t_b, t_a)


def numbered(i_job):
    """
    job, keeping the index of the arc, for imap_unordered.
    """
    i, k_n = i_job
    return i, job(k_n)


def main():
    objects = list(range(N_FIRST)) + EXTRA
    jobs    = [(k, n) for n in NIGHTS for k in objects]

    out = np.empty((len(jobs), 7))
    with Pool(N_PROC) as pool:
        for done, (i, r) in enumerate(pool.imap_unordered(numbered, list(
                enumerate(jobs)))):
            out[i] = r
            print(f"  {done + 1}/{len(jobs)}: object {jobs[i][0]}, "
                  f"{jobs[i][1]} nights", flush=True)

    lines = [
        (f"C3b (NUTS) against C3a on {len(objects)} benchmark objects "
        f"(the first {N_FIRST} and {', '.join(map(str, EXTRA))})."),
        "",
        ("Differences of the 5, 50 and 95 % quantiles of rho, C3b minus "
        "C3a, in units of the C3a 90 % interval: median and largest "
        "in size."),
        "",
        ("| Nights | 5 % | 50 % | 95 % | C3b R-hat < 1.01 | Largest "
         "R-hat | Divergences | Time per arc, C3b | C3a |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in NIGHTS:
        rows = out[[i for i, (_, m) in enumerate(jobs) if m == n]]
        d, rhat, div, t_b, t_a = rows[:, :3], *rows[:, 3:].T

        cells = []
        for j in range(3):
            a = np.abs(d[:, j])
            cells.append(f"{np.median(a):.3f}, {d[np.argmax(a), j]:+.3f}")
        lines.append(f"| {n} | {' | '.join(cells)} "
                     f"| {100 * np.mean(rhat < 1.01):.0f} % "
                     f"| {rhat.max():.3f} | {int(div.sum())} "
                     f"| {np.median(t_b):.0f} s | {np.median(t_a):.0f} s |")

        for (k, _), r in zip([j for j in jobs if j[1] == n], rows):
            print(f"  object {k:3d}, {n} nights: "
                  f"d5 {r[0]:+.3f} d50 {r[1]:+.3f} d95 {r[2]:+.3f} "
                  f"R-hat {r[3]:.3f} div {int(r[4])} "
                  f"time {r[5]:.0f} / {r[6]:.0f} s", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
