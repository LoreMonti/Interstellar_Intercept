"""
Coverage of the classical methods C1 (Gauss + least squares)
and C2 (systematic ranging) on the benchmark, against arc
length.

A method is calibrated if the truth falls inside its 95 %
region in 95 % of the arcs. For C1 the region is the
covariance ellipsoid: d^2 = e^T P^-1 e < 12.59 (chi-square, 6
degrees of freedom), e the error of the fitted state. For C2 it
is the set of highest-weight nodes holding 95 % of the weight;
the truth is placed on the ranging plane, its attributable
fitted like a node, and its level is the weight of the nodes
that beat it. A C2 grid has "missed" the arc if its best node
fits worse than the truth by more than 1 in Q: then the grid
has not found the peak, whatever the level says.

Run from the repository root, after make_benchmark.py:

    python studies/2_inference/coverage_c1_c2.py

Writes studies/2_inference/results/coverage_c1_c2.md. Takes
about 10 minutes on 9 cores. The time per arc is measured
before, one arc at a time, on the first N_TIMED objects.
"""

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from isointercept.dynamics.kepler import propagate
from isointercept.inference.classical.least_squares import fit_orbit
from isointercept.inference.classical.ranging import (
    attributable,
    fit_attributables,
    ranging,
)
from isointercept.observers.ground import observer_state
from isointercept.simulate.discovery import first_nights


MU_SUN    = 1.32712440018e11    # km^3/s^2
DAY       = 86400.0             # s
N_OBJECTS = 100                 # first objects of the benchmark
N_TIMED   = 5                   # arcs timed one by one
N_PROC    = 9                   # arcs run in parallel
CHI2_95   = 12.592              # 95 % point of chi-square, 6 dof
NIGHTS_C1 = [2, 3, 5, 10]
NIGHTS_C2 = [2, 3, 5]
BENCHMARK = Path("data/benchmark.npz")
OUT       = Path("studies/2_inference/results/coverage_c1_c2.md")


def true_state(b, k, t):
    """
    True heliocentric state (6,) of benchmark object k at time t.
    """
    r, v = propagate(b["r_p"][k][None], b["v_p"][k][None],
                     np.array([(t - b["t_p"][k]) * DAY]), MU_SUN)
    return np.concatenate([r[0], v[0]])


def c1_level(b, k, mjd, ra, dec):
    """
    Squared Mahalanobis distance of the truth from the C1 fit,
    or None if the fit failed.
    """
    try:
        x, P, t2 = fit_orbit(mjd, ra, dec, MU_SUN)
    except RuntimeError:
        return None
    e = x - true_state(b, k, t2)
    return e @ np.linalg.solve(P, e)


def c2_level(b, k, mjd, ra, dec):
    """
    Weight of the C2 nodes that beat the truth: below 0.95 when
    the truth is inside the 95 % region. Second value: True if
    the grid missed the peak.
    """
    t0, rho, _, w, _, Q, _ = ranging(mjd, ra, dec, MU_SUN)

    R, R_dot = (s[0] for s in observer_state(np.array([t0])))
    A, t_rho, t_rho_dot = attributable(true_state(b, k, t0), R, R_dot)
    _, Q_t = fit_attributables(A[None], np.array([t_rho]),
                               np.array([t_rho_dot]), R, R_dot, t0,
                               mjd, ra, dec, MU_SUN, 4)

    log_w_truth = -0.5 * Q_t[0] + np.log(t_rho)
    log_w_nodes = -0.5 * Q + np.log(rho)
    missed      = Q[w > 0].min() > Q_t[0] + 1
    return w[log_w_nodes > log_w_truth].sum(), missed


def arc(b, k, n):
    """
    First n nights of the arc of object k.
    """
    m = b["obj"] == k
    return first_nights(b["mjd"][m], b["ra"][m], b["dec"][m], n)


def c2_job(job):
    """
    c2_level for job = (object, nights), in a worker process.
    """
    k, n = job
    b    = np.load(BENCHMARK)
    return c2_level(b, k, *arc(b, k, n))


def main():
    b    = np.load(BENCHMARK)
    rows = []

    for n in NIGHTS_C1:
        start = time.time()
        d2 = [c1_level(b, k, *arc(b, k, n)) for k in range(N_OBJECTS)]
        ok = np.array([d for d in d2 if d is not None])
        rows.append(("C1", n, N_OBJECTS - len(ok),
                     np.mean(ok < CHI2_95), np.median(ok),
                     (time.time() - start) / N_OBJECTS))
        print(rows[-1], flush=True)

    for n in NIGHTS_C2:
        start = time.time()
        for k in range(N_TIMED):
            c2_job((k, n))
        sec = (time.time() - start) / N_TIMED

        with Pool(N_PROC) as pool:
            out = pool.map(c2_job, [(k, n) for k in range(N_OBJECTS)],
                           chunksize=1)
        lv, missed = np.array(out).T
        rows.append(("C2", n, int(missed.sum()), np.mean(lv < 0.95),
                     np.median(lv), sec))
        print(rows[-1], flush=True)

    lines = [
        f"Coverage on the first {N_OBJECTS} benchmark objects.",
        "",
        ("| Method | Nights | Failed or missed | Inside 95 % | Median level "
         "| Time per arc |"),
        "|---|---|---|---|---|---|",
    ]
    for m, n, fail, inside, med, sec in rows:
        level = f"d² = {med:.1f}" if m == "C1" else f"{med:.2f}"
        lines.append(f"| {m} | {n} | {fail} | {100 * inside:.0f} % "
                     f"| {level} | {sec:.2f} s |")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
