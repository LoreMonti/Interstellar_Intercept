"""
Build the training set of the neural methods: simulated
discoveries from the same prior and simulator as the benchmark
(simulate.batch reproduces simulate.discovery exactly), but with
another seed, so that no benchmark arc is seen in training.

Run from the repository root:

    python studies/2_inference/make_training.py            # 1e6 arcs
    python studies/2_inference/make_training.py --n 20000  # a quick set

Writes data/training.npz (not tracked by git), in the format of
data/benchmark.npz plus the slot index of each observation:
    r_p, v_p : (K, 3) true perihelion state (km, km/s)
    t_p, H   : (K,)   time of perihelion (MJD TDB), magnitude
    obj      : (M,) index k of the object of each observation
    slot     : (M,) its slot in the survey grid (simulate.batch)
    mjd, ra, dec : (M,) time (MJD TDB) and noisy angles (rad)
A million arcs take about 20 minutes on 9 cores and 0.7 GB.
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from isointercept.simulate import batch


MU_SUN  = 1.32712440018e11    # km^3/s^2
SEED    = 2027                # the benchmark uses 2026
DRAWS   = 50                  # objects per batch (small: cache)
BATCHES = 40                  # batches per task
N_PROC  = 9
OUT     = Path("data/training.npz")

survey = None


def init():
    global survey
    survey = batch.Survey()


FAILS = (RuntimeError, FloatingPointError)


def safe_discover(rng, r_p, v_p, t_p, H):
    """
    discover_batch; if Kepler's equation fails for some object,
    the batch is redone one object at a time and that object is
    dropped. Overflows count as failures (np.errstate), so that
    no orbit is kept from a solver that went astray.

    The failures seen are objects that graze the Sun, perihelion
    0.002 to 0.014 au at hundreds of km/s: about one draw in
    20 000. Dropping them removes a sliver of the prior that the
    benchmark, which has no such object, does not test.
    """
    args = (r_p, v_p, t_p, H)
    try:
        with np.errstate(over="raise", invalid="raise"):
            return batch.discover_batch(rng, survey, *args, MU_SUN)
    except FAILS:
        pass

    found, obj, rest = [], [], []
    for b in range(len(H)):
        try:
            with np.errstate(over="raise", invalid="raise"):
                out = batch.discover_batch(
                    rng, survey, *(x[b:b + 1] for x in args), MU_SUN)
        except FAILS:
            print(f"  dropped an object: q = "
                  f"{np.linalg.norm(r_p[b]) / 1.495978707e8:.4f} au",
                  flush=True)
            continue
        if len(out[0]):
            obj.append(np.full(len(out[1]), len(found)))
            found.append(b)
            rest.append(out[2:])
    if not found:
        return None
    cols = [np.concatenate([r[j] for r in rest]) for j in range(4)]
    return (np.array(found), np.concatenate(obj), *cols)


def task(i):
    """
    DRAWS objects from the prior and their discovered arcs, with
    the i-th random stream.
    """
    rng   = np.random.default_rng([SEED, i])
    objs  = batch.sample_objects(rng, DRAWS * BATCHES, MU_SUN)
    truth, obj, cols, n = [[] for _ in range(4)], [], [], 0
    for j in range(0, DRAWS * BATCHES, DRAWS):
        part = [x[j:j + DRAWS] for x in objs]
        out  = safe_discover(rng, *part)
        if out is None or len(out[0]) == 0:
            continue
        for t, x in zip(truth, part):
            t.append(x[out[0]])
        obj.append(out[1] + n)
        cols.append(out[2:])
        n += len(out[0])
    if n == 0:
        return None
    return ([np.concatenate(t) for t in truth], np.concatenate(obj),
            *(np.concatenate([c[j] for c in cols]) for j in range(4)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1_000_000,
                        help="number of discovered arcs")
    n_arcs = parser.parse_args().n

    parts, n_found, n_tasks = [], 0, 0
    start = time.time()
    with Pool(N_PROC, initializer=init) as pool:
        for out in pool.imap(task, range(10**9)):
            n_tasks += 1
            if out is not None:
                parts.append(out)
                n_found += len(out[0][3])
            if n_tasks % 20 == 0:
                print(f"{n_found} arcs from {n_tasks * DRAWS * BATCHES} draws, "
                      f"{time.time() - start:.0f} s", flush=True)
            if n_found >= n_arcs:
                pool.terminate()
                break

    # objects in order, cut to exactly n_arcs
    truth = [np.concatenate([p[0][j] for p in parts]) for j in range(4)]
    offs  = np.cumsum([0] + [len(p[0][3]) for p in parts[:-1]])
    obj   = np.concatenate([p[1] + o for p, o in zip(parts, offs)])
    cols  = [np.concatenate([p[j] for p in parts]) for j in range(2, 6)]
    keep  = obj < n_arcs

    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT,
             r_p=truth[0][:n_arcs], v_p=truth[1][:n_arcs],
             t_p=truth[2][:n_arcs], H=truth[3][:n_arcs],
             obj=obj[keep], slot=cols[0][keep].astype(np.int16),
             mjd=cols[1][keep], ra=cols[2][keep], dec=cols[3][keep])

    n_obs = np.bincount(obj[keep])
    print(f"saved {OUT}: {n_arcs} arcs from about "
          f"{n_tasks * DRAWS * BATCHES} "
          f"draws in {time.time() - start:.0f} s")
    print(f"observations per arc: median {np.median(n_obs):.0f}, "
          f"range {n_obs.min()}-{n_obs.max()}; "
          f"H median {np.median(truth[3][:n_arcs]):.1f}")


if __name__ == "__main__":
    main()
