"""
Build the benchmark: 500 simulated discoveries, the same for
every inference method.

Run from the repository root:

    python studies/2_inference/make_benchmark.py

Writes data/benchmark.npz (not tracked by git: the fixed seed
makes the file identical on every run). Takes a few minutes.

Contents of the file, one entry per object k:
    r_p, v_p : (K, 3) true perihelion state (km, km/s)
    t_p, H   : (K,)   time of perihelion (MJD TDB), magnitude
and one entry per observation, all objects in a row:
    obj      : (M,) index k of the object it belongs to
    mjd, ra, dec : (M,) time (MJD TDB) and noisy angles (rad)
The arc of object k is mjd[obj == k], and so on.
"""

import time
from pathlib import Path

import numpy as np

from isointercept.simulate.discovery import discover, sample_object


MU_SUN    = 1.32712440018e11    # km^3/s^2
N_OBJECTS = 500
SEED      = 2026
OUT       = Path("data/benchmark.npz")


def main():
    rng = np.random.default_rng(SEED)

    truth = {"r_p": [], "v_p": [], "t_p": [], "H": []}
    obs   = {"obj": [], "mjd": [], "ra": [], "dec": []}

    tries = 0
    start = time.time()
    while len(truth["H"]) < N_OBJECTS:
        tries += 1
        r_p, v_p, t_p, H = sample_object(rng, MU_SUN)
        arc = discover(rng, r_p, v_p, t_p, H, MU_SUN)
        if arc is None:
            continue

        k = len(truth["H"])
        truth["r_p"].append(r_p)
        truth["v_p"].append(v_p)
        truth["t_p"].append(t_p)
        truth["H"].append(H)

        mjd, ra, dec = arc
        obs["obj"].append(np.full(len(mjd), k))
        obs["mjd"].append(mjd)
        obs["ra"].append(ra)
        obs["dec"].append(dec)

        if (k + 1) % 50 == 0:
            print(f"{k + 1} objects after {tries} tries, "
                  f"{time.time() - start:.0f} s")

    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT,
             r_p=np.array(truth["r_p"]), v_p=np.array(truth["v_p"]),
             t_p=np.array(truth["t_p"]), H=np.array(truth["H"]),
             obj=np.concatenate(obs["obj"]),
             mjd=np.concatenate(obs["mjd"]),
             ra=np.concatenate(obs["ra"]),
             dec=np.concatenate(obs["dec"]))

    n_obs = np.bincount(np.concatenate(obs["obj"]))
    print(f"saved {OUT}: {N_OBJECTS} objects from {tries} tries")
    print(f"observations per object: median {np.median(n_obs):.0f}, "
          f"range {n_obs.min()}-{n_obs.max()}")
    print(f"H of the discovered: median {np.median(truth['H']):.1f}")


if __name__ == "__main__":
    main()
