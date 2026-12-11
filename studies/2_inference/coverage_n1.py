"""
Calibration of N1 on the benchmark, against arc length, and its
agreement with C2 (systematic ranging) arc by arc.

The benchmark objects were drawn apart from the training set and
never seen by the network. The test is the one used for C3
(coverage_c3.py), so the two tables compare directly.

Calibration: the level of the truth is the fraction of samples
of q with a higher density q than the truth itself. If q is the
posterior, the level is uniform over arcs, whatever coordinates
theta uses: 95 % of the arcs have it below 0.95, and its median
is 0.5. An overconfident q puts the truth in its tails (levels
near 1); an underconfident one, near its core (levels near 0).
Agreement: for each arc, the difference between the N1 and C2
medians of rho, in units of the N1 90 % interval width.

Run from the repository root, after train_n1.py:

    python studies/2_inference/coverage_n1.py
    python studies/2_inference/coverage_n1.py --model data/models/n1b.pt

Writes studies/2_inference/results/coverage_n1.md (coverage_n1b.md
for N1b). The first run takes about 15 minutes, almost all of it
in C2, whose quantiles are then kept in data/ for the next ones.
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from isointercept.inference.classical.ranging import ranging
from isointercept.inference.neural.features import AU
from isointercept.inference.neural.npe import NPE, TrainingArcs
from isointercept.simulate.batch import Survey
from isointercept.simulate.discovery import first_nights


MU_SUN    = 1.32712440018e11    # km^3/s^2
N_SAMPLE  = 4000                # samples of q per arc
N_C2      = 100                 # first objects compared with C2
N_PROC    = 9
NIGHTS    = [2, 3, 5, 10]
C2_NIGHTS = [2, 3, 5]           # as in coverage_c1_c2.py
SEED      = 11
BENCHMARK = Path("data/benchmark.npz")
MODEL     = Path("data/models/n1.pt")
C2_CACHE  = Path("data/c2_rho_quantiles.npz")    # C2 is slow: kept
OUT       = Path("studies/2_inference/results/coverage_n1.md")


def load_model(path):
    """
    The trained NPE, in evaluation mode.
    """
    ck    = torch.load(path, weights_only=False)
    model = NPE(ck["mean"], ck["std"], curvature=ck.get("curvature", False),
                encoder=ck.get("encoder", "deepsets"),
                laplace=ck.get("laplace", False))
    model.load_state_dict(ck["state"])
    return model.eval()


def with_slots(b, survey):
    """
    The benchmark with the survey slot of each observation (the
    benchmark times lie on the survey grid).
    """
    data = dict(b)
    slot = np.searchsorted(survey.slots, b["mjd"])
    slot = np.clip(slot, 0, len(survey.slots) - 1)
    assert np.allclose(survey.slots[slot], b["mjd"], atol=1e-9)
    data["slot"] = slot
    return data


@torch.no_grad()
def n1_arcs(model, arcs, n):
    """
    Level of the truth and the 5, 50, 95 % quantiles of rho (km)
    under q, for every benchmark arc cut to n nights, and the time
    per arc of sampling alone.
    """
    x, mask, ctx, theta, _ = arcs.batch(np.arange(arcs.K), n)
    level = np.empty(arcs.K)
    q_rho = np.empty((arcs.K, 3))
    sec   = 0.0
    for k in range(arcs.K):
        xk, mk, ck = x[k:k + 1], mask[k:k + 1], ctx[k:k + 1]
        start = time.time()
        s = model.sample(N_SAMPLE, xk, mk, ck)[:, 0]
        sec += time.time() - start

        rep = (xk.expand(N_SAMPLE, -1, -1), mk.expand(N_SAMPLE, -1),
               ck.expand(N_SAMPLE, -1))
        lq   = model.log_prob(s, *rep)
        lq_t = model.log_prob(theta[k:k + 1], xk, mk, ck)[0]
        level[k] = (lq > lq_t).float().mean().item()
        q_rho[k] = np.percentile(np.exp(s[:, 0].numpy()) * AU, [5, 50, 95])
    return level, q_rho, sec / arcs.K


def weighted_quantiles(x, w, p):
    """
    Quantiles p of x under the weights w.
    """
    order = np.argsort(x)
    cum   = np.cumsum(w[order]) / np.sum(w)
    return x[order][np.searchsorted(cum, p)]


def c2_quantiles(k_n):
    """
    C2 weighted 5, 50, 95 % quantiles of rho (km) for object k on
    n nights.
    """
    k, n = k_n
    b = np.load(BENCHMARK)
    m = b["obj"] == k
    mjd, ra, dec = first_nights(b["mjd"][m], b["ra"][m], b["dec"][m], n)
    _, rho, _, w, _, _, _ = ranging(mjd, ra, dec, MU_SUN)
    return weighted_quantiles(rho, w, [0.05, 0.5, 0.95])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(MODEL))
    a = p.parse_args()
    out = OUT.with_name(f"coverage_{Path(a.model).stem}.md")

    torch.manual_seed(SEED)
    torch.set_num_threads(1)     # one arc at a time, as a user would
    model  = load_model(a.model)
    survey = Survey()
    arcs   = TrainingArcs(with_slots(np.load(BENCHMARK), survey), survey,
                          MU_SUN, model.curvature, model.laplace)

    jobs = [(k, n) for n in C2_NIGHTS for k in range(N_C2)]
    if C2_CACHE.exists():
        c2 = np.load(C2_CACHE)["q"]
    else:
        with Pool(N_PROC) as pool:
            c2 = np.array(pool.map(c2_quantiles, jobs, chunksize=4))
        np.savez(C2_CACHE, q=c2)
    c2 = dict(zip(jobs, c2, strict=True))
    diag = []

    rows = []
    for n in NIGHTS:
        level, q_rho, sec = n1_arcs(model, arcs, n)
        inside = np.mean(level < 0.95)
        row = [n, arcs.K, inside, np.mean(level < 0.90), np.median(level)]
        if n in C2_NIGHTS:
            c = np.array([c2[(k, n)] for k in range(N_C2)])
            q = q_rho[:N_C2]
            shift = np.abs(q[:, 1] - c[:, 1]) / (q[:, 2] - q[:, 0])

            # how N1 errs: wider or narrower than C2 (width ratio),
            # and its median moved in units of the C2 width (signed,
            # positive = farther)
            ratio = (q[:, 2] - q[:, 0]) / (c[:, 2] - c[:, 0])
            move  = (q[:, 1] - c[:, 1]) / (c[:, 2] - c[:, 0])
            inner = np.mean((c[:, 1] > q[:, 0]) & (c[:, 1] < q[:, 2]))
            diag.append((n, *np.percentile(ratio, [10, 50, 90]),
                         np.median(move), np.median(np.abs(move)),
                         np.percentile(np.abs(move), 90), inner))
            row += [np.median(shift), np.max(shift)]
            for k in np.flatnonzero(shift > 0.1):
                print(f"  object {k}, {n} nights: shift {shift[k]:.3f}, "
                      f"level {level[k]:.3f}")
        else:
            row += [np.nan, np.nan]
        rows.append([*row, sec])
        print(f"{n} nights: inside 95 % {100 * inside:.1f} %, median level "
              f"{row[4]:.2f}, shift {row[5]:.3f} / {row[6]:.3f}, "
              f"{1e3 * sec:.0f} ms per arc", flush=True)

    lines = [
        (f"{Path(a.model).stem.upper()} on all {arcs.K} benchmark objects; the shift from C2 on "
        f"the first {N_C2}."),
        "",
        ("| Nights | Arcs | Inside 95 % | Inside 90 % | Median level "
         "| Shift from C2 (median, max) | Time per arc |"),
        "|---|---|---|---|---|---|---|",
    ]
    for n, K, i95, i90, med, s_med, s_max, sec in rows:
        shift = "–" if np.isnan(s_med) else f"{s_med:.3f}, {s_max:.3f}"
        lines.append(f"| {n} | {K} | {100 * i95:.1f} % | {100 * i90:.1f} % "
                     f"| {med:.2f} | {shift} | {1e3 * sec:.0f} ms |")

    lines += [
        "",
        (f"How {Path(a.model).stem.upper()} differs from C2 on the first {N_C2}: width of the "
         "rho 90 % interval, network over C2 (10th, 50th, 90th percentile "
         "over arcs); network median minus C2 median in C2 widths (median "
         "signed, median and 90th percentile of the size); arcs whose "
         "C2 median lies inside the network 90 % interval."),
        "",
        ("| Nights | Width ratio (10, 50, 90 %) | Median move, signed "
         "| Move size (50, 90 %) | C2 median inside N1 90 % |"),
        "|---|---|---|---|---|",
    ]
    for n, r10, r50, r90, m_s, m50, m90, inner in diag:
        lines.append(f"| {n} | {r10:.2f}, {r50:.2f}, {r90:.2f} "
                     f"| {m_s:+.3f} | {m50:.3f}, {m90:.3f} "
                     f"| {100 * inner:.0f} % |")
        print(lines[-1])

    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
