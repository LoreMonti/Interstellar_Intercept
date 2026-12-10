"""
Loss curves of an N1 training run: training and validation loss
against step, and the learning rate.

The loss is -log q(theta | arc) in the units of theta, averaged
over the arcs: lower is better, and it can go below zero, since
q is a density. The training loss is the mean over the steps
since the last validation, so it lags the validation loss and
is noisier. Validation below training is expected early on, not
a sign of a bug: the training mean includes the worse steps at
the start of each interval.

Run from the repository root, after train_n1.py:

    python studies/2_inference/plot_n1_training.py

Reads data/models/n1_log.csv and writes
studies/2_inference/figures/n1_training.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="data/models/n1_log.csv")
    p.add_argument("--out", default="studies/2_inference/figures/n1_training.png")
    a = p.parse_args()

    with open(a.log) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    step  = [r["step"] for r in rows]
    train = [r["train"] for r in rows]
    valid = [r["valid"] for r in rows]
    lr    = [r["lr"] for r in rows]
    best  = min(range(len(valid)), key=valid.__getitem__)

    fig, (ax, ax_lr) = plt.subplots(
        2, 1, figsize=(7, 5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]})

    ax.plot(step, train, color="#7a7a7a", lw=1.2, label="training")
    ax.plot(step, valid, color="#1f4e8c", lw=1.8, label="validation")
    ax.plot(step[best], valid[best], "o", color="#1f4e8c")
    ax.text(0.02, 0.04, f"best validation {valid[best]:.2f} "
            f"at step {step[best]:.0f}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9, color="#1f4e8c")

    # the first validations are far above the rest: keep them out
    # of the y range, so that the end of the curve is readable
    tail = valid[len(valid) // 10:] + train[len(train) // 10:]
    lo, hi = min(tail), max(tail)
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.3 * (hi - lo))
    ax.set_ylabel(r"loss  $-\langle \ln q(\theta \mid x) \rangle$")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.3)

    ax_lr.plot(step, lr, color="#b0702c", lw=1.2)
    ax_lr.set_yscale("log")
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("step")
    ax_lr.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
