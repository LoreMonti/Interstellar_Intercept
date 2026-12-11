"""
Train N1 (neural posterior estimation with a normalizing flow) on
data/training.npz.

Each step draws a batch of arcs and, for each, a number of nights
uniform in 2..10, so one network serves every arc length. A fixed
VALID fraction of the arcs is held out, with a fixed cut each,
and the checkpoint with the lowest validation loss is kept.

Run from the repository root, after make_training.py:

    python studies/2_inference/train_n1.py                 # full run
    python studies/2_inference/train_n1.py --steps 2000    # a smoke test
    python studies/2_inference/train_n1.py --curvature     # N1b
    python studies/2_inference/train_n1.py --curvature --encoder transformer   # N2
    python studies/2_inference/train_n1.py --curvature --encoder transformer --laplace   # N2b

--curvature trains N1b, which also sees the least-squares
curvature of the arc and its error (inference.neural.features),
and writes data/models/n1b.pt unless --out says otherwise.

Writes data/models/n1.pt (the best weights and the settings) and
data/models/n1_log.csv (step, training loss, validation loss,
learning rate, seconds).
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from isointercept.inference.neural.npe import NIGHTS, NPE, TrainingArcs
from isointercept.simulate.batch import Survey


MU_SUN  = 1.32712440018e11    # km^3/s^2
VALID   = 0.02                # fraction of arcs held out
N_STATS = 50_000              # cuts used for the target mean and spread
SEED    = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/training.npz")
    p.add_argument("--out", default=None,
                   help="default data/models/n1.pt, or n1b.pt")
    p.add_argument("--curvature", action="store_true",
                   help="N1b: add the curvature fit to the inputs")
    p.add_argument("--encoder", default="deepsets",
                   choices=["deepsets", "transformer"],
                   help="transformer: N2 (use with --curvature)")
    p.add_argument("--laplace", action="store_true",
                   help="N2b: Laplace's distance in, the correction to it "
                        "out (use with --curvature)")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--every", type=int, default=1000,
                   help="steps between validations")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.out is None:
        name = "n2" if a.encoder == "transformer" else "n1"
        b = a.laplace if name == "n2" else a.curvature
        a.out = f"data/models/{name}{'b' if b else ''}.pt"

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    arcs  = TrainingArcs(np.load(a.data), Survey(), MU_SUN, a.curvature,
                         a.laplace)
    order = rng.permutation(arcs.K)
    n_val = int(VALID * arcs.K)
    val, train = order[:n_val], order[n_val:]
    val_n = rng.choice(NIGHTS, size=n_val)

    # target mean and spread, over random cuts of training arcs
    pick = rng.choice(train, size=min(N_STATS, len(train)), replace=False)
    _, _, ctx, theta, _ = arcs.batch(pick, rng.choice(NIGHTS, size=len(pick)))
    if a.laplace:
        theta = NPE.internal(theta, ctx)[0]
    model = NPE(theta.mean(0).numpy(), theta.std(0).numpy(),
                curvature=a.curvature, encoder=a.encoder,
                laplace=a.laplace).to(a.device)

    opt   = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps,
                                                pct_start=0.02)

    def loss_on(idx, n):
        x, mask, ctx, th, _ = arcs.batch(idx, n)
        x, mask, ctx, th = (t.to(a.device) for t in (x, mask, ctx, th))
        return -model.log_prob(th, x, mask, ctx).mean()

    def validate():
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, n_val, 4096):
                s = slice(i, i + 4096)
                tot += loss_on(val[s], val_n[s]).item() * len(val[s])
        model.train()
        return tot / n_val

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out.with_name(out.stem + "_log.csv"), "w", newline="")  # noqa: SIM115
    w   = csv.writer(log)
    w.writerow(["step", "train", "valid", "lr", "seconds"])

    print(f"{len(train)} training arcs, {n_val} validation arcs, "
          f"{sum(q.numel() for q in model.parameters())} weights")
    best, run, start = np.inf, [], time.time()
    for step in range(1, a.steps + 1):
        idx  = rng.choice(train, size=a.batch)
        loss = loss_on(idx, rng.choice(NIGHTS, size=a.batch))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        run.append(loss.item())

        if step % a.every == 0 or step == a.steps:
            v = validate()
            row = [step, np.mean(run), v, sched.get_last_lr()[0],
                   time.time() - start]
            w.writerow(row)
            log.flush()
            run = []
            mark = ""
            if v < best:
                best, mark = v, "  (best, saved)"
                torch.save({"state": model.state_dict(),
                            "mean": model.mean.cpu().numpy(),
                            "std": model.std.cpu().numpy(),
                            "curvature": a.curvature,
                            "encoder": a.encoder,
                            "laplace": a.laplace,
                            "step": step, "valid": v}, out)
            print(f"step {step}: train {row[1]:.3f}, valid {v:.3f}, "
                  f"lr {row[3]:.1e}, {row[4]:.0f} s{mark}", flush=True)

    log.close()
    print(f"best validation loss {best:.3f}, weights in {out}")


if __name__ == "__main__":
    main()
