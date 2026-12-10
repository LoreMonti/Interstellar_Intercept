"""
N1: neural posterior estimation with a normalizing flow.

A network q(theta | arc) is trained on simulated pairs (theta,
arc) to minimize

    L = -E[ log q(theta | arc) ],

whose minimum over all densities is the true posterior
p(theta | arc) (Papamakarios and Murray, NeurIPS 2016). Once
trained, a new arc costs one pass of the network: amortized
inference.

The arc is a set of a variable number of observations, so it is
first summarized by a DeepSets encoder (Zaheer et al., NeurIPS
2017): the same network phi on every observation, a mean over
the observations, and a second network on that mean and the
per-arc inputs,

    h = rho_net( mean_i phi(o_i), ctx ),

which does not depend on the order or the number of
observations. The density of theta given h is a neural spline
flow (Durkan et al., NeurIPS 2019; the zuko implementation):
monotone rational-quadratic splines whose knots are set by h,
flexible enough for the curved and two-peaked posteriors of
short arcs.

Inputs and targets are described in inference.neural.features.
Training data: TrainingArcs below, from data/training.npz.
"""

import itertools

import numpy as np
import torch
import zuko
from torch import nn

from isointercept.inference.neural import features as F


THETA_DIM = 6
NIGHTS    = np.arange(2, 11)     # cuts seen in training, uniform


# --- Training arcs ---


class TrainingArcs:
    """
    Simulated arcs as padded arrays, and batches of (inputs,
    targets) with a random number of nights per arc.

    data   : dict-like, the contents of data/training.npz (or of
             the benchmark, with a slot entry)
    survey : simulate.batch.Survey, for the observer at each slot
    mu     : float, gravitational parameter (km^3/s^2)
    curvature : bool, add the curvature fit to ctx (N1b)
    """

    def __init__(self, data, survey, mu, curvature=False):
        K = len(data["H"])
        self.mask, (self.mjd, self.ra, self.dec, self.slot) = F.pad_arcs(
            data["obj"], K, data["mjd"], data["ra"], data["dec"],
            data["slot"].astype(np.int64))
        self.rank   = F.night_rank(self.mjd, self.mask)
        self.truth  = (data["r_p"], data["v_p"], data["t_p"])
        self.survey = survey
        self.mu     = mu
        self.K      = K
        self.curvature = curvature

    def batch(self, idx, n):
        """
        Inputs and targets of arcs idx cut to n nights (one number
        or one per arc). Returns x (B, MAX_OBS, OBS_DIM), mask (B,
        MAX_OBS), ctx (B, CTX_DIM), theta (B, 6), as float32
        tensors, and the epochs and frames (t0, R0, Rd0, u0) the
        targets refer to.
        """
        mask = self.mask[idx]
        keep, mid = F.cut(self.rank[idx], mask, n)
        slot  = self.slot[idx]
        obs_r = self.survey.obs_r[slot]
        obs_v = self.survey.obs_v[slot]
        x, ctx, t0, u0 = F.inputs(self.mjd[idx], self.ra[idx],
                                  self.dec[idx], obs_r, obs_v, keep, mid,
                                  self.curvature)

        k   = np.arange(len(idx))
        R0  = obs_r[k, mid]
        Rd0 = obs_v[k, mid]
        X   = F.true_states(*(a[idx] for a in self.truth), t0, self.mu)
        theta = F.targets(X, R0, Rd0, u0)

        f32 = torch.float32
        return (torch.as_tensor(x, dtype=f32), torch.as_tensor(keep),
                torch.as_tensor(ctx, dtype=f32),
                torch.as_tensor(theta, dtype=f32), (t0, R0, Rd0, u0))


# --- Model ---


def mlp(sizes):
    layers = []
    for a, b in itertools.pairwise(sizes):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])


class Encoder(nn.Module):
    """
    DeepSets: h = rho_net([mean over kept i of phi(x_i), ctx]).
    """

    def __init__(self, width=128, out=128, ctx_dim=F.CTX_DIM):
        super().__init__()
        self.phi = mlp([F.OBS_DIM, width, width, width])
        self.rho = mlp([width + ctx_dim, 2 * width, 2 * width, out])

    def forward(self, x, mask, ctx):
        e = self.phi(x) * mask[..., None]
        pooled = e.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.rho(torch.cat([pooled, ctx], dim=1))


class NPE(nn.Module):
    """
    q(theta | arc): encoder plus a conditional neural spline flow
    on standardized theta.

    theta_mean, theta_std : arrays (6,), from the training targets
    curvature : bool, the arcs carry the curvature fit (N1b)
    """

    def __init__(self, theta_mean, theta_std, width=128, embed=128,
                 transforms=8, hidden=(256, 256), curvature=False):
        super().__init__()
        self.curvature = curvature
        ctx_dim = F.CTX_DIM + (F.CURV_DIM if curvature else 0)
        self.encoder = Encoder(width, embed, ctx_dim)
        self.flow = zuko.flows.NSF(THETA_DIM, context=embed,
                                   transforms=transforms,
                                   hidden_features=hidden)
        self.register_buffer("mean", torch.as_tensor(theta_mean,
                                                     dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(theta_std,
                                                    dtype=torch.float32))

    def log_prob(self, theta, x, mask, ctx):
        """
        log q(theta | arc), in the units of theta (B,).
        """
        h = self.encoder(x, mask, ctx)
        z = (theta - self.mean) / self.std
        return self.flow(h).log_prob(z) - self.std.log().sum()

    @torch.no_grad()
    def sample(self, n, x, mask, ctx):
        """
        n samples of theta for each arc: tensor (n, B, 6).
        """
        h = self.encoder(x, mask, ctx)
        return self.flow(h).sample((n,)) * self.std + self.mean
