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
MAX_DELTA = 10.0                 # N2b: largest |ln rho - ln rho_L| sampled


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
    laplace   : bool, add Laplace's distance to ctx (N2b; needs
                curvature)
    """

    def __init__(self, data, survey, mu, curvature=False, laplace=False):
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
        self.laplace   = laplace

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
                                  self.curvature, self.laplace)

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


class TransformerEncoder(nn.Module):
    """
    N2: the observations attend to each other before pooling.

    Each observation becomes a token (an MLP to d), the per-arc
    inputs one more token; pre-norm transformer layers let every
    token see all the others, padding masked out. A learned query
    then attends over the tokens (pooling by multi-head attention,
    Lee et al., ICML 2019), and the pooled vector with the context
    token is mapped to h. Unlike the mean of DeepSets, which must
    find the curvature of the arc in an average of features of
    single points, attention can compare points with each other:
    in short test runs it was 1.6 times sharper on ln rho at
    equal steps, and still improving faster.
    """

    def __init__(self, d=64, layers=3, heads=4, out=128,
                 ctx_dim=F.CTX_DIM):
        super().__init__()
        self.emb  = nn.Sequential(nn.Linear(F.OBS_DIM, d), nn.GELU(),
                                  nn.Linear(d, d))
        self.cemb = nn.Sequential(nn.Linear(ctx_dim, d), nn.GELU(),
                                  nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0,
                                           batch_first=True,
                                           norm_first=True,
                                           activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers,
                                        enable_nested_tensor=False)
        self.query = nn.Parameter(0.1 * torch.randn(1, 1, d))
        self.pool  = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm  = nn.LayerNorm(d)
        self.out   = mlp([2 * d, 256, out])

    def forward(self, x, mask, ctx):
        tok = torch.cat([self.cemb(ctx)[:, None], self.emb(x)], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        t = self.norm(self.tf(tok, src_key_padding_mask=pad))
        p, _ = self.pool(self.query.expand(len(x), -1, -1), t, t,
                         key_padding_mask=pad)
        return self.out(torch.cat([p[:, 0], t[:, 0]], dim=1))


class NPE(nn.Module):
    """
    q(theta | arc): encoder plus a conditional neural spline flow
    on standardized theta.

    theta_mean, theta_std : arrays (6,), from the training targets
    curvature : bool, the arcs carry the curvature fit (N1b)
    encoder   : "deepsets" (N1) or "transformer" (N2)
    laplace   : bool, the arcs carry Laplace's distance rho_L, and
                the flow models the correction to it (N2b): ln rho
                is replaced inside by asinh((ln rho - ln rho_L) /
                REF_SCALE), linear to about 1 % and folding in the
                arcs where the closed form fails; where it has no
                value ln rho is kept. log_prob and sample stay in
                the units of theta, with the Jacobian of this map.
                theta_mean and theta_std are then of the internal
                variables (see internal).
    """

    def __init__(self, theta_mean, theta_std, width=128, embed=128,
                 transforms=8, hidden=(256, 256), curvature=False,
                 encoder="deepsets", laplace=False):
        super().__init__()
        if laplace and not curvature:
            raise ValueError("laplace needs curvature")
        self.curvature = curvature
        self.laplace   = laplace
        self.encoder_kind = encoder
        ctx_dim = (F.CTX_DIM + (F.CURV_DIM if curvature else 0)
                   + (F.LAP_DIM if laplace else 0))
        if encoder == "deepsets":
            self.encoder = Encoder(width, embed, ctx_dim)
        elif encoder == "transformer":
            self.encoder = TransformerEncoder(out=embed, ctx_dim=ctx_dim)
        else:
            raise ValueError(f"unknown encoder {encoder!r}")
        self.flow = zuko.flows.NSF(THETA_DIM, context=embed,
                                   transforms=transforms,
                                   hidden_features=hidden)
        self.register_buffer("mean", torch.as_tensor(theta_mean,
                                                     dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(theta_std,
                                                    dtype=torch.float32))

    @staticmethod
    def internal(theta, ctx):
        """
        The variables the flow of N2b models, and log |d/d ln rho|
        of the map (B,): theta with ln rho replaced by its scaled
        correction to Laplace's distance, where there is one.
        """
        ref, ok = F.ref_log_rho(ctx)
        d = (theta[..., 0] - ref) / F.REF_SCALE
        out = theta.clone()
        out[..., 0] = torch.where(ok, torch.asinh(d), theta[..., 0])
        logj = -np.log(F.REF_SCALE) - 0.5 * torch.log1p(d * d)
        return out, torch.where(ok, logj, torch.zeros_like(logj))

    @staticmethod
    def external(theta, ctx):
        """
        Inverse of internal: theta from the flow's variables. The
        correction is clipped to |ln rho - ln rho_L| <= MAX_DELTA,
        a factor e^10, far beyond any arc: sinh would otherwise
        turn a rare far tail sample into an overflow.
        """
        ref, ok = F.ref_log_rho(ctx)
        lim = float(np.arcsinh(MAX_DELTA / F.REF_SCALE))
        d = F.REF_SCALE * torch.sinh(theta[..., 0].clamp(-lim, lim))
        out = theta.clone()
        out[..., 0] = torch.where(ok, ref + d, theta[..., 0])
        return out

    def log_prob(self, theta, x, mask, ctx):
        """
        log q(theta | arc), in the units of theta (B,).
        """
        h = self.encoder(x, mask, ctx)
        logj = 0.0
        if self.laplace:
            theta, logj = self.internal(theta, ctx)
        z = (theta - self.mean) / self.std
        return self.flow(h).log_prob(z) - self.std.log().sum() + logj

    @torch.no_grad()
    def sample(self, n, x, mask, ctx):
        """
        n samples of theta for each arc: tensor (n, B, 6).
        """
        h = self.encoder(x, mask, ctx)
        theta = self.flow(h).sample((n,)) * self.std + self.mean
        if self.laplace:
            theta = self.external(theta, ctx.expand(n, -1, -1))
        return theta
