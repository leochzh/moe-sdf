"""The MoE-SDF model (report Secs. 3.2-3.3, Algorithm 1).

    f_theta(x) = sum_j a~(x, j) * e_j(x)                          Eq. (4)
    e_j(x)     = h_j(x) + n_j^T (x - p_j)                          Eq. (3)
    a~(x, j)   = softmax_j( q_phi(x)^T k_j / tau - g_j(r_j(x)) )   Eq. (8)

The anchors (p_j, n_j) are fixed inputs (buffers, not parameters); they come
from an anchor-selection procedure (Part (b), see anchors.py).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .penalties import GaussianPenalty, make_penalty


def _activation(name: str) -> nn.Module:
    if name == "softplus":
        return nn.Softplus(beta=100)  # smooth ReLU, as in IGR
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown activation {name!r}")


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int, activation: str) -> nn.Sequential:
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), _activation(activation)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class BatchedMLP(nn.Module):
    """K independent MLPs evaluated in parallel ("independent experts", h_j = MLP_j).

    Input (N, K, in_dim) -> output (N, K, out_dim); expert j only sees slice [:, j].
    """

    def __init__(self, K: int, in_dim: int, hidden: int, out_dim: int, layers: int, activation: str):
        super().__init__()
        dims = [in_dim] + [hidden] * layers + [out_dim]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            bound = 1.0 / math.sqrt(a)  # same as nn.Linear's default init
            self.weights.append(nn.Parameter(torch.empty(K, a, b).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(K, b).uniform_(-bound, bound)))
        self.act = _activation(activation)

    def zero_last_layer(self):
        nn.init.zeros_(self.weights[-1])
        nn.init.zeros_(self.biases[-1])

    def forward(self, z):
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = torch.einsum("nki,kio->nko", z, w) + b
            if i < last:
                z = self.act(z)
        return z


class MoESDF(nn.Module):
    """Mixture-of-experts SDF with (optionally distance-modulated) attention.

    Args:
        anchor_points:  (K, 3) anchor positions p_j on the surface.
        anchor_normals: (K, 3) outward unit normals n_j (re-normalized here).
        cfg:            design switches (Table 2).
        sigma_init:     optional per-anchor initial widths (K,) for the Gaussian
                        penalty; overrides cfg.sigma_init. Part (b) uses this to
                        test the nearest-anchor initialization.
    """

    def __init__(self, anchor_points, anchor_normals, cfg: ModelConfig | None = None, sigma_init=None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        p = torch.as_tensor(anchor_points, dtype=torch.float32)
        n = torch.as_tensor(anchor_normals, dtype=torch.float32)
        if p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape:
            raise ValueError("anchor_points and anchor_normals must both have shape (K, 3)")
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("p", p)
        self.register_buffer("n", n)
        K = p.shape[0]
        self.K = K

        # Query network q_phi : R^3 -> R^d.
        self.query_net = mlp(3, cfg.hidden, cfg.d, cfg.query_layers, cfg.activation)

        # Per-anchor context vectors c_j (needed by the shared residual and by tied keys).
        needs_ctx = cfg.residual == "shared" or cfg.keys == "tied"
        self.ctx = nn.Parameter(0.1 * torch.randn(K, cfg.ctx_dim)) if needs_ctx else None

        # Keys: free k_j, or tied k_j = kappa_psi(p_j, c_j).
        if cfg.keys == "free":
            self.free_keys = nn.Parameter(torch.randn(K, cfg.d) / math.sqrt(cfg.d))
            self.key_net = None
        else:
            self.free_keys = None
            self.key_net = mlp(3 + cfg.ctx_dim, cfg.hidden, cfg.d, 2, cfg.activation)

        # Residuals h_j. The last layer starts at zero, so at initialization the
        # model is exactly the attention-weighted blend of tangent planes (Eq. 2).
        if cfg.residual == "shared":
            self.res_net = mlp(3 + cfg.ctx_dim, cfg.res_hidden, 1, cfg.res_layers, cfg.activation)
            nn.init.zeros_(self.res_net[-1].weight)
            nn.init.zeros_(self.res_net[-1].bias)
        else:
            self.res_net = BatchedMLP(K, 3, cfg.res_hidden, 1, cfg.res_layers, cfg.activation)
            self.res_net.zero_last_layer()

        # Temperature tau > 0, stored as log(tau).
        log_tau = torch.tensor(math.log(cfg.tau))
        if cfg.learn_tau:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)

        # Distance penalty g_{psi,j} (Sec. 3.3).
        self.penalty = make_penalty(cfg.modulation, K, cfg.sigma_init if sigma_init is None else sigma_init, cfg.poly_degree)

    # ------------------------------------------------------------------ pieces
    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def keys(self) -> torch.Tensor:
        """k_j for all anchors, shape (K, d)."""
        if self.free_keys is not None:
            return self.free_keys
        return self.key_net(torch.cat([self.p, self.ctx], dim=-1))

    def query(self, x: torch.Tensor) -> torch.Tensor:
        """q_phi(x), shape (N, d)."""
        return self.query_net(x)

    def residuals(self, rel: torch.Tensor) -> torch.Tensor:
        """h_j(x) from the relative coordinates rel = x - p_j, shape (N, K)."""
        if self.cfg.residual == "shared":
            ctx = self.ctx.unsqueeze(0).expand(rel.shape[0], -1, -1)
            return self.res_net(torch.cat([rel, ctx], dim=-1)).squeeze(-1)
        return self.res_net(rel).squeeze(-1)

    def attention_logits(self, x: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
        """Unmodulated logits q_phi(x)^T k_j / tau, shape (N, K)."""
        return self.query(x) @ self.keys().T / self.tau

    def attention(self, x: torch.Tensor, r2: torch.Tensor | None = None) -> torch.Tensor:
        """Attention weights a~(x, j), shape (N, K).

        For every modulation except the negative control these sum to one.
        Part (c) can override this method to plug in linear attention.
        """
        if r2 is None:
            rel = x.unsqueeze(1) - self.p.unsqueeze(0)
            r2 = (rel * rel).sum(-1)
        logits = self.attention_logits(x, r2)
        g = self.penalty(r2)
        if self.cfg.modulation == "unrenormalized":
            # Remark 2: multiply the probabilities of Eq. (5) by w = exp(-g) WITHOUT renormalizing.
            return F.softmax(logits, dim=-1) * torch.exp(-g)
        return F.softmax(logits - g, dim=-1)  # Eq. (8)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, return_parts: bool = False):
        """f_theta(x) for x of shape (N, 3); returns shape (N,).

        With return_parts=True also returns a dict with the attention weights,
        tangent-plane distances ell_j and residuals h_j (all (N, K)).
        """
        rel = x.unsqueeze(1) - self.p.unsqueeze(0)  # (N, K, 3): x - p_j
        r2 = (rel * rel).sum(-1)  # (N, K): r_j(x)^2
        ell = (rel * self.n.unsqueeze(0)).sum(-1)  # (N, K): Eq. (2)
        a = self.attention(x, r2)  # (N, K): Eq. (8)
        h = self.residuals(rel)  # (N, K)
        e = h + ell  # Eq. (3)
        f = (a * e).sum(-1)  # Eq. (4)
        if return_parts:
            return f, {"attention": a, "ell": ell, "residual": h}
        return f

    # --------------------------------------------------- Proposition 1 (Part c)
    def augmented_qk(self, x: torch.Tensor):
        """Augmented query q~(x) (N, d+5) and keys k~_j (K, d+5) of Proposition 1.

        Only defined for Gaussian modulation. Then
            softmax_j(q~(x)^T k~_j) = a~(x, j),
        i.e. the modulated model is ordinary softmax attention (Remark 4), which
        is the starting point of the linear-attention variant (Part (c)).
        """
        if not isinstance(self.penalty, GaussianPenalty) or self.cfg.modulation == "unrenormalized":
            raise ValueError("augmented_qk requires modulation 'gaussian_shared' or 'gaussian_per_expert'")
        sigma2 = (self.penalty.sigma() ** 2).expand(self.K)  # (K,)
        q = self.query(x) / self.tau
        ones = torch.ones_like(x[:, :1])
        q_aug = torch.cat([q, x, (x * x).sum(-1, keepdim=True), ones], dim=-1)
        k_aug = torch.cat(
            [
                self.keys(),
                self.p / sigma2.unsqueeze(-1),
                (-1.0 / (2.0 * sigma2)).unsqueeze(-1),
                (-(self.p * self.p).sum(-1) / (2.0 * sigma2)).unsqueeze(-1),
            ],
            dim=-1,
        )
        return q_aug, k_aug
