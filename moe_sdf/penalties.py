"""Distance penalties g_{psi,j}(r) for the modulated attention (Sec. 3.3).

The modulated attention is implemented in logit form, Eq. (8):
    a~(x, j) = softmax_j( q(x)^T k_j / tau - g_j(r_j(x)) ).

Each penalty takes the squared distances r2 = ||x - p_j||^2 of shape (N, K) and
returns g of shape (N, K). Working with r^2 avoids the undefined gradient of
||x - p_j|| at x = p_j, which happens whenever a surface sample coincides with an anchor.
"""

import torch
import torch.nn.functional as F
from torch import nn


def inv_softplus(y: torch.Tensor) -> torch.Tensor:
    """Inverse of softplus, for initializing a parameter so that softplus(param) = y."""
    y = torch.as_tensor(y, dtype=torch.float32)
    return y + torch.log(-torch.expm1(-y))


class NoPenalty(nn.Module):
    """g = 0: plain softmax attention, Eq. (5)."""

    def forward(self, r2):
        return torch.zeros_like(r2)


class GaussianPenalty(nn.Module):
    """g_j(r) = r^2 / (2 sigma_j^2) with sigma = softplus(rho) > 0.

    per_expert=False: one shared learnable sigma.
    per_expert=True:  one learnable sigma_j per anchor.
    """

    def __init__(self, K: int, sigma_init, per_expert: bool):
        super().__init__()
        s = torch.as_tensor(sigma_init, dtype=torch.float32)
        if per_expert:
            if s.ndim == 0:
                s = s.expand(K).clone()
            if s.shape != (K,):
                raise ValueError(f"per-expert sigma_init must be a scalar or have shape ({K},), got {tuple(s.shape)}")
        elif s.ndim > 0:
            s = s.mean()
        self.per_expert = per_expert
        self.rho = nn.Parameter(inv_softplus(s))

    def sigma(self) -> torch.Tensor:
        """sigma (scalar) or sigma_j (shape (K,))."""
        return F.softplus(self.rho)

    def forward(self, r2):
        return r2 / (2.0 * self.sigma() ** 2)


class PolynomialPenalty(nn.Module):
    """g(r) = sum_{m=1}^{M} softplus(beta_m) r^m: non-decreasing for r >= 0.

    Initialized close to the Gaussian penalty with width sigma_init (quadratic
    coefficient 1/(2 sigma^2), the other coefficients small).
    """

    def __init__(self, degree: int, sigma_init, eps: float = 1e-12):
        super().__init__()
        s = float(torch.as_tensor(sigma_init, dtype=torch.float32).mean())
        coeffs = torch.full((degree,), 1e-3)
        if degree >= 2:
            coeffs[1] = 1.0 / (2.0 * s * s)
        self.beta = nn.Parameter(inv_softplus(coeffs))
        self.eps = eps

    def forward(self, r2):
        r = torch.sqrt(r2 + self.eps)
        c = F.softplus(self.beta)
        powers = torch.stack([r ** (m + 1) for m in range(len(c))], dim=-1)  # (N, K, M)
        return powers @ c


class FreeformPenalty(nn.Module):
    """g(r) = softplus(MLP_psi(r)): most flexible, no monotonicity guarantee."""

    def __init__(self, hidden: int = 32, eps: float = 1e-12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Softplus(), nn.Linear(hidden, hidden), nn.Softplus(), nn.Linear(hidden, 1))
        self.eps = eps

    def forward(self, r2):
        r = torch.sqrt(r2 + self.eps)
        return F.softplus(self.net(r.unsqueeze(-1))).squeeze(-1)


def make_penalty(modulation: str, K: int, sigma_init, poly_degree: int) -> nn.Module:
    if modulation == "none":
        return NoPenalty()
    if modulation in ("gaussian_shared", "unrenormalized"):
        # The unrenormalized negative control (Remark 2) uses the shared Gaussian weight w = exp(-g).
        return GaussianPenalty(K, sigma_init, per_expert=False)
    if modulation == "gaussian_per_expert":
        return GaussianPenalty(K, sigma_init, per_expert=True)
    if modulation == "polynomial":
        return PolynomialPenalty(poly_degree, sigma_init)
    if modulation == "freeform":
        return FreeformPenalty()
    raise ValueError(f"unknown modulation {modulation!r}")


__all__ = ["make_penalty", "GaussianPenalty", "PolynomialPenalty", "FreeformPenalty", "NoPenalty", "inv_softplus"]
