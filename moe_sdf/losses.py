"""Training objective, Eqs. (11)-(14) of the report.

    L      = L_sdf + lambda_eik * L_eik + lambda_surf * L_surf
    L_sdf  = mean |f(x_i) - d_i|                                    (volume points)
    L_eik  = mean (||grad_x f(x_i)|| - 1)^2                          (volume points)
    L_surf = mean |f(s_i)| + lambda_n ||grad_x f(s_i) - n(s_i)||^2   (surface points)

The gradient terms need double back-propagation (create_graph=True).
"""

import torch

from .config import LossConfig


def gradient(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """grad_x f for a batch: f (N,), x (N, 3) -> (N, 3), differentiable."""
    return torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def compute_loss(model, batch: dict, cfg: LossConfig | None = None):
    cfg = cfg or LossConfig()
    xv = batch["volume_points"]
    xs = batch["surface_points"]
    x = torch.cat([xv, xs]).requires_grad_(True)
    f = model(x)
    need_grad = cfg.use_eik or (cfg.use_surf and cfg.lambda_n > 0)
    grad = gradient(f, x) if need_grad else None

    nv = len(xv)
    fv, fs = f[:nv], f[nv:]

    pred, target = fv, batch["volume_sdf"]
    if cfg.truncation is not None:
        pred = pred.clamp(-cfg.truncation, cfg.truncation)
        target = target.clamp(-cfg.truncation, cfg.truncation)
    l_sdf = (pred - target).abs().mean()

    total = l_sdf
    logs = {"sdf": l_sdf.detach()}
    if cfg.use_eik:
        l_eik = ((grad[:nv].norm(dim=-1) - 1.0) ** 2).mean()
        total = total + cfg.lambda_eik * l_eik
        logs["eik"] = l_eik.detach()
    if cfg.use_surf:
        l_surf = fs.abs().mean()
        if cfg.lambda_n > 0:
            l_surf = l_surf + cfg.lambda_n * ((grad[nv:] - batch["surface_normals"]) ** 2).sum(-1).mean()
        total = total + cfg.lambda_surf * l_surf
        logs["surf"] = l_surf.detach()
    logs["total"] = total.detach()
    return total, logs
