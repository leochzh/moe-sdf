"""Train an MoE-SDF on one shape.

Examples:
    python -m moe_sdf.train --shape torus --K 128 --steps 2000
    python -m moe_sdf.train --shape path/to/mesh.obj --modulation gaussian_shared --residual independent
"""

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from .anchors import ANCHOR_METHODS, select_anchors
from .config import KEYS, MODULATIONS, RESIDUALS, LossConfig, ModelConfig
from .data import ShapeData, load_shape
from .losses import compute_loss
from .model import MoESDF


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, shape: ShapeData, device, chunk=4096, near_band=0.05) -> dict:
    """Mean absolute SDF error on held-out volume points (all, and |sdf| < near_band)."""
    model.eval()
    preds = []
    for i in range(0, len(shape.volume_points), chunk):
        x = torch.as_tensor(shape.volume_points[i : i + chunk], device=device)
        preds.append(model(x).cpu().numpy())
    model.train()
    err = np.abs(np.concatenate(preds) - shape.volume_sdf)
    near = np.abs(shape.volume_sdf) < near_band
    return {"mae_all": float(err.mean()), "mae_near": float(err[near].mean())}


def train(shape: ShapeData, model_cfg: ModelConfig, loss_cfg: LossConfig, K=128, anchor_method="uniform", steps=2000, lr=1e-3,
          batch_volume=2048, batch_surface=512, seed=0, device="auto", log_every=100, sigma_init=None, verbose=True,
          anchors=None):
    """Train one model; returns (model, history). Usable from notebooks and other parts' scripts.

    anchors: optional precomputed (p, n); then K and anchor_method are ignored.
    sigma_init: optional per-anchor initial widths, shape (K,).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = pick_device(device)
    if anchors is None:
        p, n = select_anchors(shape.surface_points, shape.surface_normals, K, method=anchor_method, seed=seed)
    else:
        p, n = anchors
    model = MoESDF(p, n, model_cfg, sigma_init=sigma_init).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    history, t0 = [], time.time()
    for step in range(1, steps + 1):
        batch = shape.batch(batch_surface, batch_volume, rng, device=dev)
        loss, logs = compute_loss(model, batch, loss_cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == 1 or step == steps:
            entry = {"step": step, "time": round(time.time() - t0, 1), **{k: round(float(v), 6) for k, v in logs.items()}}
            history.append(entry)
            if verbose:
                print(" ".join(f"{k}={v}" for k, v in entry.items()), flush=True)
    return model, history


def _add_dataclass_args(parser, cls, choices):
    for f in fields(cls):
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default, metavar="BOOL")
        elif f.name in choices:
            parser.add_argument(flag, choices=choices[f.name], default=default)
        elif default is None:
            parser.add_argument(flag, type=float, default=None)
        else:
            parser.add_argument(flag, type=type(default), default=default)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="torus", help="'sphere', 'torus', 'box', 'cylinder', or a mesh file path")
    ap.add_argument("--K", type=int, default=128, help="number of experts / anchors")
    ap.add_argument("--anchor-method", default="uniform", choices=sorted(ANCHOR_METHODS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-volume", type=int, default=2048)
    ap.add_argument("--batch-surface", type=int, default=512)
    ap.add_argument("--unsigned", action="store_true", help="unsigned ground truth (see Remark 1 in the report)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default=None, help="output folder (default: runs/<shape>_K<K>_<modulation>_s<seed>)")
    _add_dataclass_args(ap, ModelConfig, {"residual": RESIDUALS, "keys": KEYS, "modulation": MODULATIONS})
    _add_dataclass_args(ap, LossConfig, {})
    args = ap.parse_args(argv)

    model_cfg = ModelConfig(**{f.name: getattr(args, f.name) for f in fields(ModelConfig)})
    loss_cfg = LossConfig(**{f.name: getattr(args, f.name) for f in fields(LossConfig)})
    signed = not args.unsigned

    shape = load_shape(args.shape, signed=signed, seed=args.seed)
    held_out = load_shape(args.shape, signed=signed, seed=args.seed + 10_000)

    model, history = train(shape, model_cfg, loss_cfg, K=args.K, anchor_method=args.anchor_method, steps=args.steps, lr=args.lr,
                           batch_volume=args.batch_volume, batch_surface=args.batch_surface, seed=args.seed, device=args.device,
                           log_every=args.log_every)
    dev = next(model.parameters()).device
    metrics = evaluate(model, held_out, dev)
    metrics["n_params"] = sum(p.numel() for p in model.parameters())
    print("eval:", json.dumps(metrics))

    stem = Path(str(args.shape)).stem
    out = Path(args.out or f"runs/{stem}_K{args.K}_{model_cfg.modulation}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "anchors": (model.p.cpu(), model.n.cpu())}, out / "model.pt")
    (out / "config.json").write_text(json.dumps({"args": vars(args), "model": model_cfg.to_dict(), "loss": loss_cfg.to_dict()}, indent=2))
    (out / "metrics.json").write_text(json.dumps({"eval": metrics, "history": history}, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
