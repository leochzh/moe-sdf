"""Training-free quality measures for an anchor set (Part (b), report Sec. 3.6).

    coverage            covering radius Delta_K and mean coverage distance, Eq. (cover)
    curvature_density_ratio  coverage distance in curved vs. flat regions (< 1: denser where curved)
    tangent_plane_proxy   the fixed blend f_0 of the evaluation protocol (h_j = 0,
                          attention driven by distance only)
"""

import numpy as np
import torch
from scipy.spatial import cKDTree


def coverage(surface_points, anchor_points) -> dict:
    """Delta_K = max_i min_j ||s_i - p_j||, and its mean over the samples."""
    d, _ = cKDTree(np.asarray(anchor_points, dtype=np.float64)).query(np.asarray(surface_points, dtype=np.float64))
    return {"cover_max": float(d.max()), "cover_mean": float(d.mean())}


def curvature_density_ratio(surface_points, curvature, anchor_points, quantile: float = 0.8) -> float:
    """How much denser the anchors are where the surface is curved.

    Mean distance from a sample to its nearest anchor over the most curved samples
    (above the curvature quantile), divided by the same mean over the other samples.
    About 1 for evenly spread anchors; below 1 when anchors are denser in curved regions,
    as Remark (density) of the report asks for.

    (Counting the anchors that land in the curved region is misleading: weighted FPS
    "snaps" anchors onto local curvature maxima without changing the density much.)
    """
    curvature = np.asarray(curvature)
    d, _ = cKDTree(np.asarray(anchor_points, dtype=np.float64)).query(np.asarray(surface_points, dtype=np.float64))
    high = curvature > np.quantile(curvature, quantile)
    return float(d[high].mean() / d[~high].mean())


@torch.no_grad()
def tangent_plane_proxy(anchor_points, anchor_normals, sigma, query, chunk: int = 4096) -> np.ndarray:
    """f_0(x) = sum_j softmax_j(-||x - p_j||^2 / (2 sigma_j^2)) * n_j^T (x - p_j).

    This is the model of Eq. (4) with h_j = 0 and attention driven by distance only, so no
    learned component can compensate for a poor anchor set. sigma: scalar or shape (K,).
    """
    p = torch.as_tensor(np.asarray(anchor_points), dtype=torch.float32)
    n = torch.as_tensor(np.asarray(anchor_normals), dtype=torch.float32)
    s2 = torch.as_tensor(np.asarray(sigma), dtype=torch.float32) ** 2
    out = []
    for i in range(0, len(query), chunk):
        x = torch.as_tensor(np.asarray(query[i : i + chunk]), dtype=torch.float32)
        rel = x[:, None, :] - p[None]
        a = torch.softmax(-(rel * rel).sum(-1) / (2 * s2), dim=-1)
        out.append((a * (rel * n[None]).sum(-1)).sum(-1))
    return torch.cat(out).numpy()


def proxy_error(shape, anchor_points, anchor_normals, sigma, near_band: float = 0.05) -> dict:
    """Mean absolute error of f_0 against the ground-truth SDF of the shape's volume points."""
    f0 = tangent_plane_proxy(anchor_points, anchor_normals, sigma, shape.volume_points)
    err = np.abs(f0 - shape.volume_sdf)
    near = np.abs(shape.volume_sdf) < near_band
    return {"proxy_mae_all": float(err.mean()), "proxy_mae_near": float(err[near].mean())}
