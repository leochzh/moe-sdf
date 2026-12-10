"""Shapes, ground-truth SDF values and training-point sampling (report Sec. 3.4).

Sign convention (Eq. 1): sdf > 0 OUTSIDE the surface, sdf < 0 INSIDE.
(Note: trimesh's own `signed_distance` uses the opposite sign; we do not use it.)

Training points, Sec. 3.4:
  (i)   surface samples s_i with normals n(s_i),
  (ii)  near-surface points s + eps, eps ~ N(0, sigma_n^2 I), at several noise scales,
  (iii) points uniform in a bounding box.

All shapes are normalized so they fit inside [-0.9, 0.9]^3; box samples are drawn from
[-1, 1]^3. (Final preprocessing choices belong to Part (d).)
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

DEFAULT_NOISE_SCALES = (0.005, 0.05)


@dataclass
class ShapeData:
    """Pre-sampled pools for one shape; minibatches are drawn from these."""

    surface_points: np.ndarray  # (Ms, 3)
    surface_normals: np.ndarray  # (Ms, 3), outward unit normals
    volume_points: np.ndarray  # (Mv, 3), near-surface + box points
    volume_sdf: np.ndarray  # (Mv,), ground truth d_i = sdf(x_i)
    name: str = "shape"

    def batch(self, n_surface: int, n_volume: int, rng: np.random.Generator, device="cpu") -> dict:
        si = rng.integers(0, len(self.surface_points), n_surface)
        vi = rng.integers(0, len(self.volume_points), n_volume)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        return {
            "surface_points": t(self.surface_points[si]),
            "surface_normals": t(self.surface_normals[si]),
            "volume_points": t(self.volume_points[vi]),
            "volume_sdf": t(self.volume_sdf[vi]),
        }


def _near_and_box(surface_points, n_near, n_box, noise_scales, box, rng):
    base = surface_points[rng.integers(0, len(surface_points), n_near)]
    scales = np.asarray(noise_scales)[rng.integers(0, len(noise_scales), n_near)]
    near = base + rng.normal(size=base.shape) * scales[:, None]
    uniform = rng.uniform(-box, box, size=(n_box, 3))
    return np.concatenate([near, uniform]).astype(np.float32)


# ---------------------------------------------------------------- analytic shapes
def sphere(radius=0.5, n_surface=50_000, n_near=50_000, n_box=12_500, noise_scales=DEFAULT_NOISE_SCALES, box=1.0, signed=True, seed=0):
    """Sphere centered at the origin; exact SDF ||x|| - r. Useful for tests."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n_surface, 3))
    normals = v / np.linalg.norm(v, axis=1, keepdims=True)
    pts = radius * normals
    vol = _near_and_box(pts, n_near, n_box, noise_scales, box, rng)
    sdf = np.linalg.norm(vol, axis=1) - radius
    if not signed:
        sdf = np.abs(sdf)
    return ShapeData(pts.astype(np.float32), normals.astype(np.float32), vol, sdf.astype(np.float32), "sphere")


def torus_sdf(x, R=0.5, r=0.2):
    """Exact SDF of a torus around the y-axis."""
    q = np.stack([np.linalg.norm(x[:, [0, 2]], axis=1) - R, x[:, 1]], axis=1)
    return np.linalg.norm(q, axis=1) - r


def torus(R=0.5, r=0.2, n_surface=50_000, n_near=50_000, n_box=12_500, noise_scales=DEFAULT_NOISE_SCALES, box=1.0, signed=True, seed=0):
    """Torus around the y-axis; exact SDF, non-convex, with varying curvature."""
    rng = np.random.default_rng(seed)
    pts, normals = [], []
    while sum(len(p) for p in pts) < n_surface:
        u = rng.uniform(0, 2 * np.pi, n_surface)
        v = rng.uniform(0, 2 * np.pi, n_surface)
        keep = rng.uniform(0, 1, n_surface) < (R + r * np.cos(v)) / (R + r)  # area-uniform
        u, v = u[keep], v[keep]
        nrm = np.stack([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)], axis=1)
        center = np.stack([R * np.cos(u), np.zeros_like(u), R * np.sin(u)], axis=1)
        pts.append(center + r * nrm)
        normals.append(nrm)
    pts = np.concatenate(pts)[:n_surface]
    normals = np.concatenate(normals)[:n_surface]
    vol = _near_and_box(pts, n_near, n_box, noise_scales, box, rng)
    sdf = torus_sdf(vol, R, r)
    if not signed:
        sdf = np.abs(sdf)
    return ShapeData(pts.astype(np.float32), normals.astype(np.float32), vol, sdf.astype(np.float32), "torus")


# --------------------------------------------------------------------- meshes
def normalize_mesh(mesh, extent=0.9):
    """Bounding-box center at 0, max |coordinate| = extent (in place; returns the mesh)."""
    lo, hi = mesh.bounds
    mesh.apply_translation(-(lo + hi) / 2)
    mesh.apply_scale(extent / np.abs(mesh.vertices).max())
    return mesh


def load_mesh(path, extent=0.9):
    """Load a mesh file and normalize it."""
    import trimesh

    return normalize_mesh(trimesh.load(path, force="mesh"), extent)


def primitive_mesh(name):
    """Watertight test meshes with sharp features, for the curvature-aware methods:
    'box' (flat faces, sharp edges and corners) and 'cylinder' (flat caps, curved side)."""
    import trimesh

    if name == "box":
        mesh = trimesh.creation.box(extents=(1.0, 0.6, 0.4))
    elif name == "cylinder":
        mesh = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=128)
    else:
        raise ValueError(f"unknown primitive {name!r}")
    return normalize_mesh(mesh)


def mesh_sdf(mesh, points, signed=True, sign_method="auto"):
    """SDF of points w.r.t. a mesh, positive outside.

    sign_method:
      "contains" - inside/outside test by ray casting; needs a watertight mesh.
      "normal"   - sign of n_f^T (x - closest point) using the closest face's normal;
                   works on non-watertight meshes but can be wrong near thin parts.
      "auto"     - "contains" if the mesh is watertight, else "normal".
    """
    import trimesh

    closest, dist, tri = trimesh.proximity.closest_point(mesh, points)
    if not signed:
        return dist.astype(np.float32)
    if sign_method == "auto":
        sign_method = "contains" if mesh.is_watertight else "normal"
    if sign_method == "contains":
        inside = mesh.contains(points)
    elif sign_method == "normal":
        inside = np.einsum("ij,ij->i", points - closest, mesh.face_normals[tri]) < 0
    else:
        raise ValueError(f"unknown sign_method {sign_method!r}")
    return np.where(inside, -dist, dist).astype(np.float32)


def from_mesh(mesh, n_surface=100_000, n_near=100_000, n_box=25_000, noise_scales=DEFAULT_NOISE_SCALES, box=1.0, signed=True, sign_method="auto", seed=0, name="mesh"):
    import trimesh

    rng = np.random.default_rng(seed)
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_surface, seed=seed)
    normals = mesh.face_normals[face_idx]
    vol = _near_and_box(pts, n_near, n_box, noise_scales, box, rng)
    sdf = mesh_sdf(mesh, vol, signed=signed, sign_method=sign_method)
    return ShapeData(pts.astype(np.float32), normals.astype(np.float32), vol, sdf, name)


# ---------------------------------------------------------------- point clouds
def pointcloud_sdf(points, normals, query, signed=True):
    """Approximate SDF from an oriented point cloud: distance to the nearest sample,
    signed by that sample's normal. Accurate only when the samples are dense."""
    dist, idx = cKDTree(points).query(query)
    if not signed:
        return dist.astype(np.float32)
    side = np.einsum("ij,ij->i", query - points[idx], normals[idx])
    return np.where(side < 0, -dist, dist).astype(np.float32)


def from_pointcloud(points, normals, n_near=100_000, n_box=25_000, noise_scales=DEFAULT_NOISE_SCALES, box=1.0, signed=True, seed=0, name="pointcloud"):
    rng = np.random.default_rng(seed)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    vol = _near_and_box(points, n_near, n_box, noise_scales, box, rng)
    sdf = pointcloud_sdf(points, normals, vol, signed=signed)
    return ShapeData(points.astype(np.float32), normals.astype(np.float32), vol, sdf, name)


def load_shape(spec: str, signed=True, seed=0, **kw) -> ShapeData:
    """'sphere', 'torus', 'box', 'cylinder', or a path to a mesh file (.obj, .off, .ply, .stl, ...)."""
    if spec == "sphere":
        return sphere(signed=signed, seed=seed, **kw)
    if spec == "torus":
        return torus(signed=signed, seed=seed, **kw)
    if spec in ("box", "cylinder"):
        return from_mesh(primitive_mesh(spec), signed=signed, seed=seed, name=spec, **kw)
    return from_mesh(load_mesh(spec), signed=signed, seed=seed, name=str(spec), **kw)
