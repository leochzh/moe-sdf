"""Anchor selection: the interface between Part (a) and Part (b) (report Sec. 3.6).

A selection method takes surface samples (points, outward normals) and a budget K
and returns K anchors (p_j, n_j) with
  1. p_j on the surface (here: p_j is one of the given surface samples),
  2. n_j a unit, outward-oriented normal,
  3. a diverse set (no near-duplicates).

Only the uniform-random baseline lives here for now.
TODO Part (b): register farthest point sampling, curvature-weighted sampling,
clustering-based centers, etc. in ANCHOR_METHODS.
"""

import numpy as np


def uniform(points: np.ndarray, normals: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Baseline: K samples drawn uniformly at random without replacement. Returns indices."""
    return rng.choice(len(points), size=K, replace=False)


# name -> function(points, normals, K, rng) -> indices into points
ANCHOR_METHODS = {"uniform": uniform}


def select_anchors(points, normals, K: int, method: str = "uniform", seed: int = 0):
    """Return anchors (p, n), each of shape (K, 3)."""
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    if K > len(points):
        raise ValueError(f"K={K} is larger than the number of surface samples ({len(points)})")
    if method not in ANCHOR_METHODS:
        raise ValueError(f"unknown anchor method {method!r}; available: {sorted(ANCHOR_METHODS)}")
    idx = ANCHOR_METHODS[method](points, normals, K, np.random.default_rng(seed))
    p, n = points[idx], normals[idx]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return p, n
