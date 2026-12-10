"""Anchor selection (Part (b), report Sec. 3.6).

Interface (fixed by Part (a)): a selection method takes surface samples (points,
outward normals) and a budget K and returns K anchors (p_j, n_j) with
  1. p_j on the surface (here: p_j is one of the given surface samples),
  2. n_j a unit, outward-oriented normal (the chosen sample's normal),
  3. a diverse set (no near-duplicates).

Every method has the signature
    method(points, normals, K, rng, **opts) -> K distinct indices into points
and is registered in ANCHOR_METHODS, so it is available everywhere by name
(e.g. `python -m moe_sdf.train --anchor-method fps`).

Methods (Table 3 of the report):
    uniform             uniform random sampling (baseline)
    fps                 farthest point sampling (greedy K-center)
    curvature_weighted  random sampling with probabilities pi_i, Eq. (pi)
    kmeans              sample closest to each K-means centroid
    curvature_fps       curvature-adaptive FPS: argmax_i sqrt(pi_i) * dist(s_i, P)
"""

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_K_NB = 10  # neighbours used by the curvature estimate, Eq. (curv)
DEFAULT_MU = 0.25  # uniform floor in the sampling probabilities, Eq. (pi)


# ------------------------------------------------------------------ curvature
def estimate_curvature(points, normals, k_nb: int = DEFAULT_K_NB) -> np.ndarray:
    """Normal-variation curvature estimate, Eq. (curv) of the report:

        kappa_i = mean_{l in N_i} ||n_i - n_l|| / ||s_i - s_l||

    over the k_nb nearest samples. Each ratio lies between the smallest and largest
    principal curvature magnitudes, so kappa_i is a curvature magnitude averaged over
    directions. Assumes consistently oriented normals.
    """
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    dist, nb = cKDTree(points).query(points, k=k_nb + 1)
    dist, nb = dist[:, 1:], nb[:, 1:]  # drop the point itself
    dn = np.linalg.norm(normals[:, None, :] - normals[nb], axis=-1)
    valid = dist > 1e-9  # ignore exact duplicates
    ratio = np.where(valid, dn / np.maximum(dist, 1e-9), 0.0)
    return (ratio.sum(1) / np.maximum(valid.sum(1), 1)).astype(np.float32)


def sampling_probabilities(curvature, mu: float = DEFAULT_MU) -> np.ndarray:
    """pi_i proportional to mu + (1 - mu) * kappa_i / mean(kappa), Eq. (pi). Sums to 1."""
    if not 0.0 <= mu <= 1.0:
        raise ValueError(f"mu must be in [0, 1], got {mu}")
    c = np.asarray(curvature, dtype=np.float64)
    mean = c.mean()
    rel = c / mean if mean > 0 else np.ones_like(c)
    pi = mu + (1.0 - mu) * rel
    return pi / pi.sum()


def _probabilities(points, normals, opts) -> np.ndarray:
    """pi_i from opts: reuse opts['curvature'] if given (it is costly to recompute)."""
    curv = opts.get("curvature")
    if curv is None:
        curv = estimate_curvature(points, normals, opts.get("k_nb", DEFAULT_K_NB))
    return sampling_probabilities(curv, opts.get("mu", DEFAULT_MU))


# -------------------------------------------------------------------- methods
def uniform(points, normals, K, rng, **opts):
    """Baseline: K samples drawn uniformly at random without replacement."""
    return rng.choice(len(points), size=K, replace=False)


def _farthest_point(points, K, rng, weight=None):
    """Greedy (weighted) farthest point sampling in O(K L).

    Picks argmax_i weight_i * min_{l chosen} ||s_i - p_l||; the start sample is random.
    weight=None is plain FPS, whose covering radius is at most twice the optimum (Gonzalez).
    """
    pts = np.asarray(points, dtype=np.float32)
    w = np.ones(len(pts), dtype=np.float32) if weight is None else np.asarray(weight, dtype=np.float32)
    idx = np.empty(K, dtype=np.int64)
    idx[0] = rng.integers(len(pts))
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for j in range(1, K):
        idx[j] = int(np.argmax(w * d))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[j]], axis=1))
    return idx


def fps(points, normals, K, rng, **opts):
    """Farthest point sampling: spreads anchors evenly, ignoring curvature."""
    return _farthest_point(points, K, rng)


def curvature_weighted(points, normals, K, rng, **opts):
    """K samples without replacement with probabilities pi_i (denser where curved)."""
    return rng.choice(len(points), size=K, replace=False, p=_probabilities(points, normals, opts))


def curvature_fps(points, normals, K, rng, **opts):
    """Curvature-adaptive FPS: FPS with distances scaled by sqrt(pi_i).

    Target spacing ~ pi_i^(-1/2), i.e. anchor density ~ pi_i, while keeping FPS's
    diversity. Reduces to FPS for mu = 1.
    """
    return _farthest_point(points, K, rng, weight=np.sqrt(_probabilities(points, normals, opts)))


def kmeans(points, normals, K, rng, **opts):
    """K-means (Lloyd, k-means++ init) on positions; for each cluster the sample closest
    to its centroid (centroids lie off a curved surface, violating requirement 1).

    opts: max_iter (default 100), fit_points (fit on a random subset of this many
    samples to save time; default: all).
    """
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    pts = np.asarray(points, dtype=np.float32)
    fit = pts.astype(np.float64)
    n_fit = opts.get("fit_points")
    if n_fit is not None and n_fit < len(pts):
        fit = fit[rng.choice(len(pts), size=n_fit, replace=False)]
    km = KMeans(n_clusters=K, init="k-means++", n_init=1, max_iter=opts.get("max_iter", 100),
                random_state=int(rng.integers(2**31 - 1)))
    # Single-threaded: multithreaded sums run in a varying order, so results would differ
    # slightly between runs with the same seed.
    with threadpool_limits(limits=1):
        km.fit(fit)
    return _nearest_unique(pts, km.cluster_centers_)


def _nearest_unique(points, centers, k=16):
    """Index of the sample nearest to each center, without repeating a sample."""
    tree = cKDTree(points)
    _, cand = tree.query(centers, k=min(k, len(points)))
    used, out = set(), []
    for c, row in zip(centers, cand):
        pick = next((int(i) for i in row if int(i) not in used), None)
        if pick is None:  # all k candidates taken: fall back to a full search
            order = np.argsort(np.linalg.norm(points - c, axis=1))
            pick = next(int(i) for i in order if int(i) not in used)
        used.add(pick)
        out.append(pick)
    return np.array(out, dtype=np.int64)


# name -> function(points, normals, K, rng, **opts) -> indices into points
ANCHOR_METHODS = {
    "uniform": uniform,
    "fps": fps,
    "curvature_weighted": curvature_weighted,
    "kmeans": kmeans,
    "curvature_fps": curvature_fps,
}


def select_anchors(points, normals, K: int, method: str = "uniform", seed: int = 0, return_indices: bool = False, **opts):
    """Return anchors (p, n), each of shape (K, 3); with return_indices also the sample indices.

    Extra keyword options (curvature, mu, k_nb, max_iter, fit_points) are passed to the method.
    """
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    if K > len(points):
        raise ValueError(f"K={K} is larger than the number of surface samples ({len(points)})")
    if method not in ANCHOR_METHODS:
        raise ValueError(f"unknown anchor method {method!r}; available: {sorted(ANCHOR_METHODS)}")
    idx = np.asarray(ANCHOR_METHODS[method](points, normals, K, np.random.default_rng(seed), **opts))
    if len(np.unique(idx)) != K:
        raise RuntimeError(f"method {method!r} returned duplicate anchors")
    p, n = points[idx], normals[idx]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return (p, n, idx) if return_indices else (p, n)


def nearest_anchor_sigma(anchor_points, k_sigma: int = 3) -> np.ndarray:
    """Initial per-expert widths sigma_j^(0) = mean distance to the k_sigma nearest
    other anchors, Eq. (sigmainit) of the report. Shape (K,)."""
    p = np.asarray(anchor_points, dtype=np.float64)
    d, _ = cKDTree(p).query(p, k=k_sigma + 1)
    return d[:, 1:].mean(1).astype(np.float32)
