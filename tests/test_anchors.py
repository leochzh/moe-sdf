"""Tests for Part (b): anchor selection methods and their training-free metrics."""

import numpy as np
import pytest

from moe_sdf.anchor_metrics import coverage, curvature_density_ratio, proxy_error, tangent_plane_proxy
from moe_sdf.anchors import (
    ANCHOR_METHODS,
    estimate_curvature,
    nearest_anchor_sigma,
    sampling_probabilities,
    select_anchors,
)
from moe_sdf.data import load_shape, sphere, torus

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def tor():
    return torus(n_surface=20_000, n_near=5000, n_box=1000)


@pytest.fixture(scope="module")
def box():
    return load_shape("box", n_surface=20_000, n_near=5000, n_box=1000)


@pytest.mark.parametrize("method", sorted(ANCHOR_METHODS))
def test_every_method_meets_the_interface(method, tor):
    """Requirements 1-3: anchors are surface samples, normals unit and outward, no duplicates."""
    p, n, idx = select_anchors(tor.surface_points, tor.surface_normals, 64, method=method, seed=1, return_indices=True)
    assert p.shape == n.shape == (64, 3)
    assert len(np.unique(idx)) == 64
    assert np.allclose(p, tor.surface_points[idx])
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    assert np.all(np.sum(n * tor.surface_normals[idx], axis=1) > 0.999)  # the sample's own outward normal


@pytest.mark.parametrize("method", sorted(ANCHOR_METHODS))
def test_methods_are_reproducible_given_a_seed(method, tor):
    a = select_anchors(tor.surface_points, tor.surface_normals, 32, method=method, seed=7, return_indices=True)[2]
    b = select_anchors(tor.surface_points, tor.surface_normals, 32, method=method, seed=7, return_indices=True)[2]
    assert np.array_equal(a, b)


def test_curvature_estimate_on_a_sphere_is_one_over_radius():
    s = sphere(radius=0.5, n_surface=50_000, n_near=10, n_box=10)
    c = estimate_curvature(s.surface_points, s.surface_normals)
    assert abs(c.mean() - 2.0) < 0.02 and c.std() < 0.05


def test_curvature_estimate_on_a_torus_lies_between_principal_curvatures(tor):
    """Torus (R=0.5, r=0.2): |k1| = 1/r = 5 everywhere, |k2| <= 1/0.3."""
    c = estimate_curvature(tor.surface_points, tor.surface_normals)
    assert c.max() <= 5.0 * 1.05 and c.min() >= 0.5


def test_box_curvature_is_concentrated_on_edges(box):
    """Flat faces have ~zero curvature; samples near the sharp edges have large values."""
    c = estimate_curvature(box.surface_points, box.surface_normals)
    assert np.median(c) < 0.05 * c.max()


def test_sampling_probabilities():
    c = np.array([0.0, 1.0, 3.0])
    assert np.allclose(sampling_probabilities(c, mu=1.0), 1 / 3)  # mu = 1: uniform
    pi = sampling_probabilities(c, mu=0.0)  # mu = 0: proportional to curvature
    assert np.allclose(pi, c / c.sum())
    assert np.isclose(sampling_probabilities(c, mu=0.3).sum(), 1.0)
    with pytest.raises(ValueError):
        sampling_probabilities(c, mu=1.5)


def test_fps_two_approximation_bound(tor):
    """Gonzalez: Delta_K(FPS) <= 2 * OPT <= 2 * Delta_K(any other set of K samples)."""
    pts, nrm = tor.surface_points, tor.surface_normals
    fps_cover = coverage(pts, select_anchors(pts, nrm, 64, method="fps")[0])["cover_max"]
    for method in ("uniform", "kmeans", "curvature_weighted"):
        for seed in range(3):
            other = coverage(pts, select_anchors(pts, nrm, 64, method=method, seed=seed)[0])["cover_max"]
            assert fps_cover <= 2 * other + 1e-6


def test_fps_covers_better_than_uniform(tor):
    pts, nrm = tor.surface_points, tor.surface_normals
    fps_cover = coverage(pts, select_anchors(pts, nrm, 128, method="fps")[0])["cover_max"]
    uni = [coverage(pts, select_anchors(pts, nrm, 128, method="uniform", seed=s)[0])["cover_max"] for s in range(5)]
    assert fps_cover < min(uni)


def test_curvature_fps_with_mu_one_is_fps(tor):
    pts, nrm = tor.surface_points, tor.surface_normals
    a = select_anchors(pts, nrm, 40, method="fps", seed=3, return_indices=True)[2]
    b = select_anchors(pts, nrm, 40, method="curvature_fps", seed=3, mu=1.0, return_indices=True)[2]
    assert np.array_equal(a, b)


def test_curvature_aware_methods_are_denser_on_edges(box):
    """On the box, curvature-aware methods leave smaller gaps near the sharp edges (ratio < 1)."""
    pts, nrm = box.surface_points, box.surface_normals
    c = estimate_curvature(pts, nrm)

    def ratio(method):
        return np.mean([
            curvature_density_ratio(pts, c, select_anchors(pts, nrm, 128, method=method, seed=s, curvature=c)[0])
            for s in range(3)
        ])

    assert ratio("curvature_weighted") < ratio("uniform") - 0.05
    assert ratio("curvature_fps") < ratio("fps") - 0.05
    assert 0.8 < ratio("fps") < 1.2  # FPS spreads evenly


def test_nearest_anchor_sigma():
    p = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.float32)
    assert np.allclose(nearest_anchor_sigma(p, k_sigma=1), [1, 1, 2])
    assert np.allclose(nearest_anchor_sigma(p, k_sigma=2), [2, 1.5, 2.5])


def test_tangent_plane_proxy_is_exact_for_a_plane():
    """All anchors on the plane z = 0 with normal +z: f_0(x) = z exactly."""
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(-1, 1, (50, 2)), np.zeros(50)]
    n = np.tile([0.0, 0.0, 1.0], (50, 1))
    x = rng.uniform(-1, 1, (200, 3))
    assert np.allclose(tangent_plane_proxy(p, n, 0.2, x), x[:, 2], atol=1e-5)


def test_proxy_improves_with_more_anchors(tor):
    pts, nrm = tor.surface_points, tor.surface_normals
    errs = []
    for K in (32, 512):
        p, n = select_anchors(pts, nrm, K, method="fps")
        errs.append(proxy_error(tor, p, n, nearest_anchor_sigma(p))["proxy_mae_near"])
    assert errs[1] < 0.5 * errs[0]
