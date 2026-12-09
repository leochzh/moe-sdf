import numpy as np
import pytest

from moe_sdf import select_anchors
from moe_sdf.data import from_mesh, mesh_sdf, pointcloud_sdf, sphere, torus, torus_sdf

trimesh = pytest.importorskip("trimesh")


def test_analytic_shapes_have_zero_sdf_on_surface_and_unit_normals():
    for shape in (sphere(n_surface=1000, n_near=10, n_box=10), torus(n_surface=1000, n_near=10, n_box=10)):
        assert np.allclose(np.linalg.norm(shape.surface_normals, axis=1), 1, atol=1e-5)
    t = torus(n_surface=1000, n_near=10, n_box=10)
    assert np.abs(torus_sdf(t.surface_points)).max() < 1e-5
    # outward normals: stepping along +n goes outside (sdf > 0)
    assert (torus_sdf(t.surface_points + 0.01 * t.surface_normals) > 0).all()


@pytest.mark.parametrize("sign_method", ["contains", "normal"])
def test_mesh_sdf_is_positive_outside(sign_method):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    pts = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.3, 0.0, 0.0]])
    d = mesh_sdf(mesh, pts, sign_method=sign_method)
    assert d[0] < 0 and d[2] < 0 and d[1] > 0
    assert abs(d[0] + 0.5) < 0.01 and abs(d[1] - 0.4) < 0.01


def test_mesh_sampling_and_unsigned_option():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    shape = from_mesh(mesh, n_surface=500, n_near=500, n_box=100)
    exact = np.linalg.norm(shape.volume_points, axis=1) - 0.5
    assert np.abs(shape.volume_sdf - exact).max() < 0.01  # icosphere ~ sphere
    unsigned = mesh_sdf(mesh, shape.volume_points, signed=False)
    assert (unsigned >= 0).all()


def test_pointcloud_sdf_sign():
    s = sphere(n_surface=20_000, n_near=10, n_box=10)
    d = pointcloud_sdf(s.surface_points, s.surface_normals, np.array([[0.0, 0, 0.2], [0, 0, 0.8]]))
    assert d[0] < 0 and d[1] > 0


def test_anchor_interface():
    s = sphere(n_surface=1000, n_near=10, n_box=10)
    p, n = select_anchors(s.surface_points, s.surface_normals, 50, seed=3)
    assert p.shape == n.shape == (50, 3)
    assert len(np.unique(p, axis=0)) == 50  # no duplicates
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        select_anchors(s.surface_points, s.surface_normals, 10, method="nope")
