import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from moe_sdf import LossConfig, ModelConfig, MoESDF, compute_loss, select_anchors
from moe_sdf.config import MODULATIONS
from moe_sdf.data import sphere, torus

torch.manual_seed(0)
SMALL = dict(d=8, hidden=32, query_layers=2, res_hidden=16, res_layers=1, ctx_dim=4)


def make_model(K=16, **kw):
    shape = sphere(n_surface=2000, n_near=100, n_box=100)
    p, n = select_anchors(shape.surface_points, shape.surface_normals, K)
    return MoESDF(p, n, ModelConfig(**{**SMALL, **kw})), shape


@pytest.mark.parametrize("modulation", [m for m in MODULATIONS if m != "unrenormalized"])
def test_attention_is_a_partition_of_unity(modulation):
    model, _ = make_model(modulation=modulation)
    x = torch.rand(64, 3) * 2 - 1
    a = model.attention(x)
    assert a.shape == (64, 16)
    assert torch.all(a >= 0)
    assert torch.allclose(a.sum(-1), torch.ones(64), atol=1e-5)


def test_unrenormalized_control_collapses_far_from_anchors():
    """Remark 2: without renormalization the weights vanish far away, so f -> 0."""
    model, _ = make_model(modulation="unrenormalized", sigma_init=0.1)
    far = torch.tensor([[5.0, 5.0, 5.0]])
    assert model.attention(far).sum() < 1e-6
    renorm, _ = make_model(modulation="gaussian_shared", sigma_init=0.1)
    assert torch.allclose(renorm.attention(far).sum(), torch.tensor(1.0), atol=1e-5)


@pytest.mark.parametrize("modulation", ["gaussian_shared", "gaussian_per_expert"])
@pytest.mark.parametrize("keys", ["free", "tied"])
def test_proposition_1_augmented_space(modulation, keys):
    """softmax(q~^T k~_j) equals the modulated attention a~(x, j)."""
    sigma = torch.rand(16) * 0.3 + 0.05 if modulation == "gaussian_per_expert" else 0.2
    model, _ = make_model(modulation=modulation, keys=keys)
    if modulation == "gaussian_per_expert":
        model = MoESDF(model.p, model.n, model.cfg, sigma_init=sigma)
    x = torch.rand(32, 3) * 2 - 1
    q_aug, k_aug = model.augmented_qk(x)
    assert q_aug.shape == (32, SMALL["d"] + 5) and k_aug.shape == (16, SMALL["d"] + 5)
    a_aug = F.softmax(q_aug @ k_aug.T, dim=-1)
    assert torch.allclose(a_aug, model.attention(x), atol=1e-5)


@pytest.mark.parametrize("residual", ["shared", "independent"])
def test_initial_model_is_blend_of_tangent_planes(residual):
    """Residual output layer starts at zero, so f = sum_j a_j * ell_j at init."""
    model, _ = make_model(residual=residual)
    x = torch.rand(16, 3) * 2 - 1
    f, parts = model(x, return_parts=True)
    assert torch.allclose(parts["residual"], torch.zeros_like(parts["residual"]))
    assert torch.allclose(f, (parts["attention"] * parts["ell"]).sum(-1), atol=1e-6)


@pytest.mark.parametrize(
    "residual,keys,modulation,learn_tau",
    list(itertools.product(["shared", "independent"], ["free", "tied"], MODULATIONS, [True, False])),
)
def test_every_switch_combination_trains(residual, keys, modulation, learn_tau):
    """Every combination of Table 2 runs forward + double backward with finite gradients."""
    model, shape = make_model(K=8, residual=residual, keys=keys, modulation=modulation, learn_tau=learn_tau)
    batch = shape.batch(32, 64, np.random.default_rng(0))
    loss, _ = compute_loss(model, batch, LossConfig())
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_query_at_an_anchor_has_finite_gradient():
    """Surface samples can coincide with anchors; ||x - p_j|| must not produce NaNs there."""
    for modulation in MODULATIONS:
        model, _ = make_model(modulation=modulation)
        x = model.p[:4].clone().requires_grad_(True)
        g = torch.autograd.grad(model(x).sum(), x)[0]
        assert torch.isfinite(g).all(), modulation


def test_loss_switches_drop_terms():
    model, shape = make_model()
    batch = shape.batch(16, 32, np.random.default_rng(0))
    _, logs = compute_loss(model, batch, LossConfig(use_eik=False, use_surf=False))
    assert set(logs) == {"sdf", "total"}


def test_short_training_reduces_error():
    from moe_sdf.train import evaluate, train

    shape = torus(n_surface=20_000, n_near=20_000, n_box=5000)
    held_out = torus(n_surface=1000, n_near=5000, n_box=1000, seed=1)
    cfg = ModelConfig(**SMALL)
    untrained, _ = train(shape, cfg, LossConfig(), K=32, steps=1, device="cpu", verbose=False)
    before = evaluate(untrained, held_out, "cpu")["mae_all"]
    trained, _ = train(shape, cfg, LossConfig(), K=32, steps=300, device="cpu", verbose=False)
    after = evaluate(trained, held_out, "cpu")["mae_all"]
    assert after < 0.7 * before, (before, after)
