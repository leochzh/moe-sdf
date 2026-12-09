"""Configuration for the MoE-SDF model and its training loss.

Every option of Table 2 ("Design switches") in the report is a field here, so
Part (d) can run ablations by changing one field at a time.
"""

from dataclasses import dataclass, asdict

# Allowed values for each design switch (Table 2 of the report).
RESIDUALS = ("shared", "independent")  # Sec. 3.2, "Parameterizing the residuals h_j"
KEYS = ("free", "tied")  # Sec. 3.2, "Parameterizing the keys"
MODULATIONS = (
    "none",  # plain softmax attention, Eq. (5)
    "gaussian_shared",  # g(r) = r^2 / (2 sigma^2), one sigma
    "gaussian_per_expert",  # g_j(r) = r^2 / (2 sigma_j^2), one sigma per anchor
    "polynomial",  # g(r) = sum_m softplus(beta_m) r^m
    "freeform",  # g(r) = softplus(MLP(r))
    "unrenormalized",  # negative control: softmax probabilities * w, no renormalization (Remark 2)
)


@dataclass
class ModelConfig:
    # --- query network q_phi : R^3 -> R^d ---
    d: int = 32  # key / query dimension
    hidden: int = 128  # width of q_phi (and of kappa_psi for tied keys)
    query_layers: int = 3  # hidden layers of q_phi

    # --- residual h_j ---
    residual: str = "shared"  # "shared" (Eq. 6) or "independent" (one MLP per anchor)
    res_hidden: int = 64  # width of the residual network(s)
    res_layers: int = 2  # hidden layers of the residual network(s)
    ctx_dim: int = 16  # dim(c_j), the per-anchor context vector

    # --- keys k_j ---
    keys: str = "free"  # "free" or "tied" (k_j = kappa_psi(p_j, c_j))

    # --- temperature tau ---
    tau: float = 1.0  # initial (or fixed) temperature
    learn_tau: bool = True

    # --- distance modulation (Sec. 3.3) ---
    modulation: str = "gaussian_per_expert"
    sigma_init: float = 0.1  # initial Gaussian width; a per-anchor tensor can also be passed to MoESDF
    poly_degree: int = 3  # M in the polynomial penalty

    # --- activations ---
    activation: str = "softplus"  # smooth activations keep f_theta differentiable (needed by the Eikonal loss)

    def __post_init__(self):
        if self.residual not in RESIDUALS:
            raise ValueError(f"residual must be one of {RESIDUALS}, got {self.residual!r}")
        if self.keys not in KEYS:
            raise ValueError(f"keys must be one of {KEYS}, got {self.keys!r}")
        if self.modulation not in MODULATIONS:
            raise ValueError(f"modulation must be one of {MODULATIONS}, got {self.modulation!r}")

    def to_dict(self):
        return asdict(self)


@dataclass
class LossConfig:
    """Weights of Eq. (11)-(14)."""

    lambda_eik: float = 0.1
    lambda_surf: float = 1.0
    lambda_n: float = 0.1  # weight of the normal term inside L_surf, Eq. (14)
    truncation: float | None = None  # clamp prediction and target to [-delta, delta], as in DeepSDF
    use_eik: bool = True  # Table 2 switch: with/without L_eik
    use_surf: bool = True  # Table 2 switch: with/without L_surf

    def to_dict(self):
        return asdict(self)
