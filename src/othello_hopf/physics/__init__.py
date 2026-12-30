"""First-principles SU(2) / unit quaternion algebra and Hopf fibration ops."""

from .operators import (
    AdaptiveZ2Soliton,
    ChiralPerimeterInflow,
    HopfBoundaryLift,
    PlaquetteTwist,
    RayHolonomy,
)
from .quaternion import (
    hopf_project,
    q_conj,
    q_exp,
    q_identity_like,
    q_mul,
    q_norm,
    q_rel_holonomy,
    q_unit,
)
from .spinor_loop import (
    ComplexOmegaGammaSpinorLoop,
    build_d4_relative_geometry,
    stuart_landau_step,
)

__all__ = [
    "q_mul",
    "q_conj",
    "q_norm",
    "q_unit",
    "q_exp",
    "q_identity_like",
    "q_rel_holonomy",
    "hopf_project",
    "HopfBoundaryLift",
    "RayHolonomy",
    "ChiralPerimeterInflow",
    "PlaquetteTwist",
    "AdaptiveZ2Soliton",
    "ComplexOmegaGammaSpinorLoop",
    "build_d4_relative_geometry",
    "stuart_landau_step",
]
