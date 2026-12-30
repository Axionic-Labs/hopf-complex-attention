"""Non-game long-range algorithmic & visual 2D grid reasoning benchmarks (Tier-2 Generality).

Provides mathematically zero-shortcut 16x16 benchmarks (`SignedPathReach2D` and
`SignedRayParity2D`) plus strictly MAC-matched universal N x N models:
  - `HopfGridV5Net`: ceil(log2(N))-step Kogge-Stone complex U(1) ray holonomy + exact D4
    `HermitianCTCAttention` + `StuartLandauNorm` + `ComplexSwiGLU` + dense D4 CGLE diffusion.
  - `VanillaRoPEViT2D`: Standard 2D axial RoPE + real positive Softmax + RMSNorm + SwiGLU.
  - `IsoFlopGridResNet` & `D4EquivGridResNet`: 6-block Pre-Act SE-ResNet controls (27x27 RF).
"""

from .long_range_grid import (
    D4EquivGridResNet,
    FastGridRayScan,
    GridModelProfile,
    GridOutput,
    GridReadoutHead,
    GridResNetConfig,
    HopfGridV5Config,
    HopfGridV5Net,
    IsoFlopGridResNet,
    RoPE2DViTConfig,
    VanillaRoPEViT2D,
    apply_d4_2d,
    d4_spatial_torch,
    generate_signed_path_reach_2d,
    generate_signed_ray_parity_2d,
    match_grid_resnet_to_hopf_budget,
    match_grid_vit_to_hopf_budget,
    profile_grid_model,
    verify_circuit_exact,
)

__all__ = [
    "D4EquivGridResNet",
    "FastGridRayScan",
    "GridModelProfile",
    "GridOutput",
    "GridReadoutHead",
    "GridResNetConfig",
    "HopfGridV5Config",
    "HopfGridV5Net",
    "IsoFlopGridResNet",
    "RoPE2DViTConfig",
    "VanillaRoPEViT2D",
    "apply_d4_2d",
    "d4_spatial_torch",
    "generate_signed_path_reach_2d",
    "generate_signed_ray_parity_2d",
    "match_grid_resnet_to_hopf_budget",
    "match_grid_vit_to_hopf_budget",
    "profile_grid_model",
    "verify_circuit_exact",
]
