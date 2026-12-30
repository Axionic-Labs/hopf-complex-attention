"""High-performance Triton & fused inference kernels for HopfV5SpinorNet."""

from .triton_hopf_v5 import (
    TRITON_AVAILABLE,
    OptimizedComplexSwiGLU,
    OptimizedFastPerimeterStem,
    OptimizedFastRayHolonomyStem,
    OptimizedHermitianCTCAttention,
    OptimizedRMSNorm,
    hermitian_ctc_attention_fused,
    optimize_hopf_v5_for_inference,
    refresh_hopf_v5_inference_caches,
)

__all__ = [
    "TRITON_AVAILABLE",
    "OptimizedComplexSwiGLU",
    "OptimizedFastPerimeterStem",
    "OptimizedFastRayHolonomyStem",
    "OptimizedHermitianCTCAttention",
    "OptimizedRMSNorm",
    "hermitian_ctc_attention_fused",
    "optimize_hopf_v5_for_inference",
    "refresh_hopf_v5_inference_caches",
]
