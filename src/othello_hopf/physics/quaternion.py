"""Exact batched quaternion / SU(2) / S^3 -> S^2 Hopf fibration operations.

Convention:
- Quaternions have shape `(..., 4)` ordered as `(w, x, y, z) = w + x i + y j + z k`.
- Unit quaternions live on `S^3 ~= SU(2) = H_1`.
- Lie algebra elements `omega` in `su(2) ~= R^3` have shape `(..., 3)`.
"""

from __future__ import annotations

import torch


def q_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact non-commutative Hamilton product a * b for tensors of shape (..., 4)."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((w, x, y, z), dim=-1)


def q_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate q_bar = (w, -x, -y, -z) (inverse on SU(2))."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack((w, -x, -y, -z), dim=-1)


def q_norm(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Euclidean norm |q| with shape (..., 1), safe under FP16/BF16 AMP."""
    orig_dtype = q.dtype
    qf = q.float() if orig_dtype in (torch.float16, torch.bfloat16) else q
    out = torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + eps * eps)
    return out.to(orig_dtype)


def q_unit(q: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    """Project nonzero quaternion onto unit sphere S^3 ~= SU(2), safe under FP16/BF16 AMP."""
    orig_dtype = q.dtype
    qf = q.float() if orig_dtype in (torch.float16, torch.bfloat16) else q
    if eps is None:
        eps = 1e-12 if qf.dtype == torch.float64 else 1e-6
    out = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + eps * eps)
    return out.to(orig_dtype)


def q_identity_like(q: torch.Tensor) -> torch.Tensor:
    """Create identity quaternion tensor (1, 0, 0, 0) matching shape, dtype, device of q."""
    out = torch.zeros_like(q)
    out[..., 0] = 1.0
    return out


def q_exp(omega: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact Lie-group exponential map exp: su(2) -> SU(2).

    Maps omega in R^3 to (cos(|omega|), sinc(|omega|) * omega) in S^3.
    Uses FP32 precision under FP16/BF16 AMP and PyTorch double-where masking with a
    4th-order Taylor expansion near |omega| == 0 so both forward and backward passes
    are exact, unit-norm, and strictly free of 0/0 or FP16 underflow NaNs.
    """
    orig_dtype = omega.dtype
    wf = omega.float() if orig_dtype in (torch.float16, torch.bfloat16) else omega
    theta_sq = (wf * wf).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-4
    # Double-where safe denominator: unselected large branch NEVER evaluates sqrt(0) or sin(0)/0!
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_theta_sq)
    cos_t = torch.where(
        small,
        1.0 - 0.5 * theta_sq + (theta_sq * theta_sq) * (1.0 / 24.0),
        torch.cos(theta),
    )
    sinc_t = torch.where(
        small,
        1.0 - theta_sq * (1.0 / 6.0) + (theta_sq * theta_sq) * (1.0 / 120.0),
        torch.sin(theta) / theta,
    )
    return torch.cat((cos_t, sinc_t * wf), dim=-1).to(orig_dtype)


def hopf_project(q: torch.Tensor) -> torch.Tensor:
    """Exact Hopf fibration map pi: S^3 -> S^2 given by pi(q) = q i q_bar.

    Invariant under right U(1) fiber rotations q -> q * exp(i * phi / 2).
    Returns shape (..., 3) in S^2.
    """
    w, x, y, z = q.unbind(dim=-1)
    n1 = w * w + x * x - y * y - z * z
    n2 = 2.0 * (x * y + w * z)
    n3 = 2.0 * (x * z - w * y)
    return torch.stack((n1, n2, n3), dim=-1)


def q_rel_holonomy(psi_local: torch.Tensor, psi_transported: torch.Tensor) -> torch.Tensor:
    """Gauge-covariant relative holonomy psi_local_bar * psi_transported in H."""
    return q_mul(q_conj(psi_local), psi_transported)
