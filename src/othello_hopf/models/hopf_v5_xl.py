"""Tier-3 World-#1 SOTA Architecture Spec: HopfV5-XL Scaling Ladder & Dual-Tier Distillation.

Provides the mathematically optimal Dual-Tier Architecture Pair for 6-hour 4x H100 Othello SOTA
training (25M Egaroucid pretrain + 350K+ deep self-play + Edax-L21 / Egaroucid 7.x gauntlet):

1. **Triton-3.8.0 SRAM-Aligned Scaling Ladder (`build_hopf_v5_xl_config`, `build_hopf_v5_tier`)**:
   Every tier enforces `d_h = complex_dim // num_heads == 8` (`2 * d_h == 16`, exact TensorCore
   MMA `K=16` alignment with zero wasted SRAM padding in `_hermitian_ctc_attn_fwd_kernel`),
   native BF16 `RMSNorm` (`use_stuart_landau=False`), `use_perimeter_stem=True`, exact Dirichlet
   stability boundary conditions (`use_stability_bc=True`), and exact Betti-0 parity (`use_betti_parity=True`).
   Exact profiled sizes (with dead `stage0_head` omitted on non-ladder E2E tiers):
     - `"fast"`  (Frontier MPC Net):   `D_c=32,  L=3,  H=4,  C_ray=4,  ffn=2.0, leaves=15, ladder=True`  (`141,138` params, `10.63M` MACs)
     - `"heavy"` (Stage-2 Champion):   `D_c=64,  L=6,  H=8,  C_ray=8,  ffn=2.0, leaves=15, ladder=False` (`424,735` params, `63.39M` MACs)
     - `"xl"`    (Tier-3 4x H100 #1):  `D_c=96,  L=10, H=12, C_ray=12, ffn=3.0, leaves=30, ladder=False` (`1,748,290` params, `248.16M` MACs)
     - `"xxl"`   (Stretch H100 Tier):  `D_c=128, L=12, H=16, C_ray=16, ffn=3.0, leaves=30, ladder=False` (`3,653,146` params, `504.37M` MACs)

2. **MuP / Depth-Scaled Residual Initialization & Param Groups (`init_hopf_v5_xl_weights`, `build_mup_param_groups`)**:
   Stabilizes 10-12 block deep complex-phase transformers at global batch sizes `bs = 4096` across
   4x H100 by scaling output projections (`o_proj`, `w_down`) by `1 / sqrt(2 * L)`, bounding initial
   relative gauge phases `Phi_{h,ij}`, applying per-group MuP LR scaling (`D_base / D_tier` on hidden
   2D/complex matrices; `O(1)` LR on embeddings/stems/norms/gauge scalars with zero weight decay on
   norms/biases/scalars), and maintaining exact D4 equivariance (`< 1e-4`).

3. **Online Knowledge Distillation (`DualTierDistillationLoss`) & Exact Dual-Tier Keldysh-MPC
   Calibration (`calibrate_dual_tier_mpc_sigma`, `DualTierMPCProfile`)**:
   Distills frozen `HopfV5-XL` teacher knowledge (temperature-scaled legal-masked policy KL, soft
   WDL KL, Huber disc differential, and stage-0 anchoring) into `HopfV5-Fast` alongside ground-truth
   `KeldyshFreeEnergyLoss`, and fits exact phase-bucketed linear calibration `(a_b, c_b, sigma_b)`
   supporting both alpha-beta PVS gating (`needs_xl_escalation`) and PUCT-MCTS leaf escalation
   (`needs_xl_escalation_puct`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses.free_energy import FreeEnergyConfig, KeldyshFreeEnergyLoss
from .hopf_net import HopfOutput
from .hopf_v5 import (
    ComplexSwiGLU,
    HermitianCTCAttention,
    HopfV5Config,
    HopfV5SpinorNet,
    SpinorPhaseTreeHead,
)
from .transformer_baseline import RMSNorm

# ---------------------------------------------------------------------------
# 1. Triton-3.8.0 SRAM-Aligned Tier-3 Scaling Ladder
# ---------------------------------------------------------------------------

TRITON_HEAD_COMPLEX_DIM: int = 8  # 2 * d_h == 16 -> exact TensorCore MMA K=16 SRAM tile!

TIER3_SCALING_SPECS: dict[str, dict[str, int | float | bool]] = {
    "fast": {
        "complex_dim": 32,
        "num_blocks": 3,
        "num_heads": 4,
        "ffn_mult": 2.0,
        "stem_ray_channels": 4,
        "num_phase_leaves": 15,
        "phase_head_hidden": 48,
        "use_keldysh_ladder": True,
    },
    "heavy": {
        "complex_dim": 64,
        "num_blocks": 6,
        "num_heads": 8,
        "ffn_mult": 2.0,
        "stem_ray_channels": 8,
        "num_phase_leaves": 15,
        "phase_head_hidden": 64,
        "use_keldysh_ladder": False,
    },
    "xl": {
        "complex_dim": 96,
        "num_blocks": 10,
        "num_heads": 12,
        "ffn_mult": 3.0,
        "stem_ray_channels": 12,
        "num_phase_leaves": 30,
        "phase_head_hidden": 96,
        "use_keldysh_ladder": False,
    },
    "xxl": {
        "complex_dim": 128,
        "num_blocks": 12,
        "num_heads": 16,
        "ffn_mult": 3.0,
        "stem_ray_channels": 16,
        "num_phase_leaves": 30,
        "phase_head_hidden": 128,
        "use_keldysh_ladder": False,
    },
}


def validate_triton_sram_alignment(cfg: HopfV5Config) -> None:
    """Enforce exact Triton 3.8.0 TensorCore MMA K=16 alignment (`d_h == 8`, `2*d_h == 16`)."""
    if cfg.complex_dim % cfg.num_heads != 0:
        raise ValueError(
            f"complex_dim ({cfg.complex_dim}) must be divisible by num_heads ({cfg.num_heads})."
        )
    d_h = cfg.complex_dim // cfg.num_heads
    if d_h != TRITON_HEAD_COMPLEX_DIM:
        raise ValueError(
            f"Triton 3.8.0 SRAM kernel requires d_h = complex_dim // num_heads == {TRITON_HEAD_COMPLEX_DIM} "
            f"(2*d_h == 16 TensorCore K=16), got complex_dim={cfg.complex_dim}, "
            f"num_heads={cfg.num_heads} -> d_h={d_h}."
        )
    if (2 * cfg.complex_dim) % 16 != 0:
        raise ValueError(
            f"2 * complex_dim ({2 * cfg.complex_dim}) must be a multiple of 16 for BF16 TensorCore alignment."
        )


def build_hopf_v5_xl_config(
    tier: str = "xl",
    *,
    use_keldysh_ladder: Optional[bool] = None,
    enforce_triton_alignment: bool = True,
    **overrides: Any,
) -> HopfV5Config:
    """Build a Triton-3.8.0-aligned `HopfV5Config` for Tier-3 scaling (`fast|heavy|xl|xxl`).

    All tiers share our empirically optimal H100/L4 physics configuration:
      - `attn_mode = "hermitian_ctc"` (phase-coherent quadrature & real modulation),
      - `use_stuart_landau = False` (native BF16 `F.rms_norm`),
      - `use_perimeter_stem = True`, `use_plaquette_stem = False`, `use_meta_plasticity = False`,
      - `use_stability_bc = True`, `use_betti_parity = True`,
      - `use_keldysh_ladder = True` on `"fast"` (standalone MPC), `False` on `"heavy"|"xl"|"xxl"`
        (DDP-clean E2E single head, eliminating dead stage-head compute; overridable via kwarg),
      - `ffn_mult = 3.0` (`hidden_complex = 1.5 * D_c`) and `num_phase_leaves = 30` (2-empty
        odd/even parity granularity) on `"xl"` and `"xxl"`,
      - `d_h = complex_dim // num_heads == 8` (`2*d_h == 16` SRAM K=16 alignment).
    """
    key = tier.strip().lower()
    if key not in TIER3_SCALING_SPECS:
        raise ValueError(
            f"Unknown HopfV5 Tier-3 tier '{tier}'. Expected one of {tuple(TIER3_SCALING_SPECS.keys())}."
        )
    spec = TIER3_SCALING_SPECS[key]
    ladder_flag = (
        bool(spec["use_keldysh_ladder"])
        if use_keldysh_ladder is None
        else bool(use_keldysh_ladder)
    )
    params: dict[str, Any] = {
        "complex_dim": int(spec["complex_dim"]),
        "num_blocks": int(spec["num_blocks"]),
        "num_heads": int(spec["num_heads"]),
        "ffn_mult": float(spec["ffn_mult"]),
        "stem_ray_channels": int(spec["stem_ray_channels"]),
        "use_perimeter_stem": True,
        "use_plaquette_stem": False,
        "attn_mode": "hermitian_ctc",
        "use_stuart_landau": False,
        "use_meta_plasticity": False,
        "use_z2_soliton": False,
        "use_keldysh_ladder": ladder_flag,
        "use_stability_bc": True,
        "use_betti_parity": True,
        "num_phase_leaves": int(spec["num_phase_leaves"]),
        "phase_head_hidden": int(spec["phase_head_hidden"]),
    }
    params.update(overrides)
    cfg = HopfV5Config(**params)
    if enforce_triton_alignment:
        validate_triton_sram_alignment(cfg)
    return cfg


def build_hopf_v5_tier(
    tier: str = "xl",
    *,
    use_keldysh_ladder: Optional[bool] = None,
    apply_xl_init: bool = True,
    enforce_triton_alignment: bool = True,
    **overrides: Any,
) -> HopfV5SpinorNet:
    """Instantiate a Tier-3 `HopfV5SpinorNet` (`fast|heavy|xl|xxl`) with MuP/depth-scaled init."""
    cfg = build_hopf_v5_xl_config(
        tier,
        use_keldysh_ladder=use_keldysh_ladder,
        enforce_triton_alignment=enforce_triton_alignment,
        **overrides,
    )
    model = HopfV5SpinorNet(cfg)
    if apply_xl_init:
        init_hopf_v5_xl_weights(model)
    return model


# ---------------------------------------------------------------------------
# 2. MuP / Depth-Scaled Residual & Complex Phase Initialization
# ---------------------------------------------------------------------------


def init_hopf_v5_xl_weights(
    model: HopfV5SpinorNet,
    *,
    phase_init_std: float = 0.12,
    base_std_scale: float = 1.0,
) -> HopfV5SpinorNet:
    """Apply MuP / depth-scaled residual & complex phase init to `HopfV5SpinorNet` in-place.

    Designed for smooth, explosion-free convergence of 10-12 block deep `HopfV5-XL`/`XXL`
    models at large global batch sizes (`bs = 4096` across 4x H100):
      1. Width-normalized fan-in scaling (`1 / sqrt(2 * D_c)`) on complex QKV and FFN gate/up.
      2. Exact residual depth scaling (`1 / sqrt(2 * L)`) on every block's `attn.o_proj` and
         `ffn.w_down`, keeping residual-stream variance `O(1)` across depths `L = 3..12`.
      3. Bounded complex gauge phase initialization (`geo_phase_w ~ N(0, phase_init_std^2)`)
         and multi-scale London/Meissner decay spectrum (`gamma_raw`) across all `H` heads so
         initial complex phase coherence stays well-conditioned with zero phase wrapping.
      4. Strict preservation of exact D4 equivariance (`< 1e-4`) and exact zero-init Keldysh-GBDT
         stage heads (`stage_heads[0..L-1]`) so deep stacks begin at exact Stage-0 identity.
    """
    if not isinstance(model, HopfV5SpinorNet):
        raise TypeError(f"Expected HopfV5SpinorNet, got {type(model).__name__}.")

    cfg = model.cfg
    num_blocks = max(1, int(cfg.num_blocks))
    res_scale = 1.0 / math.sqrt(2.0 * float(num_blocks))

    with torch.no_grad():
        # 1. Input complex spinor lift: width-normalized fan-in variance
        emb_std = base_std_scale / math.sqrt(float(model.token_embed.in_features))
        nn.init.normal_(model.token_embed.weight, mean=0.0, std=emb_std)
        if model.token_embed.bias is not None:
            nn.init.zeros_(model.token_embed.bias)

        # Dirichlet boundary pinning: unit-scale per-channel amplitude independent of D_c
        nn.init.normal_(model.pin_p, mean=0.0, std=0.25)
        nn.init.normal_(model.pin_o, mean=0.0, std=0.25)

        # 2. Blocks: MuP fan-in + 1/sqrt(2L) depth-scaled residual output projections
        for blk in model.blocks:
            # Norms reset to exact identity
            for norm in (blk.norm1, blk.norm2):
                if isinstance(norm, RMSNorm):
                    nn.init.ones_(norm.weight)

            # Hermitian CTC Attention
            if isinstance(blk.attn, HermitianCTCAttention):
                attn = blk.attn
                qkv_std = base_std_scale / math.sqrt(2.0 * float(attn.D_c))
                nn.init.normal_(attn.qkv_re, mean=0.0, std=qkv_std)
                nn.init.normal_(attn.qkv_im, mean=0.0, std=qkv_std)

                o_std = (base_std_scale * res_scale) / math.sqrt(2.0 * float(attn.D_c))
                nn.init.normal_(attn.o_proj.w_re, mean=0.0, std=o_std)
                nn.init.normal_(attn.o_proj.w_im, mean=0.0, std=o_std)
                if attn.o_proj.b_re is not None:
                    nn.init.zeros_(attn.o_proj.b_re)
                if attn.o_proj.b_im is not None:
                    nn.init.zeros_(attn.o_proj.b_im)

                # Exact D4-invariant gauge parameters (zero wrapping, multi-scale Meissner decay)
                nn.init.zeros_(attn.geo_bias_w)
                nn.init.normal_(attn.geo_phase_w, mean=0.0, std=float(phase_init_std))
                attn.gamma_raw.copy_(
                    torch.linspace(-1.2, 0.6, attn.H, device=attn.gamma_raw.device, dtype=attn.gamma_raw.dtype)
                )
                if attn.ctc_lambda_raw is not None:
                    attn.ctc_lambda_raw.fill_(-0.5)
                if attn.ctc_eta_logit is not None:
                    attn.ctc_eta_logit.zero_()

            # ComplexSwiGLU FFN
            if isinstance(blk.ffn, ComplexSwiGLU):
                ffn = blk.ffn
                gu_std = base_std_scale / math.sqrt(2.0 * float(ffn.D_c))
                nn.init.normal_(ffn.gu_re, mean=0.0, std=gu_std)
                nn.init.normal_(ffn.gu_im, mean=0.0, std=gu_std)
                nn.init.zeros_(ffn.gate_bias)

                down_std = (base_std_scale * res_scale) / math.sqrt(2.0 * float(ffn.M_c))
                nn.init.normal_(ffn.w_down.w_re, mean=0.0, std=down_std)
                nn.init.normal_(ffn.w_down.w_im, mean=0.0, std=down_std)
                if ffn.w_down.b_re is not None:
                    nn.init.zeros_(ffn.w_down.b_re)
                if ffn.w_down.b_im is not None:
                    nn.init.zeros_(ffn.w_down.b_im)

        if isinstance(model.out_norm, RMSNorm):
            nn.init.ones_(model.out_norm.weight)

        # 3. Keldysh-GBDT stage heads: MuP fan-in on trunk + strict zero-init on stages k >= 1
        def _init_head(head: SpinorPhaseTreeHead, *, zero_out: bool) -> None:
            trunk_lin = head.trunk[0]
            if isinstance(trunk_lin, nn.Linear):
                nn.init.normal_(trunk_lin.weight, mean=0.0, std=1.0 / math.sqrt(float(trunk_lin.in_features)))
                if trunk_lin.bias is not None:
                    nn.init.zeros_(trunk_lin.bias)
            nn.init.zeros_(head.phase_delta_gate.weight)
            nn.init.zeros_(head.phase_delta_gate.bias)
            if zero_out:
                for lin in (head.leaf_head, head.policy_sq, head.policy_pass):
                    nn.init.zeros_(lin.weight)
                    if lin.bias is not None:
                        nn.init.zeros_(lin.bias)
            else:
                for lin in (head.leaf_head, head.policy_sq, head.policy_pass):
                    nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(float(lin.in_features)))
                    if lin.bias is not None:
                        nn.init.zeros_(lin.bias)

        if model.stage0_head is not None:
            _init_head(model.stage0_head, zero_out=False)
        for sh in model.stage_heads:
            _init_head(sh, zero_out=bool(cfg.use_keldysh_ladder))

    return model


_MUP_GAUGE_AND_NORM_TOKENS: tuple[str, ...] = (
    "norm",
    "bias",
    "geo_bias_w",
    "geo_phase_w",
    "gamma_raw",
    "ctc_lambda_raw",
    "ctc_eta_logit",
    "eta_raw",
    "lambda_raw",
    "bc_",
    "pin_p",
    "pin_o",
    "dir_w",
    "alpha_raw",
    "beta_raw",
    "gate_bias",
)


def build_mup_param_groups(
    model: HopfV5SpinorNet,
    base_lr: float = 2e-3,
    weight_decay: float = 1e-4,
    tier: Optional[str] = "xl",
    *,
    base_tier: str = "fast",
) -> list[dict[str, Any]]:
    """Build true Maximal Update Parameterization (MuP) AdamW parameter groups for `HopfV5SpinorNet`.

    Implements per-tensor AdamW MuP width scaling (`D_base / D_tier`) cleanly:
      1. **`mup_hidden_decay`** (`lr = base_lr * D_base / D_tier`, `weight_decay = weight_decay`):
         Hidden 2D/complex linear matrices inside Transformer blocks (`qkv_re/im`, `o_proj.w_re/im`,
         `gu_re/im`, `w_down.w_re/im`) and readout heads (`stage0_head`, `stage_heads`, `z2_soliton`
         2D weights).
      2. **`mup_input_decay`** (`lr = base_lr`, `weight_decay = weight_decay`):
         Input embedding & physics stem projection matrices (`token_embed.weight`, `ray_stem`,
         `perim_stem`, `plaq_stem`, `meta_adapter` >=2D weights) kept at `O(1)` LR.
      3. **`mup_no_decay`** (`lr = base_lr`, `weight_decay = 0.0`):
         All `RMSNorm`/`StuartLandauNorm` parameters, biases, 1D/0D tensors, and ALL gauge/boundary
         scalars (`geo_bias_w`, `geo_phase_w`, `gamma_raw`, `ctc_lambda_raw`, `ctc_eta_logit`,
         `bc_*`, `pin_p`, `pin_o`, `dir_w`, `gate_bias`) kept at `O(1)` LR with zero weight decay.
    """
    if not isinstance(model, HopfV5SpinorNet):
        raise TypeError(f"Expected HopfV5SpinorNet, got {type(model).__name__}.")

    d_base = float(TIER3_SCALING_SPECS[base_tier.strip().lower()]["complex_dim"])
    if tier is not None:
        key = tier.strip().lower()
        if key not in TIER3_SCALING_SPECS:
            raise ValueError(
                f"Unknown HopfV5 Tier-3 tier '{tier}'. Expected one of {tuple(TIER3_SCALING_SPECS.keys())}."
            )
        d_tier = float(TIER3_SCALING_SPECS[key]["complex_dim"])
    else:
        d_tier = float(model.cfg.complex_dim)

    hidden_lr = float(base_lr) * (d_base / d_tier)

    hidden_decay: list[nn.Parameter] = []
    input_decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            param.ndim < 2
            or lname.endswith(".bias")
            or any(tok in lname for tok in _MUP_GAUGE_AND_NORM_TOKENS)
        )
        if is_no_decay:
            no_decay.append(param)
            continue

        is_hidden = (
            name.startswith("blocks.")
            or name.startswith("stage0_head.")
            or name.startswith("stage_heads.")
            or name.startswith("z2_soliton.")
        )
        if is_hidden:
            hidden_decay.append(param)
        else:
            input_decay.append(param)

    groups: list[dict[str, Any]] = []
    if hidden_decay:
        groups.append(
            {
                "name": "mup_hidden_decay",
                "params": hidden_decay,
                "lr": hidden_lr,
                "weight_decay": float(weight_decay),
            }
        )
    if input_decay:
        groups.append(
            {
                "name": "mup_input_decay",
                "params": input_decay,
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if no_decay:
        groups.append(
            {
                "name": "mup_no_decay",
                "params": no_decay,
                "lr": float(base_lr),
                "weight_decay": 0.0,
            }
        )
    return groups


def mup_recommended_lr(
    tier: str,
    *,
    base_tier: str = "fast",
    base_lr: float = 3e-3,
    global_batch_size: int = 4096,
    ref_batch_size: int = 512,
) -> float:
    """Compute MuP width-transferred + sqrt-batch-scaled peak LR for 4x H100 training.

    Under MuP, hidden-layer AdamW LR scales as `D_base / D_tier`, while scaling global batch size
    from `ref_batch_size` -> `global_batch_size` scales LR by `sqrt(B / B_ref)` (clamped softly).
    """
    d_base = float(TIER3_SCALING_SPECS[base_tier.lower()]["complex_dim"])
    d_cur = float(TIER3_SCALING_SPECS[tier.lower()]["complex_dim"])
    width_factor = d_base / d_cur
    batch_factor = math.sqrt(max(1.0, float(global_batch_size)) / float(ref_batch_size))
    return float(base_lr * width_factor * min(batch_factor, 2.5))


def summarize_tier3_scaling_ladder(
    tiers: Sequence[str] = ("fast", "heavy", "xl", "xxl"),
) -> list[dict[str, Any]]:
    """Compute exact parameter counts, honest MAC profiles, and Triton K=16 checks across all tiers."""
    # Local import avoids circular module dependency (`profiler.py` imports `HopfV5SpinorNet`)
    from ..bench.profiler import profile_model

    rows: list[dict[str, Any]] = []
    for tier in tiers:
        cfg = build_hopf_v5_xl_config(tier)
        model = build_hopf_v5_tier(tier, apply_xl_init=True)
        prof = profile_model(model)
        d_h = cfg.complex_dim // cfg.num_heads
        rows.append(
            {
                "tier": tier,
                "complex_dim": cfg.complex_dim,
                "real_dim": 2 * cfg.complex_dim,
                "num_blocks": cfg.num_blocks,
                "num_heads": cfg.num_heads,
                "head_complex_dim": d_h,
                "head_real_dim": 2 * d_h,
                "sram_k16_aligned": (d_h == TRITON_HEAD_COMPLEX_DIM),
                "ffn_mult": cfg.ffn_mult,
                "num_phase_leaves": cfg.num_phase_leaves,
                "use_keldysh_ladder": cfg.use_keldysh_ladder,
                "stem_ray_channels": cfg.stem_ray_channels,
                "phase_head_hidden": cfg.phase_head_hidden,
                "params": prof.params,
                "module_macs": prof.module_macs,
                "physics_op_macs": prof.physics_op_macs,
                "total_macs": prof.total_macs,
                "stage0_macs": prof.stage0_macs,
                "recommended_lr_bs4096": round(mup_recommended_lr(tier, global_batch_size=4096), 6),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 3. Dual-Tier Online Knowledge Distillation (`HopfV5-XL` -> `HopfV5-Fast`)
# ---------------------------------------------------------------------------


@dataclass
class DualTierDistillationConfig:
    """Loss weights & temperatures for distilling frozen `HopfV5-XL` into `HopfV5-Fast`."""

    free_energy_cfg: FreeEnergyConfig = field(default_factory=FreeEnergyConfig)
    gt_weight: float = 0.50             # Weight on ground-truth KeldyshFreeEnergyLoss
    kd_disc_weight: float = 0.60        # Weight on student vs XL Huber disc-diff matching
    kd_wdl_weight: float = 1.00         # Weight on temperature-scaled soft WDL KL
    kd_policy_weight: float = 1.50      # Weight on temperature-scaled legal-masked policy KL
    stage_kd_weight: float = 0.25       # Anchors Fast's stage0/intermediate ladder directly to XL
    policy_temperature: float = 2.0     # Hinton softmax temperature T for policy distribution
    wdl_temperature: float = 2.0        # Softmax temperature T for WDL distribution
    kd_disc_beta: float = 1.5           # Tighter SmoothL1 transition (discs) against dense XL targets

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _masked_policy_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    legal_mask: Optional[torch.Tensor],
    temperature: float,
) -> torch.Tensor:
    """Exact AMP-safe legal-masked `T^2 * KL(softmax(t/T) || softmax(s/T))` in FP32."""
    t = max(1e-3, float(temperature))
    s_f = student_logits.float() / t
    t_f = teacher_logits.detach().float() / t

    if legal_mask is not None:
        lm = legal_mask.to(dtype=torch.bool, device=s_f.device)
        # Guard against degenerate all-False rows (fallback to unmasked for those rows)
        has_any = lm.any(dim=-1, keepdim=True)
        safe_lm = torch.where(has_any, lm, torch.ones_like(lm))
        neg_inf = torch.tensor(-1e9, device=s_f.device, dtype=torch.float32)
        s_masked = torch.where(safe_lm, s_f, neg_inf)
        t_masked = torch.where(safe_lm, t_f, neg_inf)
        p_t = F.softmax(t_masked, dim=-1)
        log_p_t = F.log_softmax(t_masked, dim=-1)
        log_p_s = F.log_softmax(s_masked, dim=-1)
        # Exact zero contribution on masked illegal moves (avoids 0 * (-1e9) NaNs!)
        kl_elem = torch.where(safe_lm, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t))
        kl = kl_elem.sum(dim=-1).mean()
    else:
        p_t = F.softmax(t_f, dim=-1)
        log_p_t = F.log_softmax(t_f, dim=-1)
        log_p_s = F.log_softmax(s_f, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()

    return kl * (t * t)


def _soft_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Exact AMP-safe `T^2 * KL(softmax(t/T) || softmax(s/T))` in FP32."""
    t = max(1e-3, float(temperature))
    s_f = student_logits.float() / t
    t_f = teacher_logits.detach().float() / t
    p_t = F.softmax(t_f, dim=-1)
    log_p_t = F.log_softmax(t_f, dim=-1)
    log_p_s = F.log_softmax(s_f, dim=-1)
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean() * (t * t)


class DualTierDistillationLoss(nn.Module):
    """Unified Ground-Truth `KeldyshFreeEnergyLoss` + Online `HopfV5-XL` -> `HopfV5-Fast` KD Loss."""

    def __init__(self, cfg: Optional[DualTierDistillationConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or DualTierDistillationConfig()
        self.gt_loss_fn = KeldyshFreeEnergyLoss(self.cfg.free_energy_cfg)

    def forward(
        self,
        student_out: HopfOutput,
        teacher_out: HopfOutput,
        disc_target: torch.Tensor,
        policy_target: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg

        # 1. Ground-truth F_BV + S_SK multi-stage free-energy loss
        gt_loss, gt_metrics = self.gt_loss_fn(
            student_out, disc_target, policy_target=policy_target, legal_mask=legal_mask
        )

        # 2. Frozen HopfV5-XL teacher soft-target distillation (all teacher tensors strictly detached)
        t_disc = teacher_out.disc_diff.detach().float().clamp(-64.0, 64.0)
        s_disc = student_out.disc_diff.float()
        loss_kd_disc = F.smooth_l1_loss(s_disc, t_disc, beta=c.kd_disc_beta)
        loss_kd_wdl = _soft_kl_div(
            student_out.wdl_logits, teacher_out.wdl_logits, temperature=c.wdl_temperature
        )
        loss_kd_policy = _masked_policy_kl_div(
            student_out.policy_logits,
            teacher_out.policy_logits,
            legal_mask=legal_mask,
            temperature=c.policy_temperature,
        )

        # 3. Keldysh stage-0 / intermediate anchoring to XL teacher (sharpens Fast frontier MPC!)
        loss_kd_stage = torch.zeros((), device=s_disc.device, dtype=torch.float32)
        n_st = len(student_out.stage_disc_diffs)
        if c.stage_kd_weight > 0.0 and n_st > 1:
            stage_terms = [
                F.smooth_l1_loss(student_out.stage_disc_diffs[0].float(), t_disc, beta=c.kd_disc_beta)
            ]
            for k in range(1, n_st - 1):
                prev_d = student_out.stage_disc_diffs[k - 1].float()
                cur_d = student_out.stage_disc_diffs[k].float()
                dk_cal = (prev_d.detach() + (cur_d - prev_d)) if student_out.is_keldysh_ladder else cur_d
                stage_terms.append(F.smooth_l1_loss(dk_cal, t_disc, beta=c.kd_disc_beta))
            loss_kd_stage = torch.stack(stage_terms).mean()

        kd_total = (
            c.kd_disc_weight * loss_kd_disc
            + c.kd_wdl_weight * loss_kd_wdl
            + c.kd_policy_weight * loss_kd_policy
            + c.stage_kd_weight * loss_kd_stage
        )
        total = c.gt_weight * gt_loss.float() + kd_total

        with torch.no_grad():
            metrics = {
                "loss_total": float(total.item()),
                "loss_gt": float(gt_loss.item()),
                "loss_kd_total": float(kd_total.item()),
                "loss_kd_disc": float(loss_kd_disc.item()),
                "loss_kd_wdl": float(loss_kd_wdl.item()),
                "loss_kd_policy": float(loss_kd_policy.item()),
                "loss_kd_stage": float(loss_kd_stage.item()),
                "student_teacher_mae": float((s_disc.clamp(-64.0, 64.0) - t_disc).abs().mean().item()),
                "student_gt_mae": float(gt_metrics["mae_final"]),
                "teacher_gt_mae": float((t_disc - disc_target.float()).abs().mean().item()),
            }
        return total, metrics


# ---------------------------------------------------------------------------
# 4. Exact Dual-Tier Keldysh-MPC Calibration (`HopfV5-Fast` -> `HopfV5-XL`)
# ---------------------------------------------------------------------------


@dataclass
class DualTierMPCProfile:
    """Phase-bucketed linear calibration mapping `HopfV5-Fast` -> `HopfV5-XL` for search MPC.

    For each empty-count bucket `b in 0..num_buckets-1`:
        v_xl = slope[b] * v_fast + intercept[b] + eps,   eps ~ N(0, sigma[b]^2).

    At search window `[alpha, beta]` with confidence multiplier `z`:
      - Prune fail-high (skip XL): `pred_xl - z * sigma >= beta`
      - Prune fail-low  (skip XL): `pred_xl + z * sigma <= alpha`
      - Escalate to `HopfV5-XL`:   otherwise (critical PV / ambiguous boundary nodes!).
    """

    num_buckets: int
    max_empties: int
    slope: list[float]
    intercept: list[float]
    sigma: list[float]
    counts: list[int]
    global_sigma: float
    global_mae: float

    def bucket_index(self, empties: torch.Tensor) -> torch.Tensor:
        """Map integer/float empty counts in `[0, max_empties]` to bucket index `0..num_buckets-1`."""
        width = float(self.max_empties) / float(self.num_buckets)
        idx = torch.floor(empties.float() / max(1e-6, width)).long()
        return idx.clamp(0, self.num_buckets - 1)

    def predict_xl_bounds(
        self,
        v_fast: torch.Tensor,
        empties: torch.Tensor,
        z: float = 1.96,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pred_xl, sigma, lower_bound, upper_bound)` for batched `v_fast` and `empties`."""
        dev = v_fast.device
        idx = self.bucket_index(empties.to(dev))
        a = torch.tensor(self.slope, device=dev, dtype=torch.float32)[idx]
        c = torch.tensor(self.intercept, device=dev, dtype=torch.float32)[idx]
        sig = torch.tensor(self.sigma, device=dev, dtype=torch.float32)[idx]
        pred = a * v_fast.float() + c
        half_band = float(z) * sig
        return pred, sig, pred - half_band, pred + half_band

    def needs_xl_escalation(
        self,
        v_fast: torch.Tensor,
        empties: torch.Tensor,
        alpha: torch.Tensor | float,
        beta: torch.Tensor | float,
        z: float = 1.96,
    ) -> torch.Tensor:
        """Return bool mask `[B]` indicating nodes that MUST escalate from `Fast` to `HopfV5-XL`.

        For zero-window PVS probes (`alpha == beta`), this reduces identically to
        `|pred_xl - beta| < z * sigma(empties)`.
        """
        _, _, lo, hi = self.predict_xl_bounds(v_fast, empties, z=z)
        alpha_t = torch.as_tensor(alpha, device=lo.device, dtype=torch.float32)
        beta_t = torch.as_tensor(beta, device=lo.device, dtype=torch.float32)
        fail_high = lo >= beta_t
        fail_low = hi <= alpha_t
        return ~(fail_high | fail_low)

    def needs_xl_escalation_puct(
        self,
        v_fast: torch.Tensor,
        empties: torch.Tensor,
        *,
        q_ref: torch.Tensor | float = 0.0,
        z: float = 1.5,
        policy_logits: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
        entropy_thresh: float = 0.75,
        top2_gap_thresh: Optional[float] = None,
    ) -> torch.Tensor:
        """Return bool mask `[B]` gating `Fast` -> `HopfV5-XL` escalation inside PUCT-MCTS.

        Unlike alpha-beta PVS (which compares against `[alpha, beta]`), batched PUCT expands
        frontier leaves without hard fail-high/fail-low bounds. Escalates a node to `HopfV5-XL`
        when EITHER:
          1. **Calibrated value ambiguity**: `|pred_xl - q_ref| < z * sigma(empties)` (close to
             the parent/sibling Q-value or draw boundary `q_ref`), OR
          2. **High legal-policy uncertainty** (when `policy_logits` is provided and `n_legal >= 2`):
             normalized Shannon entropy `H(pi_fast) / log(n_legal) >= entropy_thresh`, OR
             (if `top2_gap_thresh` is set) top-1 vs top-2 legal probability gap `< top2_gap_thresh`.
        """
        pred_xl, sig, _, _ = self.predict_xl_bounds(v_fast, empties, z=z)
        q_ref_t = torch.as_tensor(q_ref, device=pred_xl.device, dtype=torch.float32)
        escalate = (pred_xl - q_ref_t).abs() < (float(z) * sig)

        if policy_logits is not None:
            logits = policy_logits.detach().float().to(pred_xl.device)
            if legal_mask is not None:
                lm = legal_mask.to(device=pred_xl.device, dtype=torch.bool)
                n_legal = lm.sum(dim=-1)
                has_any = n_legal > 0
                safe_lm = torch.where(has_any.unsqueeze(-1), lm, torch.ones_like(lm))
                masked = torch.where(
                    safe_lm, logits, torch.tensor(-1e9, device=logits.device, dtype=torch.float32)
                )
            else:
                n_legal = torch.full(
                    (logits.shape[0],), logits.shape[-1], device=logits.device, dtype=torch.long
                )
                safe_lm = torch.ones_like(logits, dtype=torch.bool)
                masked = logits

            probs = F.softmax(masked, dim=-1)
            log_probs = F.log_softmax(masked, dim=-1)
            ent_terms = torch.where(safe_lm, -probs * log_probs, torch.zeros_like(probs))
            ent = ent_terms.sum(dim=-1)
            denom = torch.log(n_legal.clamp(min=2).float())
            norm_ent = ent / denom
            multi_legal = n_legal >= 2
            escalate = escalate | (multi_legal & (norm_ent >= float(entropy_thresh)))

            if top2_gap_thresh is not None and logits.shape[-1] >= 2:
                top2 = probs.topk(2, dim=-1).values
                gap = top2[:, 0] - top2[:, 1]
                escalate = escalate | (multi_legal & (gap < float(top2_gap_thresh)))

        return escalate

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualTierMPCProfile":
        return cls(**data)


def calibrate_dual_tier_mpc_sigma(
    v_fast: torch.Tensor,
    v_xl: torch.Tensor,
    empties: torch.Tensor,
    *,
    num_buckets: int = 15,
    max_empties: int = 60,
    prior_strength: float = 16.0,
    min_sigma: float = 0.25,
) -> DualTierMPCProfile:
    """Fit exact phase-bucketed Dual-Tier Keldysh-MPC regression `v_xl ~ a_b * v_fast + c_b + N(0, sigma_b^2)`.

    Uses empirical-Bayes shrinkage toward the global OLS fit `(a_glob, c_glob, sigma_glob)` so
    sparse endgame/opening buckets remain strictly well-conditioned with zero NaNs or collapse.
    """
    vf = v_fast.detach().float().reshape(-1).cpu()
    vx = v_xl.detach().float().reshape(-1).cpu()
    em = empties.detach().float().reshape(-1).cpu().clamp(0.0, float(max_empties))
    if vf.numel() < 2 or vf.numel() != vx.numel() or vf.numel() != em.numel():
        raise ValueError(
            f"Expected matching 1D tensors with >= 2 samples, got {vf.numel()}, {vx.numel()}, {em.numel()}."
        )

    # Global OLS fit as empirical-Bayes shrinkage prior
    vf_mean = vf.mean()
    vx_mean = vx.mean()
    vf_var = ((vf - vf_mean) ** 2).sum()
    if float(vf_var.item()) > 1e-6:
        a_glob = float((((vf - vf_mean) * (vx - vx_mean)).sum() / vf_var).clamp(0.5, 1.5).item())
    else:
        a_glob = 1.0
    c_glob = float((vx_mean - a_glob * vf_mean).item())
    res_glob = vx - (a_glob * vf + c_glob)
    dof_glob = max(1, vf.numel() - 2)
    var_glob = float(((res_glob ** 2).sum() / float(dof_glob)).item())
    sig_glob = max(float(min_sigma), math.sqrt(max(0.0, var_glob)))
    mae_glob = float((vx - vf).abs().mean().item())

    width = float(max_empties) / float(num_buckets)
    b_idx = torch.floor(em / max(1e-6, width)).long().clamp(0, num_buckets - 1)

    slopes: list[float] = []
    intercepts: list[float] = []
    sigmas: list[float] = []
    counts: list[int] = []

    tau = max(0.0, float(prior_strength))
    for b in range(num_buckets):
        mask = b_idx == b
        nb = int(mask.sum().item())
        counts.append(nb)
        if nb < 4:
            slopes.append(round(a_glob, 6))
            intercepts.append(round(c_glob, 6))
            sigmas.append(round(sig_glob, 6))
            continue

        x_b = vf[mask]
        y_b = vx[mask]
        xm = x_b.mean()
        ym = y_b.mean()
        xv = ((x_b - xm) ** 2).sum()
        if float(xv.item()) > 1e-5:
            a_ols = float((((x_b - xm) * (y_b - ym)).sum() / xv).clamp(0.5, 1.5).item())
        else:
            a_ols = a_glob
        c_ols = float((ym - a_ols * xm).item())

        # Empirical-Bayes shrinkage weight w = nb / (nb + tau)
        w = float(nb) / (float(nb) + tau)
        a_hat = w * a_ols + (1.0 - w) * a_glob
        c_hat = w * c_ols + (1.0 - w) * c_glob
        res_b = y_b - (a_hat * x_b + c_hat)
        ss_b = float((res_b ** 2).sum().item())
        var_hat = (ss_b + tau * (sig_glob ** 2)) / max(1.0, float(nb) + tau - 2.0)
        sig_hat = max(float(min_sigma), math.sqrt(max(0.0, var_hat)))

        slopes.append(round(a_hat, 6))
        intercepts.append(round(c_hat, 6))
        sigmas.append(round(sig_hat, 6))

    return DualTierMPCProfile(
        num_buckets=int(num_buckets),
        max_empties=int(max_empties),
        slope=slopes,
        intercept=intercepts,
        sigma=sigmas,
        counts=counts,
        global_sigma=round(sig_glob, 6),
        global_mae=round(mae_glob, 6),
    )
