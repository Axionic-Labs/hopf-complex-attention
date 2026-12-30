"""Rule-Based Evolutionary Architecture & Hyper-Efficiency Search Engine.

Unites:
1. `ArchGenome`: typed physics-architecture genome supporting both `HopfV5SpinorNet`
   (lazy-imported from `othello_hopf.models.hopf_v5`) and `HopfOthelloNet` (`v3`/`v4`).
2. `RuleBasedValidator`: deterministic symbolic grammar & hardware production rules:
   - Rule R1 (Strict Iso-FLOP MAC Cap): algebraic shrink-and-repair under `max_macs`.
   - Rule R2 (TensorCore HMMA Alignment): enforces `complex_dim % num_heads == 0`,
     `(2 * complex_dim) % 8 == 0`, `ffn_hidden % 8 == 0`, `phase_head_hidden % 8 == 0`.
   - Rule R3 (Symmetry & Gauge Hygiene): valid D4 config grammar + empirical exact D4
     equivariance verifier (`< 1e-4` on value and policy across all 8 symmetries).
3. `DiagnosticMutator` (Rule R4): explicit diagnostic rule-guided mutations inspecting
   parent telemetry (`val_mae`, `policy_top1`, `hard25_mae`, `boards_per_sec`, `total_macs`)
   to fire `R4_policy_lag`, `R4_throughput_boost`, `R4_tactical_hardness`, or
   `R4_capacity_shift_crossover`.
4. `MAPElitesArchive` + Exact NSGA-II Pareto Selection (`fast_non_dominated_sort`,
   `crowding_distance`, `nsga2_select`) over `(min val_mae, max policy_top1, min total_macs,
   max boards_per_sec)`.
5. `EvolutionaryArchSearch` + `evaluate_genome_proxy` with fingerprint deduplication cache.
6. `SearchGenome` + `evolve_search_params`: CMA-like evolutionary optimizer over PUCT-MCTS
   and Keldysh-MPC search parameters via paired XOT mini-matches.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..bench import benchmark_throughput, profile_model
from ..data import OthelloBatchCollator, OthelloPositionDataset
from ..game import bitboard as bb
from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS, apply_d4_policy, extract_features_batch
from ..game.xot import XOTOpening, generate_balanced_xot_openings
from ..losses import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target
from ..models.hopf_net import HopfConfig, HopfOthelloNet
from ..search import BatchedPUCTPlayer, MCTSConfig, OthelloPlayer, play_paired_xot_match

VALID_ATTN_MODES: tuple[str, ...] = ("hermitian_ctc", "hybrid_phase", "real_softmax")
VALID_FAMILIES: tuple[str, ...] = ("hopfv5", "hopfv3")


# ---------------------------------------------------------------------------
# 1. Typed Physics-Architecture Genome (`ArchGenome`)
# ---------------------------------------------------------------------------

@dataclass
class ArchGenome:
    """Typed physics-architecture & training meta-genome for HopfV5 and HopfV3/V4 evolution."""

    # Core HopfV5 architecture fields (exact field parity with HopfV5Config)
    complex_dim: int = 32
    num_blocks: int = 4
    num_heads: int = 4
    ffn_mult: float = 2.0
    stem_ray_channels: int = 4
    use_perimeter_stem: bool = True
    use_plaquette_stem: bool = True
    attn_mode: str = "hermitian_ctc"  # "hermitian_ctc" | "hybrid_phase" | "real_softmax"
    use_stuart_landau: bool = True
    use_meta_plasticity: bool = False
    use_z2_soliton: bool = True
    use_keldysh_ladder: bool = True
    use_stability_bc: bool = True
    use_betti_parity: bool = True
    num_phase_leaves: int = 15
    phase_head_hidden: int = 48

    # Training / Free-Energy meta-genes
    stage_aux_weight: float = 0.60
    lr_mult: float = 1.0

    # Provenance & target family (origin_rule excluded from fingerprint)
    family: str = "hopfv5"
    origin_rule: str = "seed"

    @property
    def real_dim(self) -> int:
        return int(2 * self.complex_dim)

    @property
    def ffn_hidden_complex(self) -> int:
        return max(8, int(round(self.complex_dim * self.ffn_mult)))

    @property
    def ffn_hidden(self) -> int:
        """Real-equivalent FFN hidden width (guaranteed multiple of 8 after Rule R2)."""
        return int(2 * self.ffn_hidden_complex)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchGenome:
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def fingerprint(self) -> str:
        """Exact deterministic deduplication key across all functional genes."""
        canonical = {
            "family": str(self.family),
            "complex_dim": int(self.complex_dim),
            "num_blocks": int(self.num_blocks),
            "num_heads": int(self.num_heads),
            "ffn_mult": round(float(self.ffn_mult), 4),
            "stem_ray_channels": int(self.stem_ray_channels),
            "use_perimeter_stem": bool(self.use_perimeter_stem),
            "use_plaquette_stem": bool(self.use_plaquette_stem),
            "attn_mode": str(self.attn_mode),
            "use_stuart_landau": bool(self.use_stuart_landau),
            "use_meta_plasticity": bool(self.use_meta_plasticity),
            "use_z2_soliton": bool(self.use_z2_soliton),
            "use_keldysh_ladder": bool(self.use_keldysh_ladder),
            "use_stability_bc": bool(self.use_stability_bc),
            "use_betti_parity": bool(self.use_betti_parity),
            "num_phase_leaves": int(self.num_phase_leaves),
            "phase_head_hidden": int(self.phase_head_hidden),
            "stage_aux_weight": round(float(self.stage_aux_weight), 4),
            "lr_mult": round(float(self.lr_mult), 4),
        }
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_hopf_v5_config(self) -> Any:
        """Lazy-import `HopfV5Config` from `othello_hopf.models.hopf_v5` and instantiate it."""
        mod = importlib.import_module("othello_hopf.models.hopf_v5")
        cfg_cls = getattr(mod, "HopfV5Config")
        field_names = {f.name for f in dataclasses.fields(cfg_cls)}
        kwargs = {
            "complex_dim": int(self.complex_dim),
            "num_blocks": int(self.num_blocks),
            "num_heads": int(self.num_heads),
            "ffn_mult": float(self.ffn_mult),
            "stem_ray_channels": int(self.stem_ray_channels),
            "use_perimeter_stem": bool(self.use_perimeter_stem),
            "use_plaquette_stem": bool(self.use_plaquette_stem),
            "attn_mode": str(self.attn_mode),
            "use_stuart_landau": bool(self.use_stuart_landau),
            "use_meta_plasticity": bool(self.use_meta_plasticity),
            "use_z2_soliton": bool(self.use_z2_soliton),
            "use_keldysh_ladder": bool(self.use_keldysh_ladder),
            "use_stability_bc": bool(self.use_stability_bc),
            "use_betti_parity": bool(self.use_betti_parity),
            "num_phase_leaves": int(self.num_phase_leaves),
            "phase_head_hidden": int(self.phase_head_hidden),
        }
        return cfg_cls(**{k: v for k, v in kwargs.items() if k in field_names})

    def to_hopf_v3_config(self) -> HopfConfig:
        """Adapter mapping `ArchGenome` cleanly onto `HopfConfig` (`HopfOthelloNet` v3/v4)."""
        # Derive spinor_channels (even, >= 4) from stem_ray_channels or complex_dim
        raw_c = self.stem_ray_channels if self.stem_ray_channels > 0 else max(4, self.complex_dim // 4)
        spinor_c = max(4, min(12, int(round(raw_c / 2.0)) * 2))

        # Derive stage_hidden (8-aligned) from complex_dim & ffn_mult
        stage_h = max(24, min(128, int(round((self.complex_dim * self.ffn_mult * 0.75) / 8.0)) * 8))

        # Optionally activate v4 ComplexOmegaGammaSpinorLoop when meta_plasticity is enabled
        use_loop = bool(self.use_meta_plasticity and self.use_stuart_landau and self.attn_mode == "hermitian_ctc")
        valid_loop_heads = [h for h in (1, 2, 4, 8) if (2 * spinor_c) % h == 0]
        loop_heads = min(valid_loop_heads, key=lambda h: abs(h - self.num_heads))

        return HopfConfig(
            spinor_channels=spinor_c,
            num_stages=max(1, min(6, int(self.num_blocks))),
            stage_hidden=stage_h,
            num_phase_leaves=int(self.num_phase_leaves),
            phase_head_hidden=int(self.phase_head_hidden),
            use_ray_holonomy=bool(self.stem_ray_channels > 0),
            use_chiral_perimeter=bool(self.use_perimeter_stem),
            use_plaquette_twist=bool(self.use_plaquette_stem),
            use_z2_soliton=bool(self.use_z2_soliton),
            use_stability_bc=bool(self.use_stability_bc),
            use_betti_parity=bool(self.use_betti_parity),
            use_keldysh_ladder=bool(self.use_keldysh_ladder),
            use_spinor_loop=use_loop,
            spinor_loops=max(2, min(4, int(self.num_blocks))),
            spinor_heads=int(loop_heads),
        )

    def build_model(self, family: Optional[str] = None) -> nn.Module:
        """Instantiate `HopfV5SpinorNet` or `HopfOthelloNet` from this genome."""
        fam = (family or self.family).lower()
        if fam == "hopfv5":
            mod = importlib.import_module("othello_hopf.models.hopf_v5")
            net_cls = getattr(mod, "HopfV5SpinorNet")
            return net_cls(self.to_hopf_v5_config())
        if fam == "hopfv3":
            return HopfOthelloNet(self.to_hopf_v3_config())
        raise ValueError(f"Unsupported architecture family {fam!r}; expected one of {VALID_FAMILIES}.")


def _hopfv5_available() -> bool:
    try:
        importlib.import_module("othello_hopf.models.hopf_v5")
        return True
    except ImportError:
        return False


def _estimate_hopf_v5_analytical_macs(genome: ArchGenome, num_tokens: int = 64) -> int:
    """First-principles real MAC estimator for `HopfV5SpinorNet` (used for ultra-fast repair
    loops and whenever `hopf_v5.py` is not yet compiled/imported).
    """
    V = int(num_tokens)
    D_c = int(genome.complex_dim)
    D_r = 2 * D_c
    L = int(genome.num_blocks)
    H = max(1, int(genome.num_heads))
    d_h = max(1, D_c // H)
    F_h = genome.ffn_hidden  # real-equivalent FFN hidden width (8-aligned)
    P_h = int(genome.phase_head_hidden)
    P_l = int(genome.num_phase_leaves)

    # 1. Input lift + optional physics stems
    macs = V * (SPATIAL_CHANNELS + GLOBAL_FEATURES) * D_r
    stem_out_ch = 0

    C_s = int(genome.stem_ray_channels)
    if C_s > 0:
        # HopfBoundaryLift + RayHolonomy (conv generators + Kogge-Stone 8-ray physics ops)
        lift_h = max(32, C_s * 4)
        macs += V * ((SPATIAL_CHANNELS + GLOBAL_FEATURES) * lift_h + lift_h * 3 * C_s)
        macs += V * C_s * (22 if genome.use_stability_bc else 10)
        macs += 2 * V * (3 * C_s + SPATIAL_CHANNELS) * (4 * C_s) + V * C_s * 950
        stem_out_ch += 16 * C_s

    C_aux = max(2, C_s)
    if genome.use_perimeter_stem:
        # ChiralPerimeterInflow (28-ring linear + 28-ring scans + isotropic inflow)
        macs += 28 * (3 * C_aux + SPATIAL_CHANNELS) * (4 * C_aux)
        macs += V * 9 * (8 * C_aux) + V * C_aux * 10 + 28 * C_aux * 306
        stem_out_ch += 8 * C_aux

    if genome.use_plaquette_stem:
        # PlaquetteTwist (112 edges x 2-way link MLP + 49 plaquettes Wilson + Berg-Luscher)
        node_d = 3 * C_aux + SPATIAL_CHANNELS
        p_hid = max(24, 3 * C_aux)
        macs += 224 * (2 * node_d * p_hid + p_hid * 3 * C_aux)
        macs += (V * 10 + 112 * 10 + 49 * 120) * C_aux
        stem_out_ch += 3 * C_aux

    if stem_out_ch > 0:
        macs += V * stem_out_ch * D_r

    # 2. L Complex Spinor / Transformer blocks
    if genome.attn_mode == "real_softmax":
        attn_per_blk = 4 * V * D_r * D_r + 2 * V * V * D_r
    elif genome.attn_mode == "hybrid_phase":
        attn_per_blk = 4 * V * D_r * D_r + 3 * V * V * D_r + 6 * H * V * V
    else:  # "hermitian_ctc"
        # Complex Q,K,V,O (4 * 4 * V * D_c^2 = 4 * V * D_r^2) + Hermitian QK^dagger & AV + phase
        attn_per_blk = 4 * V * D_r * D_r + 8 * H * V * V * d_h + 12 * H * V * V

    # SwiGLU / Gated Complex FFN (w_gate, w_up, w_down)
    ffn_per_blk = 3 * V * D_r * F_h
    sl_per_blk = (14 * V * D_c) if genome.use_stuart_landau else 0
    mp_per_blk = (2 * V * D_r * D_c + 4 * H * V * V) if genome.use_meta_plasticity else 0

    macs += L * (attn_per_blk + ffn_per_blk + sl_per_blk + mp_per_blk)

    # 3. Optional Z2 Soliton refinement branch
    if genome.use_z2_soliton:
        z_hid = max(32, D_r)
        macs += V * (D_r * z_hid + 9 * z_hid + z_hid * D_r) + V * D_c * 36

    # 4. 15-leaf PhaseTreeHead readout(s)
    n_heads_readout = (1 + L) if genome.use_keldysh_ladder else 1
    if genome.use_z2_soliton:
        n_heads_readout += 1
    per_head_macs = (6 * D_r + GLOBAL_FEATURES) * P_h + P_h * (5 * P_l + 1) + V * D_r
    macs += n_heads_readout * per_head_macs

    return int(macs)


def estimate_genome_macs(
    genome: ArchGenome,
    family: Optional[str] = None,
    exact_if_available: bool = True,
) -> int:
    """Return exact MACs via `profile_model` when the model class is available, else exact analytical MACs."""
    fam = (family or genome.family).lower()
    if fam == "hopfv3" and exact_if_available:
        model = HopfOthelloNet(genome.to_hopf_v3_config())
        return int(profile_model(model).total_macs)

    if fam == "hopfv5" and exact_if_available and _hopfv5_available():
        model = genome.build_model("hopfv5")
        if hasattr(model, "exact_mac_breakdown") and callable(model.exact_mac_breakdown):
            return int(model.exact_mac_breakdown()["total_macs"])
        prof_macs = int(profile_model(model).total_macs)
        if hasattr(model, "exact_total_macs") and callable(model.exact_total_macs):
            return max(prof_macs, int(model.exact_total_macs()))
        if hasattr(model, "analytical_extra_macs") and callable(model.analytical_extra_macs):
            return max(prof_macs, prof_macs + int(model.analytical_extra_macs()))
        return prof_macs

    return _estimate_hopf_v5_analytical_macs(genome)


# ---------------------------------------------------------------------------
# 2. Symbolic Physics & Hardware Production Rules (`RuleBasedValidator`)
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Outcome of applying Rules R1 (MAC Cap), R2 (TensorCore HMMA), and R3 (Symmetry Hygiene)."""

    genome: ArchGenome
    valid: bool
    estimated_macs: int
    repair_log: list[str] = field(default_factory=list)
    rejection_reason: Optional[str] = None


class RuleBasedValidator:
    """Deterministic symbolic grammar & hardware production-rule validator/repair engine.

    Enforces:
    - **Rule R1 (Strict Iso-FLOP MAC Cap)**: guarantees `total_macs <= max_macs` via a
      deterministic algebraic shrink-and-repair schedule (or rejects if irreducible).
    - **Rule R2 (TensorCore HMMA Alignment)**: enforces `complex_dim % num_heads == 0`,
      `(2 * complex_dim) % 8 == 0`, `ffn_hidden % 8 == 0`, `phase_head_hidden % 8 == 0`.
    - **Rule R3 (Symmetry & Gauge Hygiene)**: enforces valid exact-$D_4$ configuration space
      and exposes `verify_d4_equivariance(model, tol=1e-4)` for Pareto winners.
    """

    def __init__(
        self,
        max_macs: int = 10_750_000,
        family: str = "hopfv5",
        exact_mac_check: bool = True,
    ) -> None:
        self.max_macs = int(max_macs)
        self.family = family.lower()
        self.exact_mac_check = bool(exact_mac_check)

    @staticmethod
    def _closest_valid_heads(complex_dim: int, target_heads: int) -> int:
        candidates = [
            h for h in (1, 2, 4, 6, 8, 12, 16)
            if complex_dim % h == 0 and (complex_dim // h) >= 4
        ]
        if not candidates:
            candidates = [h for h in (1, 2, 4, 8) if complex_dim % h == 0]
        if not candidates:
            return 1
        return min(candidates, key=lambda h: (abs(h - target_heads), -h))

    def apply_rule_r2_tensorcore_alignment(
        self, g: ArchGenome, log: list[str]
    ) -> ArchGenome:
        """Rule R2: Snap all widths & head counts to TensorCore HMMA 8-element tiles."""
        # 1. complex_dim: multiple of 4 in [8, 128] so real_dim = 2 * complex_dim is multiple of 8
        c_clamped = max(8, min(128, int(g.complex_dim)))
        c_aligned = max(8, int(round(c_clamped / 4.0)) * 4)
        if c_aligned != g.complex_dim:
            log.append(f"R2:complex_dim {g.complex_dim}->{c_aligned} (2*D_c%8==0)")
            g.complex_dim = c_aligned

        # 2. num_heads divides complex_dim with head_dim >= 4
        h_aligned = self._closest_valid_heads(g.complex_dim, int(g.num_heads))
        if h_aligned != g.num_heads:
            log.append(f"R2:num_heads {g.num_heads}->{h_aligned} (divides D_c={g.complex_dim})")
            g.num_heads = h_aligned

        # 3. ffn_hidden aligned to multiple of 8 (both complex and real views multiple of 8!)
        mult_clamped = max(0.75, min(4.0, float(g.ffn_mult)))
        ffn_c = max(8, int(round((g.complex_dim * mult_clamped) / 8.0)) * 8)
        new_mult = round(ffn_c / float(g.complex_dim), 6)
        if abs(new_mult - g.ffn_mult) > 1e-5:
            log.append(f"R2:ffn_mult {g.ffn_mult:.3f}->{new_mult:.4f} (ffn_c={ffn_c},ffn_r={2*ffn_c}%8==0)")
            g.ffn_mult = new_mult

        # 4. phase_head_hidden aligned to multiple of 8 in [24, 128]
        ph_clamped = max(24, min(128, int(g.phase_head_hidden)))
        ph_aligned = max(24, int(round(ph_clamped / 8.0)) * 8)
        if ph_aligned != g.phase_head_hidden:
            log.append(f"R2:phase_head_hidden {g.phase_head_hidden}->{ph_aligned}")
            g.phase_head_hidden = ph_aligned

        # 5. stem_ray_channels: 0 or even in [2, 12]
        sr_clamped = max(0, min(12, int(g.stem_ray_channels)))
        if sr_clamped > 0 and (sr_clamped % 2 != 0):
            sr_clamped = sr_clamped + 1 if sr_clamped < 12 else sr_clamped - 1
        if sr_clamped != g.stem_ray_channels:
            log.append(f"R2:stem_ray_channels {g.stem_ray_channels}->{sr_clamped}")
            g.stem_ray_channels = sr_clamped

        # 6. Bounds on depth, phase leaves, and training meta-genes
        g.num_blocks = max(1, min(8, int(g.num_blocks)))
        g.num_phase_leaves = max(1, min(30, int(g.num_phase_leaves)))
        g.stage_aux_weight = round(max(0.0, min(1.5, float(g.stage_aux_weight))), 4)
        g.lr_mult = round(max(0.25, min(2.5, float(g.lr_mult))), 4)
        return g

    def apply_rule_r3_symmetry_hygiene(
        self, g: ArchGenome, log: list[str]
    ) -> ArchGenome:
        """Rule R3: Enforce valid exact-D4 gauge/symmetry configuration grammar."""
        if g.family not in VALID_FAMILIES:
            log.append(f"R3:family {g.family!r}->{self.family!r}")
            g.family = self.family
        if g.attn_mode not in VALID_ATTN_MODES:
            log.append(f"R3:attn_mode {g.attn_mode!r}->'hermitian_ctc'")
            g.attn_mode = "hermitian_ctc"
        # Ensure pure-boolean flags
        g.use_perimeter_stem = bool(g.use_perimeter_stem)
        g.use_plaquette_stem = bool(g.use_plaquette_stem)
        g.use_stuart_landau = bool(g.use_stuart_landau)
        g.use_meta_plasticity = bool(g.use_meta_plasticity)
        g.use_z2_soliton = bool(g.use_z2_soliton)
        g.use_keldysh_ladder = bool(g.use_keldysh_ladder)
        g.use_stability_bc = bool(g.use_stability_bc)
        g.use_betti_parity = bool(g.use_betti_parity)
        return g

    def _measure_macs(self, g: ArchGenome) -> int:
        return estimate_genome_macs(g, family=g.family, exact_if_available=self.exact_mac_check)

    def validate_and_repair(self, genome: ArchGenome) -> ValidationResult:
        """Apply Rules R3 -> R2 -> R1 (deterministic shrink-and-repair under `max_macs`)."""
        g = copy.deepcopy(genome)
        g.family = self.family
        log: list[str] = []

        self.apply_rule_r3_symmetry_hygiene(g, log)
        self.apply_rule_r2_tensorcore_alignment(g, log)

        macs = self._measure_macs(g)
        if macs <= self.max_macs:
            return ValidationResult(genome=g, valid=True, estimated_macs=macs, repair_log=log)

        # Rule R1: Deterministic algebraic shrink ladder until macs <= max_macs
        for _step in range(48):
            if macs <= self.max_macs:
                break

            prev_macs = macs
            repaired = False

            # Step 1: Shrink FFN hidden width by 8 complex channels (down to min ffn_mult >= 1.0)
            cur_ffn_c = g.ffn_hidden_complex
            min_ffn_c = max(8, int(math.ceil(g.complex_dim / 8.0)) * 8)
            if cur_ffn_c > min_ffn_c:
                next_ffn_c = max(min_ffn_c, cur_ffn_c - 8)
                old_m = g.ffn_mult
                g.ffn_mult = round(next_ffn_c / float(g.complex_dim), 6)
                log.append(f"R1:shrank ffn_mult {old_m:.3f}->{g.ffn_mult:.4f}")
                repaired = True
            # Step 2: Shrink stem_ray_channels down to 4 (or 0 in hopfv5)
            elif g.stem_ray_channels > 4:
                old_sr = g.stem_ray_channels
                g.stem_ray_channels = max(4, g.stem_ray_channels - 2)
                log.append(f"R1:shrank stem_ray_channels {old_sr}->{g.stem_ray_channels}")
                repaired = True
            # Step 3: Shrink complex_dim by 4 (preserving 2*D_c % 8 == 0)
            elif g.complex_dim > 16:
                old_c = g.complex_dim
                g.complex_dim = max(16, g.complex_dim - 4)
                log.append(f"R1:shrank complex_dim {old_c}->{g.complex_dim}")
                repaired = True
            # Step 4: Reduce depth num_blocks
            elif g.num_blocks > 2:
                old_b = g.num_blocks
                g.num_blocks -= 1
                log.append(f"R1:shrank num_blocks {old_b}->{g.num_blocks}")
                repaired = True
            # Step 5: Disable expensive optional modules in deterministic order
            elif g.use_meta_plasticity:
                g.use_meta_plasticity = False
                log.append("R1:disabled use_meta_plasticity")
                repaired = True
            elif g.use_plaquette_stem:
                g.use_plaquette_stem = False
                log.append("R1:disabled use_plaquette_stem")
                repaired = True
            elif g.use_z2_soliton:
                g.use_z2_soliton = False
                log.append("R1:disabled use_z2_soliton")
                repaired = True
            elif g.use_perimeter_stem:
                g.use_perimeter_stem = False
                log.append("R1:disabled use_perimeter_stem")
                repaired = True
            elif g.stem_ray_channels > 0:
                old_sr = g.stem_ray_channels
                g.stem_ray_channels = max(0, g.stem_ray_channels - 2)
                log.append(f"R1:shrank stem_ray_channels {old_sr}->{g.stem_ray_channels}")
                repaired = True
            elif g.complex_dim > 8:
                old_c = g.complex_dim
                g.complex_dim = max(8, g.complex_dim - 4)
                log.append(f"R1:shrank complex_dim {old_c}->{g.complex_dim}")
                repaired = True
            elif g.num_blocks > 1:
                g.num_blocks -= 1
                log.append(f"R1:shrank num_blocks -> {g.num_blocks}")
                repaired = True
            elif g.phase_head_hidden > 24:
                old_ph = g.phase_head_hidden
                g.phase_head_hidden = 24
                log.append(f"R1:shrank phase_head_hidden {old_ph}->24")
                repaired = True

            if not repaired:
                break

            self.apply_rule_r2_tensorcore_alignment(g, log)
            macs = self._measure_macs(g)
            if macs >= prev_macs and not (g.complex_dim > 8 or g.num_blocks > 1 or g.stem_ray_channels > 0):
                break

        if macs > self.max_macs:
            return ValidationResult(
                genome=g,
                valid=False,
                estimated_macs=macs,
                repair_log=log,
                rejection_reason=f"R1_REJECT: minimum repaired MACs ({macs:,}) still exceeds cap ({self.max_macs:,})",
            )
        return ValidationResult(genome=g, valid=True, estimated_macs=macs, repair_log=log)


def verify_d4_equivariance(
    model: nn.Module,
    tol: float = 1e-4,
    perturb_zero_init: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Rule R3 empirical gate: verify exact D4 equivariance across all 8 symmetries (`sym=0..7`).

    Perturbs zero-initialized layers on a temporary clone when `perturb_zero_init=True` so
    every active stage and soliton operator is genuinely exercised!
    """
    test_model = copy.deepcopy(model).cpu().eval()
    if perturb_zero_init:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for param in test_model.parameters():
                if param.abs().max().item() == 0.0:
                    scale = 0.2 if param.ndim >= 2 else 0.08
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale)

    # Collect 4 distinct asymmetric midgame boards
    rng = random.Random(seed)
    P, O = bb.INITIAL_P, bb.INITIAL_O
    boards: list[tuple[int, int]] = []
    for step in range(24):
        ml = bb.legal_moves_list(P, O)
        if not ml:
            P, O = O, P
            continue
        P, O = bb.apply_move(P, O, rng.choice(ml))
        if step in (12, 16, 20, 23):
            boards.append((P, O))
    if not boards:
        boards = [(bb.INITIAL_P, bb.INITIAL_O)]

    Ps = [p for p, _ in boards]
    Os = [o for _, o in boards]
    x_sp_np, x_gl_np = extract_features_batch(Ps, Os)
    x_sp = torch.from_numpy(x_sp_np)
    x_gl = torch.from_numpy(x_gl_np)

    max_val_err = 0.0
    max_pol_err = 0.0
    with torch.no_grad():
        base_out = test_model(x_sp, x_gl)
        for sym in range(1, 8):
            Ps_g = [bb.transform_bitboard(p, sym) for p in Ps]
            Os_g = [bb.transform_bitboard(o, sym) for o in Os]
            sp_g_np, gl_g_np = extract_features_batch(Ps_g, Os_g)
            out_g = test_model(torch.from_numpy(sp_g_np), torch.from_numpy(gl_g_np))

            v_err = float((out_g.disc_diff - base_out.disc_diff).abs().max().item())
            p_err = float(
                (out_g.policy_logits - apply_d4_policy(base_out.policy_logits, sym)).abs().max().item()
            )
            max_val_err = max(max_val_err, v_err)
            max_pol_err = max(max_pol_err, p_err)

    passed = (max_val_err < tol) and (max_pol_err < tol)
    return {
        "passed": bool(passed),
        "tol": float(tol),
        "max_val_err": float(max_val_err),
        "max_pol_err": float(max_pol_err),
    }


# ---------------------------------------------------------------------------
# 3. Multi-Objective NSGA-II Pareto + 2D MAP-Elites Archive
# ---------------------------------------------------------------------------

@dataclass
class ArchiveEntry:
    """Evaluated candidate telemetry stored in the MAP-Elites archive & NSGA-II frontier."""

    genome: ArchGenome
    val_mae: float
    policy_top1: float
    wdl_acc: float
    hard25_mae: float
    hard25_z2_lift: float
    total_macs: int
    params: int
    boards_per_sec: float
    boards_per_sec_128: float = 0.0
    boards_per_sec_512: float = 0.0
    efficiency_score: float = 0.0
    keldysh_monotonic: bool = True
    generation: int = 0
    eval_seconds: float = 0.0
    repair_log: list[str] = field(default_factory=list)
    d4_verified: Optional[bool] = None
    d4_max_val_err: Optional[float] = None
    d4_max_pol_err: Optional[float] = None

    @property
    def fingerprint(self) -> str:
        return self.genome.fingerprint()

    def pareto_objectives(self) -> tuple[float, float, float, float]:
        """4-objective vector to MINIMIZE: (val_mae, -policy_top1, total_macs, -boards_per_sec)."""
        return (
            float(self.val_mae),
            -float(self.policy_top1),
            float(self.total_macs),
            -float(self.boards_per_sec),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "genome": self.genome.to_dict(),
            "val_mae": round(float(self.val_mae), 5),
            "policy_top1": round(float(self.policy_top1), 5),
            "wdl_acc": round(float(self.wdl_acc), 5),
            "hard25_mae": round(float(self.hard25_mae), 5),
            "hard25_z2_lift": round(float(self.hard25_z2_lift), 5),
            "total_macs": int(self.total_macs),
            "params": int(self.params),
            "boards_per_sec": round(float(self.boards_per_sec), 1),
            "boards_per_sec_128": round(float(self.boards_per_sec_128), 1),
            "boards_per_sec_512": round(float(self.boards_per_sec_512), 1),
            "efficiency_score": round(float(self.efficiency_score), 5),
            "keldysh_monotonic": bool(self.keldysh_monotonic),
            "generation": int(self.generation),
            "eval_seconds": round(float(self.eval_seconds), 2),
            "repair_log": list(self.repair_log),
            "d4_verified": self.d4_verified,
            "d4_max_val_err": self.d4_max_val_err,
            "d4_max_pol_err": self.d4_max_pol_err,
        }


def compute_efficiency_score(
    val_mae: float,
    policy_top1: float,
    total_macs: int,
    boards_per_sec: float,
    max_macs: int = 10_750_000,
    ref_throughput: float = 8_000.0,
) -> float:
    """Transparent scalarized hyper-efficiency score (higher is strictly better).

    Accuracy (`-val_mae + 2.5 * policy_top1`) dominates so weak fast nets cannot displace
    accurate nets, while MAC parsimony and GPU throughput reward Pareto efficiency.
    """
    mac_parsimony = max(0.0, 1.0 - float(total_macs) / max(1.0, float(max_macs)))
    speed_bonus = math.log2(max(1.0, float(boards_per_sec)) / max(1.0, float(ref_throughput)))
    return float(-float(val_mae) + 2.5 * float(policy_top1) + 0.15 * mac_parsimony + 0.12 * speed_bonus)


def _dominates(obj_a: tuple[float, ...], obj_b: tuple[float, ...]) -> bool:
    le_all = True
    lt_any = False
    for a, b in zip(obj_a, obj_b):
        if a > b:
            le_all = False
            break
        if a < b:
            lt_any = True
    return le_all and lt_any


def fast_non_dominated_sort(entries: Sequence[ArchiveEntry]) -> list[list[int]]:
    """Exact NSGA-II non-dominated sorting returning Pareto fronts `[F_0, F_1, ...]`."""
    n = len(entries)
    if n == 0:
        return []

    objs = [e.pareto_objectives() for e in entries]
    S: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                S[p].append(q)
            elif _dominates(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts


def crowding_distance(entries: Sequence[ArchiveEntry], front: Sequence[int]) -> dict[int, float]:
    """Exact NSGA-II normalized crowding distance for a single Pareto front."""
    m = len(front)
    dist: dict[int, float] = {idx: 0.0 for idx in front}
    if m == 0:
        return dist
    if m <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist

    objs = {idx: entries[idx].pareto_objectives() for idx in front}
    n_obj = len(objs[front[0]])

    for k in range(n_obj):
        ordered = sorted(front, key=lambda idx: objs[idx][k])
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        lo = objs[ordered[0]][k]
        hi = objs[ordered[-1]][k]
        span = hi - lo
        if span <= 1e-12:
            continue
        for pos in range(1, m - 1):
            if math.isinf(dist[ordered[pos]]):
                continue
            dist[ordered[pos]] += (objs[ordered[pos + 1]][k] - objs[ordered[pos - 1]][k]) / span
    return dist


def nsga2_select(entries: Sequence[ArchiveEntry], k: int) -> list[ArchiveEntry]:
    """Select top-`k` elites by `(Pareto rank ASC, crowding distance DESC)`."""
    if k <= 0 or not entries:
        return []
    fronts = fast_non_dominated_sort(entries)
    selected: list[ArchiveEntry] = []
    for front in fronts:
        if len(selected) + len(front) <= k:
            selected.extend(entries[i] for i in front)
        else:
            need = k - len(selected)
            cd = crowding_distance(entries, front)
            ranked = sorted(front, key=lambda i: (cd[i], entries[i].efficiency_score), reverse=True)
            selected.extend(entries[i] for i in ranked[:need])
            break
    return selected


class MAPElitesArchive:
    """2D Quality-Diversity MAP-Elites Grid over `(Throughput Tier x MAC Efficiency)`."""

    def __init__(
        self,
        max_macs: int = 10_750_000,
        throughput_edges: tuple[float, float, float] = (3_000.0, 8_000.0, 18_000.0),
        mac_ratio_edges: tuple[float, float, float] = (0.45, 0.70, 0.90),
    ) -> None:
        self.max_macs = int(max_macs)
        self.throughput_edges = tuple(float(x) for x in throughput_edges)
        self.mac_ratio_edges = tuple(float(x) for x in mac_ratio_edges)
        self.cells: dict[tuple[int, int], ArchiveEntry] = {}
        self.all_entries: list[ArchiveEntry] = []

    @property
    def num_throughput_bins(self) -> int:
        return len(self.throughput_edges) + 1

    @property
    def num_mac_bins(self) -> int:
        return len(self.mac_ratio_edges) + 1

    def cell_coords(self, entry: ArchiveEntry) -> tuple[int, int]:
        bps = float(entry.boards_per_sec)
        t_bin = 0
        for edge in self.throughput_edges:
            if bps >= edge:
                t_bin += 1

        ratio = float(entry.total_macs) / max(1.0, float(self.max_macs))
        m_bin = 0
        for edge in self.mac_ratio_edges:
            if ratio >= edge:
                m_bin += 1
        return (t_bin, m_bin)

    def try_insert(self, entry: ArchiveEntry) -> bool:
        """Insert entry into its `(throughput_bin, mac_bin)` cell if empty or strictly better."""
        self.all_entries.append(entry)
        coord = self.cell_coords(entry)
        incumbent = self.cells.get(coord)
        if incumbent is None or entry.efficiency_score > incumbent.efficiency_score:
            self.cells[coord] = entry
            return True
        return False

    def elites(self) -> list[ArchiveEntry]:
        return list(self.cells.values())

    def pareto_front(self) -> list[ArchiveEntry]:
        if not self.all_entries:
            return []
        fronts = fast_non_dominated_sort(self.all_entries)
        return [self.all_entries[i] for i in fronts[0]] if fronts else []

    def best_overall(self) -> Optional[ArchiveEntry]:
        if not self.all_entries:
            return None
        return max(self.all_entries, key=lambda e: e.efficiency_score)

    def median_stats(self) -> dict[str, float]:
        pool = self.elites() if self.cells else self.all_entries
        if not pool:
            return {
                "median_val_mae": 5.0,
                "median_policy_top1": 0.5,
                "median_bps": self.throughput_edges[1],
            }
        return {
            "median_val_mae": float(np.median([e.val_mae for e in pool])),
            "median_policy_top1": float(np.median([e.policy_top1 for e in pool])),
            "median_bps": float(np.median([e.boards_per_sec for e in pool])),
        }

    def format_grid(self) -> str:
        t_labels = [
            f"T0(<{self.throughput_edges[0]/1000:.1f}k)",
            f"T1({self.throughput_edges[0]/1000:.1f}-{self.throughput_edges[1]/1000:.1f}k)",
            f"T2({self.throughput_edges[1]/1000:.1f}-{self.throughput_edges[2]/1000:.1f}k)",
            f"T3(>={self.throughput_edges[2]/1000:.1f}k)",
        ]
        m_labels = [
            f"M0(<={int(self.mac_ratio_edges[0]*100)}%)",
            f"M1({int(self.mac_ratio_edges[0]*100)}-{int(self.mac_ratio_edges[1]*100)}%)",
            f"M2({int(self.mac_ratio_edges[1]*100)}-{int(self.mac_ratio_edges[2]*100)}%)",
            f"M3(>{int(self.mac_ratio_edges[2]*100)}%)",
        ]
        col_w = 24
        header = f"{'Throughput \\ MAC':<18} | " + " | ".join(f"{ml:^{col_w}}" for ml in m_labels)
        sep = "-" * len(header)
        lines = [sep, header, sep]
        for t in range(self.num_throughput_bins):
            row_cells: list[str] = []
            for m in range(self.num_mac_bins):
                e = self.cells.get((t, m))
                if e is None:
                    row_cells.append(f"{'---':^{col_w}}")
                else:
                    txt = f"MAE={e.val_mae:.3f} P={e.policy_top1*100:4.1f}% {e.total_macs/1e6:4.1f}M"
                    row_cells.append(f"{txt:^{col_w}}")
            lines.append(f"{t_labels[t]:<18} | " + " | ".join(row_cells))
        lines.append(sep)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_macs": self.max_macs,
            "throughput_edges": list(self.throughput_edges),
            "mac_ratio_edges": list(self.mac_ratio_edges),
            "coverage": f"{len(self.cells)}/{self.num_throughput_bins * self.num_mac_bins}",
            "cells": {f"{t},{m}": e.to_dict() for (t, m), e in sorted(self.cells.items())},
        }


# ---------------------------------------------------------------------------
# 4. Rule R4: Diagnostic Rule-Guided Mutation & Pareto Crossover Engine
# ---------------------------------------------------------------------------

class DiagnosticMutator:
    """Symbolic Rule R4 mutation engine driven by parent empirical telemetry.

    Instead of blind random bit-flips, diagnoses the parent's bottleneck against archive
    medians & hardware targets and fires an explicit symbolic production rule:
    - `R4_policy_lag`: policy lags median while value MAE is strong -> enable/widen
      `stem_ray_channels` or `use_plaquette_stem` / `use_perimeter_stem`.
    - `R4_throughput_boost`: throughput lags target -> prune slow stems and reallocate
      MAC budget to TensorCore-aligned `complex_dim` / `ffn_mult`.
    - `R4_tactical_hardness`: elevated `hard25_mae / val_mae` ratio -> enable
      `use_meta_plasticity`, `attn_mode="hermitian_ctc"`, or `use_z2_soliton`.
    - `R4_capacity_shift_crossover`: balanced elite -> crossover between fast-frontier
      and high-precision elites + targeted capacity/meta-gene exploration.
    """

    def __init__(
        self,
        validator: RuleBasedValidator,
        target_boards_per_sec: float = 8_000.0,
        hard_ratio_threshold: float = 1.35,
        seed: int = 42,
    ) -> None:
        self.validator = validator
        self.target_boards_per_sec = float(target_boards_per_sec)
        self.hard_ratio_threshold = float(hard_ratio_threshold)
        self.rng = random.Random(seed)

    def diagnose_rule(
        self,
        parent: ArchiveEntry,
        archive_stats: Mapping[str, float],
    ) -> str:
        """Deterministically identify which Rule R4 production rule fires for `parent`."""
        med_mae = float(archive_stats.get("median_val_mae", parent.val_mae))
        med_pol = float(archive_stats.get("median_policy_top1", parent.policy_top1))

        # 1. Policy-lag rule: policy trails median while value MAE is competitive
        if parent.policy_top1 < med_pol - 1e-4 and parent.val_mae <= med_mae * 1.05:
            return "R4_policy_lag"

        # 2. Tactical-hardness rule: disproportionate error on hardest 25% tactical boards
        hard_ratio = parent.hard25_mae / max(1e-6, parent.val_mae)
        if hard_ratio > self.hard_ratio_threshold:
            return "R4_tactical_hardness"

        # 3. Throughput-boost rule: boards/sec trails hardware target
        if parent.boards_per_sec < self.target_boards_per_sec:
            return "R4_throughput_boost"

        # 4. Capacity-shift / Pareto frontier crossover rule
        return "R4_capacity_shift_crossover"

    def _apply_policy_lag(self, g: ArchGenome) -> ArchGenome:
        if g.stem_ray_channels == 0:
            g.stem_ray_channels = 4
        elif not g.use_plaquette_stem:
            g.use_plaquette_stem = True
        elif g.stem_ray_channels < 8:
            g.stem_ray_channels = min(8, g.stem_ray_channels + 2)
        elif not g.use_perimeter_stem:
            g.use_perimeter_stem = True
        else:
            # Also sharpen intermediate policy/stage calibration slightly
            g.stage_aux_weight = round(min(1.2, g.stage_aux_weight + 0.15), 4)
        return g

    def _apply_throughput_boost(self, g: ArchGenome) -> ArchGenome:
        # Prune slow sequential stems & reallocate MAC budget to TensorCore width/FFN
        if g.use_plaquette_stem:
            g.use_plaquette_stem = False
            g.complex_dim = min(96, g.complex_dim + 4)
        elif g.use_perimeter_stem:
            g.use_perimeter_stem = False
            g.complex_dim = min(96, g.complex_dim + 4)
        elif g.stem_ray_channels > 0:
            g.stem_ray_channels = max(0, g.stem_ray_channels - 2)
            g.ffn_mult = round(min(3.5, g.ffn_mult + 0.25), 4)
        elif g.attn_mode == "hermitian_ctc":
            g.attn_mode = "hybrid_phase"
            g.complex_dim = min(96, g.complex_dim + 4)
        else:
            g.num_blocks = max(2, g.num_blocks - 1)
            g.complex_dim = min(96, g.complex_dim + 8)
        return g

    def _apply_tactical_hardness(self, g: ArchGenome) -> ArchGenome:
        if not g.use_meta_plasticity:
            g.use_meta_plasticity = True
        elif g.attn_mode != "hermitian_ctc":
            g.attn_mode = "hermitian_ctc"
        elif not g.use_z2_soliton:
            g.use_z2_soliton = True
        elif not g.use_stuart_landau:
            g.use_stuart_landau = True
        else:
            g.num_blocks = min(6, g.num_blocks + 1)
        return g

    def _apply_capacity_shift_crossover(
        self,
        parent: ArchiveEntry,
        pareto_pool: Sequence[ArchiveEntry],
    ) -> ArchGenome:
        child = copy.deepcopy(parent.genome)
        if len(pareto_pool) >= 2:
            fast_elite = max(pareto_pool, key=lambda e: e.boards_per_sec).genome
            prec_elite = min(pareto_pool, key=lambda e: e.val_mae).genome
            mate = fast_elite if parent.genome.fingerprint() == prec_elite.fingerprint() else prec_elite
            # Uniform blockwise crossover across architectural genes
            crossover_fields = (
                "complex_dim",
                "num_blocks",
                "num_heads",
                "ffn_mult",
                "stem_ray_channels",
                "use_perimeter_stem",
                "use_plaquette_stem",
                "attn_mode",
                "use_stuart_landau",
                "use_meta_plasticity",
                "use_z2_soliton",
                "use_keldysh_ladder",
                "stage_aux_weight",
                "lr_mult",
            )
            for fname in crossover_fields:
                if self.rng.random() < 0.5:
                    setattr(child, fname, getattr(mate, fname))

        # Apply one clean capacity or meta-gene exploration step
        knob = self.rng.choice(
            ("complex_dim", "num_blocks", "ffn_mult", "attn_mode", "lr_mult", "stage_aux_weight", "stem_ray_channels")
        )
        if knob == "complex_dim":
            child.complex_dim = max(12, min(80, child.complex_dim + self.rng.choice((-8, -4, 4, 8))))
        elif knob == "num_blocks":
            child.num_blocks = max(2, min(6, child.num_blocks + self.rng.choice((-1, 1))))
        elif knob == "ffn_mult":
            child.ffn_mult = round(max(1.0, min(3.25, child.ffn_mult + self.rng.choice((-0.5, -0.25, 0.25, 0.5)))), 4)
        elif knob == "attn_mode":
            child.attn_mode = self.rng.choice(VALID_ATTN_MODES)
        elif knob == "lr_mult":
            child.lr_mult = round(max(0.5, min(1.8, child.lr_mult * self.rng.choice((0.8, 1.25)))), 4)
        elif knob == "stage_aux_weight":
            child.stage_aux_weight = round(max(0.1, min(1.2, child.stage_aux_weight + self.rng.choice((-0.2, 0.2)))), 4)
        elif knob == "stem_ray_channels":
            child.stem_ray_channels = self.rng.choice((0, 2, 4, 6, 8))
        return child

    def mutate(
        self,
        parent: ArchiveEntry,
        archive_stats: Mapping[str, float],
        pareto_pool: Sequence[ArchiveEntry] = (),
        force_rule: Optional[str] = None,
    ) -> tuple[ValidationResult, str]:
        """Fire a diagnosed (or forced) Rule R4 mutation and immediately repair via R1/R2/R3."""
        rule = force_rule or self.diagnose_rule(parent, archive_stats)
        child = copy.deepcopy(parent.genome)

        if rule == "R4_policy_lag":
            child = self._apply_policy_lag(child)
        elif rule == "R4_throughput_boost":
            child = self._apply_throughput_boost(child)
        elif rule == "R4_tactical_hardness":
            child = self._apply_tactical_hardness(child)
        else:
            rule = "R4_capacity_shift_crossover"
            child = self._apply_capacity_shift_crossover(parent, pareto_pool)

        child.origin_rule = rule
        val_res = self.validator.validate_and_repair(child)
        return val_res, rule


# ---------------------------------------------------------------------------
# 5. Seed Population & Fast Real-Data BF16 Proxy Evaluator
# ---------------------------------------------------------------------------

def build_seed_population(
    pop_size: int,
    validator: RuleBasedValidator,
    family: str = "hopfv5",
    seed: int = 42,
) -> list[ValidationResult]:
    """Generate a diverse, physics-grounded initial population spanning the speed-accuracy space."""
    templates = [
        # 1. Balanced Hermitian-CTC + Stuart-Landau + full physics stems
        ArchGenome(
            complex_dim=28, num_blocks=4, num_heads=4, ffn_mult=2.0,
            stem_ray_channels=4, use_perimeter_stem=True, use_plaquette_stem=True,
            attn_mode="hermitian_ctc", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=True, family=family, origin_rule="seed_balanced_ctc",
        ),
        # 2. Hyper-Fast TensorCore Pure Spinor (zero slow stems, wider TensorCore width)
        ArchGenome(
            complex_dim=40, num_blocks=4, num_heads=4, ffn_mult=2.0,
            stem_ray_channels=0, use_perimeter_stem=False, use_plaquette_stem=False,
            attn_mode="hybrid_phase", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=False, family=family, origin_rule="seed_fast_tensorcore",
        ),
        # 3. Tactical Meta-Plasticity + Z2 Soliton specialist
        ArchGenome(
            complex_dim=24, num_blocks=4, num_heads=4, ffn_mult=1.5,
            stem_ray_channels=4, use_perimeter_stem=True, use_plaquette_stem=True,
            attn_mode="hermitian_ctc", use_stuart_landau=True, use_meta_plasticity=True,
            use_z2_soliton=True, family=family, origin_rule="seed_tactical_soliton",
        ),
        # 4. Hybrid-Phase + Ray/Plaquette policy specialist
        ArchGenome(
            complex_dim=32, num_blocks=3, num_heads=4, ffn_mult=2.0,
            stem_ray_channels=6, use_perimeter_stem=False, use_plaquette_stem=True,
            attn_mode="hybrid_phase", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=True, family=family, origin_rule="seed_policy_hybrid",
        ),
        # 5. Deep-Narrow Keldysh stack
        ArchGenome(
            complex_dim=20, num_blocks=6, num_heads=4, ffn_mult=1.6,
            stem_ray_channels=4, use_perimeter_stem=True, use_plaquette_stem=False,
            attn_mode="hermitian_ctc", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=True, family=family, origin_rule="seed_deep_keldysh",
        ),
        # 6. Wide-Shallow High-Throughput
        ArchGenome(
            complex_dim=44, num_blocks=3, num_heads=4, ffn_mult=1.8,
            stem_ray_channels=2, use_perimeter_stem=False, use_plaquette_stem=False,
            attn_mode="hybrid_phase", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=False, family=family, origin_rule="seed_wide_shallow",
        ),
        # 7. Real-Softmax Control Anchor
        ArchGenome(
            complex_dim=32, num_blocks=4, num_heads=4, ffn_mult=2.0,
            stem_ray_channels=0, use_perimeter_stem=False, use_plaquette_stem=False,
            attn_mode="real_softmax", use_stuart_landau=False, use_meta_plasticity=False,
            use_z2_soliton=False, family=family, origin_rule="seed_real_softmax",
        ),
        # 8. Ultra-Compact Low-MAC Anchor
        ArchGenome(
            complex_dim=16, num_blocks=3, num_heads=4, ffn_mult=1.5,
            stem_ray_channels=2, use_perimeter_stem=True, use_plaquette_stem=False,
            attn_mode="hermitian_ctc", use_stuart_landau=True, use_meta_plasticity=False,
            use_z2_soliton=False, family=family, origin_rule="seed_ultra_compact",
        ),
    ]

    rng = random.Random(seed)
    results: list[ValidationResult] = []
    seen_fps: set[str] = set()

    for tmpl in templates:
        if len(results) >= pop_size:
            break
        vres = validator.validate_and_repair(tmpl)
        if vres.valid and vres.genome.fingerprint() not in seen_fps:
            seen_fps.add(vres.genome.fingerprint())
            results.append(vres)

    attempts = 0
    while len(results) < pop_size and attempts < pop_size * 15:
        attempts += 1
        cand = ArchGenome(
            complex_dim=rng.choice((16, 20, 24, 28, 32, 36, 40, 48)),
            num_blocks=rng.choice((2, 3, 4, 5, 6)),
            num_heads=rng.choice((2, 4, 8)),
            ffn_mult=rng.choice((1.0, 1.5, 2.0, 2.5)),
            stem_ray_channels=rng.choice((0, 2, 4, 6)),
            use_perimeter_stem=rng.choice((True, False)),
            use_plaquette_stem=rng.choice((True, False)),
            attn_mode=rng.choice(VALID_ATTN_MODES),
            use_stuart_landau=rng.choice((True, False)),
            use_meta_plasticity=rng.choice((True, False)),
            use_z2_soliton=rng.choice((True, False)),
            use_keldysh_ladder=True,
            stage_aux_weight=rng.choice((0.35, 0.60, 0.85)),
            lr_mult=rng.choice((0.8, 1.0, 1.25)),
            family=family,
            origin_rule="seed_random_grammar",
        )
        vres = validator.validate_and_repair(cand)
        if vres.valid and vres.genome.fingerprint() not in seen_fps:
            seen_fps.add(vres.genome.fingerprint())
            results.append(vres)

    return results


def evaluate_genome_proxy(
    genome: ArchGenome,
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    device: torch.device,
    proxy_epochs: int = 3,
    batch_size: int = 128,
    base_lr: float = 2e-3,
    weight_decay: float = 1e-4,
    max_macs: int = 10_750_000,
    ref_throughput: float = 8_000.0,
    use_amp: bool = True,
    augment_d4: bool = True,
    seed: int = 42,
    generation: int = 0,
    repair_log: Optional[list[str]] = None,
    throughput_iters: int = 10,
) -> ArchiveEntry:
    """Fast proxy evaluation: trains for `proxy_epochs` with BF16/FP16 AMP on disjoint game split,
    measures exact MACs + real GPU/CPU throughput at bs=128 & 512, and returns `ArchiveEntry`.
    """
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = genome.build_model(genome.family).to(device)
    prof = profile_model(model)
    total_macs = int(prof.total_macs)
    if hasattr(model, "exact_mac_breakdown") and callable(model.exact_mac_breakdown):
        total_macs = max(total_macs, int(model.exact_mac_breakdown()["total_macs"]))
    elif hasattr(model, "exact_total_macs") and callable(model.exact_total_macs):
        total_macs = max(total_macs, int(model.exact_total_macs()))

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_grad_scaler = amp_enabled and (amp_dtype == torch.float16)

    train_col = OthelloBatchCollator(augment_d4=augment_d4, seed=seed)
    val_col = OthelloBatchCollator(augment_d4=False, seed=seed + 1000)
    dl_gen = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=True,
        num_workers=0,
        collate_fn=train_col,
        generator=dl_gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=0,
        collate_fn=val_col,
        pin_memory=(device.type == "cuda"),
    )

    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=float(genome.stage_aux_weight)))
    peak_lr = float(base_lr) * float(genome.lr_mult)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(proxy_epochs)), eta_min=peak_lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_val_mae = float("inf")
    best_pol = 0.0
    best_wdl = 0.0
    best_hard25_mae = float("inf")
    best_hard25_lift = 0.0
    best_mono = True

    for _ep in range(max(1, int(proxy_epochs))):
        model.train()
        for batch in train_loader:
            x_sp = batch["spatial"].to(device, non_blocking=True)
            x_gl = batch["global"].to(device, non_blocking=True)
            disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
            pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
            legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x_sp, x_gl)
                loss, _ = criterion(out, disc_t, pol_t, legal_m)

            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        scheduler.step()

        # Full validation pass
        model.eval()
        ys, p_fin, p_lam, hards = [], [], [], []
        stage_chunks: list[list[torch.Tensor]] = []
        wdl_ok = 0
        pol_ok = 0
        pol_n = 0
        tot_n = 0

        with torch.no_grad():
            for batch in val_loader:
                x_sp = batch["spatial"].to(device, non_blocking=True)
                x_gl = batch["global"].to(device, non_blocking=True)
                disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
                pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
                legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(x_sp, x_gl)

                bs = int(disc_t.shape[0])
                tot_n += bs
                ys.append(disc_t.detach().cpu().float())
                p_fin.append(out.disc_diff.detach().cpu().float())
                p_lam.append(out.laminar_disc_diff.detach().cpu().float())
                hards.append(batch["hardness"].detach().cpu().float().view(-1))

                if not stage_chunks:
                    stage_chunks = [[] for _ in range(len(out.stage_disc_diffs))]
                for s_idx, sd in enumerate(out.stage_disc_diffs):
                    stage_chunks[s_idx].append(sd.clamp(-64.0, 64.0).detach().cpu().float())

                wdl_ok += int((out.wdl_logits.argmax(dim=-1) == disc_diff_to_wdl_target(disc_t)).sum().item())
                valid_m = pol_t >= 0
                if valid_m.any():
                    lg = out.policy_logits[valid_m].float()
                    tm = pol_t[valid_m]
                    lm = legal_m[valid_m].clone()
                    lm.scatter_(1, tm.unsqueeze(1), True)
                    lg = lg.masked_fill(~lm, -1e9)
                    pol_ok += int((lg.argmax(dim=-1) == tm).sum().item())
                    pol_n += int(valid_m.sum().item())

        y_all = torch.cat(ys)
        fin_all = torch.cat(p_fin)
        lam_all = torch.cat(p_lam)
        hard_all = torch.cat(hards)

        err_fin = (fin_all - y_all).abs()
        err_lam = (lam_all - y_all).abs()
        val_mae = float(err_fin.mean().item())
        pol_acc = float(pol_ok / pol_n) if pol_n > 0 else 0.0
        wdl_acc = float(wdl_ok / max(1, tot_n))

        k25 = max(1, int(math.ceil(0.25 * int(y_all.numel()))))
        _, top_idx = torch.topk(hard_all, k=k25, largest=True, sorted=False)
        h_lam = float(err_lam[top_idx].mean().item())
        h_fin = float(err_fin[top_idx].mean().item())
        h_lift = h_lam - h_fin

        s_maes = [float((torch.cat(ch) - y_all).abs().mean().item()) for ch in stage_chunks]
        mono = all(s_maes[i] <= s_maes[i - 1] + 0.05 for i in range(1, max(1, len(s_maes) - 1)))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_pol = pol_acc
            best_wdl = wdl_acc
            best_hard25_mae = h_fin
            best_hard25_lift = h_lift
            best_mono = mono

    # Real GPU/CPU batched throughput benchmark at bs=128 and bs=512
    tp = benchmark_throughput(
        model, batch_sizes=(128, 512), warmup=3, iters=throughput_iters, amp=amp_enabled
    )
    bps_128 = float(tp[128]["boards_per_sec"])
    bps_512 = float(tp[512]["boards_per_sec"])
    bps = bps_128

    eff = compute_efficiency_score(
        val_mae=best_val_mae,
        policy_top1=best_pol,
        total_macs=total_macs,
        boards_per_sec=bps,
        max_macs=max_macs,
        ref_throughput=ref_throughput,
    )

    return ArchiveEntry(
        genome=copy.deepcopy(genome),
        val_mae=best_val_mae,
        policy_top1=best_pol,
        wdl_acc=best_wdl,
        hard25_mae=best_hard25_mae,
        hard25_z2_lift=best_hard25_lift,
        total_macs=total_macs,
        params=int(prof.params),
        boards_per_sec=bps,
        boards_per_sec_128=bps_128,
        boards_per_sec_512=bps_512,
        efficiency_score=eff,
        keldysh_monotonic=best_mono,
        generation=int(generation),
        eval_seconds=time.perf_counter() - t0,
        repair_log=list(repair_log or []),
    )


# ---------------------------------------------------------------------------
# 6. Main Evolutionary Engine (`EvolutionaryArchSearch`)
# ---------------------------------------------------------------------------

@dataclass
class EvolutionConfig:
    family: str = "hopfv5"
    generations: int = 5
    pop_size: int = 8
    proxy_epochs: int = 3
    max_macs: int = 10_750_000
    target_boards_per_sec: float = 8_000.0
    hard_ratio_threshold: float = 1.35
    throughput_edges: tuple[float, float, float] = (3_000.0, 8_000.0, 18_000.0)
    mac_ratio_edges: tuple[float, float, float] = (0.45, 0.70, 0.90)
    batch_size: int = 128
    base_lr: float = 2e-3
    weight_decay: float = 1e-4
    use_amp: bool = True
    augment_d4: bool = True
    verify_pareto_d4: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvolutionaryArchSearch:
    """Rule-Based MAP-Elites + NSGA-II Multi-Objective Architecture Evolution Engine."""

    def __init__(
        self,
        cfg: EvolutionConfig,
        evaluator_fn: Optional[Callable[[ArchGenome, int, list[str]], ArchiveEntry]] = None,
        train_ds: Optional[OthelloPositionDataset] = None,
        val_ds: Optional[OthelloPositionDataset] = None,
        device: Optional[torch.device] = None,
        exact_mac_check: bool = True,
    ) -> None:
        if evaluator_fn is None and (train_ds is None or val_ds is None):
            raise ValueError("Provide either a custom `evaluator_fn` or both `train_ds` and `val_ds`.")

        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_ds = train_ds
        self.val_ds = val_ds
        self._custom_evaluator = evaluator_fn

        self.validator = RuleBasedValidator(
            max_macs=cfg.max_macs,
            family=cfg.family,
            exact_mac_check=exact_mac_check,
        )
        self.mutator = DiagnosticMutator(
            validator=self.validator,
            target_boards_per_sec=cfg.target_boards_per_sec,
            hard_ratio_threshold=cfg.hard_ratio_threshold,
            seed=cfg.seed,
        )
        self.archive = MAPElitesArchive(
            max_macs=cfg.max_macs,
            throughput_edges=cfg.throughput_edges,
            mac_ratio_edges=cfg.mac_ratio_edges,
        )

        self._cache: dict[str, ArchiveEntry] = {}
        self.cache_hits: int = 0
        self.total_evaluations: int = 0
        self.rule_fire_counts: dict[str, int] = {}
        self.generation_logs: list[dict[str, Any]] = []
        self.rng = random.Random(cfg.seed)

    def _evaluate_candidate(self, vres: ValidationResult, generation: int) -> ArchiveEntry:
        fp = vres.genome.fingerprint()
        if fp in self._cache:
            self.cache_hits += 1
            return self._cache[fp]

        self.total_evaluations += 1
        if self._custom_evaluator is not None:
            entry = self._custom_evaluator(vres.genome, generation, vres.repair_log)
            # Ensure efficiency_score is populated consistently if custom evaluator left it 0.0
            if entry.efficiency_score == 0.0:
                entry.efficiency_score = compute_efficiency_score(
                    val_mae=entry.val_mae,
                    policy_top1=entry.policy_top1,
                    total_macs=entry.total_macs,
                    boards_per_sec=entry.boards_per_sec,
                    max_macs=self.cfg.max_macs,
                    ref_throughput=self.cfg.target_boards_per_sec,
                )
        else:
            assert self.train_ds is not None and self.val_ds is not None
            entry = evaluate_genome_proxy(
                genome=vres.genome,
                train_ds=self.train_ds,
                val_ds=self.val_ds,
                device=self.device,
                proxy_epochs=self.cfg.proxy_epochs,
                batch_size=self.cfg.batch_size,
                base_lr=self.cfg.base_lr,
                weight_decay=self.cfg.weight_decay,
                max_macs=self.cfg.max_macs,
                ref_throughput=self.cfg.target_boards_per_sec,
                use_amp=self.cfg.use_amp,
                augment_d4=self.cfg.augment_d4,
                seed=self.cfg.seed,
                generation=generation,
                repair_log=vres.repair_log,
            )

        self._cache[fp] = entry
        self.archive.try_insert(entry)
        return entry

    def _propose_next_generation(self) -> list[ValidationResult]:
        """Generate `pop_size` new valid candidates via NSGA-II parent selection + Rule R4 mutation."""
        pool = self.archive.elites() or self.archive.all_entries
        parents = nsga2_select(pool, k=min(len(pool), max(2, self.cfg.pop_size)))
        pareto_front = self.archive.pareto_front()
        stats = self.archive.median_stats()

        offspring: list[ValidationResult] = []
        planned_fps: set[str] = set()
        attempts = 0
        max_attempts = max(self.cfg.pop_size * 12, 32)

        while len(offspring) < self.cfg.pop_size and attempts < max_attempts:
            attempts += 1
            parent = parents[(attempts - 1) % len(parents)] if attempts <= len(parents) else self.rng.choice(parents)
            # First pass uses diagnosed Rule R4; if duplicate fingerprint, explore capacity-shift crossover
            force_rule = None if attempts <= self.cfg.pop_size else "R4_capacity_shift_crossover"
            vres, fired_rule = self.mutator.mutate(
                parent=parent,
                archive_stats=stats,
                pareto_pool=pareto_front,
                force_rule=force_rule,
            )
            if not vres.valid:
                continue
            fp = vres.genome.fingerprint()
            if fp in planned_fps:
                continue
            # Prefer genuinely novel unseen genomes before allowing cache re-hits
            if fp in self._cache and attempts < max_attempts - self.cfg.pop_size:
                continue
            planned_fps.add(fp)
            self.rule_fire_counts[fired_rule] = self.rule_fire_counts.get(fired_rule, 0) + 1
            offspring.append(vres)

        return offspring

    def run(self, verbose: bool = True) -> dict[str, Any]:
        """Execute full multi-generation rule-based MAP-Elites + NSGA-II search."""
        t_start = time.perf_counter()

        # Generation 0: Diverse grammar-repaired seed population
        candidates = build_seed_population(
            pop_size=self.cfg.pop_size,
            validator=self.validator,
            family=self.cfg.family,
            seed=self.cfg.seed,
        )

        for gen in range(max(1, int(self.cfg.generations))):
            if gen > 0:
                candidates = self._propose_next_generation()

            gen_entries: list[ArchiveEntry] = []
            for vres in candidates:
                entry = self._evaluate_candidate(vres, generation=gen)
                gen_entries.append(entry)

            front = self.archive.pareto_front()
            best = self.archive.best_overall()

            gen_summary = {
                "generation": gen,
                "evaluated_in_gen": len(gen_entries),
                "unique_evaluated_total": self.total_evaluations,
                "cache_hits": self.cache_hits,
                "pareto_size": len(front),
                "archive_coverage": f"{len(self.archive.cells)}/{self.archive.num_throughput_bins * self.archive.num_mac_bins}",
                "best_val_mae": round(best.val_mae, 5) if best else None,
                "best_policy_top1": round(best.policy_top1, 5) if best else None,
                "best_efficiency_score": round(best.efficiency_score, 5) if best else None,
                "candidates": [e.to_dict() for e in gen_entries],
            }
            self.generation_logs.append(gen_summary)

            if verbose:
                print(f"\n{'=' * 112}")
                print(
                    f"GENERATION {gen}/{self.cfg.generations - 1} | "
                    f"unique_evals={self.total_evaluations} | cache_hits={self.cache_hits} | "
                    f"pareto_F0={len(front)} | map_elites={gen_summary['archive_coverage']}"
                )
                print(f"{'-' * 112}")
                for e in gen_entries:
                    print(
                        f"  [{e.fingerprint[:8]}] {e.genome.origin_rule:<27} | "
                        f"MAE={e.val_mae:.4f} | pol@1={e.policy_top1*100:5.1f}% | "
                        f"H25={e.hard25_mae:.3f} | MAC={e.total_macs/1e6:5.2f}M | "
                        f"bps={e.boards_per_sec:8.0f} | eff={e.efficiency_score:+.3f}"
                    )
                print("\nMAP-Elites Archive (Throughput Tier x MAC Efficiency):")
                print(self.archive.format_grid())
                print("\nNSGA-II Pareto Frontier (F0):")
                for pf in sorted(front, key=lambda x: x.val_mae):
                    print(
                        f"  * [{pf.fingerprint[:8]}] MAE={pf.val_mae:.4f} | "
                        f"pol@1={pf.policy_top1*100:5.1f}% | MAC={pf.total_macs/1e6:5.2f}M | "
                        f"bps={pf.boards_per_sec:8.0f} | D_c={pf.genome.complex_dim} L={pf.genome.num_blocks} "
                        f"ray={pf.genome.stem_ray_channels} attn={pf.genome.attn_mode}"
                    )

        # Rule R3: Empirical exact-D4 equivariance verification on Pareto winners
        pareto_winners = self.archive.pareto_front()
        can_build = (self.cfg.family == "hopfv3") or (self.cfg.family == "hopfv5" and _hopfv5_available())
        if self.cfg.verify_pareto_d4 and can_build:
            for pf in pareto_winners:
                try:
                    m = pf.genome.build_model(self.cfg.family)
                    d4_res = verify_d4_equivariance(m, tol=1e-4, perturb_zero_init=True, seed=self.cfg.seed)
                    pf.d4_verified = d4_res["passed"]
                    pf.d4_max_val_err = d4_res["max_val_err"]
                    pf.d4_max_pol_err = d4_res["max_pol_err"]
                except Exception:
                    pf.d4_verified = False

        best_entry = self.archive.best_overall()
        return {
            "config": self.cfg.to_dict(),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "total_unique_evaluations": self.total_evaluations,
            "cache_hits": self.cache_hits,
            "rule_fire_counts": dict(self.rule_fire_counts),
            "best": best_entry.to_dict() if best_entry else None,
            "pareto_frontier": [e.to_dict() for e in sorted(pareto_winners, key=lambda x: x.val_mae)],
            "map_elites": self.archive.to_dict(),
            "generations": self.generation_logs,
        }


# ---------------------------------------------------------------------------
# 7. Bonus: Evolutionary Search-Parameter Optimizer (`SearchGenome`, `evolve_search_params`)
# ---------------------------------------------------------------------------

@dataclass
class SearchGenome:
    """Evolving PUCT-MCTS & Keldysh-MPC search hyperparameter genome."""

    c_puct: float = 1.5
    score_weight: float = 0.35
    fpu_reduction: float = 0.25
    soliton_fpu_scale: float = 0.50
    mpc_stage: int = 1
    mpc_margin: float = 6.0

    def clamp(self, max_mpc_stage: int = 3) -> SearchGenome:
        """Apply physical bounds & symbolic search hygiene rules."""
        self.c_puct = round(max(0.4, min(4.0, float(self.c_puct))), 4)
        self.score_weight = round(max(0.05, min(1.0, float(self.score_weight))), 4)
        self.fpu_reduction = round(max(0.0, min(0.8, float(self.fpu_reduction))), 4)
        self.soliton_fpu_scale = round(max(0.0, min(1.5, float(self.soliton_fpu_scale))), 4)
        self.mpc_stage = max(0, min(int(max_mpc_stage), int(round(self.mpc_stage))))
        self.mpc_margin = round(max(1.0, min(16.0, float(self.mpc_margin))), 4)
        # Symbolic search rule: shallow stage-0 screening requires conservative margin >= 3.0 discs
        if self.mpc_stage == 0 and self.mpc_margin < 3.0:
            self.mpc_margin = 3.0
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def to_mcts_config(
        self,
        num_simulations: int = 64,
        batch_leaves: int = 16,
        exact_endgame_empties: int = 10,
        use_keldysh_mpc: bool = True,
        use_amp: bool = True,
    ) -> MCTSConfig:
        return MCTSConfig(
            num_simulations=int(num_simulations),
            batch_leaves=int(batch_leaves),
            c_puct=float(self.c_puct),
            fpu_reduction=float(self.fpu_reduction),
            score_weight=float(self.score_weight),
            exact_endgame_empties=int(exact_endgame_empties),
            use_keldysh_mpc=bool(use_keldysh_mpc),
            mpc_stage=int(self.mpc_stage),
            mpc_margin=float(self.mpc_margin),
            soliton_fpu_scale=float(self.soliton_fpu_scale),
            use_amp=bool(use_amp),
        )


@dataclass
class SearchEvolutionReport:
    """Result summary from `evolve_search_params`."""

    best_genome: SearchGenome
    best_fitness: float
    best_elo: float
    generations: int
    total_evaluations: int
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_genome": self.best_genome.to_dict(),
            "best_fitness": round(float(self.best_fitness), 5),
            "best_elo": round(float(self.best_elo), 2),
            "generations": int(self.generations),
            "total_evaluations": int(self.total_evaluations),
            "history": self.history,
        }


def evolve_search_params(
    model: Optional[nn.Module] = None,
    opponent: Optional[OthelloPlayer] = None,
    openings: Optional[Sequence[XOTOpening]] = None,
    num_openings: int = 4,
    num_simulations: int = 32,
    batch_leaves: int = 8,
    exact_endgame_empties: int = 8,
    use_keldysh_mpc: bool = True,
    generations: int = 4,
    pop_size: int = 6,
    max_mpc_stage: int = 2,
    initial_genome: Optional[SearchGenome] = None,
    device: Optional[str | torch.device] = None,
    seed: int = 42,
    match_eval_fn: Optional[Callable[[SearchGenome], dict[str, float]]] = None,
) -> SearchEvolutionReport:
    """CMA-like diagonal evolutionary optimizer over `SearchGenome` evaluated via paired XOT matches.

    Adapts the continuous search mean `mu` and step-size vector `sigma` via rank-weighted
    elite recombination over `(c_puct, score_weight, fpu_reduction, soliton_fpu_scale,
    mpc_stage, mpc_margin)`.
    """
    if match_eval_fn is None and (model is None or opponent is None):
        raise ValueError("Provide either `match_eval_fn` or both `model` and `opponent`.")

    rng = np.random.default_rng(seed)
    init = copy.deepcopy(initial_genome or SearchGenome()).clamp(max_mpc_stage=max_mpc_stage)

    if match_eval_fn is None:
        assert model is not None and opponent is not None
        if openings is None:
            opening_list = generate_balanced_xot_openings(
                num_openings=num_openings, ply=8, seed=seed, eval_depth=0
            )
        else:
            opening_list = list(openings)

        def _default_match_eval(sg: SearchGenome) -> dict[str, float]:
            mcfg = sg.to_mcts_config(
                num_simulations=num_simulations,
                batch_leaves=batch_leaves,
                exact_endgame_empties=exact_endgame_empties,
                use_keldysh_mpc=use_keldysh_mpc,
            )
            player = BatchedPUCTPlayer(
                model=model,
                config=mcfg,
                name=f"PUCT-{sg.fingerprint()[:6]}",
                device=device,
                seed=seed,
            )
            res = play_paired_xot_match(player, opponent, openings=opening_list, verbose=False)
            # Combine score rate + normalized disc margin so ties break smoothly on small mini-matches
            fitness = float(res.score_rate_a) + 0.01 * math.tanh(float(res.avg_disc_diff_a) / 16.0)
            return {
                "fitness": fitness,
                "score_rate": float(res.score_rate_a),
                "elo": float(res.elo_diff_a),
                "avg_disc_diff": float(res.avg_disc_diff_a),
            }

        eval_fn = _default_match_eval
    else:
        eval_fn = match_eval_fn

    def _to_vec(sg: SearchGenome) -> np.ndarray:
        return np.array(
            [sg.c_puct, sg.score_weight, sg.fpu_reduction, sg.soliton_fpu_scale, float(sg.mpc_stage), sg.mpc_margin],
            dtype=np.float64,
        )

    def _from_vec(vec: np.ndarray) -> SearchGenome:
        return SearchGenome(
            c_puct=float(vec[0]),
            score_weight=float(vec[1]),
            fpu_reduction=float(vec[2]),
            soliton_fpu_scale=float(vec[3]),
            mpc_stage=int(round(float(vec[4]))),
            mpc_margin=float(vec[5]),
        ).clamp(max_mpc_stage=max_mpc_stage)

    mu = _to_vec(init)
    sigma = np.array([0.45, 0.15, 0.12, 0.25, 0.65, 2.0], dtype=np.float64)
    sigma_min = np.array([0.05, 0.02, 0.02, 0.04, 0.15, 0.3], dtype=np.float64)
    sigma_max = np.array([1.20, 0.40, 0.30, 0.60, 1.50, 5.0], dtype=np.float64)

    cache: dict[str, dict[str, float]] = {}
    best_genome = init
    best_fitness = -float("inf")
    best_elo = -float("inf")
    total_evals = 0
    history: list[dict[str, Any]] = []

    k_elites = max(1, pop_size // 2)
    raw_w = np.array([math.log(k_elites + 0.5) - math.log(i + 1.0) for i in range(k_elites)], dtype=np.float64)
    weights = raw_w / raw_w.sum()

    for gen in range(max(1, int(generations))):
        candidates: list[SearchGenome] = [_from_vec(mu)]
        for _ in range(max(0, pop_size - 1)):
            cand_vec = mu + sigma * rng.standard_normal(size=mu.shape)
            candidates.append(_from_vec(cand_vec))

        scored: list[tuple[float, float, SearchGenome, np.ndarray]] = []
        for sg in candidates:
            fp = sg.fingerprint()
            if fp not in cache:
                cache[fp] = eval_fn(sg)
                total_evals += 1
            res = cache[fp]
            fit = float(res["fitness"])
            elo = float(res.get("elo", 0.0))
            scored.append((fit, elo, sg, _to_vec(sg)))
            if fit > best_fitness:
                best_fitness = fit
                best_elo = elo
                best_genome = copy.deepcopy(sg)

        scored.sort(key=lambda item: item[0], reverse=True)
        elite_vecs = np.stack([item[3] for item in scored[:k_elites]], axis=0)
        new_mu = np.sum(weights[:, None] * elite_vecs, axis=0)

        # Diagonal CMA-like covariance/step-size update toward elite spread + gentle cooling
        diff = elite_vecs - mu[None, :]
        emp_std = np.sqrt(np.sum(weights[:, None] * (diff * diff), axis=0) + 1e-8)
        sigma = np.clip(0.65 * sigma + 0.35 * emp_std, sigma_min, sigma_max) * 0.92
        mu = new_mu

        history.append(
            {
                "generation": gen,
                "best_gen_fitness": round(float(scored[0][0]), 5),
                "best_gen_elo": round(float(scored[0][1]), 2),
                "best_overall_fitness": round(float(best_fitness), 5),
                "best_overall_elo": round(float(best_elo), 2),
                "mu_genome": _from_vec(mu).to_dict(),
            }
        )

    return SearchEvolutionReport(
        best_genome=best_genome,
        best_fitness=best_fitness,
        best_elo=best_elo,
        generations=int(generations),
        total_evaluations=total_evals,
        history=history,
    )
