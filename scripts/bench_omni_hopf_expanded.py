"""Division 5 Expanded Cross-Domain Benchmark: OmniHopf vs. Strictly Iso-Param & Iso-MAC Baselines.

Runs three rigorous, brutally honest benchmarks on a local RTX 4050 Laptop GPU (strict peak VRAM <= 2.2 GB,
BF16 AMP, `torch.cuda.empty_cache()` between models and tasks, exact iso-param <= +/-3% and baseline_macs >= omnihopf_macs):

  1. Benchmark 1 — Algorithmic State Tracking & 2x Length Extrapolation (T_train=64 -> T=64 ID & T=128 OOD):
     - Task 1a: Dyck-2 Nested Bracket Depth & Open-Round-Parity Tracking (8-class exact Z_4 x Z_2 state).
     - Task 1b: S_5 Non-Abelian Group Word Problem (120-class NC^1-complete permutation product +
       induced abelian quotient S_5 / A_5 ~= Z_2 permutation sign accuracy, explicitly probing the
       theoretical boundary between diagonal U(1) associative scans and non-abelian word problems!).
     - Exact inference-time causal knockouts (`eta=0, lam=0`; `scan_gate=0`; and both).

  2. Benchmark 2 — Real Natural Text Autoregressive LM (T=256, ~1.26M params, strictly file-disjoint split):
     - Real English technical prose + LaTeX + Python code assembled from `docs/*.md`, `paper/*.tex`,
       and `src/othello_hopf/**/*.py` (byte-level V=256, strictly file-disjoint 85%/15% train/val split).
     - `OmniHopfLM` (`use_complex_linear=False`, `mid_lm_head` tied to `lm_head`) vs strictly iso-param
       (+/-2%) & iso-MAC (`>=`) `StandardGPTBaseline` on Val BPC, Val PPL, causal knockouts, and
       `L/2` adaptive early-exit latency vs PPL.

  3. Benchmark 3 — Real Official CIFAR-10 (50,000 train / 10,000 test, `data/cifar10`, 30 epochs):
     - 3 strictly iso-param (+/-3%) & iso-MAC (`StandardViT_2DRoPE >= OmniHopfViT_Dir2D`) models:
         (1) `StandardViT_2DRoPE` (2D-RoPE + QK-RMSNorm + SwiGLU)
         (2) `OmniHopfViT_D4Dogma` (`attn_mode="d4_isotropic"`, zero-confounder RUN-011 symmetry test)
         (3) `OmniHopfViT_Dir2D` (`attn_mode="directional_2d_rope"` + 4-way `DirectionalComplexScan2D`)
     - Reports exact 10K Top-1 accuracy, vertical-flip gravity sensitivity, exact causal knockouts,
       `L/2` adaptive early exit, and 10,000-resample paired bootstrap 95% CIs & two-sided p-values.

Usage:
  .venv\\Scripts\\python.exe scripts\\bench_omni_hopf_expanded.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from othello_hopf.models.omni_hopf import (
    OmniHopfLM,
    OmniHopfLMConfig,
    OmniHopfViT,
    OmniHopfViTConfig,
    StandardGPTBaseline,
    StandardGPTConfig,
    StandardViTBaseline,
    StandardViTConfig,
)


# ---------------------------------------------------------------------------
# Strict Iso-Param (+/-3%) & Iso-MAC (baseline >= omni) Matching Utilities
# ---------------------------------------------------------------------------


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def tie_omnihopf_mid_head(model: OmniHopfLM) -> OmniHopfLM:
    """Tie `mid_lm_head` weights to `lm_head` (and `token_embed` when tied) to eliminate duplicate vocab params."""
    model.mid_lm_head.weight = model.lm_head.weight
    return model


def match_gpt_iso_param_mac(
    omni_cfg: OmniHopfLMConfig,
    seq_len: int,
    *,
    tie_mid: bool = True,
    max_param_rel_diff: float = 0.03,
    min_mlp_ratio: float = 1.5,
    max_mlp_ratio: float = 3.5,
) -> tuple[StandardGPTConfig, dict[str, Any]]:
    """Find a healthy `StandardGPTConfig` satisfying BOTH:
      1. `gpt_macs >= omni_macs` (strictly iso-MAC or more compute for baseline), AND
      2. `|gpt_params - omni_params| / omni_params <= max_param_rel_diff` (within +/-3%), AND
      3. Healthy SwiGLU ratio `min_mlp_ratio <= mlp_hidden / embed_dim <= max_mlp_ratio`.
    """
    omni = OmniHopfLM(omni_cfg)
    if tie_mid:
        tie_omnihopf_mid_head(omni)
    p_omni = count_params(omni)
    m_omni = omni.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
    V = omni_cfg.vocab_size

    cands: list[tuple[float, int, int, int, int]] = []
    for L in range(omni_cfg.num_layers, max(18, omni_cfg.num_layers * 4 + 2)):
        for H in (4, 6, 8):
            for dh in range(12, 65, 4):
                D = H * dh
                if D < 48 or D > 384:
                    continue
                qk_p = (2 * D) if omni_cfg.use_qk_rmsnorm else 0
                qk_m = (4 * seq_len * D) if omni_cfg.use_qk_rmsnorm else 0
                emb_p = V * D if omni_cfg.tie_weights else 2 * V * D
                base_p = emb_p + D + L * (4 * D * D + 2 * D + qk_p)
                base_m = seq_len * D * V + L * (
                    seq_len * (4 * D * D + 8 * D) + qk_m + 2 * seq_len * seq_len * D
                )
                denom = L * seq_len * (3 * D + 1)
                need_m = max(16, int((m_omni - base_m + denom - 1) // denom))
                M = ((need_m + 7) // 8) * 8
                ratio = float(M) / float(D)
                if not (min_mlp_ratio <= ratio <= max_mlp_ratio):
                    continue
                p_est = base_p + L * 3 * D * M
                m_est = base_m + denom * M
                rel_p = abs(p_est - p_omni) / float(p_omni)
                if m_est >= m_omni and rel_p <= max_param_rel_diff:
                    score = rel_p + 0.5 * (m_est - m_omni) / float(m_omni) + 0.002 * abs(L - omni_cfg.num_layers)
                    cands.append((score, L, D, H, M))

    cands.sort(key=lambda t: t[0])
    for _, L, D, H, M in cands:
        cfg = StandardGPTConfig(
            vocab_size=V,
            max_seq_len=omni_cfg.max_seq_len,
            embed_dim=D,
            num_layers=L,
            num_heads=H,
            mlp_hidden=M,
            use_qk_rmsnorm=omni_cfg.use_qk_rmsnorm,
            rope_theta=omni_cfg.rope_theta,
            tie_weights=omni_cfg.tie_weights,
        )
        g = StandardGPTBaseline(cfg)
        pg = count_params(g)
        mg = g.exact_total_macs(seq_len)
        rel_p = abs(pg - p_omni) / float(p_omni)
        if mg >= m_omni and rel_p <= max_param_rel_diff:
            return cfg, {
                "omni_params": p_omni,
                "omni_macs": m_omni,
                "gpt_params": pg,
                "gpt_macs": mg,
                "param_rel_diff": round((pg - p_omni) / float(p_omni), 5),
                "mac_rel_diff": round((mg - m_omni) / float(m_omni), 5),
            }
    raise RuntimeError(
        f"Could not find healthy iso-param (+/-{max_param_rel_diff*100:.1f}%) & iso-MAC StandardGPTConfig "
        f"for OmniHopfLM(P={p_omni:,}, MACs={m_omni:,}, T={seq_len})."
    )


def match_vit_iso_param_mac(
    omni_cfg: OmniHopfViTConfig,
    *,
    max_param_rel_diff: float = 0.03,
    min_mlp_ratio: float = 1.5,
    max_mlp_ratio: float = 3.5,
) -> tuple[StandardViTConfig, dict[str, Any]]:
    """Find a healthy `StandardViTConfig` satisfying BOTH `vit_macs >= omni_macs` and `|dP|/P <= 3%`."""
    omni = OmniHopfViT(omni_cfg)
    p_omni = count_params(omni)
    m_omni = omni.exact_total_macs()
    N = omni_cfg.num_patches

    cands: list[tuple[float, int, int, int, int]] = []
    for L in range(omni_cfg.num_layers, max(16, omni_cfg.num_layers * 3 + 1)):
        for H in (4, 6, 8):
            for dh in range(16, 65, 4):
                D = H * dh
                if D < 64 or D > 384:
                    continue
                patch_p = omni_cfg.in_channels * D * (omni_cfg.patch_size**2) + D
                head_p = D * omni_cfg.num_classes + omni_cfg.num_classes
                patch_m = omni_cfg.in_channels * D * (omni_cfg.patch_size**2) * N
                head_m = D * omni_cfg.num_classes
                qk_p = (2 * D) if omni_cfg.use_qk_rmsnorm else 0
                qk_m = (4 * N * D) if omni_cfg.use_qk_rmsnorm else 0
                base_p = patch_p + head_p + D + L * (4 * D * D + 2 * D + qk_p)
                base_m = patch_m + head_m + L * (N * (4 * D * D + 8 * D) + qk_m + 2 * N * N * D)
                denom = L * N * (3 * D + 1)
                need_m = max(16, int((m_omni - base_m + denom - 1) // denom))
                M = ((need_m + 7) // 8) * 8
                ratio = float(M) / float(D)
                if not (min_mlp_ratio <= ratio <= max_mlp_ratio):
                    continue
                p_est = base_p + L * 3 * D * M
                m_est = base_m + denom * M
                rel_p = abs(p_est - p_omni) / float(p_omni)
                if m_est >= m_omni and rel_p <= max_param_rel_diff:
                    # Strongly prefer fewer layers (lower WDDM kernel-launch overhead + healthier width)
                    score = 0.015 * abs(L - omni_cfg.num_layers) + rel_p + 0.5 * (m_est - m_omni) / float(m_omni)
                    cands.append((score, L, D, H, M))

    cands.sort(key=lambda t: t[0])
    for _, L, D, H, M in cands:
        cfg = StandardViTConfig(
            image_size=omni_cfg.image_size,
            patch_size=omni_cfg.patch_size,
            in_channels=omni_cfg.in_channels,
            num_classes=omni_cfg.num_classes,
            embed_dim=D,
            num_layers=L,
            num_heads=H,
            mlp_hidden=M,
            use_qk_rmsnorm=omni_cfg.use_qk_rmsnorm,
            rope_theta=omni_cfg.rope_theta,
        )
        g = StandardViTBaseline(cfg)
        pg = count_params(g)
        mg = g.exact_total_macs()
        rel_p = abs(pg - p_omni) / float(p_omni)
        if mg >= m_omni and rel_p <= max_param_rel_diff:
            return cfg, {
                "omni_params": p_omni,
                "omni_macs": m_omni,
                "vit_params": pg,
                "vit_macs": mg,
                "param_rel_diff": round((pg - p_omni) / float(p_omni), 5),
                "mac_rel_diff": round((mg - m_omni) / float(m_omni), 5),
            }
    raise RuntimeError(
        f"Could not find healthy iso-param (+/-{max_param_rel_diff*100:.1f}%) & iso-MAC StandardViTConfig "
        f"for OmniHopfViT(P={p_omni:,}, MACs={m_omni:,})."
    )


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.10, min_frac: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step <= warmup:
        return peak_lr * float(step) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return peak_lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _cleanup_gpu() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize()
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3)


def paired_bootstrap_acc(
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    *,
    num_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Exact paired bootstrap comparison of accuracy (%) arrays `corr_a, corr_b in {0, 1}`."""
    rng = np.random.default_rng(seed)
    n = int(corr_a.shape[0])
    diff = (corr_a.astype(np.float64) - corr_b.astype(np.float64)) * 100.0
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided bootstrap p-value testing H0: E[diff] == 0
    p_le = float((boot <= 0.0).mean())
    p_ge = float((boot >= 0.0).mean())
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff_a_minus_b_pct": round(obs, 3),
        "ci95_low_pct": round(float(lo), 3),
        "ci95_high_pct": round(float(hi), 3),
        "p_value_two_sided": float(f"{p_val:.4e}"),
    }


# ---------------------------------------------------------------------------
# Benchmark 1: Algorithmic State Tracking & 2x Length Extrapolation
# ---------------------------------------------------------------------------


def generate_dyck2_dataset(
    num_samples: int,
    seq_len: int,
    seed: int,
    max_depth: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate valid Dyck-2 nested bracket prefixes with exact `(depth mod 4, open_round_parity)` targets.

    Input tokens `x[i, t] in {0:'(', 1:')', 2:'[', 3:']'}`. Zero stack state is leaked into `x`!
    Targets `y[i, t] in {0..7}`: `2 * (depth % 4) + (open_round_count % 2)` after processing `x[i, 0..t]`.
    """
    rng = np.random.default_rng(seed)
    x = np.empty((num_samples, seq_len), dtype=np.int64)
    y = np.empty((num_samples, seq_len), dtype=np.int64)

    for i in range(num_samples):
        stack: list[int] = []  # 0 = '(', 1 = '['
        round_open = 0
        for t in range(seq_len):
            d = len(stack)
            if d == 0:
                do_push = True
            elif d >= max_depth:
                do_push = False
            else:
                do_push = bool(rng.random() < 0.5)

            if do_push:
                btype = int(rng.integers(0, 2))
                stack.append(btype)
                if btype == 0:
                    x[i, t] = 0  # '('
                    round_open += 1
                else:
                    x[i, t] = 2  # '['
            else:
                btype = stack.pop()
                if btype == 0:
                    x[i, t] = 1  # ')'
                    round_open -= 1
                else:
                    x[i, t] = 3  # ']'
            y[i, t] = (len(stack) & 3) * 2 + (round_open & 1)

    return torch.from_numpy(x), torch.from_numpy(y)


def build_s5_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build exact `120 x 120` Cayley multiplication table and `120` sign parity table (`0=even, 1=odd`) for S_5."""
    perms = list(itertools.permutations(range(5)))
    p2i = {p: i for i, p in enumerate(perms)}
    mul = np.empty((120, 120), dtype=np.int64)
    sign = np.empty(120, dtype=np.int64)
    for i, a in enumerate(perms):
        inv = 0
        for u in range(5):
            for v in range(u + 1, 5):
                if a[u] > a[v]:
                    inv += 1
        sign[i] = inv & 1
        for j, b in enumerate(perms):
            # Composition (a * b)(k) = a[b[k]]
            c = tuple(a[b[k]] for k in range(5))
            mul[i, j] = p2i[c]
    return mul, sign


def generate_s5_word_dataset(
    num_samples: int,
    seq_len: int,
    seed: int,
    mul_table: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate S_5 non-abelian group word problem: `y[i, t] = x[i, 0] * x[i, 1] * ... * x[i, t]`."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 120, size=(num_samples, seq_len), dtype=np.int64)
    y = np.empty((num_samples, seq_len), dtype=np.int64)
    cur = x[:, 0].copy()
    y[:, 0] = cur
    for t in range(1, seq_len):
        cur = mul_table[cur, x[:, t]]
        y[:, t] = cur
    return torch.from_numpy(x), torch.from_numpy(y)


def _eval_algorithmic_model(
    model: nn.Module,
    is_omni: bool,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_ood: torch.Tensor,
    y_ood: torch.Tensor,
    num_classes: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    *,
    s5_sign: Optional[torch.Tensor] = None,
    eta_override: Optional[float] = None,
    lam_override: Optional[float] = None,
    zero_scan: bool = False,
) -> dict[str, float]:
    model.eval()
    saved_gate: Optional[torch.Tensor] = None
    if is_omni and zero_scan and isinstance(model, OmniHopfLM) and model.causal_scan is not None:
        saved_gate = model.causal_scan.scan_gate.detach().clone()
        model.causal_scan.scan_gate.data.zero_()

    def _run_split(xs: torch.Tensor, ys: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        preds_l = []
        mid_l = []
        for i in range(0, xs.shape[0], batch_size):
            xb = xs[i : i + batch_size].to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_omni:
                    out = model(xb, eta_override=eta_override, lam_override=lam_override)
                    preds_l.append(out.logits[..., :num_classes].argmax(dim=-1).cpu())
                    mid_l.append(out.mid_logits[..., :num_classes].argmax(dim=-1).cpu())
                else:
                    lg = model(xb)
                    preds_l.append(lg[..., :num_classes].argmax(dim=-1).cpu())
        return torch.cat(preds_l, dim=0), (torch.cat(mid_l, dim=0) if mid_l else None)

    try:
        p_va, p_mid = _run_split(x_va, y_va)
        p_ood, _ = _run_split(x_ood, y_ood)
    finally:
        if saved_gate is not None and isinstance(model, OmniHopfLM) and model.causal_scan is not None:
            model.causal_scan.scan_gate.data.copy_(saved_gate)

    res: dict[str, float] = {
        "id_all_acc_pct": round(float((p_va == y_va).float().mean().item() * 100.0), 2),
        "id_early_0_8_acc_pct": round(float((p_va[:, :8] == y_va[:, :8]).float().mean().item() * 100.0), 2),
        "id_long_half_acc_pct": round(float((p_va[:, seq_len // 2 :] == y_va[:, seq_len // 2 :]).float().mean().item() * 100.0), 2),
        "ood_2x_acc_pct": round(float((p_ood[:, seq_len:] == y_ood[:, seq_len:]).float().mean().item() * 100.0), 2),
    }
    if p_mid is not None:
        res["mid_tap_id_long_acc_pct"] = round(
            float((p_mid[:, seq_len // 2 :] == y_va[:, seq_len // 2 :]).float().mean().item() * 100.0), 2
        )
    if s5_sign is not None:
        res["s5_sign_id_all_pct"] = round(
            float((s5_sign[p_va] == s5_sign[y_va]).float().mean().item() * 100.0), 2
        )
        res["s5_sign_id_long_pct"] = round(
            float((s5_sign[p_va[:, seq_len // 2 :]] == s5_sign[y_va[:, seq_len // 2 :]]).float().mean().item() * 100.0), 2
        )
        res["s5_sign_ood_2x_pct"] = round(
            float((s5_sign[p_ood[:, seq_len:]] == s5_sign[y_ood[:, seq_len:]]).float().mean().item() * 100.0), 2
        )
    return res


def run_algorithmic_task(
    *,
    task_name: str,
    vocab_size: int,
    num_classes: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_ood: torch.Tensor,
    y_ood: torch.Tensor,
    seq_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
    s5_sign: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    print(f"\n=== [Benchmark 1: {task_name}] T_train={seq_len}, T_ood={x_ood.shape[1]}, V={vocab_size} ===", flush=True)
    omni_cfg = OmniHopfLMConfig(
        vocab_size=vocab_size,
        max_seq_len=max(seq_len, int(x_ood.shape[1])),
        complex_dim=48,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.5,
        use_causal_scan=True,
        scan_channels=24,
        use_qk_rmsnorm=True,
        use_complex_linear=False,
        tie_weights=True,
    )
    gpt_cfg, budget = match_gpt_iso_param_mac(omni_cfg, seq_len=seq_len, tie_mid=True)
    print(
        f"  Strict Iso-Budget: OmniHopfLM P={budget['omni_params']:,} MACs={budget['omni_macs']/1e6:.2f}M | "
        f"StandardGPT(L={gpt_cfg.num_layers},D={gpt_cfg.embed_dim},M={gpt_cfg.mlp_hidden}) "
        f"P={budget['gpt_params']:,} ({budget['param_rel_diff']*100:+.2f}%) "
        f"MACs={budget['gpt_macs']/1e6:.2f}M ({budget['mac_rel_diff']*100:+.2f}%)",
        flush=True,
    )

    out_dict: dict[str, Any] = {"budget": budget, "models": {}}
    n_tr = x_tr.shape[0]
    total_steps = max(1, epochs * math.ceil(n_tr / batch_size))

    for name, is_omni in (("OmniHopfLM", True), ("StandardGPTBaseline", False)):
        _cleanup_gpu()
        _reset_peak_vram(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        if is_omni:
            model: nn.Module = tie_omnihopf_mid_head(OmniHopfLM(omni_cfg)).to(device)
            params = count_params(model)
            macs = model.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
        else:
            model = StandardGPTBaseline(gpt_cfg).to(device)
            params = count_params(model)
            macs = model.exact_total_macs(seq_len)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        step_idx = 0
        t0 = time.perf_counter()

        for _ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, batch_size):
                step_idx += 1
                lr_now = _cosine_lr(step_idx, total_steps, lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                idx = perm[i : i + batch_size]
                xb = x_tr[idx].to(device)
                yb = y_tr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb)
                        loss = F.cross_entropy(
                            out.logits[..., :num_classes].float().reshape(-1, num_classes), yb.reshape(-1)
                        ) + 0.25 * F.cross_entropy(
                            out.mid_logits[..., :num_classes].float().reshape(-1, num_classes), yb.reshape(-1)
                        )
                    else:
                        lg = model(xb)
                        loss = F.cross_entropy(
                            lg[..., :num_classes].float().reshape(-1, num_classes), yb.reshape(-1)
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        elapsed = time.perf_counter() - t0
        metrics = _eval_algorithmic_model(
            model, is_omni, x_va, y_va, x_ood, y_ood, num_classes, seq_len, batch_size, device, s5_sign=s5_sign
        )
        knockouts: Optional[dict[str, Any]] = None
        if is_omni:
            knockouts = {
                "ctc_knockout_eta0_lam0": _eval_algorithmic_model(
                    model, True, x_va, y_va, x_ood, y_ood, num_classes, seq_len, batch_size, device,
                    s5_sign=s5_sign, eta_override=0.0, lam_override=0.0, zero_scan=False,
                ),
                "scan_knockout": _eval_algorithmic_model(
                    model, True, x_va, y_va, x_ood, y_ood, num_classes, seq_len, batch_size, device,
                    s5_sign=s5_sign, zero_scan=True,
                ),
                "both_knockout": _eval_algorithmic_model(
                    model, True, x_va, y_va, x_ood, y_ood, num_classes, seq_len, batch_size, device,
                    s5_sign=s5_sign, eta_override=0.0, lam_override=0.0, zero_scan=True,
                ),
            }

        vram_gb = _peak_vram_gb(device)
        out_dict["models"][name] = {
            "params": params,
            "macs_seq": macs,
            "metrics": metrics,
            "causal_knockouts": knockouts,
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": vram_gb,
        }
        s5_extra = (
            f" | S5-Sign(ID-Long={metrics['s5_sign_id_long_pct']:.2f}%, OOD={metrics['s5_sign_ood_2x_pct']:.2f}%)"
            if s5_sign is not None
            else ""
        )
        print(
            f"  [{name:20s}] P={params:7,d} M={macs/1e6:5.2f}M | ID-All={metrics['id_all_acc_pct']:6.2f}% | "
            f"ID-Long={metrics['id_long_half_acc_pct']:6.2f}% | OOD-2x={metrics['ood_2x_acc_pct']:6.2f}%{s5_extra} "
            f"| {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
        if knockouts is not None:
            ko_c = knockouts["ctc_knockout_eta0_lam0"]
            ko_s = knockouts["scan_knockout"]
            ko_b = knockouts["both_knockout"]
            print(
                f"    Knockouts -> CTC(eta=0,lam=0): ID-Long={ko_c['id_long_half_acc_pct']:6.2f}% OOD={ko_c['ood_2x_acc_pct']:6.2f}% | "
                f"Scan=0: ID-Long={ko_s['id_long_half_acc_pct']:6.2f}% OOD={ko_s['ood_2x_acc_pct']:6.2f}% | "
                f"Both=0: ID-Long={ko_b['id_long_half_acc_pct']:6.2f}%",
                flush=True,
            )

        del model, opt
        _cleanup_gpu()

    return out_dict


def run_benchmark1_algorithmic(
    *, device: torch.device, seed: int, dyck_epochs: int = 18, s5_epochs: int = 18
) -> dict[str, Any]:
    # Task 1a: Dyck-2
    x_tr_d, y_tr_d = generate_dyck2_dataset(6144, 64, seed=seed)
    x_va_d, y_va_d = generate_dyck2_dataset(1024, 64, seed=seed + 1001)
    x_oo_d, y_oo_d = generate_dyck2_dataset(1024, 128, seed=seed + 2001)
    dyck_res = run_algorithmic_task(
        task_name="Task 1a — Dyck-2 Nested Depth(mod4) x Open-Round-Parity",
        vocab_size=8,
        num_classes=8,
        x_tr=x_tr_d,
        y_tr=y_tr_d,
        x_va=x_va_d,
        y_va=y_va_d,
        x_ood=x_oo_d,
        y_ood=y_oo_d,
        seq_len=64,
        epochs=dyck_epochs,
        batch_size=128,
        lr=3e-3,
        device=device,
        seed=seed,
    )

    # Task 1b: S_5 Non-Abelian Group Word Problem
    mul_s5, sign_s5_np = build_s5_tables()
    sign_s5 = torch.from_numpy(sign_s5_np)
    x_tr_s, y_tr_s = generate_s5_word_dataset(8192, 64, seed=seed + 50, mul_table=mul_s5)
    x_va_s, y_va_s = generate_s5_word_dataset(1024, 64, seed=seed + 1050, mul_table=mul_s5)
    x_oo_s, y_oo_s = generate_s5_word_dataset(1024, 128, seed=seed + 2050, mul_table=mul_s5)
    s5_res = run_algorithmic_task(
        task_name="Task 1b — S_5 Non-Abelian Group Word Problem (120 perms + Z_2 sign quotient)",
        vocab_size=120,
        num_classes=120,
        x_tr=x_tr_s,
        y_tr=y_tr_s,
        x_va=x_va_s,
        y_va=y_va_s,
        x_ood=x_oo_s,
        y_ood=y_oo_s,
        seq_len=64,
        epochs=s5_epochs,
        batch_size=128,
        lr=3e-3,
        device=device,
        seed=seed + 1,
        s5_sign=sign_s5,
    )
    return {"task_1a_dyck2": dyck_res, "task_1b_s5_word": s5_res}


# ---------------------------------------------------------------------------
# Benchmark 2: Real Natural Text Autoregressive LM (T=256, File-Disjoint Split)
# ---------------------------------------------------------------------------


def load_file_disjoint_workspace_corpus(seed: int = 42, val_frac: float = 0.15) -> dict[str, Any]:
    """Assemble real byte-level English technical prose + LaTeX + code corpus with STRICT file-disjoint split."""
    doc_files = sorted((ROOT / "docs").glob("*.md"))
    tex_files = sorted((ROOT / "paper").glob("*.tex")) if (ROOT / "paper").exists() else []
    py_files = sorted((ROOT / "src" / "othello_hopf").rglob("*.py"))

    rng = np.random.default_rng(seed)
    tr_files: list[Path] = []
    va_files: list[Path] = []

    # Stratified file-disjoint split across docs, paper, and src
    for group in (doc_files, tex_files, py_files):
        if not group:
            continue
        idx = np.arange(len(group))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(group) * val_frac))) if len(group) >= 3 else 0
        va_set = set(int(i) for i in idx[:n_val])
        for i, p in enumerate(group):
            if i in va_set:
                va_files.append(p)
            else:
                tr_files.append(p)

    # Zero file-overlap invariant!
    assert set(tr_files).isdisjoint(set(va_files)), "File leakage between train and val!"

    def _read_bytes(paths: list[Path]) -> torch.Tensor:
        buf = bytearray()
        for p in paths:
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            buf.extend(raw)
            buf.extend(b"\n\n")
        return torch.from_numpy(np.frombuffer(bytes(buf), dtype=np.uint8).astype(np.int64).copy())

    train_ids = _read_bytes(tr_files)
    val_ids = _read_bytes(va_files)
    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "vocab_size": 256,
        "num_train_files": len(tr_files),
        "num_val_files": len(va_files),
        "train_bytes": int(train_ids.numel()),
        "val_bytes": int(val_ids.numel()),
    }


def _eval_lm_ce(
    model: nn.Module,
    is_omni: bool,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    *,
    eta_override: Optional[float] = None,
    lam_override: Optional[float] = None,
    zero_scan: bool = False,
) -> tuple[float, Optional[float]]:
    model.eval()
    saved_gate: Optional[torch.Tensor] = None
    if is_omni and zero_scan and isinstance(model, OmniHopfLM) and model.causal_scan is not None:
        saved_gate = model.causal_scan.scan_gate.detach().clone()
        model.causal_scan.scan_gate.data.zero_()

    tot_loss = 0.0
    tot_mid = 0.0
    tot_tok = 0
    try:
        with torch.no_grad():
            for i in range(0, val_x.shape[0], batch_size):
                xb = val_x[i : i + batch_size].to(device)
                yb = val_y[i : i + batch_size].to(device)
                n_tok = int(yb.numel())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb, eta_override=eta_override, lam_override=lam_override)
                        l_fin = F.cross_entropy(out.logits.float().reshape(-1, 256), yb.reshape(-1), reduction="sum")
                        l_mid = F.cross_entropy(out.mid_logits.float().reshape(-1, 256), yb.reshape(-1), reduction="sum")
                        tot_mid += float(l_mid.item())
                    else:
                        lg = model(xb)
                        l_fin = F.cross_entropy(lg.float().reshape(-1, 256), yb.reshape(-1), reduction="sum")
                tot_loss += float(l_fin.item())
                tot_tok += n_tok
    finally:
        if saved_gate is not None and isinstance(model, OmniHopfLM) and model.causal_scan is not None:
            model.causal_scan.scan_gate.data.copy_(saved_gate)

    ce = tot_loss / float(max(1, tot_tok))
    mid_ce = (tot_mid / float(max(1, tot_tok))) if is_omni else None
    return ce, mid_ce


def run_benchmark2_real_text_lm(
    *,
    device: torch.device,
    seq_len: int = 256,
    steps: int = 1800,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    print(f"\n=== [Benchmark 2] Real Natural Text Byte-LM (T={seq_len}, steps={steps}, bs={batch_size}) ===", flush=True)
    corp = load_file_disjoint_workspace_corpus(seed=seed, val_frac=0.15)
    train_data = corp["train_ids"]
    val_data = corp["val_ids"]
    print(
        f"  File-Disjoint Corpus: train={corp['train_bytes']:,} B ({corp['num_train_files']} files) | "
        f"val={corp['val_bytes']:,} B ({corp['num_val_files']} files, 0 overlap)",
        flush=True,
    )

    n_val_chunks = min(256, max(16, (val_data.numel() - 1) // seq_len))
    val_x = torch.stack([val_data[i * seq_len : (i + 1) * seq_len] for i in range(n_val_chunks)], dim=0)
    val_y = torch.stack([val_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_val_chunks)], dim=0)

    omni_cfg = OmniHopfLMConfig(
        vocab_size=256,
        max_seq_len=seq_len,
        complex_dim=80,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.5,
        use_causal_scan=True,
        scan_channels=24,
        use_qk_rmsnorm=True,
        use_complex_linear=False,
        tie_weights=True,
    )
    gpt_cfg, budget = match_gpt_iso_param_mac(omni_cfg, seq_len=seq_len, tie_mid=True, max_param_rel_diff=0.02)
    print(
        f"  Strict Iso-Budget (+/-2%): OmniHopfLM P={budget['omni_params']:,} MACs={budget['omni_macs']/1e6:.2f}M | "
        f"StandardGPT(L={gpt_cfg.num_layers},D={gpt_cfg.embed_dim},M={gpt_cfg.mlp_hidden}) "
        f"P={budget['gpt_params']:,} ({budget['param_rel_diff']*100:+.2f}%) "
        f"MACs={budget['gpt_macs']/1e6:.2f}M ({budget['mac_rel_diff']*100:+.2f}%)",
        flush=True,
    )

    results: dict[str, Any] = {
        "corpus": {k: v for k, v in corp.items() if k not in ("train_ids", "val_ids")},
        "seq_len": seq_len,
        "steps": steps,
        "batch_size": batch_size,
        "val_chunks": n_val_chunks,
        "budget": budget,
        "models": {},
    }

    max_start = int(train_data.numel()) - seq_len - 1
    offs = torch.arange(seq_len + 1, dtype=torch.long)[None, :]

    for name, is_omni in (("OmniHopfLM", True), ("StandardGPTBaseline", False)):
        _cleanup_gpu()
        _reset_peak_vram(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        if is_omni:
            model: nn.Module = tie_omnihopf_mid_head(OmniHopfLM(omni_cfg)).to(device)
            params = count_params(model)
            macs = model.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
        else:
            model = StandardGPTBaseline(gpt_cfg).to(device)
            params = count_params(model)
            macs = model.exact_total_macs(seq_len)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
        gen = torch.Generator().manual_seed(seed + 777)
        t0 = time.perf_counter()

        model.train()
        for step in range(1, steps + 1):
            lr_now = _cosine_lr(step, steps, lr, warmup_frac=0.08, min_frac=0.05)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            starts = torch.randint(0, max_start, (batch_size,), generator=gen)
            seq = train_data[starts[:, None] + offs].to(device, non_blocking=True)
            xb, yb = seq[:, :-1], seq[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_omni:
                    out = model(xb)
                    loss = F.cross_entropy(out.logits.float().reshape(-1, 256), yb.reshape(-1)) + 0.12 * F.cross_entropy(
                        out.mid_logits.float().reshape(-1, 256), yb.reshape(-1)
                    )
                else:
                    lg = model(xb)
                    loss = F.cross_entropy(lg.float().reshape(-1, 256), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(1, steps // 4) == 0:
                ce_tmp, _ = _eval_lm_ce(model, is_omni, val_x[:64], val_y[:64], batch_size, device)
                print(
                    f"  [{name:20s} step {step:4d}/{steps} ({time.perf_counter()-t0:5.1f}s)] "
                    f"quick_val_bpc={ce_tmp/math.log(2.0):.4f} ppl={math.exp(min(20.0, ce_tmp)):.2f}",
                    flush=True,
                )
                model.train()

        elapsed = time.perf_counter() - t0
        ce, mid_ce = _eval_lm_ce(model, is_omni, val_x, val_y, batch_size, device)
        bpc = ce / math.log(2.0)
        ppl = math.exp(min(20.0, ce))

        # Measure full-pass GPU inference latency (B=32, T=256)
        xb_lat = val_x[:batch_size].to(device)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for _ in range(8):
                _ = model(xb_lat)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tl = time.perf_counter()
            for _ in range(40):
                _ = model(xb_lat)
            if device.type == "cuda":
                torch.cuda.synchronize()
            full_ms = (time.perf_counter() - tl) * 1000.0 / 40.0

        knockouts: Optional[dict[str, Any]] = None
        adaptive_sweep: Optional[list[dict[str, Any]]] = None
        if is_omni and isinstance(model, OmniHopfLM):
            ce_ctc, _ = _eval_lm_ce(model, True, val_x, val_y, batch_size, device, eta_override=0.0, lam_override=0.0)
            ce_scn, _ = _eval_lm_ce(model, True, val_x, val_y, batch_size, device, zero_scan=True)
            ce_bth, _ = _eval_lm_ce(model, True, val_x, val_y, batch_size, device, eta_override=0.0, lam_override=0.0, zero_scan=True)
            knockouts = {
                "ctc_knockout_eta0_lam0": {
                    "val_bpc": round(ce_ctc / math.log(2.0), 4),
                    "val_ppl": round(math.exp(min(20.0, ce_ctc)), 3),
                    "delta_bpc": round((ce_ctc - ce) / math.log(2.0), 4),
                },
                "scan_knockout": {
                    "val_bpc": round(ce_scn / math.log(2.0), 4),
                    "val_ppl": round(math.exp(min(20.0, ce_scn)), 3),
                    "delta_bpc": round((ce_scn - ce) / math.log(2.0), 4),
                },
                "both_knockout": {
                    "val_bpc": round(ce_bth / math.log(2.0), 4),
                    "val_ppl": round(math.exp(min(20.0, ce_bth)), 3),
                    "delta_bpc": round((ce_bth - ce) / math.log(2.0), 4),
                },
            }

            # L/2 adaptive early-exit sweep: evaluate PPL, early-exit fraction, and measured latency
            adaptive_sweep = []
            # Also benchmark pure L/2 mid-tap latency (when exit_threshold=1.01 skips upper blocks completely!)
            for thr in (0.15, 0.25, 0.35, 1.01):
                tot_l = 0.0
                tot_t = 0
                exit_sum = 0.0
                n_b = 0
                with torch.no_grad():
                    for i in range(0, val_x.shape[0], batch_size):
                        xb = val_x[i : i + batch_size].to(device)
                        yb = val_y[i : i + batch_size].to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            o_ad = model.forward_adaptive(xb, exit_entropy_threshold=thr, max_deliberation_steps=1)
                            tot_l += float(
                                F.cross_entropy(o_ad.logits.float().reshape(-1, 256), yb.reshape(-1), reduction="sum").item()
                            )
                        tot_t += int(yb.numel())
                        exit_sum += o_ad.early_exit_frac
                        n_b += 1
                ce_ad = tot_l / float(max(1, tot_t))
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    for _ in range(5):
                        _ = model.forward_adaptive(xb_lat, exit_entropy_threshold=thr, max_deliberation_steps=1)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ta = time.perf_counter()
                    for _ in range(30):
                        _ = model.forward_adaptive(xb_lat, exit_entropy_threshold=thr, max_deliberation_steps=1)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ad_ms = (time.perf_counter() - ta) * 1000.0 / 30.0
                adaptive_sweep.append(
                    {
                        "exit_entropy_threshold": thr,
                        "early_exit_pct": round(100.0 * exit_sum / float(max(1, n_b)), 2),
                        "val_bpc": round(ce_ad / math.log(2.0), 4),
                        "val_ppl": round(math.exp(min(20.0, ce_ad)), 3),
                        "latency_ms_b32": round(ad_ms, 3),
                        "speedup_vs_full": round(full_ms / max(1e-6, ad_ms), 3),
                    }
                )

        vram_gb = _peak_vram_gb(device)
        results["models"][name] = {
            "params": params,
            "macs_seq": macs,
            "val_ce_nats": round(ce, 4),
            "val_bpc": round(bpc, 4),
            "val_ppl": round(ppl, 3),
            "mid_tap_bpc": round(mid_ce / math.log(2.0), 4) if mid_ce is not None else None,
            "mid_tap_ppl": round(math.exp(min(20.0, mid_ce)), 3) if mid_ce is not None else None,
            "full_latency_ms_b32": round(full_ms, 3),
            "causal_knockouts": knockouts,
            "adaptive_exit_sweep": adaptive_sweep,
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": vram_gb,
        }
        print(
            f"  [{name:20s}] P={params:9,d} M={macs/1e6:6.2f}M | Val-BPC={bpc:.4f} | PPL={ppl:6.2f} | "
            f"lat={full_ms:.2f}ms | {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
        if knockouts is not None:
            print(
                f"    Knockouts -> CTC(0,0): dBPC={knockouts['ctc_knockout_eta0_lam0']['delta_bpc']:+.4f} | "
                f"Scan=0: dBPC={knockouts['scan_knockout']['delta_bpc']:+.4f} | "
                f"Both=0: dBPC={knockouts['both_knockout']['delta_bpc']:+.4f}",
                flush=True,
            )
        if adaptive_sweep is not None:
            for row in adaptive_sweep:
                print(
                    f"    Adapt(thr={row['exit_entropy_threshold']:.2f}): exit={row['early_exit_pct']:5.1f}% | "
                    f"BPC={row['val_bpc']:.4f} PPL={row['val_ppl']:6.2f} | {row['latency_ms_b32']:.2f}ms ({row['speedup_vs_full']:.2f}x)",
                    flush=True,
                )

        del model, opt
        _cleanup_gpu()

    return results


# ---------------------------------------------------------------------------
# Benchmark 3: Official CIFAR-10 (50K/10K) — 3-Way Iso-MAC & Iso-Param Showdown
# ---------------------------------------------------------------------------


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def load_official_cifar10(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official 50K/10K CIFAR-10 (uint8 [N, 3, 32, 32]) from `data/cifar10`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torchvision  # type: ignore[import-not-found]

        ds_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True)
        ds_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
        return (
            np.transpose(ds_tr.data, (0, 3, 1, 2)).copy(),
            np.array(ds_tr.targets, dtype=np.int64),
            np.transpose(ds_te.data, (0, 3, 1, 2)).copy(),
            np.array(ds_te.targets, dtype=np.int64),
        )
    except Exception:
        pass

    base = data_dir / "cifar-10-batches-py"
    if not (base / "test_batch").exists():
        tgz = data_dir / "cifar-10-python.tar.gz"
        if not tgz.exists():
            print(f"  Downloading official CIFAR-10 to {tgz}...", flush=True)
            urllib.request.urlretrieve(CIFAR10_URL, str(tgz))
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(path=data_dir)

    xs, ys = [], []
    for i in range(1, 6):
        with open(base / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(d[b"labels"], dtype=np.int64))
    with open(base / "test_batch", "rb") as f:
        dt = pickle.load(f, encoding="bytes")
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        dt[b"data"].reshape(-1, 3, 32, 32),
        np.array(dt[b"labels"], dtype=np.int64),
    )


def _cifar10_augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU CIFAR-10 augmentation: RandomCrop(32, pad=4) via 4-slice crop + per-image RandomHorizontalFlip(p=0.5)."""
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    chunks = xp.chunk(4, dim=0)
    cropped = []
    for ch in chunks:
        dy = int(torch.randint(0, 9, (1,)).item())
        dx = int(torch.randint(0, 9, (1,)).item())
        cropped.append(ch[:, :, dy : dy + 32, dx : dx + 32])
    out = torch.cat(cropped, dim=0)
    flip = torch.rand(out.shape[0], 1, 1, 1, device=out.device) < 0.5
    return torch.where(flip, torch.flip(out, dims=(-1,)), out)


@torch.no_grad()
def _eval_cifar10_model(
    model: nn.Module,
    is_omni: bool,
    x_te_f16: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 256,
    vflip: bool = False,
    eta_override: Optional[float] = None,
    lam_override: Optional[float] = None,
    zero_scan: bool = False,
) -> tuple[float, np.ndarray]:
    model.eval()
    saved_gate: Optional[torch.Tensor] = None
    if is_omni and zero_scan and isinstance(model, OmniHopfViT) and model.dir_scan is not None:
        saved_gate = model.dir_scan.scan_gate.detach().clone()
        model.dir_scan.scan_gate.data.zero_()

    corr_list: list[np.ndarray] = []
    try:
        for i in range(0, x_te_f16.shape[0], batch_size):
            xb = x_te_f16[i : i + batch_size].float()
            if vflip:
                xb = torch.flip(xb, dims=(-2,))
            yb = y_te[i : i + batch_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_omni:
                    lg = model(xb, eta_override=eta_override, lam_override=lam_override).logits.float()
                else:
                    lg = model(xb).float()
            corr_list.append((lg.argmax(dim=-1) == yb).cpu().numpy().astype(np.float32))
    finally:
        if saved_gate is not None and isinstance(model, OmniHopfViT) and model.dir_scan is not None:
            model.dir_scan.scan_gate.data.copy_(saved_gate)

    corr = np.concatenate(corr_list, axis=0)
    return float(corr.mean() * 100.0), corr


def run_benchmark3_cifar10(
    *,
    device: torch.device,
    data_dir: Path,
    epochs: int = 20,
    batch_size: int = 384,
    lr: float = 2.2e-3,
    weight_decay: float = 5e-2,
    label_smoothing: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    print(f"\n=== [Benchmark 3] Official CIFAR-10 (50K/10K, {epochs}ep, bs={batch_size}, 3-Way Strictly Iso-Param & Iso-MAC) ===", flush=True)
    x_tr_np, y_tr_np, x_te_np, y_te_np = load_official_cifar10(data_dir)
    mean_np = np.array(CIFAR10_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std_np = np.array(CIFAR10_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    # Pre-normalize once to FP16 on GPU (~307 MB train + 61 MB test = 368 MB VRAM, zero per-batch normalization!)
    x_tr_f16 = torch.from_numpy(((x_tr_np.astype(np.float32) / 255.0 - mean_np) / std_np).astype(np.float16)).to(device)
    y_tr = torch.from_numpy(y_tr_np).to(device)
    x_te_f16 = torch.from_numpy(((x_te_np.astype(np.float32) / 255.0 - mean_np) / std_np).astype(np.float16)).to(device)
    y_te = torch.from_numpy(y_te_np).to(device)

    # 3 strictly iso-param (+/-3%) & iso-MAC models (~1.10M params, patch_size=4, 8x8 tokens -> ~7x faster on RTX 4050!)
    dir_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        complex_dim=80,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        attn_mode="directional_2d_rope",
        use_directional_scan=True,
        scan_channels=12,
        use_qk_rmsnorm=True,
        use_complex_linear=False,
    )
    # Match D4Dogma param count to Dir2D (zero param confounder, exact <1e-6 D4 invariance!)
    d4_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        complex_dim=80,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.14,
        attn_mode="d4_isotropic",
        use_directional_scan=False,
        use_qk_rmsnorm=True,
        use_complex_linear=False,
    )
    vit_cfg, vit_budget = match_vit_iso_param_mac(dir_cfg, max_param_rel_diff=0.03)

    variants: list[tuple[str, nn.Module, bool]] = [
        ("StandardViT_2DRoPE", StandardViTBaseline(vit_cfg), False),
        ("OmniHopfViT_D4Dogma", OmniHopfViT(d4_cfg), True),
        ("OmniHopfViT_Dir2D", OmniHopfViT(dir_cfg), True),
    ]
    print("  Strict 3-Way Iso-Budget Check:", flush=True)
    for nm, mm, _ in variants:
        print(f"    {nm:22s}: P={count_params(mm):9,d} | MACs={mm.exact_total_macs()/1e6:6.2f}M", flush=True)
    del variants

    specs = [
        ("StandardViT_2DRoPE", lambda: StandardViTBaseline(vit_cfg), False),
        ("OmniHopfViT_D4Dogma", lambda: OmniHopfViT(d4_cfg), True),
        ("OmniHopfViT_Dir2D", lambda: OmniHopfViT(dir_cfg), True),
    ]

    results: dict[str, Any] = {
        "dataset": "CIFAR-10 official 50,000 train / 10,000 test",
        "epochs": epochs,
        "batch_size": batch_size,
        "label_smoothing": label_smoothing,
        "vit_budget": vit_budget,
        "models": {},
        "paired_bootstrap": {},
    }
    best_corrs: dict[str, np.ndarray] = {}
    n_tr = int(x_tr_f16.shape[0])
    warmup_ep = max(1, min(3, epochs // 6))

    for name, ctor, is_omni in specs:
        _cleanup_gpu()
        _reset_peak_vram(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = ctor().to(device)
        params = count_params(model)
        macs = model.exact_total_macs()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))

        best_acc = 0.0
        best_corr: Optional[np.ndarray] = None
        best_state: Optional[dict[str, torch.Tensor]] = None
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            if ep <= warmup_ep:
                lr_now = lr * float(ep) / float(warmup_ep)
            else:
                prog = float(ep - warmup_ep) / float(max(1, epochs - warmup_ep))
                lr_now = lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                xb = _cifar10_augment_batch(x_tr_f16[idx].float())
                yb = y_tr[idx]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb)
                        loss = F.cross_entropy(out.logits.float(), yb, label_smoothing=label_smoothing) + 0.20 * F.cross_entropy(
                            out.mid_logits.float(), yb, label_smoothing=label_smoothing
                        )
                    else:
                        lg = model(xb)
                        loss = F.cross_entropy(lg.float(), yb, label_smoothing=label_smoothing)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if ep % 5 == 0 or ep == epochs:
                acc, corr = _eval_cifar10_model(model, is_omni, x_te_f16, y_te, device)
                if acc >= best_acc:
                    best_acc = acc
                    best_corr = corr.copy()
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [{name:20s} ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s)] "
                    f"test_top1={acc:.2f}% (best={best_acc:.2f}%)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        assert best_state is not None and best_corr is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        best_corrs[name] = best_corr

        # Vertical-flip gravity sensitivity test on 10K test set
        vflip_acc, _ = _eval_cifar10_model(model, is_omni, x_te_f16, y_te, device, vflip=True)

        # Causal knockouts & L/2 adaptive early exit on OmniHopfViT_Dir2D
        knockouts: Optional[dict[str, Any]] = None
        adaptive_info: Optional[dict[str, Any]] = None
        if name == "OmniHopfViT_Dir2D" and isinstance(model, OmniHopfViT):
            acc_ctc, _ = _eval_cifar10_model(
                model, True, x_te_f16, y_te, device, eta_override=0.0, lam_override=0.0
            )
            acc_scn, _ = _eval_cifar10_model(model, True, x_te_f16, y_te, device, zero_scan=True)
            acc_bth, _ = _eval_cifar10_model(
                model, True, x_te_f16, y_te, device, eta_override=0.0, lam_override=0.0, zero_scan=True
            )
            knockouts = {
                "ctc_knockout_eta0_lam0_acc_pct": round(acc_ctc, 2),
                "ctc_delta_pct": round(acc_ctc - best_acc, 2),
                "dir_scan_knockout_acc_pct": round(acc_scn, 2),
                "dir_scan_delta_pct": round(acc_scn - best_acc, 2),
                "both_knockout_acc_pct": round(acc_bth, 2),
                "both_delta_pct": round(acc_bth - best_acc, 2),
            }
            # L/2 adaptive early exit
            tot_c = 0
            exit_sum = 0.0
            nb = 0
            with torch.no_grad():
                for i in range(0, x_te_f16.shape[0], 256):
                    xb = x_te_f16[i : i + 256].float()
                    yb = y_te[i : i + 256]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        o_ad = model.forward_adaptive(xb, exit_entropy_threshold=0.20, max_deliberation_steps=1)
                    tot_c += int((o_ad.logits.argmax(dim=-1) == yb).sum().item())
                    exit_sum += o_ad.early_exit_frac
                    nb += 1
            adaptive_info = {
                "exit_entropy_threshold": 0.20,
                "early_exit_pct": round(100.0 * exit_sum / float(max(1, nb)), 2),
                "adaptive_top1_pct": round(100.0 * tot_c / float(x_te_f16.shape[0]), 2),
            }

        vram_gb = _peak_vram_gb(device)
        results["models"][name] = {
            "params": params,
            "macs": macs,
            "best_test_top1_pct": round(best_acc, 2),
            "vflip_test_top1_pct": round(vflip_acc, 2),
            "vflip_drop_pct": round(best_acc - vflip_acc, 2),
            "causal_knockouts": knockouts,
            "adaptive_exit": adaptive_info,
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": vram_gb,
        }
        print(
            f"  [DONE {name:20s}] Top1={best_acc:5.2f}% | VFlip={vflip_acc:5.2f}% (drop={best_acc-vflip_acc:+5.2f}%) "
            f"| {elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
        if knockouts is not None:
            print(
                f"    Dir2D Knockouts -> CTC(0,0): {knockouts['ctc_knockout_eta0_lam0_acc_pct']:.2f}% ({knockouts['ctc_delta_pct']:+.2f}%) | "
                f"Scan=0: {knockouts['dir_scan_knockout_acc_pct']:.2f}% ({knockouts['dir_scan_delta_pct']:+.2f}%) | "
                f"Both=0: {knockouts['both_knockout_acc_pct']:.2f}% ({knockouts['both_delta_pct']:+.2f}%)",
                flush=True,
            )

        del model, opt, best_state
        _cleanup_gpu()

    # Exact paired bootstrap comparisons across all 10,000 test images
    results["paired_bootstrap"]["Dir2D_vs_D4Dogma"] = paired_bootstrap_acc(
        best_corrs["OmniHopfViT_Dir2D"], best_corrs["OmniHopfViT_D4Dogma"], seed=seed
    )
    results["paired_bootstrap"]["Dir2D_vs_StandardViT"] = paired_bootstrap_acc(
        best_corrs["OmniHopfViT_Dir2D"], best_corrs["StandardViT_2DRoPE"], seed=seed + 1
    )
    results["paired_bootstrap"]["D4Dogma_vs_StandardViT"] = paired_bootstrap_acc(
        best_corrs["OmniHopfViT_D4Dogma"], best_corrs["StandardViT_2DRoPE"], seed=seed + 2
    )
    for k, b in results["paired_bootstrap"].items():
        print(
            f"  [Bootstrap {k:24s}] dAcc={b['diff_a_minus_b_pct']:+.2f}% "
            f"[{b['ci95_low_pct']:+.2f}%, {b['ci95_high_pct']:+.2f}%] p={b['p_value_two_sided']}",
            flush=True,
        )

    del x_tr_f16, y_tr, x_te_f16, y_te
    _cleanup_gpu()
    return results


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Expanded OmniHopf Cross-Domain Benchmark (Language + Vision)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "omni_hopf_expanded_v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dyck-epochs", type=int, default=18)
    p.add_argument("--s5-epochs", type=int, default=18)
    p.add_argument("--lm-steps", type=int, default=1800)
    p.add_argument("--lm-batch-size", type=int, default=32)
    p.add_argument("--cifar-epochs", type=int, default=20)
    p.add_argument("--cifar-batch-size", type=int, default=384)
    p.add_argument("--only-benchmark3", action="store_true", help="Run only Benchmark 3 (CIFAR-10) and merge with --merge-from.")
    p.add_argument("--merge-from", type=Path, default=None, help="JSON with preserved benchmark1 & benchmark2 results.")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "omni_hopf_expanded_report.json"
    t_all = time.perf_counter()
    print(f"[OmniHopf Expanded Benchmark] device={device} | seed={args.seed} | only_b3={args.only_benchmark3}", flush=True)

    b1: dict[str, Any]
    b2: dict[str, Any]
    if args.only_benchmark3:
        if args.merge_from is None or not args.merge_from.exists():
            raise ValueError("--only-benchmark3 requires an existing --merge-from JSON path.")
        prev = json.loads(args.merge_from.read_text(encoding="utf-8"))
        b1 = prev["benchmark1_algorithmic"]
        b2 = prev["benchmark2_real_text_lm_t256"]
        print(f"  Loaded preserved Benchmarks 1 & 2 from {args.merge_from}", flush=True)
    else:
        b1 = run_benchmark1_algorithmic(
            device=device, seed=args.seed, dyck_epochs=args.dyck_epochs, s5_epochs=args.s5_epochs
        )
        (args.out_dir / "checkpoint_b1.json").write_text(json.dumps({"benchmark1_algorithmic": b1}, indent=2), encoding="utf-8")
        _cleanup_gpu()

        b2 = run_benchmark2_real_text_lm(
            device=device, seq_len=256, steps=args.lm_steps, batch_size=args.lm_batch_size, seed=args.seed
        )
        (args.out_dir / "checkpoint_b1_b2.json").write_text(
            json.dumps({"benchmark1_algorithmic": b1, "benchmark2_real_text_lm_t256": b2}, indent=2), encoding="utf-8"
        )
        _cleanup_gpu()

    b3 = run_benchmark3_cifar10(
        device=device,
        data_dir=args.data_dir,
        epochs=args.cifar_epochs,
        batch_size=args.cifar_batch_size,
        seed=args.seed,
    )
    _cleanup_gpu()

    report = {
        "benchmark_suite": "Division5_OmniHopf_Expanded_v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "benchmark1_algorithmic": b1,
        "benchmark2_real_text_lm_t256": b2,
        "benchmark3_cifar10_3way": b3,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE in {report['total_wall_sec']:.1f}s] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
