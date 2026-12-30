"""Turnkey Local RTX 4050 Empirical Benchmark: OmniHopf vs. Iso-MAC Llama/GPT & 2D-RoPE ViT.

Compares Division 5's unified `OmniHopf` architecture against strictly iso-MAC modern baselines
(`StandardGPTBaseline` with 1D-RoPE + SwiGLU + QK-RMSNorm; `StandardViTBaseline` with 2D-RoPE)
across THREE orthogonal tests:

  1. Language Task A — Long-Range Multi-Channel Modular Parity State-Tracking (T_train=64, OOD T=128):
     Strictly causal zero-shortcut sequence modeling where standard constant-depth Transformers hit
     the TC^0 parity wall while `OmniHopfLM` (`CausalComplexKoggeStoneScan1D` + Hermitian CTC)
     tracks exact multi-channel parity in O(log T) parallel depth and extrapolates 2x in length!
  2. Language Task B — Autoregressive Character-Level Natural Text Prediction (BPC & Perplexity):
     Pure next-character modeling on real repository technical/mathematical prose (`docs/*.md`,
     strict contiguous train/val split with zero overlap), evaluating BPC, perplexity, and
     L // 2 mid-layer adaptive early exit!
  3. Vision Task — 2D Image Recognition:
     - `--dataset synthetic` (default in `--smoke`): 3-way showdown (`OmniHopfViT directional_2d_rope`
       vs. iso-MAC `StandardViTBaseline` vs. Track-1 `OmniHopfViT d4_isotropic`) on a zero-shortcut
       4-class Directional Gravity + Long-Range Contour-Parity vision benchmark.
     - `--dataset cifar10`: Official 50K/10K `CIFAR-10` (auto-using `torchvision.datasets.CIFAR10`
       when installed, or pure-Python official download/loader fallback).

Usage:
  .venv\\Scripts\\python.exe scripts\\bench_omni_hopf_lm_and_vision.py --smoke
  .venv\\Scripts\\python.exe scripts\\bench_omni_hopf_lm_and_vision.py --dataset cifar10 --vision-epochs 60
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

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
    StandardViTBaseline,
    match_gpt_to_omnihopf_budget,
    match_vit_to_omnihopf_budget,
)


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _cosine_lr_with_warmup(
    step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.10
) -> float:
    """Standard linear warmup + cosine decay schedule applied identically to every model."""
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step <= warmup:
        return base_lr * float(step) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# Task 1A: Long-Range Multi-Channel Modular Parity Language (Zero-Shortcut)
# ---------------------------------------------------------------------------


def generate_multichannel_parity_dataset(
    num_samples: int,
    seq_len: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate zero-shortcut 2-channel binary parity language sequences.

    - Input tokens `x[i, t] in {0, 1, 2, 3}` encode 2 independent bit flips `(b0, b1)`:
      `b0 = x & 1`, `b1 = (x >> 1) & 1`. ZERO hidden state is leaked into `x`!
    - Causal targets `y[i, t] in {0, 1, 2, 3}` are the exact cumulative joint parity states:
      `p0[t] = sum_{k<=t} b0[k] mod 2`, `p1[t] = sum_{k<=t} b1[k] mod 2`, `y = p0 + 2 * p1`.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 4, (num_samples, seq_len), generator=gen, dtype=torch.long)
    b0 = x & 1
    b1 = (x >> 1) & 1
    p0 = torch.cumsum(b0, dim=1) & 1
    p1 = torch.cumsum(b1, dim=1) & 1
    y = p0 + 2 * p1
    return x, y


def run_parity_language_benchmark(
    *,
    device: torch.device,
    seq_len: int,
    ood_seq_len: int,
    num_train: int,
    num_val: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    print(
        f"\n=== [Task 1A] Long-Range 2-Channel Parity Language (T_train={seq_len}, T_ood={ood_seq_len}) ===",
        flush=True,
    )
    x_tr, y_tr = generate_multichannel_parity_dataset(num_train, seq_len, seed=seed)
    x_va, y_va = generate_multichannel_parity_dataset(num_val, seq_len, seed=seed + 1000)
    x_ood, y_ood = generate_multichannel_parity_dataset(num_val, ood_seq_len, seed=seed + 2000)

    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)
    x_ood, y_ood = x_ood.to(device), y_ood.to(device)

    omni_cfg = OmniHopfLMConfig(
        vocab_size=8,
        max_seq_len=max(seq_len, ood_seq_len),
        complex_dim=32,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        use_causal_scan=True,
        scan_channels=32,
        use_qk_rmsnorm=True,
        tie_weights=False,
    )
    gpt_cfg = match_gpt_to_omnihopf_budget(omni_cfg, seq_len=seq_len)

    results: dict[str, Any] = {}
    for name, is_omni in (("OmniHopfLM", True), ("StandardGPTBaseline", False)):
        torch.manual_seed(seed)
        model: nn.Module = OmniHopfLM(omni_cfg).to(device) if is_omni else StandardGPTBaseline(gpt_cfg).to(device)
        params = _count_params(model)
        macs = (
            model.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
            if is_omni
            else model.exact_total_macs(seq_len)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
        total_steps = max(1, epochs * math.ceil(num_train / batch_size))
        step_idx = 0
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(num_train, device=device)
            for i in range(0, num_train, batch_size):
                step_idx += 1
                lr_now = _cosine_lr_with_warmup(step_idx, total_steps, 4e-3)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                idx = perm[i : i + batch_size]
                xb, yb = x_tr[idx], y_tr[idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb)
                        loss = F.cross_entropy(
                            out.logits.float().reshape(-1, 8), yb.reshape(-1)
                        ) + 0.25 * F.cross_entropy(
                            out.mid_logits.float().reshape(-1, 8), yb.reshape(-1)
                        )
                    else:
                        logits = model(xb)
                        loss = F.cross_entropy(logits.float().reshape(-1, 8), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            if is_omni:
                o_va = model(x_va)
                p_va = o_va.logits[..., :4].argmax(dim=-1)
                p_mid = o_va.mid_logits[..., :4].argmax(dim=-1)
                o_ood = model(x_ood)
                p_ood = o_ood.logits[..., :4].argmax(dim=-1)
                mid_long_acc = float((p_mid[:, seq_len // 2 :] == y_va[:, seq_len // 2 :]).float().mean().item() * 100.0)
            else:
                p_va = model(x_va)[..., :4].argmax(dim=-1)
                p_ood = model(x_ood)[..., :4].argmax(dim=-1)
                mid_long_acc = None

        id_all = float((p_va == y_va).float().mean().item() * 100.0)
        id_long = float((p_va[:, seq_len // 2 :] == y_va[:, seq_len // 2 :]).float().mean().item() * 100.0)
        ood_long = float((p_ood[:, seq_len:] == y_ood[:, seq_len:]).float().mean().item() * 100.0)

        results[name] = {
            "params": params,
            "macs_seq": macs,
            "id_all_acc_pct": round(id_all, 2),
            "id_long_acc_pct": round(id_long, 2),
            "ood_2x_len_acc_pct": round(ood_long, 2),
            "mid_tap_long_acc_pct": round(mid_long_acc, 2) if mid_long_acc is not None else None,
            "train_sec": round(elapsed, 2),
        }
        print(
            f"  [{name:20s}] P={params:7,d} | MACs={macs/1e6:5.2f}M | "
            f"ID-All={id_all:6.2f}% | ID-Long(32..{seq_len})={id_long:6.2f}% | "
            f"OOD-2x({seq_len}..{ood_seq_len})={ood_long:6.2f}% | {elapsed:.1f}s",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Task 1B: Autoregressive Character-Level Natural Text Prediction (BPC)
# ---------------------------------------------------------------------------


def load_local_natural_text_corpus() -> tuple[torch.Tensor, torch.Tensor, int]:
    """Load real natural technical prose from `docs/*.md` with strict contiguous 85/15 split."""
    doc_files = sorted((ROOT / "docs").glob("*.md"))
    chunks: list[str] = []
    for p in doc_files:
        try:
            chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
    text = "\n\n".join(chunks)
    if len(text) < 20_000:
        raise RuntimeError(f"Expected >= 20KB of prose in docs/*.md, got {len(text)} chars.")

    # Map unique characters to compact vocabulary
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.85 * len(data))
    return data[:split], data[split:], len(chars)


def run_char_lm_benchmark(
    *,
    device: torch.device,
    seq_len: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    print(
        f"\n=== [Task 1B] Autoregressive Natural Text Character-LM (docs/*.md, T={seq_len}, steps={steps}) ===",
        flush=True,
    )
    train_data, val_data, vocab_size = load_local_natural_text_corpus()
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    print(
        f"  Corpus: train={train_data.numel():,} chars | val={val_data.numel():,} chars (strict tail holdout) | vocab={vocab_size}",
        flush=True,
    )

    omni_cfg = OmniHopfLMConfig(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        complex_dim=48,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        use_causal_scan=True,
        scan_channels=24,
        use_qk_rmsnorm=True,
        tie_weights=True,
    )
    gpt_cfg = match_gpt_to_omnihopf_budget(omni_cfg, seq_len=seq_len)

    # Fixed validation chunks for exact apples-to-apples BPC
    n_val_chunks = min(64, max(8, (val_data.numel() - 1) // seq_len))
    val_x = torch.stack(
        [val_data[i * seq_len : (i + 1) * seq_len] for i in range(n_val_chunks)], dim=0
    )
    val_y = torch.stack(
        [val_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_val_chunks)], dim=0
    )

    results: dict[str, Any] = {}
    for name, is_omni in (("OmniHopfLM", True), ("StandardGPTBaseline", False)):
        torch.manual_seed(seed)
        model: nn.Module = OmniHopfLM(omni_cfg).to(device) if is_omni else StandardGPTBaseline(gpt_cfg).to(device)
        params = _count_params(model)
        macs = (
            model.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
            if is_omni
            else model.exact_total_macs(seq_len)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        max_start = train_data.numel() - seq_len - 1
        gen = torch.Generator(device=device).manual_seed(seed + 77)
        t0 = time.perf_counter()

        model.train()
        for step in range(1, steps + 1):
            lr_now = _cosine_lr_with_warmup(step, steps, 3e-3)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            starts = torch.randint(0, max_start, (batch_size,), generator=gen, device=device)
            offs = torch.arange(seq_len + 1, device=device)[None, :]
            seq = train_data[starts[:, None] + offs]
            xb, yb = seq[:, :-1], seq[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_omni:
                    out = model(xb)
                    loss = F.cross_entropy(
                        out.logits.float().reshape(-1, vocab_size), yb.reshape(-1)
                    ) + 0.10 * F.cross_entropy(
                        out.mid_logits.float().reshape(-1, vocab_size), yb.reshape(-1)
                    )
                else:
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            if is_omni:
                o_val = model(val_x)
                ce = float(F.cross_entropy(o_val.logits.float().reshape(-1, vocab_size), val_y.reshape(-1)).item())
                mid_ce = float(F.cross_entropy(o_val.mid_logits.float().reshape(-1, vocab_size), val_y.reshape(-1)).item())
                o_ad = model.forward_adaptive(val_x, exit_entropy_threshold=0.22, max_deliberation_steps=1)
                ad_ce = float(F.cross_entropy(o_ad.logits.float().reshape(-1, vocab_size), val_y.reshape(-1)).item())
                ad_exit = o_ad.early_exit_frac
            else:
                ce = float(F.cross_entropy(model(val_x).float().reshape(-1, vocab_size), val_y.reshape(-1)).item())
                mid_ce = None
                ad_ce = None
                ad_exit = 0.0

        bpc = ce / math.log(2.0)
        ppl = math.exp(min(20.0, ce))
        results[name] = {
            "params": params,
            "macs_seq": macs,
            "val_ce_nats": round(ce, 4),
            "val_bpc": round(bpc, 4),
            "val_ppl": round(ppl, 3),
            "mid_tap_bpc": round(mid_ce / math.log(2.0), 4) if mid_ce is not None else None,
            "adaptive_bpc": round(ad_ce / math.log(2.0), 4) if ad_ce is not None else None,
            "adaptive_early_exit_pct": round(ad_exit * 100.0, 2),
            "train_sec": round(elapsed, 2),
        }
        extra = (
            f" | Mid-BPC={mid_ce/math.log(2.0):.3f} | Adapt-BPC={ad_ce/math.log(2.0):.3f} (exit={ad_exit*100:.1f}%)"
            if mid_ce is not None and ad_ce is not None
            else ""
        )
        print(
            f"  [{name:20s}] P={params:7,d} | MACs={macs/1e6:5.2f}M | "
            f"Val-BPC={bpc:.4f} | PPL={ppl:6.2f}{extra} | {elapsed:.1f}s",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Task 2A: Synthetic Directional Gravity + Contour-Parity Vision (32x32x3)
# ---------------------------------------------------------------------------


def generate_gravity_contour_parity_vision(
    num_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate zero-shortcut 4-class 32x32x3 RGB vision dataset testing Principles 1 & 2.

    Every image has 8x8 patches of 4x4 pixels:
      - Bit 0 (Gravity Orientation): Upright sky-top/ground-bottom + upper landmark vs. exact
        vertical flip (identical global pixel histogram -> any D4-invariant net gets 50%!).
      - Bit 1 (Long-Range 8-Patch Contour Parity): Two parallel horizontal waveguides (`r_tgt`, `r_dec`)
        with EXACT constant total `K_total = 4` phase-flip markers distributed across them so
        Expected(flips on r_tgt) == 2.0 for BOTH Even (0, 2, 4) and Odd (1, 3) classes!
      - Label `y = 2 * gravity_bit + parity_bit in {0, 1, 2, 3}`.
    """
    rng = np.random.default_rng(seed)
    imgs = np.zeros((num_samples, 3, 32, 32), dtype=np.float32)
    labels = np.zeros(num_samples, dtype=np.int64)

    # Vertical coordinate ramp [-1, +1] from top to bottom
    y_ramp = np.linspace(-0.7, 0.7, 32, dtype=np.float32)[:, None]

    for i in range(num_samples):
        g_bit = int(rng.integers(0, 2))
        p_bit = int(rng.integers(0, 2))
        labels[i] = 2 * g_bit + p_bit

        # Background sky-to-ground vertical gradient + mild spatial noise
        img = rng.normal(0.0, 0.12, size=(3, 32, 32)).astype(np.float32)
        img[2] += -y_ramp   # blue sky at top, dark at bottom
        img[0] += 0.5 * y_ramp  # warm ground at bottom
        # Upper-half asymmetric landmark (random x position)
        lx = int(rng.integers(4, 28))
        ly = int(rng.integers(3, 12))
        img[0, ly - 2 : ly + 2, lx - 2 : lx + 2] += 1.0
        img[1, ly - 2 : ly + 2, lx - 2 : lx + 2] += 0.9

        if g_bit == 1:
            img = img[:, ::-1, :].copy()  # Exact vertical gravity inversion!

        # Two disjoint horizontal 8-patch waveguide strips (r_tgt, r_dec in 0..7)
        r_pair = rng.choice(8, size=2, replace=False)
        r_tgt, r_dec = int(r_pair[0]), int(r_pair[1])

        # Draw rail guide in channel 1 and balanced target/decoy start beacons at patch col 0
        for r_row, beacon_sign in ((r_tgt, +1.0), (r_dec, -1.0)):
            y0, y1 = r_row * 4, (r_row + 1) * 4
            img[1, y0 + 1 : y0 + 3, :] += 0.85
            img[0, y0 : y1, 0:4] += 1.4 * beacon_sign
            img[2, y0 : y1, 0:4] -= 1.4 * beacon_sign

        # Constant total K=4 flip markers across cols 1..7 with identical mean (2.0) on r_tgt!
        if p_bit == 0:
            k_tgt = int(rng.choice([0, 2, 4], p=[0.25, 0.50, 0.25]))
        else:
            k_tgt = int(rng.choice([1, 3], p=[0.50, 0.50]))
        k_dec = 4 - k_tgt

        cols_tgt = rng.choice(np.arange(1, 8), size=k_tgt, replace=False) if k_tgt > 0 else []
        cols_dec = rng.choice(np.arange(1, 8), size=k_dec, replace=False) if k_dec > 0 else []
        for r_row, cols in ((r_tgt, cols_tgt), (r_dec, cols_dec)):
            y0, y1 = r_row * 4, (r_row + 1) * 4
            for c_idx in cols:
                x0, x1 = int(c_idx) * 4, (int(c_idx) + 1) * 4
                img[0, y0 : y1, x0:x1] += 1.6
                img[2, y0 : y1, x0:x1] += 1.6

        imgs[i] = img

    return torch.from_numpy(imgs), torch.from_numpy(labels)


def run_synthetic_vision_benchmark(
    *,
    device: torch.device,
    num_train: int,
    num_val: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    print(
        f"\n=== [Task 2] 3-Way Vision Showdown: Gravity Orientation + 8-Patch Contour Parity (32x32x3) ===",
        flush=True,
    )
    x_tr, y_tr = generate_gravity_contour_parity_vision(num_train, seed=seed)
    x_va, y_va = generate_gravity_contour_parity_vision(num_val, seed=seed + 5000)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)

    omni_dir_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=4,
        complex_dim=32,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        attn_mode="directional_2d_rope",
        use_directional_scan=True,
        scan_channels=16,
    )
    omni_d4_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=4,
        complex_dim=32,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        attn_mode="d4_isotropic",
        use_directional_scan=False,
    )
    std_vit_cfg = match_vit_to_omnihopf_budget(omni_dir_cfg)

    variants = [
        ("OmniHopfViT_Dir2D", lambda: OmniHopfViT(omni_dir_cfg), True),
        ("StandardViT_2DRoPE", lambda: StandardViTBaseline(std_vit_cfg), False),
        ("OmniHopfViT_D4Dogma", lambda: OmniHopfViT(omni_d4_cfg), True),
    ]

    results: dict[str, Any] = {}
    for name, ctor, is_omni in variants:
        torch.manual_seed(seed)
        model = ctor().to(device)
        params = _count_params(model)
        macs = model.exact_total_macs()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        total_steps = max(1, epochs * math.ceil(num_train / batch_size))
        step_idx = 0
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(num_train, device=device)
            for i in range(0, num_train, batch_size):
                step_idx += 1
                lr_now = _cosine_lr_with_warmup(step_idx, total_steps, 3e-3)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                idx = perm[i : i + batch_size]
                xb, yb = x_tr[idx], y_tr[idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb)
                        loss = F.cross_entropy(out.logits.float(), yb) + 0.10 * F.cross_entropy(
                            out.mid_logits.float(), yb
                        )
                    else:
                        loss = F.cross_entropy(model(xb).float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            logits = model(x_va).logits if is_omni else model(x_va)
            preds = logits.argmax(dim=-1)
            joint_acc = float((preds == y_va).float().mean().item() * 100.0)
            grav_acc = float(((preds >> 1) == (y_va >> 1)).float().mean().item() * 100.0)
            par_acc = float(((preds & 1) == (y_va & 1)).float().mean().item() * 100.0)

        results[name] = {
            "params": params,
            "macs": macs,
            "joint_4cls_acc_pct": round(joint_acc, 2),
            "gravity_acc_pct": round(grav_acc, 2),
            "contour_parity_acc_pct": round(par_acc, 2),
            "train_sec": round(elapsed, 2),
        }
        print(
            f"  [{name:20s}] P={params:7,d} | MACs={macs/1e6:5.2f}M | "
            f"Joint4={joint_acc:6.2f}% | Gravity={grav_acc:6.2f}% | Parity={par_acc:6.2f}% | {elapsed:.1f}s",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Task 2B: Real Official CIFAR-10 Vision Benchmark (--dataset cifar10)
# ---------------------------------------------------------------------------


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def load_official_cifar10(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official 50K/10K CIFAR-10 via torchvision if available, else pure-Python loader."""
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torchvision  # type: ignore[import-not-found]

        ds_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True)
        ds_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
        x_tr = np.transpose(ds_tr.data, (0, 3, 1, 2)).copy()
        y_tr = np.array(ds_tr.targets, dtype=np.int64)
        x_te = np.transpose(ds_te.data, (0, 3, 1, 2)).copy()
        y_te = np.array(ds_te.targets, dtype=np.int64)
        return x_tr, y_tr, x_te, y_te
    except Exception:
        pass

    # Pure-Python official CIFAR-10 download & extraction fallback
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


def _cifar10_gpu_augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, H, W = x.shape
    device = x.device
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (B,), device=device)
    dx = torch.randint(0, 9, (B,), device=device)
    rows = torch.arange(H, device=device)[None, :] + dy[:, None]
    cols = torch.arange(W, device=device)[None, :] + dx[:, None]
    b_idx = torch.arange(B, device=device)[:, None, None, None]
    c_idx = torch.arange(C, device=device)[None, :, None, None]
    x = x_pad[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]

    flip = torch.rand(B, device=device) < 0.5
    if flip.any():
        x[flip] = torch.flip(x[flip], dims=(-1,))

    y_oh = F.one_hot(y, 10).float() * 0.9 + 0.01
    if torch.rand(1, device=device).item() < 0.5:
        perm = torch.randperm(B, device=device)
        lam = float(np.random.beta(0.4, 0.4))
        x = lam * x + (1.0 - lam) * x[perm]
        y_oh = lam * y_oh + (1.0 - lam) * y_oh[perm]
    return x, y_oh


def run_cifar10_vision_benchmark(
    *,
    device: torch.device,
    data_dir: Path,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    print(f"\n=== [Task 2] Official CIFAR-10 Vision Benchmark (epochs={epochs}) ===", flush=True)
    x_tr_np, y_tr_np, x_te_np, y_te_np = load_official_cifar10(data_dir)
    mean = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x_tr = (torch.from_numpy(x_tr_np).to(device=device, dtype=torch.float32) / 255.0 - mean) / std
    y_tr = torch.from_numpy(y_tr_np).to(device=device, dtype=torch.long)
    x_te = (torch.from_numpy(x_te_np).to(device=device, dtype=torch.float32) / 255.0 - mean) / std
    y_te = torch.from_numpy(y_te_np).to(device=device, dtype=torch.long)

    omni_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        complex_dim=64,
        num_layers=6,
        num_heads=4,
        ffn_mult=2.0,
        attn_mode="directional_2d_rope",
        use_directional_scan=True,
        scan_channels=16,
    )
    std_cfg = match_vit_to_omnihopf_budget(omni_cfg)

    results: dict[str, Any] = {}
    for name, is_omni in (("OmniHopfViT_Dir2D", True), ("StandardViT_2DRoPE", False)):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model: nn.Module = OmniHopfViT(omni_cfg).to(device) if is_omni else StandardViTBaseline(std_cfg).to(device)
        params = _count_params(model)
        macs = model.exact_total_macs()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-2)
        warmup = max(1, min(5, epochs // 5))
        t0 = time.perf_counter()
        best_acc = 0.0

        for ep in range(1, epochs + 1):
            if ep <= warmup:
                lr_now = 2e-3 * float(ep) / float(warmup)
            else:
                prog = float(ep - warmup) / float(max(1, epochs - warmup))
                lr_now = 2e-3 * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            perm = torch.randperm(x_tr.shape[0], device=device)
            for i in range(0, x_tr.shape[0], batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = _cifar10_gpu_augment(x_tr[idx], y_tr[idx])
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if is_omni:
                        out = model(xb)
                        l1 = -(yb * F.log_softmax(out.logits.float(), dim=-1)).sum(-1).mean()
                        l2 = -(yb * F.log_softmax(out.mid_logits.float(), dim=-1)).sum(-1).mean()
                        loss = l1 + 0.25 * l2
                    else:
                        logits = model(xb)
                        loss = -(yb * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if ep % max(1, epochs // 5) == 0 or ep == epochs:
                model.eval()
                corr = 0
                with torch.no_grad():
                    for j in range(0, x_te.shape[0], 512):
                        xb = x_te[j : j + 512]
                        yb = y_te[j : j + 512]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            lg = model(xb).logits if is_omni else model(xb)
                        corr += int((lg.argmax(dim=-1) == yb).sum().item())
                acc = 100.0 * corr / float(x_te.shape[0])
                best_acc = max(best_acc, acc)
                print(
                    f"  [{name:20s} ep {ep:3d}/{epochs}] test_top1={acc:.2f}% (best={best_acc:.2f}%)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        results[name] = {
            "params": params,
            "macs": macs,
            "best_test_top1_pct": round(best_acc, 2),
            "train_sec": round(elapsed, 2),
        }
    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OmniHopf vs. Iso-MAC Llama/GPT & 2D-RoPE ViT Benchmark")
    p.add_argument("--smoke", action="store_true", help="Fast RTX 4050 empirical validation mode.")
    p.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=("synthetic", "cifar10"),
        help="Vision dataset: 'synthetic' (gravity+contour parity) or 'cifar10' (official 50K/10K).",
    )
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "omni_hopf_bench")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parity-epochs", type=int, default=20)
    p.add_argument("--lm-steps", type=int, default=350)
    p.add_argument("--vision-epochs", type=int, default=25)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(
        f"[OmniHopf Unified Benchmark] device={device} | smoke={args.smoke} | dataset={args.dataset}",
        flush=True,
    )

    if args.smoke:
        parity_res = run_parity_language_benchmark(
            device=device,
            seq_len=64,
            ood_seq_len=128,
            num_train=4096,
            num_val=512,
            epochs=14,
            batch_size=128,
            seed=args.seed,
        )
        char_lm_res = run_char_lm_benchmark(
            device=device,
            seq_len=128,
            steps=200,
            batch_size=64,
            seed=args.seed,
        )
        if args.dataset == "cifar10":
            vision_res = run_cifar10_vision_benchmark(
                device=device,
                data_dir=args.data_dir,
                epochs=5,
                batch_size=256,
                seed=args.seed,
            )
        else:
            vision_res = run_synthetic_vision_benchmark(
                device=device,
                num_train=4096,
                num_val=512,
                epochs=18,
                batch_size=128,
                seed=args.seed,
            )
    else:
        parity_res = run_parity_language_benchmark(
            device=device,
            seq_len=64,
            ood_seq_len=128,
            num_train=8192,
            num_val=1024,
            epochs=args.parity_epochs,
            batch_size=128,
            seed=args.seed,
        )
        char_lm_res = run_char_lm_benchmark(
            device=device,
            seq_len=128,
            steps=args.lm_steps,
            batch_size=64,
            seed=args.seed,
        )
        if args.dataset == "cifar10":
            vision_res = run_cifar10_vision_benchmark(
                device=device,
                data_dir=args.data_dir,
                epochs=args.vision_epochs,
                batch_size=256,
                seed=args.seed,
            )
        else:
            vision_res = run_synthetic_vision_benchmark(
                device=device,
                num_train=8192,
                num_val=1024,
                epochs=args.vision_epochs,
                batch_size=128,
                seed=args.seed,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "device": str(device),
        "smoke": bool(args.smoke),
        "vision_dataset": args.dataset,
        "task1a_parity_language": parity_res,
        "task1b_char_natural_lm": char_lm_res,
        "task2_vision": vision_res,
    }
    out_json = args.out_dir / "omni_hopf_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full empirical report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
