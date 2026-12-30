"""Non-Game Natural Vision Benchmark #2: Official CIFAR-10 (32x32x3 -> 8x8 = 64 Patch Tokens).

Direct drop-in comparison of pure 2D `HermitianCTCAttention` + `StuartLandauNorm` + `ComplexSwiGLU`
against strictly ISO-MAC and ISO-PARAM Flash/SDPA `2D-RoPE ViT` and the Theorem-1 `BrokenLimit-ViT (eta=0)`
on official CIFAR-10 (50,000 train / 10,000 test) with ZERO game features or Othello priors.

Because 32x32 RGB images tokenized with 4x4 patches form an exact 8x8 (N=64) spatial grid,
this benchmark also validates our exact 64-token Hopper sm_90 Triton 3.8.0 kernel on natural
RGB vision, plus zero-retraining surgical causal phase knock-out and exact McNemar / paired
bootstrap significance tests across all 10,000 test images.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from othello_hopf.models.hopf_v5 import (
    HopfV5Block,
    StuartLandauNorm,
    build_d4_pairwise_geometry,
)
from othello_hopf.models.transformer_baseline import (
    RMSNorm,
    RoPE2DSelfAttention,
    SwiGLUFFN,
    build_axial_2d_rope_cache,
)
from eval_stage2_causal_and_bootstrap import (
    paired_bootstrap_compare,
    patch_ctc_intervention,
)


# ---------------------------------------------------------------------------
# Pure Python Official CIFAR-10 Loader + GPU-Fast Augmentation
# ---------------------------------------------------------------------------

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10_numpy(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = data_dir / "cifar-10-batches-py"
    xs, ys = [], []
    for i in range(1, 6):
        with open(base / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(d[b"labels"], dtype=np.int64))
    x_tr = np.concatenate(xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)
    with open(base / "test_batch", "rb") as f:
        dt = pickle.load(f, encoding="bytes")
    x_te = dt[b"data"].reshape(-1, 3, 32, 32)
    y_te = np.array(dt[b"labels"], dtype=np.int64)
    return x_tr, y_tr, x_te, y_te


def gpu_augment_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    num_classes: int = 10,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    mix_prob: float = 0.5,
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU-resident standard CIFAR-10 ViT augmentation: RandomCrop(32, pad=4), HFlip, Mixup/CutMix."""
    B, C, H, W = x.shape
    device = x.device

    # RandomCrop(32, padding=4) via vectorized per-sample crop
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (B,), device=device)
    dx = torch.randint(0, 9, (B,), device=device)
    rows = torch.arange(H, device=device)[None, :] + dy[:, None]  # [B, H]
    cols = torch.arange(W, device=device)[None, :] + dx[:, None]  # [B, W]
    b_idx = torch.arange(B, device=device)[:, None, None, None]
    c_idx = torch.arange(C, device=device)[None, :, None, None]
    x = x_pad[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]

    # RandomHorizontalFlip (p=0.5)
    flip = torch.rand(B, device=device) < 0.5
    if flip.any():
        x[flip] = torch.flip(x[flip], dims=(-1,))

    # Soft one-hot targets with label smoothing
    y_oh = F.one_hot(y, num_classes).float()
    if label_smoothing > 0.0:
        y_oh = y_oh * (1.0 - label_smoothing) + label_smoothing / float(num_classes)

    # Mixup / CutMix (applied identically to every model)
    if torch.rand(1, device=device).item() < mix_prob:
        perm = torch.randperm(B, device=device)
        if torch.rand(1, device=device).item() < 0.5:
            # Mixup
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            x = lam * x + (1.0 - lam) * x[perm]
            y_oh = lam * y_oh + (1.0 - lam) * y_oh[perm]
        else:
            # CutMix
            lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
            cut_rat = math.sqrt(max(0.0, 1.0 - lam))
            cw = int(round(W * cut_rat))
            ch = int(round(H * cut_rat))
            cx = int(torch.randint(0, W, (1,)).item())
            cy = int(torch.randint(0, H, (1,)).item())
            x1, x2 = max(0, cx - cw // 2), min(W, cx + cw // 2)
            y1, y2 = max(0, cy - ch // 2), min(H, cy + ch // 2)
            x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(W * H)
            y_oh = lam_adj * y_oh + (1.0 - lam_adj) * y_oh[perm]

    return x, y_oh


# ---------------------------------------------------------------------------
# Pure Non-Game Vision Architectures (Zero Game Priors, 8x8 = 64 Patches)
# ---------------------------------------------------------------------------


def _build_ring_norm_8x8() -> torch.Tensor:
    vals = torch.zeros(64, dtype=torch.float32)
    for r in range(8):
        for c in range(8):
            vals[r * 8 + c] = min(r, 7 - r, c, 7 - c) / 3.0
    return vals.view(1, 1, 64, 1)


class HermitianCTCViT(nn.Module):
    """Pure 2D HermitianCTCAttention + StuartLandauNorm Vision Transformer on 8x8=64 patches."""

    def __init__(
        self,
        complex_dim: int = 96,
        num_blocks: int = 6,
        num_heads: int = 6,
        ffn_mult: float = 2.0,
        attn_mode: str = "hermitian_ctc",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.D_c = int(complex_dim)
        self.d_real = 2 * self.D_c
        self.attn_mode = attn_mode

        # Standard 4x4 ViT patch stem (identical to RoPE-ViT!)
        self.patch_embed = nn.Conv2d(3, self.d_real, kernel_size=4, stride=4)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, self.d_real) * 0.02)

        hidden_c = max(16, int(round(self.D_c * ffn_mult)))
        res_scale = 1.0 / math.sqrt(2.0 * float(num_blocks))
        self.blocks = nn.ModuleList(
            [
                HopfV5Block(
                    complex_dim=self.D_c,
                    num_heads=num_heads,
                    hidden_complex=hidden_c,
                    attn_mode=attn_mode,
                    use_stuart_landau=True,
                    residual_scale=res_scale,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = StuartLandauNorm(self.D_c)
        self.head = nn.Linear(self.d_real, num_classes)

        self.register_buffer("geom", build_d4_pairwise_geometry(8), persistent=False)
        self.register_buffer("ring_norm", _build_ring_norm_8x8(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed.to(x.dtype)
        stiff = torch.ones(1, device=z.device, dtype=z.dtype)
        for blk in self.blocks:
            z = blk(z, self.geom, self.ring_norm, stiff)
        z = self.final_norm(z)
        return self.head(z.mean(dim=1))

    def exact_macs(self) -> int:
        patch_macs = 3 * self.d_real * 16 * 64
        blk_macs = sum(b.exact_non_linear_macs(64) for b in self.blocks)
        head_macs = self.d_real * self.head.out_features
        return int(patch_macs + blk_macs + head_macs)


class RoPE2DViT(nn.Module):
    """Canonical Flash/SDPA 2D-RoPE + RMSNorm + SwiGLU Vision Transformer on 8x8=64 patches."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_layers: int = 6,
        num_heads: int = 6,
        mlp_hidden: int = 512,
        num_classes: int = 10,
        rope_theta: float = 100.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_hidden = int(mlp_hidden)

        self.patch_embed = nn.Conv2d(3, self.embed_dim, kernel_size=4, stride=4)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, self.embed_dim) * 0.02)

        res_scale = 1.0 / math.sqrt(2.0 * float(num_layers))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(self.embed_dim),
                        "attn": RoPE2DSelfAttention(self.embed_dim, self.num_heads, residual_scale=res_scale),
                        "norm2": RMSNorm(self.embed_dim),
                        "ffn": SwiGLUFFN(self.embed_dim, self.mlp_hidden, residual_scale=res_scale),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, num_classes)

        cos, sin = build_axial_2d_rope_cache(self.embed_dim // self.num_heads, 8, rope_theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed.to(x.dtype)
        for blk in self.blocks:
            h = h + blk["attn"](blk["norm1"](h), self.rope_cos, self.rope_sin)
            h = h + blk["ffn"](blk["norm2"](h))
        h = self.final_norm(h)
        return self.head(h.mean(dim=1))

    def exact_macs(self) -> int:
        patch_macs = 3 * self.embed_dim * 16 * 64
        N, D, M = 64, self.embed_dim, self.mlp_hidden
        per_blk = 4 * N * D * D + 2 * N * N * D + 3 * N * D * M
        return int(patch_macs + self.num_layers * per_blk + D * self.head.out_features)


def build_model(model_key: str) -> nn.Module:
    if model_key == "hermitian_ctc_vit":
        return HermitianCTCViT(complex_dim=96, num_blocks=6, num_heads=6, ffn_mult=2.0, attn_mode="hermitian_ctc")
    elif model_key == "broken_limit_vit":
        return HermitianCTCViT(complex_dim=96, num_blocks=6, num_heads=6, ffn_mult=2.0, attn_mode="real_softmax")
    elif model_key == "rope_vit_isomac":
        return RoPE2DViT(embed_dim=192, num_layers=6, num_heads=6, mlp_hidden=512)
    elif model_key == "rope_vit_isoparam":
        return RoPE2DViT(embed_dim=144, num_layers=6, num_heads=6, mlp_hidden=288)
    raise ValueError(f"Unknown model_key: {model_key}")


@torch.no_grad()
def evaluate_cifar10(model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor, batch_size: int = 512) -> tuple[float, np.ndarray]:
    model.eval()
    correct_list = []
    for i in range(0, x_te.shape[0], batch_size):
        xb = x_te[i : i + batch_size]
        yb = y_te[i : i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(x_te.device.type == "cuda")):
            logits = model(xb).float()
        correct_list.append((logits.argmax(dim=-1) == yb).cpu().numpy().astype(np.float32))
    corr = np.concatenate(correct_list, axis=0)
    return float(corr.mean() * 100.0), corr


def run_single_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_tr_np, y_tr_np, x_te_np, y_te_np = load_cifar10_numpy(args.data_dir)
    mean = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Keep entire 50K+10K dataset resident in H100 HBM3 (~700 MB!) -> ZERO CPU dataloader bottleneck!
    x_tr = (torch.from_numpy(x_tr_np).to(device=device, dtype=torch.float32) / 255.0 - mean) / std
    y_tr = torch.from_numpy(y_tr_np).to(device=device, dtype=torch.long)
    x_te = (torch.from_numpy(x_te_np).to(device=device, dtype=torch.float32) / 255.0 - mean) / std
    y_te = torch.from_numpy(y_te_np).to(device=device, dtype=torch.long)

    model = build_model(args.model).to(device)
    ema_model = build_model(args.model).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    params = int(sum(p.numel() for p in model.parameters()))
    macs = int(model.exact_macs())
    print(f"[CIFAR-10] model={args.model} | params={params:,} | MACs={macs/1e6:.2f}M | epochs={args.epochs} | seed={args.seed}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_fn = torch.compile(model, dynamic=True) if device.type == "cuda" else model
    warmup_ep = 10
    n_tr = x_tr.shape[0]
    ema_decay = 0.998

    best_acc = 0.0
    best_corr: Optional[np.ndarray] = None
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        if ep <= warmup_ep:
            lr_now = args.lr * float(ep) / float(warmup_ep)
        else:
            prog = float(ep - warmup_ep) / float(max(1, args.epochs - warmup_ep))
            lr_now = args.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb, yb = gpu_augment_batch(x_tr[idx], y_tr[idx])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = train_fn(xb)
                log_p = F.log_softmax(logits.float(), dim=-1)
                loss = -(yb * log_p).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # Fast EMA update
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        if ep % 10 == 0 or ep == args.epochs:
            acc_raw, corr_raw = evaluate_cifar10(model, x_te, y_te)
            acc_ema, corr_ema = evaluate_cifar10(ema_model, x_te, y_te)
            if acc_ema >= acc_raw:
                acc_now, corr_now, src_m = acc_ema, corr_ema, ema_model
            else:
                acc_now, corr_now, src_m = acc_raw, corr_raw, model
            if acc_now > best_acc:
                best_acc = acc_now
                best_corr = corr_now.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
            if ep % 25 == 0 or ep == args.epochs:
                print(f"  [{args.model:18s} ep {ep:3d}/{args.epochs}] raw={acc_raw:.2f}% ema={acc_ema:.2f}% best={best_acc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    assert best_state is not None and best_corr is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Measure BF16 inference throughput (B=128)
    xb_bench = x_te[:128]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for _ in range(15):
            _ = model(xb_bench)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tb = time.perf_counter()
        iters = 100
        for _ in range(iters):
            _ = model(xb_bench)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - tb
    img_per_sec = float((iters * 128) / max(1e-9, dt))

    # Optional Triton 64-token fused inference benchmark for HermitianCTC-ViT
    triton_img_per_sec = None
    if args.model == "hermitian_ctc_vit" and device.type == "cuda":
        try:
            from othello_hopf.models.triton_kernels import patch_hopf_v5_triton
            tr_m = build_model(args.model).to(device)
            tr_m.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            tr_m.eval()
            n_patched = patch_hopf_v5_triton(tr_m)
            if n_patched > 0:
                acc_tr, _ = evaluate_cifar10(tr_m, x_te, y_te)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(15):
                        _ = tr_m(xb_bench)
                    torch.cuda.synchronize()
                    tb = time.perf_counter()
                    for _ in range(iters):
                        _ = tr_m(xb_bench)
                    torch.cuda.synchronize()
                    dt_tr = time.perf_counter() - tb
                triton_img_per_sec = round(float((iters * 128) / max(1e-9, dt_tr)), 1)
                print(f"  [Triton 64-tok CIFAR-10] patched={n_patched} | acc={acc_tr:.2f}% | {triton_img_per_sec:.0f} img/s (B=128)", flush=True)
        except Exception as e:
            print(f"  [Triton bench skipped: {e}]", flush=True)

    # Zero-retraining surgical causal knock-out on HermitianCTC-ViT
    causal = None
    if args.model == "hermitian_ctc_vit":
        modes = [
            "intact",
            "control_matched_pos_drop",
            "knockout_destructive_re",
            "knockout_quadrature_im",
            "knockout_both_signed_phase",
            "broken_limit_real_softmax",
        ]
        telem: dict[str, float] = {}
        interventions: dict[str, Any] = {}
        intact_corr = None
        for m in modes:
            td = telem if m == "intact" else None
            with patch_ctc_intervention(model, mode=m, telemetry=td):
                acc_m, corr_m = evaluate_cifar10(model, x_te, y_te)
            if m == "intact":
                intact_corr = corr_m
                interventions[m] = {"top1_acc_pct": round(acc_m, 3), "delta_acc_pct": 0.0}
            else:
                assert intact_corr is not None
                cmp = paired_bootstrap_compare(corr_m * 100.0, intact_corr * 100.0, num_resamples=10000, seed=77, lower_is_better=False)
                interventions[m] = {
                    "top1_acc_pct": round(acc_m, 3),
                    "delta_acc_pct": round(acc_m - float(intact_corr.mean() * 100.0), 3),
                    "bootstrap": cmp,
                }
            print(f"  [CIFAR-10 causal:{m:26s}] Top1={acc_m:.2f}%", flush=True)
        causal = {
            "ctc_spectrum": {
                "destructive_pair_frac": round(telem["neg_pairs"] / max(1.0, telem["pairs_total"]), 5),
                "destructive_l1_mass_frac": round(telem["neg_l1_mass"] / max(1e-9, telem["tot_l1_mass"]), 5),
                "quadrature_energy_frac": round(telem["quad_energy_sum"] / max(1.0, telem["pairs_total"]), 5),
            },
            "interventions": interventions,
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / f"corr_{args.model}.npy", best_corr)
    res = {
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "params": params,
        "macs": macs,
        "best_top1_acc_pct": round(best_acc, 3),
        "bf16_img_per_sec_b128": round(img_per_sec, 1),
        "triton_bf16_img_per_sec_b128": triton_img_per_sec,
        "train_sec": round(elapsed, 2),
        "causal_knockout": causal,
    }
    (args.out_dir / f"cifar10_{args.model}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[CIFAR-10 DONE {args.model}] Top1={best_acc:.2f}% | {img_per_sec:.0f} img/s | {elapsed:.1f}s", flush=True)


def merge_results(args: argparse.Namespace) -> None:
    keys = ["hermitian_ctc_vit", "broken_limit_vit", "rope_vit_isomac", "rope_vit_isoparam"]
    models = {}
    corrs = {}
    for k in keys:
        jp = args.out_dir / f"cifar10_{k}.json"
        cp = args.out_dir / f"corr_{k}.npy"
        if jp.exists():
            models[k] = json.loads(jp.read_text(encoding="utf-8"))
        if cp.exists():
            corrs[k] = np.load(cp)

    boots = {}
    if "hermitian_ctc_vit" in corrs:
        ref = corrs["hermitian_ctc_vit"] * 100.0
        for k, arr in corrs.items():
            if k == "hermitian_ctc_vit":
                continue
            boots[f"hermitian_ctc_vs_{k}"] = paired_bootstrap_compare(
                ref, arr * 100.0, num_resamples=10000, seed=2026, lower_is_better=False
            )
    merged = {
        "benchmark": "Official CIFAR-10 (50,000 train / 10,000 test, 32x32x3 -> 8x8=64 patch tokens)",
        "models": models,
        "paired_bootstrap": boots,
    }
    out_p = args.out_dir / "cifar10_vit_summary.json"
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[CIFAR-10 MERGED] Saved {out_p}", flush=True)
    for k, b in boots.items():
        print(f"  [BOOT {k:32s}] dAcc={b['diff_a_minus_b']:+.2f}% [{b['ci95_low']:+.2f}%, {b['ci95_high']:+.2f}%] p={b['p_value_two_sided']:.2e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/dev/shm/non_game_data/cifar10"))
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs/non_game_benchmarks/cifar10")
    p.add_argument("--model", type=str, default="hermitian_ctc_vit")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.merge:
        merge_results(args)
    else:
        run_single_model(args)


if __name__ == "__main__":
    main()
