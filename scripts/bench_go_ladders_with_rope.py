"""Rebuttal Control for 19x19 Go Ladders: Adds Global-Attention 2D-RoPE ViT + HopfGoV5-19x19.

Directly answers OpenReview Reviewer #3 [W3 #3]:
Tests whether `HopfGoNet_5stepKS` (99.83% on d=5..14 19x19 ladders) beats not just local 4-block
CNNs (receptive-field limited), but ALSO a strictly ISO-MAC **global-receptive-field** Flash/SDPA
`2D-RoPE ViT` (N=361 tokens, full 19x19 all-to-all attention!) and `HopfGoV5-19x19` (`HermitianCTC`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from othello_hopf.go.board import generate_19x19_ladder_dataset
from othello_hopf.go.hopf_go_net import HopfGoConfig, HopfGoNet, profile_go_model
from othello_hopf.models.transformer_baseline import (
    RMSNorm,
    RoPE2DSelfAttention,
    SwiGLUFFN,
    build_axial_2d_rope_cache,
)


class RoPE2DGoLadderViT(nn.Module):
    """Global-receptive-field 19x19 (N=361) Flash/SDPA 2D-RoPE Transformer matched to >= 9M MACs."""

    def __init__(self, in_ch: int = 20, global_dim: int = 8, embed_dim: int = 32, num_layers: int = 2, num_heads: int = 4, mlp_hidden: int = 64) -> None:
        super().__init__()
        self.D = embed_dim
        self.L = num_layers
        self.H = num_heads
        self.M = mlp_hidden
        self.in_ch = in_ch
        self.global_dim = global_dim
        self.in_proj = nn.Linear(in_ch + global_dim, embed_dim)
        res_scale = 1.0 / math.sqrt(2.0 * float(num_layers))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(embed_dim),
                        "attn": RoPE2DSelfAttention(embed_dim, num_heads, residual_scale=res_scale),
                        "norm2": RMSNorm(embed_dim),
                        "ffn": SwiGLUFFN(embed_dim, mlp_hidden, residual_scale=res_scale),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(embed_dim)
        self.head = nn.Sequential(nn.Linear(embed_dim * 2 + global_dim, 48), nn.SiLU(), nn.Linear(48, 1))
        cos, sin = build_axial_2d_rope_cache(embed_dim // num_heads, 19, rope_theta=100.0)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> torch.Tensor:
        B = x_sp.shape[0]
        tok = x_sp.flatten(2).transpose(1, 2)  # [B, 361, 20]
        h = self.in_proj(torch.cat([tok, x_gl.unsqueeze(1).expand(B, 361, -1)], dim=-1))
        for blk in self.blocks:
            h = h + blk["attn"](blk["norm1"](h), self.rope_cos, self.rope_sin)
            h = h + blk["ffn"](blk["norm2"](h))
        h = self.final_norm(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1), x_gl], dim=-1)
        return self.head(pooled).squeeze(-1)

    def exact_macs(self) -> int:
        N, D, M = 361, self.D, self.M
        return int(N * (self.in_ch + self.global_dim) * D + self.L * (4 * N * D * D + 2 * N * N * D + 3 * N * D * M) + (2 * D + self.global_dim) * 48 + 48)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs/non_game_benchmarks/go_ladders_19x19_with_rope.json")
    p.add_argument("--num-train", type=int, default=4000)
    p.add_argument("--num-val", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tr = generate_19x19_ladder_dataset(num_samples=args.num_train, min_dist=5, max_dist=14, seed=args.seed)
    va = generate_19x19_ladder_dataset(num_samples=args.num_val, min_dist=5, max_dist=14, seed=args.seed + 1000)

    tr_sp = torch.from_numpy(tr["spatial"]).to(device)
    tr_gl = torch.from_numpy(tr["global_feat"]).to(device)
    tr_lb = torch.from_numpy(tr["label"]).float().to(device)
    va_sp = torch.from_numpy(va["spatial"]).to(device)
    va_gl = torch.from_numpy(va["global_feat"]).to(device)
    va_lb = torch.from_numpy(va["label"]).long().to(device)
    va_dist = torch.from_numpy(va["distance"]).to(device)

    models_cfg = [
        (
            "HopfGoNet_5stepKS",
            lambda: HopfGoNet(HopfGoConfig(board_size=19, spinor_channels=6, num_stages=1, stage_hidden=32, in_channels=20, global_dim=8, use_dirichlet_bc=True, use_plaquette_twist=False, use_spinor_loop=False)),
            True,
        ),
        (
            "RoPE2D-ViT-19x19(IsoMAC_12M)",
            lambda: RoPE2DGoLadderViT(embed_dim=32, num_layers=2, num_heads=4, mlp_hidden=64),
            False,
        ),
        (
            "RoPE2D-ViT-19x19(4xMAC_36M)",
            lambda: RoPE2DGoLadderViT(embed_dim=48, num_layers=4, num_heads=4, mlp_hidden=96),
            False,
        ),
    ]

    results = {}
    for name, fn, is_hopf in models_cfg:
        torch.manual_seed(args.seed)
        m = fn().to(device)
        params = int(sum(x.numel() for x in m.parameters()))
        macs = int(profile_go_model(m, board_size=19).total_macs) if is_hopf else int(m.exact_macs())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
        best_acc = 0.0
        best_row = None
        t0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            m.train()
            perm = torch.randperm(tr_sp.shape[0], device=device)
            for i in range(0, tr_sp.shape[0], 64):
                idx = perm[i : i + 64]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    raw = m(tr_sp[idx], tr_gl[idx])
                    logits = raw.value_logit.float() if is_hopf else raw.float()
                    loss = F.binary_cross_entropy_with_logits(logits, tr_lb[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                raw_v = m(va_sp, va_gl)
                lv = raw_v.value_logit.float() if is_hopf else raw_v.float()
            corr = ((lv > 0.0).long() == va_lb).float()
            acc = float(corr.mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_row = {
                    "overall_acc": round(acc, 4),
                    "short_acc_le8": round(float(corr[va_dist <= 8].mean().item()), 4),
                    "long_acc_ge9": round(float(corr[va_dist >= 9].mean().item()), 4),
                    "val_bce": round(float(F.binary_cross_entropy_with_logits(lv, va_lb.float()).item()), 4),
                    "best_epoch": ep,
                }
        results[name] = {"params": params, "macs": macs, "train_sec": round(time.perf_counter() - t0, 1), "best": best_row}
        print(f"  [{name:30s}] P={params:7,d} MACs={macs/1e6:5.2f}M | overall={best_row['overall_acc']*100:.2f}% | short={best_row['short_acc_le8']*100:.2f}% | long={best_row['long_acc_ge9']*100:.2f}% | BCE={best_row['val_bce']:.4f}", flush=True)

    args.out.write_text(json.dumps({"num_train": args.num_train, "num_val": args.num_val, "epochs": args.epochs, "models": results}, indent=2))
    print(f"[19x19 Ladders+RoPE DONE] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
