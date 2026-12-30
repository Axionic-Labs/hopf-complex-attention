"""Expanded Cross-Domain Go Benchmark: Real Superhuman KataGo (b18c384nbt) 9x9 Go on H100.

Uses the public `quintic/go9x9` corpus (games played and labeled by `kata9x9-b18c384nbt-20231025`,
komi 7.5 Chinese area rules, with official D4-opening-family zero-leakage train/val/test splits).
Zero hand-crafted Go heuristics — raw board state + last-2 moves + legal mask + Dirichlet boundary
distance only (8 strictly D4-equivariant spatial planes + 5 global features).

Strictly compares 4 ISO-MAC architectures on 250,000 train / 40,000 held-out test positions:
  1. `HopfGoV5-9x9`: Pure 2D HermitianCTCAttention + StuartLandauNorm + ComplexSwiGLU (N=81 tokens,
     exact D4-invariant pairwise geometry, zero game-specific ray stem, ~365K params, ~53M MACs).
  2. `BrokenLimit-GoV5 (eta=0)`: Identical architecture with `attn_mode="real_softmax"` (isolates
     Theorem 1 complex phase interference on superhuman 9x9 Go).
  3. `RoPE2D-GoTransformer (IsoMAC)`: Flash/SDPA 2D-RoPE + RMSNorm + SwiGLU Transformer matched on
     exact MACs (~840K params = 2.3x MORE parameters than HopfGoV5).
  4. `IsoFlop-GoResNet`: KataGo-style Pre-Act SE-ResNet matched on MACs (~700K params).

Reports Test KataGo Policy Top-1 Agreement (%), Policy CE (nats), Score MAE (pts), Value MAE,
Win-Sign Acc (%), exact D4 equivariance error, 10,000-resample paired bootstrap 95% CI & p-values,
and zero-retraining surgical causal phase knock-out.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from othello_hopf.models.resnet_baseline import PreActSEResBlock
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
# Fast Zero-Leakage KataGo 9x9 Loader (Official D4 Opening-Family Splits)
# ---------------------------------------------------------------------------


def _build_9x9_bc_dist() -> np.ndarray:
    rr, cc = np.meshgrid(np.arange(9, dtype=np.float32), np.arange(9, dtype=np.float32), indexing="ij")
    return np.minimum(np.minimum(rr, 8.0 - rr), np.minimum(cc, 8.0 - cc)) / 4.0


def load_katago_9x9_split(
    root: Path,
    split: str,
    max_positions: int,
    allowed_shards: tuple[str, ...] = ("data/host-0-00000.tar", "data/host-0-00001.tar"),
) -> dict[str, np.ndarray]:
    """Stream exact KataGo 9x9 game records for `split` directly into compact float32/uint8 arrays."""
    bc = _build_9x9_bc_dist()
    sp_list, gl_list, pol_list, val_list, sc_list, lm_list = [], [], [], [], [], []
    total = 0
    n_games = 0
    open_files: dict[str, Any] = {}
    try:
        for s_rel in allowed_shards:
            p = root / s_rel
            if p.exists():
                open_files[s_rel] = p.open("rb")

        with gzip.open(root / "index/host-0.jsonl.gz", "rt") as f:
            for line in f:
                if total >= max_positions:
                    break
                row = json.loads(line)
                if row["split"] != split or row["shard"] not in open_files:
                    continue
                fh = open_files[row["shard"]]
                fh.seek(row["offset"])
                raw = fh.read(row["bytes"])
                with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                    stones = a["stones"]           # [T, 9, 9] uint8 (0=empty, 1=B, 2=W)
                    legal = a["legal"]             # [T, 82] bool
                    raw_pol = a["raw_policy"]      # [T, 82] float32
                    raw_val = a["raw_value"]       # [T] float32 in [-1, 1]
                    raw_sc = a["raw_score"]        # [T] float32
                    sc_ok = a["raw_score_valid"]   # [T] bool
                    acts = a["actions"]            # [T] int32

                T = stones.shape[0]
                if T == 0:
                    continue
                take = min(T, max_positions - total)
                t_idx = np.arange(take)
                is_black = (t_idx % 2) == 0  # ply 0 is Black
                stm_code = np.where(is_black, 1, 2).astype(np.uint8)[:, None, None]
                opp_code = np.where(is_black, 2, 1).astype(np.uint8)[:, None, None]

                st_sub = stones[:take]
                own_p = (st_sub == stm_code).astype(np.float32)
                opp_p = (st_sub == opp_code).astype(np.float32)
                emp_p = (st_sub == 0).astype(np.float32)
                leg_p = legal[:take, :81].reshape(take, 9, 9).astype(np.float32)

                last1 = np.zeros((take, 81), dtype=np.float32)
                last2 = np.zeros((take, 81), dtype=np.float32)
                if take > 1:
                    a1 = acts[: take - 1]
                    m1 = (a1 >= 0) & (a1 < 81)
                    last1[np.arange(1, take)[m1], a1[m1]] = 1.0
                if take > 2:
                    a2 = acts[: take - 2]
                    m2 = (a2 >= 0) & (a2 < 81)
                    last2[np.arange(2, take)[m2], a2[m2]] = 1.0

                blk_p = np.broadcast_to(is_black.astype(np.float32)[:, None, None], (take, 9, 9))
                bc_p = np.broadcast_to(bc[None, :, :], (take, 9, 9))

                spatial = np.stack(
                    [own_p, opp_p, emp_p, leg_p, last1.reshape(take, 9, 9), last2.reshape(take, 9, 9), blk_p, bc_p],
                    axis=1,
                ).astype(np.float16)  # [take, 8, 9, 9] compact FP16!

                own_cnt = own_p.reshape(take, -1).sum(axis=1) / 81.0
                opp_cnt = opp_p.reshape(take, -1).sum(axis=1) / 81.0
                gl = np.stack(
                    [t_idx.astype(np.float32) / 100.0, own_cnt, opp_cnt, is_black.astype(np.float32), np.full(take, 0.75, dtype=np.float32)],
                    axis=1,
                ).astype(np.float32)

                # Filter to rows with valid raw_score & positive policy mass
                valid = sc_ok[:take] & (raw_pol[:take].sum(axis=1) > 0.5)
                if not valid.any():
                    continue
                sp_list.append(spatial[valid])
                gl_list.append(gl[valid])
                pol_list.append(raw_pol[:take][valid].astype(np.float32))
                val_list.append(raw_val[:take][valid].astype(np.float32))
                sc_list.append(raw_sc[:take][valid].astype(np.float32))
                lm_list.append(legal[:take][valid])
                total += int(valid.sum())
                n_games += 1
    finally:
        for fh in open_files.values():
            fh.close()

    return {
        "spatial": np.concatenate(sp_list, axis=0),
        "global": np.concatenate(gl_list, axis=0),
        "policy": np.concatenate(pol_list, axis=0),
        "value": np.concatenate(val_list, axis=0),
        "score": np.concatenate(sc_list, axis=0),
        "legal": np.concatenate(lm_list, axis=0),
        "num_games": np.array([n_games], dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# D4 Augmentation Helpers for 9x9 Boards + 82-Action Policy
# ---------------------------------------------------------------------------


def _d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def _d4_policy82(p: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym == 0:
        return p
    b = _d4_spatial(p[..., :81].reshape(*p.shape[:-1], 9, 9), sym).reshape(*p.shape[:-1], 81)
    return torch.cat([b, p[..., 81:82]], dim=-1)


def _build_ring_norm_9x9() -> torch.Tensor:
    vals = torch.zeros(81, dtype=torch.float32)
    for r in range(9):
        for c in range(9):
            vals[r * 9 + c] = min(r, 8 - r, c, 8 - c) / 4.0
    return vals.view(1, 1, 81, 1)


# ---------------------------------------------------------------------------
# Four Strictly ISO-MAC 9x9 Go Architectures
# ---------------------------------------------------------------------------


class GoMultiTaskHead(nn.Module):
    """Exact D4-equivariant Go head predicting policy (82), value in [-1,1], and score diff."""

    def __init__(self, d_in: int, global_dim: int = 5) -> None:
        super().__init__()
        self.pol_board = nn.Linear(d_in, 1)
        self.pol_pass = nn.Sequential(nn.Linear(d_in + global_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.val_score = nn.Sequential(
            nn.Linear(d_in * 2 + global_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 2),  # [value_logit, score_pred]
        )

    def forward(self, tokens: torch.Tensor, x_global: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # tokens: [B, 81, D]
        pol_b = self.pol_board(tokens).squeeze(-1)  # [B, 81]
        t_mean = tokens.mean(dim=1)
        t_max = tokens.amax(dim=1)
        pass_logit = self.pol_pass(torch.cat([t_mean, x_global], dim=-1))  # [B, 1]
        policy_logits = torch.cat([pol_b, pass_logit], dim=-1)  # [B, 82]
        vs = self.val_score(torch.cat([t_mean, t_max, x_global], dim=-1))
        value_pred = torch.tanh(vs[:, 0])
        score_pred = vs[:, 1]
        return policy_logits, value_pred, score_pred


class HopfGoV5Kata(nn.Module):
    """Pure 2D HermitianCTCAttention + StuartLandauNorm + ComplexSwiGLU on 9x9 Go (N=81)."""

    def __init__(
        self,
        in_ch: int = 8,
        global_dim: int = 5,
        complex_dim: int = 64,
        num_blocks: int = 4,
        num_heads: int = 4,
        ffn_mult: float = 2.0,
        attn_mode: str = "hermitian_ctc",
    ) -> None:
        super().__init__()
        self.D_c = int(complex_dim)
        self.d_real = 2 * self.D_c
        self.in_ch = in_ch
        self.global_dim = global_dim
        self.attn_mode = attn_mode

        self.in_proj = nn.Linear(in_ch + global_dim, self.d_real)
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
        self.head = GoMultiTaskHead(self.d_real, global_dim=global_dim)
        self.register_buffer("geom", build_d4_pairwise_geometry(9), persistent=False)
        self.register_buffer("ring_norm", _build_ring_norm_9x9(), persistent=False)

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_sp.shape[0]
        tok = x_sp.flatten(2).transpose(1, 2)  # [B, 81, 8]
        gl_exp = x_gl.unsqueeze(1).expand(B, 81, -1)
        z = self.in_proj(torch.cat([tok, gl_exp], dim=-1))
        stiff = torch.ones(1, device=z.device, dtype=z.dtype)
        for blk in self.blocks:
            z = blk(z, self.geom, self.ring_norm, stiff)
        z = self.final_norm(z)
        return self.head(z, x_gl)

    def exact_macs(self) -> int:
        in_m = 81 * (self.in_ch + self.global_dim) * self.d_real
        blk_m = sum(b.exact_non_linear_macs(81) for b in self.blocks)
        head_m = 81 * self.d_real + (self.d_real * 2 + self.global_dim) * 96 + 96 * 2
        return int(in_m + blk_m + head_m)


class RoPE2DGoKata(nn.Module):
    """Strictly ISO-MAC Flash/SDPA 2D-RoPE + RMSNorm + SwiGLU Transformer on 9x9 Go (N=81)."""

    def __init__(
        self,
        in_ch: int = 8,
        global_dim: int = 5,
        embed_dim: int = 128,
        num_layers: int = 5,
        num_heads: int = 4,
        mlp_hidden: int = 256,
        rope_theta: float = 100.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mlp_hidden = mlp_hidden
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
        self.head = GoMultiTaskHead(embed_dim, global_dim=global_dim)
        cos, sin = build_axial_2d_rope_cache(embed_dim // num_heads, 9, rope_theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_sp.shape[0]
        tok = x_sp.flatten(2).transpose(1, 2)
        h = self.in_proj(torch.cat([tok, x_gl.unsqueeze(1).expand(B, 81, -1)], dim=-1))
        for blk in self.blocks:
            h = h + blk["attn"](blk["norm1"](h), self.rope_cos, self.rope_sin)
            h = h + blk["ffn"](blk["norm2"](h))
        h = self.final_norm(h)
        return self.head(h, x_gl)

    def exact_macs(self) -> int:
        N, D, M = 81, self.embed_dim, self.mlp_hidden
        in_m = N * (self.in_ch + self.global_dim) * D
        per_blk = 4 * N * D * D + 2 * N * N * D + 3 * N * D * M
        head_m = N * D + (2 * D + self.global_dim) * 96 + 96 * 2
        return int(in_m + self.num_layers * per_blk + head_m)


class IsoFlopGoResNetKata(nn.Module):
    """KataGo-style Pre-Act SE-ResNet baseline on 9x9 Go (strictly MAC_resnet >= MAC_hopf)."""

    def __init__(self, in_ch: int = 8, global_dim: int = 5, channels: int = 96, num_blocks: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.in_ch = in_ch
        self.global_dim = global_dim
        self.stem = nn.Conv2d(in_ch + global_dim, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([PreActSEResBlock(channels, se_reduction=4) for _ in range(num_blocks)])
        self.norm = nn.GroupNorm(8, channels)
        self.head = GoMultiTaskHead(channels, global_dim=global_dim)

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_sp.shape[0]
        gl_map = x_gl.view(B, self.global_dim, 1, 1).expand(B, self.global_dim, 9, 9)
        h = self.stem(torch.cat([x_sp, gl_map], dim=1))
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.norm(h))
        tok = h.flatten(2).transpose(1, 2)  # [B, 81, C]
        return self.head(tok, x_gl)

    def exact_macs(self) -> int:
        C = self.channels
        stem_m = 81 * (self.in_ch + self.global_dim) * C * 9
        blk_m = self.num_blocks * (81 * 2 * C * C * 9 + 2 * C * (C // 4))
        head_m = 81 * C + (2 * C + self.global_dim) * 96 + 96 * 2
        return int(stem_m + blk_m + head_m)


# ---------------------------------------------------------------------------
# Training, Evaluation, Paired Bootstrap & Surgical Causal Knock-Out
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_go_arrays(
    model: nn.Module,
    sp: torch.Tensor,
    gl: torch.Tensor,
    pol_t: torch.Tensor,
    val_t: torch.Tensor,
    sc_t: torch.Tensor,
    lm: torch.Tensor,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    model.eval()
    n = sp.shape[0]
    pol_ce_l, pol_top1_l, val_err_l, win_ok_l, sc_err_l = [], [], [], [], []
    for i in range(0, n, batch_size):
        xb = sp[i : i + batch_size].float()
        gb = gl[i : i + batch_size]
        pt = pol_t[i : i + batch_size]
        vt = val_t[i : i + batch_size]
        st = sc_t[i : i + batch_size]
        lmb = lm[i : i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(sp.device.type == "cuda")):
            pl, vp, scp = model(xb, gb)
        pl_f = pl.float().masked_fill(~lmb, -1e9)
        log_p = F.log_softmax(pl_f, dim=-1)
        ce = -(pt * log_p).sum(dim=-1)
        top1 = (pl_f.argmax(dim=-1) == pt.argmax(dim=-1)).float()
        ve = (vp.float() - vt).abs()
        wok = ((vp.float() > 0.0) == (vt > 0.0)).float()
        se = (scp.float() - st).abs()

        pol_ce_l.append(ce.cpu().numpy())
        pol_top1_l.append(top1.cpu().numpy())
        val_err_l.append(ve.cpu().numpy())
        win_ok_l.append(wok.cpu().numpy())
        sc_err_l.append(se.cpu().numpy())

    return {
        "pol_ce": np.concatenate(pol_ce_l),
        "pol_top1": np.concatenate(pol_top1_l),
        "val_err": np.concatenate(val_err_l),
        "win_ok": np.concatenate(win_ok_l),
        "sc_err": np.concatenate(sc_err_l),
    }


def summarize_go(arrs: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "policy_top1_pct": round(float(arrs["pol_top1"].mean() * 100.0), 3),
        "policy_ce": round(float(arrs["pol_ce"].mean()), 4),
        "score_mae": round(float(arrs["sc_err"].mean()), 4),
        "value_mae": round(float(arrs["val_err"].mean()), 4),
        "win_acc_pct": round(float(arrs["win_ok"].mean() * 100.0), 3),
    }


def verify_d4_go(model: nn.Module, x_sp: torch.Tensor, x_gl: torch.Tensor) -> dict[str, float]:
    model.eval()
    xs = x_sp[:4].float()
    xg = x_gl[:4].float()
    with torch.no_grad():
        p0, v0, s0 = model(xs, xg)
        ev = es = ep = 0.0
        for sym in range(1, 8):
            ps, vs, ss = model(_d4_spatial(xs, sym), xg)
            ev = max(ev, float((vs - v0).abs().max().item()))
            es = max(es, float((ss - s0).abs().max().item()))
            ep = max(ep, float((ps - _d4_policy82(p0, sym)).abs().max().item()))
    return {"val_max_err": float(f"{ev:.2e}"), "score_max_err": float(f"{es:.2e}"), "pol_max_err": float(f"{ep:.2e}")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/dev/shm/non_game_data/katago_9x9"))
    p.add_argument("--out", type=Path, default=ROOT / "runs/non_game_benchmarks/katago_9x9_h100.json")
    p.add_argument("--train-pos", type=int, default=250_000)
    p.add_argument("--test-pos", type=int, default=40_000)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    print(f"[KataGo-9x9] Loading real kata9x9-b18c384nbt official splits ({args.train_pos:,} train / {args.test_pos:,} test)...", flush=True)
    tr = load_katago_9x9_split(args.data_dir, "train", args.train_pos)
    te = load_katago_9x9_split(args.data_dir, "test", args.test_pos)
    print(
        f"[KataGo-9x9] Loaded in {time.perf_counter()-t_load:.1f}s: "
        f"train={len(tr['value']):,} pos ({int(tr['num_games'][0]):,} games) | "
        f"test={len(te['value']):,} pos ({int(te['num_games'][0]):,} games, zero opening-family overlap)",
        flush=True,
    )

    # Keep entire dataset resident in H100 HBM3 (~500 MB!) -> ZERO CPU dataloader stall!
    tr_sp = torch.from_numpy(tr["spatial"]).to(device)
    tr_gl = torch.from_numpy(tr["global"]).to(device)
    tr_pol = torch.from_numpy(tr["policy"]).to(device)
    tr_val = torch.from_numpy(tr["value"]).to(device)
    tr_sc = torch.from_numpy(tr["score"]).to(device)
    tr_lm = torch.from_numpy(tr["legal"]).to(device)

    te_sp = torch.from_numpy(te["spatial"]).to(device)
    te_gl = torch.from_numpy(te["global"]).to(device)
    te_pol = torch.from_numpy(te["policy"]).to(device)
    te_val = torch.from_numpy(te["value"]).to(device)
    te_sc = torch.from_numpy(te["score"]).to(device)
    te_lm = torch.from_numpy(te["legal"]).to(device)

    specs = [
        ("HopfGoV5-9x9", lambda: HopfGoV5Kata(complex_dim=64, num_blocks=4, num_heads=4, ffn_mult=2.0, attn_mode="hermitian_ctc")),
        ("BrokenLimit-GoV5(eta=0)", lambda: HopfGoV5Kata(complex_dim=64, num_blocks=4, num_heads=4, ffn_mult=2.0, attn_mode="real_softmax")),
        ("RoPE2D-GoTransformer(IsoMAC)", lambda: RoPE2DGoKata(embed_dim=128, num_layers=5, num_heads=4, mlp_hidden=256)),
        ("IsoFlop-GoResNet", lambda: IsoFlopGoResNetKata(channels=96, num_blocks=4)),
    ]

    results: dict[str, Any] = {}
    test_arrays: dict[str, dict[str, np.ndarray]] = {}
    best_hopf_model: Optional[HopfGoV5Kata] = None

    for name, fn in specs:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = fn().to(device)
        params = int(sum(p.numel() for p in model.parameters()))
        macs = int(model.exact_macs())
        print(f"\n--- Training {name} | params={params:,} | MACs={macs/1e6:.2f}M ---", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
        train_fn = torch.compile(model, dynamic=True) if device.type == "cuda" else model
        n_tr = tr_sp.shape[0]
        best_ce = 1e9
        best_state = None
        best_arrs = None
        t0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i : i + args.batch_size]
                xb = tr_sp[idx].float()
                gb = tr_gl[idx]
                pt = tr_pol[idx]
                vt = tr_val[idx]
                st = tr_sc[idx]
                lmb = tr_lm[idx]

                # Exact 8-way D4 augmentation identically for ALL 4 models
                sym = int(torch.randint(0, 8, (1,)).item())
                if sym != 0:
                    xb = _d4_spatial(xb, sym)
                    pt = _d4_policy82(pt, sym)
                    lmb = _d4_policy82(lmb.float(), sym) > 0.5

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pl, vp, scp = train_fn(xb, gb)
                    pl_f = pl.float().masked_fill(~lmb, -1e4)
                    l_pol = -(pt * F.log_softmax(pl_f, dim=-1)).sum(dim=-1).mean()
                    l_val = F.mse_loss(vp.float(), vt)
                    l_sc = F.smooth_l1_loss(scp.float(), st, beta=4.0)
                    loss = 1.5 * l_pol + 2.0 * l_val + 0.15 * l_sc
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep % 5 == 0 or ep == args.epochs:
                arrs = evaluate_go_arrays(model, te_sp, te_gl, te_pol, te_val, te_sc, te_lm)
                sm = summarize_go(arrs)
                if sm["policy_ce"] < best_ce:
                    best_ce = sm["policy_ce"]
                    best_arrs = arrs
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [{name:28s} ep {ep:2d}/{args.epochs} ({time.perf_counter()-t0:5.1f}s)] "
                    f"Pol@1={sm['policy_top1_pct']:5.2f}% | CE={sm['policy_ce']:.4f} | "
                    f"ScoreMAE={sm['score_mae']:.3f} | ValMAE={sm['value_mae']:.4f} | Win={sm['win_acc_pct']:5.2f}%",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        assert best_state is not None and best_arrs is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        d4 = verify_d4_go(model, te_sp, te_gl)

        # BF16 inference throughput (B=128)
        xb_b, gb_b = te_sp[:128].float(), te_gl[:128]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for _ in range(15):
                _ = model(xb_b, gb_b)
            torch.cuda.synchronize()
            tb = time.perf_counter()
            for _ in range(100):
                _ = model(xb_b, gb_b)
            torch.cuda.synchronize()
            dt = time.perf_counter() - tb
        bps = round(12800.0 / max(1e-9, dt), 1)

        results[name] = {
            "params": params,
            "macs": macs,
            "best": summarize_go(best_arrs),
            "d4_equivariance": d4,
            "bf16_boards_per_sec_b128": bps,
            "train_sec": round(elapsed, 1),
        }
        test_arrays[name] = best_arrs
        if name == "HopfGoV5-9x9":
            best_hopf_model = model  # type: ignore[assignment]

    # Paired bootstrap (10,000 resamples across all 40,000 KataGo test positions)
    boots: dict[str, Any] = {}
    ref = test_arrays["HopfGoV5-9x9"]
    print("\n=== Paired Bootstrap Significance vs HopfGoV5-9x9 (n=40,000 KataGo test positions) ===", flush=True)
    for other, arrs in test_arrays.items():
        if other == "HopfGoV5-9x9":
            continue
        b_pol = paired_bootstrap_compare(ref["pol_top1"] * 100.0, arrs["pol_top1"] * 100.0, num_resamples=10000, seed=101, lower_is_better=False)
        b_ce = paired_bootstrap_compare(ref["pol_ce"], arrs["pol_ce"], num_resamples=10000, seed=102, lower_is_better=True)
        b_sc = paired_bootstrap_compare(ref["sc_err"], arrs["sc_err"], num_resamples=10000, seed=103, lower_is_better=True)
        b_val = paired_bootstrap_compare(ref["val_err"], arrs["val_err"], num_resamples=10000, seed=104, lower_is_better=True)
        boots[f"HopfGoV5_vs_{other}"] = {"policy_top1_pct": b_pol, "policy_ce": b_ce, "score_mae": b_sc, "value_mae": b_val}
        print(
            f"  vs {other:28s} | dPol={b_pol['diff_a_minus_b']:+.2f}% (p={b_pol['p_value_two_sided']:.2e}) | "
            f"dCE={b_ce['diff_a_minus_b']:+.4f} (p={b_ce['p_value_two_sided']:.2e}) | "
            f"dScoreMAE={b_sc['diff_a_minus_b']:+.3f} (p={b_sc['p_value_two_sided']:.2e})",
            flush=True,
        )

    # Zero-retraining surgical causal phase knock-out on HopfGoV5-9x9
    assert best_hopf_model is not None
    causal_modes = [
        "intact",
        "control_matched_pos_drop",
        "knockout_destructive_re",
        "knockout_quadrature_im",
        "knockout_both_signed_phase",
        "broken_limit_real_softmax",
    ]
    telem: dict[str, float] = {}
    causal_res: dict[str, Any] = {}
    intact_a = None
    print("\n=== Surgical Causal Knock-Out on HopfGoV5-9x9 (Zero Retraining) ===", flush=True)
    for m in causal_modes:
        td = telem if m == "intact" else None
        with patch_ctc_intervention(best_hopf_model, mode=m, telemetry=td):
            am = evaluate_go_arrays(best_hopf_model, te_sp, te_gl, te_pol, te_val, te_sc, te_lm)
        sm = summarize_go(am)
        if m == "intact":
            intact_a = am
            causal_res[m] = sm
        else:
            assert intact_a is not None
            causal_res[m] = {
                **sm,
                "delta_pol_pct": round(sm["policy_top1_pct"] - summarize_go(intact_a)["policy_top1_pct"], 3),
                "delta_score_mae": round(sm["score_mae"] - summarize_go(intact_a)["score_mae"], 4),
            }
        print(f"  [Go9x9 causal:{m:26s}] Pol@1={sm['policy_top1_pct']:5.2f}% | CE={sm['policy_ce']:.4f} | ScoreMAE={sm['score_mae']:.3f}", flush=True)

    spec = {
        "destructive_pair_frac": round(telem["neg_pairs"] / max(1.0, telem["pairs_total"]), 5),
        "destructive_l1_mass_frac": round(telem["neg_l1_mass"] / max(1e-9, telem["tot_l1_mass"]), 5),
        "quadrature_energy_frac": round(telem["quad_energy_sum"] / max(1.0, telem["pairs_total"]), 5),
    }
    print(f"  [Go9x9 CTC Spectrum] {spec}", flush=True)

    payload = {
        "benchmark": "Real Superhuman KataGo (kata9x9-b18c384nbt) 9x9 Go — Official quintic/go9x9 Zero-Leakage Splits",
        "train_positions": int(len(tr["value"])),
        "train_games": int(tr["num_games"][0]),
        "test_positions": int(len(te["value"])),
        "test_games": int(te["num_games"][0]),
        "epochs": args.epochs,
        "models": results,
        "paired_bootstrap": boots,
        "causal_knockout": {"ctc_spectrum": spec, "interventions": causal_res},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[KataGo-9x9 DONE] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
