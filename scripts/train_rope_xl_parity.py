"""Rebuttal Exp R5: Strictly ISO-MAC `VanillaRoPE-XL` (~248M MACs) on Exact Zero-Leakage 26.95M Corpus.

Directly answers OpenReview Reviewer #2 [W3]:
Trains a MAC-matched Flash/SDPA `VanillaRoPE-XL` (`embed_dim=224, num_layers=10, num_heads=8,
mlp_hidden=480` -> ~250M MACs, ~4.7M params — 2.7x MORE parameters than `HopfV5-XL`'s 1.75M P!)
on the EXACT SAME `26.95M` zero-leakage `tier3_mmap` shards across 4x H100 DDP for 1 full epoch
(~5 min!), and evaluates on `val_l17_59k` and `val_l11_50k` for a direct apples-to-apples XL comparison!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from othello_hopf.bench import profile_model
from othello_hopf.data import OthelloBatchCollator
from othello_hopf.data.mmap_dataset import MmapOthelloCollator, MmapOthelloDataset
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss
from othello_hopf.models.transformer_baseline import TransformerConfig, VanillaRoPETransformer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mmap-dir", type=Path, default=Path("/workspace/othello/dev/shm/othello_data/tier3_mmap"))
    p.add_argument("--out", type=Path, default=ROOT / "runs/tier3_4xh100_6hr/rebuttal/rope_xl_ddp_parity.json")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    # Strictly MAC-matched to HopfV5-XL (248.16M MACs): embed_dim=224, L=10, H=8 (head_dim=28, %4==0!), mlp_hidden=480 -> ~248M MACs, ~4.7M params!
    cfg = TransformerConfig(
        embed_dim=224,
        num_layers=10,
        num_heads=8,
        mlp_hidden=480,
        num_phase_leaves=30,
        phase_head_hidden=96,
    )
    torch.manual_seed(args.seed)
    model = VanillaRoPETransformer(cfg).to(device)
    prof = profile_model(model)
    if is_main:
        print(f"[VanillaRoPE-XL DDP] world={world_size} | params={prof.params:,} | total_macs={prof.total_macs/1e6:.2f}M (HopfV5-XL=248.16M, 1.75M P)", flush=True)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else model

    ds_tr = MmapOthelloDataset([args.mmap_dir / "train_l17.bin", args.mmap_dir / "train_l11.bin"])
    sampler = DistributedSampler(ds_tr, num_replicas=world_size, rank=local_rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    loader = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=MmapOthelloCollator(augment_d4=True),
    )

    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = len(loader) * args.epochs
    warmup = max(100, total_steps // 20)
    crit = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=0.0, wdl_weight=1.0, policy_weight=0.75, link_action_weight=0.0))

    step = 0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        ddp_model.train()
        for batch in loader:
            step += 1
            if step <= warmup:
                lr_now = args.lr * float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, total_steps - warmup))
                lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            xs = batch["spatial"].to(device, non_blocking=True)
            xg = batch["global"].to(device, non_blocking=True)
            dt = batch["disc_target"].to(device, non_blocking=True)
            pt = batch["policy_target"].to(device, non_blocking=True)
            lm = batch["legal_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(xs, xg)
                loss, _ = crit(out, dt, pt, lm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 2.0)
            opt.step()

            if is_main and (step % 1000 == 0 or step == total_steps):
                print(f"  [RoPE-XL ep {ep}/{args.epochs} step {step}/{total_steps}] loss={loss.item():.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    if is_main:
        model.eval()
        eval_out = {}
        for tag, fname in [("val_l17_59k", "val_l17.bin"), ("val_l11_50k", "val_l11.bin")]:
            vds = MmapOthelloDataset(args.mmap_dir / fname)
            vloader = DataLoader(vds, batch_size=1024, shuffle=False, num_workers=2, collate_fn=MmapOthelloCollator(augment_d4=False))
            aes, emps, wdls, pols = [], [], [], []
            with torch.no_grad():
                for b in vloader:
                    xs = b["spatial"].to(device, non_blocking=True)
                    xg = b["global"].to(device, non_blocking=True)
                    dt = b["disc_target"].to(device, non_blocking=True)
                    pt = b["policy_target"].to(device, non_blocking=True)
                    lm = b["legal_mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o = model(xs, xg)
                    aes.append((o.disc_diff.float() - dt).abs().cpu().numpy())
                    emps.append((b["global"][:, 0].numpy() * 60.0).round())
                    wt = torch.where(dt > 0.5, 2, torch.where(dt < -0.5, 0, 1))
                    wdls.append((o.wdl_logits.float().argmax(dim=-1) == wt).float().cpu().numpy())
                    vm = pt >= 0
                    if vm.any():
                        lg = o.policy_logits[vm].float()
                        tm = pt[vm]
                        lm_v = lm[vm].clone()
                        lm_v.scatter_(1, tm.unsqueeze(1), True)
                        lg = lg.masked_fill(~lm_v, -1e9)
                        pols.append((lg.argmax(dim=-1) == tm).float().cpu().numpy())
            ae = np.concatenate(aes)
            emp = np.concatenate(emps)
            end_m = (emp >= 4) & (emp <= 24)
            eval_out[tag] = {
                "mae_overall": round(float(ae.mean()), 4),
                "mae_end4_24": round(float(ae[end_m].mean()), 4),
                "wdl_acc_pct": round(float(np.concatenate(wdls).mean() * 100.0), 3),
                "policy_top1_pct": round(float(np.concatenate(pols).mean() * 100.0), 3) if pols else None,
            }
            print(f"  [RoPE-XL EVAL {tag}] {eval_out[tag]}", flush=True)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "config": cfg.to_dict(),
            "params": int(prof.params),
            "total_macs": int(prof.total_macs),
            "epochs": args.epochs,
            "train_positions": len(ds_tr),
            "train_sec": round(train_sec, 1),
            "eval": eval_out,
        }, indent=2))
        print(f"[VanillaRoPE-XL DDP DONE in {train_sec:.1f}s] -> {args.out}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
