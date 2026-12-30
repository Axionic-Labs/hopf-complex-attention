"""Unit & Integration Tests for the Hardened Tier-3 4x H100 6-Hour DDP Pipeline.

Covers:
  1. `MmapOthelloShard` & `MmapOthelloDataset` round-trip, vectorized `__getitems__`, zero `game_id` leakage.
  2. Exact 8-way D4 invariance of `canonical_d4_batch` & `hash_board_game_id` + zero cross-split
     D4 canonical overlap in `pack_egaroucid_to_mmap` (even with rotated L11/L17 twins!).
  3. Bit-for-bit parity between `MmapOthelloCollator` and `OthelloBatchCollator`.
  4. `_update_ema` name-matched safety after `enable_triton_training` (regression test for [A2]).
  5. `MixedAnchorDataset.__getitems__` uniform phase-spanning L17 + L11 policy anchor sampling.
  6. `KeldyshFreeEnergyLoss` DDP unused-param guard when all `policy_target == -100` (L17-only batch).
  7. `VanillaRoPETransformer` SDPA + native `F.rms_norm` exact `< 1e-5` parity & `strict=True` loading
     of archived `runs/stage2_egaroucid_scale/checkpoints/rope_transformer_heavy_ema_best.pt`.
  8. `scripts/train_tier3_ddp.py` single-rank CPU smoke run (pretrain + KL anchor + distillation).
  9. `scripts/run_tier3_4xh100_6hr.py --dry-run` (all 5 phases, realistic 6.0h budget).
 10. `scripts/run_tier3_4xh100_6hr.py --smoke --device cpu` FULL live 5-phase end-to-end execution!
 11. `scripts/launch_4xh100_tier3.sh` strict Unix LF line endings and `/bin/bash -n` syntax validation.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.data import (  # noqa: E402
    IGNORE_INDEX,
    OthelloBatchCollator,
    OthelloPositionDataset,
    generate_xot_dataset,
)
from othello_hopf.data.mmap_dataset import (  # noqa: E402
    RECORD_BYTES,
    MmapOthelloCollator,
    MmapOthelloDataset,
    MmapOthelloShard,
    canonical_d4_batch,
    canonical_d4_hash64,
    hash_board_game_id,
    pack_egaroucid_to_mmap,
    write_dataset_to_mmap,
)
from othello_hopf.game import bitboard as bb  # noqa: E402
from othello_hopf.kernels.triton_hopf_v5_train import enable_triton_training  # noqa: E402
from othello_hopf.losses.free_energy import FreeEnergyConfig, KeldyshFreeEnergyLoss  # noqa: E402
from othello_hopf.models.hopf_v5_xl import build_hopf_v5_tier  # noqa: E402
from othello_hopf.models.transformer_baseline import (  # noqa: E402
    RMSNorm,
    TransformerConfig,
    VanillaRoPETransformer,
    apply_axial_2d_rope,
)
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint  # noqa: E402


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_small_dataset(num_games: int = 12, seed: int = 17) -> OthelloPositionDataset:
    ds = generate_xot_dataset(
        num_games=num_games,
        search_depth=1,
        exact_empties=6,
        seed=seed,
        verbose=False,
    )
    assert len(ds) >= 32
    return ds


def _board_to_l17_line(P: int, O: int, score: int) -> str:
    chars = []
    for sq in range(64):
        if (P >> sq) & 1:
            chars.append("X")
        elif (O >> sq) & 1:
            chars.append("O")
        else:
            chars.append("-")
    return f"{''.join(chars)} {score}\n"


def _play_random_full_transcript(seed: int) -> str:
    rng = np.random.default_rng(seed)
    P, O = bb.INITIAL_P, bb.INITIAL_O
    moves: list[str] = []
    while True:
        lm = bb.legal_moves_list(P, O)
        if not lm:
            if bb.legal_moves(O, P) == 0:
                break
            P, O = O, P
            continue
        sq = int(lm[int(rng.integers(0, len(lm)))])
        moves.append(bb.sq_to_str(sq))
        P, O = bb.apply_move(P, O, sq)
    return "".join(moves)


# ---------------------------------------------------------------------------
# 1. Mmap Shard Round-Trip & Zero Game-ID Leakage
# ---------------------------------------------------------------------------


def test_mmap_shard_roundtrip_and_zero_leakage_split(tmp_path: Path) -> None:
    ds = _make_small_dataset(num_games=14, seed=42)

    single_dir = tmp_path / "single"
    info = write_dataset_to_mmap(ds, single_dir, split_val_frac=0.0)
    bin_path = Path(info["bin_path"])
    assert bin_path.exists()
    assert bin_path.stat().st_size == len(ds) * RECORD_BYTES

    shard = MmapOthelloShard(single_dir)
    assert len(shard) == len(ds)
    for i in (0, 1, len(ds) // 2, len(ds) - 1):
        rec_mm = shard[i]
        rec_mem = ds[i]
        assert rec_mm.P == rec_mem.P
        assert rec_mm.O == rec_mem.O
        assert np.isclose(rec_mm.disc_target, rec_mem.disc_target)
        assert rec_mm.best_move == rec_mem.best_move
        assert np.isclose(rec_mm.hardness, rec_mem.hardness)
        assert rec_mm.game_id == rec_mem.game_id

    mm_ds = MmapOthelloDataset(single_dir)
    idxs = [0, 5, 12, len(ds) - 1]
    vec = mm_ds.__getitems__(idxs)
    assert np.array_equal(vec["P"], ds.P[idxs])
    assert np.array_equal(vec["O"], ds.O[idxs])
    assert np.allclose(vec["disc_target"], ds.disc_target[idxs])
    assert np.array_equal(vec["best_move"], ds.best_move[idxs])
    assert np.allclose(vec["hardness"], ds.hardness[idxs])
    assert np.array_equal(vec["game_id"], ds.game_id[idxs])
    mm_ds.close()
    shard.close()

    split_dir = tmp_path / "split"
    sp_info = write_dataset_to_mmap(ds, split_dir, split_val_frac=0.30, seed=99)
    tr_shard = MmapOthelloShard(sp_info["train_bin"])
    va_shard = MmapOthelloShard(sp_info["val_bin"])

    assert len(tr_shard) > 0 and len(va_shard) > 0
    assert len(tr_shard) + len(va_shard) == len(ds)
    tr_gids = set(tr_shard.all_game_ids().tolist())
    va_gids = set(va_shard.all_game_ids().tolist())
    assert tr_gids.isdisjoint(va_gids), f"Game-ID leakage detected: {tr_gids & va_gids}"

    tr_shard.close()
    va_shard.close()


# ---------------------------------------------------------------------------
# 2. Exact 8-Way D4-Canonical Hashing & Cross-Split Zero-Leakage Zip Packing
# ---------------------------------------------------------------------------


def test_hash_board_game_id_strict_d4_invariance_and_canonical_parity() -> None:
    ds = _make_small_dataset(num_games=4, seed=55)
    n = min(64, len(ds))
    P0 = ds.P[:n]
    O0 = ds.O[:n]

    # Exact bit-for-bit parity with `bitboard.canonical_d4_key`
    cp_vec, co_vec = canonical_d4_batch(P0, O0)
    for i in range(n):
        cp_ref, co_ref = bb.canonical_d4_key(int(P0[i]), int(O0[i]))
        assert int(cp_vec[i]) == cp_ref and int(co_vec[i]) == co_ref

    base_gid = hash_board_game_id(P0, O0)
    base_h64 = canonical_d4_hash64(P0, O0)
    for sym in range(1, 8):
        Ps = np.array([bb.transform_bitboard(int(x), sym) for x in P0], dtype=np.uint64)
        Os = np.array([bb.transform_bitboard(int(x), sym) for x in O0], dtype=np.uint64)
        assert np.array_equal(hash_board_game_id(Ps, Os), base_gid), f"D4 invariance broken at sym={sym}"
        assert np.array_equal(canonical_d4_hash64(Ps, Os), base_h64), f"D4 hash64 broken at sym={sym}"


def test_pack_egaroucid_to_mmap_streaming_zero_d4_cross_leakage(tmp_path: Path) -> None:
    ds = _make_small_dataset(num_games=6, seed=7)

    # Build L11 transcripts zip
    l11_zip = tmp_path / "Egaroucid_Train_Data_v0002_0.zip"
    transcripts = [_play_random_full_transcript(100 + k) for k in range(12)]
    with zipfile.ZipFile(l11_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("v2/8/0000000.txt", "\n".join(transcripts) + "\n")

    # Build L17 zip INCLUDING rotated D4 twins of some L17 & transcript boards!
    l17_zip = tmp_path / "Egaroucid_Train_Data.zip"
    with zipfile.ZipFile(l17_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        lines = []
        for i in range(min(120, len(ds))):
            p_i, o_i, s_i = int(ds.P[i]), int(ds.O[i]), int(round(float(ds.disc_target[i])))
            lines.append(_board_to_l17_line(p_i, o_i, s_i))
            # Inject 90-degree rotated D4 twin into L17 to stress-test D4 leak prevention!
            if i < 40:
                lines.append(_board_to_l17_line(bb.transform_bitboard(p_i, 1), bb.transform_bitboard(o_i, 1), s_i))
        zf.writestr("0000000.txt", "".join(lines))

    out_dir = tmp_path / "packed_mmap"
    stats = pack_egaroucid_to_mmap(
        out_dir=out_dir,
        l17_zip=l17_zip,
        l11_zip=l11_zip,
        max_l17_positions=200,
        max_l11_positions=600,
        max_l11_games=12,
        val_l17_frac=0.25,
        val_l11_frac=0.30,
        workers=1,
        seed=42,
        verbose=False,
    )

    assert (out_dir / "train_manifest.json").exists()
    assert stats["l17"]["train_positions"] > 0
    assert stats["l11"]["train_positions"] > 0

    def _canon_set(bin_p: Path) -> set[int]:
        sh = MmapOthelloShard(bin_p)
        try:
            if len(sh) == 0:
                return set()
            d = sh.read_indices(np.arange(len(sh), dtype=np.int64))
            return set(int(x) for x in canonical_d4_hash64(d["P"], d["O"]).tolist())
        finally:
            sh.close()

    tr_all = _canon_set(out_dir / "train_l17.bin") | _canon_set(out_dir / "train_l11.bin")
    va_all = _canon_set(out_dir / "val_l17.bin") | _canon_set(out_dir / "val_l11.bin")
    assert tr_all.isdisjoint(va_all), f"Cross-split D4 canonical leakage: {len(tr_all & va_all)} boards!"

    multi_ds = MmapOthelloDataset(out_dir / "train_manifest.json")
    assert len(multi_ds) == stats["l17"]["train_positions"] + stats["l11"]["train_positions"]
    loader = DataLoader(multi_ds, batch_size=16, shuffle=False, collate_fn=MmapOthelloCollator(augment_d4=False))
    batch = next(iter(loader))
    assert batch["spatial"].shape == (16, 15, 8, 8)
    assert batch["global"].shape == (16, 6)
    assert batch["legal_mask"].shape == (16, 65)
    multi_ds.close()


# ---------------------------------------------------------------------------
# 3. MmapOthelloCollator Exact Bit-for-Bit Parity with OthelloBatchCollator
# ---------------------------------------------------------------------------


def test_mmap_collator_exact_parity_with_othello_batch_collator(tmp_path: Path) -> None:
    ds = _make_small_dataset(num_games=6, seed=123)
    mm_dir = tmp_path / "parity_mmap"
    write_dataset_to_mmap(ds, mm_dir, split_val_frac=0.0)
    mm_ds = MmapOthelloDataset(mm_dir)

    bsz = 24
    ref_loader = DataLoader(ds, batch_size=bsz, shuffle=False, collate_fn=OthelloBatchCollator(augment_d4=False))
    mm_loader = DataLoader(mm_ds, batch_size=bsz, shuffle=False, collate_fn=MmapOthelloCollator(augment_d4=False))
    b_ref = next(iter(ref_loader))
    b_mm = next(iter(mm_loader))

    for key in ("spatial", "global", "disc_target", "policy_target", "legal_mask", "hardness"):
        assert torch.equal(b_ref[key], b_mm[key]), f"Mismatch on unaugmented batch key={key}"

    ref_aug = DataLoader(ds, batch_size=bsz, shuffle=False, collate_fn=OthelloBatchCollator(augment_d4=True, seed=777))
    mm_aug = DataLoader(mm_ds, batch_size=bsz, shuffle=False, collate_fn=MmapOthelloCollator(augment_d4=True, seed=777))
    ba_ref = next(iter(ref_aug))
    ba_mm = next(iter(mm_aug))
    for key in ("spatial", "global", "disc_target", "policy_target", "legal_mask", "hardness"):
        assert torch.equal(ba_ref[key], ba_mm[key]), f"Mismatch on D4-augmented batch key={key}"

    mm_ds.close()


# ---------------------------------------------------------------------------
# 4. [A2] `_update_ema` Safe After `enable_triton_training` (Extra Buffers!)
# ---------------------------------------------------------------------------


def test_update_ema_after_enable_triton_training() -> None:
    ddp_mod = _load_script_module("train_tier3_ddp_testmod", _ROOT / "scripts" / "train_tier3_ddp.py")
    base_model = build_hopf_v5_tier("fast", use_keldysh_ladder=False)
    ema_model = copy.deepcopy(base_model).float()

    # Installs TrainingHermitianCTCAttention (+3 non-persistent buffers/block) & TrainingRMSNorm
    enable_triton_training(base_model, use_triton=False)
    assert len(list(base_model.buffers())) > len(list(ema_model.buffers()))

    # Perturb online params & ensure name-matched _update_ema succeeds cleanly
    with torch.no_grad():
        for p in base_model.parameters():
            p.add_(0.05)

    p0_before = next(ema_model.parameters()).detach().clone()
    ddp_mod._update_ema(ema_model, base_model, decay=0.9, step=1)
    p0_after = next(ema_model.parameters()).detach()
    assert not torch.equal(p0_before, p0_after)
    assert all(torch.isfinite(p).all() for p in ema_model.parameters())


# ---------------------------------------------------------------------------
# 5. [A6] `MixedAnchorDataset.__getitems__` Uniform L17 + L11 Sampling
# ---------------------------------------------------------------------------


def test_mixed_anchor_dataset_uniform_l17_l11_vectorized_getitems(tmp_path: Path) -> None:
    ddp_mod = _load_script_module("train_tier3_ddp_mixmod", _ROOT / "scripts" / "train_tier3_ddp.py")

    def _synth_shard(name: str, n: int, gid_base: int, move_val: int) -> MmapOthelloDataset:
        ds = OthelloPositionDataset(
            P=np.full(n, bb.INITIAL_P, dtype=np.uint64),
            O=np.full(n, bb.INITIAL_O, dtype=np.uint64),
            disc_target=np.arange(n, dtype=np.float32),
            best_move=np.full(n, move_val, dtype=np.int16),
            hardness=np.zeros(n, dtype=np.float32),
            game_id=np.arange(gid_base, gid_base + n, dtype=np.int32),
        )
        info = write_dataset_to_mmap(ds, tmp_path / name)
        return MmapOthelloDataset(info["bin_path"])

    prim = _synth_shard("prim", 50, gid_base=1_500_000_000, move_val=19)
    l17_anc = _synth_shard("l17", 10_000, gid_base=0, move_val=IGNORE_INDEX)
    l11_anc = _synth_shard("l11", 500, gid_base=1_100_000_000, move_val=26)

    mixed = ddp_mod.MixedAnchorDataset(
        primary=prim,
        anchor=l17_anc,
        anchor_mix_ratio=0.50,
        anchor_l11=l11_anc,
        anchor_l11_share=0.40,
        epoch_samples=200,
        seed=42,
    )
    assert len(mixed) == 200
    all_batch = mixed.__getitems__(list(range(len(mixed))))
    gids = all_batch["game_id"]

    prim_mask = gids >= 1_500_000_000
    l11_mask = (gids >= 1_100_000_000) & (gids < 1_500_000_000)
    l17_mask = gids < 1_100_000_000

    assert int(prim_mask.sum()) == 100
    assert int(l11_mask.sum()) == 40
    assert int(l17_mask.sum()) == 60

    # Verify L17 anchor spans the FULL 0..9999 range (not opening-only sequential 0..59!)
    l17_gids = gids[l17_mask]
    assert int(l17_gids.min()) < 1_500
    assert int(l17_gids.max()) > 8_500
    assert float(l17_gids.mean()) > 3_000.0 and float(l17_gids.mean()) < 7_000.0

    for d in (prim, l17_anc, l11_anc):
        d.close()


# ---------------------------------------------------------------------------
# 6. [A3] `KeldyshFreeEnergyLoss` DDP Unused-Param Policy Guard
# ---------------------------------------------------------------------------


def test_free_energy_ddp_unused_policy_guard() -> None:
    model = build_hopf_v5_tier("fast", use_keldysh_ladder=True)
    loss_fn = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=0.25))

    B = 4
    sp = torch.randn(B, 15, 8, 8)
    gl = torch.rand(B, 6)
    disc_t = torch.zeros(B)
    # Pure L17 batch: ALL policy targets are IGNORE_INDEX (-100)!
    pol_t = torch.full((B,), IGNORE_INDEX, dtype=torch.long)
    legal = torch.ones(B, 65, dtype=torch.bool)

    out = model(sp, gl)
    loss, _ = loss_fn(out, disc_t, policy_target=pol_t, legal_mask=legal)
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused parameters on L17-only batch (would crash DDP!): {unused}"


# ---------------------------------------------------------------------------
# 7. [Bucket B #1] `VanillaRoPETransformer` SDPA + F.rms_norm Stage-2 Parity
# ---------------------------------------------------------------------------


def test_vanilla_rope_sdpa_stage2_checkpoint_parity_and_rmsnorm_bf16() -> None:
    # 7a. Verify RMSNorm eliminates silent BF16->FP32 upcast
    norm = RMSNorm(64)
    x_bf16 = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    y_bf16 = norm(x_bf16)
    assert y_bf16.dtype == torch.bfloat16, f"RMSNorm upcast BF16 to {y_bf16.dtype}!"

    # 7b. Verify SDPA matches manual FP32 matmul+softmax within < 1e-5
    ckpt_path = _ROOT / "runs" / "stage2_egaroucid_scale" / "checkpoints" / "rope_transformer_heavy_ema_best.pt"
    if ckpt_path.exists():
        model, ckpt = load_model_checkpoint(ckpt_path, device="cpu")
        assert isinstance(model, VanillaRoPETransformer)
        assert ckpt["model_type"] == "transformer"
    else:
        model = VanillaRoPETransformer(TransformerConfig(embed_dim=64, num_layers=2, num_heads=4, mlp_hidden=128)).eval()

    torch.manual_seed(0)
    x_sp = torch.randn(4, 15, 8, 8)
    x_gl = torch.rand(4, 6)
    with torch.no_grad():
        out_sdpa = model(x_sp, x_gl)

        # Compute exact manual FP32 reference forward through block 0 attention
        tok = model.token_embed(
            torch.cat([x_sp.flatten(2).transpose(1, 2), x_gl.unsqueeze(1).expand(-1, 64, -1)], dim=-1)
        )
        attn0 = model.blocks[0].attn
        h_in = model.blocks[0].norm1(tok)
        B, N, D = h_in.shape
        q = apply_axial_2d_rope(attn0.q_proj(h_in).view(B, N, attn0.num_heads, attn0.head_dim).transpose(1, 2), model.rope_cos, model.rope_sin)
        k = apply_axial_2d_rope(attn0.k_proj(h_in).view(B, N, attn0.num_heads, attn0.head_dim).transpose(1, 2), model.rope_cos, model.rope_sin)
        v = attn0.v_proj(h_in).view(B, N, attn0.num_heads, attn0.head_dim).transpose(1, 2)
        ref_w = F.softmax(torch.matmul(q.float(), k.float().transpose(-2, -1)) * attn0.scale, dim=-1)
        ref_out = attn0.o_proj(torch.matmul(ref_w, v).transpose(1, 2).contiguous().view(B, N, D))
        sdpa_out = attn0(h_in, model.rope_cos, model.rope_sin)

    max_err = float((sdpa_out - ref_out).abs().max().item())
    assert max_err < 1e-5, f"SDPA vs manual FP32 attention drift too large: {max_err}"
    assert torch.isfinite(out_sdpa.disc_diff).all() and torch.isfinite(out_sdpa.policy_logits).all()


# ---------------------------------------------------------------------------
# 8. Single-Rank CPU Smoke Run of `scripts/train_tier3_ddp.py`
# ---------------------------------------------------------------------------


def test_train_tier3_ddp_cpu_smoke_and_distill(tmp_path: Path) -> None:
    ds = _make_small_dataset(num_games=8, seed=21)
    mm_dir = tmp_path / "ddp_data"
    sp = write_dataset_to_mmap(ds, mm_dir, split_val_frac=0.25, seed=21)

    train_script = _ROOT / "scripts" / "train_tier3_ddp.py"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    out_pre = tmp_path / "out_pretrain"
    cmd_pre = [
        sys.executable, str(train_script),
        "--tier", "fast",
        "--data", sp["train_bin"],
        "--val-data", sp["val_bin"],
        "--val-l11-data", sp["val_bin"],
        "--out-dir", str(out_pre),
        "--epochs", "1",
        "--batch-size", "8",
        "--max-steps", "2",
        "--lr-schedule", "wsd",
        "--ema-decay", "0.99",
        "--device", "cpu",
        "--no-amp",
        "--no-triton",
        "--num-workers", "0",
        "--log-every", "1",
    ]
    res_pre = subprocess.run(cmd_pre, env=env, capture_output=True, text=True, check=False)
    assert res_pre.returncode == 0, f"train_tier3_ddp failed:\nSTDOUT:\n{res_pre.stdout}\nSTDERR:\n{res_pre.stderr}"

    ema_best = out_pre / "ema_best.pt"
    last_pt = out_pre / "last.pt"
    metrics_json = out_pre / "train_metrics.json"
    assert ema_best.exists() and last_pt.exists() and metrics_json.exists()

    mdata = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert np.isfinite(mdata["best_val_mae"])
    assert mdata["best_metrics"]["val_main"]["num_positions"] > 0

    loaded_model, ckpt = load_model_checkpoint(ema_best, device="cpu")
    assert ckpt["model_type"] == "hopf_v5"
    assert all(torch.isfinite(p).all() for p in loaded_model.parameters())

    # Anchored KL RL fine-tune (with explicit --anchor-l11-data) + Frontier Distillation
    out_kl = tmp_path / "out_kl"
    cmd_kl = [
        sys.executable, str(train_script),
        "--tier", "fast",
        "--init-ckpt", str(ema_best),
        "--data", sp["train_bin"],
        "--anchor-data", sp["train_bin"],
        "--anchor-l11-data", sp["train_bin"],
        "--anchor-mix-ratio", "0.45",
        "--kl-ref-weight", "0.05",
        "--val-data", sp["val_bin"],
        "--out-dir", str(out_kl),
        "--epochs", "1",
        "--batch-size", "8",
        "--max-steps", "1",
        "--device", "cpu",
        "--no-amp",
        "--no-triton",
        "--num-workers", "0",
    ]
    res_kl = subprocess.run(cmd_kl, env=env, capture_output=True, text=True, check=False)
    assert res_kl.returncode == 0, f"KL anchor fine-tune failed:\n{res_kl.stderr}"
    assert (out_kl / "ema_best.pt").exists()

    out_kd = tmp_path / "out_distill"
    cmd_kd = [
        sys.executable, str(train_script),
        "--tier", "fast",
        "--teacher-ckpt", str(ema_best),
        "--data", sp["train_bin"],
        "--val-data", sp["val_bin"],
        "--out-dir", str(out_kd),
        "--epochs", "1",
        "--batch-size", "8",
        "--max-steps", "1",
        "--use-keldysh-ladder",
        "--device", "cpu",
        "--no-amp",
        "--no-triton",
        "--num-workers", "0",
    ]
    res_kd = subprocess.run(cmd_kd, env=env, capture_output=True, text=True, check=False)
    assert res_kd.returncode == 0, f"Distillation mode failed:\n{res_kd.stderr}"
    assert (out_kd / "ema_best.pt").exists()


# ---------------------------------------------------------------------------
# 9. 6-Hour 4x H100 Orchestrator `--dry-run` Verification
# ---------------------------------------------------------------------------


def test_orchestrator_dry_run_five_phases_and_time_budget(tmp_path: Path) -> None:
    orch_script = _ROOT / "scripts" / "run_tier3_4xh100_6hr.py"
    out_dir = tmp_path / "dry_run_out"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable, str(orch_script),
        "--dry-run",
        "--total-hours", "6.0",
        "--num-gpus", "4",
        "--tier", "xl",
        "--enable-frontier-distill",
        "--enable-xot-book",
        "--out-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Orchestrator --dry-run failed:\n{res.stderr}"

    plan = json.loads((out_dir / "tier3_dry_run_plan.json").read_text(encoding="utf-8"))
    phases = plan["phases"]
    assert len(phases) == 5
    assert [p["phase_id"] for p in phases] == [
        "phase1_mmap_pack",
        "phase2_pretrain_xl",
        "phase3_rl_flywheel",
        "phase4_distill_tune_book",
        "phase5_championship_gauntlet",
    ]
    # Verify realistic 6-hour budget: 5 + 35 + 240 + 20 + 60 = 360 min
    assert [p["budget_minutes"] for p in phases] == [5.0, 35.0, 240.0, 20.0, 60.0]
    assert sum(float(p["budget_minutes"]) for p in phases) <= 360.0 + 1e-4

    p2_flat = " ".join(phases[1]["commands"][0])
    assert "--nproc_per_node=4" in p2_flat and "--epochs 4" in p2_flat

    p3_all = " ".join(" ".join(c) for c in phases[2]["commands"])
    assert "--selfplay-exact-empties 20" in p3_all and "sliding_replay_manifest.json" in p3_all

    p4_all = " ".join(" ".join(c) for c in phases[3]["commands"])
    assert "--worker-spsa" in p4_all and "--teacher-ckpt" in p4_all and "--worker-book" in p4_all

    p5_all = " ".join(" ".join(c) for c in phases[4]["commands"])
    assert "edax:21" in p5_all and "egaroucid:1s" in p5_all and "--gauntlet-exact-empties 22" in p5_all


# ---------------------------------------------------------------------------
# 10. Full Live 5-Phase End-to-End CPU `--smoke` Execution (ZERO Crashes!)
# ---------------------------------------------------------------------------


def test_orchestrator_end_to_end_smoke_all_five_phases_cpu(tmp_path: Path) -> None:
    orch_script = _ROOT / "scripts" / "run_tier3_4xh100_6hr.py"
    out_dir = tmp_path / "smoke_out"
    mmap_dir = tmp_path / "smoke_mmap"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    cmd = [
        sys.executable, str(orch_script),
        "--smoke",
        "--device", "cpu",
        "--num-gpus", "1",
        "--out-dir", str(out_dir),
        "--mmap-dir", str(mmap_dir),
    ]
    smoke_log = tmp_path / "smoke.log"
    with open(smoke_log, "w", encoding="utf-8") as log_fh:
        res = subprocess.run(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, check=False)
    log_txt = smoke_log.read_text(encoding="utf-8", errors="ignore")
    assert res.returncode == 0, f"5-phase --smoke failed (rc={res.returncode}):\n{log_txt}"

    summary_path = out_dir / "tier3_6hr_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    phases = summary["phases"]
    assert phases["phase1_mmap_pack"]["status"] == "completed_smoke"
    assert phases["phase2_pretrain_xl"]["status"] == "completed"
    assert phases["phase3_rl_flywheel"]["status"] == "completed"
    assert phases["phase3_rl_flywheel"]["generations_completed"] == 1
    assert "score" in phases["phase3_rl_flywheel"]["generations"][0]["gate"]
    assert phases["phase4_distill_tune_book"]["status"] == "completed"
    assert phases["phase4_distill_tune_book"]["spsa_rc"] == 0
    assert phases["phase4_distill_tune_book"]["book_rc"] == 0
    assert Path(phases["phase4_distill_tune_book"]["xot_book_npz"]).exists()
    assert phases["phase5_championship_gauntlet"]["status"] == "completed"
    p5_res = phases["phase5_championship_gauntlet"]["results"]
    assert len(p5_res) == 1 and p5_res[0]["status"] == "completed" and p5_res[0]["games"] == 2


# ---------------------------------------------------------------------------
# 11. `launch_4xh100_tier3.sh` LF Line Endings & Bash Syntax Check
# ---------------------------------------------------------------------------


def test_launch_script_lf_endings_and_syntax() -> None:
    sh_path = _ROOT / "scripts" / "launch_4xh100_tier3.sh"
    assert sh_path.exists()
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "launch_4xh100_tier3.sh contains CRLF (\\r) bytes; must be pure Unix LF!"

    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "--with-egaroucid" in text
    assert "Egaroucid_Train_Data.zip" in text
    assert "Egaroucid_Train_Data_v0002_0.zip" in text
    assert "run_tier3_4xh100_6hr.py" in text

    bash_bin = shutil.which("bash")
    if bash_bin is not None:
        chk = subprocess.run([bash_bin, "-n"], input=raw, capture_output=True, check=False)
        out_txt = (chk.stdout + chk.stderr).decode("utf-8", errors="ignore")
        if "Windows Subsystem for Linux has no installed distributions" not in out_txt:
            assert chk.returncode == 0, f"bash -n syntax error:\n{out_txt}"
