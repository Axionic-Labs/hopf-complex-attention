"""Unit & smoke tests for Stage-2 Egaroucid L17/L11 fast streaming ingestion and Heavy Iso-FLOP models."""

from __future__ import annotations

import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from othello_hopf.bench import profile_model
from othello_hopf.data import (
    IGNORE_INDEX,
    concat_datasets,
    load_egaroucid_l17_from_zip,
    load_egaroucid_transcripts_from_zip,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.evolution.arch_evo import verify_d4_equivariance
from run_stage2_egaroucid_scale import (
    build_hopf_v5_heavy_cfg,
    build_stage2_models,
    train_stage2_model,
)


def _board_to_str(P: int, O: int) -> str:
    chars = []
    for sq in range(64):
        b = 1 << sq
        if P & b:
            chars.append("X")
        elif O & b:
            chars.append("O")
        else:
            chars.append("-")
    return "".join(chars)


def _play_random_complete_game(rng: random.Random) -> tuple[str, float]:
    P, O = bb.INITIAL_P, bb.INITIAL_O
    black_turn = True
    moves: list[str] = []
    while True:
        lm = bb.legal_moves_list(P, O)
        if not lm:
            if bb.legal_moves(O, P) == 0:
                break
            P, O = O, P
            black_turn = not black_turn
            continue
        sq = rng.choice(lm)
        moves.append(bb.sq_to_str(sq))
        P, O = bb.apply_move(P, O, sq)
        black_turn = not black_turn
    term_stm = float(bb.terminal_score(P, O))
    final_black = term_stm if black_turn else -term_stm
    return "".join(moves), final_black


def test_egaroucid_l17_and_l11_zip_importers(tmp_path: Path) -> None:
    rng = random.Random(123)

    # 1. Synthetic Egaroucid L17 board+score zip
    l17_zip = tmp_path / "Egaroucid_Train_Data.zip"
    l17_lines: list[str] = []
    for _ in range(80):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        for _ in range(rng.randint(8, 30)):
            lm = bb.legal_moves_list(P, O)
            if not lm:
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(lm))
        sc = rng.randint(-20, 20)
        l17_lines.append(f"{_board_to_str(P, O)} {sc}")
    with zipfile.ZipFile(l17_zip, "w") as zf:
        zf.writestr("0000001.txt", "\n".join(l17_lines))

    ds_l17 = load_egaroucid_l17_from_zip(l17_zip, num_positions=64, seed=42, verbose=False)
    assert len(ds_l17) > 0
    assert (ds_l17.best_move == IGNORE_INDEX).all()
    assert np.all((ds_l17.P & ds_l17.O) == 0)

    # 2. Synthetic Egaroucid v0002 N-folder transcript zip
    tr_zip = tmp_path / "Egaroucid_Train_Data_v0002_0.zip"
    g_n10 = [_play_random_complete_game(rng)[0] for _ in range(12)]
    g_n16 = [_play_random_complete_game(rng)[0] for _ in range(12)]
    with zipfile.ZipFile(tr_zip, "w") as zf:
        zf.writestr("v0002/10/0000000.txt", "\n".join(g_n10))
        zf.writestr("v0002/16/0000000.txt", "\n".join(g_n16))

    ds_l11 = load_egaroucid_transcripts_from_zip(
        tr_zip,
        num_games=20,
        max_positions=1000,
        allowed_random_folders=(10, 16),
        workers=1,
        seed=42,
        verbose=False,
    )
    assert len(ds_l11) > 100
    assert (ds_l11.best_move >= 0).all()
    # Every recorded position from N>=10 must have <= 50 empties (initial 60 - >=10 moves)
    occ_counts = np.array([(int(p) | int(o)).bit_count() for p, o in zip(ds_l11.P, ds_l11.O)])
    assert int((64 - occ_counts).max()) <= 50

    merged = concat_datasets([ds_l17, ds_l11])
    assert len(merged) == len(ds_l17) + len(ds_l11)
    assert len(np.unique(merged.game_id)) == len(np.unique(ds_l17.game_id)) + len(np.unique(ds_l11.game_id))


def test_stage2_heavy_isoflop_parity_d4_and_smoke_train(tmp_path: Path) -> None:
    roster = build_stage2_models(include_tier1=True, include_z2=True)
    by_key = {k: (mt, lbl, cfg, m) for k, mt, lbl, cfg, m in roster}

    p_hopf = profile_model(by_key["hopf_v5_heavy"][3])
    p_rope = profile_model(by_key["rope_transformer_heavy"][3])
    p_res = profile_model(by_key["iso_flop_resnet_heavy"][3])
    assert p_rope.total_macs >= p_hopf.total_macs
    assert p_res.total_macs >= p_hopf.total_macs
    assert p_hopf.params < 0.55 * p_rope.params

    # Exact float32 D4 equivariance on HopfV5-Heavy
    d4_res = verify_d4_equivariance(by_key["hopf_v5_heavy"][3].eval())
    assert d4_res["passed"], f"HopfV5-Heavy failed D4 check: {d4_res}"

    # 1-epoch smoke train of Tier-1 on tiny synthetic Egaroucid batch (verifies EMA + FreeEnergy + dual eval)
    rng = random.Random(7)
    tr_zip = tmp_path / "tiny_tr.zip"
    games = [_play_random_complete_game(rng)[0] for _ in range(8)]
    with zipfile.ZipFile(tr_zip, "w") as zf:
        zf.writestr("v0002/10/0000000.txt", "\n".join(games))
    ds = load_egaroucid_transcripts_from_zip(tr_zip, num_games=8, max_positions=256, allowed_random_folders=(10,), workers=1, verbose=False)

    t1_mt, t1_lbl, t1_cfg, t1_model = by_key["hopf_v5_pruned_t1"]
    ckpt_p = tmp_path / "t1_best.pt"
    res = train_stage2_model(
        key="hopf_v5_pruned_t1",
        model_type=t1_mt,
        label=t1_lbl,
        cfg=t1_cfg,
        model=t1_model,
        train_ds=ds,
        val_l17_ds=ds,
        val_l11_ds=ds,
        epochs=1,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-4,
        num_workers=0,
        ema_decay=0.99,
        seed=42,
        device=torch.device("cpu"),
        use_amp=False,
        ckpt_path=ckpt_p,
    )
    assert ckpt_p.exists()
    assert np.isfinite(res["best_l17"]["mae_overall"])
    assert np.isfinite(res["best_l11"]["policy_top1_acc"])
