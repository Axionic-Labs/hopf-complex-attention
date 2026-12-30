"""Fast end-to-end integration tests for training losses, gradient flow, overfit sanity,
and 1-ply / 2-ply (Keldysh-MPC) neural search paired XOT mini-matches.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils.data import DataLoader

from othello_hopf.data import (
    OthelloBatchCollator,
    generate_xot_dataset,
    split_dataset_by_game,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss
from othello_hopf.models import (
    HopfConfig,
    HopfOthelloNet,
    IsoFlopResNet,
    ResNetConfig,
)
from othello_hopf.search import (
    CppPVSPlayer,
    NeuralOthelloPlayer,
    play_paired_xot_match,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_diverse_grad_batch() -> dict[str, torch.Tensor]:
    """Construct a small deterministic batch containing corners/stable discs (both P & O),
    a genuine forced-pass board, midgame boards, and valid legal masks + policy targets.
    """
    boards: list[tuple[int, int]] = [
        (bb.INITIAL_P, bb.INITIAL_O),
        # Position with both P-stable (a1, b1) and O-stable (h8, g8) corner anchors
        (
            (1 << bb.str_to_sq("a1"))
            | (1 << bb.str_to_sq("b1"))
            | (1 << bb.str_to_sq("d4"))
            | (1 << bb.str_to_sq("e5")),
            (1 << bb.str_to_sq("h8"))
            | (1 << bb.str_to_sq("g8"))
            | (1 << bb.str_to_sq("e4"))
            | (1 << bb.str_to_sq("d5")),
        ),
        # Genuine Othello forced-pass position: P at b2 has 0 legal moves while O at a1 can play c3
        (1 << bb.str_to_sq("b2"), 1 << bb.str_to_sq("a1")),
    ]
    # Add 6 midgame positions from deterministic rollout
    P, O = bb.INITIAL_P, bb.INITIAL_O
    for step in range(18):
        ml = bb.legal_moves_list(P, O)
        if not ml:
            P, O = O, P
            continue
        sq = ml[step % len(ml)]
        P, O = bb.apply_move(P, O, sq)
        if step >= 12:
            boards.append((P, O))

    Ps = [p for p, _ in boards]
    Os = [o for _, o in boards]
    x_sp_np, x_gl_np = extract_features_batch(Ps, Os)

    n = len(boards)
    legal_mask = torch.zeros((n, 65), dtype=torch.bool)
    policy_target = torch.full((n,), -100, dtype=torch.long)
    disc_target = torch.linspace(-18.0, 18.0, steps=n, dtype=torch.float32)

    for i, (p_bb, o_bb) in enumerate(boards):
        ml = bb.legal_moves_list(p_bb, o_bb)
        if ml:
            for sq in ml:
                legal_mask[i, sq] = True
            policy_target[i] = ml[0]
        else:
            legal_mask[i, 64] = True
            policy_target[i] = 64

    return {
        "spatial": torch.from_numpy(x_sp_np),
        "global": torch.from_numpy(x_gl_np),
        "disc_target": disc_target,
        "policy_target": policy_target,
        "legal_mask": legal_mask,
    }


# ---------------------------------------------------------------------------
# 1. KeldyshFreeEnergyLoss Finite Gradients to Every Trainable Parameter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_kind", ["hopf", "resnet"])
def test_keldysh_free_energy_finite_gradients_all_params(model_kind: str) -> None:
    torch.manual_seed(42)
    batch = _build_diverse_grad_batch()
    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig())

    if model_kind == "hopf":
        model: torch.nn.Module = HopfOthelloNet(
            HopfConfig(spinor_channels=4, num_stages=2, stage_hidden=24, phase_head_hidden=24)
        )
    else:
        model = IsoFlopResNet(
            ResNetConfig(channels=24, num_blocks=2, phase_head_hidden=24)
        )

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Step 1 (at exact zero-init): every trainable param must get a non-None, strictly finite gradient
    optimizer.zero_grad(set_to_none=True)
    out = model(batch["spatial"], batch["global"])
    loss, metrics = criterion(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Parameter {name} received grad=None on step 1"
        assert torch.isfinite(param.grad).all(), f"Parameter {name} received non-finite gradient on step 1"

    optimizer.step()

    # Run 2 more steps so zero-init Keldysh stages & Z2 soliton wake up and propagate non-zero grads
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["spatial"], batch["global"])
        loss, _ = criterion(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
        assert torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, f"Parameter {name} received grad=None after wake-up"
            assert torch.isfinite(param.grad).all(), f"Parameter {name} received non-finite grad after wake-up"
        optimizer.step()

    # Final check: no core module is dead/disconnected after wake-up.
    # Under strict legal_mask, pass (index 64) is mutually exclusive with squares (0..63), so
    # `policy_pass` and the uniform scalar shift `policy_sq.bias` are softmax-invariant (finite 0.0 grad);
    # every other parameter must receive strictly non-zero finite gradient!
    optimizer.zero_grad(set_to_none=True)
    out = model(batch["spatial"], batch["global"])
    loss, _ = criterion(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
    loss.backward()

    def _is_masked_policy_shift_param(param_name: str) -> bool:
        return "policy_pass" in param_name or param_name.endswith("policy_sq.bias")

    zero_core = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad
        and not _is_masked_policy_shift_param(name)
        and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert not zero_core, f"Dead/zero-gradient parameters after wake-up in {model_kind}: {zero_core}"

    # Verify policy_pass and policy_sq.bias are also wired cleanly into autograd when unmasked
    optimizer.zero_grad(set_to_none=True)
    out_unmasked = model(batch["spatial"], batch["global"])
    loss_unmasked, _ = criterion(out_unmasked, batch["disc_target"], batch["policy_target"], legal_mask=None)
    loss_unmasked.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and _is_masked_policy_shift_param(name):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max().item() > 0.0, f"{name} is disconnected even without legal_mask"


# ---------------------------------------------------------------------------
# 2. Short 5-Step Overfit Sanity Check on Generated XOT Batch
# ---------------------------------------------------------------------------

def test_five_step_overfit_sanity_on_generated_xot_batch() -> None:
    torch.manual_seed(7)
    ds = generate_xot_dataset(
        num_games=4,
        search_depth=1,
        exact_empties=4,
        seed=7,
    )
    assert len(ds) >= 16

    # Also sanity-check zero-leakage game-ID splitting
    tr_ds, va_ds = split_dataset_by_game(ds, val_frac=0.25, seed=7)
    assert len(tr_ds) > 0 and len(va_ds) > 0
    assert set(tr_ds.game_id.tolist()).isdisjoint(set(va_ds.game_id.tolist()))

    collator = OthelloBatchCollator(augment_d4=False, seed=7)
    loader = DataLoader(tr_ds, batch_size=min(32, len(tr_ds)), shuffle=False, collate_fn=collator)
    batch = next(iter(loader))

    # Strict collator batch key contract
    required_keys = {"spatial", "global", "disc_target", "policy_target", "legal_mask", "hardness"}
    assert required_keys == set(batch.keys())

    model = HopfOthelloNet(
        HopfConfig(spinor_channels=4, num_stages=2, stage_hidden=24, phase_head_hidden=24)
    )
    model.train()
    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

    x_sp = batch["spatial"]
    x_gl = batch["global"]
    disc_t = batch["disc_target"].float()
    pol_t = batch["policy_target"].long()
    legal_m = batch["legal_mask"].bool()

    losses: list[float] = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        out = model(x_sp, x_gl)
        loss, _ = criterion(out, disc_t, pol_t, legal_m)
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    # Loss after 5 gradient updates must decrease cleanly
    assert losses[-1] < losses[0], f"5-step overfit failed to decrease loss: {losses}"


# ---------------------------------------------------------------------------
# 3. 1-Ply & 2-Ply (Keldysh-MPC) Neural Search + Paired XOT Mini-Match
# ---------------------------------------------------------------------------

def test_neural_player_1ply_2ply_mpc_legality_and_paired_xot_minimatch() -> None:
    torch.manual_seed(99)
    device = torch.device("cpu")
    model = HopfOthelloNet(
        HopfConfig(spinor_channels=4, num_stages=2, stage_hidden=24, phase_head_hidden=24)
    )
    model.eval()

    player_1ply = NeuralOthelloPlayer(
        model,
        name="Hopf-1ply",
        depth=1,
        device=device,
        use_keldysh_mpc=False,
        use_amp=False,
    )
    player_2ply_mpc = NeuralOthelloPlayer(
        model,
        name="Hopf-2ply-MPC",
        depth=2,
        device=device,
        use_keldysh_mpc=True,
        mpc_stage=1,
        mpc_margin=3.0,
        use_amp=False,
    )
    assert player_2ply_mpc._supports_keldysh_mpc is True
    pvs_opp = CppPVSPlayer(depth=1)

    # 2 deterministic balanced 8-ply openings -> 4 games per paired mini-match (fast on CPU)
    openings = generate_balanced_xot_openings(num_openings=2, ply=8, seed=42, eval_depth=0)
    assert len(openings) == 2

    # 1. Verify strictly legal moves on opening & midgame positions
    test_boards = [(bb.INITIAL_P, bb.INITIAL_O)] + [(op.P, op.O) for op in openings]
    for P, O in test_boards:
        legal = set(bb.legal_moves_list(P, O))
        for player in (player_1ply, player_2ply_mpc, pvs_opp):
            mv = player.select_move(P, O)
            if legal:
                assert mv in legal, f"{player.name} returned illegal move {mv}; legal={sorted(legal)}"
            else:
                assert mv == -1, f"{player.name} failed to pass when no legal moves exist"

    # 2. Complete paired XOT mini-matches against CppPVSPlayer(depth=1)
    player_1ply.reset_stats()
    player_2ply_mpc.reset_stats()

    res_1ply = play_paired_xot_match(player_1ply, pvs_opp, openings=openings)
    res_2ply = play_paired_xot_match(player_2ply_mpc, pvs_opp, openings=openings)

    for res in (res_1ply, res_2ply):
        assert res.num_openings == 2
        assert res.total_games == 4
        assert res.wins_a + res.draws + res.losses_a == 4
        assert 0.0 <= res.score_rate_a <= 1.0
        assert math.isfinite(res.elo_diff_a)
        assert math.isfinite(res.elo_ci95_low) and math.isfinite(res.elo_ci95_high)
        assert len(res.game_disc_diffs_a) == 4

    assert player_1ply.stats.positions_searched > 0
    assert player_2ply_mpc.stats.positions_searched > 0
    assert player_2ply_mpc.stats.leaves_total > 0
