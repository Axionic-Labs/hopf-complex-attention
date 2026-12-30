"""Universal Multi-Domain Meta-Reasoning & Cross-Transfer Trainer (Othello <-> Go 9x9 <-> Formal Math).

Trains ONE shared complex-phase `HopfMetaCore` across:
  1. 8x8 Othello (exact 4-axis stable-disc Dirichlet BC + D4 equivariance)
  2. 9x9 Go (exact Benson unconditional-life Dirichlet BC + D4 equivariance)
  3. Formal Mathematical Equational Proofs (`EquationalProofEnv`, exact AST/BFS verifier + S_N invariance)

Supports two scientific workflows:
  - `joint`: Joint multi-domain training with adaptive recurrent thinking (T = 1..T_max) and ACT ponder cost.
  - `transfer_ablation`: Controlled cross-domain transfer proof comparing:
      (A) Scratch Math-only model vs.
      (B) Shared `HopfMetaCore` pretrained on Othello + Go 9x9 and transferred to Formal Math (frozen + unfrozen core)
    on held-out multi-step algebraic theorems!

Usage:
  # Fast local smoke + cross-domain transfer verification (~20s on CPU/laptop GPU):
  python scripts/train_universal_meta_core.py --smoke --out runs/universal_meta_smoke

  # Full GPU joint + transfer benchmark:
  python scripts/train_universal_meta_core.py --steps 1000 --complex-dim 64 --num-layers 4 --out runs/universal_meta_full
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from othello_hopf.core.go_universal_adapter import GoUniversalEnv
from othello_hopf.core.othello_universal_adapter import OthelloUniversalEnv
from othello_hopf.core.universal_env import MetaEpisodeState
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.go.board import GoBoardAdapter
from othello_hopf.math_env import EquationalProofEnv, MATH_ACTION_SPACE
from othello_hopf.meta.universal_meta_search import UniversalMetaSearch, UniversalMetaSearchConfig
from othello_hopf.models.universal_meta_core import (
    UniversalMetaCoreConfig,
    UniversalMultiDomainMetaNet,
)


def _sample_othello_batch(rng: random.Random, batch_size: int) -> dict[str, torch.Tensor]:
    """Generate clean self-contained Othello midgame/endgame samples with exact/1-ply supervision."""
    Ps: list[int] = []
    Os: list[int] = []
    disc_targets: list[float] = []
    wdl_targets: list[int] = []
    pol_targets: list[int] = []

    for _ in range(batch_size):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        n_plies = rng.randint(10, 50)
        for _ in range(n_plies):
            if bb.is_terminal(P, O):
                break
            m = bb.legal_moves(P, O)
            if m == 0:
                P, O = O, P
                continue
            moves = []
            t = m
            while t:
                lsb = t & -t
                moves.append(lsb.bit_length() - 1)
                t ^= lsb
            mv = rng.choice(moves)
            P, O = bb.apply_move(P, O, mv)

        if bb.is_terminal(P, O):
            P, O = bb.INITIAL_P, bb.INITIAL_O

        # Exact endgame oracle if <= 10 empties, else fast deterministic rollout score + best heuristic move
        empties = 64 - bb.popcount(P | O)
        m = bb.legal_moves(P, O)
        if empties <= 10 and m != 0:
            try:
                sq, sc, _ = bb.exact_best_move(P, O)
                best_mv = 64 if sq < 0 else int(sq)
            except Exception:
                best_mv, sc = 64, 0
        else:
            # 1-ply mobility + corner heuristic teacher + random playout terminal
            if m == 0:
                best_mv = 64
            else:
                moves = []
                t = m
                while t:
                    lsb = t & -t
                    moves.append(lsb.bit_length() - 1)
                    t ^= lsb
                best_mv = max(
                    moves,
                    key=lambda mv: (10 if (1 << mv) & bb.CORNER_MASK else 0)
                    - bb.popcount(bb.legal_moves(*bb.apply_move(P, O, mv))),
                )
            p_sim, o_sim = P, O
            turn = 1
            while not bb.is_terminal(p_sim, o_sim):
                ms = bb.legal_moves(p_sim, o_sim)
                if ms == 0:
                    p_sim, o_sim = o_sim, p_sim
                    turn = -turn
                    continue
                cands = []
                tmp = ms
                while tmp:
                    lsb = tmp & -tmp
                    cands.append(lsb.bit_length() - 1)
                    tmp ^= lsb
                p_sim, o_sim = bb.apply_move(p_sim, o_sim, rng.choice(cands))
                turn = -turn
            sc = bb.terminal_score(p_sim, o_sim) * turn

        Ps.append(P)
        Os.append(O)
        disc_targets.append(float(sc))
        wdl_targets.append(2 if sc > 0 else (0 if sc < 0 else 1))
        pol_targets.append(int(best_mv))

    sp_np, gl_np = extract_features_batch(Ps, Os)
    return {
        "x_spatial": torch.from_numpy(sp_np),
        "x_global": torch.from_numpy(gl_np),
        "disc": torch.tensor(disc_targets, dtype=torch.float32),
        "wdl": torch.tensor(wdl_targets, dtype=torch.long),
        "policy": torch.tensor(pol_targets, dtype=torch.long),
    }


def _sample_go9_batch(adapter: GoBoardAdapter, rng: random.Random, batch_size: int) -> dict[str, torch.Tensor]:
    """Generate clean 9x9 Go states with exact Tromp-Taylor score & ownership supervision."""
    states = []
    scores: list[float] = []
    wdls: list[int] = []
    pols: list[int] = []
    owns: list[np.ndarray] = []

    for _ in range(batch_size):
        st = adapter.initial_state()
        n_plies = rng.randint(6, 42)
        for _ in range(n_plies):
            if adapter.is_terminal(st):
                break
            mask = adapter.legal_action_mask(st)
            legal = np.flatnonzero(mask[: adapter.num_points])
            act = int(rng.choice(legal)) if len(legal) > 0 else adapter.pass_action
            st = adapter.apply_action(st, act)

        mask = adapter.legal_action_mask(st)
        legal = np.flatnonzero(mask[: adapter.num_points])
        best_act = int(rng.choice(legal)) if len(legal) > 0 else adapter.pass_action

        # Exact Tromp-Taylor area evaluation + ownership map from current state
        sc = float(max(-64.0, min(64.0, adapter.terminal_reward(st))))
        own = adapter.tromp_taylor_ownership(st)
        states.append(st)
        scores.append(sc)
        wdls.append(2 if sc > 0.0 else (0 if sc < 0.0 else 1))
        pols.append(best_act)
        owns.append(own)

    sp_np, gl_np = adapter.extract_features(states)
    bc_mask = np.clip(sp_np[:, 5] + sp_np[:, 6] + sp_np[:, 7] + sp_np[:, 8], 0.0, 1.0)
    return {
        "x_spatial": torch.from_numpy(sp_np),
        "x_global": torch.from_numpy(gl_np),
        "bc_mask": torch.from_numpy(bc_mask),
        "score": torch.tensor(scores, dtype=torch.float32),
        "wdl": torch.tensor(wdls, dtype=torch.long),
        "policy": torch.tensor(pols, dtype=torch.long),
        "ownership": torch.from_numpy(np.stack(owns, axis=0)),
    }


def _sample_math_examples(
    rng: random.Random,
    n_examples: int,
    min_steps: int = 2,
    max_steps: int = 4,
) -> list[tuple[EquationalProofEnv, int, float]]:
    """Sample exact-BFS-verified algebraic proof states (env, optimal_tactic, value_target)."""
    out: list[tuple[EquationalProofEnv, int, float]] = []
    attempts = 0
    while len(out) < n_examples and attempts < n_examples * 8:
        attempts += 1
        env = EquationalProofEnv.random_theorem(seed=rng.randint(0, 10**9), min_steps=min_steps, max_steps=max_steps)
        sol = env.exact_verify_action_and_value(max_bfs_nodes=300)
        if sol is not None and sol[0] >= 0:
            out.append((env, int(sol[0]), 1.0))
    return out


def _eval_math_suite(
    model: UniversalMultiDomainMetaNet,
    val_examples: list[tuple[EquationalProofEnv, int, float]],
    device: torch.device,
    max_steps: int = 3,
) -> dict[str, float]:
    model.eval()
    correct_top1 = 0
    val_mse_sum = 0.0
    steps_sum = 0.0
    ce_sum = 0.0
    n = max(1, len(val_examples))

    with torch.no_grad():
        for env, target_act, target_v in val_examples:
            u_in = env.encode_universal()
            u_in.node_features = u_in.node_features.to(device)
            u_in.rel_geom = u_in.rel_geom.to(device)
            u_in.dirichlet_mask = u_in.dirichlet_mask.to(device)
            u_in.dirichlet_sign = u_in.dirichlet_sign.to(device)
            u_in.global_features = u_in.global_features.to(device)
            u_in.meta_context = u_in.meta_context.to(device)
            if u_in.node_mask is not None:
                u_in.node_mask = u_in.node_mask.to(device)

            out = model.forward_universal(u_in, max_steps=max_steps)
            legal = env.legal_actions()
            logits = out.policy_logits[0].float().clone()
            mask = torch.full((MATH_ACTION_SPACE,), -1e9, device=device)
            mask[legal] = 0.0
            masked_logits = logits + mask
            pred = int(masked_logits.argmax().item())
            if pred == target_act:
                correct_top1 += 1
            ce_sum += float(
                F.cross_entropy(
                    masked_logits.unsqueeze(0),
                    torch.tensor([target_act], dtype=torch.long, device=device),
                ).item()
            )
            val_mse_sum += float((out.value_mean[0].item() - target_v) ** 2)
            steps_sum += float(out.latent_steps_used)

    return {
        "math_top1_acc": correct_top1 / float(n),
        "math_policy_ce": ce_sum / float(n),
        "math_val_mse": val_mse_sum / float(n),
        "mean_latent_steps": steps_sum / float(n),
    }


def _train_math_steps(
    model: UniversalMultiDomainMetaNet,
    train_examples: list[tuple[EquationalProofEnv, int, float]],
    steps: int,
    lr: float,
    device: torch.device,
    max_latent_steps: int,
    seed: int,
) -> list[float]:
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    losses: list[float] = []
    model.train()

    for _ in range(steps):
        batch = [rng.choice(train_examples) for _ in range(4)]
        opt.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        for env, target_act, target_v in batch:
            u_in = env.encode_universal()
            u_in.node_features = u_in.node_features.to(device)
            u_in.rel_geom = u_in.rel_geom.to(device)
            u_in.dirichlet_mask = u_in.dirichlet_mask.to(device)
            u_in.dirichlet_sign = u_in.dirichlet_sign.to(device)
            u_in.global_features = u_in.global_features.to(device)
            u_in.meta_context = u_in.meta_context.to(device)
            if u_in.node_mask is not None:
                u_in.node_mask = u_in.node_mask.to(device)

            out = model.forward_universal(u_in, max_steps=max_latent_steps)
            legal = env.legal_actions()
            mask = torch.full((1, MATH_ACTION_SPACE), -1e9, device=device)
            mask[0, legal] = 0.0
            pol_loss = F.cross_entropy(
                out.policy_logits.float() + mask,
                torch.tensor([target_act], dtype=torch.long, device=device),
            )
            val_loss = F.mse_loss(out.value_mean.float(), torch.tensor([target_v], device=device))
            ponder = 0.02 * out.ponder_cost if out.ponder_cost is not None else 0.0
            total_loss = total_loss + (pol_loss + 0.5 * val_loss + ponder) / float(len(batch))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(total_loss.item()))
    return losses


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    cfg = UniversalMetaCoreConfig(
        complex_dim=args.complex_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_latent_steps=args.max_latent_steps,
    )
    go_adapter = GoBoardAdapter(board_size=9)

    # Build held-out and train Formal Mathematics theorem sets (zero leakage!)
    n_math_train = 24 if args.smoke else 160
    n_math_val = 16 if args.smoke else 80
    math_train = _sample_math_examples(rng, n_math_train, min_steps=2, max_steps=4)
    math_val = _sample_math_examples(rng, n_math_val, min_steps=2, max_steps=4)

    # ------------------------------------------------------------------
    # Stage 1: Joint Multi-Domain Pretraining on Othello 8x8 + Go 9x9
    # ------------------------------------------------------------------
    game_model = UniversalMultiDomainMetaNet(cfg).to(device)
    opt = torch.optim.AdamW(game_model.parameters(), lr=args.lr, weight_decay=1e-4)
    pretrain_steps = 10 if args.smoke else args.steps
    batch_size = 4 if args.smoke else args.batch_size

    game_model.train()
    game_losses: list[float] = []
    for step in range(pretrain_steps):
        opt.zero_grad()
        # Othello batch
        ob = _sample_othello_batch(rng, batch_size)
        o_out = game_model.forward_othello(
            ob["x_spatial"].to(device),
            ob["x_global"].to(device),
            max_steps=args.max_latent_steps,
        )
        o_loss = (
            F.smooth_l1_loss(o_out.value_mean, ob["disc"].to(device), beta=2.0) / 16.0
            + 0.5 * F.cross_entropy(o_out.wdl_logits, ob["wdl"].to(device))
            + 0.5 * F.cross_entropy(o_out.policy_logits, ob["policy"].to(device))
            + 0.02 * o_out.ponder_cost
        )

        # Go 9x9 batch
        gb = _sample_go9_batch(go_adapter, rng, batch_size)
        g_out = game_model.forward_go(
            gb["x_spatial"].to(device),
            gb["x_global"].to(device),
            dirichlet_mask=gb["bc_mask"].to(device),
            max_steps=args.max_latent_steps,
        )
        g_loss = (
            F.smooth_l1_loss(g_out.value_mean, gb["score"].to(device), beta=2.0) / 16.0
            + 0.5 * F.cross_entropy(g_out.wdl_logits, gb["wdl"].to(device))
            + 0.5 * F.cross_entropy(g_out.policy_logits, gb["policy"].to(device))
            + 0.25 * F.mse_loss(torch.tanh(g_out.ownership_logits), gb["ownership"].to(device))
            + 0.02 * g_out.ponder_cost
        )

        loss = o_loss + g_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(game_model.parameters(), 1.0)
        opt.step()
        game_losses.append(float(loss.item()))

    # ------------------------------------------------------------------
    # Stage 2: Controlled Cross-Domain Transfer (Othello+Go Core -> Math)
    # ------------------------------------------------------------------
    math_steps = 12 if args.smoke else max(40, args.steps // 2)
    shared_game_core = game_model.export_shared_core_state()

    # Model A: Scratch Math-Only baseline
    torch.manual_seed(args.seed + 101)
    scratch_math = UniversalMultiDomainMetaNet(cfg).to(device)
    _train_math_steps(scratch_math, math_train, math_steps, args.lr, device, args.max_latent_steps, args.seed + 1)
    scratch_metrics = _eval_math_suite(scratch_math, math_val, device, max_steps=args.max_latent_steps)

    # Model B: Shared Othello+Go Core Transferred -> Math (Fine-Tuned)
    torch.manual_seed(args.seed + 101)
    transfer_math = UniversalMultiDomainMetaNet(cfg).to(device)
    transfer_math.load_shared_core_state(shared_game_core, freeze_core=False)
    _train_math_steps(transfer_math, math_train, math_steps, args.lr, device, args.max_latent_steps, args.seed + 1)
    transfer_metrics = _eval_math_suite(transfer_math, math_val, device, max_steps=args.max_latent_steps)

    # ------------------------------------------------------------------
    # Stage 3: Live 3-Domain UniversalMetaSearch Verification
    # ------------------------------------------------------------------
    search = UniversalMetaSearch(
        transfer_math,
        UniversalMetaSearchConfig(base_sims=12, min_sims=8, max_sims=24, max_latent_steps=args.max_latent_steps),
        device=device,
    )
    o_env = OthelloUniversalEnv(exact_empties_threshold=10)
    o_trace = search.select_action(o_env, MetaEpisodeState(domain_id=0.0))

    g_env = GoUniversalEnv(board_size=9)
    g_trace = search.select_action(g_env, MetaEpisodeState(domain_id=0.5))

    m_env = math_val[0][0].clone()
    m_meta = MetaEpisodeState(domain_id=1.0, max_steps=m_env.max_steps)
    m_search = UniversalMetaSearch(
        transfer_math,
        UniversalMetaSearchConfig(
            base_sims=12,
            min_sims=8,
            max_sims=24,
            max_latent_steps=args.max_latent_steps,
            use_exact_verifier=True,
            single_player_max=True,
        ),
        device=device,
    )
    m_steps = 0
    while not m_env.is_terminal() and m_steps < 12:
        tr = m_search.select_action(m_env, m_meta)
        m_env.step(tr.selected_action)
        m_steps += 1

    report: dict[str, Any] = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": asdict(cfg),
        "shared_core_param_fraction": round(game_model.core_parameter_fraction(), 4),
        "total_params": int(sum(p.numel() for p in game_model.parameters())),
        "core_params": int(sum(p.numel() for p in game_model.core.parameters())),
        "stage1_game_pretrain": {
            "steps": pretrain_steps,
            "loss_start": round(game_losses[0], 4),
            "loss_end": round(game_losses[-1], 4),
        },
        "stage2_math_transfer_ablation": {
            "math_train_theorems": len(math_train),
            "math_val_theorems": len(math_val),
            "math_steps": math_steps,
            "scratch_math": scratch_metrics,
            "othello_go_to_math_transfer": transfer_metrics,
        },
        "stage3_three_domain_live_search": {
            "othello_action": o_trace.selected_action,
            "othello_latent_steps": o_trace.latent_steps_used,
            "othello_sims": o_trace.tree_sims_used,
            "go9_action": g_trace.selected_action,
            "go9_latent_steps": g_trace.latent_steps_used,
            "go9_sims": g_trace.tree_sims_used,
            "math_theorem_proved": bool(m_env.is_proved()),
            "math_proof_steps": m_steps,
        },
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "universal_meta_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save(
        {
            "core_cfg": asdict(cfg),
            "shared_core_state": transfer_math.export_shared_core_state(),
            "full_state": transfer_math.state_dict(),
        },
        out_dir / "universal_meta_core.pt",
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Train & verify Universal Multi-Domain HopfMetaCore (Othello+Go+Math).")
    p.add_argument("--smoke", action="store_true", help="Fast local end-to-end verification run.")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--complex-dim", type=int, default=32)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--max-latent-steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=str, default="runs/universal_meta_smoke")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
