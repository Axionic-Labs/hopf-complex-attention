"""Local Experiments 2 & 3: Cross-Domain Othello+Go -> Formal Math Transfer & T=1..6 Length Extrapolation.

Scientifically tests TWO core meta-reasoning hypotheses on local RTX 4050 GPU (~10-12 min):
  1. **Cross-Domain Positive Transfer (Exp 3):**
     Pretrain ONE shared `HopfMetaCore` (D_c=48, L=3, H=6, max_latent_steps=3) on real 98.6K
     Othello positions (`data/xot_overnight_2k_d6_e15.npz`) + fast C++20 9x9 Go states, then
     transfer ONLY `self.core` to unseen Formal Mathematical Equational Proofs (`EquationalProofEnv`).
     Compares 4 strictly matched models under identical Math step budget:
       (A) `HopfMeta-Scratch`              (Complex CTC recurrent core, Math-only)
       (B) `HopfMeta-Transfer-Finetune`    (Othello+Go pretrained core -> fine-tuned on Math)
       (C) `HopfMeta-Transfer-FrozenCore`  (Othello+Go core 100% FROZEN; only Math adapter trained!)
       (D) `BrokenLimit-Meta-Scratch`      (Phase-collapsed real Softmax `eta=0` recurrent core)
  2. **System-2 Test-Time Recurrent Extrapolation (Exp 2):**
     All models train ONLY on short `2-3`-step proofs with `T <= 3`.
     We evaluate ZERO-SHOT on harder Out-of-Distribution `4-6`-step unseen theorems while sweeping
     test-time latent depth `T = 1, 2, 3, 4, 5, 6` (without retraining!), measuring:
       - Tactic Top-1 accuracy & Policy CE vs T
       - Full multi-step theorem proof solve rate (pure neural greedy AND 16-sim `UniversalMetaSearch`, oracle OFF!)
       - ACT Halting Gate calibration (does adaptive T spend MORE steps on 4-6 step OOD proofs than 2-step ID proofs?)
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

from othello_hopf.data.dataset import load_npz_dataset, split_dataset_by_game
from othello_hopf.game.features import extract_features_batch
from othello_hopf.go.board import GoBoardAdapter
from othello_hopf.math_env import EquationalProofEnv, MATH_ACTION_SPACE
from othello_hopf.meta.universal_meta_search import UniversalMetaSearch, UniversalMetaSearchConfig
from othello_hopf.models.universal_meta_core import (
    UniversalMetaCoreConfig,
    UniversalMultiDomainMetaNet,
)


def _build_math_dataset(
    rng: random.Random,
    n_target: int,
    min_steps: int,
    max_steps: int,
    exclude_keys: set[str],
    max_bfs_nodes: int = 500,
) -> list[tuple[EquationalProofEnv, int, float, int]]:
    """Generate strictly deduplicated, exact-BFS-verified algebraic theorems (env, opt_act, val, true_depth)."""
    out: list[tuple[EquationalProofEnv, int, float, int]] = []
    attempts = 0
    while len(out) < n_target and attempts < n_target * 15:
        attempts += 1
        env = EquationalProofEnv.random_theorem(
            seed=rng.randint(0, 10**9), min_steps=min_steps, max_steps=max_steps
        )
        key = f"{env.expr.pretty()}=={env.goal.pretty()}"
        if key in exclude_keys:
            continue
        sol = env.exact_verify_action_and_value(max_bfs_nodes=max_bfs_nodes)
        if sol is not None and sol[0] >= 0:
            # Verify true shortest proof length by walking the oracle greedily
            probe = env.clone()
            d = 0
            while not probe.is_proved() and d < 10:
                s = probe.exact_verify_action_and_value(max_bfs_nodes=max_bfs_nodes)
                if s is None or s[0] < 0:
                    d = -1
                    break
                probe.step(s[0])
                d += 1
            if min_steps <= d <= max_steps:
                exclude_keys.add(key)
                out.append((env, int(sol[0]), 1.0, d))
    return out


def _sample_go9_batch(adapter: GoBoardAdapter, rng: random.Random, batch_size: int) -> dict[str, torch.Tensor]:
    states = []
    scores, wdls, pols, owns = [], [], [], []
    for _ in range(batch_size):
        st = adapter.initial_state()
        n_plies = rng.randint(8, 44)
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
        sc = float(max(-64.0, min(64.0, adapter.terminal_reward(st))))
        own = adapter.tromp_taylor_ownership(st)
        states.append(st)
        scores.append(sc)
        wdls.append(2 if sc > 0 else (0 if sc < 0 else 1))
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


def _cache_math_inputs(
    examples: list[tuple[EquationalProofEnv, int, float, int]],
    device: torch.device,
) -> list[tuple[EquationalProofEnv, Any, list[int], int, float, int]]:
    """Pre-encode UniversalGraphInput once on GPU (avoids recomputing Python BFS every step!)."""
    cached = []
    for env, target_act, target_v, depth in examples:
        u_in = env.encode_universal()
        u_in.node_features = u_in.node_features.to(device)
        u_in.rel_geom = u_in.rel_geom.to(device)
        u_in.dirichlet_mask = u_in.dirichlet_mask.to(device)
        u_in.dirichlet_sign = u_in.dirichlet_sign.to(device)
        u_in.global_features = u_in.global_features.to(device)
        u_in.meta_context = u_in.meta_context.to(device)
        if u_in.node_mask is not None:
            u_in.node_mask = u_in.node_mask.to(device)
        cached.append((env, u_in, env.legal_actions(), target_act, target_v, depth))
    return cached


def _train_math(
    name: str,
    model: UniversalMultiDomainMetaNet,
    train_cached: list[tuple[EquationalProofEnv, Any, list[int], int, float, int]],
    val_id_cached: list[tuple[EquationalProofEnv, Any, list[int], int, float, int]],
    val_ood_cached: list[tuple[EquationalProofEnv, Any, list[int], int, float, int]],
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    max_latent_steps: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    curve: list[dict[str, float]] = []
    t0 = time.perf_counter()
    checkpoints = {5, 10, 20, 40, 80, steps}
    for step in range(1, steps + 1):
        model.train()
        batch = [rng.choice(train_cached) for _ in range(batch_size)]
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)

        t_horizon = rng.randint(1, max_latent_steps) if step % 3 == 0 else max_latent_steps
        for _, u_in, legal, target_act, target_v, _ in batch:
            out = model.forward_universal(u_in, max_steps=t_horizon)
            mask = torch.full((1, MATH_ACTION_SPACE), -1e9, device=device)
            mask[0, legal] = 0.0
            pol_loss = F.cross_entropy(
                out.policy_logits.float() + mask,
                torch.tensor([target_act], dtype=torch.long, device=device),
            )
            val_loss = F.mse_loss(out.value_mean.float(), torch.tensor([target_v], device=device))
            ponder = 0.005 * out.ponder_cost if out.ponder_cost is not None else 0.0
            total_loss = total_loss + (pol_loss + 0.3 * val_loss + ponder) / float(len(batch))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step in checkpoints:
            ev_id = _eval_tactic_metrics(model, val_id_cached, device, fixed_T=max_latent_steps)
            ev_ood = _eval_tactic_metrics(model, val_ood_cached, device, fixed_T=max_latent_steps)
            curve.append(
                {
                    "step": step,
                    "loss": round(float(total_loss.item()), 4),
                    "id_top1": ev_id["top1_acc"],
                    "id_ce": ev_id["policy_ce"],
                    "ood_top1": ev_ood["top1_acc"],
                    "ood_ce": ev_ood["policy_ce"],
                }
            )
            print(
                f"  [{name:26s}] step={step:3d}/{steps} | loss={total_loss.item():.4f} | "
                f"ID={ev_id['top1_acc']*100:.1f}% (CE={ev_id['policy_ce']:.3f}) | "
                f"OOD={ev_ood['top1_acc']*100:.1f}% (CE={ev_ood['policy_ce']:.3f})",
                flush=True,
            )

    return {
        "train_sec": round(time.perf_counter() - t0, 1),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "learning_curve": curve,
    }


@torch.no_grad()
def _eval_tactic_metrics(
    model: UniversalMultiDomainMetaNet,
    cached_examples: list[tuple[EquationalProofEnv, Any, list[int], int, float, int]],
    device: torch.device,
    fixed_T: int | None = None,
    adaptive: bool = False,
) -> dict[str, float]:
    model.eval()
    correct = 0
    ce_sum = 0.0
    steps_sum = 0.0
    n = max(1, len(cached_examples))

    for _, u_in, legal, target_act, _, _ in cached_examples:
        if adaptive:
            out = model.forward_universal(u_in, max_steps=6, min_steps=1, halt_threshold=0.80)
        else:
            T = int(fixed_T if fixed_T is not None else 3)
            out = model.forward_universal(u_in, max_steps=T, min_steps=T, halt_threshold=1.01)

        mask = torch.full((MATH_ACTION_SPACE,), -1e9, device=device)
        mask[legal] = 0.0
        masked = out.policy_logits[0].float() + mask
        pred = int(masked.argmax().item())
        if pred == target_act:
            correct += 1
        ce_sum += float(
            F.cross_entropy(masked.unsqueeze(0), torch.tensor([target_act], dtype=torch.long, device=device)).item()
        )
        steps_sum += float(out.latent_steps_used)

    return {
        "top1_acc": round(correct / float(n), 4),
        "policy_ce": round(ce_sum / float(n), 4),
        "mean_T": round(steps_sum / float(n), 3),
    }


@torch.no_grad()
def _eval_full_proof_solve_rate(
    model: UniversalMultiDomainMetaNet,
    examples: list[tuple[EquationalProofEnv, int, float, int]],
    device: torch.device,
    fixed_T: int,
    use_mcts: bool = False,
    max_eval: int = 60,
) -> dict[str, float]:
    """Evaluate real end-to-end multi-step theorem proving with exact BFS oracle DISABLED!"""
    model.eval()
    subset = examples[:max_eval]
    solved = 0
    total_steps = 0
    search = (
        UniversalMetaSearch(
            model,
            UniversalMetaSearchConfig(
                base_sims=16,
                min_sims=12,
                max_sims=24,
                min_latent_steps=fixed_T,
                max_latent_steps=fixed_T,
                halt_threshold=1.01,
                use_exact_verifier=False,
                single_player_max=True,
            ),
            device=device,
        )
        if use_mcts
        else None
    )

    for env0, _, _, true_d in subset:
        env = env0.clone()
        step_cap = max(8, true_d + 4)
        steps = 0
        seen = {env.expr}
        while not env.is_terminal() and steps < step_cap:
            legal = env.legal_actions()
            if not legal:
                break
            if search is not None:
                tr = search.select_action(env)
                act = tr.selected_action
            else:
                u_in = env.encode_universal()
                u_in.node_features = u_in.node_features.to(device)
                u_in.rel_geom = u_in.rel_geom.to(device)
                u_in.dirichlet_mask = u_in.dirichlet_mask.to(device)
                u_in.dirichlet_sign = u_in.dirichlet_sign.to(device)
                u_in.global_features = u_in.global_features.to(device)
                u_in.meta_context = u_in.meta_context.to(device)
                if u_in.node_mask is not None:
                    u_in.node_mask = u_in.node_mask.to(device)
                out = model.forward_universal(u_in, max_steps=fixed_T, min_steps=fixed_T, halt_threshold=1.01)
                mask = torch.full((MATH_ACTION_SPACE,), -1e9, device=device)
                mask[legal] = 0.0
                # Pick highest-probability non-cycling tactic when possible
                order = torch.argsort(out.policy_logits[0].float() + mask, descending=True).tolist()
                act = legal[0]
                for cand in order:
                    if cand not in legal:
                        continue
                    p_env = env.clone()
                    p_env.step(cand)
                    if p_env.expr not in seen:
                        act = cand
                        break
            env.step(act)
            seen.add(env.expr)
            steps += 1
        if env.is_proved():
            solved += 1
            total_steps += steps

    return {
        "solve_rate": round(solved / float(max(1, len(subset))), 4),
        "solved_count": solved,
        "evaluated": len(subset),
        "avg_steps_when_solved": round(total_steps / float(max(1, solved)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Exp 2+3: Cross-Domain Othello+Go -> Math Transfer & T=1..6 Extrapolation.")
    ap.add_argument("--data", type=str, default="data/xot_overnight_2k_d6_e15.npz")
    ap.add_argument("--pretrain-steps", type=int, default=250)
    ap.add_argument("--math-steps", type=int, default=200)
    ap.add_argument("--complex-dim", type=int, default=48)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/local_track2_experiments/exp23_meta_transfer")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== Exp 2+3: Cross-Domain Transfer & T=1..6 Length Extrapolation | device={device} ===", flush=True)

    # 1. Build strictly disjoint Formal Math splits (ID: 2-3 steps, OOD: 4-6 steps!)
    used_keys: set[str] = set()
    print("Generating exact-BFS-verified Formal Math theorem splits (zero overlap)...", flush=True)
    math_train = _build_math_dataset(rng, 450, min_steps=2, max_steps=3, exclude_keys=used_keys)
    math_val_id = _build_math_dataset(rng, 100, min_steps=2, max_steps=3, exclude_keys=used_keys)
    math_val_ood = _build_math_dataset(rng, 100, min_steps=4, max_steps=6, exclude_keys=used_keys, max_bfs_nodes=900)
    print(f"Math splits ready: train(2-3 step)={len(math_train)}, val_ID(2-3)={len(math_val_id)}, val_OOD(4-6)={len(math_val_ood)}", flush=True)
    math_train_c = _cache_math_inputs(math_train, device)
    math_val_id_c = _cache_math_inputs(math_val_id, device)
    math_val_ood_c = _cache_math_inputs(math_val_ood, device)

    # 2. Pretrain Shared HopfMetaCore on Real 98.6K Othello + Real 9x9 Go
    cfg_complex = UniversalMetaCoreConfig(
        complex_dim=args.complex_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_latent_steps=3,
        force_real_softmax=False,
    )
    cfg_real = UniversalMetaCoreConfig(
        complex_dim=args.complex_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_latent_steps=3,
        force_real_softmax=True,
    )

    print(f"\n[Stage 1] Pretraining shared HopfMetaCore on real Othello ({args.data}) + 9x9 Go ({args.pretrain_steps} steps)...", flush=True)
    oth_ds = load_npz_dataset(args.data)
    oth_train, _ = split_dataset_by_game(oth_ds, val_frac=0.15, seed=args.seed)
    go_adapter = GoBoardAdapter(board_size=9)

    game_model = UniversalMultiDomainMetaNet(cfg_complex).to(device)
    opt_g = torch.optim.AdamW(game_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.pretrain_steps, eta_min=1e-4)

    n_oth = len(oth_train)
    g_losses = []
    t_pre = time.perf_counter()
    for step in range(1, args.pretrain_steps + 1):
        game_model.train()
        opt_g.zero_grad(set_to_none=True)

        # Real Othello batch (B=32)
        idxs = np.random.randint(0, n_oth, size=32)
        sp_np, gl_np = extract_features_batch(oth_train.P[idxs], oth_train.O[idxs])
        y_disc = torch.from_numpy(oth_train.disc_target[idxs]).to(device)
        pt_oth = torch.from_numpy(oth_train.best_move[idxs].astype(np.int64)).to(device)
        wdl_oth = torch.where(y_disc < -0.5, 0, torch.where(y_disc > 0.5, 2, 1)).long()

        o_out = game_model.forward_othello(
            torch.from_numpy(sp_np).to(device), torch.from_numpy(gl_np).to(device), max_steps=3
        )
        valid_p = (pt_oth >= 0) & (pt_oth < 65)
        o_pol_loss = (
            F.cross_entropy(o_out.policy_logits[valid_p], pt_oth[valid_p])
            if valid_p.any()
            else torch.tensor(0.0, device=device)
        )
        o_loss = (
            F.smooth_l1_loss(o_out.value_mean, y_disc, beta=2.0) / 16.0
            + 0.5 * F.cross_entropy(o_out.wdl_logits, wdl_oth)
            + 0.5 * o_pol_loss
            + 0.005 * o_out.ponder_cost
        )

        # Real 9x9 Go batch (B=8, every 2 steps for speed)
        if step % 2 == 1:
            gb = _sample_go9_batch(go_adapter, rng, batch_size=8)
            g_out = game_model.forward_go(
                gb["x_spatial"].to(device),
                gb["x_global"].to(device),
                dirichlet_mask=gb["bc_mask"].to(device),
                max_steps=3,
            )
            g_loss = (
                F.smooth_l1_loss(g_out.value_mean, gb["score"].to(device), beta=2.0) / 16.0
                + 0.5 * F.cross_entropy(g_out.wdl_logits, gb["wdl"].to(device))
                + 0.25 * F.mse_loss(torch.tanh(g_out.ownership_logits), gb["ownership"].to(device))
                + 0.005 * g_out.ponder_cost
            )
            loss = o_loss + 0.5 * g_loss
        else:
            loss = o_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(game_model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()
        g_losses.append(float(loss.item()))
        if step in (1, 50, 125, args.pretrain_steps):
            print(f"  [Game Pretrain] step={step:3d}/{args.pretrain_steps} | loss={loss.item():.4f}", flush=True)

    shared_game_core = game_model.export_shared_core_state()
    pretrain_sec = round(time.perf_counter() - t_pre, 1)

    # 3. Train 4 Strictly Controlled Math Models (identical train_examples, math_steps, seed!)
    print(f"\n[Stage 2] Training 4 controlled Math models ({args.math_steps} steps each on 2-3 step proofs)...", flush=True)
    models: dict[str, UniversalMultiDomainMetaNet] = {}
    train_logs: dict[str, Any] = {}

    # A. Scratch Complex HopfMetaCore
    torch.manual_seed(args.seed + 10)
    m_scratch = UniversalMultiDomainMetaNet(cfg_complex).to(device)
    train_logs["HopfMeta-Scratch"] = _train_math(
        "HopfMeta-Scratch", m_scratch, math_train_c, math_val_id_c, math_val_ood_c, args.math_steps, 8, 1.5e-3, device, 3, args.seed + 1
    )
    models["HopfMeta-Scratch"] = m_scratch

    # B. Othello+Go -> Math Transfer (Fine-tuned shared core)
    torch.manual_seed(args.seed + 10)
    m_ft = UniversalMultiDomainMetaNet(cfg_complex).to(device)
    m_ft.load_shared_core_state(shared_game_core, freeze_core=False)
    train_logs["HopfMeta-Transfer-FT"] = _train_math(
        "HopfMeta-Transfer-FT", m_ft, math_train_c, math_val_id_c, math_val_ood_c, args.math_steps, 8, 1.5e-3, device, 3, args.seed + 1
    )
    models["HopfMeta-Transfer-FT"] = m_ft

    # C. Othello+Go -> Math Transfer (100% FROZEN shared core — zero-shot reasoning representation probe!)
    torch.manual_seed(args.seed + 10)
    m_frozen = UniversalMultiDomainMetaNet(cfg_complex).to(device)
    m_frozen.load_shared_core_state(shared_game_core, freeze_core=True)
    train_logs["HopfMeta-Transfer-Frozen"] = _train_math(
        "HopfMeta-Transfer-Frozen", m_frozen, math_train_c, math_val_id_c, math_val_ood_c, args.math_steps, 8, 2.5e-3, device, 3, args.seed + 1
    )
    models["HopfMeta-Transfer-Frozen"] = m_frozen

    # D. Broken-Limit Real-Softmax Recurrent Baseline (eta = 0, Math-Scratch)
    torch.manual_seed(args.seed + 10)
    m_real = UniversalMultiDomainMetaNet(cfg_real).to(device)
    train_logs["BrokenLimit-Real-Scratch"] = _train_math(
        "BrokenLimit-Real-Scratch", m_real, math_train_c, math_val_id_c, math_val_ood_c, args.math_steps, 8, 1.5e-3, device, 3, args.seed + 1
    )
    models["BrokenLimit-Real-Scratch"] = m_real

    # 4. Evaluate All 4 Models across Test-Time Recurrent Depth T = 1, 2, 3, 4, 5, 6 on ID (2-3) & OOD (4-6)!
    print("\n[Stage 3] Evaluating ID (2-3 step) & OOD (4-6 step) generalization across T = 1..6 + Full Proof Solve Rate...", flush=True)
    eval_summary: dict[str, Any] = {}
    for m_name, mdl in models.items():
        t_sweep_id: dict[str, Any] = {}
        t_sweep_ood: dict[str, Any] = {}
        for T in (1, 2, 3, 4, 5, 6):
            t_sweep_id[f"T={T}"] = _eval_tactic_metrics(mdl, math_val_id_c, device, fixed_T=T)
            t_sweep_ood[f"T={T}"] = _eval_tactic_metrics(mdl, math_val_ood_c, device, fixed_T=T)

        act_id = _eval_tactic_metrics(mdl, math_val_id_c, device, adaptive=True)
        act_ood = _eval_tactic_metrics(mdl, math_val_ood_c, device, adaptive=True)

        # Full end-to-end theorem proving with oracle OFF (Greedy T=1 vs Greedy T=3 vs Greedy T=5 + 16-sim MetaSearch T=3)
        solve_id_t1 = _eval_full_proof_solve_rate(mdl, math_val_id, device, fixed_T=1, use_mcts=False, max_eval=60)
        solve_id_t3 = _eval_full_proof_solve_rate(mdl, math_val_id, device, fixed_T=3, use_mcts=False, max_eval=60)
        solve_ood_t1 = _eval_full_proof_solve_rate(mdl, math_val_ood, device, fixed_T=1, use_mcts=False, max_eval=60)
        solve_ood_t3 = _eval_full_proof_solve_rate(mdl, math_val_ood, device, fixed_T=3, use_mcts=False, max_eval=60)
        solve_ood_t5 = _eval_full_proof_solve_rate(mdl, math_val_ood, device, fixed_T=5, use_mcts=False, max_eval=60)
        solve_ood_mcts = _eval_full_proof_solve_rate(mdl, math_val_ood, device, fixed_T=3, use_mcts=True, max_eval=30)

        eval_summary[m_name] = {
            "train_info": train_logs[m_name],
            "recur_alpha_learned": [round(float(torch.tanh(a).item()), 4) for a in mdl.core.recur_alpha],
            "id_t_sweep": t_sweep_id,
            "ood_t_sweep": t_sweep_ood,
            "act_adaptive_id": act_id,
            "act_adaptive_ood": act_ood,
            "full_proof_solve_id_T1": solve_id_t1,
            "full_proof_solve_id_T3": solve_id_t3,
            "full_proof_solve_ood_T1": solve_ood_t1,
            "full_proof_solve_ood_T3": solve_ood_t3,
            "full_proof_solve_ood_T5": solve_ood_t5,
            "full_proof_solve_ood_MetaSearch16": solve_ood_mcts,
        }
        print(
            f"  [{m_name:24s}] ID T1/T3/T5={t_sweep_id['T=1']['top1_acc']*100:.1f}/{t_sweep_id['T=3']['top1_acc']*100:.1f}/{t_sweep_id['T=5']['top1_acc']*100:.1f}% | "
            f"OOD(4-6) T1/T3/T5={t_sweep_ood['T=1']['top1_acc']*100:.1f}/{t_sweep_ood['T=3']['top1_acc']*100:.1f}/{t_sweep_ood['T=5']['top1_acc']*100:.1f}% | "
            f"OOD Solve(Greedy T1/T3/T5)={solve_ood_t1['solve_rate']*100:.1f}/{solve_ood_t3['solve_rate']*100:.1f}/{solve_ood_t5['solve_rate']*100:.1f}% | "
            f"OOD MetaSearch16={solve_ood_mcts['solve_rate']*100:.1f}% | ACT T(ID/OOD)={act_id['mean_T']:.2f}/{act_ood['mean_T']:.2f}",
            flush=True,
        )

    report = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "config": asdict(cfg_complex),
        "shared_core_param_fraction": round(game_model.core_parameter_fraction(), 4),
        "core_params": int(sum(p.numel() for p in game_model.core.parameters())),
        "total_params": int(sum(p.numel() for p in game_model.parameters())),
        "pretrain": {
            "steps": args.pretrain_steps,
            "sec": pretrain_sec,
            "loss_start": round(g_losses[0], 4),
            "loss_end": round(g_losses[-1], 4),
        },
        "splits": {
            "math_train_2_3": len(math_train),
            "math_val_id_2_3": len(math_val_id),
            "math_val_ood_4_6": len(math_val_ood),
        },
        "models": eval_summary,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp23_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Exp 2+3 results to {out_dir / 'exp23_results.json'} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
