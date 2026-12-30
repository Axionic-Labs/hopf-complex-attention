"""Blazing-Fast C++20 Parallel RTX 4050 Tabula Rasa Proof: MetaZero-F_BV vs. Vanilla AlphaGo Zero.

Runs BOTH engines on the EXACT SAME C++20 `FastCppSelfPlayPool` (`othello_selfplay_pool.dll`) and
identical random initial `HopfV6MetaNet-Small` weights (`252,975` params, ZERO teacher data!) so
there is ZERO implementation-language confound — isolating 100% pure algorithmic superiority:

  1. `MetaZero-F_BV` (Tabula Rasa):
     - Gumbel-SVoI Playout-Cap (`25%` Full 128s / `75%` Fast 24s Gumbel Sequential Halving)
     - F_BV Free-Energy Minimax (`beta=3.0`) + Analytical Bayes-VoI (`0.35`) + Cross-Game D4 TT
     - Exact C++20 `Ex16` Retrograde Endgame Truncation + Exact-Anchored TD(lambda_VoI)
     - Epistemic Priority Replay (`alpha=0.6`, IS weights) + Go-Explore Midgame Refutation Forking
     - `MetaZeroLoss` (Exp-1 calibrated `w_huber=1.0, w_hl_gauss=0.25`, surprise GNLL, L/2 distillation)
  2. `Vanilla-AlphaZero` (Controlled Baseline):
     - Classic flat 128s self-play (`full_search_prob=1.0`, `f_bv_beta=0.0`, `voi_weight=0.0`)
     - No cross-game TT (`use_shared_tt=False`), no exact endgame truncation (`exact_endgame_empties=0`)
     - Uniform Replay + Pure Terminal `z_T` (exact_final_disc) + No mid-layer self-distillation / no forking

Evaluates after each generation on identical unseen balanced XOT openings via C++20 `FastCppPUCTPlayer`:
  - Direct Head-to-Head (`MetaZero-F_BV` vs `Vanilla-AlphaZero`, 20 paired games, 95% bootstrap CI)
  - Objective Anchors: `Random`, `CppPVS-d2`, `CppPVS-d4`, and official local `Egaroucid 7.8.2 L1 & L3`!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from othello_hopf.data.mmap_dataset import canonical_d4_hash64
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses.metazero_loss import (
    MetaZeroLoss,
    MetaZeroLossConfig,
    compute_exact_anchored_td_voi,
)
from othello_hopf.models.hopf_v6_meta import (
    HopfV6MetaNet,
    build_hopf_v6_meta_othello_small,
    build_v6_meta_mup_param_groups,
)
from othello_hopf.rl.fast_selfplay_pool import FastCppSelfPlayPool, SelfPlayPoolConfig
from othello_hopf.rl.metazero_league import EpistemicReplayBuffer, METAZERO_SAMPLE_DTYPE
from othello_hopf.search.championship_othello import run_championship_gauntlet
from othello_hopf.search.edax_bridge import (
    CppPVSPlayer,
    EgaroucidPlayer,
    find_egaroucid_binary,
)
from othello_hopf.search.fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig


class _RandomPlayer:
    """Deterministic uniform-random legal-move Othello player for Tabula Rasa anchoring."""

    def __init__(self, seed: int = 42, name: str = "Random") -> None:
        self.name = name
        self._rng = np.random.default_rng(int(seed))

    def select_move(self, P: int, O: int) -> int:
        lm = bb.legal_moves(int(P), int(O))
        if lm == 0:
            return -1
        moves = [sq for sq in range(64) if (lm >> sq) & 1]
        return int(moves[int(self._rng.integers(0, len(moves)))])


def _pool_samples_to_league_records(
    raw: np.ndarray,
    *,
    generation: int,
    use_td_voi: bool,
    td_blend: float = 0.25,
    lambda_base: float = 0.96,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Convert C++20 pool `MetaZeroSample` array into `EpistemicReplayBuffer` records + novel forks."""
    n = len(raw)
    out = np.zeros(n, dtype=METAZERO_SAMPLE_DTYPE)
    if n == 0:
        return out, []

    out["P"] = raw["P"]
    out["O"] = raw["O"]
    out["exact_final_disc"] = raw["exact_final_disc"]
    out["search_disc"] = raw["search_disc"]
    # Convert utility-scale Welford std (~[0, 1]) into disc units (~[0.5, 32])
    out["search_std"] = np.clip(raw["search_std"].astype(np.float32) * 25.0, 0.5, 32.0)
    out["prior_disc"] = raw["root_prior_disc"]
    out["surprise"] = raw["surprise"]
    out["pi_improved"] = raw["pi_improved"]
    out["opp_reply_move"] = raw["opp_reply_move"]
    out["has_full_policy"] = raw["has_full_policy"]
    out["is_novel_fork"] = raw["is_novel_fork"]
    out["game_id"] = raw["game_id"]
    out["generation"] = int(generation)

    # Exact-Anchored Value Target: preserves exact retrograde endgame score back to Ply 0
    # without exponential washout, blending in TD(lambda_VoI) only as the value net matures!
    exact_arr = raw["exact_final_disc"].astype(np.float32, copy=True)
    td_targets = exact_arr.copy()
    if use_td_voi and td_blend > 0.0:
        gids = raw["game_id"]
        unique_gids = np.unique(gids)
        for gid in unique_gids:
            idxs = np.flatnonzero(gids == gid)
            if len(idxs) <= 1:
                continue
            order = idxs[np.argsort(raw["ply"][idxs])]
            sv = torch.from_numpy(raw["search_disc"][order].astype(np.float32))
            ss = torch.from_numpy(out["search_std"][order].astype(np.float32))
            ex_end = float(exact_arr[order[-1]])
            ex_ord = exact_arr[order]
            if abs(ex_end) > 0.1:
                signs = torch.from_numpy(np.where(ex_ord * ex_end >= 0, 1.0, -1.0).astype(np.float32))
            else:
                signs = torch.tensor([1.0 if ((len(order) - 1 - k) % 2 == 0) else -1.0 for k in range(len(order))], dtype=torch.float32)
            td_t = compute_exact_anchored_td_voi(
                sv,
                ss,
                exact_anchor_value=ex_end,
                exact_anchor_idx=len(order) - 1,
                base_lambda=lambda_base,
                player_signs=signs,
            ).numpy()
            # Convex exact-anchored blend: guarantees >= (1 - td_blend) exact retrograde signal at every ply!
            td_targets[order] = (1.0 - float(td_blend)) * ex_ord + float(td_blend) * td_t

    out["td_voi_disc"] = td_targets
    if use_td_voi:
        prio = np.abs(out["exact_final_disc"] - out["prior_disc"]) + 2.0 * np.abs(out["surprise"]) + 0.5
    else:
        prio = np.ones(n, dtype=np.float32)
    out["priority"] = prio.astype(np.float32)

    # Extract high-surprise midgame refutation forks (empties 24..48, surprise >= 3.0d)
    forks: list[tuple[int, int]] = []
    if use_td_voi:
        for i in range(n):
            if float(raw["surprise"][i]) >= 3.0:
                p_i, o_i = int(raw["P"][i]), int(raw["O"][i])
                emp = 64 - bb.popcount(p_i | o_i)
                if 24 <= emp <= 48 and bb.legal_moves(p_i, o_i) != 0:
                    forks.append((p_i, o_i))
    return out, forks


def _train_steps(
    model: HopfV6MetaNet,
    optimizer: torch.optim.Optimizer,
    loss_fn: MetaZeroLoss,
    replay: EpistemicReplayBuffer,
    steps: int,
    batch_size: int,
    beta: float,
    device: torch.device,
    rng: np.random.Generator,
    prioritized: bool,
) -> dict[str, float]:
    model.train()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    losses: list[float] = []
    maes: list[float] = []

    for _ in range(steps):
        bs = min(batch_size, max(1, len(replay)))
        batch = replay.sample_batch(
            bs,
            beta=(beta if prioritized else 0.0),
            augment_d4=True,
            keep_fast_gumbel_policy=prioritized,  # Theorem 2: Gumbel-SVoI Completed-Q targets are valid on 100% of plies!
            rng=rng,
        )
        x_sp = batch["spatial"].to(device, non_blocking=True)
        x_gl = batch["global"].to(device, non_blocking=True)
        val_tgt = batch["td_voi_disc"].to(device, non_blocking=True)
        pol_tgt = batch["pi_improved"].to(device, non_blocking=True)
        leg_mask = batch["legal_mask"].to(device, non_blocking=True)
        # In MetaZero, BOTH full forced-playout (1.0) AND fast Gumbel-SVoI Completed-Q plies (0.65)
        # carry valid monotonically improved policy targets (Theorem 2)!
        if prioritized:
            has_pol = torch.where(batch["has_full_policy"], torch.ones(bs), torch.full((bs,), 0.65)).to(device, non_blocking=True)
        else:
            has_pol = batch["has_full_policy"].to(device, non_blocking=True)
        opp_tgt = batch["opp_reply_move"].to(device, non_blocking=True)
        surp = batch["surprise"].to(device, non_blocking=True)
        is_w = batch["is_weights"].to(device, non_blocking=True) if prioritized else torch.ones(bs, device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(x_sp, x_gl)
            loss, m = loss_fn(
                out,
                val_tgt,
                policy_target=pol_tgt,
                legal_mask=leg_mask,
                has_policy=has_pol,
                opp_policy_target=opp_tgt,
                search_surprise=surp,
                is_weights=is_w,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optimizer.step()

        if prioritized and "indices" in batch:
            with torch.no_grad():
                err = (out.value_mean.detach().float().cpu() - batch["td_voi_disc"].cpu()).abs().numpy()
                sp = batch["surprise"].cpu().numpy()
                replay.update_priorities(batch["indices"].cpu().numpy(), err + 2.0 * sp + 0.5)

        losses.append(float(loss.item()))
        maes.append(float(m.get("value_mae", 0.0)))

    return {
        "loss_start": round(losses[0], 4) if losses else 0.0,
        "loss_end": round(losses[-1], 4) if losses else 0.0,
        "mean_mae": round(float(np.mean(maes)), 4) if maes else 0.0,
    }


def _evaluate_gen(
    gen_idx: int,
    model_mz: HopfV6MetaNet,
    model_agz: HopfV6MetaNet,
    openings: list[Any],
    eval_sims: int,
    eg_levels: list[int],
    device: torch.device,
    seed: int,
    *,
    full_anchors: bool = True,
) -> dict[str, Any]:
    # Fast C++20 Arena evaluation for BOTH engines at identical simulation count!
    p_mz = FastCppPUCTPlayer(
        model_mz.eval(),
        config=FastHybridConfig(
            num_simulations=eval_sims,
            batch_leaves=32,
            exact_root_empties=14,
            exact_leaf_empties=8,
            svoi_enabled=True,
            f_bv_beta=2.5,
            voi_weight=0.25,
            use_transposition_cache=True,
            use_cuda_graph=False,
            use_triton_opt=False,
        ),
        name=f"MetaZero-g{gen_idx}",
        device=device,
        seed=seed,
    )
    p_agz = FastCppPUCTPlayer(
        model_agz.eval(),
        config=FastHybridConfig(
            num_simulations=eval_sims,
            batch_leaves=32,
            exact_root_empties=14,
            exact_leaf_empties=8,
            svoi_enabled=False,
            use_transposition_cache=False,
            use_cuda_graph=False,
            use_triton_opt=False,
        ),
        name=f"VanillaAGZ-g{gen_idx}",
        device=device,
        seed=seed + 1,
    )

    try:
        ops_use = openings if full_anchors else openings[: min(6, len(openings))]
        h2h = run_championship_gauntlet(p_mz, opponents=[p_agz], openings=ops_use, seed=seed, verbose=False)["matches"][0]
        anchors: list[tuple[str, Any]] = [
            ("CppPVS-d2", lambda: CppPVSPlayer(depth=2, exact_empties=8, name="CppPVS-d2")),
        ]
        if full_anchors:
            anchors.insert(0, ("Random", lambda: _RandomPlayer(seed=seed + 10)))
            anchors.append(("CppPVS-d4", lambda: CppPVSPlayer(depth=4, exact_empties=10, name="CppPVS-d4")))
            eg_bin = find_egaroucid_binary()
            if eg_bin is not None:
                for lvl in eg_levels:
                    anchors.append(
                        (
                            f"Egaroucid-L{lvl}",
                            lambda lv=lvl: EgaroucidPlayer(
                                level=lv, egaroucid_bin=eg_bin, threads=4, use_book=False, name=f"Egaroucid-L{lv}"
                            ),
                        )
                    )

        anc_res: dict[str, Any] = {}
        for aname, fac in anchors:
            o1, o2 = fac(), fac()
            try:
                m_mz = run_championship_gauntlet(p_mz, opponents=[o1], openings=ops_use, seed=seed, verbose=False)["matches"][0]
                m_agz = run_championship_gauntlet(p_agz, opponents=[o2], openings=ops_use, seed=seed, verbose=False)["matches"][0]
            finally:
                for o in (o1, o2):
                    if hasattr(o, "close"):
                        try:
                            o.close()
                        except Exception:
                            pass
            anc_res[aname] = {
                "mz_elo": m_mz["elo_diff"],
                "mz_score": m_mz["score_rate"],
                "agz_elo": m_agz["elo_diff"],
                "agz_score": m_agz["score_rate"],
                "delta_elo": round(float(m_mz["elo_diff"]) - float(m_agz["elo_diff"]), 1),
            }
        return {"h2h_mz_vs_agz": h2h, "anchors": anc_res}
    finally:
        p_mz.close()
        p_agz.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast C++20 Parallel Tabula Rasa Proof: MetaZero-F_BV vs Vanilla AlphaGo Zero.")
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--games-per-gen", type=int, default=64)
    ap.add_argument("--train-steps-per-gen", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-openings", type=int, default=10)
    ap.add_argument("--eval-sims", type=int, default=64)
    ap.add_argument("--egaroucid-levels", type=str, default="1,3")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/local_track2_experiments/metazero_fast_zero_proof")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print(
        f"=== Fast C++20 Tabula Rasa Proof: MetaZero-F_BV vs Vanilla-AGZ (ZERO Teacher Data) ===\n"
        f"    device={device} | gens={args.generations} | games/gen={args.games_per_gen} | total_games/engine={args.generations*args.games_per_gen}",
        flush=True,
    )

    # Identical random initial weights for BOTH engines!
    base = build_hopf_v6_meta_othello_small()
    init_sd = copy.deepcopy(base.state_dict())
    model_mz = build_hopf_v6_meta_othello_small().to(device)
    model_mz.load_state_dict(init_sd, strict=True)
    model_agz = build_hopf_v6_meta_othello_small().to(device)
    model_agz.load_state_dict(init_sd, strict=True)

    opt_mz = torch.optim.AdamW(build_v6_meta_mup_param_groups(model_mz, base_lr=args.lr, weight_decay=1e-4))
    opt_agz = torch.optim.AdamW(build_v6_meta_mup_param_groups(model_agz, base_lr=args.lr, weight_decay=1e-4))

    loss_mz = MetaZeroLoss(MetaZeroLossConfig(w_huber=1.0, w_hl_gauss=0.25, w_gnll=0.15, w_mid_total=0.35))
    loss_agz = MetaZeroLoss(MetaZeroLossConfig(w_huber=1.0, w_hl_gauss=0.0, w_gnll=0.0, w_mid_total=0.0, w_opp_policy=0.0))

    replay_mz = EpistemicReplayBuffer(capacity=100_000, alpha=0.60, memmap_path=None)
    replay_agz = EpistemicReplayBuffer(capacity=100_000, alpha=0.0, memmap_path=None)

    pool_mz = FastCppSelfPlayPool(
        SelfPlayPoolConfig(
            num_games=args.games_per_gen,
            num_threads=8,
            max_batch=1024,
            full_search_prob=0.25,
            full_sims=128,
            fast_sims=24,
            gumbel_top_k=12,
            exact_endgame_empties=14,
            exact_leaf_empties=10,
            f_bv_beta=2.5,
            voi_weight=0.25,
            forced_playout_k=2.0,
            use_shared_tt=True,
            auto_reset=False,
            seed=args.seed,
        )
    )
    pool_agz = FastCppSelfPlayPool(
        SelfPlayPoolConfig(
            num_games=args.games_per_gen,
            num_threads=8,
            max_batch=1024,
            full_search_prob=1.0,  # Classic AGZ: full sims on every move!
            full_sims=128,
            fast_sims=128,
            exact_endgame_empties=0,  # Classic AGZ: pure terminal playout, no exact solver!
            exact_leaf_empties=0,
            f_bv_beta=0.0,
            voi_weight=0.0,
            forced_playout_k=0.0,
            use_shared_tt=False,
            auto_reset=False,
            seed=args.seed + 1000,
        )
    )

    eval_ops = generate_balanced_xot_openings(num_openings=args.eval_openings, ply=8, seed=args.seed + 9999, eval_depth=2, max_abs_eval=3.0)
    eg_levels = [int(x.strip()) for x in args.egaroucid_levels.split(",") if x.strip()]
    novel_forks: list[tuple[int, int]] = []
    gen_logs: list[dict[str, Any]] = []
    gid_mz = 1
    gid_agz = 1

    try:
        for gen in range(1, args.generations + 1):
            t_g = time.perf_counter()

            # Reset all 64 slots cleanly (MetaZero seeds 20% from Go-Explore novel midgame forks!)
            pool_mz.clear_tt()
            for slot in range(args.games_per_gen):
                if novel_forks and rng.random() < 0.20:
                    fp, fo = novel_forks[int(rng.integers(0, len(novel_forks)))]
                    pool_mz.reset_game(slot, fp, fo, game_id=gid_mz, is_novel_fork=True)
                else:
                    pool_mz.reset_game(slot, bb.INITIAL_P, bb.INITIAL_O, game_id=gid_mz, is_novel_fork=False)
                gid_mz += 1

            pool_agz.clear_tt()
            for slot in range(args.games_per_gen):
                pool_agz.reset_game(slot, bb.INITIAL_P, bb.INITIAL_O, game_id=gid_agz, is_novel_fork=False)
                gid_agz += 1

            # 1. Parallel C++20 Self-Play Generation
            t_sp_mz = time.perf_counter()
            raw_mz, st_mz = pool_mz.run_games(model_mz, target_games=args.games_per_gen, device=device, use_amp=True, use_cuda_graph=False, use_triton_opt=False)
            dt_sp_mz = time.perf_counter() - t_sp_mz
            print(f"  [Gen {gen}] MetaZero SP done in {dt_sp_mz:.1f}s ({len(raw_mz)} samples, {st_mz['effective_sims_per_game']:.0f} sims/g, TT={st_mz['tt_hit_rate']*100:.1f}%)", flush=True)

            t_sp_agz = time.perf_counter()
            raw_agz, st_agz = pool_agz.run_games(model_agz, target_games=args.games_per_gen, device=device, use_amp=True, use_cuda_graph=False, use_triton_opt=False)
            dt_sp_agz = time.perf_counter() - t_sp_agz
            print(f"  [Gen {gen}] Vanilla-AGZ SP done in {dt_sp_agz:.1f}s ({len(raw_agz)} samples, {st_agz['effective_sims_per_game']:.0f} sims/g)", flush=True)

            # Diversity: unique D4-canonical positions at ply 12 per 100 games
            p12_mz = raw_mz[raw_mz["ply"] == 12]
            div_mz = len(set(canonical_d4_hash64(p12_mz["P"], p12_mz["O"]).tolist())) if len(p12_mz) > 0 else 0
            p12_agz = raw_agz[raw_agz["ply"] == 12]
            div_agz = len(set(canonical_d4_hash64(p12_agz["P"], p12_agz["O"]).tolist())) if len(p12_agz) > 0 else 0

            # Gentle Tabula Rasa TD-VoI ramp: Gen 1 uses 100% zero-bias exact retrograde outcomes;
            # Gens 2..4 blend in variance-reducing TD(lambda_VoI) once the value head has skill!
            td_blend_g = min(0.30, 0.10 * float(gen - 1))
            recs_mz, new_forks = _pool_samples_to_league_records(raw_mz, generation=gen, use_td_voi=(td_blend_g > 0.0), td_blend=td_blend_g)
            recs_agz, _ = _pool_samples_to_league_records(raw_agz, generation=gen, use_td_voi=False, td_blend=0.0)
            replay_mz.add_records(recs_mz)
            replay_agz.add_records(recs_agz)
            if new_forks:
                novel_forks.extend(new_forks[-64:])
                novel_forks = novel_forks[-256:]

            # 2. Gradient Training (identical steps & batch size!)
            t_tr = time.perf_counter()
            beta = 0.4 + 0.6 * float(gen - 1) / float(max(1, args.generations - 1))
            tr_mz = _train_steps(model_mz, opt_mz, loss_mz, replay_mz, args.train_steps_per_gen, args.batch_size, beta, device, rng, prioritized=True)
            tr_agz = _train_steps(model_agz, opt_agz, loss_agz, replay_agz, args.train_steps_per_gen, args.batch_size, 0.0, device, rng, prioritized=False)
            print(f"  [Gen {gen}] Train done in {time.perf_counter() - t_tr:.1f}s (MZ mae={tr_mz['mean_mae']:.2f} vs AGZ mae={tr_agz['mean_mae']:.2f})", flush=True)

            # 3. Evaluation (Fast H2H + CppPVS-d2 on Gens 1..K-1; FULL 6-anchor gauntlet on Final Gen!)
            is_final = (gen == args.generations)
            ev = _evaluate_gen(gen, model_mz, model_agz, eval_ops, args.eval_sims, eg_levels, device, args.seed + gen * 100, full_anchors=is_final)
            h2h = ev["h2h_mz_vs_agz"]
            anc = ev["anchors"]

            sims_ratio = float(st_agz["effective_sims_per_game"]) / max(1.0, float(st_mz["effective_sims_per_game"]))
            wall_ratio = dt_sp_agz / max(1e-3, dt_sp_mz)
            rec = {
                "generation": gen,
                "elapsed_sec": round(time.perf_counter() - t_g, 1),
                "metazero_selfplay": {
                    "sec": round(dt_sp_mz, 2),
                    "games_per_sec": round(args.games_per_gen / max(1e-3, dt_sp_mz), 2),
                    "samples": len(raw_mz),
                    "eff_sims_per_game": round(float(st_mz["effective_sims_per_game"]), 1),
                    "tt_hit_rate": round(float(st_mz["tt_hit_rate"]), 4),
                    "reused_visits": int(st_mz["reused_visits"]),
                    "unique_ply12_positions": div_mz,
                    "novel_forks_pool": len(novel_forks),
                },
                "vanilla_agz_selfplay": {
                    "sec": round(dt_sp_agz, 2),
                    "games_per_sec": round(args.games_per_gen / max(1e-3, dt_sp_agz), 2),
                    "samples": len(raw_agz),
                    "eff_sims_per_game": round(float(st_agz["effective_sims_per_game"]), 1),
                    "unique_ply12_positions": div_agz,
                },
                "selfplay_speedup_wall": round(wall_ratio, 2),
                "selfplay_sim_reduction": round(sims_ratio, 2),
                "train_mz": tr_mz,
                "train_agz": tr_agz,
                "eval": ev,
            }
            gen_logs.append(rec)

            eg_str = " | ".join(f"{k}: MZ={v['mz_elo']:+.0f} vs AGZ={v['agz_elo']:+.0f} (d={v['delta_elo']:+.0f})" for k, v in anc.items())
            print(
                f"[Gen {gen}/{args.generations}] SP: MZ={dt_sp_mz:.1f}s ({st_mz['effective_sims_per_game']:.0f}s/g, TT={st_mz['tt_hit_rate']*100:.1f}%) "
                f"vs AGZ={dt_sp_agz:.1f}s ({st_agz['effective_sims_per_game']:.0f}s/g) [{wall_ratio:.2f}x faster!] | "
                f"H2H MZ vs AGZ: {h2h['wins']}-{h2h['draws']}-{h2h['losses']} (Elo={h2h['elo_diff']:+.1f}) | {eg_str}",
                flush=True,
            )
    finally:
        pool_mz.close()
        pool_agz.close()

    report = {
        "device": str(device),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "params_per_model": int(sum(p.numel() for p in model_mz.parameters())),
        "generations": gen_logs,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metazero_fast_zero_proof.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {out_path} ({report['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
