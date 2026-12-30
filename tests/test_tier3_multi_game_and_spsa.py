"""CPU-only unit & integration tests for Tier-3 Multi-Game Self-Play, SPSA Tuner & XOT Opening Book."""

from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.data import IGNORE_INDEX, PASS_MOVE_INDEX, OthelloBatchCollator
from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses import KeldyshFreeEnergyLoss
from othello_hopf.models import HopfV5Config, HopfV5SpinorNet
from othello_hopf.rl.multi_game_selfplay import (
    MultiGameSelfPlayConfig,
    MultiGameSelfPlayEngine,
    _MGStep,
    _retrograde_backpropagate_mg,
)
from othello_hopf.search.edax_bridge import (
    CppPVSPlayer,
    EgaroucidPlayer,
    OthelloPlayer,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    _TREE_LIB,
    has_cpp_tree,
)
from othello_hopf.search.spsa_tuner import (
    SPSAConfig,
    SPSAParams,
    SPSASearchTuner,
    make_default_puct_factory,
)
from othello_hopf.search.xot_book import (
    BookWrappedPlayer,
    XOTOpeningBook,
    canonical_d4_with_sym,
)


def _tiny_hopf_v5(seed: int = 0) -> HopfV5SpinorNet:
    torch.manual_seed(seed)
    cfg = HopfV5Config(
        complex_dim=16,
        num_blocks=1,
        num_heads=2,
        stem_ray_channels=2,
        use_perimeter_stem=False,
        use_plaquette_stem=False,
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=False,
        use_keldysh_ladder=False,
        phase_head_hidden=16,
    )
    return HopfV5SpinorNet(cfg).eval()


def test_multi_game_selfplay_engine_cpu() -> None:
    model = _tiny_hopf_v5(seed=7)
    cfg = MultiGameSelfPlayConfig(
        num_games=16,
        num_concurrent_games=8,
        batch_leaves=4,
        full_search_prob=0.35,
        full_sims=24,
        fast_sims=8,
        exact_root_empties=10,
        exact_leaf_empties=8,
        endgame_workers=4,
        use_amp=False,
        use_cuda_graph=False,
        use_triton_opt=True,
        deduplicate_d4=True,
        compute_hardness=True,
        rank=0,
        world_size=2,
        seed=42,
    )

    with MultiGameSelfPlayEngine(model=model, config=cfg, device="cpu") as engine:
        res = engine.generate(verbose=False)

    st = res.stats
    ds = res.dataset
    assert st.games_completed == 16
    assert st.total_positions == len(ds) and len(ds) > 200
    assert st.exact_endgame_offloads > 0
    assert st.exact_positions > 0 and st.midgame_positions > 0
    # True lockstep super-batching must exceed a single game's batch_leaves!
    assert st.avg_gpu_batch_size > cfg.batch_leaves, (
        f"Expected super-batching > {cfg.batch_leaves}, got {st.avg_gpu_batch_size:.2f}"
    )

    # KataGo Playout Cap Randomization: both policy-bearing & value-only positions present
    assert st.policy_positions > 0
    assert st.value_only_positions > 0
    assert np.array_equal(res.has_policy_mask, ds.best_move >= 0)
    assert res.visit_policies.shape == (len(ds), 65)

    # Exact D4 canonical deduplication check
    keys = [bb.canonical_d4_key(int(p), int(o)) for p, o in zip(ds.P, ds.O)]
    assert len(keys) == len(set(keys))

    # Verify legality of every stored move, IGNORE_INDEX masking, and 100% exact endgame targets
    exact_checked = 0
    for i in range(len(ds)):
        p_i, o_i = int(ds.P[i]), int(ds.O[i])
        mv = int(ds.best_move[i])
        disc = float(ds.disc_target[i])
        empties = 64 - bb.popcount(p_i | o_i)
        assert -64.0 <= disc <= 64.0

        if res.has_policy_mask[i]:
            lm = bb.legal_moves(p_i, o_i)
            if lm == 0:
                assert mv == PASS_MOVE_INDEX
            else:
                assert 0 <= mv < 64 and ((lm >> mv) & 1), f"Illegal move {mv} in self-play dataset"
        else:
            assert mv == IGNORE_INDEX
            assert float(res.visit_policies[i].sum()) == 0.0

        if empties <= 10:
            _, ex_score, _ = bb.exact_best_move(p_i, o_i)
            assert math.isclose(disc, float(ex_score), abs_tol=1e-4), (
                f"Retrograde exact mismatch at {empties}e: got {disc}, expected {ex_score}"
            )
            exact_checked += 1
    assert exact_checked > 0

    # Verify collator + KeldyshFreeEnergyLoss compatibility (handles mixed valid & -100 moves cleanly)
    collator = OthelloBatchCollator(augment_d4=True, seed=99)
    batch = collator([ds[i] for i in range(min(32, len(ds)))])
    out = model(batch["spatial"], batch["global"])
    loss, _ = KeldyshFreeEnergyLoss()(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
    assert torch.isfinite(loss)

    # Verify multi-rank game_id disjointness (rank 1 vs rank 0)
    cfg_r1 = MultiGameSelfPlayConfig(
        num_games=2,
        num_concurrent_games=2,
        batch_leaves=4,
        full_sims=12,
        fast_sims=6,
        exact_root_empties=8,
        exact_leaf_empties=6,
        endgame_workers=2,
        use_amp=False,
        use_cuda_graph=False,
        rank=1,
        world_size=2,
        seed=42,
    )
    with MultiGameSelfPlayEngine(model=model, config=cfg_r1, device="cpu") as eng1:
        res1 = eng1.generate(verbose=False)
    assert set(ds.game_id.tolist()).isdisjoint(set(res1.dataset.game_id.tolist()))


def test_spsa_tuner_smoke_cpu(tmp_path: Path) -> None:
    model = _tiny_hopf_v5(seed=13)
    puct_factory = make_default_puct_factory(
        model=model,
        device="cpu",
        num_simulations=8,
        batch_leaves=4,
        exact_root_empties=8,
        exact_leaf_empties=6,
        use_cpp_tree=True,
        use_cuda_graph=False,
        use_amp=False,
    )
    opp_factory = lambda seed: CppPVSPlayer(depth=1, exact_empties=0, name="CppPVS-d1")
    ckpt_json = tmp_path / "spsa_ckpt.json"

    # 1. External opponent SPSA with parallel workers & JSON checkpointing (2 iterations)
    spsa_cfg = SPSAConfig(
        num_iterations=2,
        openings_per_iter=1,
        num_workers=2,
        checkpoint_path=str(ckpt_json),
        seed=42,
    )
    tuner = SPSASearchTuner(
        player_factory=puct_factory,
        initial_params=SPSAParams(c_puct=1.5, fpu_reduction=0.25, score_weight=0.12, mpc_z=2.0),
        config=spsa_cfg,
        opponent_factory=opp_factory,
    )
    result = tuner.tune(verbose=False)
    assert result.iterations_completed == 2
    assert len(result.history) == 2
    assert ckpt_json.exists()

    # Check bounds strictly enforced & dead `mpc_z` stayed completely frozen (zero random walk!)
    for p_obj in (result.final_params, result.polyak_params, result.best_params):
        for k, (lo, hi) in spsa_cfg.bounds.items():
            val = getattr(p_obj, k)
            assert lo <= val <= hi and math.isfinite(val)
        assert math.isclose(p_obj.mpc_z, 2.0, abs_tol=1e-12)

    saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
    assert saved["iterations_completed"] == 2
    assert set(saved["best_params"].keys()) == {"c_puct", "fpu_reduction", "score_weight"}
    assert saved["active_params"] == ["c_puct", "fpu_reduction", "score_weight"]

    # Resume check: extending to 3 iterations runs exactly 1 additional iteration cleanly
    spsa_cfg_resume = SPSAConfig(
        num_iterations=3,
        openings_per_iter=1,
        num_workers=1,
        checkpoint_path=str(ckpt_json),
        seed=42,
    )
    tuner_res = SPSASearchTuner(
        player_factory=puct_factory,
        initial_params=SPSAParams(),
        config=spsa_cfg_resume,
        opponent_factory=opp_factory,
    )
    res_ext = tuner_res.tune(verbose=False, resume=True)
    assert res_ext.iterations_completed == 3

    # 2. Direct head-to-head SPSA (theta+ vs theta-, opponent_factory=None)
    h2h_tuner = SPSASearchTuner(
        player_factory=puct_factory,
        initial_params=SPSAParams(),
        config=SPSAConfig(num_iterations=1, openings_per_iter=1, seed=99),
        opponent_factory=None,
    )
    h2h_res = h2h_tuner.tune(verbose=False)
    assert h2h_res.iterations_completed == 1
    assert h2h_res.history[0]["details"]["mode"] == "head_to_head"


def test_xot_opening_book_d4_invariance_retrograde_and_wrapper(tmp_path: Path) -> None:
    # Build a genuinely asymmetric XOT board (all 8 D4 symmetries are distinct!)
    openings = generate_balanced_xot_openings(num_openings=4, ply=8, seed=77, eval_depth=2)
    op = openings[0]
    P, O = op.P, op.O
    legal = bb.legal_moves_list(P, O)
    assert len(legal) >= 3
    chosen_mv = legal[1]

    # 1. Exact 8-way D4 canonicalization & inverse-symmetry untransform test
    book = XOTOpeningBook(metadata={"test": True})
    # Insert using rotated orientation sym=3 to verify insertion symmetry-invariance too!
    p3 = bb.transform_bitboard(P, 3)
    o3 = bb.transform_bitboard(O, 3)
    mv3 = bb.transform_square(chosen_mv, 3)
    book.put(p3, o3, best_move=mv3, score=4.25, depth=12)
    assert len(book) == 1

    for s in range(8):
        ps = bb.transform_bitboard(P, s)
        os_ = bb.transform_bitboard(O, s)
        expected_mv = bb.transform_square(chosen_mv, s)
        entry = book.lookup(ps, os_)
        assert entry is not None, f"Missed D4 lookup at sym={s}"
        assert entry.best_move == expected_mv, (
            f"D4 untransform mismatch at sym={s}: got {entry.best_move}, expected {expected_mv}"
        )
        assert (bb.legal_moves(ps, os_) >> entry.best_move) & 1
        assert math.isclose(entry.score, 4.25, abs_tol=1e-5)
        assert entry.depth == 12

        # Verify canonical_d4_with_sym inverse group identity
        cp, co, sym = canonical_d4_with_sym(ps, os_)
        assert bb.transform_bitboard(cp, bb.D4_INV[sym]) == ps
        assert bb.transform_bitboard(co, bb.D4_INV[sym]) == os_

    # 2. Binary .npz save/load round-trip
    book_path = tmp_path / "xot_book.npz"
    book.save(book_path)
    loaded_book = XOTOpeningBook.load(book_path)
    assert len(loaded_book) == 1
    e_reload = loaded_book.lookup(P, O)
    assert e_reload is not None and e_reload.best_move == chosen_mv and math.isclose(e_reload.score, 4.25)

    # 3. Retrograde minimax backup test (including deliberate shallow root error & D4 transposition!)
    retro_book = XOTOpeningBook()
    # Insert deliberately wrong shallow root estimate (+1.0, move=legal[0], depth=2)
    retro_book.put(P, O, best_move=legal[0], score=1.0, depth=2)

    # Populate all children of (P, O):
    # Make child for legal[2] the true best for root (opponent score = -9.0 => root score = +9.0),
    # and insert it in a D4-reflected orientation (sym=5) to prove D4 transposition backup works!
    for idx, sq in enumerate(legal):
        cP, cO = bb.apply_move(P, O, sq)
        c_legal = bb.legal_moves_list(cP, cO)
        c_mv = c_legal[0] if c_legal else -1
        opp_sc = -9.0 if idx == 2 else (3.0 + float(idx))
        if idx == 2:
            # Store reflected by sym=5!
            retro_book.put(
                bb.transform_bitboard(cP, 5),
                bb.transform_bitboard(cO, 5),
                best_move=bb.transform_square(c_mv, 5) if c_mv >= 0 else -1,
                score=opp_sc,
                depth=10,
            )
        else:
            retro_book.put(cP, cO, best_move=c_mv, score=opp_sc, depth=10)

    n_updated = retro_book.retrograde_backup(require_all_children=True)
    assert n_updated >= 1
    backed = retro_book.lookup(P, O)
    assert backed is not None
    assert backed.best_move == legal[2]
    assert math.isclose(backed.score, 9.0, abs_tol=1e-5)
    assert backed.depth == 11

    # 4. Book expansion + BookWrappedPlayer O(1) hit & seamless out-of-book handoff
    auto_book = XOTOpeningBook()

    def _fast_eval(bp: int, bo: int) -> tuple[int, float, int]:
        sq, sc, _ = bb.search_best_move(bp, bo, depth=2, exact_empties=6)
        return sq, float(sc), 2

    auto_book.expand_from_openings(openings[:2], evaluator_fn=_fast_eval, expand_plies=2, branch_factor=2)
    assert len(auto_book) >= 4

    base_engine = CppPVSPlayer(depth=1, exact_empties=0, name="CppPVS-d1")
    wrapped = BookWrappedPlayer(engine=base_engine, book=auto_book, min_book_empties=30)
    assert isinstance(wrapped, OthelloPlayer)

    match = play_paired_xot_match(wrapped, CppPVSPlayer(depth=1, exact_empties=0), openings=openings[:2])
    assert match.total_games == 4
    assert wrapped.book_hits >= 4  # Every game starts directly in our expanded XOT book!
    assert wrapped.book_misses > 0  # Seamlessly hands off to engine out of book!
    assert 0.0 < wrapped.book_hit_rate < 1.0


# ---------------------------------------------------------------------------
# Hardening Sprint Verification Tests
# ---------------------------------------------------------------------------


def test_cpp_tree_lcb_and_exact_proof_veto() -> None:
    """Verify (A) KataGo LCB root selection vetoes a higher-visit refuted trap move, and
    (B) exact-proof root filtering vetoes proven losses and prioritizes proven wins."""
    assert has_cpp_tree() and _TREE_LIB is not None

    # --- A. LCB Refutation Veto ---
    # Initial board has 4 legal moves: d3(19), c4(26), f5(37), e6(44).
    # Give d3 a huge prior so it takes initial visits with optimistic value (+0.8),
    # then crashes to (-1.0 / -50 discs) on deeper leaves, while c4 holds steady at (+0.4 / +12 discs).
    P0, O0 = bb.INITIAL_P, bb.INITIAL_O
    m_bad = bb.str_to_sq("d3")
    m_good = bb.str_to_sq("c4")
    p_bad_child, o_bad_child = bb.apply_move(P0, O0, m_bad)
    p_good_child, o_good_child = bb.apply_move(P0, O0, m_good)

    call_idx = {"n": 0}
    bad_visits = {"n": 0}

    def _stateful_eval(sp: torch.Tensor, gl: torch.Tensor) -> dict[str, torch.Tensor]:
        B = sp.shape[0]
        disc = torch.zeros((B,), dtype=torch.float32)
        wdl = torch.zeros((B, 3), dtype=torch.float32)
        pol = torch.full((B, 65), -2.0, dtype=torch.float32)
        for i in range(B):
            call_idx["n"] += 1
            # Recover P, O bitboards from spatial channels 0 and 1
            p_bits = (sp[i, 0].reshape(-1) > 0.5).numpy()
            o_bits = (sp[i, 1].reshape(-1) > 0.5).numpy()
            P_i = int(sum((1 << sq) for sq in range(64) if p_bits[sq]))
            O_i = int(sum((1 << sq) for sq in range(64) if o_bits[sq]))

            if P_i == P0 and O_i == O0:
                pol[i, m_bad] = 3.0     # Dominant prior (~0.75) on trap move d3
                pol[i, m_good] = 1.8    # Secondary prior (~0.23) on safe move c4
                disc[i] = 4.0
                wdl[i] = torch.tensor([-1.0, 0.0, 1.0])
            elif (P_i == p_bad_child and O_i == o_bad_child) or (64 - bb.popcount(P_i | O_i)) <= 58:
                # Check whether this subtree originated from m_bad vs m_good by checking d3/c4 occupancy
                occ = P_i | O_i
                is_bad_branch = bool((occ >> m_bad) & 1) and not bool((occ >> m_good) & 1)
                is_good_branch = bool((occ >> m_good) & 1) and not bool((occ >> m_bad) & 1)
                # Parity of empties determines whose turn it is (even=root, odd=opponent)
                is_opp = ((64 - bb.popcount(occ)) & 1) == 1
                if is_bad_branch:
                    bad_visits["n"] += 1
                    # First 10 evals look optimistic for root, then deep tactical refutation hits (-60)!
                    root_wins = bad_visits["n"] <= 3
                    if root_wins:
                        # From STM perspective
                        d_val = -20.0 if is_opp else 20.0
                        w_log = torch.tensor([2.5, -1.0, -2.5]) if is_opp else torch.tensor([-2.5, -1.0, 2.5])
                    else:
                        # Refuted: opponent crushes root (-60)!
                        d_val = 60.0 if is_opp else -60.0
                        w_log = torch.tensor([-4.0, -2.0, 4.0]) if is_opp else torch.tensor([4.0, -2.0, -4.0])
                    disc[i] = d_val
                    wdl[i] = w_log
                elif is_good_branch:
                    # Consistently solid +14 win for root
                    d_val = -14.0 if is_opp else 14.0
                    w_log = torch.tensor([2.0, -1.0, -2.0]) if is_opp else torch.tensor([-2.0, -1.0, 2.0])
                    disc[i] = d_val
                    wdl[i] = w_log
                else:
                    # Other branches: neutral/slightly losing for root
                    d_val = 6.0 if is_opp else -6.0
                    w_log = torch.tensor([-1.0, 0.0, 1.0]) if is_opp else torch.tensor([1.0, 0.0, -1.0])
                    disc[i] = d_val
                    wdl[i] = w_log
        return {"disc_diff": disc, "wdl_logits": wdl, "policy_logits": pol}

    player = FastCppPUCTPlayer(
        evaluator=_stateful_eval,
        config=FastHybridConfig(
            num_simulations=48,
            batch_leaves=4,
            c_puct=1.2,
            score_weight=0.12,
            exact_root_empties=0,
            exact_leaf_empties=0,
            use_cuda_graph=False,
        ),
        device="cpu",
    )
    try:
        res = player.search(P0, O0, temperature=0.0, add_noise=False)
        assert res.best_move == m_good, (
            f"Expected LCB to select safe move {m_good} over refuted {m_bad}, "
            f"got {res.best_move} (visits={res.visits_per_move})"
        )
    finally:
        player.close()

    # --- B. Exact-Proof Win Priority / Loss Veto ---
    # Construct a 10-empty position with at least one exact winning move and at least one exact losing move.
    # Run with exact_root=0, exact_leaf=9 so EVERY depth-1 child is exact-solved, and give a HUGE adversarial
    # prior (+10.0) to a proven-losing move so raw visit-count would be heavily biased toward it!
    rng = np.random.default_rng(1234)
    found_mixed = None
    for trial in range(200):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > 10:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if not bb.legal_moves_list(O, P):
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, ml[int(rng.integers(0, len(ml)))])
        if 64 - bb.popcount(P | O) != 10:
            continue
        ml = bb.legal_moves_list(P, O)
        if len(ml) < 2:
            continue
        wins, losses = [], []
        for sq in ml:
            cP, cO = bb.apply_move(P, O, sq)
            c_sc, _ = bb.exact_solve(cP, cO)
            if -c_sc > 0:
                wins.append((sq, -c_sc))
            elif -c_sc < 0:
                losses.append((sq, -c_sc))
        if wins and losses:
            found_mixed = (P, O, wins, losses)
            break

    assert found_mixed is not None
    P_ex, O_ex, win_mvs, loss_mvs = found_mixed
    trap_sq = loss_mvs[0][0]
    best_win_sc = max(sc for _, sc in win_mvs)
    optimal_wins = {sq for sq, sc in win_mvs if sc == best_win_sc}

    def _adversarial_prior_eval(sp: torch.Tensor, gl: torch.Tensor) -> dict[str, torch.Tensor]:
        B = sp.shape[0]
        pol = torch.zeros((B, 65), dtype=torch.float32)
        pol[:, trap_sq] = 8.0  # Adversarial massive prior on the proven-losing move!
        return {
            "disc_diff": torch.zeros((B,), dtype=torch.float32),
            "wdl_logits": torch.zeros((B, 3), dtype=torch.float32),
            "policy_logits": pol,
        }

    p_proof = FastCppPUCTPlayer(
        evaluator=_adversarial_prior_eval,
        config=FastHybridConfig(
            num_simulations=32,
            batch_leaves=4,
            c_puct=2.0,
            score_weight=0.12,
            exact_root_empties=0,
            exact_leaf_empties=9,
            use_cuda_graph=False,
        ),
        device="cpu",
    )
    try:
        r_proof = p_proof.search(P_ex, O_ex, temperature=0.0, add_noise=False)
        assert r_proof.best_move != trap_sq, "Exact-proof veto failed to reject proven-losing trap move!"
        assert r_proof.best_move in {sq for sq, _ in win_mvs}, (
            f"Expected proven winning move from {win_mvs}, got {r_proof.best_move} "
            f"(optimal={optimal_wins}, visits={r_proof.visits_per_move})"
        )
    finally:
        p_proof.close()


def test_cpp_tree_virtual_loss_losing_position_no_bonus() -> None:
    """Verify virtual loss NEVER acts as an exploration bonus when root/parent is strongly losing
    (parent_q < -1.0 under utility range [-(1+sw), +(1+sw)])."""
    assert has_cpp_tree() and _TREE_LIB is not None
    handle = _TREE_LIB.tree_create(16)
    assert handle
    try:
        P, O = bb.INITIAL_P, bb.INITIAL_O  # 4 legal moves
        sw = 0.12
        solved = _TREE_LIB.tree_begin_search(
            handle, P, O, 16, 4, 0, 0, 1.5, 0.25, sw, 1.0, 0.3, 0.0, 42
        )
        assert solved == 0

        sp = np.empty((4, 15, 8, 8), dtype=np.float32)
        gl = np.empty((4, 6), dtype=np.float32)
        n0 = _TREE_LIB.tree_collect_wave(
            handle,
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            4,
        )
        assert n0 == 1

        # Feed a strongly losing root evaluation: p_loss=0.99, disc=-50 => u ≈ -1.11 < -1.0!
        disc_0 = np.array([-50.0], dtype=np.float32)
        wdl_0 = np.array([[0.99, 0.01, 0.00]], dtype=np.float32)
        pol_0 = np.zeros((1, 65), dtype=np.float32)  # Uniform priors across all 4 moves
        done = _TREE_LIB.tree_apply_wave(
            handle,
            disc_0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wdl_0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pol_0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        )
        assert done == 0

        # Wave 1 with batch_leaves=4 MUST spread across ALL 4 unique children (n1 == 4)!
        # Under the old virtual_loss=1.0 bug, q_parent=-1.0 > fpu_u=-1.36 piled all 4 sims onto child 0!
        n1 = _TREE_LIB.tree_collect_wave(
            handle,
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            4,
        )
        assert n1 == 4, f"Virtual loss piled up on losing position: expected 4 unique leaves, got {n1}"
    finally:
        _TREE_LIB.tree_destroy(handle)


def test_cpp_tree_33_legal_moves_buffer_safety() -> None:
    """Verify extremal 33-legal-move Othello board runs safely with zero [32]-array overflow."""
    P33 = 0x92082400463C2000
    O33 = 0x00B6000228425A00
    assert (P33 & O33) == 0
    legal = bb.legal_moves_list(P33, O33)
    assert len(legal) == 33, f"Expected 33 legal moves, got {len(legal)}"

    model = _tiny_hopf_v5(seed=21)
    player = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=40,
            batch_leaves=8,
            exact_root_empties=0,
            exact_leaf_empties=0,
            use_amp=False,
            use_cuda_graph=False,
            use_triton_opt=True,
        ),
        device="cpu",
        seed=55,
    )
    try:
        res = player.search(P33, O33, temperature=0.0, add_noise=True)
        assert res.best_move in legal
        assert len(res.visits_per_move) == 33
        assert abs(float(res.visit_policy_65.sum()) - 1.0) < 1e-5
    finally:
        player.close()


def test_cpp_tree_subtree_reuse_and_time_budget_ms() -> None:
    """Verify leak-free subtree reuse across consecutive moves and hard `time_budget_ms` stop."""
    model = _tiny_hopf_v5(seed=33)
    player = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=32,
            batch_leaves=4,
            exact_root_empties=0,
            exact_leaf_empties=0,
            use_amp=False,
            use_cuda_graph=False,
        ),
        device="cpu",
        seed=7,
    )
    try:
        P, O = bb.INITIAL_P, bb.INITIAL_O
        r0 = player.search(P, O, temperature=0.0, add_noise=False)
        assert player.last_reused_visits == 0

        # Step 1 ply (our move) -> subtree rooted at child must be reused!
        P1, O1 = bb.apply_move(P, O, r0.best_move)
        r1 = player.search(P1, O1, temperature=0.0, add_noise=False)
        assert player.last_reused_visits > 0, "Expected positive reused visits on depth-1 child move"
        assert (bb.legal_moves(P1, O1) >> r1.best_move) & 1

        # Step 2 plies (our move + opponent reply) -> grandchild subtree reuse across 6 moves
        cur_P, cur_O = P1, O1
        reused_hits = 0
        for _ in range(6):
            res = player.search(cur_P, cur_O, temperature=0.0, add_noise=False)
            assert (bb.legal_moves(cur_P, cur_O) >> res.best_move) & 1
            cur_P, cur_O = bb.apply_move(cur_P, cur_O, res.best_move)
            opp_ml = bb.legal_moves_list(cur_P, cur_O)
            if opp_ml:
                cur_P, cur_O = bb.apply_move(cur_P, cur_O, opp_ml[0])
            if player.last_reused_visits > 0:
                reused_hits += 1
        assert reused_hits >= 1
    finally:
        player.close()

    # Hard `time_budget_ms` early termination check
    p_budget = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=4096,
            batch_leaves=4,
            exact_root_empties=0,
            exact_leaf_empties=0,
            time_budget_ms=10.0,
            use_amp=False,
            use_cuda_graph=False,
        ),
        device="cpu",
        seed=9,
    )
    try:
        rb = p_budget.search(bb.INITIAL_P, bb.INITIAL_O, temperature=0.0, add_noise=False)
        assert (bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> rb.best_move) & 1
        assert p_budget.stats.simulations_total < 4096
        assert abs(float(rb.visit_policy_65.sum()) - 1.0) < 1e-5
    finally:
        p_budget.close()


def test_forced_single_move_unvalued_no_zero_poisoning() -> None:
    """Verify forced 1-move midgame shortcut flags `tree_was_forced_unvalued=1` and NEVER
    poisons `_retrograde_backpropagate_mg` with bogus `0.0` targets."""
    assert has_cpp_tree() and _TREE_LIB is not None

    # Construct a midgame board (>20 empties) with strictly 1 legal move:
    # P at a1 (sq 0), O at b1 (sq 1) -> only legal move for P is c1 (sq 2)!
    P_one = 1 << 0
    O_one = 1 << 1
    assert bb.legal_moves_list(P_one, O_one) == [2]

    handle = _TREE_LIB.tree_create(16)
    try:
        solved = _TREE_LIB.tree_begin_search(
            handle, P_one, O_one, 32, 4, 0, 0, 1.5, 0.25, 0.12, 1.0, 0.3, 0.0, 42
        )
        assert solved == 1
        assert _TREE_LIB.tree_was_forced_unvalued(handle) == 1
    finally:
        _TREE_LIB.tree_destroy(handle)

    # Verify retrograde backpropagation passes `retro_ref` cleanly through `has_value=False`
    dummy_pol = np.zeros((65,), dtype=np.float32)
    steps = [
        _MGStep(P=1, O=2, empties=25, side_sign=+1.0, mcts_disc=+12.0, argmax_move=0, target_move=0,
                played_move=0, visit_policy=dummy_pol, is_exact=False, has_policy=True, has_value=True),
        _MGStep(P=2, O=1, empties=24, side_sign=-1.0, mcts_disc=0.0, argmax_move=2, target_move=-100,
                played_move=2, visit_policy=dummy_pol, is_exact=False, has_policy=False, has_value=False),
        _MGStep(P=3, O=4, empties=22, side_sign=+1.0, mcts_disc=+20.0, argmax_move=5, target_move=5,
                played_move=5, visit_policy=dummy_pol, is_exact=True, has_policy=True, has_value=True),
    ]
    targets = _retrograde_backpropagate_mg(
        steps, exact_terminal_ref_diff=+20.0, exact_root_empties=22, blend_alpha=0.5, gamma=0.94
    )
    assert math.isclose(targets[2], 20.0, abs_tol=1e-5)
    # Forced unvalued ply (side_sign=-1) must receive -20.0 (NOT 0.0!)
    assert math.isclose(targets[1], -20.0, abs_tol=1e-5)
    # Earlier midgame ply (side_sign=+1) must blend +12.0 toward +20.0 (NOT toward 0.0!)
    assert targets[0] > 12.0, f"Retrograde chain poisoned toward 0.0: got {targets[0]}"


def test_egaroucid_player_prompt_gt_parsing_and_pass_guard(tmp_path: Path) -> None:
    """Verify `EgaroucidPlayer` parses `>f5` / `> d3 +4` console prompts and rejects bogus pass."""
    mock_ok = tmp_path / "mock_egaroucid_gt.py"
    mock_ok.write_text(
        "import sys\n"
        "replies = ['>f5', '> d3 +4']\n"
        "idx = 0\n"
        "for line in sys.stdin:\n"
        "    s = line.strip()\n"
        "    if s == 'quit': break\n"
        "    if s == 'go':\n"
        "        print(replies[idx % len(replies)], flush=True)\n"
        "        idx += 1\n",
        encoding="utf-8",
    )
    dummy_bin = tmp_path / "Egaroucid_for_Console.out"
    dummy_bin.write_text("stub", encoding="utf-8")

    player = EgaroucidPlayer(level=15, egaroucid_bin=dummy_bin, threads=2, use_book=False)
    cmd = player._build_cmd()
    assert "-l" in cmd and "15" in cmd and "-t" in cmd and "2" in cmd
    assert "-nobook" in cmd and "-quiet" in cmd
    assert "-eval" not in cmd  # eval file absent -> must not pass bogus -eval flag

    player._build_cmd = lambda: [sys.executable, "-u", str(mock_ok)]  # type: ignore[method-assign]
    try:
        assert player.select_move(bb.INITIAL_P, bb.INITIAL_O) == bb.str_to_sq("f5")
        assert player.select_move(bb.INITIAL_P, bb.INITIAL_O) == bb.str_to_sq("d3")
    finally:
        player.close()

    # Pass guard: returning `>pass` when legal moves exist must raise RuntimeError (not hang!)
    mock_pass = tmp_path / "mock_egaroucid_pass.py"
    mock_pass.write_text(
        "import sys\n"
        "for line in sys.stdin:\n"
        "    if line.strip() == 'go':\n"
        "        print('>pass', flush=True)\n",
        encoding="utf-8",
    )
    p_bad = EgaroucidPlayer(level=10, egaroucid_bin=dummy_bin, threads=1, use_book=False)
    p_bad._build_cmd = lambda: [sys.executable, "-u", str(mock_pass)]  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="returned pass"):
            p_bad.select_move(bb.INITIAL_P, bb.INITIAL_O)
    finally:
        p_bad.close()


def test_xot_book_player_mcts_ranking_and_conservative_partial_backup() -> None:
    """Verify MCTS visit/policy-ranked book expansion AND conservative partial-width backup."""
    openings = generate_balanced_xot_openings(num_openings=2, ply=8, seed=88, eval_depth=2)
    op = openings[0]
    ml = bb.legal_moves_list(op.P, op.O)
    assert len(ml) >= 4

    # 1. Conservative partial-width backup: root recommends ml[0] with score +5.0, depth=6;
    # only 2 OTHER children (ml[1], ml[2]) are expanded and both are worse (-4.0, -3.0).
    # Must NOT clobber root's unexpanded recommended move or inflate depth!
    pbook = XOTOpeningBook()
    pbook.put(op.P, op.O, best_move=ml[0], score=5.0, depth=6)
    for sq, opp_sc in ((ml[1], 4.0), (ml[2], 3.0)):  # parent view: -4.0, -3.0
        cP, cO = bb.apply_move(op.P, op.O, sq)
        c_ml = bb.legal_moves_list(cP, cO)
        pbook.put(cP, cO, best_move=c_ml[0] if c_ml else -1, score=opp_sc, depth=10)

    pbook.retrograde_backup(require_all_children=False)
    e_after = pbook.lookup(op.P, op.O)
    assert e_after is not None
    assert e_after.best_move == ml[0]
    assert math.isclose(e_after.score, 5.0, abs_tol=1e-5)
    assert e_after.depth == 6

    # 2. Player-integrated MCTS expansion using real FastCppPUCTPlayer visit/policy ranking
    model = _tiny_hopf_v5(seed=51)
    fp = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=12,
            batch_leaves=4,
            exact_root_empties=0,
            exact_leaf_empties=0,
            use_amp=False,
            use_cuda_graph=False,
        ),
        device="cpu",
    )
    try:
        mbook = XOTOpeningBook()
        mbook.expand_from_openings(openings[:1], player=fp, expand_plies=1, branch_factor=2)
        assert len(mbook) >= 3  # root + 2 MCTS-ranked children
        root_e = mbook.lookup(op.P, op.O)
        assert root_e is not None and root_e.best_move in ml
    finally:
        fp.close()
