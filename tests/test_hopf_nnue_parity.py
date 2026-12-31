"""Independent End-to-End Parity & Red-Team Audit Suite for Hopf-NNUE (`HOPFNNU1`).

Division 4 — Evaluation, Parity & Adversarial Red-Team Lead.

Audits:
1. Exports a seeded `HopfNNUE` (with non-zero weights across ALL 7 parameter tensors) to a
   temporary `.hnnue` file, loads it via `HopfNNUEEngine`, and asserts **exact `0` integer
   diff** across `100` diverse real XOT boards stratified across plies from
   `data/xot_overnight_2k_d6_e15.npz` against `HopfNNUEQuantized.eval_int16_reference`
   (both single-board `eval_raw` and vectorized `eval_batch`).
2. Verifies **exact `0` integer diff** across all `8` `D_4` board symmetries AND **exact
   `Z_2` color-swap symmetry** in `HopfNNUEEngine` (proving both `stm=0` and C++ internal
   `stm=1` paths via depth-1 minimax equivalence, `Z_2`-self-dual boards, incremental
   color-swapped game trajectories, and absolute reference cross-check).
3. Verifies `HopfNNUEEngine.search_fixed_depth(depth=4, use_mpc=0)` returns a strictly legal
   move with bit-identical deterministic score, move, and node count on repeat calls after
   `clear_tt()`, and verifies both `use_mpc=1` and `use_mpc=0` return strictly legal moves.
4. Verifies our local `Egaroucid 7.8.2 SIMD` executable launches cleanly (`-nobook -t 8 -l 1`),
   plays a valid opening move, and completes a 2-game paired smoke match against
   `HopfNNUEPlayer` without hanging or leaking subprocesses.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.models.hopf_nnue import (
    SCORE_CLAMP_Q8,
    HopfNNUE,
    HopfNNUEConfig,
    HopfNNUEQuantized,
    load_hnnue,
)
from othello_hopf.search.edax_bridge import (
    EgaroucidPlayer,
    find_egaroucid_binary,
    play_paired_xot_match,
)
from othello_hopf.search.hopf_nnue_engine import (
    HopfNNUEEngine,
    HopfNNUEPlayer,
    has_hopf_nnue_lib,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_XOT_NPZ_PATH = _REPO_ROOT / "data" / "xot_overnight_2k_d6_e15.npz"


# ---------------------------------------------------------------------------
# Deterministic Seeded Model & Real XOT Board Sampler
# ---------------------------------------------------------------------------


def _build_seeded_hopf_nnue(seed: int = 20261231) -> HopfNNUE:
    """Build a seeded `HopfNNUE` with rich non-zero weights in every tensor."""
    gen = torch.Generator().manual_seed(seed)
    model = HopfNNUE(HopfNNUEConfig(init_embed_std=0.15, init_lin_std=0.40))
    with torch.no_grad():
        model.acc_bias.normal_(0.0, 0.35, generator=gen)
        model.E_canon.normal_(0.0, 0.15, generator=gen)
        model.L_canon.normal_(0.0, 0.40, generator=gen)
        model.W1.normal_(0.0, 0.18, generator=gen)
        model.b1.normal_(0.0, 0.30, generator=gen)
        model.W2.normal_(0.0, 0.30, generator=gen)
        model.b2.normal_(0.0, 0.60, generator=gen)
    model.enforce_symmetries()
    model.eval()
    return model


def _sample_stratified_xot_boards(
    npz_path: Path,
    count: int = 100,
    seed: int = 42,
) -> list[tuple[int, int, int]]:
    """Sample `count` diverse real XOT `(P, O, ply)` boards stratified across all present plies."""
    assert npz_path.is_file(), f"Real XOT dataset not found at {npz_path}"
    data = np.load(npz_path)
    Ps = data["P"]
    Os = data["O"]
    n_total = int(Ps.shape[0])
    assert n_total >= count, f"Dataset has only {n_total} boards, need {count}"

    # Group indices by ply (`popcount(P | O) - 4`) so every game stage is covered
    by_ply: dict[int, list[int]] = {}
    for idx in range(n_total):
        p_i = int(Ps[idx])
        o_i = int(Os[idx])
        ply = ((p_i | o_i) & bb.MASK64).bit_count() - 4
        by_ply.setdefault(ply, []).append(idx)

    rng = random.Random(seed)
    plies_sorted = sorted(by_ply.keys())
    for ply in plies_sorted:
        rng.shuffle(by_ply[ply])

    selected: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    cursors = {ply: 0 for ply in plies_sorted}

    # Round-robin across all plies to maximize stage diversity
    while len(selected) < count:
        progressed = False
        for ply in plies_sorted:
            if len(selected) >= count:
                break
            bucket = by_ply[ply]
            while cursors[ply] < len(bucket):
                idx = bucket[cursors[ply]]
                cursors[ply] += 1
                pair = (int(Ps[idx]), int(Os[idx]))
                if pair not in seen:
                    seen.add(pair)
                    selected.append((pair[0], pair[1], ply))
                    progressed = True
                    break
        if not progressed:
            break

    assert len(selected) == count, f"Expected {count} unique XOT boards, got {len(selected)}"
    return selected


def _make_z2_self_dual_boards(count: int = 12, seed: int = 99) -> list[tuple[int, int]]:
    """Construct boards `(P, O)` satisfying `D4(P) == O` and `D4(O) == P` (exact Z2 self-dual).

    For any board where a `D_4` involution `g` swaps `P` and `O`, combining `D_4` invariance
    with `Z_2` color-swap symmetry forces `eval_raw(P, O) == eval_raw(O, P)` with exact `0` diff.
    """
    rng = random.Random(seed)
    boards: list[tuple[int, int]] = [(bb.INITIAL_P, bb.INITIAL_O)]
    # Symmetry 4 = horizontal flip (order 2, fixed-point-free on all 64 squares: c -> 7 - c)
    # Symmetry 5 = vertical flip (order 2, fixed-point-free on all 64 squares: r -> 7 - r)
    # Symmetry 2 = 180-deg rotation (order 2, fixed-point-free on all 64 squares: sq -> 63 - sq)
    involutions = (2, 4, 5)
    for _ in range(count - 1):
        sym = rng.choice(involutions)
        p_mask = 0
        o_mask = 0
        used = 0
        n_pairs = rng.randint(4, 24)
        candidates = list(range(64))
        rng.shuffle(candidates)
        added = 0
        for sq in candidates:
            partner = bb.D4_MAP[sym][sq]
            if sq == partner:
                continue
            b1 = 1 << sq
            b2 = 1 << partner
            if (used & (b1 | b2)) != 0:
                continue
            used |= b1 | b2
            p_mask |= b1
            o_mask |= b2
            added += 1
            if added >= n_pairs:
                break
        assert bb.transform_bitboard(p_mask, sym) == o_mask
        assert bb.transform_bitboard(o_mask, sym) == p_mask
        boards.append((p_mask, o_mask))
    return boards


@pytest.fixture(scope="module")
def exported_hnnue(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, HopfNNUEQuantized]:
    """Export a seeded `HopfNNUE` to a temp `.hnnue` and load its quantized reference."""
    assert has_hopf_nnue_lib(), "Compiled othello_hopf_nnue.dll is required for parity audit."
    out_dir = tmp_path_factory.mktemp("hopf_nnue_parity_audit")
    hnnue_path = out_dir / "seeded_audit.hnnue"

    model = _build_seeded_hopf_nnue(seed=20261231)
    n_bytes = model.export_hnnue(hnnue_path)
    assert n_bytes > 0 and hnnue_path.is_file()

    qmodel = load_hnnue(hnnue_path)
    qmodel.verify_symmetry_tables()
    return hnnue_path, qmodel


@pytest.fixture(scope="module")
def real_xot_100_boards() -> list[tuple[int, int, int]]:
    return _sample_stratified_xot_boards(_XOT_NPZ_PATH, count=100, seed=2026)


# ---------------------------------------------------------------------------
# Audit 1: Exact `0` Integer Diff Across 100 Diverse Real XOT Boards
# ---------------------------------------------------------------------------


def test_parity_exact_zero_diff_100_real_xot_boards(
    exported_hnnue: tuple[Path, HopfNNUEQuantized],
    real_xot_100_boards: list[tuple[int, int, int]],
) -> None:
    """Assert exact `0` integer diff across 100 stratified XOT boards (`eval_raw` & `eval_batch`)."""
    hnnue_path, qmodel = exported_hnnue
    plies = [ply for _, _, ply in real_xot_100_boards]
    assert len(real_xot_100_boards) == 100
    assert min(plies) <= 10 and max(plies) >= 54, (
        f"Expected wide ply coverage across XOT corpus, got [{min(plies)}, {max(plies)}]"
    )

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        ref_scores = np.empty(len(real_xot_100_boards), dtype=np.int32)
        max_abs_diff = 0
        for idx, (P, O, ply) in enumerate(real_xot_100_boards):
            ref = qmodel.eval_int16_reference(P, O)
            cpp = eng.eval_raw(P, O)
            ref_scores[idx] = ref
            diff = abs(cpp - ref)
            if diff > max_abs_diff:
                max_abs_diff = diff
            assert cpp == ref, (
                f"XOT board #{idx} (ply={ply}, P={P:#018x}, O={O:#018x}): "
                f"C++ eval_raw={cpp} != Python eval_int16_reference={ref}"
            )
            assert -SCORE_CLAMP_Q8 <= cpp <= SCORE_CLAMP_Q8

        assert max_abs_diff == 0

        # Also audit vectorized `eval_batch` for exact 0 diff
        Ps = np.array([b[0] for b in real_xot_100_boards], dtype=np.uint64)
        Os = np.array([b[1] for b in real_xot_100_boards], dtype=np.uint64)
        batch_scores = eng.eval_batch(Ps, Os)
        assert np.array_equal(batch_scores, ref_scores), (
            f"eval_batch max diff = {int(np.max(np.abs(batch_scores - ref_scores)))}"
        )


# ---------------------------------------------------------------------------
# Audit 2: Exact `0` Diff Across All 8 D4 Symmetries & Z2 Color-Swap Symmetry
# ---------------------------------------------------------------------------


def test_parity_exact_d4_and_z2_color_swap_symmetry(
    exported_hnnue: tuple[Path, HopfNNUEQuantized],
    real_xot_100_boards: list[tuple[int, int, int]],
) -> None:
    """Verify exact `0` diff across all 8 D4 symmetries AND Z2 color-swap in `HopfNNUEEngine`."""
    hnnue_path, qmodel = exported_hnnue
    subset = real_xot_100_boards[:32]

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        # 1. Exact D4 dihedral invariance (all 8 symmetries) across 32 diverse XOT boards
        for bi, (P, O, ply) in enumerate(subset):
            base_q8 = eng.eval_raw(P, O)
            for sym in range(8):
                tP = bb.transform_bitboard(P, sym)
                tO = bb.transform_bitboard(O, sym)
                sym_q8 = eng.eval_raw(tP, tO)
                assert sym_q8 == base_q8, (
                    f"D4 invariance violated on XOT board #{bi} (ply={ply}), sym={sym}: "
                    f"{sym_q8} != {base_q8}"
                )

            # 2a. Z2 color-swap check vs absolute reference (`(B=P, W=O, stm=0)` vs `(B=O, W=P, stm=1)`)
            ref_stm0 = qmodel.eval_int16_reference(P, O, stm=0, absolute=True)
            ref_stm1_swapped = qmodel.eval_int16_reference(O, P, stm=1, absolute=True)
            assert base_q8 == ref_stm0 == ref_stm1_swapped, (
                f"Z2 absolute reference mismatch on board #{bi}: "
                f"cpp={base_q8}, stm0={ref_stm0}, stm1_swap={ref_stm1_swapped}"
            )

        # 2b. Z2 color-swap DIRECTLY inside C++ `HopfNNUEEngine` `eval_state(..., stm=1)` vs `stm=0`:
        #     `search_fixed_depth(P, O, depth=1, use_mpc=False, exact_empties=0)` evaluates each
        #     child `(B', W')` via C++ `eval_state(child, stm=1)`, whereas `eval_raw(nP, nO)`
        #     evaluates `(B=W', W=B')` via C++ `eval_state(..., stm=0)`. Exact equality proves
        #     `eval_state(B', W', stm=1) == eval_state(W', B', stm=0)` inside the compiled C++ DLL!
        checked_depth1 = 0
        for P, O, ply in real_xot_100_boards:
            if not (10 <= ply <= 40):
                continue
            ml = bb.legal_moves_list(P, O)
            if len(ml) < 2:
                continue
            # Ensure every child has legal moves (no pass / terminal distortion at depth 1)
            children = [bb.apply_move(P, O, sq) for sq in ml]
            if any(bb.legal_moves(nP, nO) == 0 for nP, nO in children):
                continue
            eng.clear_tt()
            d1_res = eng.search_fixed_depth(P, O, depth=1, use_mpc=False, exact_empties=0)
            expected_best_q8 = max(-eng.eval_raw(nP, nO) for nP, nO in children)
            assert d1_res.score_q8 == expected_best_q8, (
                f"C++ Z2 stm=1 vs stm=0 mismatch at depth=1 (ply={ply}): "
                f"d1={d1_res.score_q8} != max(-eval_raw)={expected_best_q8}"
            )
            checked_depth1 += 1
            if checked_depth1 >= 15:
                break
        assert checked_depth1 >= 15

        # 2c. Z2 self-dual boards: `eval_raw(P, O) == eval_raw(O, P)` with exact 0 diff
        for idx, (P, O) in enumerate(_make_z2_self_dual_boards(count=12, seed=99)):
            v_po = eng.eval_raw(P, O)
            v_op = eng.eval_raw(O, P)
            assert v_po == v_op, f"Z2 self-dual board #{idx}: eval_raw(P,O)={v_po} != eval_raw(O,P)={v_op}"

        # 2d. Incremental C++ color-swapped trajectory audit (`stm0=0` vs swapped `(W0, B0, stm0=1)`)
        rng = random.Random(2026)
        B, W, stm = bb.INITIAL_P, bb.INITIAL_O, 0
        moves: list[int] = []
        for _ in range(30):
            P_cur, O_cur = (B, W) if stm == 0 else (W, B)
            ml = bb.legal_moves_list(P_cur, O_cur)
            if not ml:
                if bb.legal_moves(O_cur, P_cur) == 0:
                    break
                moves.append(-1)
                stm ^= 1
                continue
            sq = rng.choice(ml)
            flips = bb.compute_flips(P_cur, O_cur, sq)
            moves.append(sq)
            bit = 1 << sq
            if stm == 0:
                B = (B | bit | flips) & bb.MASK64
                W = (W ^ flips) & bb.MASK64
            else:
                W = (W | bit | flips) & bb.MASK64
                B = (B ^ flips) & bb.MASK64
            stm ^= 1
        assert len(moves) >= 20
        acc_d0, eval_d0 = eng.verify_incremental_game(bb.INITIAL_P, bb.INITIAL_O, 0, moves)
        acc_d1, eval_d1 = eng.verify_incremental_game(bb.INITIAL_O, bb.INITIAL_P, 1, moves)
        assert (acc_d0, eval_d0) == (0, 0)
        assert (acc_d1, eval_d1) == (0, 0)


# ---------------------------------------------------------------------------
# Audit 3: Fixed-Depth Search Legality, Determinism & MPC On/Off
# ---------------------------------------------------------------------------


def test_search_fixed_depth_determinism_and_mpc_legality(
    exported_hnnue: tuple[Path, HopfNNUEQuantized],
    real_xot_100_boards: list[tuple[int, int, int]],
) -> None:
    """Verify `search_fixed_depth(depth=4, use_mpc=0)` determinism and `use_mpc=1` vs `0` legality."""
    hnnue_path, _ = exported_hnnue
    # Pick 6 diverse midgame real XOT boards (plies 12..38) with >= 3 legal moves
    test_boards: list[tuple[int, int, int]] = []
    for P, O, ply in real_xot_100_boards:
        if 12 <= ply <= 38 and len(bb.legal_moves_list(P, O)) >= 3:
            test_boards.append((P, O, ply))
            if len(test_boards) >= 6:
                break
    assert len(test_boards) == 6

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        for bi, (P, O, ply) in enumerate(test_boards):
            legal_mask = bb.legal_moves(P, O)

            # Call 1 with use_mpc=0 (False) after clear_tt()
            eng.clear_tt()
            r1 = eng.search_fixed_depth(P, O, depth=4, use_mpc=0, exact_empties=0)  # type: ignore[arg-type]
            assert 0 <= r1.best_move < 64 and ((legal_mask >> r1.best_move) & 1) == 1, (
                f"Board #{bi} (ply={ply}): use_mpc=0 returned illegal move {r1.best_move}"
            )
            assert -SCORE_CLAMP_Q8 <= r1.score_q8 <= SCORE_CLAMP_Q8
            assert r1.nodes > 0

            # Repeat call after clear_tt(): MUST be strictly deterministic!
            eng.clear_tt()
            r2 = eng.search_fixed_depth(P, O, depth=4, use_mpc=0, exact_empties=0)  # type: ignore[arg-type]
            assert r2.score_q8 == r1.score_q8, (
                f"Board #{bi}: non-deterministic score_q8 ({r2.score_q8} != {r1.score_q8})"
            )
            assert r2.best_move == r1.best_move, (
                f"Board #{bi}: non-deterministic best_move ({r2.best_move} != {r1.best_move})"
            )
            assert r2.nodes == r1.nodes, (
                f"Board #{bi}: non-deterministic nodes ({r2.nodes} != {r1.nodes})"
            )

            # Call with use_mpc=1 (True): MUST also return a strictly legal move & bounded score!
            eng.clear_tt()
            r_mpc = eng.search_fixed_depth(
                P, O, depth=4, use_mpc=1, mpc_z=1.9, exact_empties=0  # type: ignore[arg-type]
            )
            assert 0 <= r_mpc.best_move < 64 and ((legal_mask >> r_mpc.best_move) & 1) == 1, (
                f"Board #{bi} (ply={ply}): use_mpc=1 returned illegal move {r_mpc.best_move}"
            )
            assert -SCORE_CLAMP_Q8 <= r_mpc.score_q8 <= SCORE_CLAMP_Q8
            assert r_mpc.nodes > 0


# ---------------------------------------------------------------------------
# Audit 4: Local Egaroucid 7.8.2 SIMD Launch, Opening Move & 2-Game Paired Match
# ---------------------------------------------------------------------------


def test_egaroucid_782_simd_smoke_and_paired_match_cleanup(
    exported_hnnue: tuple[Path, HopfNNUEQuantized],
) -> None:
    """Verify local `Egaroucid 7.8.2 SIMD` (`-nobook -t 8 -l 1`), opening legality, 2-game match & clean exit."""
    hnnue_path, _ = exported_hnnue
    eg_bin = find_egaroucid_binary()
    assert eg_bin is not None and eg_bin.is_file(), (
        "Local Egaroucid 7.8.2 SIMD binary not found under third_party/egaroucid/!"
    )
    assert "7_8_2" in eg_bin.name or "Egaroucid" in eg_bin.name

    openings = generate_balanced_xot_openings(num_openings=1, ply=8, seed=20261231, eval_depth=0)
    assert len(openings) == 1

    eg_proc_ref = None
    with EgaroucidPlayer(
        level=1,
        egaroucid_bin=eg_bin,
        threads=8,
        use_book=False,
        name="Egaroucid-7.8.2-L1-t8-nobook",
    ) as eg_player:
        cmd = eg_player._build_cmd()
        assert "-nobook" in cmd
        assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "8"
        assert "-l" in cmd and cmd[cmd.index("-l") + 1] == "1"

        # 1. Valid opening move from initial board
        open_sq = eg_player.select_move(bb.INITIAL_P, bb.INITIAL_O)
        init_legal = bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O)
        assert 0 <= open_sq < 64 and ((init_legal >> open_sq) & 1) == 1, (
            f"Egaroucid returned illegal opening move {open_sq}"
        )
        eg_proc_ref = eg_player._proc
        assert eg_proc_ref is not None and eg_proc_ref.poll() is None

        # 2. Complete 2-game paired XOT smoke match vs HopfNNUEPlayer (fast CPU smoke budget)
        with HopfNNUEPlayer(
            hnnue_path,
            time_limit_ms=8,
            num_threads=2,
            tt_mb=16,
            use_mpc=True,
            mpc_z=1.9,
            exact_empties=10,
            wdl_empties=12,
            name="HopfNNUE-Smoke",
        ) as nnue_player:
            match = play_paired_xot_match(
                nnue_player,
                eg_player,
                openings=openings,
                verbose=False,
            )
            assert match.total_games == 2
            assert match.wins_a + match.draws + match.losses_a == 2
            assert len(match.game_disc_diffs_a) == 2
            assert nnue_player.moves_played >= 40
            assert nnue_player.total_nodes > 0
            assert eg_player.positions_searched >= 40

    # 3. Verify zero leaked subprocesses after context exit
    assert eg_proc_ref is not None
    assert eg_proc_ref.poll() is not None, (
        f"Egaroucid subprocess (pid={eg_proc_ref.pid}) leaked / still running after close()!"
    )
