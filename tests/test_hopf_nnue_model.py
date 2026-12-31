"""Rigorous unit & invariant test suite for Hopf-NNUE (`HOPFNNU1`).

Verifies:
1. Exact 10-family / 42-instance / 114,696-state D4 orbit closure and Burnside quotient counts.
2. Exact bit-for-bit parity of Python SWAR+Kogge-Stone `chi_bc` stability vs `othello_core.dll`.
3. Exact 6-op AVX2 `_mm256_mulhi_epi16(u << 4, v << 4)` == `(u * v) >> 8` identity over all 262,144 pairs.
4. Exact `D_4` dihedral invariance (`0` integer diff across all 8 transforms on 50 random boards, `< 1e-5` float diff).
5. Exact `Z_2` color-conjugation consistency (`eval(B, W, stm=0) == eval(W, B, stm=1)` with `0` integer diff).
6. Exact incremental accumulator update + undo across 100 real Othello move sequences (`0` diff vs from-scratch),
   plus overflow-safety stress test at maximum legal `int16` parameter bounds.
7. Bit-exact `HOPFNNU1` (`.hnnue`) binary export/reload round-trip, exact byte size, and CRC32 corruption detection.
8. Float-vs-quantized agreement and finite gradient flow in both float and STE QAT modes.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.models.hopf_nnue import (
    ACC_BIAS_MAX_INT16,
    ACC_SCALE,
    E_MAX_INT16,
    LIN_MAX_INT16,
    LIN_SCALE,
    NUM_E_ORBITS,
    NUM_FAMILIES,
    NUM_INSTANCES,
    NUM_L_ORBITS,
    NUM_STAGES,
    SCORE_SCALE,
    TOTAL_STATES,
    HopfNNUE,
    HopfNNUEConfig,
    HopfNNUEQuantized,
    MpcEntry,
    compute_chi_bc_swar_py,
    default_mpc_table,
    export_hnnue,
    extract_global_features_int16,
    extract_hopf_nnue_batch,
    get_hopf_nnue_tables,
    load_hnnue,
    stage_from_bitboards,
)


# ---------------------------------------------------------------------------
# Helpers: Generate Realistic Reachable Othello Boards & Game Sequences
# ---------------------------------------------------------------------------

def _generate_random_games(
    num_games: int, seed: int = 2026
) -> list[list[tuple[int, int, int, int, int]]]:
    """Play random legal Othello games in absolute `(B, W)` coordinates.

    Each step tuple is `(B, W, stm, move_sq, flips)` BEFORE applying `move_sq` (`-1` = pass).
    """
    rng = random.Random(seed)
    games: list[list[tuple[int, int, int, int, int]]] = []
    for _ in range(num_games):
        B, W = bb.INITIAL_P, bb.INITIAL_O
        stm = 0
        steps: list[tuple[int, int, int, int, int]] = []
        while True:
            P, O = (B, W) if stm == 0 else (W, B)
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                steps.append((B, W, stm, -1, 0))
                stm ^= 1
                continue
            sq = rng.choice(moves)
            flips = bb.compute_flips(P, O, sq)
            steps.append((B, W, stm, sq, flips))
            bit = 1 << sq
            if stm == 0:
                B = (B | bit | flips) & bb.MASK64
                W = (W ^ flips) & bb.MASK64
            else:
                W = (W | bit | flips) & bb.MASK64
                B = (B ^ flips) & bb.MASK64
            stm ^= 1
        games.append(steps)
    return games


def _sample_random_boards(n: int, seed: int = 42) -> list[tuple[int, int, int]]:
    """Sample `n` diverse reachable `(B, W, stm)` boards spanning early, mid, and endgame."""
    rng = random.Random(seed)
    games = _generate_random_games(max(20, n // 3), seed=seed)
    pool: list[tuple[int, int, int]] = []
    for g in games:
        for B, W, stm, _sq, _flips in g:
            pool.append((B, W, stm))
    rng.shuffle(pool)
    return pool[:n]


def _make_nonzero_random_model(seed: int = 1234) -> HopfNNUE:
    """Create a `HopfNNUE` with non-zero random weights across ALL 7 parameter tensors."""
    gen = torch.Generator().manual_seed(seed)
    model = HopfNNUE(HopfNNUEConfig(init_embed_std=0.12, init_lin_std=0.25))
    with torch.no_grad():
        model.acc_bias.normal_(0.0, 0.25, generator=gen)
        model.E_canon.normal_(0.0, 0.12, generator=gen)
        model.L_canon.normal_(0.0, 0.25, generator=gen)
        model.W1.normal_(0.0, 0.15, generator=gen)
        model.b1.normal_(0.0, 0.20, generator=gen)
        model.W2.normal_(0.0, 0.25, generator=gen)
        model.b2.normal_(0.0, 0.50, generator=gen)
    model.enforce_symmetries()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Test 1: Pattern Families, D4 Closure, Burnside Orbits, Parameter Counts
# ---------------------------------------------------------------------------

def test_pattern_families_d4_closure_and_counts() -> None:
    tbl = get_hopf_nnue_tables()
    assert len(tbl.families) == NUM_FAMILIES == 10
    assert tbl.instance_squares.shape == (NUM_INSTANCES, 10)
    assert TOTAL_STATES == 114_696
    assert NUM_E_ORBITS == 61_344
    assert NUM_L_ORBITS == 30_505

    # Verify strict D4 closure (bijection modulo mirror perm) for every family
    inst_cursor = 0
    for fam in tbl.families:
        L = fam.length
        mperm = fam.mirror_perm
        assert all(mperm[mperm[k]] == k for k in range(L))
        insts = [
            tuple(int(tbl.instance_squares[inst_cursor + i, k]) for k in range(L))
            for i in range(fam.num_instances)
        ]
        inst_cursor += fam.num_instances

        allowed: dict[tuple[int, ...], int] = {}
        for i, p in enumerate(insts):
            allowed[p] = i
            allowed[tuple(p[mperm[k]] for k in range(L))] = i

        for sym in range(8):
            seen_i = set()
            for p in insts:
                gp = tuple(bb.D4_MAP[sym][q] for q in p)
                assert gp in allowed, f"Family {fam.name} not closed under D4 sym={sym}"
                seen_i.add(allowed[gp])
            assert len(seen_i) == fam.num_instances

    assert inst_cursor == NUM_INSTANCES

    # Incidence bounds: min=4, avg=5.0625, max=8
    assert int(tbl.sq_incidence_count.min()) == 4
    assert int(tbl.sq_incidence_count.max()) == 8
    assert int(tbl.sq_incidence_count.sum()) == 324

    # Verify involutions & commutation on all 114,696 states
    mu = tbl.mirror_global
    kap = tbl.swap_global
    assert np.array_equal(mu[mu], np.arange(TOTAL_STATES))
    assert np.array_equal(kap[kap], np.arange(TOTAL_STATES))
    assert np.array_equal(mu[kap], kap[mu])

    # Verify exact parameter counts
    model = HopfNNUE()
    counts = model.param_counts()
    assert counts["canonical_total"] == 2_471_510
    assert counts["canonical_acc_bias"] == 32
    assert counts["canonical_E"] == 61_344 * 32
    assert counts["canonical_L"] == 15 * 30_505
    assert counts["canonical_mlp"] == 15 * (32 * 104 + 32 + 32 + 1)
    assert counts["materialized_total"] == 9_111_911


# ---------------------------------------------------------------------------
# Test 2: Exact `chi_bc` Stability & Global Feature Parity vs `othello_core.dll`
# ---------------------------------------------------------------------------

def test_chi_bc_and_global_features_match_cpp_core() -> None:
    assert bb.has_cpp_core(), "Compiled othello_core.dll must be active for C++ parity verification"

    # 120 reachable game boards + 30 synthetic corner/full-line edge cases = 150 boards
    boards = [(B, W) for B, W, _ in _sample_random_boards(120, seed=777)]
    rng = random.Random(999)
    # Add corner-heavy / full-row / full-col / full-diag stress boards
    boards.append((bb.CORNER_MASK, 0))
    boards.append((0, bb.CORNER_MASK))
    boards.append((bb.RANK_1 | bb.FILE_A, bb.RANK_8 | bb.FILE_H))
    boards.append((0xFFFFFFFF00000000, 0x00000000FFFFFFFF))
    boards.append((0x00000000000000FF, 0x000000000000FF00))
    for _ in range(25):
        occ = rng.getrandbits(64)
        # Ensure corner presence frequently to trigger deep stability propagation
        occ |= (rng.getrandbits(4) & 1) * (1 << 0)
        occ |= ((rng.getrandbits(4) >> 1) & 1) * (1 << 7)
        occ |= ((rng.getrandbits(4) >> 2) & 1) * (1 << 56)
        occ |= ((rng.getrandbits(4) >> 3) & 1) * (1 << 63)
        p_mask = rng.getrandbits(64)
        P = occ & p_mask
        O = occ & (~p_mask & bb.MASK64)
        boards.append((P, O))

    assert len(boards) == 150
    for P, O in boards:
        cpp_sp, cpp_so = bb.compute_stable_discs(P, O)
        py_swar_sp, py_swar_so = compute_chi_bc_swar_py(P, O)
        py_ref_sp, py_ref_so = bb.compute_stable_discs_py(P, O)
        assert (py_swar_sp, py_swar_so) == (cpp_sp, cpp_so), (
            f"SWAR chi_bc mismatch on P={P:#x}, O={O:#x}: "
            f"py=({py_swar_sp:#x}, {py_swar_so:#x}) vs cpp=({cpp_sp:#x}, {cpp_so:#x})"
        )
        assert (py_ref_sp, py_ref_so) == (cpp_sp, cpp_so)

        g_cpp = extract_global_features_int16(P, O, use_cpp_core=True)
        g_py = extract_global_features_int16(P, O, use_cpp_core=False)
        assert np.array_equal(g_cpp, g_py), f"Global features mismatch: {g_cpp} vs {g_py}"


# ---------------------------------------------------------------------------
# Test 3: Exhaustive AVX2 `mulhi_epi16(u << 4, v << 4) == (u * v) >> 8` Proof
# ---------------------------------------------------------------------------

def test_avx2_hopf_quadrature_exact_identity_exhaustive() -> None:
    vals = np.arange(-256, 256, dtype=np.int32)
    u, v = np.meshgrid(vals, vals, indexing="ij")
    # Exact scalar definition: (int32(u) * int32(v)) >> 8
    q_scalar = (u * v) >> 8
    # Exact AVX2 `_mm256_mulhi_epi16(_mm256_slli_epi16(u, 4), _mm256_slli_epi16(v, 4))`
    u_s4 = (u << 4).astype(np.int16)
    v_s4 = (v << 4).astype(np.int16)
    assert np.array_equal(u_s4.astype(np.int32), u << 4)
    assert np.array_equal(v_s4.astype(np.int32), v << 4)
    q_avx2 = (u_s4.astype(np.int32) * v_s4.astype(np.int32)) >> 16

    assert np.array_equal(q_scalar, q_avx2)
    assert int(q_scalar.min()) == -255
    assert int(q_scalar.max()) == 256


# ---------------------------------------------------------------------------
# Test 4: Exact D4 Dihedral Invariance (0 Int Diff, <1e-5 Float Diff, 50 Boards)
# ---------------------------------------------------------------------------

def test_d4_invariance_exact_zero_int_and_float() -> None:
    model = _make_nonzero_random_model(seed=2027)
    qmodel = model.quantize_to_hopf_nnue()
    qmodel.verify_symmetry_tables()

    boards = _sample_random_boards(50, seed=101)
    assert len(boards) == 50

    max_float_diff = 0.0
    for B, W, stm in boards:
        ref_int = qmodel.eval_int16_reference(B, W, stm=stm, absolute=True)
        ref_flt = model.eval_float(B, W, stm=stm, absolute=True)
        for sym in range(1, 8):
            tB = bb.transform_bitboard(B, sym)
            tW = bb.transform_bitboard(W, sym)
            got_int = qmodel.eval_int16_reference(tB, tW, stm=stm, absolute=True)
            got_flt = model.eval_float(tB, tW, stm=stm, absolute=True)
            assert got_int == ref_int, (
                f"D4 int mismatch sym={sym} stm={stm}: {got_int} != {ref_int}"
            )
            diff_f = abs(got_flt - ref_flt)
            if diff_f > max_float_diff:
                max_float_diff = diff_f
            assert diff_f < 1e-5, f"D4 float mismatch sym={sym}: {diff_f}"

    assert max_float_diff < 1e-5


# ---------------------------------------------------------------------------
# Test 5: Exact Z2 Color-Conjugation Equivariance (0 Int Diff, <1e-5 Float Diff)
# ---------------------------------------------------------------------------

def test_z2_color_conjugation_exact_zero_diff() -> None:
    model = _make_nonzero_random_model(seed=3031)
    qmodel = model.quantize_to_hopf_nnue()

    boards = _sample_random_boards(50, seed=202)
    for B, W, _ in boards:
        # Absolute (B, W, stm=0) MUST equal absolute (W, B, stm=1) AND player-relative (B, W)
        s_abs0 = qmodel.eval_int16_reference(B, W, stm=0, absolute=True)
        s_abs1 = qmodel.eval_int16_reference(W, B, stm=1, absolute=True)
        s_rel = qmodel.eval_int16_reference(B, W, absolute=False)
        assert s_abs0 == s_abs1 == s_rel, f"Z2 int diff: {s_abs0}, {s_abs1}, {s_rel}"

        # Also check reverse direction (W, B, stm=0) == (B, W, stm=1)
        r_abs0 = qmodel.eval_int16_reference(W, B, stm=0, absolute=True)
        r_abs1 = qmodel.eval_int16_reference(B, W, stm=1, absolute=True)
        assert r_abs0 == r_abs1, f"Z2 reverse int diff: {r_abs0} vs {r_abs1}"

        # Float parity
        f_abs0 = model.eval_float(B, W, stm=0, absolute=True)
        f_abs1 = model.eval_float(W, B, stm=1, absolute=True)
        f_rel = model.eval_float(B, W, absolute=False)
        assert abs(f_abs0 - f_abs1) < 1e-5
        assert abs(f_abs0 - f_rel) < 1e-5


# ---------------------------------------------------------------------------
# Test 6: Incremental Accumulator + Undo Across 100 Real Move Sequences
# ---------------------------------------------------------------------------

def test_incremental_accumulator_exact_zero_diff_100_sequences() -> None:
    model = _make_nonzero_random_model(seed=4049)
    qmodel = model.quantize_to_hopf_nnue()

    games = _generate_random_games(100, seed=555)
    assert len(games) == 100

    total_plies = 0
    passes_seen = 0
    for game_idx, steps in enumerate(games):
        B, W = bb.INITIAL_P, bb.INITIAL_O
        acc_state = qmodel.init_accumulator(B, W)
        stm = 0

        # Check every ply in the first 10 full games, and 15 plies each across all 100 games
        # so we validate >1,800 exact incremental updates including full-game endgames & passes!
        check_all = game_idx < 10
        history: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []

        for ply, (step_B, step_W, step_stm, sq, flips) in enumerate(steps):
            assert step_B == acc_state.B and step_W == acc_state.W and step_stm == stm
            if sq < 0:
                passes_seen += 1

            # Snapshot before move for undo verification on first 5 games
            if game_idx < 5:
                history.append((sq, flips, stm, acc_state.global_idx.copy(), acc_state.acc.copy()))

            qmodel.update_accumulator_move(acc_state, sq, flips, stm)
            stm ^= 1
            total_plies += 1

            if check_all or (ply % 4 == 0) or (ply == len(steps) - 1):
                scratch = qmodel.init_accumulator(acc_state.B, acc_state.W)
                assert np.array_equal(acc_state.global_idx, scratch.global_idx), (
                    f"global_idx drift at game={game_idx}, ply={ply}"
                )
                assert np.array_equal(acc_state.acc, scratch.acc), (
                    f"acc drift at game={game_idx}, ply={ply}"
                )
                inc_score = qmodel.eval_from_accumulator(acc_state, stm)
                ref_score = qmodel.eval_int16_reference(
                    acc_state.B, acc_state.W, stm=stm, absolute=True
                )
                assert inc_score == ref_score, (
                    f"eval drift at game={game_idx}, ply={ply}: {inc_score} != {ref_score}"
                )

        # Verify exact reversible undo back to initial position on first 5 full games
        if game_idx < 5:
            for sq, flips, move_stm, prev_gidx, prev_acc in reversed(history):
                qmodel.undo_accumulator_move(acc_state, sq, flips, move_stm)
                assert np.array_equal(acc_state.global_idx, prev_gidx)
                assert np.array_equal(acc_state.acc, prev_acc)
            assert acc_state.B == bb.INITIAL_P and acc_state.W == bb.INITIAL_O

    assert total_plies >= 5000
    assert passes_seen > 0


def test_int16_accumulator_overflow_impossible_at_extreme_bounds() -> None:
    """Stress-test `acc_bias = +512`, `E = +740` (and negative) to prove zero int16 wraparound."""
    model = HopfNNUE()
    with torch.no_grad():
        model.acc_bias.fill_(ACC_BIAS_MAX_INT16 / ACC_SCALE)
        model.E_canon.fill_(E_MAX_INT16 / ACC_SCALE)
    qmodel = model.quantize_to_hopf_nnue()

    # Exact maximum possible accumulator = 512 + 42 * 740 = 31,592 < 32,767
    st = qmodel.init_accumulator(bb.INITIAL_P, bb.INITIAL_O)
    assert np.all(st.acc == ACC_BIAS_MAX_INT16 + NUM_INSTANCES * E_MAX_INT16)

    # Now put alternating signs +-740 and verify incremental matches exact int64 arithmetic
    rng = np.random.default_rng(7)
    with torch.no_grad():
        signs = rng.choice([-1.0, 1.0], size=model.E_canon.shape).astype(np.float32)
        model.E_canon.copy_(torch.from_numpy(signs * (E_MAX_INT16 / ACC_SCALE)))
        model.acc_bias.fill_(ACC_BIAS_MAX_INT16 / ACC_SCALE)
    qmodel2 = model.quantize_to_hopf_nnue()

    games = _generate_random_games(2, seed=88)
    state = qmodel2.init_accumulator(bb.INITIAL_P, bb.INITIAL_O)
    for _B, _W, stm, sq, flips in games[0]:
        qmodel2.update_accumulator_move(state, sq, flips, stm)
        # Compare against overflow-proof int64 sum from scratch
        exact_64 = np.concatenate([qmodel2.acc_bias, qmodel2.acc_bias]).astype(np.int64)
        for g in state.global_idx:
            exact_64 += qmodel2.E[g].astype(np.int64)
        assert int(np.max(np.abs(exact_64))) <= 32_767
        assert np.array_equal(state.acc.astype(np.int64), exact_64)


# ---------------------------------------------------------------------------
# Test 7: Bit-Exact `HOPFNNU1` (`.hnnue`) Binary Export, Reload & CRC32 Check
# ---------------------------------------------------------------------------

def test_hnnue_binary_export_reload_and_crc32(tmp_path: Path) -> None:
    model = _make_nonzero_random_model(seed=7001)
    qmodel = model.quantize_to_hopf_nnue()
    mpc = default_mpc_table()
    assert len(mpc) == 15 * 16 == 240

    out_file = tmp_path / "test_model.hnnue"
    n_bytes = export_hnnue(model, out_file, mpc_table=mpc)
    assert n_bytes == 18_228_720
    assert out_file.stat().st_size == 18_228_720

    reloaded = load_hnnue(out_file)
    reloaded.verify_symmetry_tables()

    assert np.array_equal(reloaded.acc_bias, qmodel.acc_bias)
    assert np.array_equal(reloaded.E, qmodel.E)
    assert np.array_equal(reloaded.L, qmodel.L)
    assert np.array_equal(reloaded.W1, qmodel.W1)
    assert np.array_equal(reloaded.b1, qmodel.b1)
    assert np.array_equal(reloaded.W2, qmodel.W2)
    assert np.array_equal(reloaded.b2, qmodel.b2)
    assert reloaded.flags == qmodel.flags
    assert len(reloaded.mpc_table) == len(mpc)
    for e1, e2 in zip(reloaded.mpc_table, mpc):
        assert e1.d_shallow == e2.d_shallow
        assert e1.d_deep == e2.d_deep
        assert e1.stage == e2.stage
        assert abs(e1.a - e2.a) < 1e-6
        assert abs(e1.b - e2.b) < 1e-6
        assert abs(e1.sigma - e2.sigma) < 1e-6

    # Bit-exact evaluation parity across 50 random boards
    for B, W, stm in _sample_random_boards(50, seed=303):
        assert reloaded.eval_int16_reference(B, W, stm=stm, absolute=True) == (
            qmodel.eval_int16_reference(B, W, stm=stm, absolute=True)
        )

    # Custom MPC table length support
    custom_mpc = [MpcEntry(d_shallow=2, d_deep=6, stage=4, a=1.02, b=-0.15, sigma=2.75)]
    out_custom = tmp_path / "custom_mpc.hnnue"
    n_custom = export_hnnue(qmodel, out_custom, mpc_table=custom_mpc)
    assert n_custom == 18_224_880 + 16
    rel_custom = load_hnnue(out_custom)
    assert len(rel_custom.mpc_table) == 1
    assert rel_custom.mpc_table[0].d_deep == 6

    # CRC32 corruption detection: flip 1 bit in payload
    raw = bytearray(out_file.read_bytes())
    raw[1024] ^= 0x01
    with pytest.raises(ValueError, match="CRC32"):
        HopfNNUEQuantized.from_bytes(bytes(raw))

    # Bad magic detection
    bad_magic = bytearray(out_file.read_bytes())
    bad_magic[0:8] = b"BADMAGIC"
    with pytest.raises(ValueError, match="magic"):
        HopfNNUEQuantized.from_bytes(bytes(bad_magic))


# ---------------------------------------------------------------------------
# Test 8: Float-vs-Quantized Fidelity & QAT Backward Gradient Flow
# ---------------------------------------------------------------------------

def test_float_vs_quantized_fidelity_and_qat_gradients() -> None:
    model = _make_nonzero_random_model(seed=9001)
    qmodel = model.quantize_to_hopf_nnue()

    boards = _sample_random_boards(40, seed=404)
    errs = []
    for B, W, stm in boards:
        f_val = model.eval_float(B, W, stm=stm, absolute=True)
        q_val = qmodel.eval_int16_reference(B, W, stm=stm, absolute=True) / float(SCORE_SCALE)
        errs.append(abs(f_val - q_val))
    mae = float(np.mean(errs))
    assert mae < 0.08, f"Float-vs-quantized MAE unexpectedly large: {mae:.4f} discs"

    # Batched forward + backward in both float and STE QAT modes
    Bs = [b[0] for b in boards[:16]]
    Ws = [b[1] for b in boards[:16]]
    stms = [b[2] for b in boards[:16]]
    g_idx, g_feats, stages = extract_hopf_nnue_batch(Bs, Ws, stm=stms, absolute=True)
    t_idx = torch.from_numpy(g_idx)
    t_gf = torch.from_numpy(g_feats)
    t_st = torch.from_numpy(stages)
    t_stm = torch.tensor(stms, dtype=torch.int64)
    targets = torch.linspace(-10.0, 10.0, 16)

    for quant_aware in (False, True):
        model.train()
        model.zero_grad(set_to_none=True)
        preds = model(t_idx, t_gf, t_st, t_stm, quant_aware=quant_aware)
        assert preds.shape == (16,)
        loss = torch.nn.functional.mse_loss(preds, targets)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing grad for {name} (qat={quant_aware})"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            assert float(param.grad.abs().sum()) > 0.0, f"Zero grad for {name} (qat={quant_aware})"

    # Stage boundary sanity check
    assert stage_from_bitboards(bb.INITIAL_P, bb.INITIAL_O) == 0
    assert stage_from_bitboards(bb.MASK64, 0) == 14
    assert stage_from_bitboards(0, 0) == 0
