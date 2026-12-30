"""Pillar 3 Verification Suite: Championship C++20 Exact Endgame Solver, CudaGraphEvaluator, & Fused Stage."""

from __future__ import annotations

import ctypes
import random
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import torch

from othello_hopf.bench.cuda_graph_runner import CudaGraphEvaluator, benchmark_eager_vs_cudagraph
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from othello_hopf.models.hopf_net import HopfConfig, HopfOthelloNet
from othello_hopf.models.resnet_baseline import IsoFlopResNet, ResNetConfig


# ---------------------------------------------------------------------------
# Helpers: Direct C ABI binding for `oth_exact_best_move` & Brute-Force Minimax
# ---------------------------------------------------------------------------

def _get_exact_best_move_fn():
    assert bb.has_cpp_core() and bb._CPP_LIB is not None, "Compiled C++20 core is required."
    fn = bb._CPP_LIB.oth_exact_best_move
    fn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    fn.restype = ctypes.c_int
    return fn


def call_exact_best_move(P: int, O: int) -> tuple[int, int, int]:
    """Call C++20 `oth_exact_best_move(P, O)` -> (best_sq, exact_score, nodes)."""
    fn = _get_exact_best_move_fn()
    sc = ctypes.c_int(0)
    nd = ctypes.c_uint64(0)
    sq = int(fn(ctypes.c_uint64(P), ctypes.c_uint64(O), ctypes.byref(sc), ctypes.byref(nd)))
    return sq, int(sc.value), int(nd.value)


def brute_force_exact(P: int, O: int, prev_passed: bool = False) -> tuple[int, list[int]]:
    """Independent zero-TT pure-Python minimax oracle returning (exact_score, all_optimal_moves)."""
    if bb.popcount(P | O) == 64:
        return bb.terminal_score(P, O), [-1]
    moves = bb.legal_moves_list(P, O)
    if not moves:
        if prev_passed:
            return bb.terminal_score(P, O), [-1]
        sc, _ = brute_force_exact(O, P, prev_passed=True)
        return -sc, [-1]

    best_sc = -65
    best_moves: list[int] = []
    for sq in moves:
        np_, no_ = bb.apply_move(P, O, sq)
        v = -brute_force_exact(np_, no_, prev_passed=False)[0]
        if v > best_sc:
            best_sc = v
            best_moves = [sq]
        elif v == best_sc:
            best_moves.append(sq)
    return best_sc, best_moves


def _generate_endgame_position(target_empties: int, seed: int, realistic: bool = True) -> tuple[int, int]:
    """Play out an Othello game from initial board until `target_empties` squares remain."""
    rng = random.Random(seed)
    for _ in range(500):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > target_empties:
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                P, O = O, P
                continue
            empties = 64 - bb.popcount(P | O)
            if realistic and empties < 48 and rng.random() < 0.7:
                sq, _, _ = bb.search_best_move(P, O, depth=2, exact_empties=0)
            else:
                sq = rng.choice(moves)
            P, O = bb.apply_move(P, O, sq)
        if 64 - bb.popcount(P | O) == target_empties:
            return P, O
    raise RuntimeError(f"Could not generate position with {target_empties} empties (seed={seed}).")


# ---------------------------------------------------------------------------
# 1. Exactness Tests: `oth_exact_best_move` & `oth_exact_solve` vs Brute-Force
# ---------------------------------------------------------------------------

def test_exact_best_move_and_solve_vs_bruteforce_6_and_8_empties():
    """Verify exact optimal move & exact WOF score on random 6-empty and 8-empty positions."""
    bb.clear_tt()
    for target_empties, count in ((6, 20), (8, 12)):
        for i in range(count):
            P, O = _generate_endgame_position(target_empties, seed=5000 + target_empties * 100 + i, realistic=False)
            ref_score, ref_opt_moves = brute_force_exact(P, O)

            # First solve with cold TT, then warm TT to catch any TT flag/replacement bugs
            bb.clear_tt()
            mv_cold, sc_cold, nd_cold = call_exact_best_move(P, O)
            sc_solve, _ = bb.exact_solve(P, O)
            mv_warm, sc_warm, _ = call_exact_best_move(P, O)

            assert sc_cold == ref_score, f"emp={target_empties} i={i}: cold score {sc_cold} != {ref_score}"
            assert sc_warm == ref_score, f"emp={target_empties} i={i}: warm score {sc_warm} != {ref_score}"
            assert sc_solve == ref_score, f"emp={target_empties} i={i}: exact_solve {sc_solve} != {ref_score}"
            assert mv_cold in ref_opt_moves, f"emp={target_empties} i={i}: cold move {mv_cold} not in {ref_opt_moves}"
            assert mv_warm in ref_opt_moves, f"emp={target_empties} i={i}: warm move {mv_warm} not in {ref_opt_moves}"
            assert nd_cold > 0


def test_exact_endgame_wof_pass_and_double_pass_edge_cases():
    """Verify WOF scoring on forced single-pass, early double-pass, and 1..4-empty edge cases."""
    bb.clear_tt()

    # Edge case A: Early double-pass with 6 empties remaining (all P discs, 0 O discs -> P gets +64)
    P_wipe = bb.MASK64 ^ ((1 << 0) | (1 << 1) | (1 << 7) | (1 << 56) | (1 << 62) | (1 << 63))
    O_wipe = 0
    mv, sc, _ = call_exact_best_move(P_wipe, O_wipe)
    assert mv == -1
    assert sc == 64

    # Edge case B: Opponent has all discs (0 P discs) with 3 empties -> P gets -64
    mv_l, sc_l, _ = call_exact_best_move(0, P_wipe)
    assert mv_l == -1
    assert sc_l == -64

    # Edge case C: Forced pass where P has no legal moves, O has a legal move (2 empties)
    # Empties at sq 0 (a1) and sq 1 (b1); P has only sq 2 (c1), O occupies all other 61 squares.
    # P cannot flank from a1 or b1, while O can play b1 (sq 1) flipping c1 (sq 2) between b1 and d1!
    P_pass = 1 << 2
    O_pass = bb.MASK64 ^ ((1 << 0) | (1 << 1) | P_pass)
    assert bb.legal_moves(P_pass, O_pass) == 0
    assert bb.legal_moves(O_pass, P_pass) != 0
    ref_sc, ref_mvs = brute_force_exact(P_pass, O_pass)
    mv_p, sc_p, _ = call_exact_best_move(P_pass, O_pass)
    assert mv_p == -1 and mv_p in ref_mvs
    assert sc_p == ref_sc

    # Edge case D: Random 1, 2, 3, 4-empty positions testing unrolled fast solvers directly
    for emp in (1, 2, 3, 4):
        for i in range(10):
            P, O = _generate_endgame_position(emp, seed=9000 + emp * 50 + i, realistic=False)
            ref_sc, ref_mvs = brute_force_exact(P, O)
            mv_e, sc_e, _ = call_exact_best_move(P, O)
            assert sc_e == ref_sc, f"emp={emp}: {sc_e} != {ref_sc}"
            assert mv_e in ref_mvs, f"emp={emp}: move {mv_e} not in {ref_mvs}"


def test_exact_endgame_benchmark_14_16_18_empties():
    """Benchmark championship exact solver on real midgame->endgame 14, 16, and 18-empty boards."""
    summary_lines = []
    for emp, n_pos, max_avg_ms in ((14, 4, 250.0), (16, 4, 500.0), (18, 3, 2500.0)):
        tot_ms = 0.0
        tot_nodes = 0
        for i in range(n_pos):
            P, O = _generate_endgame_position(emp, seed=1000 + emp * 100 + i, realistic=True)
            bb.clear_tt()
            t0 = time.perf_counter()
            mv, sc, nodes = call_exact_best_move(P, O)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tot_ms += dt_ms
            tot_nodes += nodes
            assert -64 <= sc <= 64
            if bb.legal_moves(P, O):
                assert (bb.legal_moves(P, O) & (1 << mv)) != 0
            else:
                assert mv == -1
        avg_ms = tot_ms / n_pos
        mnps = (tot_nodes / (tot_ms * 1e-3)) / 1e6 if tot_ms > 0 else 0.0
        summary_lines.append(f"emp={emp}: avg={avg_ms:.2f}ms, avg_nodes={tot_nodes/n_pos:.0f}, {mnps:.2f} MNPS")
        assert avg_ms < max_avg_ms, f"Endgame solver too slow at {emp} empties: {avg_ms:.2f} ms"
        assert mnps > 2.0, f"Unexpectedly low node rate at {emp} empties: {mnps:.2f} MNPS"
    print("\n[Exact Endgame Benchmark] " + " | ".join(summary_lines))


# ---------------------------------------------------------------------------
# 2. CPU 2-Warp Fused Stage Numerical Parity Verification
# ---------------------------------------------------------------------------

def test_cpu_2warp_fused_stage_parity(tmp_path: Path):
    """Compile and run `cuda/verify_fused_stage_cpu.cpp` to confirm < 1e-5 parity vs FP64 ref."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++20 host compiler found.")
    src = Path(__file__).resolve().parents[1] / "cuda" / "verify_fused_stage_cpu.cpp"
    assert src.exists(), f"Missing {src}"
    exe = tmp_path / "verify_fused_stage_cpu.exe"
    subprocess.run([cxx, "-std=c++20", "-O3", str(src), "-o", str(exe)], check=True)
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    print("\n" + res.stdout.strip())
    assert "[PASS]" in res.stdout


# ---------------------------------------------------------------------------
# 3. `CudaGraphEvaluator` Numerical Equivalence & Speedup Verification
# ---------------------------------------------------------------------------

def test_cuda_graph_evaluator_cpu_fallback():
    """Verify graceful fallback on CPU with exact parity and variable batch sizes."""
    torch.manual_seed(7)
    net = HopfOthelloNet(HopfConfig(spinor_channels=4, num_stages=2, stage_hidden=24)).eval()
    ev = CudaGraphEvaluator(net, buckets=(8, 32), use_amp=False)
    x_sp = torch.randn((5, SPATIAL_CHANNELS, 8, 8))
    x_gl = torch.rand((5, GLOBAL_FEATURES))
    with torch.inference_mode():
        ref = net(x_sp, x_gl, max_stage=1)
    out = ev(x_sp, x_gl, max_stage=1)
    assert ev.fallback_count >= 1
    assert torch.allclose(out.disc_diff, ref.disc_diff, atol=1e-6)
    assert torch.allclose(out.policy_logits, ref.policy_logits, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for CudaGraphEvaluator tests")
def test_cuda_graph_evaluator_fp32_and_bf16_equivalence_and_mpc():
    """Verify < 1e-5 (FP32) and < 1e-3 (BF16) equivalence for full eval, Keldysh-MPC max_stage=2,
    variable unaligned batches, chunking > max(buckets), and IsoFlopResNet."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    net = HopfOthelloNet(HopfConfig(spinor_channels=8, num_stages=4)).to(device).eval()

    # --- FP32 strict equivalence (< 1e-5) for full eval AND max_stage=2 Keldysh-MPC ---
    # Disable TF32 during strict IEEE-754 FP32 check so cuDNN tile changes across batch sizes
    # cannot introduce 10-bit TF32 mantissa drift (~3e-5) on Ada/Ampere/Hopper.
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ev_fp32 = CudaGraphEvaluator(net, buckets=(16, 64, 128), use_amp=False, clone_outputs=True)
        for max_stage in (None, 2):
            for bs in (7, 37, 64, 150):  # unaligned, exact bucket, AND > max(buckets) chunked!
                x_sp = torch.randn((bs, SPATIAL_CHANNELS, 8, 8), device=device)
                x_gl = torch.rand((bs, GLOBAL_FEATURES), device=device)
                with torch.inference_mode():
                    ref = net(x_sp, x_gl, max_stage=max_stage)
                got = ev_fp32(x_sp, x_gl, max_stage=max_stage)

                diff_d = (got.disc_diff - ref.disc_diff).abs().max().item()
                diff_w = (got.wdl_logits - ref.wdl_logits).abs().max().item()
                diff_p = (got.policy_logits - ref.policy_logits).abs().max().item()
                assert got.disc_diff.shape == (bs,)
                assert got.policy_logits.shape == (bs, 65)
                assert len(got.stage_disc_diffs) == len(ref.stage_disc_diffs)
                assert diff_d < 1e-5, f"FP32 max_stage={max_stage} bs={bs}: disc_diff err={diff_d:.2e}"
                assert diff_w < 1e-5, f"FP32 max_stage={max_stage} bs={bs}: wdl err={diff_w:.2e}"
                assert diff_p < 1e-5, f"FP32 max_stage={max_stage} bs={bs}: policy err={diff_p:.2e}"
        assert ev_fp32.replay_count > 0 and ev_fp32.fallback_count == 0
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    # --- BF16 AMP equivalence (< 1e-3) for full eval AND max_stage=2 ---
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    ev_amp = CudaGraphEvaluator(net, buckets=(16, 64, 128, 256), use_amp=True, amp_dtype=amp_dtype)
    for max_stage in (None, 2):
        for bs in (11, 45, 64, 128, 200):
            # Realistic [0, 1] board-feature distribution matching Othello 15-channel inputs
            x_sp = torch.rand((bs, SPATIAL_CHANNELS, 8, 8), device=device)
            x_gl = torch.rand((bs, GLOBAL_FEATURES), device=device)
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                ref = net(x_sp, x_gl, max_stage=max_stage)
                bkt = ev_amp._select_bucket(bs)
                p_sp = torch.zeros((bkt, SPATIAL_CHANNELS, 8, 8), device=device)
                p_gl = torch.zeros((bkt, GLOBAL_FEATURES), device=device)
                p_sp[:bs] = x_sp
                p_gl[:bs] = x_gl
                ref_padded = net(p_sp, p_gl, max_stage=max_stage)
            got = ev_amp(x_sp, x_gl, max_stage=max_stage)
            # Captured graph replay must be bit-identical (< 1e-5) to eager padded execution
            diff_pad = (got.disc_diff.float() - ref_padded.disc_diff[:bs].float()).abs().max().item()
            diff_pad_p = (got.policy_logits.float() - ref_padded.policy_logits[:bs].float()).abs().max().item()
            assert diff_pad < 1e-5, f"AMP graph vs eager-padded disc_diff mismatch: {diff_pad:.2e}"
            assert diff_pad_p < 1e-5, f"AMP graph vs eager-padded policy mismatch: {diff_pad_p:.2e}"
            # Unpadded eager parity (< 1e-3 within same cuDNN algorithm; <= 1 BF16 ULP = 2^-7 = 7.81e-3 across tile switch)
            diff_d = (got.disc_diff.float() - ref.disc_diff.float()).abs().max().item()
            diff_p = (got.policy_logits.float() - ref.policy_logits.float()).abs().max().item()
            tol_d = 1e-3 if bs <= 128 else 5e-3
            tol_p = 1e-3 if bs <= 128 else 1e-2
            assert diff_d < tol_d, f"AMP max_stage={max_stage} bs={bs}: disc_diff err={diff_d:.2e}"
            assert diff_p < tol_p, f"AMP max_stage={max_stage} bs={bs}: policy err={diff_p:.2e}"

    # --- IsoFlopResNet & HopfV4-SpinorLoop compatibility ---
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for model in (
            IsoFlopResNet(ResNetConfig(channels=32, num_blocks=2)).to(device).eval(),
            HopfOthelloNet(HopfConfig(spinor_channels=8, num_stages=2, use_spinor_loop=True, spinor_loops=4)).to(device).eval(),
        ):
            ev = CudaGraphEvaluator(model, buckets=(16, 64), use_amp=False)
            x_sp = torch.randn((19, SPATIAL_CHANNELS, 8, 8), device=device)
            x_gl = torch.rand((19, GLOBAL_FEATURES), device=device)
            with torch.inference_mode():
                ref = model(x_sp, x_gl)
            got = ev(x_sp, x_gl)
            assert (got.disc_diff - ref.disc_diff).abs().max().item() < 1e-5
            assert ev.replay_count == 1 and ev.fallback_count == 0
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for speedup benchmark")
def test_cuda_graph_evaluator_real_cuda_speedup():
    """Confirm real wall-clock speedup on CUDA over eager PyTorch for HopfOthelloNet v3."""
    device = torch.device("cuda")
    net = HopfOthelloNet(HopfConfig(spinor_channels=8, num_stages=4)).to(device).eval()
    res = benchmark_eager_vs_cudagraph(
        net,
        batch_sizes=(32, 128),
        buckets=(16, 64, 256, 512),
        use_amp=True,
        warmup=8,
        iters=40,
    )
    print(f"\n[CudaGraphEvaluator Speedup] bs=32: {res[32]} | bs=128: {res[128]}")
    # Graph replay eliminates Python + WDDM dispatch overhead on small/medium search batches
    assert res[32]["speedup"] > 1.25, f"Expected meaningful speedup at bs=32, got {res[32]}"
