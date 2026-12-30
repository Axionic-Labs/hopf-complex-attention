"""Unit tests for Tier-3 SOTA search hooks: YBWC MT exact root handoff & Egaroucid 7.x bridge."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.models import HopfV5Config, HopfV5SpinorNet
from othello_hopf.search.edax_bridge import EgaroucidPlayer, find_egaroucid_binary
from othello_hopf.search.fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig, has_cpp_tree


def _make_18_empty_board() -> tuple[int, int]:
    """Deterministically play down to an 18-empty endgame position with legal moves."""
    P, O = bb.INITIAL_P, bb.INITIAL_O
    import numpy as np

    rng = np.random.default_rng(777)
    while (64 - bb.popcount(P | O)) > 18:
        ml = bb.legal_moves_list(P, O)
        if not ml:
            if bb.legal_moves(O, P) == 0:
                break
            P, O = O, P
            continue
        sq = ml[int(rng.integers(0, len(ml)))]
        P, O = bb.apply_move(P, O, sq)
    assert (64 - bb.popcount(P | O)) == 18
    assert bb.legal_moves(P, O) != 0
    return P, O


def test_fast_cpp_puct_ybwc_mt_exact_root_parity():
    if not (has_cpp_tree() and bb.has_cpp_core()):
        pytest.skip("C++20 core/tree DLLs required for YBWC exact root handoff test")

    P, O = _make_18_empty_board()
    ref_sq, ref_diff, _ = bb.exact_best_move(P, O)

    tiny_model = HopfV5SpinorNet(
        HopfV5Config(
            complex_dim=8,
            num_heads=2,
            num_blocks=1,
            stem_ray_channels=0,
            use_perimeter_stem=False,
            use_plaquette_stem=False,
            use_z2_soliton=False,
        )
    ).eval()

    fcfg = FastHybridConfig(
        num_simulations=16,
        batch_leaves=8,
        exact_root_empties=20,
        exact_leaf_empties=12,
        exact_threads=4,
        exact_mt_min_empties=18,
        use_amp=False,
        use_cuda_graph=False,
    )
    player = FastCppPUCTPlayer(model=tiny_model, config=fcfg, device="cpu", seed=11)
    try:
        res = player.search(P, O, temperature=0.0, add_noise=False)
    finally:
        player.close()

    assert res.exact_solved is True
    assert int(round(res.root_disc_est)) == int(ref_diff)
    assert 0 <= res.best_move < 64
    assert (bb.legal_moves(P, O) >> res.best_move) & 1
    # Verify chosen move achieves the exact optimal score (handles equal-optimal ties cleanly)
    nP, nO = bb.apply_move(P, O, res.best_move)
    _, child_diff, _ = bb.exact_best_move(nP, nO)
    assert -int(child_diff) == int(ref_diff), f"MT exact move {res.best_move} gave {-child_diff} != {ref_diff} (ref={ref_sq})"
    assert float(res.visit_policy_65[res.best_move]) == pytest.approx(1.0)


def test_egaroucid_player_mock_protocol(tmp_path: Path):
    """Verify EgaroucidPlayer CLI construction & stdout move parsing against a fake script."""
    mock_script = tmp_path / "mock_egaroucid.py"
    mock_script.write_text(
        "import sys\n"
        "for line in sys.stdin:\n"
        "    s = line.strip()\n"
        "    if s == 'quit': break\n"
        "    if s == 'go':\n"
        "        print('d3 +2', flush=True)\n",
        encoding="utf-8",
    )
    # Build a tiny wrapper player pointing to Python + mock script
    dummy_bin = tmp_path / "Egaroucid_for_Console.out"
    dummy_bin.write_text("stub", encoding="utf-8")
    assert find_egaroucid_binary(dummy_bin) == dummy_bin.resolve()

    player = EgaroucidPlayer(level=12, egaroucid_bin=dummy_bin, threads=4, use_book=False)
    cmd = player._build_cmd()
    assert "-l" in cmd and "12" in cmd
    assert "-t" in cmd and "4" in cmd
    assert "-nobook" in cmd and "-quiet" in cmd

    # Override `_build_cmd` to launch the Python mock console responder
    player._build_cmd = lambda: [sys.executable, "-u", str(mock_script)]  # type: ignore[method-assign]
    try:
        mv = player.select_move(bb.INITIAL_P, bb.INITIAL_O)
        assert mv == bb.str_to_sq("d3")
    finally:
        player.close()


def test_fig5_svg_valid_xml_with_causal_knockout():
    svg_path = Path(__file__).resolve().parents[1] / "docs" / "figures" / "fig5_scaling_edax_and_causal.svg"
    if not svg_path.exists():
        pytest.skip("fig5_scaling_edax_and_causal.svg not generated yet")
    txt = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(txt)
    assert root.tag.endswith("svg")
    assert "Zero Im(W)=0" in txt
    assert "Real Softmax" in txt
    assert "quadrature energy" in txt
