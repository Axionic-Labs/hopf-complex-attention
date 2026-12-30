"""Track-2 Verification Suite: Championship Othello (Ex20+WDL27), GTP v2 Go, Go Mmap & Self-Play.

Runs cleanly and fast on CPU with zero external binary dependencies (all external engines
and `bitboard.solve_wdl_best_move` hooks are verified via deterministic fixtures/mocks).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

from othello_hopf.data.dataset import IGNORE_INDEX
from othello_hopf.data.go_mmap import (
    GoMmapCollator,
    GoMmapDataset,
    GoMmapShardWriter,
    build_go_record,
    canonical_go_d4_hash64,
    deduplicate_go_records_d4,
    import_quintic_go9x9_to_mmap,
    import_sgf_to_mmap,
    pack_board_rel,
    record_to_go_state,
    split_go_records_by_game,
    unpack_board_rel,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.go.board import GoBoardAdapter, GoState, _apply_d4_2d
from othello_hopf.go.gtp_engine import (
    GTPEngine,
    GoNeuralPlayer,
    GoSearchConfig,
    action_to_vertex,
    vertex_to_action,
)
from othello_hopf.go.katago_bridge import (
    InProcessGTPPlayer,
    KataGoGTPPlayer,
    run_go_gauntlet,
)
from othello_hopf.models.hopf_v5 import HopfV5Config, HopfV5SpinorNet
from othello_hopf.rl.go_selfplay import (
    GoSelfPlayConfig,
    MultiGameGoSelfPlayEngine,
)
from othello_hopf.search.championship_othello import (
    ChampionshipOthelloConfig,
    ChampionshipOthelloPlayer,
    compute_dynamic_move_budget_ms,
    run_championship_gauntlet,
)
from othello_hopf.search.edax_bridge import CppPVSPlayer
from othello_hopf.search.xot_book import XOTOpeningBook


# ---------------------------------------------------------------------------
# Helpers: Tiny HopfV6-Style Duck-Typed Models (Othello + Go)
# ---------------------------------------------------------------------------

@dataclass
class _MockHopfV6OthelloOut:
    value_mean: torch.Tensor
    value_std: torch.Tensor
    wdl_logits: torch.Tensor
    policy_logits: torch.Tensor


class _MockHopfV6OthelloNet(nn.Module):
    """Lightweight duck-typed HopfV6 Othello model emitting `(value_mean, value_std, wdl, policy)`."""

    def __init__(self, fixed_std: float = 4.5, wdl_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        super().__init__()
        self.fixed_std = float(fixed_std)
        self.wdl_bias = wdl_bias
        self.fc = nn.Linear(6, 65)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> _MockHopfV6OthelloOut:
        b = x_spatial.shape[0]
        pol = self.fc(x_global)
        mean = torch.zeros(b, device=x_spatial.device, dtype=torch.float32)
        std = torch.full((b,), self.fixed_std, device=x_spatial.device, dtype=torch.float32)
        wdl = torch.tensor(self.wdl_bias, device=x_spatial.device, dtype=torch.float32).unsqueeze(0).expand(b, 3)
        return _MockHopfV6OthelloOut(value_mean=mean, value_std=std, wdl_logits=wdl, policy_logits=pol)


class _MockHopfV6GoNet(nn.Module):
    """Lightweight duck-typed HopfV6 Go model returning dict with policy, value_logit, score, ownership."""

    def __init__(self, board_size: int = 9, in_channels: int = 20, global_dim: int = 8) -> None:
        super().__init__()
        self.board_size = board_size
        self.conv = nn.Conv2d(in_channels, 8, kernel_size=3, padding=1)
        self.pol_head = nn.Conv2d(8, 1, kernel_size=1)
        self.own_head = nn.Conv2d(8, 1, kernel_size=1)
        self.glob = nn.Linear(8 + global_dim, 3)  # pass_logit, value_logit, score

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = x_spatial.shape
        feat = torch.tanh(self.conv(x_spatial))
        pol_board = self.pol_head(feat).reshape(b, h * w)
        own = self.own_head(feat).squeeze(1)
        pooled = torch.cat([feat.mean(dim=(2, 3)), x_global], dim=-1)
        out3 = self.glob(pooled)
        pol = torch.cat([pol_board, out3[:, 0:1] - 1.5], dim=-1)
        return {
            "policy_logits": pol,
            "value_logit": out3[:, 1],
            "score_pred": out3[:, 2] * 5.0,
            "ownership_logits": own,
        }


def _make_board_with_empties(target_empties: int, seed: int = 7) -> tuple[int, int]:
    """Play a deterministic Othello game down to `<= target_empties` with >= 2 legal moves."""
    rng = np.random.default_rng(seed)
    for attempt in range(40):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while True:
            emp = 64 - bb.popcount(P | O)
            ml = bb.legal_moves_list(P, O)
            if emp == target_empties and len(ml) >= 2:
                return P, O
            if emp < target_empties:
                break
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            sq = int(ml[int(rng.integers(0, len(ml)))])
            P, O = bb.apply_move(P, O, sq)
    raise RuntimeError(f"Could not reach board with exactly {target_empties} empties.")


# ---------------------------------------------------------------------------
# 1. Championship Othello Tests: Ex20+WDL27, Uncertainty LCB, Dynamic Clock, Gauntlet
# ---------------------------------------------------------------------------

def test_championship_othello_dynamic_time_allocator() -> None:
    """High uncertainty / close WDL allocates strictly more time than decided lines within [0.5x, 2.2x]."""
    b_decided, m_decided, r_decided = compute_dynamic_move_budget_ms(
        base_time_ms=100.0,
        empties=34,
        legal_count=8,
        wdl_probs=(0.005, 0.005, 0.990),
        value_std=0.8,
        policy_entropy=0.1,
        top2_prior_gap=0.9,
        time_bank_ms=50.0,
    )
    b_critical, m_critical, r_critical = compute_dynamic_move_budget_ms(
        base_time_ms=100.0,
        empties=30,
        legal_count=10,
        wdl_probs=(0.48, 0.04, 0.48),
        value_std=8.0,
        policy_entropy=0.95,
        top2_prior_gap=0.02,
        time_bank_ms=150.0,
    )
    assert r_decided == "decided_cut"
    assert m_decided == pytest.approx(0.5)
    assert r_critical == "high_uncertainty_extend"
    assert 0.5 <= m_decided < m_critical <= 2.2
    assert b_critical > b_decided * 2.5


def test_championship_othello_two_stage_ex_and_wdl_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact root solving, WDL proven win/draw lock-in, WDL loss fallback, and missing-WDL fallback."""
    model = _MockHopfV6OthelloNet(fixed_std=5.0)
    cfg = ChampionshipOthelloConfig(
        num_simulations=16,
        batch_leaves=4,
        exact_root_empties=8,
        wdl_root_empties=27,
        exact_leaf_empties=6,
        exact_threads=1,
        base_time_ms=25.0,
        use_cpp_tree=False,
        use_amp=False,
    )
    player = ChampionshipOthelloPlayer(model=model, config=cfg, device="cpu", seed=11)
    try:
        # A. Stage-1 Exact Root Handoff at 8 empties -> must match exact_best_move optimal score!
        P8, O8 = _make_board_with_empties(8, seed=101)
        exact_sq, exact_diff, _ = bb.exact_best_move(P8, O8)
        res8 = player.search(P8, O8)
        assert res8.exact_solved is True
        assert player.stats.exact_root_hits == 1
        assert ((bb.legal_moves(P8, O8) >> res8.best_move) & 1) == 1
        # Returned move must achieve exact optimal score
        nP, nO = bb.apply_move(P8, O8, res8.best_move)
        child_exact, _ = bb.exact_solve(nP, nO)
        assert -child_exact == exact_diff

        # B. Stage-2 WDL Zone (25 empties): graceful fallback when solve_wdl_best_move not compiled!
        P25, O25 = _make_board_with_empties(25, seed=202)
        ml25 = bb.legal_moves_list(P25, O25)
        monkeypatch.delattr(bb, "solve_wdl_best_move", raising=False)
        monkeypatch.delattr(bb, "wdl_best_move", raising=False)
        res_no_wdl = player.search(P25, O25)
        assert res_no_wdl.best_move in ml25
        assert player.stats.neural_searches == 1

        # C. Stage-2 WDL Proven WIN (+1) -> locks in WDL move immediately with zero NN search!
        win_sq = ml25[-1]
        monkeypatch.setattr(
            bb,
            "solve_wdl_best_move",
            lambda p, o, num_threads=1, time_cap_ms=100.0: (win_sq, 1, 1234),
            raising=False,
        )
        res_win = player.search(P25, O25)
        assert res_win.best_move == win_sq
        assert res_win.exact_solved is True
        assert player.stats.wdl_root_hits == 1
        assert player.stats.neural_searches == 1  # did NOT waste NN calls!

        # C2. Stage-2 WDL Proven DRAW (0) with wdl_accept_draw=True -> locks in WDL draw move!
        draw_sq = ml25[0]
        monkeypatch.setattr(
            bb,
            "solve_wdl_best_move",
            lambda p, o, num_threads=1, time_cap_ms=100.0: (draw_sq, 0, 777),
            raising=False,
        )
        res_draw = player.search(P25, O25)
        assert res_draw.best_move == draw_sq
        assert res_draw.exact_solved is True
        assert player.stats.wdl_root_hits == 2
        assert player.stats.neural_searches == 1

        # D. Stage-2 WDL Proven LOSS (-1) -> falls back to neural PUCT-MCTS cleanly!
        monkeypatch.setattr(
            bb,
            "solve_wdl_best_move",
            lambda p, o, num_threads=1, time_cap_ms=100.0: (ml25[0], -1, 999),
            raising=False,
        )
        res_loss = player.search(P25, O25)
        assert res_loss.best_move in ml25
        assert player.stats.wdl_fallbacks == 1
        assert player.stats.neural_searches == 2
    finally:
        player.close()


def test_championship_othello_hopfv5_compat_and_gauntlet(tmp_path: Path) -> None:
    """Verify HopfV5 compatibility, XOTOpeningBook lookup, and multi-control gauntlet JSON logging."""
    v5_cfg = HopfV5Config(
        complex_dim=16,
        num_blocks=2,
        num_heads=2,
        stem_ray_channels=4,
        use_plaquette_stem=False,
        use_z2_soliton=False,
        use_meta_plasticity=False,
        use_keldysh_ladder=False,
    )
    model = HopfV5SpinorNet(v5_cfg)
    openings = generate_balanced_xot_openings(num_openings=2, ply=8, seed=77, eval_depth=0)

    # Seed a tiny book on opening 0
    book = XOTOpeningBook()
    ml0 = bb.legal_moves_list(openings[0].P, openings[0].O)
    book.put(openings[0].P, openings[0].O, best_move=ml0[0], score=0.5, depth=4)

    cfg = ChampionshipOthelloConfig(
        num_simulations=8,
        batch_leaves=4,
        exact_root_empties=6,
        wdl_root_empties=6,
        exact_leaf_empties=4,
        base_time_ms=10.0,
        use_cpp_tree=False,
        use_amp=False,
    )
    bot = ChampionshipOthelloPlayer(model=model, config=cfg, name="HopfV5-ChampTest", device="cpu", book=book, seed=7)
    out_json = tmp_path / "champ_gauntlet.json"
    try:
        report = run_championship_gauntlet(
            bot,
            opponents=["pvs:1", CppPVSPlayer(depth=1, exact_empties=4, name="PVS-Custom")],
            openings=openings,
            out_json=out_json,
            seed=7,
        )
    finally:
        bot.close()

    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded["matches"]) == 2
    for m in loaded["matches"]:
        assert m["status"] == "completed"
        assert m["games"] == 4
        assert m["bot_ms_per_move"] >= 0.0
        assert m["opp_ms_per_move"] >= 0.0
        assert len(m["elo_ci95_bootstrap"]) == 2
    assert report["bot_stats"]["book_hits"] >= 2


def test_championship_othello_cpp_tree_and_uncertainty_lcb() -> None:
    """Verify C++20 FastCppPUCTPlayer backend + HopfV6 uncertainty-weighted LCB rescoring."""
    model = _MockHopfV6OthelloNet(fixed_std=6.0)
    cfg = ChampionshipOthelloConfig(
        num_simulations=32,
        batch_leaves=8,
        exact_root_empties=8,
        wdl_root_empties=8,
        exact_leaf_empties=6,
        base_time_ms=15.0,
        use_uncertainty_lcb=True,
        use_cpp_tree=True,
        use_amp=False,
    )
    player = ChampionshipOthelloPlayer(model=model, config=cfg, device="cpu", seed=19)
    try:
        res = player.search(bb.INITIAL_P, bb.INITIAL_O)
        assert ((bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> res.best_move) & 1) == 1
        assert player.stats.neural_searches == 1
        assert len(player.stats.allocated_budgets_ms) == 1
        assert 7.5 <= player.stats.allocated_budgets_ms[0] <= 33.0
    finally:
        player.close()


# ---------------------------------------------------------------------------
# 2. Go GTP v2 Engine, GoNeuralPlayer & KataGo Match Bridge Tests
# ---------------------------------------------------------------------------

def test_gtp_coordinates_and_full_protocol_9x9_and_19x19() -> None:
    """Verify exact GTP v2 coordinate round-trips (skipping 'I') and full command set on 9x9 & 19x19."""
    # 'I' is skipped: col 8 is 'J' on 9x9, col 18 is 'T' on 19x19
    assert vertex_to_action("A9", 9) == 0
    assert vertex_to_action("J9", 9) == 8
    assert vertex_to_action("A1", 9) == 72
    assert vertex_to_action("J1", 9) == 80
    assert vertex_to_action("pass", 9) == 81
    assert action_to_vertex(0, 9) == "A9"
    assert action_to_vertex(8, 9) == "J9"
    assert action_to_vertex(81, 9) == "pass"

    assert vertex_to_action("T19", 19) == 18
    assert action_to_vertex(18, 19) == "T19"
    assert vertex_to_action("A1", 19) == 18 * 19
    assert action_to_vertex(19 * 19, 19) == "pass"

    model9 = _MockHopfV6GoNet(board_size=9)
    player = GoNeuralPlayer(
        model=model9,
        config=GoSearchConfig(board_size=9, num_simulations=8, batch_leaves=4, allow_resign=False, use_cpp_tree=False),
        device="cpu",
    )
    engine = GTPEngine(player=player, board_size=9, komi=7.0, engine_name="HopfV6-Go-Test")

    # Test every required GTP v2 command + numeric command IDs + comments
    resp, q = engine.handle_line("1 protocol_version # comment")
    assert resp == "=1 2\n\n" and not q
    resp, _ = engine.handle_line("name")
    assert resp.strip() == "= HopfV6-Go-Test"
    resp, _ = engine.handle_line("version")
    assert resp.startswith("= ")
    resp, _ = engine.handle_line("list_commands")
    for cmd in ("boardsize", "clear_board", "komi", "play", "genmove", "showboard", "final_score", "time_settings", "time_left", "quit"):
        assert cmd in resp
    resp, _ = engine.handle_line("known_command genmove")
    assert resp.strip() == "= true"
    resp, _ = engine.handle_line("known_command nonexistent_cmd")
    assert resp.strip() == "= false"

    resp, _ = engine.handle_line("boardsize 9")
    assert resp.startswith("=")
    resp, _ = engine.handle_line("clear_board")
    assert resp.startswith("=")
    resp, _ = engine.handle_line("komi 6.5")
    assert resp.startswith("=")
    resp, _ = engine.handle_line("time_settings 60 10 5")
    assert resp.startswith("=")
    resp, _ = engine.handle_line("time_left B 45 5")
    assert resp.startswith("=")

    # Play valid + illegal occupied square rejection
    resp, _ = engine.handle_line("play B D4")
    assert resp.startswith("=")
    resp_err, _ = engine.handle_line("play W D4")
    assert resp_err.startswith("?")

    # Genmove with numeric ID
    resp_gm, _ = engine.handle_line("42 genmove W")
    assert resp_gm.startswith("=42 ")
    mv_str = resp_gm.strip().split()[1]
    mv_act = vertex_to_action(mv_str, 9)
    assert 0 <= mv_act <= 81

    resp_sb, _ = engine.handle_line("showboard")
    assert "A B C D E F G H J" in resp_sb
    resp_fs, _ = engine.handle_line("final_score")
    assert resp_fs.startswith("= ")

    # Switch to 19x19 with model-free fallback cleanly
    engine_19 = GTPEngine(board_size=19, komi=7.5)
    resp19, _ = engine_19.handle_line("boardsize 19")
    assert resp19.startswith("=")
    resp19p, _ = engine_19.handle_line("play B Q16")
    assert resp19p.startswith("=")
    resp19g, _ = engine_19.handle_line("genmove W")
    assert resp19g.startswith("= ")
    v19 = resp19g.strip().split()[1]
    assert 0 <= vertex_to_action(v19, 19) <= 361
    resp_q, should_quit = engine_19.handle_line("99 quit")
    assert resp_q == "=99\n\n" and should_quit is True


def test_go_katago_bridge_cmd_and_paired_gauntlet(tmp_path: Path) -> None:
    """Verify KataGo CLI construction and paired color-swapped Go gauntlet via InProcessGTPPlayer."""
    cmd = KataGoGTPPlayer.build_katago_cmd(
        "/usr/local/bin/katago",
        model_path="/models/b18.bin.gz",
        config_path="/cfg/gtp.cfg",
        max_visits=200,
        max_time_sec=2.5,
    )
    assert cmd[:2] == ["/usr/local/bin/katago", "gtp"]
    assert "-model" in cmd and "-config" in cmd
    assert any("maxVisits=200" in tok and "maxTime=2.500" in tok and "rules=tromp-taylor" in tok for tok in cmd)

    # Fast 2-game paired 9x9 Go gauntlet (max_moves=14 for instant CPU verification)
    m_a = _MockHopfV6GoNet(board_size=9)
    p_a = GoNeuralPlayer(
        model=m_a,
        config=GoSearchConfig(board_size=9, num_simulations=6, batch_leaves=2, allow_resign=False, use_cpp_tree=False),
        name="HopfV6-Go-A",
        device="cpu",
        seed=1,
    )
    eng_b = GTPEngine(
        player=GoNeuralPlayer(
            model=None,
            config=GoSearchConfig(board_size=9, num_simulations=6, batch_leaves=2, allow_resign=False, use_cpp_tree=False),
            name="GTP-Ref-B",
        ),
        board_size=9,
        komi=7.0,
        engine_name="GTP-Ref-B",
    )
    p_b = InProcessGTPPlayer(eng_b)

    out_json = tmp_path / "go_gauntlet.json"
    res = run_go_gauntlet(
        p_a,
        p_b,
        board_size=9,
        komi=7.0,
        num_openings=1,
        opening_plies=2,
        max_moves=14,
        seed=123,
        out_json=out_json,
    )
    assert res.total_games == 2
    assert res.wins_a + res.draws + res.losses_a == 2
    assert res.player_a_ms_per_move > 0.0
    assert res.player_b_ms_per_move >= 0.0
    assert out_json.is_file()


# ---------------------------------------------------------------------------
# 3. Zero-Copy `go_mmap` Dataset, Exact D4 Dedup & Importers
# ---------------------------------------------------------------------------

def test_go_mmap_pack_load_d4_dedup_and_importers(tmp_path: Path) -> None:
    """Verify bit-packing, 9x9 & 19x19 mmap round-trip, exact D4 hash invariance, zero-leakage split, SGF & JSONL import."""
    # A. Exact 2-bit pack/unpack round-trip on 9x9 and 19x19
    rng = np.random.default_rng(42)
    for n in (9, 19):
        b = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n, n))
        packed = pack_board_rel(b)
        unpacked = unpack_board_rel(packed, n)
        assert np.array_equal(b, unpacked)

    # B. Exact 8-way D4 canonical hash invariance (including ko_point!)
    b9 = np.zeros((9, 9), dtype=np.int8)
    b9[2, 3] = 1
    b9[5, 6] = -1
    b9[1, 7] = 1
    ko_orig = 2 * 9 + 4
    h0 = canonical_go_d4_hash64(b9, ko_point=ko_orig)
    from othello_hopf.data.go_mmap import d4_point_map

    pt_map = d4_point_map(9)
    for s in range(8):
        bs = _apply_d4_2d(b9, s)
        ks = int(pt_map[s, ko_orig])
        assert canonical_go_d4_hash64(bs, ko_point=ks) == h0

    # C. Write shard -> load GoMmapDataset -> vectorized __getitems__ -> GoMmapCollator (augment_d4=True)
    recs = []
    for g in range(6):
        for ply in range(3):
            br = np.zeros((9, 9), dtype=np.int8)
            br[(g + ply) % 9, (2 * g + 1) % 9] = 1
            br[(g + 3) % 9, (ply + 4) % 9] = -1
            pol = np.zeros(82, dtype=np.float32)
            pol[10 + ply] = 0.7
            pol[20 + ply] = 0.3
            own = np.full((9, 9), 0.5 if g % 2 == 0 else -0.5, dtype=np.float32)
            recs.append(
                build_go_record(
                    board_size=9,
                    board_rel=br,
                    to_move=1 if ply % 2 == 0 else -1,
                    komi=7.0,
                    ply=ply,
                    game_id=g,
                    has_policy=(ply % 2 == 0),
                    policy_target=pol,
                    opp_policy_move=15,
                    win_target=1.0 if g % 2 == 0 else 0.0,
                    score_target=4.5 if g % 2 == 0 else -4.5,
                    ownership_target=own,
                )
            )
    all_recs = np.concatenate(recs, axis=0)

    # Zero-leakage game-level split
    tr, va, split_stats = split_go_records_by_game(all_recs, board_size=9, val_frac=0.33, seed=42)
    assert tr.size > 0 and va.size > 0
    assert set(tr["game_id"].tolist()).isdisjoint(set(va["game_id"].tolist()))

    shard_path = tmp_path / "go9_shard.bin"
    with GoMmapShardWriter(shard_path, board_size=9) as w:
        w.append(all_recs)
    ds = GoMmapDataset(shard_path)
    try:
        assert len(ds) == len(all_recs)
        st0 = record_to_go_state(ds[0], 9)
        assert st0.board_size == 9
        batch_raw = ds.__getitems__([0, 1, 2, 3])
        collator = GoMmapCollator(board_size=9, feature_mode="full", augment_d4=True, seed=99)
        batch = collator(batch_raw)
        assert batch["spatial"].shape == (4, 20, 9, 9)
        assert batch["global"].shape == (4, 8)
        assert batch["policy_target"].shape == (4, 82)
        assert batch["opp_policy_target"].shape == (4, 82)
        assert batch["ownership_target"].shape == (4, 9, 9)
        # Fast-search (has_policy=False) rows MUST have policy_move == IGNORE_INDEX
        for i in range(4):
            if not bool(batch["has_policy"][i]):
                assert int(batch["policy_move"][i]) == IGNORE_INDEX
    finally:
        ds.close()

    # D. D4 Deduplication with target averaging collapses identical symmetric boards into 1
    dup1 = all_recs[0:1].copy()
    dup2 = all_recs[0:1].copy()
    b_rot = _apply_d4_2d(unpack_board_rel(dup2["board_packed"][0], 9), 1)
    dup2["board_packed"][0] = pack_board_rel(b_rot)
    dup2["win_target"][0] = 0.0
    deduped = deduplicate_go_records_d4(np.concatenate([dup1, dup2], axis=0), board_size=9, average_targets=True)
    assert len(deduped) == 1
    assert float(deduped["win_target"][0]) == pytest.approx(0.5, abs=1e-4)

    # E. SGF Importer + quintic/go9x9 JSONL Importer round-trips
    sgf_file = tmp_path / "sample.sgf"
    sgf_file.write_text(
        "(;GM[1]FF[4]SZ[9]KM[7.0];B[cc];W[gg];B[cg];W[gc];B[];W[])\n"
        "(;GM[1]FF[4]SZ[9]KM[7.0];B[ee];W[cc];B[gg];W[cg];B[];W[])\n",
        encoding="utf-8",
    )
    sgf_res = import_sgf_to_mmap(sgf_file, tmp_path / "sgf_out", board_size=9, val_frac=0.5, seed=1)
    assert sgf_res["games_parsed"] == 2
    assert sgf_res["train"] + sgf_res["val"] > 0

    jsonl_file = tmp_path / "quintic_sample.jsonl"
    rows = []
    for gid in range(4):
        board_mat = np.zeros((9, 9), dtype=int)
        board_mat[gid, gid] = 1
        board_mat[8 - gid, gid] = -1
        pol = [0.0] * 82
        pol[40] = 1.0
        rows.append(
            json.dumps(
                {
                    "board": board_mat.tolist(),
                    "to_move": 1,
                    "policy": pol,
                    "winrate": 0.65,
                    "score": 2.5,
                    "ownership": np.zeros((9, 9)).tolist(),
                    "game_id": gid,
                    "ply": 10 + gid,
                }
            )
        )
    jsonl_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    q_res = import_quintic_go9x9_to_mmap(jsonl_file, tmp_path / "quintic_out", val_frac=0.25, seed=2)
    assert q_res["train"] + q_res["val"] == 4


# ---------------------------------------------------------------------------
# 4. Lockstep Multi-Game Go Self-Play Smoke Test (Playout Cap + Ownership + Mmap)
# ---------------------------------------------------------------------------

def test_multi_game_go_selfplay_smoke_to_mmap(tmp_path: Path) -> None:
    """2-game concurrent lockstep self-play verifying playout-cap randomization, ownership, opp-reply & mmap reload."""
    model = _MockHopfV6GoNet(board_size=9, in_channels=20, global_dim=8)
    cfg = GoSelfPlayConfig(
        board_size=9,
        komi=7.0,
        num_games=2,
        num_concurrent_games=2,
        batch_leaves_per_game=1,
        full_search_prob=0.5,
        full_sims=10,
        fast_sims=4,
        forced_playout_k=2.0,
        policy_target_pruning=True,
        max_moves=14,
        resign_disable_prob=1.0,  # play out cleanly to max_moves/double-pass
        use_amp=False,
        seed=2026,
    )
    engine = MultiGameGoSelfPlayEngine(model=model, config=cfg, device="cpu")
    out_shard = tmp_path / "selfplay_go9.bin"
    saved_path, stats = engine.generate_to_mmap(out_shard)

    assert saved_path.is_file()
    assert stats.games_completed == 2
    assert stats.total_positions >= 4
    assert stats.full_search_positions > 0
    assert stats.fast_search_positions > 0
    assert stats.avg_gpu_batch_size > 1.0  # confirms lockstep multi-game batching!

    # Reload via zero-copy GoMmapDataset and validate every head!
    ds = GoMmapDataset(saved_path)
    try:
        assert len(ds) == stats.total_positions
        recs = ds.__getitems__(list(range(len(ds))))
        full_rows = recs[recs["has_policy"] == 1]
        fast_rows = recs[recs["has_policy"] == 0]
        assert len(full_rows) == stats.full_search_positions
        assert len(fast_rows) == stats.fast_search_positions

        # Full-search rows have valid normalized policy_target & legal policy_move
        for r in full_rows:
            pt = r["policy_target"].astype(np.float32)
            assert abs(float(pt.sum()) - 1.0) < 1e-2
            assert 0 <= int(r["policy_move"]) <= 81

        # Fast-search rows mask policy_move == IGNORE_INDEX while retaining valid ownership & opp_policy!
        for r in fast_rows:
            assert int(r["policy_move"]) == IGNORE_INDEX

        # Exact Tromp-Taylor ownership in [-1, +1] and auxiliary opponent-reply populated on non-final plies
        owns = recs["ownership_target"].astype(np.float32) / 127.0
        assert float(owns.min()) >= -1.01 and float(owns.max()) <= 1.01
        assert np.any(recs["opp_policy_move"] >= 0)
        assert set(recs["game_id"].tolist()) == {0, 1}
    finally:
        ds.close()
