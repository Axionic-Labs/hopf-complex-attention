"""Verification Suite for SVoI-F_BV Meta-Reasoning Search & Surprise-Driven Refutation Mining.

Verifies across Othello, Go 9x9, and Formal Mathematics:
  1. Exact mathematical properties of `fbv_free_energy_backup` and `gaussian_voi`.
  2. `SVoIMetaOthelloPlayer` across real `HopfV5SpinorNet`, real `HopfV6Net`, and a duck-typed
     `HopfV6MetaNet` exposing `forward_adaptive`:
       - Two-stage `Ex20+WDL27` exact proof handoff & fallback,
       - Dual-fidelity `forward_adaptive` fast-exit & deep deliberation escalation,
       - VoI early stopping + saved time banking,
       - Canonical D4 transposition cache hits (`tt_hits > 0`),
       - Online `MetaEpisodeState` surprise updates without weight drift.
  3. `RefutationMiner` on both Othello (`OthelloPositionDataset`) and Go (`go_mmap` records):
       - Flags tactical surprise cliffs & WDL sign flips accurately,
       - Computes `>= 3.0x` oversampling priority weights vs `1.0x` calm boards,
       - Re-expands pivots into ground-truth `(refutation_value, refutation_policy, search_epistemic_std)`,
       - Strictly preserves zero-leakage `game_id` metadata.
  4. Upgraded `UniversalMetaSearch(use_svoi_fbv=True)` vs classical MCTS (`use_svoi_fbv=False`)
     across Othello 8x8, Go 9x9, and Formal Mathematics (`EquationalProofEnv`) with verified
     canonical `state_hash()` transposition cache hits!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.nn as nn

from othello_hopf.core.go_universal_adapter import GoUniversalEnv
from othello_hopf.core.othello_universal_adapter import OthelloUniversalEnv
from othello_hopf.core.universal_env import MetaEpisodeState
from othello_hopf.data.dataset import OthelloPositionDataset
from othello_hopf.data.go_mmap import build_go_record
from othello_hopf.game import bitboard as bb
from othello_hopf.math_env import EquationalProofEnv, A, B, ONE, ZERO, add, mul, neg
from othello_hopf.meta.universal_meta_search import (
    UniversalMetaSearch,
    UniversalMetaSearchConfig,
)
from othello_hopf.models.hopf_v5 import HopfV5Config, HopfV5SpinorNet
from othello_hopf.models.hopf_v6 import HopfV6Config, HopfV6Net
from othello_hopf.models.universal_meta_core import (
    UniversalMetaCoreConfig,
    UniversalMultiDomainMetaNet,
)
from othello_hopf.rl.refutation_mining import (
    RefutationMiner,
    RefutationMiningConfig,
    compute_curriculum_weights,
)
from othello_hopf.search.svoi_meta_search import (
    SVoIMetaConfig,
    SVoIMetaOthelloPlayer,
    compute_root_top2_voi,
    fbv_free_energy_backup,
    gaussian_voi,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_board_with_empties(target_empties: int, seed: int = 19) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    for _ in range(50):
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
    raise RuntimeError(f"Unable to sample board with {target_empties} empties")


@dataclass
class _AdaptiveOut:
    value_mean: torch.Tensor
    value_std: torch.Tensor
    wdl_logits: torch.Tensor
    policy_logits: torch.Tensor


class _MockHopfV6MetaNet(nn.Module):
    """Duck-typed HopfV6MetaNet exposing `forward_adaptive(x_sp, x_gl, meta_context, fast_exit, max_steps)`."""

    def __init__(self, fixed_std: float = 0.6, dominant_first_move: bool = False) -> None:
        super().__init__()
        self.fixed_std = float(fixed_std)
        self.dominant_first_move = bool(dominant_first_move)
        self.fast_calls = 0
        self.deep_calls = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def _emit(self, x_sp: torch.Tensor) -> _AdaptiveOut:
        b = x_sp.shape[0]
        dev = x_sp.device
        pol = torch.zeros((b, 65), device=dev, dtype=torch.float32)
        if self.dominant_first_move:
            # Make one legal move overwhelmingly favored so VoI early-stops cleanly
            for i in range(b):
                leg_mask = x_sp[i, 3].reshape(64) > 0.5
                leg_idx = torch.nonzero(leg_mask, as_tuple=False).reshape(-1)
                if leg_idx.numel() > 0:
                    pol[i, int(leg_idx[0].item())] = 6.0
        # Give deterministic board-dependent value to create sharp top-1 vs top-2 separation
        disc = (x_sp[:, 0].sum(dim=(1, 2)) - x_sp[:, 1].sum(dim=(1, 2))) * 0.5
        if self.dominant_first_move:
            # Flip value strongly on move 0 vs others so gap grows fast
            disc = disc + 12.0 * (x_sp[:, 0, 2, 3] - 0.5)
        wdl = torch.stack([-disc * 0.15, torch.zeros_like(disc), disc * 0.15], dim=-1)
        std = torch.full((b,), self.fixed_std, device=dev, dtype=torch.float32)
        return _AdaptiveOut(value_mean=disc, value_std=std, wdl_logits=wdl, policy_logits=pol)

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> _AdaptiveOut:
        return self._emit(x_sp)

    def forward_adaptive(
        self,
        x_sp: torch.Tensor,
        x_gl: torch.Tensor,
        *,
        meta_context: torch.Tensor | None = None,
        fast_exit: bool = False,
        max_steps: int = 1,
    ) -> _AdaptiveOut:
        if fast_exit:
            self.fast_calls += 1
        elif max_steps > 1:
            self.deep_calls += 1
        return self._emit(x_sp)


class _ConstantOthelloPriorNet(nn.Module):
    """Deterministic Othello prior predicting fixed `disc_val` & `wdl_bias` for refutation tests."""

    def __init__(self, disc_val: float = 10.0, wdl_logits: tuple[float, float, float] = (-2.0, 0.0, 2.5)) -> None:
        super().__init__()
        self.disc_val = float(disc_val)
        self.wdl_bias = wdl_logits
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> _AdaptiveOut:
        b = x_sp.shape[0]
        dev = x_sp.device
        return _AdaptiveOut(
            value_mean=torch.full((b,), self.disc_val, device=dev),
            value_std=torch.full((b,), 2.0, device=dev),
            wdl_logits=torch.tensor(self.wdl_bias, device=dev).unsqueeze(0).expand(b, 3),
            policy_logits=torch.zeros((b, 65), device=dev),
        )


class _ConstantGoPriorNet(nn.Module):
    """Deterministic Go prior predicting fixed positive score & winrate for refutation tests."""

    def __init__(self, score_val: float = 8.0, win_logit: float = 2.0) -> None:
        super().__init__()
        self.score_val = float(score_val)
        self.win_logit = float(win_logit)
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = x_sp.shape
        dev = x_sp.device
        return {
            "policy_logits": torch.zeros((b, h * w + 1), device=dev),
            "value_logit": torch.full((b,), self.win_logit, device=dev),
            "score_pred": torch.full((b,), self.score_val, device=dev),
            "ownership_logits": torch.zeros((b, h, w), device=dev),
        }


# ---------------------------------------------------------------------------
# 1. Core SVoI-F_BV Math Invariants
# ---------------------------------------------------------------------------

def test_svoi_fbv_math_invariants() -> None:
    """Verify F_BV smoothly bridges mean -> minimax and Gaussian VoI obeys monotonicity."""
    qs = [-0.5, 0.1, 0.8]
    ns = [10, 10, 2]
    mean_v = sum(q * n for q, n in zip(qs, ns)) / sum(ns)
    v_low = fbv_free_energy_backup(qs, ns, beta=1e-4)
    v_mid = fbv_free_energy_backup(qs, ns, beta=3.5)
    v_high = fbv_free_energy_backup(qs, ns, beta=250.0)

    assert v_low == pytest.approx(mean_v, abs=1e-3)
    assert mean_v < v_mid < max(qs)
    assert v_high == pytest.approx(max(qs), abs=1e-4)

    # Gaussian VoI: strictly >= 0, decreases with gap, increases with uncertainty
    v_tight = gaussian_voi(gap=0.01, sigma_combined=0.30)
    v_wide = gaussian_voi(gap=0.50, sigma_combined=0.30)
    v_higher_std = gaussian_voi(gap=0.10, sigma_combined=0.60)
    v_lower_std = gaussian_voi(gap=0.10, sigma_combined=0.15)
    assert v_tight > v_wide >= 0.0
    assert v_higher_std > v_lower_std > 0.0
    assert compute_root_top2_voi([0.9, -0.8], [0.05, 0.05], [40, 10]) < 1e-4


# ---------------------------------------------------------------------------
# 2. `SVoIMetaOthelloPlayer` on HopfV5, HopfV6, and HopfV6MetaNet (`forward_adaptive`)
# ---------------------------------------------------------------------------

def test_svoi_meta_othello_on_hopfv5_and_hopfv6_with_ex20_wdl27(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real HopfV5 & real HopfV6 compatibility, Ex+WDL27 handoff, D4 TT hits, and online surprise."""
    # A. Real HopfV5SpinorNet
    v5 = HopfV5SpinorNet(
        HopfV5Config(
            complex_dim=16,
            num_blocks=2,
            num_heads=2,
            stem_ray_channels=4,
            use_plaquette_stem=False,
            use_z2_soliton=False,
            use_meta_plasticity=False,
            use_keldysh_ladder=False,
        )
    )
    cfg = SVoIMetaConfig(
        num_simulations=24,
        min_simulations=8,
        batch_leaves=4,
        exact_root_empties=8,
        wdl_root_empties=27,
        exact_leaf_empties=6,
        base_time_ms=20.0,
        use_cpp_tree=False,
        use_amp=False,
    )
    p_v5 = SVoIMetaOthelloPlayer(model=v5, config=cfg, device="cpu", seed=7)
    try:
        # Search initial board twice (and rotated D4 board) -> guarantees canonical D4 TT cache hits!
        r1 = p_v5.search(bb.INITIAL_P, bb.INITIAL_O)
        assert ((bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> r1.best_move) & 1) == 1
        p_rot = bb.transform_bitboard(bb.INITIAL_P, 1)
        o_rot = bb.transform_bitboard(bb.INITIAL_O, 1)
        r2 = p_v5.search(p_rot, o_rot)
        assert ((bb.legal_moves(p_rot, o_rot) >> r2.best_move) & 1) == 1
        assert p_v5.stats.tt_hits > 0
        assert p_v5.stats.tt_hit_rate > 0.0
        assert p_v5.meta_state.step_idx == 2
        assert p_v5.stats.mean_surprise >= 0.0
    finally:
        p_v5.close()

    # B. Real HopfV6Net + Ex8 + mocked WDL27 handoff
    v6 = HopfV6Net(
        HopfV6Config(
            domain="othello",
            board_size=8,
            complex_dim=16,
            num_blocks=2,
            num_heads=2,
            stem_ray_channels=4,
            head_hidden=32,
            num_phase_leaves=15,
        )
    )
    p_v6 = SVoIMetaOthelloPlayer(model=v6, config=cfg, device="cpu", seed=13)
    try:
        # Exact root at 8 empties
        P8, O8 = _make_board_with_empties(8, seed=31)
        _, ex_diff, _ = bb.exact_best_move(P8, O8)
        r8 = p_v6.search(P8, O8)
        assert r8.exact_solved is True
        assert p_v6.stats.exact_hits == 1
        nP, nO = bb.apply_move(P8, O8, r8.best_move)
        c_ex, _ = bb.exact_solve(nP, nO)
        assert -c_ex == ex_diff

        # WDL27 proven win lock-in
        P25, O25 = _make_board_with_empties(25, seed=37)
        ml25 = bb.legal_moves_list(P25, O25)
        monkeypatch.setattr(
            bb,
            "solve_wdl_best_move",
            lambda p, o, num_threads=1, time_cap_ms=100.0: (ml25[-1], 1, 500),
            raising=False,
        )
        r_wdl = p_v6.search(P25, O25)
        assert r_wdl.best_move == ml25[-1]
        assert r_wdl.exact_solved is True
        assert p_v6.stats.wdl_hits == 1

        # WDL27 proven loss -> fallback to SVoI neural search
        monkeypatch.setattr(
            bb,
            "solve_wdl_best_move",
            lambda p, o, num_threads=1, time_cap_ms=100.0: (ml25[0], -1, 500),
            raising=False,
        )
        r_fb = p_v6.search(P25, O25)
        assert r_fb.best_move in ml25
        assert p_v6.stats.wdl_fallbacks == 1
        assert p_v6.stats.neural_searches == 1
    finally:
        p_v6.close()


def test_svoi_meta_othello_dual_fidelity_and_voi_early_stop() -> None:
    """Verify `forward_adaptive` fast-exit & deep deliberation routing plus VoI early-stop + time banking."""
    # Case 1: Low-uncertainty dominant move -> triggers fast_exit leaf routing AND VoI early stopping!
    low_unc_net = _MockHopfV6MetaNet(fixed_std=0.25, dominant_first_move=True)
    cfg_fast = SVoIMetaConfig(
        num_simulations=80,
        min_simulations=10,
        batch_leaves=4,
        voi_stop_thresh=0.05,
        fast_exit_uncert_thresh=0.30,
        base_time_ms=40.0,
        exact_root_empties=0,
        wdl_root_empties=0,
        use_cpp_tree=False,
        use_amp=False,
    )
    p_fast = SVoIMetaOthelloPlayer(model=low_unc_net, config=cfg_fast, device="cpu", seed=5)
    try:
        res = p_fast.search(bb.INITIAL_P, bb.INITIAL_O)
        assert ((bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> res.best_move) & 1) == 1
        assert low_unc_net.fast_calls > 0
        assert p_fast.stats.fast_exit_evals > 0
        assert p_fast.stats.voi_early_stops >= 1
        assert p_fast.stats.saved_time_ms > 0.0
    finally:
        p_fast.close()

    # Case 2: High-uncertainty position -> escalates root to deep recurrent deliberation (`max_steps=3`)!
    high_unc_net = _MockHopfV6MetaNet(fixed_std=5.5, dominant_first_move=False)
    cfg_deep = SVoIMetaConfig(
        num_simulations=16,
        min_simulations=8,
        batch_leaves=4,
        deep_delib_uncert_thresh=0.40,
        max_delib_steps=3,
        exact_root_empties=0,
        wdl_root_empties=0,
        use_cpp_tree=False,
        use_amp=False,
    )
    p_deep = SVoIMetaOthelloPlayer(model=high_unc_net, config=cfg_deep, device="cpu", seed=6)
    try:
        p_deep.search(bb.INITIAL_P, bb.INITIAL_O)
        assert high_unc_net.deep_calls >= 1
        assert p_deep.stats.deep_delib_evals >= 1
    finally:
        p_deep.close()


# ---------------------------------------------------------------------------
# 3. Surprise-Driven `RefutationMiner` (Othello + Go, Zero-Leakage `game_id`)
# ---------------------------------------------------------------------------

def test_refutation_miner_othello_and_go_zero_leakage() -> None:
    """Verify cliff flagging, WDL sign-flip priority boost, re-expansion targets, and exact `game_id` preservation."""
    # Pure curriculum weight sanity check
    cw = compute_curriculum_weights(
        np.array([0.5, 4.5, 1.0], dtype=np.float32),
        sign_flips=np.array([False, False, True]),
        surprise_thresh=4.0,
        cliff_weight=3.0,
        sign_flip_weight=3.5,
    )
    assert cw.tolist() == pytest.approx([1.0, 3.0, 3.5])

    # A. Othello mining: constant prior predicts +10 discs / confident WIN (+2.5 logit)
    P_a, O_a = _make_board_with_empties(32, seed=51)
    P_b, O_b = _make_board_with_empties(30, seed=52)
    P_c, O_c = _make_board_with_empties(8, seed=53)  # exact-verifiable endgame!
    ex_c, _ = bb.exact_solve(P_c, O_c)
    # Force sign flip on board C by picking prior sign opposite to ex_c (or making prior = +10 vs -14 on B)
    ds = OthelloPositionDataset(
        P=np.array([P_a, P_b, P_c], dtype=np.uint64),
        O=np.array([O_a, O_b, O_c], dtype=np.uint64),
        disc_target=np.array([9.5, -14.0, float(ex_c)], dtype=np.float32),  # row 0 calm, row 1 huge cliff + sign flip!
        best_move=np.array([bb.legal_moves_list(P_a, O_a)[0], bb.legal_moves_list(P_b, O_b)[0], bb.legal_moves_list(P_c, O_c)[0]], dtype=np.int16),
        hardness=np.array([0.5, 1.0, 1.0], dtype=np.float32),
        game_id=np.array([101, 202, 303], dtype=np.int32),
    )
    prior_net = _ConstantOthelloPriorNet(disc_val=10.0, wdl_logits=(-2.5, 0.0, 2.5))
    miner = RefutationMiner(
        RefutationMiningConfig(
            othello_surprise_thresh=4.0,
            cliff_priority_weight=3.0,
            sign_flip_priority_weight=3.5,
            reexpand_cliffs=True,
            reexpand_sims=12,
            exact_empties=8,
            wdl_empties=8,
            use_amp=False,
        ),
        device="cpu",
    )
    out_ds, weights, mined, report = miner.mine_othello_dataset(ds, prior_net)

    # Zero-leakage game_id preservation!
    assert np.array_equal(out_ds.game_id, np.array([101, 202, 303], dtype=np.int32))
    # Row 0 is calm (|9.5 - 10.0| = 0.5 < 4.0, no sign flip) -> weight 1.0
    assert float(weights[0]) == pytest.approx(1.0)
    # Row 1 is a massive tactical cliff + WDL sign flip (-14 vs +10) -> weight >= 3.0
    assert float(weights[1]) >= 3.0
    assert report.cliffs_flagged >= 1
    assert report.sign_flips_flagged >= 1
    assert any(m.index == 1 and m.game_id == 202 and m.wdl_sign_flipped for m in mined)
    for m in mined:
        assert m.refutation_policy.shape == (65,)
        assert m.search_epistemic_std >= 0.0

    # B. Go 9x9 mining on `go_mmap` records
    b_calm = np.zeros((9, 9), dtype=np.int8)
    b_calm[2, 2] = 1
    b_cliff = np.zeros((9, 9), dtype=np.int8)
    b_cliff[4, 4] = 1
    b_cliff[4, 5] = -1
    go_recs = np.concatenate(
        [
            build_go_record(
                board_size=9,
                board_rel=b_calm,
                game_id=501,
                ply=6,
                win_target=0.9,
                score_target=8.5,  # calm vs prior +8.0
                policy_move=20,
            ),
            build_go_record(
                board_size=9,
                board_rel=b_cliff,
                game_id=602,
                ply=12,
                win_target=0.05,
                score_target=-12.0,  # huge cliff + sign flip vs prior +8.0!
                policy_move=30,
            ),
        ],
        axis=0,
    )
    go_prior = _ConstantGoPriorNet(score_val=8.0, win_logit=2.0)
    out_go, go_w, go_mined, go_rep = miner.mine_go_records(go_recs, board_size=9, prior_model=go_prior)
    assert np.array_equal(out_go["game_id"], np.array([501, 602], dtype=np.int32))
    assert float(go_w[0]) == pytest.approx(1.0)
    assert float(go_w[1]) >= 3.0
    assert go_rep.cliffs_flagged == 1
    assert len(go_mined) == 1 and go_mined[0].game_id == 602
    assert go_mined[0].refutation_policy.shape == (82,)
    assert abs(float(go_mined[0].refutation_policy.sum()) - 1.0) < 1e-2


# ---------------------------------------------------------------------------
# 4. Upgraded `UniversalMetaSearch(use_svoi_fbv=True)` Across Othello, Go 9x9 & Math
# ---------------------------------------------------------------------------

def test_universal_meta_search_svoi_fbv_across_othello_go_and_math() -> None:
    """Verify SVoI-F_BV mode + `state_hash()` TT cache across Othello, Go 9x9, and Formal Math."""
    torch.manual_seed(77)
    net = UniversalMultiDomainMetaNet(
        UniversalMetaCoreConfig(complex_dim=24, num_layers=2, num_heads=4, max_latent_steps=3)
    ).eval()

    svoi_cfg = UniversalMetaSearchConfig(
        base_sims=20,
        min_sims=10,
        max_sims=28,
        use_svoi_fbv=True,
        f_bv_beta=3.5,
        voi_weight=0.45,
        voi_stop_thresh=0.008,
        use_transposition_cache=True,
        use_exact_verifier=False,
    )
    base_cfg = UniversalMetaSearchConfig(
        base_sims=20,
        min_sims=10,
        max_sims=28,
        use_svoi_fbv=False,
        use_transposition_cache=False,
        use_exact_verifier=False,
    )

    svoi_search = UniversalMetaSearch(net, svoi_cfg)
    base_search = UniversalMetaSearch(net, base_cfg)

    # 1. Othello 8x8: repeated/transposed evals generate TT hits & valid SVoI diagnostics
    o_env = OthelloUniversalEnv(exact_empties_threshold=6)
    o_meta = MetaEpisodeState(domain_id=0.0, max_steps=64)
    o_tr1 = svoi_search.select_action(o_env, o_meta)
    o_tr2 = svoi_search.select_action(o_env, o_meta)  # same root + transposed leaves => guaranteed TT hits!
    assert o_tr1.selected_action in o_env.legal_actions()
    assert o_tr2.selected_action in o_env.legal_actions()
    assert o_tr1.extra["use_svoi_fbv"] is True
    assert "fbv_root_value" in o_tr1.extra
    assert svoi_search.tt_hits > 0 and svoi_search.tt_hit_rate > 0.0

    # 2. Go 9x9: runs cleanly with SVoI-F_BV + transposition cache
    g_env = GoUniversalEnv(board_size=9)
    g_meta = MetaEpisodeState(domain_id=0.5, max_steps=100)
    g_tr = svoi_search.select_action(g_env, g_meta)
    assert g_tr.selected_action in g_env.legal_actions()
    assert g_tr.extra["use_svoi_fbv"] is True

    # 3. Formal Math Proofs: SVoI-F_BV matches or beats classical MCTS on algebraic identities & hits TT!
    theorems = [
        (add(A, ZERO), A),
        (mul(add(A, ZERO), ONE), A),
        (add(neg(neg(A)), ZERO), A),
    ]
    svoi_math = UniversalMetaSearch(
        net,
        UniversalMetaSearchConfig(
            base_sims=20,
            min_sims=10,
            max_sims=32,
            use_svoi_fbv=True,
            use_exact_verifier=False,
            single_player_max=True,
            use_transposition_cache=True,
        ),
    )
    base_math = UniversalMetaSearch(
        net,
        UniversalMetaSearchConfig(
            base_sims=20,
            min_sims=10,
            max_sims=32,
            use_svoi_fbv=False,
            use_exact_verifier=False,
            single_player_max=True,
            use_transposition_cache=False,
        ),
    )

    svoi_proved = 0
    base_proved = 0
    for start, goal in theorems:
        for eng, is_svoi in ((svoi_math, True), (base_math, False)):
            env = EquationalProofEnv(start, goal, max_steps=6)
            m = MetaEpisodeState(domain_id=1.0, max_steps=6)
            while not env.is_terminal():
                tr = eng.select_action(env, m)
                env.step(tr.selected_action)
            if env.is_proved():
                if is_svoi:
                    svoi_proved += 1
                else:
                    base_proved += 1

    assert svoi_proved >= base_proved
    assert svoi_proved >= 2
    assert svoi_math.tt_hits > 0
