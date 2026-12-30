"""Verification suite for Pillar 5 Gate G1-B: 9x9 Go full-game dataset, leakage, 4-head D4, MAC parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from othello_hopf.go.dataset_9x9 import (
    generate_go9_dataset,
    load_go9_dataset,
    save_go9_dataset,
    split_go9_by_game,
)
from othello_hopf.go.hopf_go_net import (
    D4EquivGoResNet,
    HopfGoConfig,
    HopfGoNet,
    HopfGoV5Config,
    HopfGoV5Net,
    IsoFlopGoResNet,
    match_go_resnet_to_hopf_budget,
    profile_go_model,
)


def _d4_torch_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def _d4_torch_policy(x: torch.Tensor, sym: int) -> torch.Tensor:
    b = x[..., :81].reshape(*x.shape[:-1], 9, 9)
    b = _d4_torch_spatial(b, sym).reshape(*x.shape[:-1], 81)
    return torch.cat([b, x[..., 81:82]], dim=-1)


def test_go9_dataset_generation_tromp_taylor_consistency_and_no_leakage(tmp_path: Path) -> None:
    ds = generate_go9_dataset(num_games=12, komi=7.0, seed=101)
    n = len(ds["score_target"])
    assert n >= 100
    assert ds["spatial"].shape == (n, 20, 9, 9)
    assert ds["global_feat"].shape == (n, 8)
    assert ds["score_target"].shape == (n,)
    assert ds["win_target"].shape == (n,)
    assert ds["ownership"].shape == (n, 9, 9)
    assert ds["policy_target"].shape == (n,)
    assert ds["legal_mask"].shape == (n, 82)
    assert ds["game_id"].shape == (n,)

    # Exact Tromp-Taylor score vs ownership + komi consistency check on EVERY recorded position!
    # global_feat[:, 1] == komi_stm / 15.0  =>  score_target == sum(ownership) + komi_stm
    komi_stm = ds["global_feat"][:, 1] * 15.0
    reconstructed_score = ds["ownership"].sum(axis=(1, 2)) + komi_stm
    assert np.allclose(ds["score_target"], reconstructed_score, atol=1e-4)

    # Every recorded policy_target must be legal in legal_mask!
    pol_legal = ds["legal_mask"][np.arange(n), ds["policy_target"]]
    assert bool(pol_legal.all())

    # Exact save/load round-trip
    npz_path = save_go9_dataset(tmp_path / "go9_test.npz", ds)
    ds2 = load_go9_dataset(npz_path)
    assert set(ds2.keys()) == set(ds.keys())
    assert np.array_equal(ds["game_id"], ds2["game_id"])
    assert np.allclose(ds["score_target"], ds2["score_target"])

    # Strict game_id train/val split with ZERO game leakage!
    tr, va = split_go9_by_game(ds, val_fraction=0.25, seed=7)
    tr_gids = set(int(g) for g in np.unique(tr["game_id"]))
    va_gids = set(int(g) for g in np.unique(va["game_id"]))
    assert len(tr_gids) >= 1 and len(va_gids) >= 1
    assert tr_gids.isdisjoint(va_gids), f"Game leakage detected: {tr_gids & va_gids}"
    assert len(tr["score_target"]) + len(va["score_target"]) == n


def test_hopf_go_9x9_4head_exact_d4_equivariance_and_zero_init() -> None:
    torch.manual_seed(42)
    ds = generate_go9_dataset(num_games=4, komi=7.0, seed=55)
    xs = torch.from_numpy(ds["spatial"][:4])
    xg = torch.from_numpy(ds["global_feat"][:4])

    cfg = HopfGoConfig(
        board_size=9,
        spinor_channels=6,
        num_stages=2,
        stage_hidden=32,
        num_phase_leaves=12,
        phase_head_hidden=48,
        use_dirichlet_bc=True,
        use_plaquette_twist=True,
        use_spinor_loop=True,
        spinor_loop_steps=2,
        spinor_loop_heads=4,
    )
    net = HopfGoNet(cfg).eval()

    # 1. Exact zero-init Keldysh identity on BOTH value_logit and score_pred!
    with torch.no_grad():
        o_init = net(xs, xg)
        assert len(o_init.stage_values) == 1 + cfg.num_stages + 1
        assert len(o_init.stage_scores) == 1 + cfg.num_stages + 1
        for k in range(len(o_init.stage_values)):
            assert (o_init.stage_values[k] - o_init.stage_values[0]).abs().max().item() < 1e-6
            assert (o_init.stage_scores[k] - o_init.stage_scores[0]).abs().max().item() < 1e-6

    # 2. Perturb all weights away from zero-init and verify ALL 4 HEADS strictly D4-equivariant (< 1e-4)!
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)

        o0 = net(xs, xg)
        for sym in range(8):
            os = net(_d4_torch_spatial(xs, sym), xg)
            v_err = (os.value_logit - o0.value_logit).abs().max().item()
            s_err = (os.score_pred - o0.score_pred).abs().max().item()
            o_err = (os.ownership_logits - _d4_torch_spatial(o0.ownership_logits, sym)).abs().max().item()
            p_err = (os.policy_logits - _d4_torch_policy(o0.policy_logits, sym)).abs().max().item()
            assert v_err < 1e-4, f"value D4 err at sym={sym}: {v_err}"
            assert s_err < 1e-4, f"score D4 err at sym={sym}: {s_err}"
            assert o_err < 1e-4, f"ownership D4 err at sym={sym}: {o_err}"
            assert p_err < 1e-4, f"policy D4 err at sym={sym}: {p_err}"


def test_go_9x9_exact_mac_parity_and_d4_resnet_4heads() -> None:
    torch.manual_seed(9)
    hopf = HopfGoNet(
        HopfGoConfig(
            board_size=9,
            spinor_channels=6,
            num_stages=2,
            stage_hidden=32,
            num_phase_leaves=12,
            phase_head_hidden=48,
            use_plaquette_twist=True,
            use_spinor_loop=True,
            spinor_loop_steps=2,
            spinor_loop_heads=4,
        )
    )
    hopf_prof = profile_go_model(hopf, board_size=9)

    _, res = match_go_resnet_to_hopf_budget(hopf, num_blocks=4, prefer_ge=True, d4_equivariant=False)
    res_prof = profile_go_model(res, board_size=9)
    assert isinstance(res, IsoFlopGoResNet)
    assert res_prof.total_macs >= hopf_prof.total_macs

    _, d4_res = match_go_resnet_to_hopf_budget(hopf, num_blocks=4, prefer_ge=True, d4_equivariant=True)
    d4_prof = profile_go_model(d4_res, board_size=9)
    assert isinstance(d4_res, D4EquivGoResNet)
    assert d4_prof.total_macs >= hopf_prof.total_macs

    # Verify D4EquivGoResNet-9x9 is strictly D4-equivariant on all 4 heads too!
    xs = torch.randn(2, 20, 9, 9)
    xg = torch.rand(2, 8)
    d4_res.eval()
    with torch.no_grad():
        o0 = d4_res(xs, xg)
        for sym in range(8):
            os = d4_res(_d4_torch_spatial(xs, sym), xg)
            assert (os.value_logit - o0.value_logit).abs().max().item() < 1e-4
            assert (os.score_pred - o0.score_pred).abs().max().item() < 1e-4
            assert (os.ownership_logits - _d4_torch_spatial(o0.ownership_logits, sym)).abs().max().item() < 1e-4
            assert (os.policy_logits - _d4_torch_policy(o0.policy_logits, sym)).abs().max().item() < 1e-4


def test_hopf_go_v5_9x9_4head_exact_d4_zero_init_and_mac_parity() -> None:
    torch.manual_seed(17)
    cfg = HopfGoV5Config(
        board_size=9,
        complex_dim=16,
        num_blocks=2,
        num_heads=4,
        hidden_complex=16,
        stem_ray_channels=4,
        local_d4_channels=32,
        use_cgle_diffusion=True,
    )
    net = HopfGoV5Net(cfg).eval()
    xs = torch.randn(2, 20, 9, 9)
    xg = torch.rand(2, 8)

    # 1. Zero-init Keldysh stage identity across all 3 blocks
    with torch.no_grad():
        o_init = net(xs, xg)
        assert len(o_init.stage_values) == 1 + cfg.num_blocks
        assert len(o_init.stage_scores) == 1 + cfg.num_blocks
        for k in range(len(o_init.stage_values)):
            assert (o_init.stage_values[k] - o_init.stage_values[0]).abs().max().item() < 1e-6
            assert (o_init.stage_scores[k] - o_init.stage_scores[0]).abs().max().item() < 1e-6

    # 2. Perturb weights away from zero-init and verify ALL 4 HEADS strictly D4-equivariant (< 1e-4)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        o0 = net(xs, xg)
        for sym in range(8):
            os = net(_d4_torch_spatial(xs, sym), xg)
            assert (os.value_logit - o0.value_logit).abs().max().item() < 1e-4
            assert (os.score_pred - o0.score_pred).abs().max().item() < 1e-4
            assert (os.ownership_logits - _d4_torch_spatial(o0.ownership_logits, sym)).abs().max().item() < 1e-4
            assert (os.policy_logits - _d4_torch_policy(o0.policy_logits, sym)).abs().max().item() < 1e-4

    # 3. Exact MAC parity against 4b_36c ResNet control
    v5_prof = profile_go_model(net, board_size=9)
    _, res = match_go_resnet_to_hopf_budget(
        HopfGoNet(
            HopfGoConfig(
                board_size=9,
                spinor_channels=8,
                num_stages=1,
                stage_hidden=36,
                num_phase_leaves=12,
                use_plaquette_twist=True,
                use_spinor_loop=True,
                use_dense_d4_mix=True,
            )
        ),
        num_blocks=4,
        prefer_ge=True,
        d4_equivariant=False,
    )
    res_prof = profile_go_model(res, board_size=9)
    assert res_prof.total_macs >= v5_prof.total_macs
