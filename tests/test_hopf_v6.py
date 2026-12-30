"""Verification suite for Track-2 HopfV6 (Othello 8x8, Go 9x9, Go 19x19) & HopfV6Loss.

Verifies:
1. Zero `@torch.jit.script` decorators / calls in `hopf_v6.py` and `v6_loss.py` (`torch.compile`-ready).
2. Exact D4 dihedral equivariance (`< 1e-4` FP32) across ALL 8 symmetries on `8x8` Othello,
   `9x9` Go, and `19x19` Go across EVERY output head (`value_mean`, `disc_diff`, `value_std`,
   `wdl_logits`, `disc_dist_logits`/`score_dist_logits`, `policy_logits`, `opp_policy_logits`,
   and `ownership_logits`).
3. Exact global U(1) complex-phase covariance (`< 1e-5`) of `HopfV6Block` (`ComplexRMSNorm` +
   `ComplexQKRMSNorm` + `HermitianCTCV6Attention` + `ComplexSwiGLUV6`).
4. All 4 named factory constructors (`othello_champ`, `othello_small`, `go_9x9`, `go_19x19`),
   `profile_model` compatibility, and exact `exact_mac_breakdown()` accounting.
5. `build_v6_mup_param_groups` 100% disjoint coverage, exact `D_base / D_c` LR scaling, and
   `weight_decay = 0.0` on norms, biases, and gauge/geometry scalars.
6. `HopfV6Loss` FP32 & BF16 finite gradients, strict DDP zero-unused-parameter safety (even when
   `opp_policy_target` is all `-1` / `None` or `ownership_target` is `None`), HL-Gauss exactness,
   and 4-step overfit convergence.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from othello_hopf.bench.profiler import profile_model
from othello_hopf.losses.v6_loss import (
    HopfV6Loss,
    HopfV6LossConfig,
    hl_gauss_target_probs,
)
from othello_hopf.models.hopf_v6 import (
    HopfV6Block,
    HopfV6Config,
    HopfV6Net,
    build_d4_pairwise_geometry,
    build_hopf_v6_go_9x9,
    build_hopf_v6_go_19x19,
    build_hopf_v6_othello_champ,
    build_hopf_v6_othello_small,
    build_v6_mup_param_groups,
)


def _d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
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


def _d4_policy(p: torch.Tensor, sym: int, board_size: int) -> torch.Tensor:
    n_pts = board_size * board_size
    board = p[..., :n_pts].reshape(*p.shape[:-1], board_size, board_size)
    board = _d4_spatial(board, sym).reshape(*p.shape[:-1], n_pts)
    return torch.cat([board, p[..., n_pts : n_pts + 1]], dim=-1)


def _dummy_batch(
    batch_size: int,
    board_size: int,
    in_channels: int,
    global_dim: int,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    S = board_size
    xs = torch.zeros((batch_size, in_channels, S, S), dtype=torch.float32)
    occ = torch.randint(0, 3, (batch_size, S, S), generator=g)
    xs[:, 0] = (occ == 1).float()
    xs[:, 1] = (occ == 2).float()
    xs[:, 2] = (occ == 0).float()
    xs[:, 3] = ((occ == 0) & (torch.rand((batch_size, S, S), generator=g) > 0.65)).float()
    if in_channels > 4:
        xs[:, 4] = ((occ == 0) & (torch.rand((batch_size, S, S), generator=g) > 0.65)).float()
    if in_channels > 6:
        xs[:, 5] = (xs[:, 0] > 0.5).float() * (torch.rand((batch_size, S, S), generator=g) > 0.85).float()
        xs[:, 6] = (xs[:, 1] > 0.5).float() * (torch.rand((batch_size, S, S), generator=g) > 0.85).float()
    if in_channels > 7:
        xs[:, 7:] = torch.rand((batch_size, in_channels - 7, S, S), generator=g) * 0.25

    xg = torch.rand((batch_size, global_dim), generator=g)
    xg[:, 0] = xs[:, 2].sum(dim=(1, 2)) / float(S * S)

    n_pts = S * S
    lm = torch.zeros((batch_size, n_pts + 1), dtype=torch.bool)
    lm[:, :n_pts] = xs[:, 3].reshape(batch_size, n_pts) > 0.5
    lm[:, n_pts] = ~lm[:, :n_pts].any(dim=-1)
    return xs, xg, lm


def test_zero_torch_jit_script_in_v6_sources() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "othello_hopf"
    for rel in ("models/hopf_v6.py", "losses/v6_loss.py"):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    dec_str = ast.unparse(dec)
                    assert "jit.script" not in dec_str, f"Found forbidden decorator {dec_str} in {rel}"
            if isinstance(node, ast.Attribute) and node.attr == "script":
                full = ast.unparse(node)
                assert "jit" not in full, f"Found forbidden jit.script call {full} in {rel}"


@pytest.mark.parametrize(
    "domain,board_size,in_ch,gl_dim,d_c,blocks,heads,ray_ch,perim",
    [
        ("othello", 8, 15, 6, 32, 2, 4, 4, True),
        ("go", 9, 20, 8, 32, 2, 4, 4, False),
        ("go", 19, 20, 8, 16, 2, 2, 2, False),
    ],
)
def test_hopf_v6_exact_d4_equivariance_all_domains(
    domain: str,
    board_size: int,
    in_ch: int,
    gl_dim: int,
    d_c: int,
    blocks: int,
    heads: int,
    ray_ch: int,
    perim: bool,
) -> None:
    torch.manual_seed(101 + board_size)
    cfg = HopfV6Config(
        domain=domain,
        board_size=board_size,
        in_channels=in_ch,
        global_dim=gl_dim,
        complex_dim=d_c,
        num_blocks=blocks,
        num_heads=heads,
        ffn_mult=2.0,
        stem_ray_channels=ray_ch,
        use_perimeter_stem=perim,
        use_stability_bc=(domain == "othello"),
        use_betti_parity=(domain == "othello"),
        head_hidden=48,
        score_min=-128.0 if board_size == 19 else -64.0,
        score_max=128.0 if board_size == 19 else 64.0,
    )
    model = HopfV6Net(cfg).eval()
    xs, xg, _ = _dummy_batch(2, board_size, in_ch, gl_dim, seed=7 + board_size)

    with torch.no_grad():
        o0 = model(xs, xg)
        assert torch.all(o0.value_std > 0.0)
        assert torch.equal(o0.disc_diff, o0.value_mean)
        if domain == "othello":
            assert o0.disc_dist_logits is not None and o0.disc_dist_logits.shape == (2, 129)
            assert o0.ownership_logits is None
        else:
            assert o0.score_dist_logits is not None and o0.score_dist_logits.shape == (2, 129)
            assert o0.ownership_logits is not None and o0.ownership_logits.shape == (2, board_size, board_size)

        for sym in range(8):
            os = model(_d4_spatial(xs, sym), xg)
            assert float((os.value_mean - o0.value_mean).abs().max().item()) < 1e-4, f"value_mean err sym={sym}"
            assert float((os.value_std - o0.value_std).abs().max().item()) < 1e-4, f"value_std err sym={sym}"
            assert float((os.wdl_logits - o0.wdl_logits).abs().max().item()) < 1e-4, f"wdl err sym={sym}"
            pol_err = float((os.policy_logits - _d4_policy(o0.policy_logits, sym, board_size)).abs().max().item())
            opp_err = float((os.opp_policy_logits - _d4_policy(o0.opp_policy_logits, sym, board_size)).abs().max().item())
            assert pol_err < 1e-4, f"{domain} {board_size}x{board_size} pol err sym={sym}: {pol_err}"
            assert opp_err < 1e-4, f"{domain} {board_size}x{board_size} opp_pol err sym={sym}: {opp_err}"
            if domain == "othello":
                assert o0.disc_dist_logits is not None and os.disc_dist_logits is not None
                assert float((os.disc_dist_logits - o0.disc_dist_logits).abs().max().item()) < 1e-4
            else:
                assert o0.score_dist_logits is not None and os.score_dist_logits is not None
                assert float((os.score_dist_logits - o0.score_dist_logits).abs().max().item()) < 1e-4
                assert o0.ownership_logits is not None and os.ownership_logits is not None
                own_err = float((os.ownership_logits - _d4_spatial(o0.ownership_logits, sym)).abs().max().item())
                assert own_err < 1e-4, f"go {board_size}x{board_size} ownership err sym={sym}: {own_err}"


def test_hopf_v6_block_exact_global_u1_covariance() -> None:
    """Verify `HopfV6Block(e^{i alpha} z) == e^{i alpha} HopfV6Block(z)` to `< 1e-5`."""
    torch.manual_seed(17)
    D_c = 32
    blk = HopfV6Block(
        complex_dim=D_c, num_heads=4, hidden_complex=48, attn_mode="hermitian_ctc", use_qk_rmsnorm=True
    ).eval()
    geom = build_d4_pairwise_geometry(8)
    z = torch.randn(2, 64, 2 * D_c)
    stiffness = torch.ones(2, 64, 1)

    def _rot_u1(t: torch.Tensor, alpha: float) -> torch.Tensor:
        u, v = t.chunk(2, dim=-1)
        ca, sa = math.cos(alpha), math.sin(alpha)
        return torch.cat([u * ca - v * sa, u * sa + v * ca], dim=-1)

    with torch.no_grad():
        y0 = blk(z, geom, stiffness)
        for alpha in (0.73, 1.5707963, -2.19):
            y_rot = blk(_rot_u1(z, alpha), geom, stiffness)
            y_exp = _rot_u1(y0, alpha)
            err = float((y_rot - y_exp).abs().max().item())
            assert err < 1e-5, f"Global U(1) covariance error at alpha={alpha}: {err}"


def test_hopf_v6_factories_mac_profile_and_mup_groups() -> None:
    small = build_hopf_v6_othello_small()
    champ = build_hopf_v6_othello_champ()
    go9 = build_hopf_v6_go_9x9()
    go19 = build_hopf_v6_go_19x19()

    # Verify profiler.profile_model works seamlessly on Othello V6
    prof_small = profile_model(small)
    bd_small = small.exact_mac_breakdown()
    assert prof_small.params == bd_small["params"]
    assert prof_small.module_macs == bd_small["module_macs"]
    assert bd_small["physics_and_attn_macs"] == small.extra_physics_macs()
    assert bd_small["total_macs"] == bd_small["module_macs"] + bd_small["physics_and_attn_macs"]

    # Check exact parameter scales across all 3 Track-2 flagship factories
    p_champ = sum(p.numel() for p in champ.parameters())
    p_go9 = sum(p.numel() for p in go9.parameters())
    p_go19 = sum(p.numel() for p in go19.parameters())
    assert 4_000_000 <= p_champ <= 5_600_000, f"Unexpected othello_champ params: {p_champ}"
    assert 1_600_000 <= p_go9 <= 2_600_000, f"Unexpected go_9x9 params: {p_go9}"
    assert 4_200_000 <= p_go19 <= 6_200_000, f"Unexpected go_19x19 params: {p_go19}"
    assert champ.extra_physics_macs() > 0
    assert go9.extra_physics_macs() > 0
    assert go19.extra_physics_macs() > 0

    # Verify MuP param groups: 100% disjoint coverage, zero duplicates, exact LR & WD rules
    for model in (champ, go9, go19):
        base_lr = 2.4e-3
        wd = 1e-4
        groups = build_v6_mup_param_groups(model, base_lr=base_lr, weight_decay=wd, base_complex_dim=32)
        by_name = {g["name"]: g for g in groups}
        assert set(by_name.keys()) == {"mup_hidden_decay", "mup_input_decay", "mup_no_decay"}

        seen: set[int] = set()
        for g in groups:
            for p in g["params"]:
                pid = id(p)
                assert pid not in seen, "Duplicate parameter in MuP groups!"
                seen.add(pid)
        expected = {id(p) for p in model.parameters() if p.requires_grad}
        assert seen == expected

        expected_hidden_lr = base_lr * (32.0 / float(model.cfg.complex_dim))
        assert math.isclose(by_name["mup_hidden_decay"]["lr"], expected_hidden_lr, rel_tol=1e-9)
        assert by_name["mup_hidden_decay"]["weight_decay"] == wd
        assert math.isclose(by_name["mup_input_decay"]["lr"], base_lr, rel_tol=1e-9)
        assert by_name["mup_input_decay"]["weight_decay"] == wd
        assert math.isclose(by_name["mup_no_decay"]["lr"], base_lr, rel_tol=1e-9)
        assert by_name["mup_no_decay"]["weight_decay"] == 0.0

        no_decay_ids = {id(p) for p in by_name["mup_no_decay"]["params"]}
        hidden_ids = {id(p) for p in by_name["mup_hidden_decay"]["params"]}
        input_ids = {id(p) for p in by_name["mup_input_decay"]["params"]}

        blk0 = model.blocks[0]
        assert id(blk0.norm1.weight) in no_decay_ids
        assert blk0.attn.q_norm is not None and id(blk0.attn.q_norm.weight) in no_decay_ids
        assert id(blk0.attn.geo_bias_w) in no_decay_ids
        assert id(blk0.attn.geo_phase_w) in no_decay_ids
        assert id(blk0.attn.gamma_raw) in no_decay_ids
        assert id(blk0.attn.qkv_re) in hidden_ids
        assert id(blk0.ffn.w_down.w_re) in hidden_ids
        assert id(model.token_embed.weight) in input_ids


def test_hl_gauss_target_probs_normalization_and_expectation() -> None:
    centers = torch.linspace(-64.0, 64.0, 129)
    targets = torch.tensor([-64.0, -12.0, 0.0, 17.5, 64.0])
    probs = hl_gauss_target_probs(targets, centers, sigma_bins=1.5)
    assert probs.shape == (5, 129)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.all(probs >= 0.0)
    # Interior targets recover exact expectation closely
    exp_val = (probs * centers.view(1, -1)).sum(dim=-1)
    assert float((exp_val[1:4] - targets[1:4]).abs().max().item()) < 0.05


@pytest.mark.parametrize("use_bf16", [False, True])
def test_hopf_v6_loss_fp32_bf16_ddp_zero_unused_params_and_overfit(use_bf16: bool) -> None:
    torch.manual_seed(33)
    device = torch.device("cuda" if (use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "cpu")
    amp_dev = device.type

    # 1. Othello forward+backward with ALL-MASKED opp_policy_target (-1) -> ZERO unused params!
    oth = build_hopf_v6_othello_small().to(device).train()
    xs_o, xg_o, lm_o = _dummy_batch(4, 8, 15, 6, seed=41)
    xs_o, xg_o, lm_o = xs_o.to(device), xg_o.to(device), lm_o.to(device)
    val_o = torch.tensor([-18.0, 0.0, 6.0, 28.0], device=device)
    pol_o = torch.tensor(
        [int(torch.nonzero(lm_o[i], as_tuple=False)[0].item()) for i in range(4)],
        device=device,
        dtype=torch.long,
    )
    opp_masked = torch.full((4,), -1, device=device, dtype=torch.long)

    loss_fn = HopfV6Loss(HopfV6LossConfig(sigma_bins=1.5))
    opt = torch.optim.AdamW(build_v6_mup_param_groups(oth, base_lr=4e-3, weight_decay=1e-4))

    losses: list[float] = []
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            out = oth(xs_o, xg_o)
            # Test both all-masked (-1) on step 0 and active opp targets on steps 1..3
            opp_t = opp_masked if step == 0 else pol_o
            loss, metrics = loss_fn(
                out,
                val_o,
                policy_target=pol_o,
                legal_mask=lm_o,
                opp_policy_target=opp_t,
            )
        assert torch.isfinite(loss), f"Non-finite Othello loss (bf16={use_bf16}): {metrics}"
        loss.backward()
        unused = [n for n, p in oth.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"DDP unused params on Othello step {step}: {unused}"
        for n, p in oth.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on Othello.{n}"
        torch.nn.utils.clip_grad_norm_(oth.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected 4-step Othello overfit drop (bf16={use_bf16}): {losses}"

    # 2. Go 9x9 forward+backward with BOTH ownership_target=None (DDP check!) and real ownership BCE/MSE
    go_cfg = HopfV6Config(
        domain="go",
        board_size=9,
        in_channels=20,
        global_dim=8,
        complex_dim=32,
        num_blocks=2,
        num_heads=4,
        ffn_mult=2.0,
        stem_ray_channels=4,
        use_perimeter_stem=False,
        use_stability_bc=False,
        use_betti_parity=False,
        head_hidden=64,
    )
    go_net = HopfV6Net(go_cfg).to(device).train()
    xs_g, xg_g, lm_g = _dummy_batch(3, 9, 20, 8, seed=71)
    xs_g, xg_g, lm_g = xs_g.to(device), xg_g.to(device), lm_g.to(device)
    val_g = torch.tensor([-7.5, 0.5, 14.5], device=device)
    pol_g = torch.tensor(
        [int(torch.nonzero(lm_g[i], as_tuple=False)[0].item()) for i in range(3)],
        device=device,
        dtype=torch.long,
    )
    own_g = torch.empty((3, 9, 9), device=device).uniform_(-1.0, 1.0)

    for own_mode, own_t in (("bce", None), ("bce", own_g), ("mse", own_g)):
        go_net.zero_grad(set_to_none=True)
        g_loss_fn = HopfV6Loss(HopfV6LossConfig(ownership_loss_type=own_mode))
        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            g_out = go_net(xs_g, xg_g)
            g_loss, g_metrics = g_loss_fn(
                g_out,
                val_g,
                policy_target=pol_g,
                legal_mask=lm_g,
                opp_policy_target=None,
                ownership_target=own_t,
            )
        assert torch.isfinite(g_loss), f"Non-finite Go loss ({own_mode}, bf16={use_bf16}): {g_metrics}"
        g_loss.backward()
        unused_g = [n for n, p in go_net.named_parameters() if p.requires_grad and p.grad is None]
        assert unused_g == [], f"DDP unused params on Go ({own_mode}, own_t={own_t is not None}): {unused_g}"
        for n, p in go_net.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on Go.{n}"
