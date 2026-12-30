"""CPU verification suite for Tier-2 Non-Game Long-Range Grid Benchmarks (`16x16`).

Validates:
1. Exact 50/50 label balance, BFS ground-truth certification, and ZERO statistical shortcuts
   (wire count, terminal distance, inverter count, and closed-form linear shortcut probe ~50%)
   on both `SignedPathReach2D` and `SignedRayParity2D`.
2. Exact D4 equivariance (`< 1e-4`) across all 8 symmetries for `HopfGridV5Net` and
   `D4EquivGridResNet` on both `connected` and `parity` heads.
3. Strict honest MAC parity (`MAC_baseline >= MAC_hopf`) across `VanillaRoPEViT2D`,
   `IsoFlopGridResNet`, and `D4EquivGridResNet`.
4. Clean finite gradients & 2-step CPU optimization sanity for all 4 architectures.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from othello_hopf.benchmarks.long_range_grid import (
    D4EquivGridResNet,
    HopfGridV5Config,
    HopfGridV5Net,
    IsoFlopGridResNet,
    VanillaRoPEViT2D,
    d4_spatial_torch,
    generate_signed_path_reach_2d,
    generate_signed_ray_parity_2d,
    match_grid_resnet_to_hopf_budget,
    match_grid_vit_to_hopf_budget,
    profile_grid_model,
    verify_circuit_exact,
)


def _linear_shortcut_probe_acc(grids: np.ndarray, labels: np.ndarray) -> float:
    """Closed-form ridge linear classifier on global/geometric shortcut features (held-out half)."""
    n = grids.shape[0]
    feats = np.zeros((n, 7), dtype=np.float64)
    for i in range(n):
        wire = grids[i, 0]
        term = grids[i, 1]
        inv = grids[i, 2]
        t_pts = np.argwhere(term > 0.5)
        w_pts = np.argwhere(wire > 0.5)
        dr = abs(float(t_pts[0, 0] - t_pts[1, 0]))
        dc = abs(float(t_pts[0, 1] - t_pts[1, 1]))
        bbox_h = float(w_pts[:, 0].max() - w_pts[:, 0].min() + 1)
        bbox_w = float(w_pts[:, 1].max() - w_pts[:, 1].min() + 1)
        feats[i, 0] = float(wire.sum())
        feats[i, 1] = float(inv.sum())
        feats[i, 2] = np.sqrt(dr * dr + dc * dc)
        feats[i, 3] = dr + dc
        feats[i, 4] = float(t_pts[:, 0].mean() + t_pts[:, 1].mean())
        feats[i, 5] = bbox_h * bbox_w
        feats[i, 6] = 1.0

    # Standardize non-bias cols on train half and evaluate on val half
    mid = n // 2
    x_tr, x_va = feats[:mid].copy(), feats[mid:].copy()
    y_tr = 2.0 * labels[:mid].astype(np.float64) - 1.0
    y_va = labels[mid:].astype(np.float64)

    mu = x_tr[:, :6].mean(axis=0)
    sd = x_tr[:, :6].std(axis=0) + 1e-6
    x_tr[:, :6] = (x_tr[:, :6] - mu) / sd
    x_va[:, :6] = (x_va[:, :6] - mu) / sd

    reg = 1e-2 * np.eye(7)
    w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
    pred = (x_va @ w > 0.0).astype(np.float64)
    return float((pred == y_va).mean())


def test_signed_path_reach_2d_exact_balance_and_zero_shortcuts() -> None:
    ds = generate_signed_path_reach_2d(num_samples=600, grid_size=16, total_inverters=6, seed=42)
    g = ds["grid"]
    conn = ds["connected"]
    par = ds["parity"]

    assert g.shape == (600, 4, 16, 16)
    assert conn.shape == (600,)
    assert par.shape == (600,)

    # Exact channel invariants
    assert np.allclose(g[:, 0] + g[:, 3], 1.0)
    assert np.all(g[:, 1].sum(axis=(1, 2)) == 2.0)
    assert np.all(g[:, 2].sum(axis=(1, 2)) == 6.0)

    # Exact 50/50 connectivity & 50/50 parity balance on connected subset
    assert abs(float(conn.mean()) - 0.5) < 1e-6
    conn_mask = conn > 0.5
    par_conn = par[conn_mask]
    assert np.all((par_conn == 0.0) | (par_conn == 1.0))
    assert abs(float(par_conn.mean()) - 0.5) < 1e-6
    assert np.all(par[~conn_mask] < 0.0)

    # Re-certify first 100 grids with exact 4-connected BFS verifier
    for i in range(100):
        is_c, p_sign, p_len, p_inv = verify_circuit_exact(g[i, 0], g[i, 1], g[i, 2])
        assert is_c == bool(conn[i] > 0.5)
        if is_c:
            assert (p_sign > 0) == bool(par[i] > 0.5)
            assert p_len == int(ds["path_len"][i]) and p_len >= 10
            assert p_inv == int(ds["num_path_inverters"][i])

    # Zero-shortcut distribution matching checks
    wire_cnt = g[:, 0].sum(axis=(1, 2))
    assert abs(float(wire_cnt[conn_mask].mean() - wire_cnt[~conn_mask].mean())) < 1.5

    par_even = conn_mask & (par > 0.5)
    par_odd = conn_mask & (par < 0.5)
    assert abs(float(ds["num_path_inverters"][par_even].mean() - ds["num_path_inverters"][par_odd].mean())) < 0.35

    # Shortcut probe must be near 50% chance for BOTH connectivity and signed parity!
    conn_probe_acc = _linear_shortcut_probe_acc(g, conn)
    par_probe_acc = _linear_shortcut_probe_acc(g[conn_mask], par[conn_mask])
    assert conn_probe_acc < 0.58, f"Connectivity shortcut detected: linear probe={conn_probe_acc:.3f}"
    assert par_probe_acc < 0.58, f"Parity shortcut detected: linear probe={par_probe_acc:.3f}"


def test_signed_ray_parity_2d_pure_holonomy_and_zero_shortcuts() -> None:
    ds = generate_signed_ray_parity_2d(num_samples=400, grid_size=16, total_inverters=6, seed=123)
    g = ds["grid"]
    assert g.shape == (400, 4, 16, 16)
    assert np.all(ds["connected"] == 1.0)
    assert abs(float(ds["parity"].mean()) - 0.5) < 1e-6
    assert np.all(g[:, 2].sum(axis=(1, 2)) == 6.0)

    probe_acc = _linear_shortcut_probe_acc(g, ds["parity"])
    assert probe_acc < 0.58, f"Pure parity shortcut detected: linear probe={probe_acc:.3f}"


def test_hopf_grid_v5_and_d4_resnet_exact_d4_equivariance() -> None:
    torch.manual_seed(7)
    ds = generate_signed_path_reach_2d(num_samples=4, grid_size=16, total_inverters=6, seed=99)
    xs = torch.from_numpy(ds["grid"])

    hopf = HopfGridV5Net(HopfGridV5Config(grid_size=16)).eval()
    # Perturb weights away from small init so every operator contributes nontrivial signal
    with torch.no_grad():
        for p in hopf.parameters():
            p.add_(torch.randn_like(p) * 0.03)
        o0 = hopf(xs)
        for sym in range(8):
            os = hopf(d4_spatial_torch(xs, sym))
            c_err = (os.conn_logit - o0.conn_logit).abs().max().item()
            p_err = (os.parity_logit - o0.parity_logit).abs().max().item()
            assert c_err < 1e-4, f"HopfGridV5Net conn D4 err at sym={sym}: {c_err}"
            assert p_err < 1e-4, f"HopfGridV5Net parity D4 err at sym={sym}: {p_err}"

    _, d4_res = match_grid_resnet_to_hopf_budget(hopf, num_blocks=6, d4_equivariant=True)
    d4_res.eval()
    with torch.no_grad():
        o0_r = d4_res(xs)
        for sym in range(8):
            os_r = d4_res(d4_spatial_torch(xs, sym))
            assert (os_r.conn_logit - o0_r.conn_logit).abs().max().item() < 1e-4
            assert (os_r.parity_logit - o0_r.parity_logit).abs().max().item() < 1e-4


def test_exact_mac_parity_all_baselines_ge_hopf() -> None:
    hopf = HopfGridV5Net(HopfGridV5Config(grid_size=16))
    p_hopf = profile_grid_model(hopf, grid_size=16)
    assert p_hopf.physics_op_macs > 0 and p_hopf.module_macs > 0

    _, vit = match_grid_vit_to_hopf_budget(hopf, num_blocks=3, num_heads=4, ffn_mult=2.0)
    p_vit = profile_grid_model(vit, grid_size=16)
    assert isinstance(vit, VanillaRoPEViT2D)
    assert p_vit.physics_op_macs > 0  # QK^T + AV + 2D RoPE honestly counted!
    assert p_vit.total_macs >= p_hopf.total_macs

    _, res = match_grid_resnet_to_hopf_budget(hopf, num_blocks=6, d4_equivariant=False)
    p_res = profile_grid_model(res, grid_size=16)
    assert isinstance(res, IsoFlopGridResNet)
    assert p_res.total_macs >= p_hopf.total_macs

    _, d4_res = match_grid_resnet_to_hopf_budget(hopf, num_blocks=6, d4_equivariant=True)
    p_d4 = profile_grid_model(d4_res, grid_size=16)
    assert isinstance(d4_res, D4EquivGridResNet)
    assert p_d4.total_macs >= p_hopf.total_macs


def test_cpu_2step_gradient_and_overfit_sanity() -> None:
    torch.manual_seed(0)
    ds = generate_signed_path_reach_2d(num_samples=8, grid_size=16, total_inverters=6, seed=11)
    xb = torch.from_numpy(ds["grid"])
    cb = torch.from_numpy(ds["connected"])
    pb = torch.from_numpy(ds["parity"])
    valid_p = pb >= 0.0

    # Lean sizes for fast CPU unit-test sanity across all 4 model classes
    hopf = HopfGridV5Net(HopfGridV5Config(grid_size=16, complex_dim=8, num_blocks=2, num_heads=2, hidden_complex=8, ray_channels=2, local_d4_channels=8))
    _, vit = match_grid_vit_to_hopf_budget(hopf, num_blocks=2, num_heads=4)
    _, res = match_grid_resnet_to_hopf_budget(hopf, num_blocks=2, d4_equivariant=False)
    _, d4_res = match_grid_resnet_to_hopf_budget(hopf, num_blocks=2, d4_equivariant=True)

    for model in (hopf, vit, res, d4_res):
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        losses: list[float] = []
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out.conn_logit, cb) + F.binary_cross_entropy_with_logits(
                out.parity_logit[valid_p], pb[valid_p]
            )
            assert torch.isfinite(loss), f"Non-finite loss on {type(model).__name__}"
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0], f"Expected CPU overfit progress on {type(model).__name__}: {losses}"
