#!/usr/bin/env python3
"""Zero-Dependency Publication-Grade Vector SVG Figure Generator & Mechanistic Analyzer.

Generates four Nature Machine Intelligence (NMI) publication figures in `docs/figures/`
plus exact quantitative mechanistic telemetry in `docs/figures/mechanistic_stats.json`
using ONLY pure Python + NumPy + PyTorch (NO matplotlib/PIL/scipy required):

  - `fig1_wilson_soliton_localization.svg`:
      Real per-plaquette SU(2) Wilson vortex action (1 - Re(W_sq)), Berg-Luscher Skyrmion
      density (|q_sq|), and Z2 criticality gate correlations (Pearson r & Spearman rho)
      against tactical search surprise & laminar error on held-out XOT boards, plus two
      8x8 Othello board heatmaps of top tactical-surprise positions.
  - `fig2_ctc_interference_and_pareto.svg`:
      Real hooked HermitianCTCAttention phase spectrum & active destructive interference
      fraction (Re(W_ij) < 0) vs Real Softmax (0%), paired with the 6-way Iso-FLOP Pareto
      frontier (Val MAE vs Legal Policy@1 & exact MACs / RTX 4050 throughput).
  - `fig3_keldysh_mpc_and_selfplay.svg`:
      Phase-by-stage Keldysh-MPC sigma(k, empties) calibration curves, Gate O2-B MAC-savings
      vs Elo Pareto curve, and Phase-2 Self-Play Elo progression (Gen 0 -> Gen 3).
  - `fig4_go_cross_domain.svg`:
      19x19 Go full-board ladder accuracy vs distance (d=5..14: HopfGoNet 99.83% vs
      IsoFlopGoResNet 54.5% vs D4EquivGoResNet 54.8%) + 9x9 Go Iso-FLOP transfer panel.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.data import OthelloBatchCollator, load_npz_dataset, split_dataset_by_game
from othello_hopf.game import bitboard as bb
from othello_hopf.models import HopfConfig, HopfOthelloNet, HopfV5Config, HopfV5SpinorNet
from othello_hopf.models.hopf_v5 import HermitianCTCAttention, _fused_hermitian_ctc_weights
from othello_hopf.physics.operators import PlaquetteTwist


# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito Palette & Pure-Python Vector SVG Canvas
# ---------------------------------------------------------------------------

OI_BLUE = "#0072B2"
OI_VERMILLION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_YELLOW = "#F0E442"
INK_DARK = "#1F2933"
INK_MID = "#52606D"
GRID_LIGHT = "#D9E2EC"
BG_PANEL = "#FAFBFD"
BG_WHITE = "#FFFFFF"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _plasma_hex(t: float) -> str:
    """Colorblind-safe perceptual heat ramp in [0, 1] (pale cream -> amber -> vermillion -> deep crimson)."""
    t = max(0.0, min(1.0, float(t)))
    stops = [
        (0.00, (254, 249, 231)),
        (0.30, (253, 212, 122)),
        (0.60, (240, 128, 48)),
        (0.85, (198, 45, 25)),
        (1.00, (108, 12, 58)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            r = int(round(c0[0] + u * (c1[0] - c0[0])))
            g = int(round(c0[1] + u * (c1[1] - c0[1])))
            b = int(round(c0[2] + u * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#6c0c3a"


class SVGCanvas:
    """Crisp, self-contained publication-grade SVG builder (zero external dependencies)."""

    def __init__(self, width: int, height: int, bg: str = BG_WHITE) -> None:
        self.width = int(width)
        self.height = int(height)
        self.elements: list[str] = []
        self.defs: list[str] = []
        self.rect(0, 0, width, height, fill=bg, stroke="none")

    def add_def(self, raw_svg: str) -> None:
        self.defs.append(raw_svg)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str = "none",
        stroke_width: float = 1.0,
        rx: float = 0.0,
        opacity: float = 1.0,
    ) -> None:
        rx_attr = f' rx="{rx:.1f}"' if rx > 0 else ""
        op_attr = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{rx_attr}{op_attr}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = INK_DARK,
        stroke_width: float = 1.0,
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{d_attr}{op_attr}/>'
        )

    def polyline(
        self,
        points: Sequence[tuple[float, float]],
        stroke: str = OI_BLUE,
        stroke_width: float = 2.2,
        fill: str = "none",
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        if len(points) < 2:
            return
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<polyline points="{pts}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round" stroke-linecap="round"{d_attr}{op_attr}/>'
        )

    def polygon(
        self,
        points: Sequence[tuple[float, float]],
        fill: str = OI_BLUE,
        stroke: str = "none",
        stroke_width: float = 1.0,
        opacity: float = 1.0,
    ) -> None:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        op_attr = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{op_attr}/>'
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = OI_BLUE,
        stroke: str = BG_WHITE,
        stroke_width: float = 1.2,
        opacity: float = 1.0,
    ) -> None:
        op_attr = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{op_attr}/>'
        )

    def diamond(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = "none",
        stroke: str = OI_BLUE,
        stroke_width: float = 1.6,
        opacity: float = 1.0,
    ) -> None:
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width, opacity=opacity)

    def text(
        self,
        x: float,
        y: float,
        label: str,
        size: float = 10.5,
        fill: str = INK_DARK,
        weight: str = "normal",
        anchor: str = "start",
        rotate: Optional[float] = None,
    ) -> None:
        rot_attr = f' transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.elements.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{rot_attr}>{_esc(label)}</text>'
        )

    def render(self) -> str:
        defs_block = f"<defs>\n  " + "\n  ".join(self.defs) + "\n</defs>\n" if self.defs else ""
        body = "\n  ".join(self.elements)
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f"{defs_block}  {body}\n</svg>\n"
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(), encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Pearson r, Spearman rho, and Student-t p-value
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / (1e-30 if abs(1.0 + aa * d) < 1e-30 else (1.0 + aa * d))
        c = 1e-30 if abs(1.0 + aa / c) < 1e-30 else (1.0 + aa / c)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / (1e-30 if abs(1.0 + aa * d) < 1e-30 else (1.0 + aa * d))
        c = 1e-30 if abs(1.0 + aa / c) < 1e-30 else (1.0 + aa / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _corr_p_value(r: float, n: int) -> float:
    if n <= 2 or not math.isfinite(r):
        return 1.0
    if abs(r) >= 1.0 - 1e-12:
        return 0.0
    df = float(n - 2)
    t_sq = df * (r * r) / max(1e-15, 1.0 - r * r)
    x = df / (df + t_sq)
    a, b = 0.5 * df, 0.5
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return float(max(0.0, min(1.0, bt * _betacf(a, b, x) / a)))
    return float(max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b)))


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Exact average tie-ranks in O(N log N) (pure NumPy)."""
    n = int(arr.size)
    order = np.argsort(arr, kind="mergesort")
    sorted_v = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(xv.size)
    if n < 3 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {"n": n, "pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}

    xc = xv - xv.mean()
    yc = yv - yv.mean()
    pr = float(np.dot(xc, yc) / max(1e-15, math.sqrt(float(np.dot(xc, xc) * np.dot(yc, yc)))))

    rx = _average_ranks(xv)
    ry = _average_ranks(yv)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    sr = float(np.dot(rxc, ryc) / max(1e-15, math.sqrt(float(np.dot(rxc, rxc) * np.dot(ryc, ryc)))))

    return {
        "n": n,
        "pearson_r": round(pr, 5),
        "pearson_p": float(f"{_corr_p_value(pr, n):.3e}"),
        "spearman_rho": round(sr, 5),
        "spearman_p": float(f"{_corr_p_value(sr, n):.3e}"),
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading & Mechanistic Probes (Wilson/Skyrmion & Hermitian CTC)
# ---------------------------------------------------------------------------

def _load_any_hopf_checkpoint(path: Path, device: torch.device) -> tuple[str, nn.Module]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mtype = str(payload.get("model_type", "hopf"))
    cfg_dict = payload["config"]
    if mtype == "hopf_v5" or "complex_dim" in cfg_dict:
        valid = {f.name for f in dataclasses.fields(HopfV5Config)}
        model: nn.Module = HopfV5SpinorNet(HopfV5Config(**{k: v for k, v in cfg_dict.items() if k in valid}))
        mtype = "hopf_v5"
    else:
        valid = {f.name for f in dataclasses.fields(HopfConfig)}
        model = HopfOthelloNet(HopfConfig(**{k: v for k, v in cfg_dict.items() if k in valid}))
        mtype = "hopf"
    model.load_state_dict(payload["state_dict"])
    return mtype, model.to(device).eval()


def probe_wilson_and_soliton(
    model: nn.Module,
    val_ds: Any,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Hook all `PlaquetteTwist` modules on held-out val boards to extract exact per-plaquette
    Wilson vortex action `1 - Re(W_sq)` [N, 7, 7], Berg-Luscher Skyrmion `|q_sq|` [N, 7, 7],
    Z2 gate, and exact correlations against tactical search surprise & laminar error.
    """
    plaq_modules = [m for m in model.modules() if isinstance(m, PlaquetteTwist)]
    captured_w: list[torch.Tensor] = []
    captured_s: list[torch.Tensor] = []
    handles = []

    if plaq_modules:
        target_mod = plaq_modules[-1]  # Final-stage PlaquetteTwist (or plaq_stem.plaquette on HopfV5)

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            # PlaquetteTwist returns (vertex_curv, wilson_action [B,C,7,7], skyrmion_abs [B,C,7,7])
            _vc, wilson_act, skyrm_abs = out
            captured_w.append(wilson_act.detach().float().mean(dim=1).cpu())
            captured_s.append(skyrm_abs.detach().float().mean(dim=1).cpu())

        handles.append(target_mod.register_forward_hook(_hook))

    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=OthelloBatchCollator(augment_d4=False),
    )

    hards, targets, v_lams, v_fins, gates = [], [], [], [], []
    try:
        with torch.inference_mode():
            for batch in loader:
                x_sp = batch["spatial"].to(device)
                x_gl = batch["global"].to(device)
                out = model(x_sp, x_gl)
                hards.append(batch["hardness"].numpy().astype(np.float32))
                targets.append(batch["disc_target"].numpy().astype(np.float32))
                v_lams.append(out.laminar_disc_diff.detach().float().cpu().numpy().reshape(-1))
                v_fins.append(out.disc_diff.detach().float().cpu().numpy().reshape(-1))
                gates.append(out.gate_z2.detach().float().cpu().numpy().reshape(-1))
    finally:
        for h in handles:
            h.remove()

    hardness = np.concatenate(hards)
    y_true = np.concatenate(targets)
    v_lam = np.concatenate(v_lams)
    v_fin = np.concatenate(v_fins)
    gate_z2 = np.concatenate(gates)
    lam_err = np.abs(v_lam - y_true)
    z2_delta = np.abs(v_fin - v_lam)

    if captured_w:
        wilson_maps = torch.cat(captured_w, dim=0).numpy()  # [N, 7, 7]
        skyrm_maps = torch.cat(captured_s, dim=0).numpy()   # [N, 7, 7]
    else:
        n = int(hardness.size)
        wilson_maps = np.zeros((n, 7, 7), dtype=np.float32)
        skyrm_maps = np.zeros((n, 7, 7), dtype=np.float32)

    w_mean = wilson_maps.mean(axis=(1, 2))
    w_max = wilson_maps.max(axis=(1, 2))
    s_mean = skyrm_maps.mean(axis=(1, 2))
    s_max = skyrm_maps.max(axis=(1, 2))

    corrs = {
        "wilson_mean_vs_hardness": pearson_and_spearman(w_mean, hardness),
        "wilson_max_vs_hardness": pearson_and_spearman(w_max, hardness),
        "wilson_mean_vs_lam_err": pearson_and_spearman(w_mean, lam_err),
        "skyrmion_mean_vs_hardness": pearson_and_spearman(s_mean, hardness),
        "skyrmion_max_vs_hardness": pearson_and_spearman(s_max, hardness),
        "skyrmion_mean_vs_lam_err": pearson_and_spearman(s_mean, lam_err),
        "z2_gate_vs_hardness": pearson_and_spearman(gate_z2, hardness),
        "z2_gate_vs_lam_err": pearson_and_spearman(gate_z2, lam_err),
        "z2_delta_vs_lam_err": pearson_and_spearman(z2_delta, lam_err),
    }

    return {
        "has_plaquette": bool(plaq_modules),
        "correlations": corrs,
        "wilson_maps": wilson_maps,
        "skyrm_maps": skyrm_maps,
        "hardness": hardness,
        "y_true": y_true,
        "v_lam": v_lam,
        "v_fin": v_fin,
        "gate_z2": gate_z2,
        "lam_err": lam_err,
    }


def probe_hermitian_ctc_interference(
    model: HopfV5SpinorNet,
    val_ds: Any,
    device: torch.device,
    max_boards: int = 512,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Hook every `HermitianCTCAttention` layer inside a trained `HopfV5SpinorNet` to measure
    exact complex attention weights W_ij = W_re + i W_im, active destructive interference
    fraction (Re(W_ij) < 0), quadrature energy, and 36-bin phase spectrum in [-180, +180] deg.
    """
    n_bins = 36
    hist_edges = np.linspace(-math.pi, math.pi, n_bins + 1)
    hist_unweighted = np.zeros(n_bins, dtype=np.float64)
    hist_weighted = np.zeros(n_bins, dtype=np.float64)

    per_layer_stats: list[dict[str, Any]] = []
    layer_accum: dict[int, dict[str, float]] = {}
    handles = []

    for blk_idx, blk in enumerate(model.blocks):
        attn = getattr(blk, "attn", None)
        if not isinstance(attn, HermitianCTCAttention):
            continue
        layer_accum[blk_idx] = {
            "count": 0.0,
            "neg_re_count": 0.0,
            "pos_re_count": 0.0,
            "mag_sum": 0.0,
            "neg_re_mag_sum": 0.0,
            "abs_im_sum": 0.0,
            "re_sq_sum": 0.0,
            "im_sq_sum": 0.0,
        }

        def _make_hook(layer_id: int, mod_ref: HermitianCTCAttention):
            def _hook(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], _out: Any) -> None:
                z = args[0]
                geom = args[1]
                ring_norm = args[2]
                delta_omega = args[3] if len(args) > 3 else kwargs.get("delta_omega", None)
                delta_gamma = args[4] if len(args) > 4 else kwargs.get("delta_gamma", None)

                with torch.no_grad():
                    B, N, _ = z.shape
                    H, d_h = mod_ref.H, mod_ref.d_h
                    w_qkv = torch.cat(
                        [
                            torch.cat([mod_ref.qkv_re, -mod_ref.qkv_im], dim=1),
                            torch.cat([mod_ref.qkv_im, mod_ref.qkv_re], dim=1),
                        ],
                        dim=0,
                    )
                    qkv = F.linear(z.float(), w_qkv.float())
                    qkv_r, qkv_i = qkv.chunk(2, dim=-1)
                    qr, kr, _ = qkv_r.chunk(3, dim=-1)
                    qi, ki, _ = qkv_i.chunk(3, dim=-1)

                    qr = qr.view(B, N, H, d_h).transpose(1, 2)
                    qi = qi.view(B, N, H, d_h).transpose(1, 2)
                    kr = kr.view(B, N, H, d_h).transpose(1, 2)
                    ki = ki.view(B, N, H, d_h).transpose(1, 2)

                    if delta_omega is not None:
                        ang = delta_omega.float().view(B, H, 1, 1) * ring_norm.float()
                        c_om = torch.cos(ang) * mod_ref.scale
                        s_om = torch.sin(ang) * mod_ref.scale
                        qr, qi = qr * c_om - qi * s_om, qr * s_om + qi * c_om
                    else:
                        qr = qr * mod_ref.scale
                        qi = qi * mod_ref.scale

                    sr = torch.matmul(torch.cat([qr, qi], dim=-1), torch.cat([kr, ki], dim=-1).transpose(-2, -1))
                    si = torch.matmul(torch.cat([qr, -qi], dim=-1), torch.cat([ki, kr], dim=-1).transpose(-2, -1))

                    r_mat = geom[0].float().view(1, 1, N, N)
                    geo_b = torch.einsum("hk,kij->hij", mod_ref.geo_bias_w.float(), geom.float()).unsqueeze(0)
                    gamma_0 = F.softplus(mod_ref.gamma_raw.float()).view(1, H, 1, 1)
                    bias_b = geo_b - gamma_0 * r_mat
                    phi = torch.einsum("hk,kij->hij", mod_ref.geo_phase_w.float(), geom[:4].float()).unsqueeze(0)
                    cos_p, sin_p = torch.cos(phi), torch.sin(phi)
                    d_gamma = (
                        (0.5 * torch.tanh(delta_gamma.float())).view(B, H, 1, 1)
                        if delta_gamma is not None
                        else torch.zeros((1, 1, 1, 1), device=z.device, dtype=torch.float32)
                    )

                    if mod_ref.attn_mode == "hermitian_ctc":
                        assert mod_ref.ctc_lambda_raw is not None and mod_ref.ctc_eta_logit is not None
                        lam = F.softplus(mod_ref.ctc_lambda_raw.float()).unsqueeze(0)
                        eta = torch.sigmoid(mod_ref.ctc_eta_logit.float()).unsqueeze(0)
                        wr, wi = _fused_hermitian_ctc_weights(sr, si, cos_p, sin_p, bias_b, r_mat, d_gamma, lam, eta)
                    else:
                        ar = sr * cos_p - si * sin_p
                        m = F.softmax(ar - d_gamma * r_mat + bias_b, dim=-1)
                        wr = m * cos_p if mod_ref.attn_mode == "hybrid_phase" else m
                        wi = m * sin_p if mod_ref.attn_mode == "hybrid_phase" else torch.zeros_like(m)

                    wr_np = wr.cpu().numpy().reshape(-1)
                    wi_np = wi.cpu().numpy().reshape(-1)
                    mag_np = np.sqrt(wr_np * wr_np + wi_np * wi_np)
                    ang_np = np.arctan2(wi_np, wr_np)

                    acc = layer_accum[layer_id]
                    acc["count"] += float(wr_np.size)
                    neg_m = wr_np < 0.0
                    acc["neg_re_count"] += float(neg_m.sum())
                    acc["pos_re_count"] += float((wr_np > 0.0).sum())
                    acc["mag_sum"] += float(mag_np.sum())
                    acc["neg_re_mag_sum"] += float(mag_np[neg_m].sum())
                    acc["abs_im_sum"] += float(np.abs(wi_np).sum())
                    acc["re_sq_sum"] += float(np.sum(wr_np * wr_np))
                    acc["im_sq_sum"] += float(np.sum(wi_np * wi_np))

                    h_u, _ = np.histogram(ang_np, bins=hist_edges)
                    h_w, _ = np.histogram(ang_np, bins=hist_edges, weights=mag_np)
                    hist_unweighted[:] += h_u
                    hist_weighted[:] += h_w

            return _hook

        handles.append(attn.register_forward_hook(_make_hook(blk_idx, attn), with_kwargs=True))

    sub_n = min(len(val_ds), int(max_boards))
    sub_ds = val_ds.subset(np.arange(sub_n)) if hasattr(val_ds, "subset") else val_ds
    loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False, collate_fn=OthelloBatchCollator(augment_d4=False))

    try:
        with torch.inference_mode():
            for batch in loader:
                model(batch["spatial"].to(device), batch["global"].to(device))
    finally:
        for h in handles:
            h.remove()

    tot = {k: 0.0 for k in ("count", "neg_re_count", "pos_re_count", "mag_sum", "neg_re_mag_sum", "abs_im_sum", "re_sq_sum", "im_sq_sum")}
    for blk_idx, acc in sorted(layer_accum.items()):
        for k in tot:
            tot[k] += acc[k]
        attn = model.blocks[blk_idx].attn
        eta_vals = (
            torch.sigmoid(attn.ctc_eta_logit.detach().float()).view(-1).cpu().tolist()
            if attn.ctc_eta_logit is not None
            else []
        )
        lam_vals = (
            F.softplus(attn.ctc_lambda_raw.detach().float()).view(-1).cpu().tolist()
            if attn.ctc_lambda_raw is not None
            else []
        )
        cnt = max(1.0, acc["count"])
        per_layer_stats.append(
            {
                "block": blk_idx,
                "destructive_pair_frac": round(acc["neg_re_count"] / cnt, 5),
                "destructive_mag_frac": round(acc["neg_re_mag_sum"] / max(1e-12, acc["mag_sum"]), 5),
                "mean_abs_im": round(acc["abs_im_sum"] / cnt, 6),
                "quadrature_energy_frac": round(acc["im_sq_sum"] / max(1e-12, acc["re_sq_sum"] + acc["im_sq_sum"]), 5),
                "eta_per_head": [round(x, 4) for x in eta_vals],
                "lambda_per_head": [round(x, 4) for x in lam_vals],
            }
        )

    tot_cnt = max(1.0, tot["count"])
    centers_deg = [round(math.degrees(0.5 * (hist_edges[i] + hist_edges[i + 1])), 1) for i in range(n_bins)]
    h_u_norm = (hist_unweighted / max(1.0, hist_unweighted.sum())).tolist()
    h_w_norm = (hist_weighted / max(1e-12, hist_weighted.sum())).tolist()

    return {
        "num_boards_probed": sub_n,
        "attn_mode": model.cfg.attn_mode,
        "destructive_pair_frac": round(tot["neg_re_count"] / tot_cnt, 5),
        "constructive_pair_frac": round(tot["pos_re_count"] / tot_cnt, 5),
        "destructive_mag_frac": round(tot["neg_re_mag_sum"] / max(1e-12, tot["mag_sum"]), 5),
        "mean_abs_im": round(tot["abs_im_sum"] / tot_cnt, 6),
        "quadrature_energy_frac": round(tot["im_sq_sum"] / max(1e-12, tot["re_sq_sum"] + tot["im_sq_sum"]), 5),
        "per_layer": per_layer_stats,
        "phase_hist_centers_deg": centers_deg,
        "phase_hist_unweighted": [round(x, 6) for x in h_u_norm],
        "phase_hist_weighted": [round(x, 6) for x in h_w_norm],
    }


# ---------------------------------------------------------------------------
# Figure 1: Wilson Vortex & Berg-Luscher Skyrmion Tactical Localization
# ---------------------------------------------------------------------------

def _draw_othello_board_panel(
    svg: SVGCanvas,
    ox: float,
    oy: float,
    board_px: float,
    P: int,
    O: int,
    best_move: int,
    wilson_7x7: np.ndarray,
    skyrm_7x7: np.ndarray,
    panel_tag: str,
    title: str,
    subtitle: str,
) -> None:
    cell = board_px / 8.0
    svg.text(ox - 12, oy - 24, panel_tag, size=14, weight="bold", fill=INK_DARK)
    svg.text(ox + 6, oy - 24, title, size=11.5, weight="bold", fill=INK_DARK)
    svg.text(ox + 6, oy - 9, subtitle, size=9.2, fill=INK_MID)

    # Outer board frame
    svg.rect(ox - 2, oy - 2, board_px + 4, board_px + 4, fill="#243B35", stroke=INK_DARK, stroke_width=1.4, rx=4)

    # 8x8 felt cells
    for r in range(8):
        for c in range(8):
            cx = ox + c * cell
            cy = oy + r * cell
            felt = "#DCE9E2" if ((r + c) % 2 == 0) else "#D0E1D8"
            svg.rect(cx, cy, cell, cell, fill=felt, stroke="#9BB5A8", stroke_width=0.6)

    # 7x7 Wilson vortex action heat overlay centered on exact 2x2 plaquettes
    w_max = max(1e-6, float(wilson_7x7.max()))
    w_min = float(wilson_7x7.min())
    w_span = max(1e-6, w_max - w_min)
    for r in range(7):
        for c in range(7):
            norm_w = (float(wilson_7x7[r, c]) - w_min) / w_span
            px = ox + (c + 0.5) * cell
            py = oy + (r + 0.5) * cell
            svg.rect(
                px, py, cell, cell,
                fill=_plasma_hex(norm_w),
                stroke="none",
                opacity=0.18 + 0.58 * norm_w,
                rx=3.0,
            )

    # Berg-Luscher Skyrmion density markers on top-20% plaquettes
    s_thresh = float(np.percentile(skyrm_7x7, 80.0))
    s_max = max(1e-6, float(skyrm_7x7.max()))
    for r in range(7):
        for c in range(7):
            val = float(skyrm_7x7[r, c])
            if val >= s_thresh and val > 1e-5:
                vx = ox + (c + 1.0) * cell
                vy = oy + (r + 1.0) * cell
                rad = 3.5 + 5.5 * (val / s_max)
                svg.diamond(vx, vy, rad, fill="none", stroke=OI_BLUE, stroke_width=1.7, opacity=0.92)

    # Stones: P = side-to-move (Black solid), O = opponent (White solid with dark rim)
    stone_r = cell * 0.36
    for sq in range(64):
        r, c = sq // 8, sq % 8
        cx = ox + (c + 0.5) * cell
        cy = oy + (r + 0.5) * cell
        bit = 1 << sq
        if P & bit:
            svg.circle(cx, cy, stone_r, fill="#161B22", stroke="#F0F4F8", stroke_width=1.0)
        elif O & bit:
            svg.circle(cx, cy, stone_r, fill="#FFFFFF", stroke="#1F2933", stroke_width=1.3)

    # Highlight ground-truth best move with gold ring + dot
    if 0 <= best_move < 64:
        br, bc = best_move // 8, best_move % 8
        bx = ox + (bc + 0.5) * cell
        by = oy + (br + 0.5) * cell
        svg.circle(bx, by, cell * 0.24, fill="none", stroke="#F59E0B", stroke_width=2.5)
        svg.circle(bx, by, 3.0, fill="#F59E0B", stroke=INK_DARK, stroke_width=0.7)

    # Rank/file coordinate ticks
    for c, ch in enumerate("abcdefgh"):
        svg.text(ox + (c + 0.5) * cell, oy + board_px + 13, ch, size=9.0, fill=INK_MID, anchor="middle")
    for r in range(8):
        svg.text(ox - 8, oy + (r + 0.5) * cell + 3.2, str(r + 1), size=9.0, fill=INK_MID, anchor="end")


def render_fig1_wilson_soliton(
    out_svg: Path,
    probe_v3: Optional[dict[str, Any]],
    probe_v5: Optional[dict[str, Any]],
    val_ds: Any,
) -> dict[str, Any]:
    svg = SVGCanvas(1220, 520)
    svg.text(
        26, 28,
        "Figure 1 | SU(2) Wilson Vortex Action & Berg-Luscher Skyrmion Localization on Tactical Othello Positions",
        size=14.5, weight="bold", fill=INK_DARK,
    )

    primary = probe_v3 if (probe_v3 and probe_v3["has_plaquette"]) else probe_v5
    selected_examples: list[dict[str, Any]] = []

    if primary is not None and len(val_ds) >= 2:
        hard = primary["hardness"]
        lerr = primary["lam_err"]
        # Pick 1st board: highest tactical search surprise (hardness) with midgame empties 14..42
        occ = val_ds.P | val_ds.O
        empties_all = np.array([64 - int(x).bit_count() for x in occ], dtype=np.int32)
        mid_mask = (empties_all >= 14) & (empties_all <= 42)
        cand_idx = np.flatnonzero(mid_mask) if mid_mask.any() else np.arange(len(val_ds))

        idx1 = int(cand_idx[int(np.argmax(hard[cand_idx]))])
        # Pick 2nd board: highest laminar error from a different game/board
        score2 = lerr.copy()
        score2[idx1] = -1.0
        idx2 = int(cand_idx[int(np.argmax(score2[cand_idx]))])

        for p_i, (tag, b_idx, role) in enumerate([("a", idx1, "Max Tactical Search Surprise"), ("b", idx2, "Max Laminar Error Fork")]):
            P = int(val_ds.P[b_idx])
            O = int(val_ds.O[b_idx])
            bm = int(val_ds.best_move[b_idx])
            emp = int(empties_all[b_idx])
            w_map = primary["wilson_maps"][b_idx]
            s_map = primary["skyrm_maps"][b_idx]
            ox = 38 + p_i * 365
            oy = 90
            sub = (
                f"{emp}e | surprise={hard[b_idx]:.1f}d | y={primary['y_true'][b_idx]:+.1f} "
                f"v_lam={primary['v_lam'][b_idx]:+.1f} v_fin={primary['v_fin'][b_idx]:+.1f} | g_Z2={primary['gate_z2'][b_idx]:.2f}"
            )
            _draw_othello_board_panel(
                svg, ox, oy, 304, P, O, bm, w_map, s_map,
                panel_tag=tag, title=role, subtitle=sub,
            )
            selected_examples.append(
                {
                    "panel": tag,
                    "role": role,
                    "val_index": b_idx,
                    "empties": emp,
                    "hardness": round(float(hard[b_idx]), 3),
                    "y_true": round(float(primary["y_true"][b_idx]), 3),
                    "v_lam": round(float(primary["v_lam"][b_idx]), 3),
                    "v_fin": round(float(primary["v_fin"][b_idx]), 3),
                    "gate_z2": round(float(primary["gate_z2"][b_idx]), 4),
                    "wilson_max": round(float(w_map.max()), 5),
                    "skyrmion_max": round(float(s_map.max()), 5),
                }
            )

        # Compact legend & colorbar below boards a & b
        ly = 438
        svg.text(38, ly, "Legend:", size=9.5, weight="bold", fill=INK_DARK)
        svg.circle(96, ly - 3, 5.5, fill="#161B22", stroke="#9BB5A8", stroke_width=0.8)
        svg.text(106, ly, "Side-to-move (P)", size=9.0, fill=INK_MID)
        svg.circle(206, ly - 3, 5.5, fill="#FFFFFF", stroke=INK_DARK, stroke_width=1.1)
        svg.text(216, ly, "Opponent (O)", size=9.0, fill=INK_MID)
        svg.circle(296, ly - 3, 5.5, fill="none", stroke="#F59E0B", stroke_width=2.0)
        svg.text(306, ly, "Best Move", size=9.0, fill=INK_MID)
        svg.diamond(376, ly - 3, 5.5, fill="none", stroke=OI_BLUE, stroke_width=1.5)
        svg.text(387, ly, "Top-20% Skyrmion |q|", size=9.0, fill=INK_MID)

        # Wilson vortex colorbar
        svg.text(38, ly + 28, "Wilson Vortex Action 1 - Re(W_sq):", size=9.2, weight="bold", fill=INK_DARK)
        for k in range(40):
            svg.rect(225 + k * 5.0, ly + 17, 5.2, 12, fill=_plasma_hex(k / 39.0), stroke="none")
        svg.rect(225, ly + 17, 200, 12, fill="none", stroke=INK_MID, stroke_width=0.7)
        svg.text(225, ly + 41, "Low (Flat)", size=8.5, fill=INK_MID)
        svg.text(425, ly + 41, "High (Vortex Peak)", size=8.5, fill=INK_MID, anchor="end")

    # Panel c: Quantitative Pearson r & Spearman rho Correlation Bar Chart
    px, py, pw, ph = 775, 90, 415, 345
    svg.text(px - 10, py - 24, "c", size=14, weight="bold", fill=INK_DARK)
    svg.text(px + 8, py - 24, "Gauge Curvature vs. Tactical Surprise (Held-Out Val)", size=11.5, weight="bold", fill=INK_DARK)
    svg.rect(px, py, pw, ph, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    corr_rows: list[tuple[str, float, float, str]] = []
    if probe_v3 is not None:
        c3 = probe_v3["correlations"]
        corr_rows.extend([
            ("V3 Wilson Mean vs Surprise", c3["wilson_mean_vs_hardness"]["pearson_r"], c3["wilson_mean_vs_hardness"]["spearman_rho"], OI_VERMILLION),
            ("V3 Wilson Mean vs LamErr", c3["wilson_mean_vs_lam_err"]["pearson_r"], c3["wilson_mean_vs_lam_err"]["spearman_rho"], OI_VERMILLION),
            ("V3 Skyrmion |q| vs Surprise", c3["skyrmion_mean_vs_hardness"]["pearson_r"], c3["skyrmion_mean_vs_hardness"]["spearman_rho"], OI_BLUE),
            ("V3 Z2 Gate vs LamErr", c3["z2_gate_vs_lam_err"]["pearson_r"], c3["z2_gate_vs_lam_err"]["spearman_rho"], OI_GREEN),
        ])
    if probe_v5 is not None:
        c5 = probe_v5["correlations"]
        corr_rows.extend([
            ("V5 Wilson Mean vs Surprise", c5["wilson_mean_vs_hardness"]["pearson_r"], c5["wilson_mean_vs_hardness"]["spearman_rho"], OI_ORANGE),
            ("V5 Skyrmion |q| vs Surprise", c5["skyrmion_mean_vs_hardness"]["pearson_r"], c5["skyrmion_mean_vs_hardness"]["spearman_rho"], OI_PURPLE),
            ("V5 Z2 Delta vs LamErr", c5["z2_delta_vs_lam_err"]["pearson_r"], c5["z2_delta_vs_lam_err"]["spearman_rho"], OI_GREEN),
        ])

    if corr_rows:
        max_abs = max(0.25, max(max(abs(r), abs(s)) for _, r, s, _ in corr_rows) * 1.18)
        x_left = px + 165
        x_right = px + pw - 22
        zero_x = x_left + (x_right - x_left) * (0.20 if min(min(r, s) for _, r, s, _ in corr_rows) < 0 else 0.05)
        span_pos = x_right - zero_x
        span_neg = zero_x - x_left

        # Zero axis line
        svg.line(zero_x, py + 24, zero_x, py + ph - 34, stroke=INK_MID, stroke_width=1.0, dash="3,2")
        row_h = (ph - 68) / max(1, len(corr_rows))
        for i, (lbl, pr, sr, col) in enumerate(corr_rows):
            ry = py + 30 + i * row_h
            svg.text(x_left - 8, ry + row_h * 0.48, lbl, size=8.8, fill=INK_DARK, anchor="end")
            bar_h = min(10.0, row_h * 0.30)
            for b_i, (val, op) in enumerate([(pr, 0.92), (sr, 0.45)]):
                by = ry + b_i * (bar_h + 2.0)
                if val >= 0:
                    bw = (val / max_abs) * span_pos
                    svg.rect(zero_x, by, max(1.0, bw), bar_h, fill=col, opacity=op, rx=1.5)
                    svg.text(zero_x + bw + 4, by + bar_h - 1.5, f"{val:+.2f}", size=8.0, fill=INK_DARK)
                else:
                    bw = (abs(val) / max_abs) * span_neg
                    svg.rect(zero_x - bw, by, max(1.0, bw), bar_h, fill=col, opacity=op, rx=1.5)
                    svg.text(zero_x - bw - 4, by + bar_h - 1.5, f"{val:+.2f}", size=8.0, fill=INK_DARK, anchor="end")

        svg.text(px + 14, py + ph - 12, "Solid bar = Pearson r | Translucent bar = Spearman rho", size=8.6, fill=INK_MID)
    else:
        svg.text(px + pw / 2, py + ph / 2, "Provide trained HopfV3/V5 checkpoint to populate correlations", size=10, fill=INK_MID, anchor="middle")

    svg.save(out_svg)
    return {
        "svg": str(out_svg),
        "examples": selected_examples,
        "hopf_v3_correlations": probe_v3["correlations"] if probe_v3 else None,
        "hopf_v5_correlations": probe_v5["correlations"] if probe_v5 else None,
    }


# ---------------------------------------------------------------------------
# Figure 2: Complex CTC Active Destructive Interference & 6-Way Pareto Plot
# ---------------------------------------------------------------------------

def _collect_pareto_points(
    nmi_json: Optional[Path],
    run002_json: Optional[Path],
    run003_json: Optional[Path],
) -> list[dict[str, Any]]:
    """Load verified 6-way iso-FLOP Pareto points (preferring 3-seed NMI report if available)."""
    pts: list[dict[str, Any]] = []
    if nmi_json and nmi_json.exists():
        d = json.loads(nmi_json.read_text(encoding="utf-8"))
        summary = d.get("study_a_leaderboard", {}).get("summary", {})
        color_map = {
            "hopf_v5_pruned": (OI_GREEN, "HopfV5-Pruned (O1E)"),
            "hopf_v5_default": (OI_BLUE, "HopfV5-Default"),
            "hopf_v5_sota": (OI_VERMILLION, "HopfV5-SOTA"),
            "vanilla_rope_transformer": (OI_ORANGE, "VanillaRoPETrans."),
            "hopf_v3": ("#2B8A3E", "HopfOthelloNet v3"),
            "iso_flop_resnet": (OI_SKY, "IsoFlopResNet"),
            "d4_equiv_resnet": (OI_PURPLE, "D4EquivResNet"),
        }
        for k, (col, label) in color_map.items():
            row = summary.get(k)
            if not row:
                continue
            if isinstance(row.get("val_mae"), dict):
                v_mae = float(row["val_mae"]["mean"])
                v_mae_std = float(row["val_mae"]["std"])
                v_pol = float(row["policy_top1_acc"]["mean"]) * 100.0
                v_pol_std = float(row["policy_top1_acc"]["std"]) * 100.0
                v_wdl = float(row["wdl_acc"]["mean"]) * 100.0
                v_bps = float(row["bps_512"]["mean"])
            else:
                v_mae = float(row["mae_mean"])
                v_mae_std = float(row.get("mae_std", 0.0))
                v_pol = float(row["pol1_mean"]) * 100.0
                v_pol_std = float(row.get("pol1_std", 0.0)) * 100.0
                v_wdl = float(row["wdl_mean"]) * 100.0
                v_bps = float(row.get("bps512_mean", 0.0))
            pts.append(
                {
                    "key": k,
                    "label": label,
                    "color": col,
                    "macs_m": row["total_macs"] / 1e6,
                    "val_mae": v_mae,
                    "val_mae_std": v_mae_std,
                    "policy_pct": v_pol,
                    "policy_std": v_pol_std,
                    "wdl_pct": v_wdl,
                    "bps_512": v_bps,
                    "source": "nmi_3seed",
                }
            )
        if pts:
            return pts

    # Fallback: merge verified Run 002 (5-way) + Run 003 (HopfV5 showdown)
    if run002_json and run002_json.exists():
        r2 = json.loads(run002_json.read_text(encoding="utf-8"))
        map2 = [
            ("transformer", "VanillaRoPETrans.", OI_ORANGE),
            ("hopf", "HopfOthelloNet v3", OI_GREEN),
            ("hopf_v4_spinor_loop", "HopfV4-SpinorLoop", "#888888"),
            ("resnet", "IsoFlopResNet", OI_SKY),
            ("d4_resnet", "D4EquivResNet", OI_PURPLE),
        ]
        for k, lbl, col in map2:
            if k in r2:
                m = r2[k]["best_metrics"]
                p = r2[k]["profile"]
                tp = r2[k].get("throughput", {}).get("512", {}).get("boards_per_sec", 0.0)
                pts.append(
                    {
                        "key": k,
                        "label": lbl,
                        "color": col,
                        "macs_m": p["total_macs"] / 1e6,
                        "val_mae": m["mae_final"],
                        "val_mae_std": 0.0,
                        "policy_pct": m["policy_top1_acc"] * 100.0,
                        "policy_std": 0.0,
                        "wdl_pct": m["wdl_acc"] * 100.0,
                        "bps_512": tp,
                        "source": "run002",
                    }
                )
    if run003_json and run003_json.exists():
        r3 = json.loads(run003_json.read_text(encoding="utf-8")).get("models", {})
        for k, lbl, col in [
            ("hopf_v5_default", "HopfV5-Default", OI_BLUE),
            ("hopf_v5_evoray", "HopfV5-EvoRay", OI_VERMILLION),
        ]:
            if k in r3:
                m = r3[k]["metrics"]
                p = r3[k]["profile"]
                pts.append(
                    {
                        "key": k,
                        "label": lbl,
                        "color": col,
                        "macs_m": p["total_macs"] / 1e6,
                        "val_mae": m["mae_final"],
                        "val_mae_std": 0.0,
                        "policy_pct": m["policy_top1_acc"] * 100.0,
                        "policy_std": 0.0,
                        "wdl_pct": m["wdl_acc"] * 100.0,
                        "bps_512": 0.0,
                        "source": "run003",
                    }
                )
    return pts


def render_fig2_ctc_and_pareto(
    out_svg: Path,
    ctc_stats: Optional[dict[str, Any]],
    pareto_pts: list[dict[str, Any]],
) -> dict[str, Any]:
    svg = SVGCanvas(1240, 520)
    svg.text(
        26, 28,
        "Figure 2 | Active Complex Phase Cancellation in Hermitian CTC Attention & 6-Way Iso-FLOP Pareto Frontier",
        size=14.5, weight="bold", fill=INK_DARK,
    )

    # Panel a: Phase angle histogram in [-180, +180] deg
    ax, ay, aw, ah = 68, 86, 535, 360
    svg.text(ax - 32, ay - 22, "a", size=14, weight="bold", fill=INK_DARK)
    svg.text(ax - 12, ay - 22, "Hermitian CTC Attention Weight Phase Spectrum arg(W_ij)", size=11.5, weight="bold", fill=INK_DARK)
    svg.rect(ax, ay, aw, ah, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    # Shade destructive cancellation half-planes (|theta| > 90 deg -> Re(W_ij) < 0)
    q_w = aw * 0.25
    svg.rect(ax, ay, q_w, ah, fill=OI_VERMILLION, opacity=0.07)
    svg.rect(ax + 3 * q_w, ay, q_w, ah, fill=OI_VERMILLION, opacity=0.07)
    svg.text(ax + q_w * 0.5, ay + 16, "Destructive", size=8.8, weight="bold", fill=OI_VERMILLION, anchor="middle")
    svg.text(ax + q_w * 0.5, ay + 27, "Re(W_ij) < 0", size=8.2, fill=OI_VERMILLION, anchor="middle")
    svg.text(ax + 3.5 * q_w, ay + 16, "Destructive", size=8.8, weight="bold", fill=OI_VERMILLION, anchor="middle")
    svg.text(ax + 3.5 * q_w, ay + 27, "Re(W_ij) < 0", size=8.2, fill=OI_VERMILLION, anchor="middle")
    svg.text(ax + 2.0 * q_w, ay + 16, "Constructive Interference  Re(W_ij) > 0", size=8.8, weight="bold", fill=OI_GREEN, anchor="middle")

    # Vertical dashed line at 0 deg (Real Softmax Dirac delta!)
    x0 = ax + aw * 0.5
    svg.line(x0, ay + 34, x0, ay + ah, stroke=OI_ORANGE, stroke_width=1.8, dash="4,3")
    svg.text(x0 + 5, ay + 44, "Real Softmax (100% pinned at 0 deg)", size=8.4, weight="bold", fill=OI_ORANGE)

    if ctc_stats is not None:
        centers = ctc_stats["phase_hist_centers_deg"]
        probs = ctc_stats["phase_hist_weighted"]
        y_max = max(0.08, max(probs) * 1.25)
        bar_w = aw / len(centers)
        for deg, pr in zip(centers, probs):
            bx = ax + ((deg + 180.0) / 360.0) * aw - 0.45 * bar_w
            bh = (pr / y_max) * (ah - 58)
            col = OI_VERMILLION if abs(deg) > 90.0 else OI_GREEN
            svg.rect(bx, ay + ah - bh, bar_w * 0.90, max(1.0, bh), fill=col, stroke=BG_WHITE, stroke_width=0.4, opacity=0.88)

        # Y ticks
        for k in range(5):
            yv = y_max * k / 4.0
            yy = ay + ah - (yv / y_max) * (ah - 58)
            svg.line(ax, yy, ax + aw, yy, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(ax - 7, yy + 3, f"{yv*100:.0f}%", size=8.5, fill=INK_MID, anchor="end")

        # Callout summary card
        cx, cy = ax + 14, ay + 58
        svg.rect(cx, cy, 212, 74, fill=BG_WHITE, stroke=GRID_LIGHT, stroke_width=1.0, rx=4, opacity=0.95)
        svg.text(cx + 8, cy + 16, f"Destructive (Re<0): {ctc_stats['destructive_pair_frac']*100:.1f}% pairs", size=9.0, weight="bold", fill=OI_VERMILLION)
        svg.text(cx + 8, cy + 31, f"Destructive |W| mass: {ctc_stats['destructive_mag_frac']*100:.1f}%", size=8.8, fill=INK_DARK)
        svg.text(cx + 8, cy + 46, f"Quadrature energy Im^2/|W|^2: {ctc_stats['quadrature_energy_frac']*100:.1f}%", size=8.8, fill=OI_BLUE)
        svg.text(cx + 8, cy + 61, f"Mean |Im(W_ij)|: {ctc_stats['mean_abs_im']:.4f} (Softmax=0)", size=8.5, fill=INK_MID)
    else:
        svg.text(ax + aw / 2, ay + ah / 2, "Provide trained HopfV5 checkpoint to probe CTC phase spectrum", size=10, fill=INK_MID, anchor="middle")

    # X ticks for [-180, -90, 0, +90, +180]
    for deg in (-180, -90, 0, 90, 180):
        tx = ax + ((deg + 180.0) / 360.0) * aw
        svg.line(tx, ay + ah, tx, ay + ah + 5, stroke=INK_DARK, stroke_width=1.0)
        svg.text(tx, ay + ah + 17, f"{deg:+d} deg", size=8.8, fill=INK_DARK, anchor="middle")
    svg.text(ax + aw / 2, ay + ah + 36, "Complex Attention Weight Phase Angle arg(W_ij)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(ax - 44, ay + ah / 2, "Magnitude-Weighted Density (%)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # Panel b: 6-Way Iso-FLOP Pareto Frontier (Val MAE vs Policy@1)
    bx, by, bw, bh = 685, 86, 520, 360
    svg.text(bx - 30, by - 22, "b", size=14, weight="bold", fill=INK_DARK)
    svg.text(bx - 10, by - 22, "6-Way Iso-FLOP Pareto Frontier (~9.2-11.2M Exact MACs)", size=11.5, weight="bold", fill=INK_DARK)
    svg.rect(bx, by, bw, bh, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    if pareto_pts:
        maes = [p["val_mae"] for p in pareto_pts]
        pols = [p["policy_pct"] for p in pareto_pts]
        x_lo, x_hi = min(maes) - 0.14, max(maes) + 0.14
        y_lo, y_hi = min(pols) - 1.2, max(pols) + 1.2

        def _px(mae: float) -> float:
            # Invert x-axis? Standard: lower MAE on LEFT -> upper-left is Pareto-optimal!
            return bx + 18 + ((mae - x_lo) / max(1e-6, x_hi - x_lo)) * (bw - 36)

        def _py(pol: float) -> float:
            return by + bh - 18 - ((pol - y_lo) / max(1e-6, y_hi - y_lo)) * (bh - 36)

        # Gridlines
        for k in range(5):
            xv = x_lo + (x_hi - x_lo) * k / 4.0
            xx = _px(xv)
            svg.line(xx, by, xx, by + bh, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(xx, by + bh + 16, f"{xv:.2f}", size=8.6, fill=INK_MID, anchor="middle")

            yv = y_lo + (y_hi - y_lo) * k / 4.0
            yy = _py(yv)
            svg.line(bx, yy, bx + bw, yy, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(bx - 7, yy + 3, f"{yv:.1f}%", size=8.6, fill=INK_MID, anchor="end")

        # Highlight upper-left Pareto optimal corner
        svg.text(bx + 12, by + 16, "PARETO OPTIMAL (Lower MAE, Higher Policy@1)", size=8.6, weight="bold", fill=OI_GREEN)

        # Compute & draw 2D non-dominated Pareto curve (min val_mae, max policy_pct)
        front = []
        for p in sorted(pareto_pts, key=lambda item: item["val_mae"]):
            if not front or p["policy_pct"] > front[-1]["policy_pct"]:
                front.append(p)
        if len(front) >= 2:
            svg.polyline([(_px(p["val_mae"]), _py(p["policy_pct"])) for p in front], stroke=OI_GREEN, stroke_width=2.0, dash="5,3")

        # Draw each model with optional 3-seed error bars & clean non-overlapping label
        for idx, p in enumerate(pareto_pts):
            cx, cy = _px(p["val_mae"]), _py(p["policy_pct"])
            if p["val_mae_std"] > 0:
                x1, x2 = _px(p["val_mae"] - p["val_mae_std"]), _px(p["val_mae"] + p["val_mae_std"])
                svg.line(x1, cy, x2, cy, stroke=p["color"], stroke_width=1.4)
            if p["policy_std"] > 0:
                y1, y2 = _py(p["policy_pct"] - p["policy_std"]), _py(p["policy_pct"] + p["policy_std"])
                svg.line(cx, y1, cx, y2, stroke=p["color"], stroke_width=1.4)
            r_rad = 6.5 if "hopf_v5" in p["key"] else 5.5
            svg.circle(cx, cy, r_rad, fill=p["color"], stroke=BG_WHITE, stroke_width=1.5)
            dx = 9 if cx < bx + bw * 0.65 else -9
            anch = "start" if dx > 0 else "end"
            dy = -7 if (idx % 2 == 0) else 13
            svg.text(cx + dx, cy + dy, f"{p['label']} ({p['macs_m']:.2f}M)", size=8.6, weight="bold", fill=p["color"], anchor=anch)

    svg.text(bx + bw / 2, by + bh + 36, "Held-Out Validation Disc MAE (discs, lower is better)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(bx - 46, by + bh / 2, "Legal-Move Policy Top-1 Accuracy (%)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    svg.save(out_svg)
    return {
        "svg": str(out_svg),
        "ctc_interference": ctc_stats,
        "pareto_points": pareto_pts,
    }


# ---------------------------------------------------------------------------
# Figure 3: Phase-by-Stage Keldysh-MPC Calibration, Gate O2-B & Self-Play Elo
# ---------------------------------------------------------------------------

def render_fig3_keldysh_mpc_and_selfplay(
    out_svg: Path,
    meta_policy_path: Optional[Path],
    nmi_json: Optional[Path],
    flywheel_json: Optional[Path],
    run003_json: Optional[Path],
) -> dict[str, Any]:
    svg = SVGCanvas(1280, 450)
    svg.text(
        26, 28,
        "Figure 3 | Phase-Conditioned Keldysh-MPC Calibration, Gate O2-B Speed-Elo Frontier & Self-Play Progression",
        size=14.5, weight="bold", fill=INK_DARK,
    )

    out_stats: dict[str, Any] = {"svg": str(out_svg)}

    # --- Panel a: Phase-by-stage sigma_mpc(k, empties) ---
    ax, ay, aw, ah = 62, 82, 360, 295
    svg.text(ax - 30, ay - 20, "a", size=14, weight="bold", fill=INK_DARK)
    svg.text(ax - 12, ay - 20, "Keldysh-MPC Residual sigma(k, empties)", size=11.0, weight="bold", fill=INK_DARK)
    svg.rect(ax, ay, aw, ah, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    if meta_policy_path and meta_policy_path.exists():
        mp = json.loads(meta_policy_path.read_text(encoding="utf-8"))
        buckets = mp["phase_buckets"]
        sigmas = mp["sigma_mpc"]
        out_stats["meta_policy_global_sigma"] = mp.get("global_sigma_mpc")
        y_max = max(3.0, max(max(row) for row in sigmas) * 1.12)
        n_b = len(buckets)
        stage_cols = [OI_VERMILLION, OI_BLUE, OI_GREEN, OI_PURPLE, OI_ORANGE, OI_SKY]

        for k in range(5):
            yv = y_max * k / 4.0
            yy = ay + ah - 14 - (yv / y_max) * (ah - 28)
            svg.line(ax, yy, ax + aw, yy, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(ax - 6, yy + 3, f"{yv:.1f}", size=8.4, fill=INK_MID, anchor="end")

        for b_i, (lo, hi) in enumerate(buckets):
            xx = ax + 24 + (b_i / max(1, n_b - 1)) * (aw - 48)
            svg.text(xx, ay + ah + 15, f"{lo}-{hi}e", size=8.3, fill=INK_MID, anchor="middle")

        for s_idx, row in enumerate(sigmas):
            col = stage_cols[s_idx % len(stage_cols)]
            pts = [
                (
                    ax + 24 + (b_i / max(1, n_b - 1)) * (aw - 48),
                    ay + ah - 14 - (val / y_max) * (ah - 28),
                )
                for b_i, val in enumerate(row)
            ]
            svg.polyline(pts, stroke=col, stroke_width=2.1)
            for x, y in pts:
                svg.circle(x, y, 3.6, fill=col, stroke=BG_WHITE, stroke_width=1.0)
            # Legend
            lx = ax + aw - 82
            ly = ay + 18 + s_idx * 15
            svg.line(lx, ly - 3, lx + 14, ly - 3, stroke=col, stroke_width=2.2)
            svg.text(lx + 18, ly, f"Stage s{s_idx}", size=8.5, fill=INK_DARK)
    else:
        svg.text(ax + aw / 2, ay + ah / 2, "MetaSearchPolicy JSON not found", size=9.5, fill=INK_MID, anchor="middle")

    svg.text(ax + aw / 2, ay + ah + 34, "Game Phase (Empty Squares)", size=9.8, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(ax - 42, ay + ah / 2, "Residual Std sigma (discs)", size=9.8, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # --- Panel b: Gate O2-B MAC Savings vs Elo Delta ---
    bx, by, bw, bh = 490, 82, 355, 295
    svg.text(bx - 28, by - 20, "b", size=14, weight="bold", fill=INK_DARK)
    svg.text(bx - 10, by - 20, "Gate O2-B: Keldysh-MPC MAC Savings vs. Elo", size=11.0, weight="bold", fill=INK_DARK)
    svg.rect(bx, by, bw, bh, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    mpc_points: list[dict[str, Any]] = []
    if nmi_json and nmi_json.exists():
        nd = json.loads(nmi_json.read_text(encoding="utf-8"))
        pts_dict = nd.get("study_c_keldysh_mpc", {}).get("points", {})
        for _, v in sorted(pts_dict.items(), key=lambda kv: float(kv[0])):
            mpc_points.append(v)

    out_stats["gate_o2b_points"] = mpc_points
    if mpc_points:
        xs = [p["mac_savings_fused_pct"] for p in mpc_points]
        ys = [p["elo_diff_vs_unpruned"] for p in mpc_points]
        x_lo, x_hi = 0.0, max(65.0, max(xs) + 8.0)
        y_lo = min(-40.0, min(p["elo_ci95_low"] for p in mpc_points) - 10.0)
        y_hi = max(30.0, max(p["elo_ci95_high"] for p in mpc_points) + 10.0)

        def _mx(v: float) -> float:
            return bx + 16 + ((v - x_lo) / max(1e-6, x_hi - x_lo)) * (bw - 32)

        def _my(v: float) -> float:
            return by + bh - 16 - ((v - y_lo) / max(1e-6, y_hi - y_lo)) * (bh - 32)

        # Gate O2-B pass region: MAC savings >= 35% and Elo >= -5
        gx = _mx(35.0)
        gy = _my(-5.0)
        svg.rect(gx, by + 4, (bx + bw - 4) - gx, max(1.0, gy - (by + 4)), fill=OI_GREEN, opacity=0.10)
        svg.text(bx + bw - 10, by + 18, "Gate O2-B Pass Zone", size=8.3, weight="bold", fill=OI_GREEN, anchor="end")
        svg.line(bx, _my(0.0), bx + bw, _my(0.0), stroke=INK_MID, stroke_width=0.9, dash="3,2")

        for k in range(5):
            xv = x_lo + (x_hi - x_lo) * k / 4.0
            svg.text(_mx(xv), by + bh + 15, f"{xv:.0f}%", size=8.4, fill=INK_MID, anchor="middle")
            yv = y_lo + (y_hi - y_lo) * k / 4.0
            svg.text(bx - 6, _my(yv) + 3, f"{yv:+.0f}", size=8.4, fill=INK_MID, anchor="end")

        pts_xy = [(_mx(p["mac_savings_fused_pct"]), _my(p["elo_diff_vs_unpruned"])) for p in mpc_points]
        svg.polyline(pts_xy, stroke=OI_BLUE, stroke_width=2.2)
        for p, (cx, cy) in zip(mpc_points, pts_xy):
            svg.line(cx, _my(p["elo_ci95_low"]), cx, _my(p["elo_ci95_high"]), stroke=OI_BLUE, stroke_width=1.3, opacity=0.7)
            svg.circle(cx, cy, 4.8, fill=OI_BLUE, stroke=BG_WHITE, stroke_width=1.2)
            svg.text(cx + 6, cy - 6, f"z={p['z_alpha']:.1f}", size=8.5, weight="bold", fill=INK_DARK)
    else:
        svg.text(bx + bw / 2, by + bh / 2 - 6, "Run Study C (run_v5_ablations_and_seeds.py)", size=9.2, fill=INK_MID, anchor="middle")
        svg.text(bx + bw / 2, by + bh / 2 + 10, "to populate live Gate O2-B Elo vs MAC-savings curve", size=8.8, fill=INK_MID, anchor="middle")

    svg.text(bx + bw / 2, by + bh + 34, "Effective Fused MAC Reduction (%)", size=9.8, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(bx - 40, by + bh / 2, "Elo Delta vs. Unpruned 2-Ply", size=9.8, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # --- Panel c: Phase-2 Self-Play Flywheel Elo Curve (or Gen-0 C++512 Gauntlet Baseline) ---
    cx, cy, cw, ch = 905, 82, 345, 295
    svg.text(cx - 28, cy - 20, "c", size=14, weight="bold", fill=INK_DARK)
    svg.rect(cx, cy, cw, ch, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    fly_series: list[dict[str, Any]] = []
    if flywheel_json and flywheel_json.exists():
        fd = json.loads(flywheel_json.read_text(encoding="utf-8"))
        if isinstance(fd.get("generations"), list):
            fly_series = fd["generations"]
        elif isinstance(fd.get("history"), list):
            fly_series = fd["history"]

    if fly_series:
        svg.text(cx - 10, cy - 20, "Phase-2 Self-Play Flywheel Elo Curve", size=11.0, weight="bold", fill=INK_DARK)
        # Extract per-generation Elo keys flexibly (flat or nested MatchResult dicts)
        gens = [int(g.get("generation", i)) for i, g in enumerate(fly_series)]

        def _extract_elo(g_obj: dict[str, Any], flat_key: str, nested_tags: tuple[str, ...]) -> Optional[float]:
            if flat_key in g_obj and g_obj[flat_key] is not None:
                return float(g_obj[flat_key])
            for container_k in ("gauntlet", "gauntlets", "benchmarks", "matches", "eval"):
                sub = g_obj.get(container_k)
                if isinstance(sub, dict):
                    for tag in nested_tags:
                        for sk, sv in sub.items():
                            if tag in str(sk).lower() and isinstance(sv, dict) and "elo_diff_a" in sv:
                                return float(sv["elo_diff_a"])
                elif isinstance(sub, list):
                    for item in sub:
                        if isinstance(item, dict) and "elo_diff_a" in item:
                            opp = str(item.get("player_b", "")).lower()
                            if any(tag in opp for tag in nested_tags):
                                return float(item["elo_diff_a"])
            for tag in nested_tags:
                sv = g_obj.get(tag)
                if isinstance(sv, dict) and "elo_diff_a" in sv:
                    return float(sv["elo_diff_a"])
            return None

        metric_keys = [
            ("elo_vs_d4", ("d4", "vs_d4"), "vs CppPVS-d4", OI_GREEN),
            ("elo_vs_d5", ("d5", "vs_d5"), "vs CppPVS-d5", OI_BLUE),
            ("elo_vs_d6", ("d6", "vs_d6"), "vs CppPVS-d6", OI_VERMILLION),
            ("elo_diff_a", ("gate", "base"), "vs Gate Base", OI_PURPLE),
        ]
        plotted = []
        all_elos = [0.0]
        for mk, ntags, lbl, col in metric_keys:
            vals = []
            for g in fly_series:
                ev = _extract_elo(g, mk, ntags)
                if ev is not None:
                    vals.append(ev)
            if vals:
                plotted.append((mk, lbl, col, vals))
                all_elos.extend(vals)
        y_lo, y_hi = min(all_elos) - 25.0, max(all_elos) + 35.0
        n_g = max(1, len(gens) - 1)
        for idx, g_num in enumerate(gens):
            gx = cx + 26 + (idx / n_g) * (cw - 52)
            svg.text(gx, cy + ch + 15, f"Gen {g_num}", size=8.6, fill=INK_MID, anchor="middle")
        for k in range(5):
            yv = y_lo + (y_hi - y_lo) * k / 4.0
            yy = cy + ch - 16 - ((yv - y_lo) / max(1e-6, y_hi - y_lo)) * (ch - 32)
            svg.line(cx, yy, cx + cw, yy, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(cx - 6, yy + 3, f"{yv:+.0f}", size=8.4, fill=INK_MID, anchor="end")
        for p_i, (_mk, lbl, col, vals) in enumerate(plotted):
            pts = [
                (
                    cx + 26 + (i / max(1, len(vals) - 1)) * (cw - 52),
                    cy + ch - 16 - ((v - y_lo) / max(1e-6, y_hi - y_lo)) * (ch - 32),
                )
                for i, v in enumerate(vals)
            ]
            svg.polyline(pts, stroke=col, stroke_width=2.2)
            for px_i, py_i in pts:
                svg.circle(px_i, py_i, 4.2, fill=col, stroke=BG_WHITE, stroke_width=1.1)
            svg.line(cx + 12, cy + 16 + p_i * 15, cx + 26, cy + 16 + p_i * 15, stroke=col, stroke_width=2.2)
            svg.text(cx + 30, cy + 19 + p_i * 15, lbl, size=8.5, fill=INK_DARK)
        out_stats["flywheel_generations"] = fly_series
    elif run003_json and run003_json.exists():
        # Graceful Gen-0 verified classical gauntlet bars from Run 003
        svg.text(cx - 10, cy - 20, "Gen-0 C++512+EG18 vs Classical PVS (Run 003)", size=11.0, weight="bold", fill=INK_DARK)
        r3_g = json.loads(run003_json.read_text(encoding="utf-8")).get("gauntlets", {}).get("cpp_tree_sota", [])
        pvs_matches = [m for m in r3_g if "CppPVS" in m.get("player_b", "")]
        if pvs_matches:
            y_hi = max(140.0, max(m["elo_diff_a"] for m in pvs_matches) + 40.0)
            y0 = cy + ch - 24
            svg.line(cx, y0, cx + cw, y0, stroke=INK_MID, stroke_width=1.0)
            bw_bar = min(75.0, (cw - 80) / max(1, len(pvs_matches)))
            for i, m in enumerate(pvs_matches):
                bx_i = cx + 45 + i * (bw_bar + 45)
                elo = float(m["elo_diff_a"])
                bh_i = max(4.0, (max(0.0, elo) / y_hi) * (ch - 65))
                col = OI_GREEN if i == 0 else OI_BLUE
                svg.rect(bx_i, y0 - bh_i, bw_bar, bh_i, fill=col, rx=3)
                svg.text(bx_i + bw_bar / 2, y0 - bh_i - 6, f"{elo:+.1f} Elo", size=9.2, weight="bold", fill=col, anchor="middle")
                svg.text(bx_i + bw_bar / 2, y0 + 14, m["player_b"], size=8.6, fill=INK_DARK, anchor="middle")
        out_stats["flywheel_generations"] = None
    else:
        svg.text(cx - 10, cy - 20, "Phase-2 Self-Play Flywheel Elo Curve", size=11.0, weight="bold", fill=INK_DARK)
        svg.text(cx + cw / 2, cy + ch / 2, "Pending flywheel_summary.json", size=9.5, fill=INK_MID, anchor="middle")

    svg.text(cx + cw / 2, cy + ch + 34, "Self-Play Generation / Opponent", size=9.8, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(cx - 40, cy + ch / 2, "Elo Difference (Paired XOT)", size=9.8, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    svg.save(out_svg)
    return out_stats


# ---------------------------------------------------------------------------
# Figure 4: Cross-Domain Go Transfer (19x19 Full-Board Ladders + 9x9 Transfer)
# ---------------------------------------------------------------------------

def render_fig4_go_cross_domain(
    out_svg: Path,
    ladders_json: Optional[Path],
    go9x9_json: Optional[Path],
) -> dict[str, Any]:
    svg = SVGCanvas(1220, 470)
    svg.text(
        26, 28,
        "Figure 4 | Zero-Modification Cross-Domain Transfer to Go: 19x19 Long-Range Ladders & 9x9 Iso-FLOP Benchmark",
        size=14.5, weight="bold", fill=INK_DARK,
    )
    out_stats: dict[str, Any] = {"svg": str(out_svg)}

    # Panel a: 19x19 Go Ladder Accuracy vs Distance (d=5..14)
    ax, ay, aw, ah = 68, 84, 560, 315
    svg.text(ax - 32, ay - 22, "a", size=14, weight="bold", fill=INK_DARK)
    svg.text(ax - 12, ay - 22, "19x19 Go Full-Board Ladder Accuracy vs. Distance (d = 5..14)", size=11.5, weight="bold", fill=INK_DARK)
    svg.rect(ax, ay, aw, ah, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    lad_data = None
    if ladders_json and ladders_json.exists():
        lad_data = json.loads(ladders_json.read_text(encoding="utf-8"))
        models = lad_data.get("models", [])
        out_stats["go_19x19_ladders"] = [
            {
                "name": m["name"],
                "total_macs": m["profile"]["total_macs"],
                "params": m["profile"]["params"],
                "overall_acc": m["best"]["overall_acc"],
                "short_acc_le8": m["best"]["short_acc_le8"],
                "long_acc_ge9": m["best"]["long_acc_ge9"],
            }
            for m in models
        ]
        dists = list(range(5, 15))

        def _gx(d: int) -> float:
            return ax + 26 + ((d - 5) / 9.0) * (aw - 52)

        def _gy(acc_pct: float) -> float:
            return ay + ah - 18 - ((acc_pct - 40.0) / 65.0) * (ah - 34)

        # Horizontal gridlines & 50% random chance line
        for pct in (40, 50, 60, 70, 80, 90, 100):
            yy = _gy(float(pct))
            is_chance = pct == 50
            svg.line(
                ax, yy, ax + aw, yy,
                stroke=INK_MID if is_chance else GRID_LIGHT,
                stroke_width=1.1 if is_chance else 0.6,
                dash="4,3" if is_chance else "",
            )
            svg.text(ax - 7, yy + 3, f"{pct}%", size=8.6, fill=INK_MID, anchor="end")
        svg.text(ax + aw - 8, _gy(50.0) - 5, "Random Chance (50%)", size=8.3, fill=INK_MID, anchor="end")

        for d in dists:
            svg.text(_gx(d), ay + ah + 16, str(d), size=8.8, fill=INK_DARK, anchor="middle")

        style_map = [
            ("HopfGoNet", OI_BLUE, "HopfGoNet 5-Step KS (8.82M MACs)"),
            ("IsoFlopGoResNet", OI_ORANGE, "IsoFlopGoResNet 4b20c (12.58M MACs)"),
            ("D4EquivGoResNet", OI_PURPLE, "D4EquivGoResNet 4b20c (12.58M MACs)"),
        ]
        for s_i, m in enumerate(models):
            col = OI_SKY
            nice = m["name"]
            for prefix, c_hex, nice_lbl in style_map:
                if prefix in m["name"]:
                    col, nice = c_hex, nice_lbl
                    break
            pd = m["best"]["per_distance"]
            pts = [(_gx(d), _gy(float(pd[str(d)]["acc"]) * 100.0)) for d in dists if str(d) in pd]
            svg.polyline(pts, stroke=col, stroke_width=2.5)
            for x, y in pts:
                svg.circle(x, y, 4.2, fill=col, stroke=BG_WHITE, stroke_width=1.1)

            # Clean legend box inside plot (middle-left open area around 68-86%)
            ly = ay + 110 + s_i * 18
            svg.line(ax + 18, ly - 3, ax + 36, ly - 3, stroke=col, stroke_width=2.5)
            svg.circle(ax + 27, ly - 3, 3.5, fill=col, stroke=BG_WHITE, stroke_width=0.9)
            svg.text(ax + 42, ly, f"{nice}: {m['best']['overall_acc']*100:.2f}%", size=8.8, weight="bold", fill=col)

    svg.text(ax + aw / 2, ay + ah + 36, "Ladder Distance d (Stones Along 19x19 Diagonal)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(ax - 44, ay + ah / 2, "Ladder Capture Prediction Accuracy (%)", size=10.0, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # Panel b: 9x9 Go Full-Game Iso-FLOP Transfer (or Short vs Long-Range MAC Efficiency Summary)
    bx, by, bw, bh = 695, 84, 495, 315
    svg.text(bx - 30, by - 22, "b", size=14, weight="bold", fill=INK_DARK)
    svg.rect(bx, by, bw, bh, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    if go9x9_json and go9x9_json.exists():
        g9 = json.loads(go9x9_json.read_text(encoding="utf-8"))
        out_stats["go_9x9_transfer"] = g9
        svg.text(bx - 10, by - 22, "9x9 Go Full-Game Iso-FLOP Transfer", size=11.5, weight="bold", fill=INK_DARK)

        # Support either `models` list or dict of model summaries cleanly
        entries = []
        raw_m = g9.get("models", g9)
        if isinstance(raw_m, list):
            for item in raw_m:
                entries.append(item)
        elif isinstance(raw_m, dict):
            for k, v in raw_m.items():
                if isinstance(v, dict) and ("val_mae" in v or "overall_acc" in v or "best" in v or "best_metrics" in v):
                    entries.append({"name": k, **v})

        if entries:
            # Plot accuracy / policy or inverse MAE comparison bars
            labels, vals, macs_list = [], [], []
            metric_title = "Validation Metric"
            for e in entries[:5]:
                labels.append(str(e.get("name", "Model")).replace("_4b_36c", "")[:18])
                pk = e.get("peaks", {})
                fn = e.get("final", {})
                bm = e.get("best", e.get("best_metrics", e))
                if "best_policy_top1_pct" in pk:
                    vals.append(float(pk["best_policy_top1_pct"]))
                    metric_title = "9x9 Go Peak Policy Top-1 Accuracy (%)"
                elif "policy_top1_pct" in fn:
                    vals.append(float(fn["policy_top1_pct"]))
                    metric_title = "9x9 Go Policy Top-1 Accuracy (%)"
                elif "policy_top1_acc" in bm:
                    vals.append(float(bm["policy_top1_acc"]) * 100.0)
                    metric_title = "9x9 Go Policy Top-1 Accuracy (%)"
                elif "wdl_acc" in bm:
                    vals.append(float(bm["wdl_acc"]) * 100.0)
                    metric_title = "9x9 Go Value Accuracy (%)"
                elif "overall_acc" in bm:
                    vals.append(float(bm["overall_acc"]) * 100.0)
                    metric_title = "9x9 Go Accuracy (%)"
                else:
                    vals.append(float(bm.get("val_mae", bm.get("mae_final", 0.0))))
                    metric_title = "9x9 Go Score MAE"
                macs_list.append(float(e.get("profile", {}).get("total_macs", 0)) / 1e6)

            v_max = max(1.0, max(vals) * 1.2)
            bar_w = min(78.0, (bw - 80) / max(1, len(labels)))
            cols = [OI_BLUE, OI_VERMILLION, OI_ORANGE, OI_PURPLE, OI_GREEN]
            y0 = by + bh - 34
            svg.line(bx + 18, y0, bx + bw - 18, y0, stroke=INK_MID, stroke_width=1.0)
            for i, (lbl, v, mm) in enumerate(zip(labels, vals, macs_list)):
                x_i = bx + 42 + i * (bar_w + 26)
                bh_i = (v / v_max) * (bh - 80)
                svg.rect(x_i, y0 - bh_i, bar_w, max(2.0, bh_i), fill=cols[i % len(cols)], rx=3)
                svg.text(x_i + bar_w / 2, y0 - bh_i - 6, f"{v:.2f}", size=9.0, weight="bold", fill=cols[i % len(cols)], anchor="middle")
                svg.text(x_i + bar_w / 2, y0 + 13, lbl, size=8.4, fill=INK_DARK, anchor="middle")
                if mm > 0:
                    svg.text(x_i + bar_w / 2, y0 + 25, f"({mm:.2f}M)", size=7.8, fill=INK_MID, anchor="middle")
            svg.text(bx - 40, by + bh / 2, metric_title, size=9.8, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)
    elif lad_data is not None:
        # Clean grouped bar breakdown of Short (d<=8) vs Long (d>=9) + 1.43x MAC Efficiency Proof
        svg.text(bx - 10, by - 22, "Short vs. Long-Range Generalization & Compute Efficiency", size=11.5, weight="bold", fill=INK_DARK)
        models = lad_data.get("models", [])
        y0 = by + bh - 44
        svg.line(bx + 24, y0, bx + bw - 20, y0, stroke=INK_MID, stroke_width=1.0)
        for pct in (0, 25, 50, 75, 100):
            yy = y0 - (pct / 100.0) * (bh - 80)
            svg.line(bx + 24, yy, bx + bw - 20, yy, stroke=GRID_LIGHT, stroke_width=0.6)
            svg.text(bx + 18, yy + 3, f"{pct}%", size=8.4, fill=INK_MID, anchor="end")

        group_w = (bw - 70) / max(1, len(models))
        bar_w = min(42.0, group_w * 0.34)
        for i, m in enumerate(models):
            gx = bx + 44 + i * group_w
            s_acc = float(m["best"]["short_acc_le8"]) * 100.0
            l_acc = float(m["best"]["long_acc_ge9"]) * 100.0
            mm = float(m["profile"]["total_macs"]) / 1e6
            h1 = (s_acc / 100.0) * (bh - 80)
            h2 = (l_acc / 100.0) * (bh - 80)
            svg.rect(gx, y0 - h1, bar_w, h1, fill=OI_SKY, rx=2.5)
            svg.rect(gx + bar_w + 6, y0 - h2, bar_w, h2, fill=OI_BLUE, rx=2.5)
            svg.text(gx + bar_w / 2, y0 - h1 - 5, f"{s_acc:.1f}%", size=8.2, weight="bold", fill=OI_SKY, anchor="middle")
            svg.text(gx + bar_w * 1.5 + 6, y0 - h2 - 5, f"{l_acc:.1f}%", size=8.2, weight="bold", fill=OI_BLUE, anchor="middle")
            short_name = m["name"].split("_")[0]
            svg.text(gx + bar_w + 3, y0 + 15, short_name, size=8.8, weight="bold", fill=INK_DARK, anchor="middle")
            svg.text(gx + bar_w + 3, y0 + 27, f"{mm:.2f}M MACs", size=8.0, fill=INK_MID, anchor="middle")

        svg.rect(bx + 36, by + 12, 11, 11, fill=OI_SKY, rx=2)
        svg.text(bx + 52, by + 21, "Short Ladders (d <= 8)", size=8.6, fill=INK_DARK)
        svg.rect(bx + 195, by + 12, 11, 11, fill=OI_BLUE, rx=2)
        svg.text(bx + 211, by + 21, "Long Ladders (d >= 9)", size=8.6, fill=INK_DARK)
        svg.text(bx + bw / 2, by + bh + 36, "Architecture (9x9 Go panel auto-loads when runs/pillar5_go_9x9/results.json exists)", size=8.6, fill=INK_MID, anchor="middle")

    svg.save(out_svg)
    return out_stats


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _first_existing(paths: Sequence[Optional[Path]]) -> Optional[Path]:
    for p in paths:
        if p is not None and p.exists():
            return p
    return None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 4 publication-grade NMI vector SVG figures + mechanistic_stats.json."
    )
    parser.add_argument("--data", type=Path, default=Path("data/xot_dev.npz"), help="Held-out XOT .npz dataset.")
    parser.add_argument("--split-seed", type=int, default=42, help="Validation split seed.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"), help="Output SVG & JSON directory.")

    parser.add_argument("--hopfv3-ckpt", type=Path, default=None, help="HopfV3 checkpoint for Wilson/Skyrmion probe.")
    parser.add_argument("--hopfv5-plaq-ckpt", type=Path, default=None, help="HopfV5 (plaq+z2) checkpoint for Fig 1.")
    parser.add_argument("--hopfv5-ckpt", type=Path, default=None, help="HopfV5 champion checkpoint for Fig 2 CTC probe.")

    parser.add_argument("--nmi-json", type=Path, default=None, help="nmi_v5_study_report.json path.")
    parser.add_argument("--run002-json", type=Path, default=Path("runs/run002_local_5way/phase1_report.json"))
    parser.add_argument("--run003-json", type=Path, default=Path("runs/run003_hopfv5_showdown/run003_showdown_report.json"))
    parser.add_argument("--meta-policy-json", type=Path, default=None, help="MetaSearchPolicy JSON path.")
    parser.add_argument("--flywheel-json", type=Path, default=None, help="Phase-2 flywheel_summary.json path.")
    parser.add_argument("--ladders-json", type=Path, default=Path("runs/pillar5_go_ladders/results.json"))
    parser.add_argument("--go9x9-json", type=Path, default=Path("runs/pillar5_go_9x9/results.json"))
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))

    # Auto-discover verified checkpoints & JSON artifacts gracefully
    nmi_json = _first_existing([args.nmi_json, _ROOT / "runs/nmi_campaign_v5/nmi_v5_study_report.json"])
    v3_ckpt = _first_existing([
        args.hopfv3_ckpt,
        _ROOT / "runs/nmi_campaign_v5/checkpoints/hopf_v3_seed42.pt",
        _ROOT / "runs/run002_local_5way/hopf_best.pt",
        _ROOT / "runs/run001_phase1/hopf_best.pt",
    ])
    v5_plaq_ckpt = _first_existing([
        args.hopfv5_plaq_ckpt,
        _ROOT / "runs/nmi_campaign_v5/checkpoints/hopf_v5_sota_seed42.pt",
        _ROOT / "runs/run003_hopfv5_showdown/hopf_v5_evoray_best.pt",
    ])
    v5_ctc_ckpt = _first_existing([
        args.hopfv5_ckpt,
        _ROOT / "runs/nmi_campaign_v5/checkpoints/hopf_v5_default_seed42.pt",
        _ROOT / "runs/nmi_campaign_v5/checkpoints/hopf_v5_sota_seed42.pt",
        _ROOT / "runs/run003_hopfv5_showdown/hopf_v5_default_best.pt",
        _ROOT / "runs/run003_hopfv5_showdown/hopf_v5_evoray_best.pt",
    ])
    meta_policy_json = _first_existing([
        args.meta_policy_json,
        _ROOT / "runs/nmi_campaign_v5/hopf_v5_default_meta_policy.json",
        _ROOT / "runs/run003_hopfv5_showdown/hopf_v5_default_meta_policy.json",
    ])
    flywheel_json = _first_existing([
        args.flywheel_json,
        _ROOT / "runs/phase2_flywheel/flywheel_summary.json",
        _ROOT / "runs/nmi_campaign_v5/flywheel_summary.json",
        _ROOT / "runs/selfplay_flywheel/flywheel_summary.json",
    ])

    val_ds = None
    data_path = _first_existing([args.data, _ROOT / "data/xot_dev.npz", _ROOT / "data/xot_10k.npz"])
    if data_path is not None:
        full_ds = load_npz_dataset(data_path)
        _, val_ds = split_dataset_by_game(full_ds, val_frac=args.val_ratio, seed=args.split_seed)
        print(f"Loaded validation split ({len(val_ds):,} boards) from {data_path}")

    # Figure 1 mechanistic probes
    probe_v3 = None
    probe_v5 = None
    if val_ds is not None and v3_ckpt is not None:
        _, m3 = _load_any_hopf_checkpoint(v3_ckpt, device)
        probe_v3 = probe_wilson_and_soliton(m3, val_ds, device)
        print(f"Probed HopfV3 Wilson/Skyrmion ({v3_ckpt.name})")
    if val_ds is not None and v5_plaq_ckpt is not None:
        _, m5p = _load_any_hopf_checkpoint(v5_plaq_ckpt, device)
        probe_v5 = probe_wilson_and_soliton(m5p, val_ds, device)
        print(f"Probed HopfV5 Wilson/Skyrmion ({v5_plaq_ckpt.name})")

    fig1_stats = render_fig1_wilson_soliton(
        args.out_dir / "fig1_wilson_soliton_localization.svg",
        probe_v3=probe_v3,
        probe_v5=probe_v5,
        val_ds=val_ds,
    )

    # Figure 2 mechanistic CTC probe & 6-way Pareto
    ctc_stats = None
    if val_ds is not None and v5_ctc_ckpt is not None:
        _, m5c = _load_any_hopf_checkpoint(v5_ctc_ckpt, device)
        if isinstance(m5c, HopfV5SpinorNet):
            ctc_stats = probe_hermitian_ctc_interference(m5c, val_ds, device)
            print(
                f"Probed HermitianCTCAttention ({v5_ctc_ckpt.name}): "
                f"destructive(Re<0)={ctc_stats['destructive_pair_frac']*100:.2f}% pairs, "
                f"quadrature_energy={ctc_stats['quadrature_energy_frac']*100:.2f}%"
            )

    pareto_pts = _collect_pareto_points(nmi_json, args.run002_json, args.run003_json)
    fig2_stats = render_fig2_ctc_and_pareto(
        args.out_dir / "fig2_ctc_interference_and_pareto.svg",
        ctc_stats=ctc_stats,
        pareto_pts=pareto_pts,
    )

    # Figure 3 Keldysh-MPC calibration, Gate O2-B & Self-Play Elo
    fig3_stats = render_fig3_keldysh_mpc_and_selfplay(
        args.out_dir / "fig3_keldysh_mpc_and_selfplay.svg",
        meta_policy_path=meta_policy_json,
        nmi_json=nmi_json,
        flywheel_json=flywheel_json,
        run003_json=args.run003_json,
    )

    # Figure 4 Cross-domain Go transfer
    fig4_stats = render_fig4_go_cross_domain(
        args.out_dir / "fig4_go_cross_domain.svg",
        ladders_json=args.ladders_json,
        go9x9_json=args.go9x9_json,
    )

    mech_stats = {
        "device": str(device),
        "data_path": str(data_path) if data_path else None,
        "checkpoints_used": {
            "hopfv3": str(v3_ckpt) if v3_ckpt else None,
            "hopfv5_plaq": str(v5_plaq_ckpt) if v5_plaq_ckpt else None,
            "hopfv5_ctc": str(v5_ctc_ckpt) if v5_ctc_ckpt else None,
        },
        "fig1_wilson_soliton": fig1_stats,
        "fig2_ctc_and_pareto": fig2_stats,
        "fig3_mpc_and_selfplay": fig3_stats,
        "fig4_go_cross_domain": fig4_stats,
    }
    stats_path = args.out_dir / "mechanistic_stats.json"
    stats_path.write_text(json.dumps(mech_stats, indent=2), encoding="utf-8")
    print(f"Generated 4 vector SVGs + mechanistic summary -> {args.out_dir}")
    return mech_stats


if __name__ == "__main__":
    main()
