#!/usr/bin/env python3
"""Generate Publication-Grade Vector SVG for New Figure 1 (HopfV5 Architecture & Symplectic CTC Mechanism).

Addresses OpenReview Reviewer #1 [W4]: replaces the old Phase-I pruned-operator Figure 1
with a crisp, self-contained NMI/NeurIPS overview of the winning Phase-II HopfV5 architecture:
  Panel a — End-to-End Dihedral-Equivariant Complex-Phase Architecture (Exact chi^bc & beta_0
            Dirichlet/Homology inputs -> O(log N) 8-Ray Kogge-Stone + 28-Sq Chiral Perimeter ->
            L x Hermitian CTC Complex-Phase Blocks -> 15/30-Leaf PhaseTree + C++20 YBWC Solver).
  Panel b — Complex Attention Weight Geometry in the Unit L1 Ball (Visualizing Theorem/Prop. 1:
            Symplectic Quadrature Im(W_ij) carrying 49%-55% complex energy vs. real-Softmax
            broken limit eta_h -> 0 collapsed onto the non-negative real axis).
  Panel c — Hopper/Ada SRAM-Resident Triton 3.8 Flash-Style Kernel Co-Design (Zero [B,H,64,64]
            HBM round-trips, d_h=8 / 2*d_h=16 TensorCore MMA alignment, LSE-only backward).

Zero external dependencies; Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

OI_BLUE = "#0072B2"
OI_VERMILLION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
INK_DARK = "#1F2933"
INK_MID = "#52606D"
GRID_LIGHT = "#D9E2EC"
BG_PANEL = "#FAFBFD"
BG_WHITE = "#FFFFFF"


def _e(s: str) -> str:
    return html.escape(str(s), quote=True)


def build_fig1_svg(out_path: Path) -> None:
    W, H = 1240, 560
    el: list[str] = []

    def rect(x, y, w, h, fill="#fff", stroke="none", sw=1.2, rx=6, op=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{op:.2f}"' if op < 1.0 else ""
        el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" rx="{rx:.1f}"{o}{d}/>')

    def text(x, y, s, size=10.5, weight="normal", fill=INK_DARK, anchor="start", style=""):
        st = f' font-style="{style}"' if style else ""
        el.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="{size:.1f}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}>{_e(s)}</text>')

    def line(x1, y1, x2, y2, stroke=INK_DARK, sw=1.6, dash="", arrow=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arr)"' if arrow else ""
        el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw:.2f}"{d}{m}/>')

    def circle(cx, cy, r, fill="none", stroke=INK_DARK, sw=1.4, op=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{op:.2f}"' if op < 1.0 else ""
        el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"{o}{d}/>')

    def box_card(x, y, w, h, title, lines_txt, fill="#FFFFFF", stroke=OI_BLUE, title_fill=OI_BLUE):
        rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.8, rx=7)
        rect(x, y, w, 24, fill=stroke, stroke="none", rx=6)
        rect(x, y + 14, w, 10, fill=stroke, stroke="none", rx=0)
        text(x + w / 2, y + 16, title, size=10.2, weight="bold", fill="#FFFFFF", anchor="middle")
        cy = y + 40
        for ln in lines_txt:
            text(x + w / 2, cy, ln, size=9.2, fill=INK_DARK, anchor="middle")
            cy += 14.5

    # White background & banner
    rect(0, 0, W, H, fill=BG_WHITE, stroke="none", rx=0)
    text(24, 28, "Figure 1 | Dihedral-Equivariant Complex-Phase Architecture (HopfV5), Symplectic Quadrature Geometry, and SRAM Kernel Co-Design", size=13.5, weight="bold", fill=INK_DARK)
    text(24, 46, "Pruned via 10-operator accuracy-per-MAC audit from Phase-I SU(2) rotors to globally U(1)- & D4-equivariant TensorCore complex-phase blocks (52% fewer params than RoPE)", size=9.8, fill=INK_MID)

    # =========================================================================
    # PANEL A: Full Architecture Pipeline (Top Full-Width Strip)
    # =========================================================================
    px, py, pw, ph = 20, 62, 1200, 224
    rect(px, py, pw, ph, fill=BG_PANEL, stroke=GRID_LIGHT, sw=1.2, rx=8)
    text(px + 12, py + 20, "a", size=14, weight="bold", fill=INK_DARK)
    text(px + 28, py + 20, "End-to-End Exact-D4 Boundary-Value Complex-Phase Backbone (HopfV5-Pruned / Heavy / XL)", size=11.5, weight="bold", fill=INK_DARK)

    # Stage 1: Inputs
    box_card(36, 94, 188, 174, "1. Exact BV Inputs", [
        "15 spatial + 6 global ch.",
        "Bitboards: P, O, empty, legal",
        "Dirichlet BC: exact 4-axis",
        "stable discs (chi^bc_P, O)",
        "Homology: beta_0 4-conn.",
        "odd empty holes + 1/|Omega|",
        "Static D4 orbits (C/X/Edge)",
        "Zero extra neural MACs",
    ], fill="#F0F7FC", stroke=OI_BLUE)

    # Stage 2: Parallel-Transport Stems
    box_card(254, 94, 212, 174, "2. O(log N) Transport Stems", [
        "FastRayHolonomyStem (U(1)):",
        "ceil(log2 N) Kogge-Stone scan",
        "along all 8 rays (3/4/5 steps)",
        "E x E -> A_1 directional gate",
        "Opposite-ray bracketing h_d*h_-d",
        "FastPerimeterStem (Othello):",
        "28-sq CW/CCW ring + isotropic",
        "3x3 inward diffusion (+0.16d)",
    ], fill="#F2FBF7", stroke=OI_GREEN)

    # Stage 3: Dirichlet Pinning + L x Complex Blocks
    box_card(496, 94, 268, 174, "3. L x Hermitian CTC Spinor Blocks", [
        "Dirichlet BC Pinning: s_x = 1 - kappa*chi_x",
        "z_x = u_x + i v_x in C^{D_c} (2*D_c TensorCore)",
        "Fused Cauchy-Riemann QKV & ComplexSwiGLU",
        "Exact D4 Pairwise Geometry G in R^{10 x N x N}",
        "Hermitian Affinity: A_ij = <Q_i, K_j>_C e^{i Phi_ij}",
        "Symplectic Weights: W_ij = m_ij((1-eta) + eta c_hat)",
        "L=4 (Pruned), L=6 (Heavy), L=10 (XL, 1.75M P)",
        "Exact D4 drift <= 5.7e-6 after 27M boards + RL",
    ], fill="#FFF8F0", stroke=OI_VERMILLION)

    # Stage 4: PhaseTree Readout
    box_card(794, 94, 192, 174, "4. D4 PhaseTree Readout", [
        "Single-GEMM 6-zone pool:",
        "Global, Corner, C, X, Edge, Bulk",
        "Gaussian empty-count prior",
        "+ 0.25*tanh learned phase gate",
        "15 leaves (Heavy) / 30 (XL)",
        "Outputs: Disc diff [-64,+64],",
        "WDL logits, 65-action Policy",
        "(Exact D4 invariant/equivariant)",
    ], fill="#F9F3FA", stroke=OI_PURPLE)

    # Stage 5: Hybrid Search + Exact Solver
    box_card(1016, 94, 188, 174, "5. Hybrid C++20 Engine", [
        "Zero-copy C++20 Arena MCTS",
        "64B nodes, KataGo LCB root",
        "Pinned wave -> CUDAGraph",
        "Triton 3.8 SRAM kernels",
        "Exact YBWC Endgame Solver:",
        "22e-24e proof (50-104 MNPS)",
        "Edax-L15: +107.5 Elo (65%)",
        "Edax-L18: +88.7 Elo (62.5%)",
    ], fill="#F4F8FB", stroke=INK_DARK)

    # Connecting arrows between 5 stages
    for x1, x2 in [(224, 252), (466, 494), (764, 792), (986, 1014)]:
        line(x1, 181, x2, 181, stroke=INK_DARK, sw=2.2, arrow=True)

    # =========================================================================
    # PANEL B: Complex Attention Unit L1 Ball & Symplectic Quadrature (Bottom Left)
    # =========================================================================
    bx, by, bw, bh = 20, 302, 588, 240
    rect(bx, by, bw, bh, fill=BG_PANEL, stroke=GRID_LIGHT, sw=1.2, rx=8)
    text(bx + 12, by + 20, "b", size=14, weight="bold", fill=INK_DARK)
    text(bx + 28, by + 20, "Complex Weight Geometry: Symplectic Quadrature vs. Real Softmax Limit", size=11.2, weight="bold", fill=INK_DARK)

    # Complex plane diagram (left side of Panel B)
    cx, cy, R = 152, 444, 68
    # Shaded unit disk (|W_ij| / m_ij <= 1)
    circle(cx, cy, R, fill="#EBF5FB", stroke=OI_BLUE, sw=1.6, dash="4,3")
    # Shaded shifted circle (1-eta) + eta * e^{i theta} for eta = 0.65
    eta = 0.65
    scx = cx + (1.0 - eta) * R
    sr = eta * R
    circle(scx, cy, sr, fill="#FCE8DC", stroke=OI_VERMILLION, sw=2.0, op=0.65)

    # Axes
    line(cx - R - 14, cy, cx + R + 18, cy, stroke=INK_MID, sw=1.2, arrow=True)
    line(cx, cy + R + 14, cx, cy - R - 14, stroke=INK_MID, sw=1.2, arrow=True)
    text(cx + R + 20, cy + 3, "Re(W/m)", size=8.8, weight="bold", fill=INK_DARK)
    text(cx, cy - R - 18, "Im(W/m) [Quadrature]", size=8.8, weight="bold", fill=OI_VERMILLION, anchor="middle")

    # Broken limit point (eta = 0 -> real Softmax = +1)
    circle(cx + R, cy, 5.5, fill=INK_DARK, stroke="#FFFFFF", sw=1.5)
    text(cx + R + 6, cy + 16, "Real Softmax", size=8.5, weight="bold", fill=INK_DARK)
    text(cx + R + 6, cy + 27, "(eta = 0)", size=8.2, fill=INK_MID)

    # Quadrature vector example (+pi/2 rotation!)
    ang = 1.15  # ~66 deg -> strong quadrature Im(W)
    vx = scx + sr * math.cos(ang)
    vy = cy - sr * math.sin(ang)
    line(cx, cy, vx, vy, stroke=OI_VERMILLION, sw=2.4, arrow=True)
    circle(vx, vy, 4.2, fill=OI_VERMILLION, stroke="#FFFFFF", sw=1.2)
    text(vx + 6, vy - 6, "Symplectic", size=8.5, weight="bold", fill=OI_VERMILLION)
    text(vx + 6, vy + 5, "SO(2) rot.", size=8.2, fill=OI_VERMILLION)

    # Destructive real tail label
    text(cx - 50, cy + 16, "Re < 0 tail", size=8.0, fill=OI_PURPLE, anchor="middle")
    text(cx - 50, cy + 27, "(<1.8% L1)", size=7.8, fill=INK_MID, anchor="middle")

    # Right side of Panel B: Quantitative Mechanistic Callout Box
    rx, ry = 308, 344
    rect(rx, ry, 286, 182, fill="#FFFFFF", stroke=GRID_LIGHT, sw=1.2, rx=6)
    text(rx + 12, ry + 20, "Verified Causal Mechanism (Zero Retraining)", size=9.8, weight="bold", fill=INK_DARK)

    bars = [
        ("Matched-L1 Pos. Control", "+0.000d", 2, OI_GREEN),
        ("Clamp Re(W) >= 0 (Tail)", "+0.001d", 4, OI_SKY),
        ("Zero Im(W)=0 (Act-Norm)", "+0.478d", 68, OI_ORANGE),
        ("Zero Im(W)=0 (Raw)", "+0.504d", 72, OI_VERMILLION),
        ("Real Softmax (eta -> 0)", "+1.872d", 172, OI_PURPLE),
    ]
    by_i = ry + 38
    for lbl, val, bw_i, col in bars:
        text(rx + 12, by_i + 9, lbl, size=8.5, fill=INK_DARK)
        rect(rx + 148, by_i, bw_i * 0.52, 12, fill=col, stroke="none", rx=2)
        text(rx + 153 + bw_i * 0.52, by_i + 9.5, val, size=8.4, weight="bold", fill=col)
        by_i += 22
    text(rx + 12, ry + 155, "86%-95% of Im(W)=0 collapse persists under exact", size=8.2, weight="bold", fill=INK_DARK)
    text(rx + 12, ry + 168, "per-token/head L2 norm preservation (50K-60K val).", size=8.2, fill=INK_MID)

    # =========================================================================
    # PANEL C: Hopper sm_90 Triton 3.8 SRAM Kernel Co-Design (Bottom Right)
    # =========================================================================
    kx, ky, kw, kh = 628, 302, 592, 240
    rect(kx, ky, kw, kh, fill=BG_PANEL, stroke=GRID_LIGHT, sw=1.2, rx=8)
    text(kx + 12, ky + 20, "c", size=14, weight="bold", fill=INK_DARK)
    text(kx + 28, ky + 20, "Hopper sm_90 SRAM-Resident Triton 3.8 Forward & Flash-Style Backward", size=11.2, weight="bold", fill=INK_DARK)

    # SRAM Tile Diagram
    rect(kx + 18, ky + 38, 266, 186, fill="#FFFFFF", stroke=OI_BLUE, sw=1.5, rx=6)
    text(kx + 151, ky + 56, "Single-CTA On-Chip SRAM Tile (N <= 64)", size=9.6, weight="bold", fill=OI_BLUE, anchor="middle")
    tiles = [
        ("Q_r, Q_i  [32 x 16]  (2*d_h=16 MMA)", "#EBF5FB", OI_BLUE),
        ("K_r, K_i, V_r, V_i  [64 x 16] in SRAM", "#EBF5FB", OI_BLUE),
        ("Cached D4 Tables (bias, cos, sin) [64x64]", "#F2FBF7", OI_GREEN),
        ("Fused QK^dag + Rot + CTC -> W_r, W_i", "#FFF8F0", OI_VERMILLION),
        ("Zero [B,H,64,64] HBM R/W (save LSE only)", "#F9F3FA", OI_PURPLE),
    ]
    ty = ky + 68
    for tl, tf, ts in tiles:
        rect(kx + 30, ty, 242, 24, fill=tf, stroke=ts, sw=1.1, rx=4)
        text(kx + 151, ty + 15.5, tl, size=8.5, weight="bold", fill=INK_DARK, anchor="middle")
        ty += 29.5

    # Right side of Panel C: Honest H100 Throughput + Scaling Caveat
    sx, sy = kx + 300, ky + 38
    rect(sx, sy, 274, 186, fill="#FFFFFF", stroke=GRID_LIGHT, sw=1.2, rx=6)
    text(sx + 12, sy + 18, "Honest H100 BF16 Throughput (B=32, 63.4M MACs)", size=9.2, weight="bold", fill=INK_DARK)

    t_bars = [
        ("HopfV5 Eager PyTorch", "4.5K b/s", 10, "#9AA5B1"),
        ("IsoFlopResNet (BF16 CG)", "36.0K b/s", 52, OI_SKY),
        ("IsoFlopResNet (Compile)", "61.5K b/s", 88, OI_GREEN),
        ("HopfV5 (Triton+CG)", "64.9K b/s", 94, OI_VERMILLION),
        ("OptRoPE (BF16 CG)", "67.8K b/s", 98, OI_BLUE),
        ("OptRoPE (Compile)", "139.3K b/s", 172, OI_PURPLE),
    ]
    ty2 = sy + 30
    for lbl, val, w_px, col in t_bars:
        text(sx + 10, ty2 + 9, lbl, size=8.1, fill=INK_DARK)
        rect(sx + 124, ty2, w_px * 0.55, 11, fill=col, stroke="none", rx=2)
        text(sx + 129 + w_px * 0.55, ty2 + 9, val, size=8.0, weight="bold", fill=col)
        ty2 += 19.5

    text(sx + 10, sy + 156, "Triton gives 14.3x vs eager & matches fused CG RoPE;", size=8.0, weight="bold", fill=INK_DARK)
    text(sx + 10, sy + 168, "Bwd uses num_warps=8 (7.75e-7 parity); N>128 needs", size=7.9, fill=INK_MID)
    text(sx + 10, sy + 179, "tiled online-softmax Flash-CTC (Sec. 6 Limitations).", size=7.9, fill=INK_MID)

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<defs>\n'
        f'  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{INK_DARK}"/>\n'
        f'  </marker>\n'
        f'</defs>\n'
        + "\n".join(el)
        + "\n</svg>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({len(svg):,} bytes)")


if __name__ == "__main__":
    build_fig1_svg(_ROOT / "docs/figures/fig1_hopfv5_architecture.svg")
