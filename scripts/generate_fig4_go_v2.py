#!/usr/bin/env python3
"""Generate Publication-Grade Vector SVG for Updated Figure 4 (Cross-Domain Go Transfer):
  Panel a — 19x19 Full-Board Exact Go Ladders (d=5..14, Hard Decoys):
            HopfGoNet_5stepKS (100.00%, 8.85M MACs) vs. Global-Attention 2D-RoPE ViT
            (54.90% at 24.4M MACs [2.75x]; 66.00% at 83.8M MACs [9.5x]) vs. Iso-FLOP ResNets
            (54.50%-54.83% at 12.58M MACs). Directly refutes the local-CNN strawman!
  Panel b — Real Superhuman KataGo (kata9x9-b18c384nbt) 9x9 Go (250K train / 40K zero-overlap test):
            Score MAE (pts) & Parameter Efficiency (HopfGoV5 1.927 pts @ 365K P vs. 2.34x-larger
            RoPE2D 1.997 pts [p=1.33e-3] & 2.02x-larger KataGo SE-ResNet 1.976 pts [p=4.36e-2]) +
            Zero-Retraining Causal Quadrature Knock-Out (62.3% quadrature energy: 1.93 -> 9.21 -> 18.95 pts).
"""

from __future__ import annotations

import html
import json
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


def build_fig4_svg(out_path: Path) -> None:
    lad_rope = json.loads((_ROOT / "runs/non_game_benchmarks/go_ladders_19x19_with_rope.json").read_text(encoding="utf-8"))
    lad_cnn = json.loads((_ROOT / "runs/pillar5_go_ladders/results.json").read_text(encoding="utf-8"))
    kata9 = json.loads((_ROOT / "runs/non_game_benchmarks/katago_9x9_h100.json").read_text(encoding="utf-8"))

    W, H = 1240, 460
    el: list[str] = []

    def rect(x, y, w, h, fill="#fff", stroke="none", sw=1.0, rx=4, op=1.0):
        o = f' opacity="{op:.2f}"' if op < 1.0 else ""
        el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" rx="{rx:.1f}"{o}/>')

    def text(x, y, s, size=10.0, weight="normal", fill=INK_DARK, anchor="start", rot=0):
        tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
        el.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="{size:.1f}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{tr}>{_e(s)}</text>')

    def line(x1, y1, x2, y2, stroke=INK_MID, sw=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw:.2f}"{d}/>')

    rect(0, 0, W, H, fill=BG_WHITE, rx=0)
    text(24, 28, "Figure 4 | Zero-Modification Cross-Domain Go Transfer: 19x19 Ladders (vs. Global 2D-RoPE ViT) & Real Superhuman KataGo 9x9", size=13.2, weight="bold", fill=INK_DARK)
    text(24, 46, "All models evaluated on zero-leakage splits; 19x19 ladders include global all-to-all 2D-RoPE ViTs up to 9.5x MACs; 9x9 uses real kata9x9-b18c384nbt games (250K/40K).", size=9.6, fill=INK_MID)

    # =========================================================================
    # PANEL A: 19x19 Go Ladders (Bar comparison: Short d<=8 vs Long d>=9)
    # =========================================================================
    ax, ay, aw, ah = 24, 68, 565, 368
    rect(ax, ay, aw, ah, fill=BG_PANEL, stroke=GRID_LIGHT, sw=1.2, rx=7)
    text(ax + 12, ay + 22, "a", size=14, weight="bold", fill=INK_DARK)
    text(ax + 28, ay + 22, "19x19 Full-Board Go Ladders (d = 5..14, Hard Off-Corridor Decoys)", size=11.0, weight="bold", fill=INK_DARK)

    # Extract exact metrics
    m_hopf = lad_rope["models"]["HopfGoNet_5stepKS"]
    m_r1 = lad_rope["models"]["RoPE2D-ViT-19x19(IsoMAC_12M)"]
    m_r4 = lad_rope["models"]["RoPE2D-ViT-19x19(4xMAC_36M)"]
    m_d4c = [m for m in lad_cnn["models"] if "D4Equiv" in m["name"]][0]
    m_iso = [m for m in lad_cnn["models"] if "IsoFlop" in m["name"]][0]

    groups = [
        ("HopfGoNet\n5-step KS", "8.85M (1.0x)", m_hopf["best"]["short_acc_le8"] * 100, m_hopf["best"]["long_acc_ge9"] * 100, OI_BLUE),
        ("RoPE-ViT\n(Global 2L)", "24.4M (2.8x)", m_r1["best"]["short_acc_le8"] * 100, m_r1["best"]["long_acc_ge9"] * 100, OI_VERMILLION),
        ("RoPE-ViT\n(Global 4L)", "83.8M (9.5x)", m_r4["best"]["short_acc_le8"] * 100, m_r4["best"]["long_acc_ge9"] * 100, OI_ORANGE),
        ("D4-ResNet\n(4b x 20c)", "12.6M (1.4x)", m_d4c["best"]["short_acc_le8"] * 100, m_d4c["best"]["long_acc_ge9"] * 100, OI_PURPLE),
        ("SE-ResNet\n(4b x 20c)", "12.6M (1.4x)", m_iso["best"]["short_acc_le8"] * 100, m_iso["best"]["long_acc_ge9"] * 100, INK_MID),
    ]

    px0, py0, pw0, ph0 = ax + 54, ay + 48, aw - 74, 240
    # Y-axis 40% to 105%
    for pct in (40, 50, 60, 70, 80, 90, 100):
        yy = py0 + ph0 - ((pct - 40) / 65.0) * ph0
        line(px0, yy, px0 + pw0, yy, stroke=GRID_LIGHT if pct != 50 else "#B0BEC5", sw=0.8 if pct != 50 else 1.2, dash="" if pct != 50 else "4,3")
        text(px0 - 6, yy + 3.5, f"{pct}%", size=8.6, fill=INK_MID, anchor="end")
    text(px0 + pw0 - 4, py0 + ph0 - ((63 - 40) / 65.0) * ph0, "Dashed = Chance (50%)", size=8.0, fill=INK_MID, anchor="end")
    line(px0, py0 + ph0, px0 + pw0, py0 + ph0, stroke=INK_DARK, sw=1.1)

    gw = pw0 / len(groups)
    bw = 28.0
    for i, (lbl, mac_s, s_v, l_v, col) in enumerate(groups):
        gx = px0 + i * gw + gw * 0.5
        hs = max(2.0, ((s_v - 40) / 65.0) * ph0)
        hl = max(2.0, ((l_v - 40) / 65.0) * ph0)
        rect(gx - bw - 2, py0 + ph0 - hs, bw, hs, fill=col, op=0.55, rx=3)
        rect(gx + 2, py0 + ph0 - hl, bw, hl, fill=col, op=1.0, rx=3)
        text(gx - bw / 2 - 2, py0 + ph0 - hs - 5, f"{s_v:.1f}", size=7.9, weight="bold", fill=col, anchor="middle")
        text(gx + bw / 2 + 2, py0 + ph0 - hl - 5, f"{l_v:.1f}", size=7.9, weight="bold", fill=col, anchor="middle")
        l1, l2 = lbl.split("\n")
        text(gx, py0 + ph0 + 15, l1, size=8.6, weight="bold", fill=INK_DARK, anchor="middle")
        text(gx, py0 + ph0 + 27, l2, size=8.0, fill=INK_MID, anchor="middle")
        text(gx, py0 + ph0 + 40, mac_s, size=7.8, weight="bold", fill=col, anchor="middle")

    text(ax + 16, py0 + ph0 / 2, "Ladder Capture Accuracy (%)", size=9.8, weight="bold", fill=INK_DARK, anchor="middle", rot=-90)
    # Legend
    rect(px0 + 195, ay + 36, 12, 10, fill=OI_BLUE, op=0.55, rx=2)
    text(px0 + 212, ay + 44.5, "Short (d <= 8)", size=8.5, fill=INK_DARK)
    rect(px0 + 300, ay + 36, 12, 10, fill=OI_BLUE, op=1.0, rx=2)
    text(px0 + 317, ay + 44.5, "Long (d >= 9)", size=8.5, fill=INK_DARK)
    text(ax + aw / 2, ay + ah - 10, "Even 4-layer global 2D-RoPE ViT (9.5x MACs) reaches only 66.0% vs. 1-layer HopfGoNet 100.0% (BCE 0.0000).", size=8.3, fill=INK_MID, anchor="middle")

    # =========================================================================
    # PANEL B: Real Superhuman KataGo 9x9 Go (Score MAE + Causal Quadrature)
    # =========================================================================
    bx, by, bw_p, bh_p = 610, 68, 606, 368
    rect(bx, by, bw_p, bh_p, fill=BG_PANEL, stroke=GRID_LIGHT, sw=1.2, rx=7)
    text(bx + 12, by + 22, "b", size=14, weight="bold", fill=INK_DARK)
    text(bx + 28, by + 22, "Real KataGo (b18c384nbt) 9x9 Go: 250K Train / 40K Zero-Overlap Test", size=11.0, weight="bold", fill=INK_DARK)

    km = kata9["models"]
    # Left sub-panel: Score MAE (pts, lower is better!) + Params callout
    lx, ly, lw, lh = bx + 52, by + 56, 274, 232
    rect(lx, ly, lw, lh, fill="#FFFFFF", stroke=GRID_LIGHT, sw=1.0, rx=5)
    text(lx + lw / 2, ly - 8, "Score MAE vs. KataGo (pts, lower better)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle")

    k_bars = [
        ("HopfGoV5\n(365K P)", km["HopfGoV5-9x9"]["best"]["score_mae"], km["HopfGoV5-9x9"]["best"]["policy_top1_pct"], OI_BLUE),
        ("BrokenLim\n(365K P)", km["BrokenLimit-GoV5(eta=0)"]["best"]["score_mae"], km["BrokenLimit-GoV5(eta=0)"]["best"]["policy_top1_pct"], OI_SKY),
        ("SE-ResNet\n(740K P)", km["IsoFlop-GoResNet"]["best"]["score_mae"], km["IsoFlop-GoResNet"]["best"]["policy_top1_pct"], OI_GREEN),
        ("RoPE-2D\n(857K P)", km["RoPE2D-GoTransformer(IsoMAC)"]["best"]["score_mae"], km["RoPE2D-GoTransformer(IsoMAC)"]["best"]["policy_top1_pct"], OI_VERMILLION),
    ]
    # Scale y from 1.80 to 2.08 pts so differences are crystal-clear (with explicit axis label!)
    y_min, y_max = 1.80, 2.08
    for tick in (1.85, 1.90, 1.95, 2.00, 2.05):
        yy = ly + lh - 26 - ((tick - y_min) / (y_max - y_min)) * (lh - 44)
        line(lx + 4, yy, lx + lw - 4, yy, stroke=GRID_LIGHT, sw=0.7)
        text(lx - 4, yy + 3, f"{tick:.2f}", size=8.0, fill=INK_MID, anchor="end")
    line(lx, ly + lh - 26, lx + lw, ly + lh - 26, stroke=INK_DARK, sw=1.0)

    col_w = (lw - 20) / len(k_bars)
    for i, (lbl, mae_v, pol_v, col) in enumerate(k_bars):
        cx_b = lx + 10 + i * col_w + col_w / 2
        bh_b = max(4.0, ((mae_v - y_min) / (y_max - y_min)) * (lh - 44))
        rect(cx_b - 20, ly + lh - 26 - bh_b, 40, bh_b, fill=col, rx=3)
        text(cx_b, ly + lh - 26 - bh_b - 5, f"{mae_v:.3f}", size=8.4, weight="bold", fill=col, anchor="middle")
        text(cx_b, ly + lh - 26 - bh_b + 13, f"{pol_v:.1f}%", size=7.4, weight="bold", fill="#FFFFFF", anchor="middle")
        l1, l2 = lbl.split("\n")
        text(cx_b, ly + lh - 12, l1, size=8.0, weight="bold", fill=INK_DARK, anchor="middle")
        text(cx_b, ly + lh + 2, l2, size=7.6, fill=INK_MID, anchor="middle")

    text(lx + lw / 2, ly + lh + 22, "p=1.33e-3 vs. 2.34x RoPE | p=4.36e-2 vs. ResNet", size=8.0, weight="bold", fill=OI_BLUE, anchor="middle")
    text(lx + lw / 2, ly + lh + 34, "(White labels inside bars = Policy@1 agreement)", size=7.6, fill=INK_MID, anchor="middle")

    # Right sub-panel: Causal Quadrature Knock-Out on KataGo 9x9 (62.3% quadrature energy!)
    rx, ry, rw, rh = bx + 346, by + 56, 244, 232
    rect(rx, ry, rw, rh, fill="#FFFFFF", stroke=GRID_LIGHT, sw=1.0, rx=5)
    text(rx + rw / 2, ry - 8, "Causal Knock-Out on KataGo 9x9 (Zero Retrain)", size=9.0, weight="bold", fill=INK_DARK, anchor="middle")

    ci = kata9["causal_knockout"]["interventions"]
    c_rows = [
        ("Intact HopfGoV5", ci["intact"]["score_mae"], ci["intact"]["policy_top1_pct"], OI_BLUE),
        ("Matched-L1 Ctrl", ci["control_matched_pos_drop"]["score_mae"], ci["control_matched_pos_drop"]["policy_top1_pct"], OI_GREEN),
        ("Clamp Re(W)>=0", ci["knockout_destructive_re"]["score_mae"], ci["knockout_destructive_re"]["policy_top1_pct"], OI_SKY),
        ("Zero Im(W)=0", ci["knockout_quadrature_im"]["score_mae"], ci["knockout_quadrature_im"]["policy_top1_pct"], OI_VERMILLION),
        ("Real Softmax (0)", ci["broken_limit_real_softmax"]["score_mae"], ci["broken_limit_real_softmax"]["policy_top1_pct"], OI_PURPLE),
    ]
    cy_r = ry + 26
    for lbl, sc_v, pl_v, col in c_rows:
        text(rx + 8, cy_r + 10, lbl, size=8.2, weight="bold" if col in (OI_BLUE, OI_VERMILLION, OI_PURPLE) else "normal", fill=INK_DARK)
        bw_c = min(98.0, (sc_v / 20.0) * 98.0)
        rect(rx + 102, cy_r + 1, max(4.0, bw_c), 12, fill=col, rx=2.5)
        text(rx + 106 + max(4.0, bw_c), cy_r + 10, f"{sc_v:.2f}pt", size=8.0, weight="bold", fill=col)
        text(rx + 8, cy_r + 22, f"Pol@1 = {pl_v:.1f}%", size=7.4, fill=INK_MID)
        cy_r += 37

    spec = kata9["causal_knockout"]["ctc_spectrum"]
    text(rx + rw / 2, ry + rh + 22, f"Quadrature Energy = {spec['quadrature_energy_frac']*100:.1f}% | Neg L1 = {spec['destructive_l1_mass_frac']*100:.2f}%", size=8.0, weight="bold", fill=OI_VERMILLION, anchor="middle")
    text(rx + rw / 2, ry + rh + 34, "Zeroing Im(W) explodes MAE 1.93 -> 9.21 pts!", size=7.8, fill=INK_MID, anchor="middle")

    text(bx + bw_p / 2, by + bh_p - 10, "Zero Go-specific ray stems or heuristics: pure 81-token Hermitian CTC beats 2.34x RoPE & 2.02x ResNet on Score MAE.", size=8.2, fill=INK_MID, anchor="middle")

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        + "\n".join(el)
        + "\n</svg>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({len(svg):,} bytes)")


if __name__ == "__main__":
    build_fig4_svg(_ROOT / "docs/figures/fig4_go_cross_domain.svg")
