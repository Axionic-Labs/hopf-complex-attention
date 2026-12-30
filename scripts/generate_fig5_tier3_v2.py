#!/usr/bin/env python3
"""Zero-Dependency Vector SVG + PDF Generator for Camera-Ready Figure 5 (Tier-3 4x H100 Edition).

Panels:
  a — Three-Tier Grandmaster Scaling Law (10.5M Pruned -> 63.4M Heavy -> 248.2M HopfV5-XL on 26.95M
      zero-leakage corpus) vs MAC-matched RoPE-Transformers (including VanillaRoPE-XL 5.39M P) & ResNets.
  b — Official Paired XOT Elo Ladder: Edax 4.7 (L1 -> L21) & Egaroucid 7.x L15 (-nobook, t=8),
      showing Stage-1 -> Stage-2 Heavy -> Tier-3 HopfV5-XL + Pure-Neural e0 Edax-L15 win (+23.2 Elo).
  c — Zero-Leakage Norm-Preserving Causal Symplectic Quadrature Audit (59,796 L17 & 50,364 L11):
      86.1%–95.0% of quadrature collapse persists under exact per-token/per-head ||m_out||_2 preservation.
"""

from __future__ import annotations

import html
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito Colorblind-Safe Palette
OI_BLUE = "#0072B2"
OI_VERMILLION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
INK_DARK = "#1F2933"
INK_MID = "#52606D"
INK_LIGHT = "#7B8794"
GRID_LIGHT = "#D9E2EC"
BG_PANEL = "#FAFBFD"
BG_WHITE = "#FFFFFF"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


class SVGCanvas:
    def __init__(self, width: int, height: int, bg: str = BG_WHITE) -> None:
        self.width = int(width)
        self.height = int(height)
        self.elements: list[str] = []
        self.defs: list[str] = []
        self.rect(0, 0, width, height, fill=bg, stroke="none")

    def add_def(self, raw_svg: str) -> None:
        self.defs.append(raw_svg)

    def rect(
        self, x: float, y: float, w: float, h: float,
        fill: str = "none", stroke: str = "none", stroke_width: float = 1.0,
        rx: float = 0.0, opacity: float = 1.0,
    ) -> None:
        rx_a = f' rx="{rx:.1f}"' if rx > 0 else ""
        op_a = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{rx_a}{op_a}/>'
        )

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        stroke: str = INK_DARK, stroke_width: float = 1.0,
        dash: str = "", opacity: float = 1.0, marker_end: str = "",
    ) -> None:
        d_a = f' stroke-dasharray="{dash}"' if dash else ""
        op_a = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        m_a = f' marker-end="url(#{marker_end})"' if marker_end else ""
        self.elements.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{d_a}{op_a}{m_a}/>'
        )

    def polyline(
        self, pts: Sequence[tuple[float, float]], stroke: str = OI_BLUE,
        stroke_width: float = 2.2, dash: str = "", opacity: float = 1.0,
    ) -> None:
        if len(pts) < 2:
            return
        p_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d_a = f' stroke-dasharray="{dash}"' if dash else ""
        op_a = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<polyline points="{p_str}" fill="none" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round" stroke-linecap="round"{d_a}{op_a}/>'
        )

    def polygon(
        self, pts: Sequence[tuple[float, float]], fill: str = OI_BLUE,
        stroke: str = "none", stroke_width: float = 1.0, opacity: float = 1.0,
    ) -> None:
        p_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        op_a = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<polygon points="{p_str}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{op_a}/>'
        )

    def circle(
        self, cx: float, cy: float, r: float, fill: str = OI_BLUE,
        stroke: str = BG_WHITE, stroke_width: float = 1.4, opacity: float = 1.0,
    ) -> None:
        op_a = f' opacity="{opacity:.3f}"' if opacity < 1.0 else ""
        self.elements.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{op_a}/>'
        )

    def diamond(
        self, cx: float, cy: float, r: float, fill: str = OI_GREEN,
        stroke: str = BG_WHITE, stroke_width: float = 1.3,
    ) -> None:
        self.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill, stroke=stroke, stroke_width=stroke_width)

    def square(
        self, cx: float, cy: float, r: float, fill: str = OI_ORANGE,
        stroke: str = BG_WHITE, stroke_width: float = 1.2,
    ) -> None:
        self.rect(cx - r, cy - r, 2 * r, 2 * r, fill=fill, stroke=stroke, stroke_width=stroke_width)

    def text(
        self, x: float, y: float, label: str, size: float = 10.0,
        fill: str = INK_DARK, weight: str = "normal", anchor: str = "start",
        rotate: Optional[float] = None,
    ) -> None:
        rot_a = f' transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.elements.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{rot_a}>{_esc(label)}</text>'
        )

    def render(self) -> str:
        defs_block = "<defs>\n  " + "\n  ".join(self.defs) + "\n</defs>\n" if self.defs else ""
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


def _load_json(path: Path) -> Optional[dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render_fig5_v2(out_svg: Path) -> None:
    # Auto-load live H100 rebuttal JSONs when available
    rope_xl_j = _load_json(ROOT / "runs/tier3_4xh100_6hr/rebuttal/rope_xl_tuned_ep1.json")
    if rope_xl_j is None:
        rope_xl_j = _load_json(ROOT / "runs/tier3_4xh100_6hr/rebuttal/rope_xl_ddp_parity.json")

    W, H = 1400, 515
    svg = SVGCanvas(W, H)

    # Top title banner
    svg.text(
        24, 27,
        "Figure 5 | Three-Tier Scaling Law (26.95M Zero-Leakage Corpus), Official Edax/Egaroucid Elo Ladder & Norm-Matched Causal Audit",
        size=13.5, weight="bold", fill=INK_DARK,
    )

    # =========================================================================
    # PANEL A: 3-Tier Scaling Law (L17 MAE top + L11 Pol@1 bottom vs Active Params)
    # =========================================================================
    ax, ay, aw = 68, 66, 396
    a1_h, gap_a, a2_h = 186, 18, 174
    a2_y = ay + a1_h + gap_a

    svg.text(ax - 38, ay - 14, "a", size=14.5, weight="bold", fill=INK_DARK)
    svg.text(ax - 18, ay - 14, "Three-Tier Scaling Law (Active Params & MACs)", size=11.0, weight="bold", fill=INK_DARK)
    svg.rect(ax, ay, aw, a1_h, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)
    svg.rect(ax, a2_y, aw, a2_h, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    # Log-scale X axis: 50K -> 7,000K active params
    x_min_log = math.log10(50.0)
    x_max_log = math.log10(7500.0)

    def px_a(params_k: float) -> float:
        t = (math.log10(max(50.0, params_k)) - x_min_log) / (x_max_log - x_min_log)
        return ax + 16 + t * (aw - 32)

    # Top subplot: L17 Val MAE (lower is better: 2.75 .. 4.35 -> y top=2.75, y bot=4.35 or flipped? Standard: higher=worse, lower=better -> downward trend!)
    y1_min, y1_max = 2.75, 4.15
    if rope_xl_j is not None:
        r_l17 = float(rope_xl_j["eval"]["val_l17_59k"]["mae_overall"])
        y1_max = max(y1_max, min(4.75, math.ceil(r_l17 * 5) / 5.0 + 0.15))

    def py_a1(mae: float) -> float:
        t = (mae - y1_min) / (y1_max - y1_min)
        return ay + a1_h - 14 - t * (a1_h - 28)

    # Grid & ticks for Panel a1
    for tick in [2.8, 3.2, 3.6, 4.0, 4.4]:
        if y1_min <= tick <= y1_max:
            yy = py_a1(tick)
            svg.line(ax, yy, ax + aw, yy, stroke=GRID_LIGHT, stroke_width=0.8, dash="3,3")
            svg.text(ax - 6, yy + 3.5, f"{tick:.1f}", size=8.8, fill=INK_MID, anchor="end")
    svg.text(ax - 44, ay + a1_h / 2, "L17 Val MAE (discs ↓)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # Bottom subplot: L11 Policy@1 (%)
    y2_min, y2_max = 44.0, 61.0
    if rope_xl_j is not None:
        r_pol = float(rope_xl_j["eval"]["val_l11_50k"]["policy_top1_pct"])
        if r_pol < 45.0:
            y2_min = max(35.0, math.floor(r_pol / 5.0) * 5.0 - 1.0)

    def py_a2(pol: float) -> float:
        t = (pol - y2_min) / (y2_max - y2_min)
        return a2_y + a2_h - 14 - t * (a2_h - 28)

    for tick in [35, 40, 45, 50, 55, 60]:
        if y2_min <= tick <= y2_max:
            yy = py_a2(tick)
            svg.line(ax, yy, ax + aw, yy, stroke=GRID_LIGHT, stroke_width=0.8, dash="3,3")
            svg.text(ax - 6, yy + 3.5, f"{tick}%", size=8.8, fill=INK_MID, anchor="end")
    svg.text(ax - 44, a2_y + a2_h / 2, "L11 Policy@1 (% ↑)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # X-axis ticks (log params)
    for pk, plbl in [(73.5, "73K"), (200, "200K"), (425, "425K"), (1000, "1M"), (1748, "1.75M"), (5387, "5.4M")]:
        xx = px_a(pk)
        svg.line(xx, ay, xx, ay + a1_h, stroke=GRID_LIGHT, stroke_width=0.6, opacity=0.65)
        svg.line(xx, a2_y, xx, a2_y + a2_h, stroke=GRID_LIGHT, stroke_width=0.6, opacity=0.65)
        svg.text(xx, a2_y + a2_h + 15, plbl, size=8.5, fill=INK_MID, anchor="middle")
    svg.text(ax + aw / 2, a2_y + a2_h + 33, "Active Parameters (log scale; exact MAC-matched tiers)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle")

    # Verified HopfV5 Scaling Points (Pruned -> Heavy -> XL Ep1 -> XL Final)
    hopf_pts = [
        {"k": 73.467, "l17": 3.8011, "pol": 48.27, "lbl": "Pruned (10.5M)"},
        {"k": 424.735, "l17": 3.4609, "pol": 51.86, "lbl": "Heavy (63.4M)"},
        {"k": 1748.29, "l17": 2.9419, "pol": 58.79, "lbl": "HopfV5-XL (248M)"},
    ]
    # HopfV5-XL Ep 1 hollow reference
    hopf_ep1 = {"k": 1748.29, "l17": 3.2190, "pol": 55.21}

    # Plot HopfV5 scaling line
    svg.polyline([(px_a(p["k"]), py_a1(p["l17"])) for p in hopf_pts], stroke=OI_BLUE, stroke_width=2.5)
    svg.polyline([(px_a(p["k"]), py_a2(p["pol"])) for p in hopf_pts], stroke=OI_BLUE, stroke_width=2.5)

    # Plot RoPE & ResNet Controls
    rope_pts = [
        {"k": 1004.49, "l17": 3.5349, "pol": 50.83, "lbl": "RoPE-Heavy (1.0M)"},
    ]
    if rope_xl_j is not None:
        rope_pts.append({
            "k": rope_xl_j["params"] / 1e3,
            "l17": float(rope_xl_j["eval"]["val_l17_59k"]["mae_overall"]),
            "pol": float(rope_xl_j["eval"]["val_l11_50k"]["policy_top1_pct"]),
            "lbl": "RoPE-XL Ep1 (5.4M)",
        })
    resnet_pt = {"k": 1142.31, "l17": 3.7032, "pol": 49.58, "lbl": "ResNet-Heavy (1.1M)"}

    if len(rope_pts) == 2:
        svg.polyline([(px_a(p["k"]), py_a1(p["l17"])) for p in rope_pts], stroke=OI_ORANGE, stroke_width=1.8, dash="4,3")
        svg.polyline([(px_a(p["k"]), py_a2(p["pol"])) for p in rope_pts], stroke=OI_ORANGE, stroke_width=1.8, dash="4,3")

    # Draw HopfV5-XL Ep1 hollow circle for apples-to-apples Ep1 comparison
    svg.circle(px_a(hopf_ep1["k"]), py_a1(hopf_ep1["l17"]), 4.6, fill=BG_WHITE, stroke=OI_BLUE, stroke_width=1.8)
    svg.text(px_a(hopf_ep1["k"]) + 7, py_a1(hopf_ep1["l17"]) + 3, "XL Ep1 (3.22)", size=7.8, fill=OI_BLUE)
    svg.circle(px_a(hopf_ep1["k"]), py_a2(hopf_ep1["pol"]), 4.6, fill=BG_WHITE, stroke=OI_BLUE, stroke_width=1.8)
    svg.text(px_a(hopf_ep1["k"]) + 7, py_a2(hopf_ep1["pol"]) + 3, "XL Ep1 (55.2%)", size=7.8, fill=OI_BLUE)

    # Draw HopfV5 filled circles + crisp labels
    for i, p in enumerate(hopf_pts):
        x, y1, y2 = px_a(p["k"]), py_a1(p["l17"]), py_a2(p["pol"])
        r = 6.0 if i == 2 else 5.0
        svg.circle(x, y1, r, fill=OI_BLUE, stroke=BG_WHITE, stroke_width=1.5)
        svg.circle(x, y2, r, fill=OI_BLUE, stroke=BG_WHITE, stroke_width=1.5)
        if i == 0:
            svg.text(x + 7, y1 + 13, "Pruned 3.80", size=8.0, weight="bold", fill=OI_BLUE)
            svg.text(x + 7, y2 + 12, "48.3%", size=8.0, weight="bold", fill=OI_BLUE)
        elif i == 1:
            svg.text(x - 6, y1 + 14, "Heavy 3.46", size=8.0, weight="bold", fill=OI_BLUE, anchor="end")
            svg.text(x - 6, y2 - 7, "51.9%", size=8.0, weight="bold", fill=OI_BLUE, anchor="end")
        else:
            svg.text(x - 8, y1 + 3, "XL 2.94d", size=8.6, weight="bold", fill=OI_BLUE, anchor="end")
            svg.text(x - 8, y2 - 6, "XL 58.8%", size=8.6, weight="bold", fill=OI_BLUE, anchor="end")

    # Draw RoPE squares
    for i, p in enumerate(rope_pts):
        x, y1, y2 = px_a(p["k"]), py_a1(p["l17"]), py_a2(p["pol"])
        svg.square(x, y1, 4.6, fill=OI_ORANGE, stroke=BG_WHITE, stroke_width=1.2)
        svg.square(x, y2, 4.6, fill=OI_ORANGE, stroke=BG_WHITE, stroke_width=1.2)
        if i == 0:
            svg.text(x, y1 - 8, "RoPE-H 3.53", size=7.8, fill="#B37400", anchor="end")
            svg.text(x - 6, y2 - 6, "RoPE-H 50.8%", size=7.8, fill="#B37400", anchor="end")
        else:
            svg.text(x + 3, y1 - 9, f"RoPE-XL Ep1 ({p['l17']:.2f})", size=7.8, fill="#B37400", anchor="end")
            svg.text(x + 3, y2 + 14, f"RoPE-XL Ep1 ({p['pol']:.1f}%)", size=7.8, fill="#B37400", anchor="end")

    # Draw ResNet diamond
    xr, yr1, yr2 = px_a(resnet_pt["k"]), py_a1(resnet_pt["l17"]), py_a2(resnet_pt["pol"])
    svg.diamond(xr, yr1, 5.2, fill=OI_PURPLE, stroke=BG_WHITE, stroke_width=1.2)
    svg.diamond(xr, yr2, 5.2, fill=OI_PURPLE, stroke=BG_WHITE, stroke_width=1.2)
    svg.text(xr + 7, yr1 - 4, "ResNet-H 3.70", size=7.8, fill="#8F3F6F")
    svg.text(xr + 7, yr2 + 11, "ResNet-H 49.6%", size=7.8, fill="#8F3F6F")

    # Compact legend in top-left of Panel a1
    svg.rect(ax + 8, ay + 6, 178, 42, fill=BG_WHITE, stroke=GRID_LIGHT, stroke_width=0.8, rx=3, opacity=0.95)
    svg.circle(ax + 18, ay + 18, 4.2, fill=OI_BLUE, stroke="none")
    svg.text(ax + 26, ay + 21, "HopfV5 (Exact D4 + CTC)", size=7.9, weight="bold", fill=OI_BLUE)
    svg.square(ax + 18, ay + 34, 3.8, fill=OI_ORANGE, stroke="none")
    svg.text(ax + 26, ay + 37, "RoPE-2D   ", size=7.9, fill="#B37400")
    svg.diamond(ax + 84, ay + 34, 4.2, fill=OI_PURPLE, stroke="none")
    svg.text(ax + 92, ay + 37, "IsoFlopResNet", size=7.9, fill="#8F3F6F")

    # =========================================================================
    # PANEL B: Official Edax 4.7 (L1 -> L21) + Egaroucid 7.x L15 Elo Ladder
    # =========================================================================
    bx, by, bw, bh = 534, 66, 404, 378
    svg.text(bx - 34, by - 14, "b", size=14.5, weight="bold", fill=INK_DARK)
    svg.text(bx - 14, by - 14, "Official Paired XOT Gauntlets (Edax 4.7 & Egaroucid 7.x)", size=11.0, weight="bold", fill=INK_DARK)
    svg.rect(bx, by, bw, bh, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    # Discrete X categories: L1, L3, L5, L8, L10, L12, L15, L18, L21, Ega-L15
    cats = ["L1", "L3", "L5", "L8", "L10", "L12", "L15", "L18", "L21", "Ega15"]
    elo_min, elo_max = -760.0, 760.0

    def px_b(idx: float) -> float:
        return bx + 22 + (idx / (len(cats) - 1)) * (bw - 44)

    def py_b(elo: float) -> float:
        t = (elo - elo_min) / (elo_max - elo_min)
        return by + bh - 16 - t * (bh - 32)

    # Horizontal grid + bold 0 Elo parity line
    for et in [-600, -400, -200, 0, 200, 400, 600]:
        yy = py_b(et)
        if et == 0:
            svg.line(bx, yy, bx + bw, yy, stroke=INK_MID, stroke_width=1.3, dash="5,3")
            svg.text(bx + 8, yy - 6, "50% Parity (0 Elo)", size=7.8, weight="bold", fill=INK_MID, anchor="start")
        else:
            svg.line(bx, yy, bx + bw, yy, stroke=GRID_LIGHT, stroke_width=0.75, dash="3,3")
        svg.text(bx - 6, yy + 3.2, f"{et:+d}" if et != 0 else "0", size=8.5, fill=INK_MID, anchor="end")

    # Separator line before Ega15
    sep_x = (px_b(8) + px_b(9)) / 2.0
    svg.line(sep_x, by + 6, sep_x, by + bh - 6, stroke=GRID_LIGHT, stroke_width=1.1, dash="3,2")

    for i, c in enumerate(cats):
        xx = px_b(i)
        svg.text(xx, by + bh + 15, c, size=8.4, weight="bold" if i >= 6 else "normal", fill=OI_GREEN if i == 9 else INK_DARK, anchor="middle")
    svg.text(bx + bw / 2, by + bh + 33, "Official Opponent Level (60 Paired Unseen XOT Games / Match)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle")
    svg.text(bx - 46, by + bh / 2, "Paired XOT Elo vs Opponent (95% CI)", size=9.2, weight="bold", fill=INK_DARK, anchor="middle", rotate=-90)

    # Series 1: Stage-1 HopfV5-Pruned (73.5K)
    s1 = [(0, 416.6, 299.8, 721.0), (1, 133.6, 46.1, 241.5), (2, -223.3, -368.3, -126.0), (4, -708.3, -833.1, -514.0)]
    svg.polyline([(px_b(i), py_b(e)) for i, e, _, _ in s1], stroke=INK_LIGHT, stroke_width=1.7, dash="4,3")
    for i, e, lo, hi in s1:
        x = px_b(i)
        svg.line(x, py_b(max(elo_min + 10, lo)), x, py_b(min(elo_max - 10, hi)), stroke=INK_LIGHT, stroke_width=1.2)
        svg.circle(x, py_b(e), 3.8, fill=INK_LIGHT, stroke=BG_WHITE, stroke_width=1.0)

    # Series 2: Stage-2 HopfV5-Heavy (425K, 0 RL)
    s2 = [
        (0, 708.3, 514.0, 750.0), (1, 381.7, 272.0, 621.3), (2, 223.3, 144.1, 330.8),
        (3, 120.4, 59.0, 190.1), (4, 5.8, -61.1, 73.1), (5, -11.6, -56.0, 32.4), (6, -17.4, -65.3, 29.9),
    ]
    svg.polyline([(px_b(i), py_b(e)) for i, e, _, _ in s2], stroke=OI_SKY, stroke_width=2.1)
    for i, e, lo, hi in s2:
        x = px_b(i)
        svg.line(x, py_b(lo), x, py_b(hi), stroke=OI_SKY, stroke_width=1.3, opacity=0.85)
        svg.circle(x, py_b(e), 4.3, fill=OI_SKY, stroke=BG_WHITE, stroke_width=1.1)

    # Series 3: Tier-3 HopfV5-XL (1.75M, 4096s, 22e YBWC)
    s3 = [
        (6, 107.54, 51.45, 169.70, "+108"),
        (7, 88.74, 26.37, 157.33, "+89"),
        (8, -11.59, -63.74, 40.05, "-12"),
    ]
    svg.polyline([(px_b(i), py_b(e)) for i, e, _, _, _ in s3], stroke=OI_BLUE, stroke_width=2.8)
    for i, e, lo, hi, lbl in s3:
        x = px_b(i)
        svg.line(x, py_b(lo), x, py_b(hi), stroke=OI_BLUE, stroke_width=1.8)
        svg.line(x - 3.5, py_b(lo), x + 3.5, py_b(lo), stroke=OI_BLUE, stroke_width=1.5)
        svg.line(x - 3.5, py_b(hi), x + 3.5, py_b(hi), stroke=OI_BLUE, stroke_width=1.5)
        svg.circle(x, py_b(e), 5.8, fill=OI_BLUE, stroke=BG_WHITE, stroke_width=1.6)
        dy_l = -14 if e > 0 else 22
        svg.text(x, py_b(hi if e > 0 else lo) + (dy_l + 6 if e > 0 else 12), lbl, size=8.4, weight="bold", fill=OI_BLUE, anchor="middle")

    # Pure-Neural e0 vs Edax-L15 (hollow blue circle shifted slightly right at L15)
    xe0, ye0 = px_b(6) + 12, py_b(23.2)
    svg.line(xe0, py_b(-22.3), xe0, py_b(69.5), stroke=OI_VERMILLION, stroke_width=1.3, dash="2,2")
    svg.circle(xe0, ye0, 4.6, fill=BG_WHITE, stroke=OI_VERMILLION, stroke_width=1.8)
    svg.text(xe0 + 6, ye0 + 18, "e0 pure:+23", size=7.6, weight="bold", fill=OI_VERMILLION)

    # Egaroucid 7.x L15 (-nobook, t=8) green diamond
    xeg, yeg = px_b(9), py_b(34.86)
    svg.line(xeg, py_b(-22.78), xeg, py_b(94.49), stroke=OI_GREEN, stroke_width=1.8)
    svg.line(xeg - 3.5, py_b(-22.78), xeg + 3.5, py_b(-22.78), stroke=OI_GREEN, stroke_width=1.5)
    svg.line(xeg - 3.5, py_b(94.49), xeg + 3.5, py_b(94.49), stroke=OI_GREEN, stroke_width=1.5)
    svg.diamond(xeg, yeg, 6.4, fill=OI_GREEN, stroke=BG_WHITE, stroke_width=1.5)
    svg.text(xeg, py_b(94.49) - 7, "+35", size=8.4, weight="bold", fill=OI_GREEN, anchor="middle")

    # Legend box top-right of Panel B (wide open space above +250 Elo!)
    lx = bx + bw - 222
    ly = by + 10
    svg.rect(lx, ly, 212, 92, fill=BG_WHITE, stroke=GRID_LIGHT, stroke_width=0.9, rx=4, opacity=0.96)
    leg_y = ly + 15
    svg.circle(lx + 12, leg_y, 4.8, fill=OI_BLUE, stroke="none")
    svg.text(lx + 22, leg_y + 3, "Tier-3 HopfV5-XL (1.75M, 4096s, e22)", size=7.8, weight="bold", fill=OI_BLUE)
    svg.diamond(lx + 12, leg_y + 18, 5.0, fill=OI_GREEN, stroke="none")
    svg.text(lx + 22, leg_y + 21, "vs Egaroucid 7.x L15 (-nobook, t=8)", size=7.8, weight="bold", fill=OI_GREEN)
    svg.circle(lx + 12, leg_y + 36, 4.0, fill=BG_WHITE, stroke=OI_VERMILLION, stroke_width=1.6)
    svg.text(lx + 22, leg_y + 39, "HopfV5-XL Pure Neural (e0, 0 solver)", size=7.8, fill=OI_VERMILLION)
    svg.circle(lx + 12, leg_y + 54, 4.0, fill=OI_SKY, stroke="none")
    svg.text(lx + 22, leg_y + 57, "Stage-2 Heavy (425K, 0 RL)", size=7.8, fill=OI_SKY)
    svg.circle(lx + 12, leg_y + 72, 3.6, fill=INK_LIGHT, stroke="none")
    svg.text(lx + 22, leg_y + 75, "Stage-1 Pruned (73.5K)", size=7.8, fill=INK_MID)

    # =========================================================================
    # PANEL C: Zero-Leakage Norm-Preserving Causal Quadrature Knock-Out (59.8K L17)
    # =========================================================================
    cx, cy, cw, ch = 1002, 66, 374, 378
    svg.text(cx - 34, cy - 14, "c", size=14.5, weight="bold", fill=INK_DARK)
    svg.text(cx - 14, cy - 14, "Norm-Matched Causal Quadrature Audit (59.8K L17)", size=11.0, weight="bold", fill=INK_DARK)
    svg.rect(cx, cy, cw, ch, fill=BG_PANEL, stroke=GRID_LIGHT, stroke_width=1.0, rx=4)

    # Horizontal grouped bar chart (much cleaner labels than rotated vertical ticks!)
    # Bars from top to bottom: Matched-L1 Ctrl, Clamp Re>=0, Act-Norm Im=0, Raw Im=0, Broken Limit (eta->0)
    interventions = [
        ("Matched-L1 Ctrl", 0.000, 0.0003, "#9FB3C8"),
        ("Clamp Re(W) >= 0", 0.0028, 0.0011, "#7B8794"),
        ("Act-Norm Im=0*", 0.2339, 0.4783, OI_VERMILLION),
        ("Raw Im(W) = 0", 0.2716, 0.5035, OI_ORANGE),
        ("Broken Limit (η→0)", 1.3540, 1.8718, OI_BLUE),
    ]
    x_val_max = 2.15
    left_pad = 108
    bar_area_x = cx + left_pad
    bar_area_w = cw - left_pad - 18

    def px_c(val: float) -> float:
        return bar_area_x + (val / x_val_max) * bar_area_w

    # Vertical grid lines
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        xx = px_c(tv)
        svg.line(xx, cy + 16, xx, cy + ch - 70, stroke=GRID_LIGHT, stroke_width=0.8, dash="3,3" if tv > 0 else "")
        svg.text(xx, cy + ch - 54, f"+{tv:.1f}" if tv > 0 else "0.0", size=8.4, fill=INK_MID, anchor="middle")
    svg.text(cx + cw / 2, cy + ch - 36, "L17 MAE Degradation (Δ discs; higher = stronger causal reliance)", size=8.1, weight="bold", fill=INK_DARK, anchor="middle")

    row_top = cy + 26
    row_step = 56
    bar_h = 16

    for idx, (lbl, d_xl, d_hv, accent) in enumerate(interventions):
        ry = row_top + idx * row_step
        is_key = (idx == 2)
        if is_key:
            svg.rect(cx + 6, ry - 6, cw - 12, bar_h * 2 + 16, fill="#FFF5F0", stroke=OI_VERMILLION, stroke_width=1.0, rx=4)

        svg.text(bar_area_x - 8, ry + bar_h + 2, lbl, size=8.8, weight="bold" if is_key else "normal", fill=OI_VERMILLION if is_key else INK_DARK, anchor="end")

        # Bar 1: HopfV5-XL (top bar, solid blue or vermillion for Act-Norm)
        w_xl = max(2.0, (d_xl / x_val_max) * bar_area_w)
        col_xl = OI_VERMILLION if is_key else OI_BLUE
        svg.rect(bar_area_x, ry, w_xl, bar_h, fill=col_xl, rx=2)
        lbl_xl = f"+{d_xl:.3f}d (86%)" if is_key else f"+{d_xl:.3f}d" if d_xl < 0.05 else f"+{d_xl:.2f}d"
        svg.text(bar_area_x + w_xl + 5, ry + 11.5, f"XL: {lbl_xl}", size=7.8, weight="bold" if is_key else "normal", fill=col_xl)

        # Bar 2: HopfV5-Heavy (bottom bar, sky / muted orange)
        w_hv = max(2.0, (d_hv / x_val_max) * bar_area_w)
        col_hv = "#E67E22" if is_key else OI_SKY
        svg.rect(bar_area_x, ry + bar_h + 3, w_hv, bar_h, fill=col_hv, rx=2)
        lbl_hv = f"+{d_hv:.3f}d (95%)" if is_key else f"+{d_hv:.3f}d" if d_hv < 0.05 else f"+{d_hv:.2f}d"
        svg.text(bar_area_x + w_hv + 5, ry + bar_h + 14.5, f"Hv: {lbl_hv}", size=7.8, weight="bold" if is_key else "normal", fill="#B35900" if is_key else OI_BLUE)

    # Bottom takeaway callout banner in Panel C
    svg.rect(cx + 10, cy + ch - 26, cw - 20, 20, fill="#EAF4FA", stroke=OI_BLUE, stroke_width=0.9, rx=3)
    svg.text(
        cx + cw / 2, cy + ch - 13,
        "*Exact ||m_out||₂ = ||m_intact||₂ retains 86.1% (XL) / 95.0% (Heavy) collapse (p < 10⁻²⁷⁰)",
        size=7.7, weight="bold", fill=OI_BLUE, anchor="middle",
    )

    # Global footer caption note
    svg.text(
        24, H - 10,
        "All Tier-3 XL metrics verified on 100% D4-canonical zero-overlap val_l17_59k (59,796) & val_l11_50k (50,364); exact paired XOT Elo with 10,000-resample 95% CIs.",
        size=8.4, fill=INK_MID,
    )

    svg.save(out_svg)


def render_pdf_via_edge(svg_path: Path, pdf_path: Path, w: int = 1400, h: int = 515) -> None:
    html_path = svg_path.with_suffix(".html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_content = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {w}px {h}px; margin: 0; }}"
        f"html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; overflow: hidden; background: #fff; }}"
        f"svg {{ display: block; width: {w}px; height: {h}px; }}"
        f"</style></head><body>{svg_text}</body></html>"
    )
    html_path.write_text(html_content, encoding="utf-8")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    cmd = [
        str(edge),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    html_path.unlink(missing_ok=True)


if __name__ == "__main__":
    out_svg = ROOT / "docs/figures/fig5_scaling_edax_and_causal.svg"
    out_pdf = ROOT / "docs/figures/fig5_scaling_edax_and_causal.pdf"
    render_fig5_v2(out_svg)
    render_pdf_via_edge(out_svg, out_pdf, w=1400, h=515)
    print(f"[Fig 5 v2 DONE] -> {out_svg} & {out_pdf}")
