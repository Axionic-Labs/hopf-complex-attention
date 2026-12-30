"""Local Interactive Web Arena: HopfV5-XL (Ex20+WDL24) vs. Official Egaroucid 7.8.2 SIMD.

Zero-dependency Python `ThreadingHTTPServer` serving a live dark-glass research showcase UI
at http://localhost:8765 featuring:
  - Live AI-vs-AI matches: HopfV5-XL (4x H100 RL Champion, RTX 4050 GPU + Ex20+WDL24 YBWC)
    vs. Official Egaroucid 7.8.2 SIMD (selectable L5..L21, -nobook)
  - Live Human-vs-HopfV5-XL and Human-vs-Egaroucid interactive play
  - Standard 4-disc OR Balanced 8-ply XOT randomized openings
  - Live on-board Physics Overlays:
      * Exact 4-axis Dirichlet Boundary Conditions (chi^bc stable discs)
      * HopfV5-XL Policy Prior Heatmap on legal moves
      * Live SVG Disc-Advantage Evaluation Curve + WDL Probability Bar
      * Real-time Ex20 / WDL24 Exact Endgame Proof badges & ms/move clock telemetry
  - Clickable move history scrubbing to inspect any ply of the game

Usage:
  .venv\\Scripts\\python.exe scripts/egaroucid_arena_server.py --port 8765
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

import torch
import torch.nn.functional as F

from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_single
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
from othello_hopf.models.hopf_v5_xl import build_hopf_v5_tier
from othello_hopf.search.championship_othello import (
    ChampionshipOthelloConfig,
    ChampionshipOthelloPlayer,
)
from othello_hopf.search.edax_bridge import EgaroucidPlayer, find_egaroucid_binary


def _bitboard_to_list(mask: int) -> list[int]:
    out: list[int] = []
    m = int(mask) & bb.MASK64
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def _board_cells_abs(P: int, O: int, side_to_move: int) -> tuple[list[int], list[int]]:
    """Return (cells[64] in {0, 1=Black, -1=White}, stable_abs[64] in {0, 1=Black, -1=White})."""
    sp_p, sp_o = bb.compute_stable_discs(P, O)
    black_bb, white_bb = (P, O) if side_to_move == 1 else (O, P)
    stb_b, stb_w = (sp_p, sp_o) if side_to_move == 1 else (sp_o, sp_p)

    cells = [0] * 64
    stable = [0] * 64
    for sq in range(64):
        bit = 1 << sq
        if black_bb & bit:
            cells[sq] = 1
        elif white_bb & bit:
            cells[sq] = -1
        if stb_b & bit:
            stable[sq] = 1
        elif stb_w & bit:
            stable[sq] = -1
    return cells, stable


@dataclass
class ArenaState:
    P: int = bb.INITIAL_P
    O: int = bb.INITIAL_O
    side_to_move: int = 1  # +1 = Black, -1 = White
    mode: str = "ai_vs_ai"  # "ai_vs_ai" | "human_vs_hopf" | "human_vs_egaroucid"
    hopf_color: int = 1     # +1 = Black, -1 = White (in human_vs_*, AI color = -human_color)
    human_color: int = 1
    egaroucid_level: int = 15
    hopf_sims: int = 512
    use_exact_wdl: bool = True
    opening_type: str = "xot"  # "xot" | "standard"
    opening_label: str = "Standard 4-Disc"
    history: list[dict[str, Any]] = field(default_factory=list)
    hopf_total_ms: float = 0.0
    hopf_moves: int = 0
    eg_total_ms: float = 0.0
    eg_moves: int = 0
    match_id: int = 1


class ArenaEngineManager:
    """Thread-safe controller managing HopfV5-XL (CUDA), Egaroucid 7.8.2 SIMD, and live game state."""

    def __init__(self, ckpt_path: str | Path, device: str = "auto") -> None:
        self.lock = threading.Lock()
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
        )
        self.ckpt_path = Path(ckpt_path)
        # Avoid multi-minute Windows NVRTC TorchScript fusion recompilations per MCTS wave size
        if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
            torch._C._jit_override_can_fuse_on_gpu(False)
        print(f"[Arena] Loading HopfV5-XL from {self.ckpt_path} onto {self.device} ...", flush=True)
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("ema_state", ckpt.get("state_dict", ckpt.get("model_state", ckpt)))
        raw_model = build_hopf_v5_tier("xl")
        raw_model.load_state_dict(state_dict, strict=True)
        self.model = optimize_hopf_v5_for_inference(raw_model).to(self.device).eval()

        self.eg_bin = find_egaroucid_binary()
        print(f"[Arena] Discovered Egaroucid binary: {self.eg_bin}", flush=True)

        self._hopf_player: ChampionshipOthelloPlayer | None = None
        self._hopf_cfg_key: tuple[int, bool] | None = None
        self._eg_player: EgaroucidPlayer | None = None
        self._eg_level_loaded: int | None = None

        self._rng = random.Random(2026)
        self.state = ArenaState()
        self.new_game(
            mode="ai_vs_ai",
            hopf_color=1,
            egaroucid_level=15,
            hopf_sims=512,
            use_exact_wdl=True,
            opening_type="xot",
        )

    def _get_hopf_player(self, sims: int, use_exact_wdl: bool) -> ChampionshipOthelloPlayer:
        key = (int(sims), bool(use_exact_wdl))
        if self._hopf_player is None or self._hopf_cfg_key != key:
            cfg = ChampionshipOthelloConfig(
                num_simulations=int(sims),
                batch_leaves=32,
                exact_root_empties=20 if use_exact_wdl else 0,
                wdl_root_empties=24 if use_exact_wdl else 0,
                exact_leaf_empties=12 if use_exact_wdl else 0,
                exact_threads=8,
                wdl_time_cap_ms=350.0,
                base_time_ms=0.0,
                use_cuda_graph=False,  # Avoid Windows WDDM CUDAGraph capture stalls under shared GPU load
                use_triton_opt=False,  # Already folded once via optimize_hopf_v5_for_inference at startup
            )
            self._hopf_player = ChampionshipOthelloPlayer(
                self.model, config=cfg, device=self.device, name=f"HopfV5-XL({sims}s)"
            )
            self._hopf_cfg_key = key
        return self._hopf_player

    def _get_egaroucid_player(self, level: int) -> EgaroucidPlayer:
        lvl = max(1, min(21, int(level)))
        if self._eg_player is None or self._eg_level_loaded != lvl:
            if self._eg_player is not None:
                try:
                    self._eg_player.close()
                except Exception:
                    pass
            self._eg_player = EgaroucidPlayer(
                level=lvl,
                egaroucid_bin=self.eg_bin,
                threads=4,
                use_book=False,
                name=f"Egaroucid 7.8.2 L{lvl}",
            )
            self._eg_level_loaded = lvl
        return self._eg_player

    @torch.no_grad()
    def _eval_hopf_probe(self, P: int, O: int, side_to_move: int) -> dict[str, Any]:
        """Fast 1-pass neural readout for UI telemetry (disc diff from Black's view, WDL, legal policy heatmap)."""
        sp_np, gl_np = extract_features_single(P, O)
        xs = torch.from_numpy(sp_np).unsqueeze(0).to(self.device)
        xg = torch.from_numpy(gl_np).unsqueeze(0).to(self.device)
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(self.device.type == "cuda")):
            out = self.model(xs, xg)
        disc_stm = float(out.disc_diff[0].float().item())
        wdl_stm = F.softmax(out.wdl_logits[0].float(), dim=-1).cpu().tolist()  # [L, D, W] for STM
        # Convert to Black's canonical perspective for consistent UI charts!
        disc_black = disc_stm if side_to_move == 1 else -disc_stm
        if side_to_move == 1:
            p_black_win, p_draw, p_white_win = wdl_stm[2], wdl_stm[1], wdl_stm[0]
        else:
            p_black_win, p_draw, p_white_win = wdl_stm[0], wdl_stm[1], wdl_stm[2]

        legal = _bitboard_to_list(bb.legal_moves(P, O))
        policy_map: dict[str, float] = {}
        if legal:
            logits = out.policy_logits[0].float().cpu()
            leg_t = torch.tensor(legal, dtype=torch.long)
            probs = F.softmax(logits.index_select(0, leg_t), dim=-1).tolist()
            for sq, pr in zip(legal, probs):
                policy_map[str(sq)] = round(float(pr), 4)

        return {
            "disc_black": round(disc_black, 2),
            "p_black_win": round(float(p_black_win), 4),
            "p_draw": round(float(p_draw), 4),
            "p_white_win": round(float(p_white_win), 4),
            "policy_map": policy_map,
        }

    def _snapshot(
        self,
        *,
        last_move: int = -2,
        actor: str = "Opening",
        elapsed_ms: float = 0.0,
        source_badge: str = "INIT",
        note: str = "",
    ) -> dict[str, Any]:
        s = self.state
        cells, stable = _board_cells_abs(s.P, s.O, s.side_to_move)
        b_cnt = sum(1 for c in cells if c == 1)
        w_cnt = sum(1 for c in cells if c == -1)
        b_stb = sum(1 for x in stable if x == 1)
        w_stb = sum(1 for x in stable if x == -1)
        empties = 64 - (b_cnt + w_cnt)
        terminal = bb.is_terminal(s.P, s.O)
        legal = [] if terminal else _bitboard_to_list(bb.legal_moves(s.P, s.O))

        probe = self._eval_hopf_probe(s.P, s.O, s.side_to_move)
        if terminal:
            final_b = bb.terminal_score(s.P, s.O) * s.side_to_move
            probe["disc_black"] = float(final_b)
            probe["p_black_win"] = 1.0 if final_b > 0 else 0.0
            probe["p_draw"] = 1.0 if final_b == 0 else 0.0
            probe["p_white_win"] = 1.0 if final_b < 0 else 0.0
            probe["policy_map"] = {}

        return {
            "ply": len(s.history),
            "cells": cells,
            "stable": stable,
            "black_count": b_cnt,
            "white_count": w_cnt,
            "black_stable": b_stb,
            "white_stable": w_stb,
            "empties": empties,
            "side_to_move": s.side_to_move,
            "legal_moves": legal,
            "must_pass": (not terminal) and (len(legal) == 0),
            "terminal": terminal,
            "last_move": last_move,
            "last_move_str": "PASS" if last_move == -1 else (bb.sq_to_str(last_move) if last_move >= 0 else "-"),
            "actor": actor,
            "elapsed_ms": round(float(elapsed_ms), 1),
            "source_badge": source_badge,
            "note": note,
            "eval": probe,
        }

    def _who_plays_color(self, color: int) -> str:
        s = self.state
        if s.mode == "ai_vs_ai":
            return "hopf" if color == s.hopf_color else "egaroucid"
        if s.mode == "human_vs_hopf":
            return "human" if color == s.human_color else "hopf"
        return "human" if color == s.human_color else "egaroucid"

    def _full_payload(self) -> dict[str, Any]:
        s = self.state
        cur = s.history[-1]
        b_actor = self._who_plays_color(1)
        w_actor = self._who_plays_color(-1)

        def _label(a: str) -> str:
            if a == "hopf":
                return f"HopfV5-XL ({s.hopf_sims}s)"
            if a == "egaroucid":
                return f"Egaroucid 7.8.2 L{s.egaroucid_level}"
            return "Human"

        winner = None
        final_diff_black = None
        if cur["terminal"]:
            final_diff_black = int(bb.terminal_score(s.P, s.O) * s.side_to_move)
            winner = "Black" if final_diff_black > 0 else ("White" if final_diff_black < 0 else "Draw")

        return {
            "match_id": s.match_id,
            "mode": s.mode,
            "hopf_color": s.hopf_color,
            "human_color": s.human_color,
            "egaroucid_level": s.egaroucid_level,
            "egaroucid_available": self.eg_bin is not None,
            "hopf_sims": s.hopf_sims,
            "use_exact_wdl": s.use_exact_wdl,
            "opening_type": s.opening_type,
            "opening_label": s.opening_label,
            "black_name": _label(b_actor),
            "white_name": _label(w_actor),
            "black_type": b_actor,
            "white_type": w_actor,
            "next_actor": None if cur["terminal"] else self._who_plays_color(s.side_to_move),
            "device": str(self.device),
            "hopf_avg_ms": round(s.hopf_total_ms / max(1, s.hopf_moves), 1),
            "eg_avg_ms": round(s.eg_total_ms / max(1, s.eg_moves), 1),
            "winner": winner,
            "final_diff_black": final_diff_black,
            "current": cur,
            "history": s.history,
        }

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return self._full_payload()

    def new_game(
        self,
        *,
        mode: str = "ai_vs_ai",
        hopf_color: int = 1,
        human_color: int = 1,
        egaroucid_level: int = 15,
        hopf_sims: int = 512,
        use_exact_wdl: bool = True,
        opening_type: str = "xot",
    ) -> dict[str, Any]:
        with self.lock:
            mid = self.state.match_id + 1
            P, O = bb.INITIAL_P, bb.INITIAL_O
            stm = 1
            op_label = "Standard 4-Disc"
            history: list[dict[str, Any]] = []

            self.state = ArenaState(
                P=P,
                O=O,
                side_to_move=stm,
                mode=mode,
                hopf_color=1 if int(hopf_color) >= 0 else -1,
                human_color=1 if int(human_color) >= 0 else -1,
                egaroucid_level=max(1, min(21, int(egaroucid_level))),
                hopf_sims=max(32, min(4096, int(hopf_sims))),
                use_exact_wdl=bool(use_exact_wdl),
                opening_type=opening_type,
                opening_label=op_label,
                history=history,
                match_id=mid,
            )

            if opening_type == "xot":
                seed = self._rng.randint(1, 10**6)
                ops = generate_balanced_xot_openings(num_openings=1, ply=8, seed=seed, eval_depth=2, max_abs_eval=3.0)
                if not ops:
                    ops = generate_balanced_xot_openings(num_openings=1, ply=8, seed=seed + 77, eval_depth=0)
                op = ops[0]
                self.state.P = op.P
                self.state.O = op.O
                # Determine side_to_move after 8 plies (could include passes, infer cleanly from ply parity)
                self.state.side_to_move = 1
                self.state.opening_label = f"Balanced XOT #{seed % 10000} (8-ply, 52e)"
            else:
                self.state.opening_label = "Standard 4-Disc Opening (60e)"

            self.state.history.append(
                self._snapshot(last_move=-2, actor="Opening", source_badge="START", note=self.state.opening_label)
            )
            return self._full_payload()

    def _apply_move_locked(self, sq: int, actor_label: str, elapsed_ms: float, source_badge: str, note: str = "") -> None:
        s = self.state
        if sq < 0:
            # Pass
            s.P, s.O = s.O, s.P
            s.side_to_move = -s.side_to_move
        else:
            s.P, s.O = bb.apply_move(s.P, s.O, sq)
            s.side_to_move = -s.side_to_move
        s.history.append(
            self._snapshot(
                last_move=sq,
                actor=actor_label,
                elapsed_ms=elapsed_ms,
                source_badge=source_badge,
                note=note,
            )
        )

    def play_human_move(self, sq: int) -> dict[str, Any]:
        with self.lock:
            s = self.state
            if bb.is_terminal(s.P, s.O):
                return self._full_payload()
            if self._who_plays_color(s.side_to_move) != "human":
                raise ValueError("It is not Human's turn.")
            legal = _bitboard_to_list(bb.legal_moves(s.P, s.O))
            if not legal:
                if sq != -1:
                    raise ValueError("No legal squares — must pass (-1).")
            elif sq not in legal:
                raise ValueError(f"Illegal square {sq}.")
            self._apply_move_locked(sq, "Human", 0.0, "HUMAN")
            return self._full_payload()

    def step_ai_move(self) -> dict[str, Any]:
        with self.lock:
            s = self.state
            if bb.is_terminal(s.P, s.O):
                return self._full_payload()
            actor = self._who_plays_color(s.side_to_move)
            if actor == "human":
                return self._full_payload()

            legal = _bitboard_to_list(bb.legal_moves(s.P, s.O))
            if not legal:
                lbl = "HopfV5-XL" if actor == "hopf" else f"Egaroucid L{s.egaroucid_level}"
                self._apply_move_locked(-1, lbl, 0.0, "PASS", "Forced pass")
                return self._full_payload()

            t0 = time.perf_counter()
            if actor == "hopf":
                player = self._get_hopf_player(s.hopf_sims, s.use_exact_wdl)
                before_ex = player.stats.exact_root_hits
                before_wdl = player.stats.wdl_root_hits
                before_forced = player.stats.forced_moves
                sq = player.select_move(s.P, s.O)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[Arena] HopfV5-XL ({s.hopf_sims}s) -> {bb.sq_to_str(sq)} ({dt_ms:.1f} ms)", flush=True)
                s.hopf_total_ms += dt_ms
                s.hopf_moves += 1

                if player.stats.exact_root_hits > before_ex:
                    badge = "EXACT 20e SOLVED"
                    note = "C++20 8T YBWC exact endgame proof"
                elif player.stats.wdl_root_hits > before_wdl:
                    badge = "WDL24 PROVEN"
                    note = "Zero-window WDL24 YBWC proof"
                elif player.stats.forced_moves > before_forced:
                    badge = "FORCED"
                    note = "Single legal move"
                else:
                    badge = f"HOPF MCTS ({s.hopf_sims}s)"
                    note = f"Complex-phase PUCT on {self.device}"
                self._apply_move_locked(sq, "HopfV5-XL", dt_ms, badge, note)
            else:
                if self.eg_bin is None:
                    raise RuntimeError("Egaroucid binary not found on this machine.")
                eg = self._get_egaroucid_player(s.egaroucid_level)
                sq = eg.select_move(s.P, s.O)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[Arena] Egaroucid L{s.egaroucid_level} -> {bb.sq_to_str(sq)} ({dt_ms:.1f} ms)", flush=True)
                s.eg_total_ms += dt_ms
                s.eg_moves += 1
                self._apply_move_locked(
                    sq,
                    f"Egaroucid L{s.egaroucid_level}",
                    dt_ms,
                    f"EGAROUCID L{s.egaroucid_level}",
                    "Official Egaroucid 7.8.2 SIMD (-nobook)",
                )
            return self._full_payload()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Axionic Labs — HopfV5-XL vs. Egaroucid 7.8.2 Live Arena</title>
<style>
  :root {
    --bg: #080c14;
    --panel: rgba(16, 23, 37, 0.88);
    --border: rgba(94, 134, 196, 0.22);
    --text: #e6edf7;
    --muted: #8fa3bf;
    --accent: #38bdf8;
    --emerald: #10b981;
    --gold: #f59e0b;
    --rose: #f43f5e;
    --felt-1: #0e5a39;
    --felt-2: #0a462c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at 18% 12%, #13213c 0%, #080c14 55%, #05070c 100%);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 26px;
    border-bottom: 1px solid var(--border);
    background: rgba(8, 12, 20, 0.82);
    backdrop-filter: blur(12px);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-orb {
    width: 34px; height: 34px; border-radius: 50%;
    background: conic-gradient(from 40deg, #38bdf8, #818cf8, #10b981, #38bdf8);
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.45);
  }
  .brand h1 { margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: 0.01em; }
  .brand .sub { font-size: 0.78rem; color: var(--muted); }
  .paper-pill {
    font-size: 0.76rem;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #6ee7b7;
    font-weight: 600;
  }
  .layout {
    max-width: 1400px;
    margin: 0 auto;
    padding: 20px 24px 36px;
    display: grid;
    grid-template-columns: 310px minmax(470px, 560px) 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 1180px) {
    .layout { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.38);
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  label.field {
    display: block;
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 10px;
  }
  label.field span { display: block; margin-bottom: 4px; font-weight: 600; color: #c7d6ec; }
  select, button {
    font-family: inherit;
    border-radius: 9px;
    border: 1px solid var(--border);
    background: #0d1424;
    color: var(--text);
    padding: 8px 10px;
    font-size: 0.84rem;
    width: 100%;
    outline: none;
  }
  select:focus { border-color: var(--accent); }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
  button {
    cursor: pointer;
    font-weight: 600;
    transition: transform 0.08s ease, background 0.15s ease, border-color 0.15s ease;
  }
  button:hover:not(:disabled) { border-color: var(--accent); background: #14223b; }
  button:active:not(:disabled) { transform: scale(0.98); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary {
    background: linear-gradient(135deg, #0284c7, #2563eb);
    border-color: rgba(56, 189, 248, 0.6);
    color: #fff;
  }
  button.primary:hover:not(:disabled) { background: linear-gradient(135deg, #0ea5e9, #3b82f6); }
  button.emerald {
    background: linear-gradient(135deg, #059669, #10b981);
    border-color: rgba(52, 211, 153, 0.55);
    color: #032217;
  }
  button.warn {
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(245, 158, 11, 0.5);
    color: #fcd34d;
  }
  .toggle-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 0;
    border-top: 1px solid rgba(255,255,255,0.06);
    font-size: 0.82rem;
  }
  .toggle-row input { width: auto; accent-color: var(--accent); transform: scale(1.1); }

  /* Scoreboard & Board */
  .scoreboard {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 10px;
    align-items: center;
    margin-bottom: 12px;
  }
  .player-box {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    border-radius: 11px;
    background: rgba(9, 14, 24, 0.85);
    border: 1px solid var(--border);
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .player-box.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.22);
  }
  .player-box.right { flex-direction: row-reverse; text-align: right; }
  .p-disc {
    width: 28px; height: 28px; border-radius: 50%; flex-shrink: 0;
    box-shadow: inset 0 2px 4px rgba(255,255,255,0.25), 0 3px 8px rgba(0,0,0,0.6);
  }
  .p-disc.black { background: radial-gradient(circle at 35% 30%, #475569, #0f172a 65%, #020617); }
  .p-disc.white { background: radial-gradient(circle at 35% 30%, #ffffff, #e2e8f0 68%, #94a3b8); }
  .p-name { font-size: 0.83rem; font-weight: 700; line-height: 1.2; }
  .p-meta { font-size: 0.72rem; color: var(--muted); }
  .p-score { font-size: 1.45rem; font-weight: 800; margin-left: auto; font-variant-numeric: tabular-nums; }
  .player-box.right .p-score { margin-left: 0; margin-right: auto; }
  .vs-pill {
    font-size: 0.72rem; font-weight: 700; color: var(--muted);
    padding: 4px 8px; border-radius: 8px; background: rgba(255,255,255,0.04);
  }

  .board-wrap {
    background: linear-gradient(145deg, #1b2434, #0d1421);
    padding: 14px 16px 16px 12px;
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 18px 42px rgba(0,0,0,0.55);
  }
  .col-labels {
    display: grid;
    grid-template-columns: 20px repeat(8, 1fr);
    margin-bottom: 4px;
    font-size: 0.72rem;
    color: #8ea6c7;
    text-align: center;
    font-weight: 600;
  }
  .board-body {
    display: grid;
    grid-template-columns: 20px 1fr;
    gap: 4px;
    align-items: stretch;
  }
  .row-labels {
    display: grid;
    grid-template-rows: repeat(8, 1fr);
    font-size: 0.72rem;
    color: #8ea6c7;
    font-weight: 600;
    align-items: center;
    text-align: center;
  }
  .board-grid {
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    aspect-ratio: 1 / 1;
    border-radius: 8px;
    overflow: hidden;
    border: 2px solid #072919;
    background: #072919;
    gap: 2px;
  }
  .cell {
    position: relative;
    background: radial-gradient(circle at 35% 30%, var(--felt-1), var(--felt-2));
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }
  .cell.clickable { cursor: pointer; }
  .cell.clickable:hover { filter: brightness(1.18); }
  .cell.last-move::after {
    content: "";
    position: absolute;
    inset: 2px;
    border: 2px solid rgba(56, 189, 248, 0.92);
    border-radius: 5px;
    pointer-events: none;
    box-shadow: inset 0 0 10px rgba(56, 189, 248, 0.35);
  }
  .disc {
    width: 80%;
    height: 80%;
    border-radius: 50%;
    position: relative;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.55), inset 0 2px 3px rgba(255,255,255,0.22);
  }
  .disc.black { background: radial-gradient(circle at 32% 28%, #4b5563, #111827 58%, #020617); }
  .disc.white { background: radial-gradient(circle at 32% 28%, #ffffff, #e2e8f0 62%, #94a3b8); }
  .disc.stable-bc {
    box-shadow: 0 0 0 2.5px rgba(245, 158, 11, 0.92), 0 0 12px rgba(245, 158, 11, 0.55), 0 4px 10px rgba(0,0,0,0.55);
  }
  .disc.stable-bc::after {
    content: "";
    position: absolute;
    width: 22%;
    height: 22%;
    top: 39%;
    left: 39%;
    border-radius: 50%;
    background: rgba(245, 158, 11, 0.85);
  }
  .legal-dot {
    width: 24%;
    height: 24%;
    border-radius: 50%;
    background: rgba(226, 232, 240, 0.32);
    border: 1.5px solid rgba(255, 255, 255, 0.45);
  }
  .policy-glow {
    position: absolute;
    inset: 3px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.68rem;
    font-weight: 800;
    color: #e0f2fe;
    text-shadow: 0 1px 3px rgba(0,0,0,0.9);
    pointer-events: none;
  }

  .status-strip {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    background: rgba(8, 13, 24, 0.82);
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.82rem;
  }
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    background: rgba(56, 189, 248, 0.16);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .badge.exact { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.48); }
  .badge.wdl { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border-color: rgba(245, 158, 11, 0.48); }
  .badge.eg { background: rgba(244, 63, 94, 0.16); color: #fda4af; border-color: rgba(244, 63, 94, 0.4); }

  /* WDL & Telemetry */
  .wdl-bar {
    height: 18px;
    border-radius: 9px;
    overflow: hidden;
    display: flex;
    border: 1px solid var(--border);
    background: #0d1424;
    margin: 8px 0 6px;
  }
  .wdl-b { background: linear-gradient(90deg, #1e293b, #38bdf8); transition: width 0.25s ease; }
  .wdl-d { background: #64748b; transition: width 0.25s ease; }
  .wdl-w { background: linear-gradient(90deg, #cbd5e1, #f8fafc); transition: width 0.25s ease; }
  .wdl-labels { display: flex; justify-content: space-between; font-size: 0.74rem; color: var(--muted); font-variant-numeric: tabular-nums; }
  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
  .kpi {
    background: rgba(8, 13, 24, 0.72);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 9px 10px;
  }
  .kpi .k-lbl { font-size: 0.71rem; color: var(--muted); }
  .kpi .k-val { font-size: 1.06rem; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }

  #evalChart {
    width: 100%;
    height: 145px;
    background: rgba(6, 10, 18, 0.72);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    margin-top: 8px;
  }
  .moves-list {
    margin-top: 10px;
    max-height: 235px;
    overflow-y: auto;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    background: rgba(6, 10, 18, 0.72);
  }
  .mv-row {
    display: grid;
    grid-template-columns: 34px 52px 1fr 58px 54px;
    gap: 6px;
    padding: 6px 10px;
    font-size: 0.76rem;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    cursor: pointer;
    align-items: center;
    font-variant-numeric: tabular-nums;
  }
  .mv-row:hover { background: rgba(56, 189, 248, 0.1); }
  .mv-row.selected { background: rgba(56, 189, 248, 0.2); border-left: 3px solid var(--accent); }
  .legend {
    display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.73rem; color: var(--muted); margin-top: 10px;
  }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-orb"></div>
    <div>
      <h1>HopfV5-XL vs. Egaroucid 7.8.2 — Live Boundary-Value Arena</h1>
      <div class="sub">Axionic Labs &middot; Dihedral-Equivariant Complex-Phase Transformer (1.75M params) + Ex20/WDL24 YBWC</div>
    </div>
  </div>
  <div class="paper-pill" id="devicePill">4× H100 Paper Result: 28–10–22 (+34.9 Elo) vs Egaroucid-L15</div>
</header>

<div class="layout">
  <!-- LEFT: MATCH CONTROLS -->
  <div class="card">
    <h2>Match Setup</h2>
    <label class="field"><span>Arena Mode</span>
      <select id="modeSel">
        <option value="ai_vs_ai" selected>AI vs AI: HopfV5-XL vs Egaroucid 7.8.2</option>
        <option value="human_vs_hopf">Play Human vs HopfV5-XL</option>
        <option value="human_vs_egaroucid">Play Human vs Egaroucid 7.8.2</option>
      </select>
    </label>
    <label class="field"><span>HopfV5-XL / Human Plays</span>
      <select id="colorSel">
        <option value="1" selected>Black (Moves First)</option>
        <option value="-1">White (Moves Second)</option>
      </select>
    </label>
    <label class="field"><span>Opening Protocol</span>
      <select id="openingSel">
        <option value="xot" selected>Balanced XOT (8-ply Tournament)</option>
        <option value="standard">Standard 4-Disc Opening</option>
      </select>
    </label>
    <label class="field"><span>Egaroucid 7.8.2 Level (-nobook, 4T)</span>
      <select id="egLevelSel">
        <option value="5">Level 5 (Fast Club)</option>
        <option value="10">Level 10 (Strong Expert)</option>
        <option value="12">Level 12 (Master)</option>
        <option value="15" selected>Level 15 (Grandmaster — Paper)</option>
        <option value="18">Level 18 (Super-Grandmaster)</option>
        <option value="21">Level 21 (Deep Tournament)</option>
      </select>
    </label>
    <label class="field"><span>HopfV5-XL PUCT Simulations</span>
      <select id="simsSel">
        <option value="128">128 sims (Ultra-fast)</option>
        <option value="512" selected>512 sims (Fast Showcase)</option>
        <option value="1024">1024 sims (Strong)</option>
        <option value="2048">2048 sims (Deep)</option>
        <option value="4096">4096 sims (Paper Championship)</option>
      </select>
    </label>

    <div class="toggle-row">
      <span>Enable C++20 Ex20 + WDL24 Solver</span>
      <input type="checkbox" id="exactChk" checked />
    </div>
    <div class="toggle-row">
      <span>Show Dirichlet Stability (&chi;<sup>bc</sup>)</span>
      <input type="checkbox" id="bcChk" checked onchange="render()" />
    </div>
    <div class="toggle-row">
      <span>Show HopfV5 Policy Heatmap</span>
      <input type="checkbox" id="polChk" checked onchange="render()" />
    </div>

    <div style="margin-top: 12px;">
      <button class="primary" onclick="startNewGame()">New Match</button>
      <div class="btn-row">
        <button class="emerald" id="autoBtn" onclick="toggleAutoPlay()">&#9654; Auto-Play</button>
        <button id="stepBtn" onclick="stepOnce()">Step 1 Move</button>
      </div>
      <div class="btn-row">
        <button onclick="scrub(-1)">&larr; Prev Ply</button>
        <button onclick="scrub(1)">Next Ply &rarr;</button>
      </div>
    </div>

    <div class="legend">
      <span><i style="background:#f59e0b;"></i>Dirichlet &chi;<sup>bc</sup> Stable Disc</span>
      <span><i style="background:#38bdf8;"></i>HopfV5 Policy Prior %</span>
    </div>
  </div>

  <!-- CENTER: LIVE BOARD -->
  <div>
    <div class="scoreboard">
      <div class="player-box" id="blackBox">
        <div class="p-disc black"></div>
        <div>
          <div class="p-name" id="blackName">HopfV5-XL</div>
          <div class="p-meta" id="blackMeta">Stable: 0</div>
        </div>
        <div class="p-score" id="blackScore">2</div>
      </div>
      <div class="vs-pill" id="emptiesPill">52e</div>
      <div class="player-box right" id="whiteBox">
        <div class="p-disc white"></div>
        <div>
          <div class="p-name" id="whiteName">Egaroucid 7.8.2</div>
          <div class="p-meta" id="whiteMeta">Stable: 0</div>
        </div>
        <div class="p-score" id="whiteScore">2</div>
      </div>
    </div>

    <div class="board-wrap">
      <div class="col-labels">
        <div></div><div>a</div><div>b</div><div>c</div><div>d</div><div>e</div><div>f</div><div>g</div><div>h</div>
      </div>
      <div class="board-body">
        <div class="row-labels">
          <div>1</div><div>2</div><div>3</div><div>4</div><div>5</div><div>6</div><div>7</div><div>8</div>
        </div>
        <div class="board-grid" id="boardGrid"></div>
      </div>
    </div>

    <div class="status-strip">
      <div id="statusText">Ready — click Auto-Play or Step 1 Move.</div>
      <span class="badge" id="sourceBadge">START</span>
    </div>
  </div>

  <!-- RIGHT: PHYSICS & EVALUATION TELEMETRY -->
  <div class="card">
    <h2>Live HopfV5-XL Evaluation <span id="plyTag" style="color:var(--accent);">Ply 0</span></h2>
    <div class="wdl-bar">
      <div class="wdl-b" id="wdlB" style="width:45%"></div>
      <div class="wdl-d" id="wdlD" style="width:10%"></div>
      <div class="wdl-w" id="wdlW" style="width:45%"></div>
    </div>
    <div class="wdl-labels">
      <span id="wdlBLbl">Black 45%</span>
      <span id="wdlDLbl">Draw 10%</span>
      <span id="wdlWLbl">White 45%</span>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-lbl">Hopf Pred Disc Diff (Black)</div>
        <div class="k-val" id="kpiDisc">+0.00</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Dirichlet &chi;<sup>bc</sup> Stable (B / W)</div>
        <div class="k-val" id="kpiStable">0 / 0</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">HopfV5-XL Avg Clock</div>
        <div class="k-val" id="kpiHopfMs">0 ms</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Egaroucid Avg Clock</div>
        <div class="k-val" id="kpiEgMs">0 ms</div>
      </div>
    </div>

    <h2 style="margin-top:16px;">Disc-Advantage Trajectory (Black View)</h2>
    <svg id="evalChart" viewBox="0 0 360 145" preserveAspectRatio="none"></svg>

    <h2 style="margin-top:16px;">Move Transcript <span style="font-weight:400;text-transform:none;">(click any ply to inspect)</span></h2>
    <div class="moves-list" id="movesList"></div>
  </div>
</div>

<script>
let DATA = null;
let viewPly = null; // null => live latest ply
let autoPlaying = false;
let busy = false;

async function api(path, body = null) {
  const opts = body ? {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  } : { method: "GET" };
  const res = await fetch(path, opts);
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || "Request failed");
  return json;
}

async function init() {
  DATA = await api("/api/state");
  viewPly = null;
  render();
}

async function startNewGame() {
  autoPlaying = false;
  updateAutoBtn();
  if (busy) return;
  busy = true;
  setStatus("Initializing match & loading opening...");
  try {
    const color = parseInt(document.getElementById("colorSel").value, 10);
    DATA = await api("/api/new_game", {
      mode: document.getElementById("modeSel").value,
      hopf_color: color,
      human_color: color,
      egaroucid_level: parseInt(document.getElementById("egLevelSel").value, 10),
      hopf_sims: parseInt(document.getElementById("simsSel").value, 10),
      use_exact_wdl: document.getElementById("exactChk").checked,
      opening_type: document.getElementById("openingSel").value,
    });
    viewPly = null;
    render();
    if (DATA.mode !== "ai_vs_ai" && DATA.next_actor !== "human" && !DATA.current.terminal) {
      busy = false;
      await stepOnce();
      return;
    }
  } catch (e) {
    setStatus("Error: " + e.message);
  } finally {
    busy = false;
  }
}

function updateAutoBtn() {
  const btn = document.getElementById("autoBtn");
  if (autoPlaying) {
    btn.textContent = "⏸ Pause";
    btn.className = "warn";
  } else {
    btn.textContent = "▶ Auto-Play";
    btn.className = "emerald";
  }
}

async function toggleAutoPlay() {
  if (!DATA || DATA.current.terminal) return;
  autoPlaying = !autoPlaying;
  updateAutoBtn();
  if (autoPlaying) {
    viewPly = null;
    runAutoLoop();
  }
}

async function runAutoLoop() {
  while (autoPlaying && DATA && !DATA.current.terminal && DATA.next_actor !== "human") {
    await stepOnce();
    await new Promise(r => setTimeout(r, 120));
  }
  autoPlaying = false;
  updateAutoBtn();
}

async function stepOnce() {
  if (busy || !DATA || DATA.current.terminal) return;
  if (DATA.next_actor === "human") {
    setStatus("Your turn! Click a highlighted legal square on the board.");
    return;
  }
  busy = true;
  document.getElementById("stepBtn").disabled = true;
  const who = DATA.next_actor === "hopf" ? `HopfV5-XL (${DATA.hopf_sims} sims)` : `Egaroucid 7.8.2 L${DATA.egaroucid_level}`;
  setStatus(`Thinking: ${who}...`);
  try {
    DATA = await api("/api/step", {});
    viewPly = null;
    render();
  } catch (e) {
    autoPlaying = false;
    updateAutoBtn();
    setStatus("Error: " + e.message);
  } finally {
    busy = false;
    document.getElementById("stepBtn").disabled = false;
  }
}

async function clickCell(sq) {
  if (busy || !DATA || viewPly !== null) return;
  if (DATA.next_actor !== "human" || DATA.current.terminal) return;
  busy = true;
  try {
    DATA = await api("/api/play", { sq });
    render();
    busy = false;
    if (!DATA.current.terminal && DATA.next_actor !== "human") {
      await stepOnce();
    }
  } catch (e) {
    setStatus("Move error: " + e.message);
    busy = false;
  }
}

function scrub(delta) {
  if (!DATA) return;
  autoPlaying = false;
  updateAutoBtn();
  const maxPly = DATA.history.length - 1;
  const cur = viewPly === null ? maxPly : viewPly;
  const next = Math.max(0, Math.min(maxPly, cur + delta));
  viewPly = (next === maxPly) ? null : next;
  render();
}

function selectPly(p) {
  autoPlaying = false;
  updateAutoBtn();
  viewPly = (p === DATA.history.length - 1) ? null : p;
  render();
}

function setStatus(txt) {
  document.getElementById("statusText").textContent = txt;
}

function renderEvalChart(history, activePly) {
  const svg = document.getElementById("evalChart");
  const W = 360, H = 145, padX = 10, padY = 12;
  const midY = H / 2;
  let html = `<line x1="0" y1="${midY}" x2="${W}" y2="${midY}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="4,4"/>`;
  html += `<text x="6" y="14" fill="#7dd3fc" font-size="9">+64 Black</text>`;
  html += `<text x="6" y="${H - 5}" fill="#cbd5e1" font-size="9">-64 White</text>`;

  if (history.length > 0) {
    const n = Math.max(1, history.length - 1);
    const pts = history.map((h, i) => {
      const x = padX + (i / n) * (W - 2 * padX);
      const v = Math.max(-64, Math.min(64, h.eval.disc_black));
      const y = midY - (v / 64) * (midY - padY);
      return [x, y];
    });
    const poly = pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const area = `${padX},${midY} ${poly} ${pts[pts.length - 1][0].toFixed(1)},${midY}`;
    html += `<polygon points="${area}" fill="rgba(56,189,248,0.14)"/>`;
    html += `<polyline points="${poly}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round"/>`;
    const ap = pts[Math.min(activePly, pts.length - 1)];
    html += `<circle cx="${ap[0].toFixed(1)}" cy="${ap[1].toFixed(1)}" r="4.2" fill="#f59e0b" stroke="#080c14" stroke-width="1.5"/>`;
  }
  svg.innerHTML = html;
}

function render() {
  if (!DATA) return;
  const maxPly = DATA.history.length - 1;
  const plyIdx = viewPly === null ? maxPly : Math.min(viewPly, maxPly);
  const snap = DATA.history[plyIdx];
  const isLive = (viewPly === null);

  document.getElementById("blackName").textContent = DATA.black_name;
  document.getElementById("whiteName").textContent = DATA.white_name;
  document.getElementById("blackScore").textContent = snap.black_count;
  document.getElementById("whiteScore").textContent = snap.white_count;
  document.getElementById("blackMeta").textContent = `Stable χᵇᶜ: ${snap.black_stable}`;
  document.getElementById("whiteMeta").textContent = `Stable χᵇᶜ: ${snap.white_stable}`;
  document.getElementById("emptiesPill").textContent = snap.terminal ? "FINAL" : `${snap.empties}e`;

  document.getElementById("blackBox").classList.toggle("active", !snap.terminal && snap.side_to_move === 1);
  document.getElementById("whiteBox").classList.toggle("active", !snap.terminal && snap.side_to_move === -1);
  document.getElementById("plyTag").textContent = isLive ? `Ply ${plyIdx} (Live)` : `Ply ${plyIdx} / ${maxPly} (Inspect)`;

  // Board
  const showBC = document.getElementById("bcChk").checked;
  const showPol = document.getElementById("polChk").checked;
  const legalSet = new Set(snap.legal_moves);
  const humanTurn = isLive && !snap.terminal && DATA.next_actor === "human";
  const grid = document.getElementById("boardGrid");
  grid.innerHTML = "";

  for (let sq = 0; sq < 64; sq++) {
    const cell = document.createElement("div");
    cell.className = "cell";
    if (sq === snap.last_move) cell.classList.add("last-move");
    const c = snap.cells[sq];
    if (c !== 0) {
      const d = document.createElement("div");
      d.className = "disc " + (c === 1 ? "black" : "white");
      if (showBC && snap.stable[sq] !== 0) d.classList.add("stable-bc");
      cell.appendChild(d);
    } else if (legalSet.has(sq)) {
      if (humanTurn) {
        cell.classList.add("clickable");
        cell.onclick = () => clickCell(sq);
      }
      const p = snap.eval.policy_map[String(sq)] || 0;
      if (showPol && p > 0.01) {
        const g = document.createElement("div");
        g.className = "policy-glow";
        const alpha = Math.min(0.75, 0.14 + p * 0.95);
        g.style.background = `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
        g.style.border = `1px solid rgba(125, 211, 252, ${Math.min(0.9, alpha + 0.2).toFixed(2)})`;
        g.textContent = `${Math.round(p * 100)}%`;
        cell.appendChild(g);
      } else {
        const dot = document.createElement("div");
        dot.className = "legal-dot";
        cell.appendChild(dot);
      }
    }
    grid.appendChild(cell);
  }

  // WDL & KPIs
  const pb = Math.round(snap.eval.p_black_win * 100);
  const pd = Math.round(snap.eval.p_draw * 100);
  const pw = Math.max(0, 100 - pb - pd);
  document.getElementById("wdlB").style.width = pb + "%";
  document.getElementById("wdlD").style.width = pd + "%";
  document.getElementById("wdlW").style.width = pw + "%";
  document.getElementById("wdlBLbl").textContent = `Black ${pb}%`;
  document.getElementById("wdlDLbl").textContent = `Draw ${pd}%`;
  document.getElementById("wdlWLbl").textContent = `White ${pw}%`;

  const dd = snap.eval.disc_black;
  const kDisc = document.getElementById("kpiDisc");
  kDisc.textContent = (dd >= 0 ? "+" : "") + dd.toFixed(2) + "d";
  kDisc.style.color = dd > 0.5 ? "#38bdf8" : (dd < -0.5 ? "#f8fafc" : "#94a3b8");
  document.getElementById("kpiStable").textContent = `${snap.black_stable} / ${snap.white_stable}`;
  document.getElementById("kpiHopfMs").textContent = `${DATA.hopf_avg_ms} ms`;
  document.getElementById("kpiEgMs").textContent = `${DATA.eg_avg_ms} ms`;

  // Badge & Status
  const badge = document.getElementById("sourceBadge");
  badge.textContent = snap.source_badge;
  badge.className = "badge";
  if (snap.source_badge.includes("EXACT")) badge.classList.add("exact");
  else if (snap.source_badge.includes("WDL")) badge.classList.add("wdl");
  else if (snap.source_badge.includes("EGAROUCID")) badge.classList.add("eg");

  if (snap.terminal && isLive) {
    const sign = DATA.final_diff_black > 0 ? "+" : "";
    setStatus(`Game Over — ${DATA.winner} wins! Final Black diff: ${sign}${DATA.final_diff_black} discs (${snap.black_count}–${snap.white_count})`);
  } else if (!isLive) {
    setStatus(`Inspecting Ply ${plyIdx}: ${snap.actor} played ${snap.last_move_str} (${snap.elapsed_ms} ms)`);
  } else if (snap.must_pass && humanTurn) {
    setStatus("No legal moves — passing automatically...");
    setTimeout(() => clickCell(-1), 400);
  } else if (humanTurn) {
    setStatus(`Your turn (${snap.side_to_move === 1 ? "Black" : "White"}) — click a legal square.`);
  } else {
    setStatus(`Last: ${snap.actor} played ${snap.last_move_str} (${snap.elapsed_ms} ms) • ${snap.note || DATA.opening_label}`);
  }

  renderEvalChart(DATA.history, plyIdx);

  // Transcript
  const ml = document.getElementById("movesList");
  ml.innerHTML = "";
  for (let i = 0; i < DATA.history.length; i++) {
    const h = DATA.history[i];
    const row = document.createElement("div");
    row.className = "mv-row" + (i === plyIdx ? " selected" : "");
    row.onclick = () => selectPly(i);
    const dStr = (h.eval.disc_black >= 0 ? "+" : "") + h.eval.disc_black.toFixed(1);
    row.innerHTML = `
      <span style="color:#64748b">#${i}</span>
      <span style="font-weight:700;color:#e2e8f0">${h.last_move_str}</span>
      <span style="color:#94a3b8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${h.actor}</span>
      <span style="text-align:right;color:${h.eval.disc_black >= 0 ? '#38bdf8' : '#e2e8f0'}">${dStr}d</span>
      <span style="text-align:right;color:#64748b">${h.elapsed_ms > 0 ? Math.round(h.elapsed_ms) + 'ms' : '-'}</span>
    `;
    ml.appendChild(row);
  }
  if (isLive) ml.scrollTop = ml.scrollHeight;
}

init();
</script>
</body>
</html>
"""


def make_handler(manager: ArenaEngineManager):
    class ArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if parsed.path == "/api/state":
                self._send_json(manager.get_state())
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if parsed.path == "/api/new_game":
                    out = manager.new_game(
                        mode=str(body.get("mode", "ai_vs_ai")),
                        hopf_color=int(body.get("hopf_color", 1)),
                        human_color=int(body.get("human_color", 1)),
                        egaroucid_level=int(body.get("egaroucid_level", 15)),
                        hopf_sims=int(body.get("hopf_sims", 512)),
                        use_exact_wdl=bool(body.get("use_exact_wdl", True)),
                        opening_type=str(body.get("opening_type", "xot")),
                    )
                    self._send_json(out)
                    return
                if parsed.path == "/api/step":
                    self._send_json(manager.step_ai_move())
                    return
                if parsed.path == "/api/play":
                    self._send_json(manager.play_human_move(int(body["sq"])))
                    return
                self._send_json({"error": "Unknown endpoint"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return ArenaHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Live Web Arena: HopfV5-XL vs. Egaroucid 7.8.2")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ckpt", type=str, default="runs/tier3_4xh100_6hr/checkpoints/hopf_v5_xl_rl_champion_best.pt")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    mgr = ArenaEngineManager(ckpt_path=args.ckpt, device=args.device)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(mgr))
    print(f"\n[LIVE ARENA READY] Open in browser: http://{args.host}:{args.port}\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if mgr._eg_player is not None:
            mgr._eg_player.close()
        srv.server_close()


if __name__ == "__main__":
    main()
