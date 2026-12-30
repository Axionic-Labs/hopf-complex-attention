"""8x8 Othello adapter implementing `UniversalBoundaryValueEnv` for `UniversalMetaSearch`."""

from __future__ import annotations

import hashlib
import math

import torch

from othello_hopf.core.universal_env import (
    MetaEpisodeState,
    UniversalGraphInput,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_single
from othello_hopf.models.hopf_v6 import build_d4_pairwise_geometry

_OTHELLO_GEOM_CACHE: torch.Tensor | None = None


def _get_othello_geom() -> torch.Tensor:
    global _OTHELLO_GEOM_CACHE
    if _OTHELLO_GEOM_CACHE is None:
        _OTHELLO_GEOM_CACHE = build_d4_pairwise_geometry(8)
    return _OTHELLO_GEOM_CACHE


class OthelloUniversalEnv:
    """8x8 Othello environment implementing `UniversalBoundaryValueEnv`.

    Exposes exact 4-axis stable-disc Dirichlet boundary conditions (`chi^bc`) and
    exact C++20 endgame verifier authority (`exact_empties_threshold`).
    """

    domain: str = "othello"
    action_space_size: int = 65

    def __init__(
        self,
        P: int | None = None,
        O: int | None = None,
        exact_empties_threshold: int = 16,
        wdl_empties_threshold: int = 24,
        step_count: int = 0,
    ) -> None:
        if P is None or O is None:
            P, O = bb.INITIAL_P, bb.INITIAL_O
        self.P = int(P) & bb.MASK64
        self.O = int(O) & bb.MASK64
        self.exact_empties_threshold = int(exact_empties_threshold)
        self.wdl_empties_threshold = int(wdl_empties_threshold)
        self.step_count = int(step_count)

    def clone(self) -> "OthelloUniversalEnv":
        return OthelloUniversalEnv(
            P=self.P,
            O=self.O,
            exact_empties_threshold=self.exact_empties_threshold,
            wdl_empties_threshold=self.wdl_empties_threshold,
            step_count=self.step_count,
        )

    def empties(self) -> int:
        return 64 - bb.popcount(self.P | self.O)

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        m = bb.legal_moves(self.P, self.O)
        if m == 0:
            return [64]
        acts: list[int] = []
        tmp = m
        while tmp:
            lsb = tmp & -tmp
            acts.append(lsb.bit_length() - 1)
            tmp ^= lsb
        return acts

    def step(self, action: int) -> None:
        if action == 64:
            self.P, self.O = self.O, self.P
        else:
            self.P, self.O = bb.apply_move(self.P, self.O, int(action))
        self.step_count += 1

    def is_terminal(self) -> bool:
        return bb.is_terminal(self.P, self.O)

    def exact_outcome(self) -> float:
        diff = float(bb.terminal_score(self.P, self.O))
        if diff > 0:
            return 1.0
        if diff < 0:
            return -1.0
        return 0.0

    def exact_disc_diff(self) -> float:
        return float(bb.terminal_score(self.P, self.O))

    def can_exact_verify(self) -> bool:
        return (not self.is_terminal()) and (self.empties() <= max(self.exact_empties_threshold, self.wdl_empties_threshold))

    def exact_verify_action_and_value(self) -> tuple[int, float] | None:
        if not self.can_exact_verify():
            return None
        try:
            emp = self.empties()
            if emp <= self.exact_empties_threshold:
                sq, sc, _ = bb.exact_best_move_mt(self.P, self.O)
                mv = 64 if sq < 0 else int(sq)
                val = 1.0 if sc > 0 else (-1.0 if sc < 0 else 0.0)
                return mv, float(val)
            if emp <= self.wdl_empties_threshold:
                mv, wdl, _ = bb.solve_wdl_best_move(self.P, self.O)
                return int(mv), float(wdl)
        except Exception:
            return None
        return None

    def state_hash(self) -> int:
        raw = f"{self.P:016x}:{self.O:016x}".encode("ascii")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def encode_universal(self, meta_state: MetaEpisodeState | None = None) -> UniversalGraphInput:
        sp_np, gl_np = extract_features_single(self.P, self.O)
        sp = torch.from_numpy(sp_np).unsqueeze(0)        # [1, 15, 8, 8]
        gl = torch.from_numpy(gl_np).unsqueeze(0)        # [1, 6]
        nodes = sp.flatten(2).transpose(1, 2)            # [1, 64, 15]
        bc_p = nodes[:, :, 5]
        bc_o = nodes[:, :, 6]
        d_mask = (bc_p + bc_o).clamp(0.0, 1.0)
        d_sign = (bc_p - bc_o).clamp(-1.0, 1.0)

        if meta_state is None:
            ms = MetaEpisodeState(
                domain_id=0.0,
                step_idx=self.step_count,
                max_steps=64,
                boundary_frac=float(d_mask.mean().item()),
            )
            m_ctx = ms.to_tensor().unsqueeze(0)
        else:
            m_ctx = meta_state.to_tensor().unsqueeze(0)

        return UniversalGraphInput(
            node_features=nodes,
            rel_geom=_get_othello_geom(),
            dirichlet_mask=d_mask,
            dirichlet_sign=d_sign,
            global_features=gl,
            meta_context=m_ctx,
            node_mask=None,
            domain=self.domain,
        )
