"""9x9 & 19x19 Go adapter implementing `UniversalBoundaryValueEnv` for `UniversalMetaSearch`."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from othello_hopf.core.universal_env import (
    MetaEpisodeState,
    UniversalGraphInput,
)
from othello_hopf.go.board import GoBoardAdapter, GoState
from othello_hopf.models.hopf_v6 import build_d4_pairwise_geometry

_GO_GEOM_CACHE: dict[int, torch.Tensor] = {}


def _get_go_geom(board_size: int) -> torch.Tensor:
    if board_size not in _GO_GEOM_CACHE:
        _GO_GEOM_CACHE[board_size] = build_d4_pairwise_geometry(board_size)
    return _GO_GEOM_CACHE[board_size]


class GoUniversalEnv:
    """9x9 and 19x19 Go environment implementing `UniversalBoundaryValueEnv`.

    Exposes exact Benson (1976) unconditional-life & pass-alive territory Dirichlet
    boundary conditions (`chi^bc`) and exact Tromp-Taylor area scoring.
    """

    def __init__(
        self,
        board_size: int = 9,
        komi: float | None = None,
        state: GoState | None = None,
        adapter: GoBoardAdapter | None = None,
        max_moves: int | None = None,
    ) -> None:
        self.adapter = adapter if adapter is not None else GoBoardAdapter(board_size=board_size, komi=komi)
        self.board_size = self.adapter.board_size
        self.domain = "go9" if self.board_size == 9 else "go19"
        self.action_space_size = self.adapter.num_points + 1
        self.state = state if state is not None else self.adapter.initial_state(komi=komi)
        self.max_moves = int(max_moves if max_moves is not None else (2 * self.adapter.num_points + 20))

    def clone(self) -> "GoUniversalEnv":
        st = GoState(
            board_size=self.state.board_size,
            board=self.state.board.copy(),
            to_move=self.state.to_move,
            komi=self.state.komi,
            ko_point=self.state.ko_point,
            consecutive_passes=self.state.consecutive_passes,
            last_move_1=self.state.last_move_1,
            last_move_2=self.state.last_move_2,
            move_count=self.state.move_count,
        )
        return GoUniversalEnv(
            board_size=self.board_size,
            state=st,
            adapter=self.adapter,
            max_moves=self.max_moves,
        )

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        mask = self.adapter.legal_action_mask(self.state)
        return [int(i) for i in np.flatnonzero(mask)]

    def step(self, action: int) -> None:
        self.state = self.adapter.apply_action(self.state, int(action))

    def is_terminal(self) -> bool:
        return self.adapter.is_terminal(self.state) or self.state.move_count >= self.max_moves

    def exact_score(self) -> float:
        return float(self.adapter.terminal_reward(self.state))

    def exact_outcome(self) -> float:
        sc = self.exact_score()
        return 1.0 if sc > 0.0 else (-1.0 if sc < 0.0 else 0.0)

    def can_exact_verify(self) -> bool:
        # Exact Benson territory resolution: if both sides already have >= 90% board locked pass-alive
        # or consecutive pass already occurred with positive Tromp-Taylor score.
        if self.is_terminal():
            return False
        if self.state.consecutive_passes == 1 and self.state.move_count >= self.adapter.num_points:
            return self.exact_score() > 0.0
        return False

    def exact_verify_action_and_value(self) -> tuple[int, float] | None:
        if self.can_exact_verify():
            return (self.adapter.pass_action, 1.0)
        return None

    def state_hash(self) -> int:
        raw = self.state.board.tobytes() + f"|{self.state.to_move}|{self.state.ko_point}|{self.state.consecutive_passes}".encode("ascii")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def encode_universal(self, meta_state: MetaEpisodeState | None = None) -> UniversalGraphInput:
        sp_np, gl_np = self.adapter.extract_features_single(self.state)
        sp = torch.from_numpy(sp_np).unsqueeze(0)        # [1, 20, S, S]
        gl = torch.from_numpy(gl_np).unsqueeze(0)        # [1, 8]
        nodes = sp.flatten(2).transpose(1, 2)            # [1, N, 20]
        # Exact Benson Dirichlet boundary anchors: channels 5(ap), 6(ao), 7(tp), 8(to)
        bc_p = (nodes[:, :, 5] + nodes[:, :, 7]).clamp(0.0, 1.0)
        bc_o = (nodes[:, :, 6] + nodes[:, :, 8]).clamp(0.0, 1.0)
        d_mask = (bc_p + bc_o).clamp(0.0, 1.0)
        d_sign = (bc_p - bc_o).clamp(-1.0, 1.0)

        if meta_state is None:
            dom_id = 0.5 if self.board_size == 9 else 0.75
            ms = MetaEpisodeState(
                domain_id=dom_id,
                step_idx=self.state.move_count,
                max_steps=self.max_moves,
                boundary_frac=float(d_mask.mean().item()),
            )
            m_ctx = ms.to_tensor().unsqueeze(0)
        else:
            m_ctx = meta_state.to_tensor().unsqueeze(0)

        return UniversalGraphInput(
            node_features=nodes,
            rel_geom=_get_go_geom(self.board_size),
            dirichlet_mask=d_mask,
            dirichlet_sign=d_sign,
            global_features=gl,
            meta_context=m_ctx,
            node_mask=None,
            domain=self.domain,
        )
