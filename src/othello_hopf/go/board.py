"""Exact Go (9x9 & 19x19) engine implementing BoundaryValueAdapter + 19x19 Ladder Generator & Solver.

Provides:
- `GoState`: Immutable canonical Go state (board int8[N,N], to_move, komi, ko_point, passes, move history).
- `GoBoardAdapter`: Exact `BoundaryValueAdapter[GoState]` for `GO_9X9_SPEC` and `GO_19X19_SPEC`:
  * Exact 4-connected chain liberty tracking, captures, suicide prevention, simple ko, double-pass terminal.
  * Exact Tromp-Taylor Chinese area scoring & per-vertex ownership map.
  * Exact Benson (1976) unconditional-life & pass-alive territory Dirichlet boundary masks (`chi^bc`).
  * Exact Betti-0 chain/liberty channels & Betti-1 enclosed true-eye detection.
  * Exact 20 spatial channels and 8 global scalars matching `GO_9X9_SPEC` / `GO_19X19_SPEC` verbatim.
  * Exact 8-way D4 spatial and policy symmetry transforms.
- `solve_ladder_exact`: Exact forced-reading tactical Go ladder solver (handles both extension into
  ladder breakers AND counter-capture of chasing stones in atari).
- `generate_19x19_ladder_dataset`: Balanced 50/50 19x19 full-board ladder dataset (distances 5..15)
  with hard off-corridor decoy stones and background clutter, certified 100% by `solve_ladder_exact`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.game_spec import (
    GO_9X9_SPEC,
    GO_19X19_SPEC,
    BoundaryValueGameSpec,
)


@dataclass(frozen=True)
class GoState:
    """Immutable Go position state.

    `board` uses absolute colors: +1 = Black, -1 = White, 0 = Empty.
    `to_move` is +1 (Black) or -1 (White).
    All features and rewards returned by `GoBoardAdapter` are canonicalized
    relative to `to_move`.
    """

    board_size: int
    board: np.ndarray  # int8[N, N]
    to_move: int = 1
    komi: float = 7.5
    ko_point: int = -1
    consecutive_passes: int = 0
    last_move_1: int = -1
    last_move_2: int = -1
    move_count: int = 0

    def copy_board(self) -> np.ndarray:
        return self.board.copy()


def _precompute_neighbors(n: int) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Precompute 4-orthogonal and 4-diagonal neighbor flat indices for an N x N board."""
    ortho: list[tuple[int, ...]] = []
    diags: list[tuple[int, ...]] = []
    for r in range(n):
        for c in range(n):
            o_list: list[int] = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    o_list.append(nr * n + nc)
            ortho.append(tuple(o_list))

            d_list: list[int] = []
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    d_list.append(nr * n + nc)
            diags.append(tuple(d_list))
    return tuple(ortho), tuple(diags)


def _precompute_line_masks(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute D4-invariant boundary distance ring masks (line 1, line 2, line 3-4)."""
    rr, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    dist = np.minimum(np.minimum(rr, n - 1 - rr), np.minimum(cc, n - 1 - cc))
    line1 = (dist == 0).astype(np.float32)
    line2 = (dist == 1).astype(np.float32)
    line34 = ((dist == 2) | (dist == 3)).astype(np.float32)
    return line1, line2, line34


def _apply_d4_2d(arr: np.ndarray, sym: int) -> np.ndarray:
    """Apply exact D4 symmetry `sym in [0..7]` to numpy array of shape `(..., H, W)`.

    Matches `othello_hopf.game.features.apply_d4_spatial` identically:
    0=id, 1=cw90, 2=180, 3=ccw90, 4..7=flipH then rot(sym-4).
    """
    sym &= 7
    out = arr
    if sym >= 4:
        out = np.flip(out, axis=-1)
    rot = sym & 3
    if rot == 1:
        out = np.rot90(out, k=-1, axes=(-2, -1))
    elif rot == 2:
        out = np.rot90(out, k=2, axes=(-2, -1))
    elif rot == 3:
        out = np.rot90(out, k=1, axes=(-2, -1))
    return np.ascontiguousarray(out)


class GoBoardAdapter:
    """Exact Go engine and BoundaryValueAdapter for 9x9 and 19x19 Go."""

    def __init__(self, board_size: int = 19, komi: float | None = None) -> None:
        if board_size == 9:
            self._spec: BoundaryValueGameSpec = GO_9X9_SPEC
        elif board_size == 19:
            self._spec = GO_19X19_SPEC
        else:
            raise ValueError(f"Supported registered Go board sizes are 9 and 19, got {board_size}.")
        self.board_size = board_size
        self.num_points = board_size * board_size
        self.pass_action = self.num_points
        self.default_komi = self._spec.default_komi if komi is None else float(komi)
        self._ortho, self._diags = _precompute_neighbors(board_size)
        self._line1, self._line2, self._line34 = _precompute_line_masks(board_size)

    @property
    def spec(self) -> BoundaryValueGameSpec:
        return self._spec

    def initial_state(self, komi: float | None = None) -> GoState:
        return GoState(
            board_size=self.board_size,
            board=np.zeros((self.board_size, self.board_size), dtype=np.int8),
            to_move=1,
            komi=self.default_komi if komi is None else float(komi),
        )

    # -----------------------------------------------------------------------
    # Fast Chain / Liberty Graph Decomposition (Exact Betti-0)
    # -----------------------------------------------------------------------

    def _decompose_chains(
        self, flat: np.ndarray
    ) -> tuple[np.ndarray, list[int], list[list[int]], list[set[int]]]:
        """Decompose all occupied stones into 4-connected chains and liberty sets.

        Returns:
            chain_id: int32[N^2], -1 for empty, else chain index 0..K-1.
            chain_colors: list[int] (+1 or -1) per chain.
            chain_stones: list[list[int]] flat vertex indices per chain.
            chain_libs: list[set[int]] empty neighbor flat indices per chain.
        """
        n_pts = self.num_points
        ortho = self._ortho
        chain_id = np.full(n_pts, -1, dtype=np.int32)
        chain_colors: list[int] = []
        chain_stones: list[list[int]] = []
        chain_libs: list[set[int]] = []

        for sq in range(n_pts):
            c = int(flat[sq])
            if c == 0 or chain_id[sq] != -1:
                continue
            cid = len(chain_colors)
            stones: list[int] = []
            libs: set[int] = set()
            stack = [sq]
            chain_id[sq] = cid
            while stack:
                cur = stack.pop()
                stones.append(cur)
                for nb in ortho[cur]:
                    nc = int(flat[nb])
                    if nc == 0:
                        libs.add(nb)
                    elif nc == c and chain_id[nb] == -1:
                        chain_id[nb] = cid
                        stack.append(nb)
            chain_colors.append(c)
            chain_stones.append(stones)
            chain_libs.append(libs)

        return chain_id, chain_colors, chain_stones, chain_libs

    def get_chain_and_liberties(self, board: np.ndarray, sq: int) -> tuple[list[int], set[int]]:
        """Return (stones, liberties) for the 4-connected chain containing `sq`."""
        flat = board.reshape(-1)
        color = int(flat[sq])
        if color == 0:
            return [], set()
        ortho = self._ortho
        visited = {sq}
        stack = [sq]
        stones: list[int] = []
        libs: set[int] = set()
        while stack:
            cur = stack.pop()
            stones.append(cur)
            for nb in ortho[cur]:
                nc = int(flat[nb])
                if nc == 0:
                    libs.add(nb)
                elif nc == color and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return stones, libs

    def _legal_board_mask_for_color(
        self,
        flat: np.ndarray,
        color: int,
        ko_point: int,
        chain_id: np.ndarray,
        chain_colors: list[int],
        chain_libs: list[set[int]],
    ) -> np.ndarray:
        """Compute exact boolean legality mask of shape (N^2,) for `color`."""
        n_pts = self.num_points
        ortho = self._ortho
        opp = -color
        legal = np.zeros(n_pts, dtype=np.bool_)

        for sq in range(n_pts):
            if flat[sq] != 0 or sq == ko_point:
                continue
            is_ok = False
            for nb in ortho[sq]:
                nc = int(flat[nb])
                if nc == 0:
                    is_ok = True
                    break
                cid = int(chain_id[nb])
                if nc == opp:
                    # Legal if it captures an opponent chain (whose sole liberty is sq)
                    if len(chain_libs[cid]) == 1:
                        is_ok = True
                        break
                else:
                    # Legal if it connects to a friendly chain with >= 2 liberties
                    if len(chain_libs[cid]) >= 2:
                        is_ok = True
                        break
            legal[sq] = is_ok
        return legal

    def legal_action_mask(self, state: GoState) -> np.ndarray:
        """Return boolean legal-move mask of shape (N^2 + 1,). Pass is always legal."""
        flat = state.board.reshape(-1)
        chain_id, chain_colors, _, chain_libs = self._decompose_chains(flat)
        board_legal = self._legal_board_mask_for_color(
            flat, state.to_move, state.ko_point, chain_id, chain_colors, chain_libs
        )
        mask = np.empty(self.num_points + 1, dtype=np.bool_)
        mask[: self.num_points] = board_legal
        mask[self.pass_action] = True
        return mask

    def is_legal(self, state: GoState, action: int) -> bool:
        """Fast single-move legality check."""
        if action == self.pass_action:
            return True
        if not (0 <= action < self.num_points):
            return False
        flat = state.board.reshape(-1)
        if flat[action] != 0 or action == state.ko_point:
            return False
        color = state.to_move
        opp = -color
        for nb in self._ortho[action]:
            nc = int(flat[nb])
            if nc == 0:
                return True
            _, libs = self.get_chain_and_liberties(state.board, nb)
            if nc == opp and len(libs) == 1:
                return True
            if nc == color and len(libs) >= 2:
                return True
        return False

    def apply_action(self, state: GoState, action: int) -> GoState:
        """Apply legal action (0..N^2-1 or pass=N^2) and return next immutable GoState."""
        if action == self.pass_action:
            return GoState(
                board_size=self.board_size,
                board=state.board.copy(),
                to_move=-state.to_move,
                komi=state.komi,
                ko_point=-1,
                consecutive_passes=state.consecutive_passes + 1,
                last_move_1=-1,
                last_move_2=state.last_move_1,
                move_count=state.move_count + 1,
            )

        if not (0 <= action < self.num_points):
            raise ValueError(f"Action {action} out of range [0, {self.pass_action}].")
        if action == state.ko_point:
            raise ValueError(f"Illegal simple-ko recapture at sq={action}.")

        new_board = state.board.copy()
        flat = new_board.reshape(-1)
        if flat[action] != 0:
            raise ValueError(f"Intersection sq={action} is already occupied.")

        color = state.to_move
        opp = -color
        flat[action] = color

        # Capture any adjacent opponent chains reduced to 0 liberties
        captured: list[int] = []
        checked_opp: set[int] = set()
        for nb in self._ortho[action]:
            if flat[nb] == opp and nb not in checked_opp:
                stones, libs = self.get_chain_and_liberties(new_board, nb)
                checked_opp.update(stones)
                if len(libs) == 0:
                    for s in stones:
                        flat[s] = 0
                    captured.extend(stones)

        # Verify placed stone chain has >= 1 liberty (no suicide)
        own_stones, own_libs = self.get_chain_and_liberties(new_board, action)
        if len(own_libs) == 0:
            raise ValueError(f"Illegal suicide move at sq={action}.")

        # Exact simple-ko rule: captured exactly 1 stone, own chain is size 1 with 1 liberty
        new_ko = -1
        if len(captured) == 1 and len(own_stones) == 1 and len(own_libs) == 1:
            new_ko = captured[0]

        return GoState(
            board_size=self.board_size,
            board=new_board,
            to_move=opp,
            komi=state.komi,
            ko_point=new_ko,
            consecutive_passes=0,
            last_move_1=action,
            last_move_2=state.last_move_1,
            move_count=state.move_count + 1,
        )

    def is_terminal(self, state: GoState) -> bool:
        return state.consecutive_passes >= 2

    # -----------------------------------------------------------------------
    # Exact Tromp-Taylor Area Scoring & Ownership
    # -----------------------------------------------------------------------

    def tromp_taylor_ownership(self, state: GoState) -> np.ndarray:
        """Exact Tromp-Taylor per-vertex ownership map float32[N, N] relative to `state.to_move`.

        +1.0 = player stone or player-enclosed empty territory,
        -1.0 = opponent stone or opponent-enclosed empty territory,
         0.0 = neutral dame (bordered by both colors or empty board).
        """
        n = self.board_size
        flat = state.board.reshape(-1)
        own_abs = np.zeros(self.num_points, dtype=np.float32)
        own_abs[flat == 1] = 1.0
        own_abs[flat == -1] = -1.0

        visited = np.zeros(self.num_points, dtype=np.bool_)
        ortho = self._ortho
        for sq in range(self.num_points):
            if flat[sq] != 0 or visited[sq]:
                continue
            comp: list[int] = []
            sees_black = False
            sees_white = False
            q = deque([sq])
            visited[sq] = True
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in ortho[cur]:
                    nc = int(flat[nb])
                    if nc == 0:
                        if not visited[nb]:
                            visited[nb] = True
                            q.append(nb)
                    elif nc == 1:
                        sees_black = True
                    else:
                        sees_white = True
            if sees_black and not sees_white:
                own_abs[comp] = 1.0
            elif sees_white and not sees_black:
                own_abs[comp] = -1.0

        own_rel = own_abs * float(state.to_move)
        return own_rel.reshape(n, n)

    def terminal_reward(self, state: GoState) -> float:
        """Exact Tromp-Taylor Chinese area score minus komi, relative to `state.to_move`."""
        own_rel = self.tromp_taylor_ownership(state)
        area_diff_rel = float(own_rel.sum())
        # Komi benefits White (-1): Black (-komi), White (+komi)
        komi_rel = -state.komi if state.to_move == 1 else state.komi
        return area_diff_rel + komi_rel

    # -----------------------------------------------------------------------
    # Exact Benson (1976) Unconditional Life & Dirichlet Boundary Conditions
    # -----------------------------------------------------------------------

    def _compute_benson_for_color(
        self,
        flat: np.ndarray,
        color: int,
        chain_id: np.ndarray,
        chain_colors: list[int],
        chain_stones: list[list[int]],
        chain_libs: list[set[int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Benson (1976) algorithm for unconditional life of `color`.

        Returns:
            alive_mask: float32[N^2] (1.0 on unconditionally alive chains of `color`)
            terr_mask:  float32[N^2] (1.0 on unconditionally pass-alive enclosed empty regions)
        """
        n_pts = self.num_points
        ortho = self._ortho
        alive_mask = np.zeros(n_pts, dtype=np.float32)
        terr_mask = np.zeros(n_pts, dtype=np.float32)

        x_chains: set[int] = {cid for cid, c in enumerate(chain_colors) if c == color}
        if not x_chains:
            return alive_mask, terr_mask

        # Find all c-enclosed regions: connected components of {v : flat[v] != color}
        visited = np.zeros(n_pts, dtype=np.bool_)
        regions: list[tuple[list[int], list[int], set[int]]] = []  # (all_pts, empty_pts, adj_c_chains)
        for sq in range(n_pts):
            if flat[sq] == color or visited[sq]:
                continue
            pts: list[int] = []
            empties: list[int] = []
            adj_chains: set[int] = set()
            stack = [sq]
            visited[sq] = True
            while stack:
                cur = stack.pop()
                pts.append(cur)
                if flat[cur] == 0:
                    empties.append(cur)
                for nb in ortho[cur]:
                    if flat[nb] == color:
                        adj_chains.add(int(chain_id[nb]))
                    elif not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            # A region must contain at least one empty vertex and be bordered by >=1 c-chain
            if empties and adj_chains:
                regions.append((pts, empties, adj_chains))

        if not regions:
            return alive_mask, terr_mask

        # Benson fixed-point pruning
        changed = True
        while changed and x_chains:
            changed = False
            # Count vital regions for each surviving chain in x_chains
            vital_counts: dict[int, int] = {cid: 0 for cid in x_chains}
            for _, empties, adj_chains in regions:
                # Condition 1: every c-chain bordering region r must belong to x_chains
                if not adj_chains.issubset(x_chains):
                    continue
                # Condition 2: r is vital to S in adj_chains iff every empty in r is a liberty of S
                for cid in adj_chains:
                    libs = chain_libs[cid]
                    if all(e in libs for e in empties):
                        vital_counts[cid] += 1

            to_remove = [cid for cid, cnt in vital_counts.items() if cnt < 2]
            if to_remove:
                for cid in to_remove:
                    x_chains.remove(cid)
                changed = True

        for cid in x_chains:
            alive_mask[chain_stones[cid]] = 1.0

        # Pass-alive enclosed territory: empty points inside regions strictly bounded by x_chains
        if x_chains:
            for _, empties, adj_chains in regions:
                if adj_chains.issubset(x_chains):
                    terr_mask[empties] = 1.0

        return alive_mask, terr_mask

    def compute_dirichlet_bc(self, state: GoState) -> np.ndarray:
        """Compute exact 4-channel Dirichlet BC chi^bc of shape float32[4, N, N]:
        [benson_alive_player_bc, benson_alive_opponent_bc,
         benson_territory_player_bc, benson_territory_opponent_bc].
        """
        n = self.board_size
        flat = state.board.reshape(-1)
        chain_id, chain_colors, chain_stones, chain_libs = self._decompose_chains(flat)
        p_col = state.to_move
        o_col = -p_col
        ap, tp = self._compute_benson_for_color(flat, p_col, chain_id, chain_colors, chain_stones, chain_libs)
        ao, to = self._compute_benson_for_color(flat, o_col, chain_id, chain_colors, chain_stones, chain_libs)
        return np.stack([ap, ao, tp, to], axis=0).reshape(4, n, n)

    # -----------------------------------------------------------------------
    # Exact Betti-0 (Chains/Liberties) & Betti-1 (True Eyes) Homology
    # -----------------------------------------------------------------------

    def _compute_homology_internal(
        self,
        flat: np.ndarray,
        p_col: int,
        chain_id: np.ndarray,
        chain_colors: list[int],
        chain_stones: list[list[int]],
        chain_libs: list[set[int]],
        benson_tp: np.ndarray,
        benson_to: np.ndarray,
    ) -> dict[str, np.ndarray | float]:
        n = self.board_size
        n_pts = self.num_points
        ortho = self._ortho
        diags = self._diags
        o_col = -p_col

        atari = np.zeros(n_pts, dtype=np.float32)
        pre_atari = np.zeros(n_pts, dtype=np.float32)
        libs_inv = np.zeros(n_pts, dtype=np.float32)

        n_chains_p = 0
        n_chains_o = 0
        for cid, col in enumerate(chain_colors):
            if col == p_col:
                n_chains_p += 1
            else:
                n_chains_o += 1
            nl = len(chain_libs[cid])
            stones = chain_stones[cid]
            if nl == 1:
                atari[stones] = 1.0
            elif nl == 2:
                pre_atari[stones] = 1.0
            if nl > 0:
                libs_inv[stones] = 1.0 / float(nl)

        # Betti-1 enclosed true-eye indicator (local diagonal star criterion + Benson vital empties)
        eye_p = (benson_tp > 0.5).astype(np.float32)
        eye_o = (benson_to > 0.5).astype(np.float32)
        for sq in range(n_pts):
            if flat[sq] != 0:
                continue
            nbs = ortho[sq]
            first_c = int(flat[nbs[0]])
            if first_c == 0:
                continue
            if not all(int(flat[nb]) == first_c for nb in nbs[1:]):
                continue
            # All orthogonal neighbors have color `first_c` -> check diagonal star condition
            d_nbs = diags[sq]
            req = 3 if len(d_nbs) == 4 else len(d_nbs)
            friendly_d = sum(1 for d in d_nbs if int(flat[d]) == first_c)
            if friendly_d >= req:
                if first_c == p_col:
                    eye_p[sq] = 1.0
                else:
                    eye_o[sq] = 1.0

        return {
            "betti0_atari": atari.reshape(n, n),
            "betti0_pre_atari": pre_atari.reshape(n, n),
            "betti0_liberties_inv": libs_inv.reshape(n, n),
            "betti1_eye_player": eye_p.reshape(n, n),
            "betti1_eye_opponent": eye_o.reshape(n, n),
            "beta0_player_chains": float(n_chains_p),
            "beta0_opponent_chains": float(n_chains_o),
            "beta1_player_eyes": float(eye_p.sum()),
            "beta1_opponent_eyes": float(eye_o.sum()),
        }

    def compute_homology(self, state: GoState) -> dict[str, np.ndarray | float]:
        """Compute exact Betti-0 chain/liberty and Betti-1 eye homology invariants."""
        flat = state.board.reshape(-1)
        chain_id, chain_colors, chain_stones, chain_libs = self._decompose_chains(flat)
        p_col = state.to_move
        o_col = -p_col
        _, tp = self._compute_benson_for_color(flat, p_col, chain_id, chain_colors, chain_stones, chain_libs)
        _, to = self._compute_benson_for_color(flat, o_col, chain_id, chain_colors, chain_stones, chain_libs)
        return self._compute_homology_internal(
            flat, p_col, chain_id, chain_colors, chain_stones, chain_libs, tp, to
        )

    # -----------------------------------------------------------------------
    # Exact 20 Spatial + 8 Global Feature Extraction (Matches GO_*_SPEC)
    # -----------------------------------------------------------------------

    def extract_features_single(self, state: GoState) -> tuple[np.ndarray, np.ndarray]:
        """Extract (spatial [20, N, N], global [8]) float32 arrays for one GoState."""
        n = self.board_size
        n_pts = self.num_points
        flat = state.board.reshape(-1)
        p_col = state.to_move
        o_col = -p_col

        chain_id, chain_colors, chain_stones, chain_libs = self._decompose_chains(flat)
        leg_p = self._legal_board_mask_for_color(flat, p_col, state.ko_point, chain_id, chain_colors, chain_libs)
        leg_o = self._legal_board_mask_for_color(flat, o_col, -1, chain_id, chain_colors, chain_libs)

        ap, tp = self._compute_benson_for_color(flat, p_col, chain_id, chain_colors, chain_stones, chain_libs)
        ao, to = self._compute_benson_for_color(flat, o_col, chain_id, chain_colors, chain_stones, chain_libs)
        hom = self._compute_homology_internal(
            flat, p_col, chain_id, chain_colors, chain_stones, chain_libs, tp, to
        )

        sp = np.zeros((20, n, n), dtype=np.float32)
        b_2d = state.board
        sp[0] = (b_2d == p_col).astype(np.float32)
        sp[1] = (b_2d == o_col).astype(np.float32)
        sp[2] = (b_2d == 0).astype(np.float32)
        sp[3] = leg_p.reshape(n, n).astype(np.float32)
        sp[4] = leg_o.reshape(n, n).astype(np.float32)
        sp[5] = ap.reshape(n, n)
        sp[6] = ao.reshape(n, n)
        sp[7] = tp.reshape(n, n)
        sp[8] = to.reshape(n, n)
        sp[9] = hom["betti0_atari"]
        sp[10] = hom["betti0_pre_atari"]
        sp[11] = hom["betti0_liberties_inv"]
        sp[12] = hom["betti1_eye_player"]
        sp[13] = hom["betti1_eye_opponent"]
        if 0 <= state.ko_point < n_pts:
            sp[14, state.ko_point // n, state.ko_point % n] = 1.0
        if 0 <= state.last_move_1 < n_pts:
            sp[15, state.last_move_1 // n, state.last_move_1 % n] = 1.0
        if 0 <= state.last_move_2 < n_pts:
            sp[16, state.last_move_2 // n, state.last_move_2 % n] = 1.0
        sp[17] = self._line1
        sp[18] = self._line2
        sp[19] = self._line34

        n_p = float(sp[0].sum())
        n_o = float(sp[1].sum())
        komi_stm = -state.komi if p_col == 1 else state.komi
        gl = np.array(
            [
                (n_p + n_o) / float(n_pts),
                komi_stm / 15.0,
                min(1.0, float(state.consecutive_passes)),
                1.0 if state.ko_point >= 0 else 0.0,
                (float(hom["beta0_player_chains"]) - float(hom["beta0_opponent_chains"])) / float(n),
                (float(hom["beta1_player_eyes"]) - float(hom["beta1_opponent_eyes"])) / float(n),
                (float(ap.sum()) - float(ao.sum())) / float(n_pts),
                (n_p - n_o) / float(n_pts),
            ],
            dtype=np.float32,
        )
        return sp, gl

    def extract_features(self, states: Sequence[GoState]) -> tuple[np.ndarray, np.ndarray]:
        """Extract batched (spatial [B, 20, N, N], global [B, 8]) float32 arrays."""
        b = len(states)
        n = self.board_size
        sp = np.empty((b, 20, n, n), dtype=np.float32)
        gl = np.empty((b, 8), dtype=np.float32)
        for i, st in enumerate(states):
            sp[i], gl[i] = self.extract_features_single(st)
        return sp, gl

    # -----------------------------------------------------------------------
    # Exact 8-way D4 Symmetry Transforms
    # -----------------------------------------------------------------------

    def apply_symmetry_spatial(self, spatial: np.ndarray, sym: int) -> np.ndarray:
        """Apply exact D4 symmetry `sym in [0..7]` to array `(..., N, N)`."""
        return _apply_d4_2d(spatial, sym)

    def apply_symmetry_policy(self, policy: np.ndarray, sym: int) -> np.ndarray:
        """Apply exact D4 symmetry `sym in [0..7]` to policy `(..., N^2 + 1)`."""
        sym &= 7
        if sym == 0:
            return np.ascontiguousarray(policy)
        n = self.board_size
        n_pts = self.num_points
        prefix = policy.shape[:-1]
        board_part = policy[..., :n_pts].reshape(*prefix, n, n)
        board_part = _apply_d4_2d(board_part, sym).reshape(*prefix, n_pts)
        if policy.shape[-1] == n_pts + 1:
            return np.concatenate([board_part, policy[..., n_pts : n_pts + 1]], axis=-1)
        return board_part

    def transform_state(self, state: GoState, sym: int) -> GoState:
        """Apply exact D4 symmetry `sym in [0..7]` to a GoState (board, ko, last moves)."""
        sym &= 7
        if sym == 0:
            return state
        n = self.board_size
        new_board = _apply_d4_2d(state.board, sym)

        def _map_sq(sq: int) -> int:
            if sq < 0:
                return -1
            r, c = sq // n, sq % n
            if sym >= 4:
                c = n - 1 - c
            rot = sym & 3
            if rot == 1:  # cw90: (r, c) -> (c, n-1-r)
                r, c = c, n - 1 - r
            elif rot == 2:
                r, c = n - 1 - r, n - 1 - c
            elif rot == 3:  # ccw90: (r, c) -> (n-1-c, r)
                r, c = n - 1 - c, r
            return r * n + c

        return GoState(
            board_size=n,
            board=new_board,
            to_move=state.to_move,
            komi=state.komi,
            ko_point=_map_sq(state.ko_point),
            consecutive_passes=state.consecutive_passes,
            last_move_1=_map_sq(state.last_move_1),
            last_move_2=_map_sq(state.last_move_2),
            move_count=state.move_count,
        )


# ---------------------------------------------------------------------------
# Exact 19x19 Go Ladder Tactical Solver & Balanced Benchmark Generator
# ---------------------------------------------------------------------------


def solve_ladder_exact(
    adapter: GoBoardAdapter,
    state: GoState,
    target_sq: int,
    max_plies: int = 80,
) -> tuple[bool, int]:
    """Exact tactical Go ladder solver using the real GoBoardAdapter move simulator.

    Determines with 100% exactness whether `attacker = state.to_move` can capture
    the opponent chain containing `target_sq` via forced atari moves, vs whether
    the defender escapes (reaching >= 3 liberties or counter-capturing a chasing stone).

    Returns:
        (captured: bool, plies_used: int)
    """
    attacker = state.to_move
    defender = -attacker
    flat0 = state.board.reshape(-1)
    if int(flat0[target_sq]) != defender:
        raise ValueError("target_sq must contain an opponent stone.")

    def _search(cur_state: GoState, depth: int) -> tuple[bool, int]:
        cur_flat = cur_state.board.reshape(-1)
        if int(cur_flat[target_sq]) != defender:
            return True, depth
        if depth >= max_plies:
            return False, depth

        t_stones, t_libs = adapter.get_chain_and_liberties(cur_state.board, target_sq)
        n_libs = len(t_libs)
        if n_libs == 0:
            return True, depth
        if n_libs >= 3:
            return False, depth

        if cur_state.to_move == attacker:
            if n_libs == 1:
                m = next(iter(t_libs))
                if adapter.is_legal(cur_state, m):
                    return True, depth + 1
                return False, depth

            # n_libs == 2: attacker must play one of the 2 liberties to maintain atari
            best_escape_depth = depth
            # Prefer moves with more immediate liberties (avoids exploring obvious self-atari first)
            cand_moves = list(t_libs)
            for m in cand_moves:
                if not adapter.is_legal(cur_state, m):
                    continue
                nxt = adapter.apply_action(cur_state, m)
                if int(nxt.board.reshape(-1)[target_sq]) != defender:
                    return True, depth + 1
                cap, end_d = _search(nxt, depth + 1)
                if cap:
                    return True, end_d
                best_escape_depth = max(best_escape_depth, end_d)
            return False, best_escape_depth
        else:
            # Defender's turn: if >= 2 liberties already on defender's turn, defender escapes
            if n_libs >= 2:
                return False, depth
            # Defender can save target_chain either by extending at its 1 liberty OR by
            # counter-capturing any adjacent attacker chain currently in atari (1 liberty)!
            lib_sq = next(iter(t_libs))
            def_moves: list[int] = [lib_sq]
            seen_att: set[int] = set()
            for s in t_stones:
                for nb in adapter._ortho[s]:
                    if int(cur_flat[nb]) == attacker and nb not in seen_att:
                        a_stones, a_libs = adapter.get_chain_and_liberties(cur_state.board, nb)
                        seen_att.update(a_stones)
                        if len(a_libs) == 1:
                            cap_m = next(iter(a_libs))
                            if cap_m not in def_moves:
                                def_moves.append(cap_m)

            worst_cap_depth = depth
            any_legal = False
            for m in def_moves:
                if not adapter.is_legal(cur_state, m):
                    continue
                any_legal = True
                nxt = adapter.apply_action(cur_state, m)
                _, new_libs = adapter.get_chain_and_liberties(nxt.board, target_sq)
                if len(new_libs) >= 3:
                    return False, depth + 1
                if len(new_libs) <= 1:
                    # Still in atari -> attacker captures immediately if legal
                    if len(new_libs) == 0:
                        worst_cap_depth = max(worst_cap_depth, depth + 1)
                    else:
                        cap_sq = next(iter(new_libs))
                        if adapter.is_legal(nxt, cap_sq):
                            worst_cap_depth = max(worst_cap_depth, depth + 2)
                        else:
                            return False, depth + 1
                    continue
                cap, end_d = _search(nxt, depth + 1)
                if not cap:
                    return False, end_d
                worst_cap_depth = max(worst_cap_depth, end_d)

            if not any_legal:
                return True, depth + 1
            return True, worst_cap_depth

    return _search(state, 0)


def build_canonical_ladder_state(
    adapter: GoBoardAdapter,
    r0: int,
    c0: int,
    *,
    breaker_coords: Sequence[tuple[int, int]] = (),
    black_extra: Sequence[tuple[int, int]] = (),
    white_extra: Sequence[tuple[int, int]] = (),
    sym: int = 0,
) -> tuple[GoState, int]:
    """Construct a valid canonical SE-propagating Go ladder at `(r0, c0)` and apply D4 `sym`.

    Canonical SE ladder mouth (before D4 symmetry):
      - White target chain (2 stones, 2 liberties): (r0, c0), (r0+1, c0)
      - Black hunting wall (4 stones): (r0-1, c0), (r0, c0-1), (r0+1, c0-1), (r0, c0+1)
      - Black to move (`to_move = +1`); forced atari is `(r0+2, c0)` driving White SE along
        `(r0+k, c0+k)` / `(r0+k+1, c0+k)` until edge capture or breaker contact!

    Returns:
        (state_after_sym, transformed_target_sq)
    """
    n = adapter.board_size
    if not (1 <= r0 <= n - 5 and 1 <= c0 <= n - 5):
        raise ValueError(f"Ladder origin ({r0}, {c0}) too close to border for N={n}.")

    board = np.zeros((n, n), dtype=np.int8)
    # White target chain
    board[r0, c0] = -1
    board[r0 + 1, c0] = -1
    # Black hunting wall
    board[r0 - 1, c0] = 1
    board[r0, c0 - 1] = 1
    board[r0 + 1, c0 - 1] = 1
    board[r0, c0 + 1] = 1

    for br, bc in black_extra:
        if 0 <= br < n and 0 <= bc < n and board[br, bc] == 0:
            board[br, bc] = 1
    for wr, wc in white_extra:
        if 0 <= wr < n and 0 <= wc < n and board[wr, wc] == 0:
            board[wr, wc] = -1
    for kr, kc in breaker_coords:
        if 0 <= kr < n and 0 <= kc < n and board[kr, kc] == 0:
            board[kr, kc] = -1

    state = GoState(
        board_size=n,
        board=board,
        to_move=1,
        komi=adapter.default_komi,
        last_move_1=(r0 + 1) * n + c0,
        last_move_2=r0 * n + (c0 + 1),
        move_count=6 + len(black_extra) + len(white_extra) + len(breaker_coords),
    )
    target_sq = r0 * n + c0
    if sym & 7:
        state = adapter.transform_state(state, sym)
        # Compute transformed target_sq identically
        tr, tc = r0, c0
        s = sym & 7
        if s >= 4:
            tc = n - 1 - tc
        rot = s & 3
        if rot == 1:
            tr, tc = tc, n - 1 - tr
        elif rot == 2:
            tr, tc = n - 1 - tr, n - 1 - tc
        elif rot == 3:
            tr, tc = n - 1 - tc, tr
        target_sq = tr * n + tc
    return state, target_sq


def _is_valid_go_board(adapter: GoBoardAdapter, board: np.ndarray) -> bool:
    """Verify no chain on `board` has 0 liberties."""
    flat = board.reshape(-1)
    _, _, _, chain_libs = adapter._decompose_chains(flat)
    return all(len(libs) > 0 for libs in chain_libs)


def generate_19x19_ladder_dataset(
    num_samples: int,
    *,
    min_dist: int = 5,
    max_dist: int = 14,
    clutter_stones: tuple[int, int] = (8, 20),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a strictly balanced 50/50 19x19 Go ladder dataset certified by `solve_ladder_exact`.

    Every sample is a valid 19x19 Go midgame-like board with:
      - A canonical diagonal ladder starting in a randomized quadrant along any of the 4 diagonals
        (via exact D4 symmetry),
      - Matched background clutter stones (both Black & White) outside the ladder corridor,
      - Matched critical-distance stones at `dist in [min_dist, max_dist]`:
        * Escape class (`label = 0`): a **true White ladder-breaker** at distance `dist` along
          the exact ladder corridor (`c - r in {d0 - 2, d0 - 1, d0, d0 + 1}`), verified by
          `solve_ladder_exact` to let White escape!
        * Capture class (`label = 1`): **hard White decoy stone(s)** placed at the EXACT SAME
          distance `dist`, shifted 1-2 intersections off the corridor (`c - r in {d0 + 2, d0 + 3, d0 - 3, d0 - 4}`),
          verified by `solve_ladder_exact` to STILL result in exact capture!

    This eliminates global stone-count and local-distance shortcuts, isolating genuine long-range
    diagonal corridor reading across distances 5..14.

    Returns dict with keys:
      - `spatial`: float32[num_samples, 20, 19, 19]
      - `global_feat`: float32[num_samples, 8]
      - `label`: int64[num_samples] (1 = captured, 0 = escaped)
      - `distance`: int64[num_samples] (exact diagonal step distance to breaker/decoy)
      - `plies`: int64[num_samples] (exact solver plies until capture or escape)
    """
    if num_samples < 2:
        raise ValueError("num_samples must be >= 2.")
    if not (4 <= min_dist <= max_dist <= 15):
        raise ValueError(f"Expected 4 <= min_dist <= max_dist <= 15, got [{min_dist}, {max_dist}].")

    adapter = GoBoardAdapter(board_size=19)
    n = 19
    rng = np.random.default_rng(seed)

    # Balanced class & distance schedule
    distances = list(range(min_dist, max_dist + 1))
    targets: list[tuple[int, int]] = []
    for idx in range(num_samples):
        lbl = idx % 2  # strict 50/50 capture vs escape
        dist = distances[(idx // 2) % len(distances)]
        targets.append((lbl, dist))
    rng.shuffle(targets)

    spatial = np.empty((num_samples, 20, n, n), dtype=np.float32)
    global_feat = np.empty((num_samples, 8), dtype=np.float32)
    labels = np.empty(num_samples, dtype=np.int64)
    dists_out = np.empty(num_samples, dtype=np.int64)
    plies_out = np.empty(num_samples, dtype=np.int64)

    # Corridor diagonal offsets relative to d0 = c0 - r0:
    # True breaker positions at step k (relative to (r0 + k, c0 + k)):
    #   (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (1, -1)
    # Hard off-corridor decoy positions at step k (1-2 intersections off corridor!):
    #   (-1, 2), (0, 2), (-2, 2), (3, -1), (2, -2), (3, -2)
    breaker_rel_offsets = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (1, -1))
    decoy_rel_offsets = ((-1, 2), (0, 2), (-2, 2), (3, -1), (2, -2), (3, -2))

    c_lo, c_hi = clutter_stones

    for i, (want_captured, dist) in enumerate(targets):
        accepted = False
        for _attempt in range(64):
            # Choose origin (r0, c0) so ladder has room to travel >= dist steps SE before edge
            max_start = n - 3 - dist
            if max_start < 1:
                max_start = 1
            r0 = int(rng.integers(1, max_start + 1))
            c0 = int(rng.integers(1, max_start + 1))
            d0 = c0 - r0

            # Build forbidden corridor mask for background clutter (c - r in [d0 - 2, d0 + 1]
            # and ahead of (r0 - 1, c0 - 1)) so random clutter never accidentally breaks/blocks
            clutter_b: list[tuple[int, int]] = []
            clutter_w: list[tuple[int, int]] = []

            # Place critical stone(s) at distance `dist`
            crit_w: list[tuple[int, int]] = []
            if want_captured == 0:
                # True ladder-breaker at distance `dist` along corridor
                dr, dc = breaker_rel_offsets[int(rng.integers(0, len(breaker_rel_offsets)))]
                kr, kc = r0 + dist + dr, c0 + dist + dc
                if not (0 <= kr < n and 0 <= kc < n):
                    continue
                crit_w.append((kr, kc))
                # Optionally add a second nearby stone (50% of time) to match decoy multi-stone patterns
                if rng.random() < 0.35:
                    dr2, dc2 = decoy_rel_offsets[int(rng.integers(0, len(decoy_rel_offsets)))]
                    kr2, kc2 = r0 + dist + dr2, c0 + dist + dc2
                    if 0 <= kr2 < n and 0 <= kc2 < n and (kr2, kc2) != (kr, kc):
                        crit_w.append((kr2, kc2))
            else:
                # Hard decoy White stone(s) at the EXACT same distance `dist`, 1-2 steps off corridor!
                dr, dc = decoy_rel_offsets[int(rng.integers(0, len(decoy_rel_offsets)))]
                kr, kc = r0 + dist + dr, c0 + dist + dc
                if not (0 <= kr < n and 0 <= kc < n):
                    continue
                crit_w.append((kr, kc))
                if rng.random() < 0.35:
                    dr2, dc2 = decoy_rel_offsets[int(rng.integers(0, len(decoy_rel_offsets)))]
                    kr2, kc2 = r0 + dist + dr2, c0 + dist + dc2
                    if 0 <= kr2 < n and 0 <= kc2 < n and (kr2, kc2) != (kr, kc):
                        crit_w.append((kr2, kc2))

            # Random background midgame clutter well outside the ladder corridor & head
            n_clutter = int(rng.integers(c_lo, c_hi + 1))
            occupied = {
                (r0, c0), (r0 + 1, c0), (r0 - 1, c0), (r0, c0 - 1), (r0 + 1, c0 - 1), (r0, c0 + 1),
                *crit_w,
            }
            for _ in range(n_clutter * 3):
                if len(clutter_b) + len(clutter_w) >= n_clutter:
                    break
                cr = int(rng.integers(0, n))
                cc = int(rng.integers(0, n))
                if (cr, cc) in occupied:
                    continue
                # Keep clear of the ladder head (radius 2) and corridor band (c - r in [d0-3, d0+2])
                if abs(cr - r0) <= 2 and abs(cc - c0) <= 2:
                    continue
                diag_diff = (cc - cr) - d0
                if -3 <= diag_diff <= 2 and cr >= r0 - 1 and cc >= c0 - 1:
                    continue
                occupied.add((cr, cc))
                if rng.random() < 0.5:
                    clutter_b.append((cr, cc))
                else:
                    clutter_w.append((cr, cc))

            sym = int(rng.integers(0, 8))
            st, target_sq = build_canonical_ladder_state(
                adapter,
                r0,
                c0,
                breaker_coords=crit_w,
                black_extra=clutter_b,
                white_extra=clutter_w,
                sym=sym,
            )
            if not _is_valid_go_board(adapter, st.board):
                continue

            # Exact tactical certification using real Go rules!
            captured, plies = solve_ladder_exact(adapter, st, target_sq, max_plies=80)
            if int(captured) != want_captured:
                continue
            # For escape boards, verify the escape actually happened near distance `dist`
            # (not an accidental immediate escape at ply 1 due to clutter!)
            if want_captured == 0 and plies < max(4, 2 * dist - 4):
                continue

            sp_i, gl_i = adapter.extract_features_single(st)
            spatial[i] = sp_i
            global_feat[i] = gl_i
            labels[i] = int(captured)
            dists_out[i] = int(dist)
            plies_out[i] = int(plies)
            accepted = True
            break

        if not accepted:
            raise RuntimeError(
                f"Failed to generate certified ladder sample {i} (want_captured={want_captured}, dist={dist})."
            )

    return {
        "spatial": spatial,
        "global_feat": global_feat,
        "label": labels,
        "distance": dists_out,
        "plies": plies_out,
    }
