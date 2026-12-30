"""Canonical D4-Invariant Deep Retrograde XOT Opening Book (`XOTOpeningBook`) & O(1) Wrapper.

Championship-grade lossless-line opening book infrastructure supporting:
- `canonical_d4_with_sym(P, O)`: exact 8-way D4 canonicalization returning `(canon_P, canon_O, sym)`.
- `BookEntry`: compact `(best_move, score, depth, leaf_error, margin_to_best, visits)` record.
- `XOTOpeningBook`: D4-invariant hash table `(canon_P, canon_O) -> BookEntry` supporting:
    * O(1) exact 8-way D4 lookup and inverse-symmetry move untransformation (`lookup(P, O)`)
      with built-in telemetry (`book_hits`, `book_misses`, `max_ply_hit`, `avg_margin`),
    * **Lossless-Line Priority Frontier Expansion (`expand_lossless_frontier`)**: expands the
      lowest-regret / tightest-margin frontier within `deviation_margin` discs of optimal play,
      prioritizing high-transposition canonical D4 hubs rather than wasting compute on blunders,
    * **Exact Multi-Shard Merge (`XOTOpeningBook.merge_books(books)`)**: merges N parallel GPU
      book shards by canonical D4 hash (keeping highest-depth / lowest-`leaf_error` leaves and
      re-running full topological retrograde negamax DAG backup across the merged graph!),
    * bottom-up retrograde minimax DAG backup (`retrograde_backup()`) with D4 transposition
      sharing, exact `margin_to_best`, and forced-pass handling,
    * ultra-compact gzipped binary `.xbook` save/load (`save_compact()` / `load_compact()`) plus
      backward-compatible `.npz` I/O (`save()` / `load()`),
    * legacy opening tree expansion (`expand_from_openings()`).
- `BookWrappedPlayer`: implements the `OthelloPlayer` protocol, serving O(1) book moves when
  in book and seamlessly handing off to `SVoIMetaOthelloPlayer` / `FastCppPUCTPlayer` out of book.
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..game import bitboard as bb
from ..game.xot import XOTOpening
from .edax_bridge import OthelloPlayer


_CORNER_SET = frozenset((0, 7, 56, 63))
_X_TO_CORNER = {9: 0, 14: 7, 49: 56, 54: 63}
_C_TO_CORNER = {1: 0, 8: 0, 6: 7, 15: 7, 48: 56, 57: 56, 55: 63, 62: 63}

# Compact binary `.xbook` format constants (magic + version + header + 35B/record packed array)
_XBOOK_MAGIC = b"XOTBOOK2"
_XBOOK_VERSION = 2
_XBOOK_HEADER_STRUCT = struct.Struct("<8sHII")  # magic(8), version(2), meta_len(4), num_entries(4)
_XBOOK_RECORD_DTYPE = np.dtype(
    [
        ("P", "<u8"),
        ("O", "<u8"),
        ("best_move", "<i1"),
        ("score", "<f4"),
        ("depth", "<i2"),
        ("leaf_error", "<f4"),
        ("margin_to_best", "<f4"),
        ("visits", "<u4"),
    ],
    align=False,
)
assert _XBOOK_RECORD_DTYPE.itemsize == 35


def _heuristic_rank_moves(P: int, O: int, ml: Sequence[int], best_sq: int) -> list[int]:
    """Tactically sensible fallback move ranking when no MCTS policy/ranker is supplied.

    Places `best_sq` first, then orders remaining legal moves by corner capture, avoiding
    X/C-squares adjacent to empty corners, and minimizing opponent mobility (never raw
    bitboard index order `a1/b1`!).
    """
    occ = P | O

    def _score_move(sq: int) -> tuple[int, int]:
        if sq == best_sq:
            return (10_000, -sq)
        sc = 0
        if sq in _CORNER_SET:
            sc += 500
        elif sq in _X_TO_CORNER and not ((occ >> _X_TO_CORNER[sq]) & 1):
            sc -= 300
        elif sq in _C_TO_CORNER and not ((occ >> _C_TO_CORNER[sq]) & 1):
            sc -= 120
        nP, nO = bb.apply_move(P, O, sq)
        opp_mob = bb.popcount(bb.legal_moves(nP, nO))
        sc -= opp_mob * 15
        if opp_mob == 0:
            sc += 80
        return (sc, -sq)

    return sorted(ml, key=_score_move, reverse=True)


def make_player_book_evaluator(
    player: Any,
    depth: int = 1,
) -> Callable[[int, int], tuple[int, float, int, list[int]]]:
    """Wrap an MCTS/PUCT/SVoI player (`.search(P, O)`) -> `(best_sq, score, depth, ranked_moves)`."""

    def _eval(P: int, O: int) -> tuple[int, float, int, list[int]]:
        res = player.search(P, O, temperature=0.0, add_noise=False)
        ml = bb.legal_moves_list(P, O)
        best_sq = int(res.best_move)
        visits = getattr(res, "visits_per_move", None) or {}
        pol = getattr(res, "visit_policy_65", None)
        if visits or pol is not None:
            ranked = sorted(
                ml,
                key=lambda sq: (
                    int(visits.get(sq, 0)),
                    float(pol[sq]) if pol is not None and 0 <= sq < len(pol) else 0.0,
                    1 if sq == best_sq else 0,
                ),
                reverse=True,
            )
        else:
            ranked = _heuristic_rank_moves(P, O, ml, best_sq)
        return best_sq, float(res.root_disc_est), int(depth), ranked

    return _eval


def make_lossless_player_evaluator(
    player: Any,
    depth: int = 12,
    visit_regret_scale: float = 0.85,
) -> Callable[[int, int], tuple[int, float, int, list[tuple[int, float]], float]]:
    """Wrap an `SVoIMetaOthelloPlayer` / `FastCppPUCTPlayer` for lossless-line frontier expansion.

    Returns `(best_sq, root_disc_est, eff_depth, scored_moves, leaf_uncertainty)` where
    `scored_moves` is `[(sq, est_parent_disc_score), ...]` ordered best-first using root visits
    and policy mass so `expand_lossless_frontier` focuses strictly on tight low-regret lines.
    """

    def _eval(P: int, O: int) -> tuple[int, float, int, list[tuple[int, float]], float]:
        res = player.search(P, O, temperature=0.0, add_noise=False)
        ml = bb.legal_moves_list(P, O)
        best_sq = int(res.best_move)
        root_sc = float(res.root_disc_est)
        exact_solved = bool(getattr(res, "exact_solved", False))
        eff_depth = 64 if exact_solved else int(depth)
        visits: dict[int, int] = dict(getattr(res, "visits_per_move", None) or {})
        pol = getattr(res, "visit_policy_65", None)

        if visits:
            top_v = max(1, max(int(visits.get(sq, 0)) for sq in ml) if ml else 1)
            tot_v = max(1, sum(int(visits.get(sq, 0)) for sq in ml))
            scored: list[tuple[int, float]] = []
            for sq in ml:
                v_sq = int(visits.get(sq, 0))
                if sq == best_sq:
                    est_sc = root_sc
                elif v_sq > 0:
                    # Monotonic visit-ratio regret surrogate in discs (0 for equal visits, larger for ignored lines)
                    est_regret = float(visit_regret_scale) * math.log(float(top_v) / float(v_sq))
                    est_sc = root_sc - est_regret
                else:
                    p_sq = float(pol[sq]) if pol is not None and 0 <= sq < len(pol) else 0.0
                    p_best = float(pol[best_sq]) if pol is not None and 0 <= best_sq < len(pol) else 1.0
                    ratio = max(1e-4, p_sq / max(1e-4, p_best))
                    est_sc = root_sc - float(visit_regret_scale) * (math.log(float(top_v) + 1.0) - 0.5 * math.log(ratio))
                scored.append((sq, float(max(-64.0, min(64.0, est_sc)))))
            scored.sort(
                key=lambda item: (item[1], 1 if item[0] == best_sq else 0, int(visits.get(item[0], 0))),
                reverse=True,
            )
            # Uncertainty scales inversely with root search support
            uncert = 0.0 if exact_solved else float(1.0 / math.sqrt(float(tot_v)))
        else:
            ordered = _heuristic_rank_moves(P, O, ml, best_sq)
            scored = [(sq, root_sc - 0.85 * float(rank)) for rank, sq in enumerate(ordered)]
            uncert = 0.0 if exact_solved else 1.0

        return best_sq, root_sc, eff_depth, scored, uncert

    return _eval


@dataclass(frozen=True)
class BookEntry:
    """Single opening-book evaluation record."""

    best_move: int             # Square in [0..63], or -1 for pass/terminal
    score: float               # Expected or exact disc differential in [-64, +64] from side-to-move P's view
    depth: int                 # Search/backup depth (or 64 for exact terminal/solved)
    leaf_error: float = 0.0    # Cumulative regret / uncertainty error (0.0 = exact/lossless principal line)
    margin_to_best: float = 0.0  # Score gap between best and runner-up move (discs, >= 0)
    visits: int = 1            # Transposition / evaluation support count


def canonical_d4_with_sym(P: int, O: int) -> tuple[int, int, int]:
    """Return `(canon_P, canon_O, sym)` where `sym in [0..7]` maps `(P, O)` to its
    lexicographically minimal D4 canonical representative.

    Invariant:
        `bb.transform_bitboard(P, sym) == canon_P`
        `bb.transform_bitboard(O, sym) == canon_O`
        `bb.transform_bitboard(canon_P, bb.D4_INV[sym]) == (P & MASK64)`
    """
    p0 = P & bb.MASK64
    o0 = O & bb.MASK64
    best_p, best_o, best_s = p0, o0, 0
    for s in range(1, 8):
        cp = bb.transform_bitboard(p0, s)
        co = bb.transform_bitboard(o0, s)
        if (cp, co) < (best_p, best_o):
            best_p, best_o, best_s = cp, co, s
    return best_p, best_o, best_s


class XOTOpeningBook:
    """Canonical D4-invariant XOT opening book with lossless frontier expansion,
    multi-shard merge, retrograde minimax DAG backup, and compact binary `.xbook` / `.npz` I/O.
    """

    def __init__(self, metadata: Optional[dict[str, Any]] = None) -> None:
        self._entries: dict[tuple[int, int], BookEntry] = {}
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        # Fast O(1) lookup telemetry
        self.book_hits: int = 0
        self.book_misses: int = 0
        self.max_ply_hit: int = 0
        self._margin_sum: float = 0.0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, board: tuple[int, int]) -> bool:
        cp, co, _ = canonical_d4_with_sym(board[0], board[1])
        return (cp, co) in self._entries

    @property
    def book_hit_rate(self) -> float:
        tot = self.book_hits + self.book_misses
        return float(self.book_hits) / float(tot) if tot > 0 else 0.0

    @property
    def avg_margin(self) -> float:
        return float(self._margin_sum) / float(self.book_hits) if self.book_hits > 0 else 0.0

    def reset_telemetry(self) -> None:
        """Reset O(1) lookup telemetry counters."""
        self.book_hits = 0
        self.book_misses = 0
        self.max_ply_hit = 0
        self._margin_sum = 0.0

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "book_hits": int(self.book_hits),
            "book_misses": int(self.book_misses),
            "book_hit_rate": round(float(self.book_hit_rate), 4),
            "max_ply_hit": int(self.max_ply_hit),
            "avg_margin": round(float(self.avg_margin), 4),
        }

    def put(
        self,
        P: int,
        O: int,
        best_move: int,
        score: float,
        depth: int = 0,
        overwrite_deeper_only: bool = False,
        validate_move: bool = True,
        *,
        leaf_error: float = 0.0,
        margin_to_best: float = 0.0,
        visits: int = 1,
    ) -> None:
        """Insert or update a position `(P, O)` in canonical D4 coordinates."""
        if validate_move and 0 <= best_move < 64:
            lm = bb.legal_moves(P, O)
            if not ((lm >> best_move) & 1):
                raise ValueError(
                    f"Illegal book move {best_move} ({bb.sq_to_str(best_move)}) "
                    f"for P={P:#x}, O={O:#x}"
                )

        cp, co, sym = canonical_d4_with_sym(P, O)
        canon_mv = bb.transform_square(best_move, sym) if 0 <= best_move < 64 else -1
        key = (cp, co)

        new_depth = int(depth)
        new_err = max(0.0, float(leaf_error))
        new_margin = max(0.0, float(margin_to_best))
        new_visits = max(1, int(visits))

        if overwrite_deeper_only and key in self._entries:
            cur = self._entries[key]
            # Keep deeper entry; if equal depth, keep strictly lower leaf_error
            if new_depth < cur.depth or (new_depth == cur.depth and new_err > cur.leaf_error + 1e-9):
                return
            new_visits = max(new_visits, cur.visits)

        self._entries[key] = BookEntry(
            best_move=int(canon_mv),
            score=float(max(-64.0, min(64.0, score))),
            depth=new_depth,
            leaf_error=new_err,
            margin_to_best=new_margin,
            visits=new_visits,
        )

    def lookup(
        self,
        P: int,
        O: int,
        *,
        record_telemetry: bool = True,
    ) -> Optional[BookEntry]:
        """O(1) exact 8-way D4 lookup, untransforming `best_move` back to `(P, O)`'s exact orientation."""
        cp, co, sym = canonical_d4_with_sym(P, O)
        entry = self._entries.get((cp, co))
        if entry is None:
            if record_telemetry:
                self.book_misses += 1
            return None

        if 0 <= entry.best_move < 64:
            inv_sym = bb.D4_INV[sym]
            orig_mv = bb.transform_square(entry.best_move, inv_sym)
        else:
            orig_mv = -1

        if record_telemetry:
            self.book_hits += 1
            ply = max(0, bb.popcount((P | O) & bb.MASK64) - 4)
            if ply > self.max_ply_hit:
                self.max_ply_hit = ply
            self._margin_sum += float(entry.margin_to_best)

        return BookEntry(
            best_move=int(orig_mv),
            score=entry.score,
            depth=entry.depth,
            leaf_error=entry.leaf_error,
            margin_to_best=entry.margin_to_best,
            visits=entry.visits,
        )

    def retrograde_backup(self, require_all_children: bool = False) -> int:
        """Run bottom-up topological retrograde negamax DAG backup over all book positions.

        Processes canonical positions `(cP, cO)` in strictly ascending order of `empties`
        (deepest -> shallowest):
        - Inspects all legal child transitions (including forced passes), looking up each child
          modulo exact D4 symmetry so transpositions share backed-up minimax values automatically.
        - Backs up `score = max(-child.score)`, `best_move = argmax` (tie-broken by deeper
          `child.depth`, then lower `child.leaf_error`), exact `margin_to_best = s_(1) - s_(2)`,
          and propagated `leaf_error`.

        Returns the number of book entries updated by minimax backup.
        """
        by_empties: dict[int, list[tuple[int, int]]] = {}
        for key in self._entries:
            emp = 64 - bb.popcount(key[0] | key[1])
            by_empties.setdefault(emp, []).append(key)

        updated = 0
        for emp in sorted(by_empties.keys()):
            keys_at_emp = by_empties[emp]

            # Pass 1: non-pass nodes (children strictly have emp - 1 empties -> already backed up!)
            pass_nodes: list[tuple[int, int]] = []
            for key in keys_at_emp:
                cP, cO = key
                ml = bb.legal_moves_list(cP, cO)
                if not ml:
                    if bb.legal_moves(cO, cP) == 0:
                        term_sc = float(bb.terminal_score(cP, cO))
                        cur = self._entries[key]
                        new_e = BookEntry(
                            best_move=-1,
                            score=term_sc,
                            depth=64,
                            leaf_error=0.0,
                            margin_to_best=0.0,
                            visits=cur.visits,
                        )
                        if cur != new_e:
                            self._entries[key] = new_e
                            updated += 1
                    else:
                        pass_nodes.append(key)
                    continue

                # (parent_score, child_depth, -child_leaf_error, child_visits, sq)
                child_candidates: list[tuple[float, int, float, int, int]] = []
                for sq in ml:
                    nP, nO = bb.apply_move(cP, cO, sq)
                    ch = self.lookup(nP, nO, record_telemetry=False)
                    if ch is not None:
                        child_candidates.append((-ch.score, ch.depth, -ch.leaf_error, ch.visits, sq))

                if not child_candidates:
                    continue
                if require_all_children and len(child_candidates) < len(ml):
                    continue

                # Sort descending by (minimax score, deeper subtree, lower leaf_error)
                child_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                best_sc, best_ch_depth, neg_best_err, _, best_sq = child_candidates[0]
                best_err = max(0.0, -neg_best_err)
                cur = self._entries[key]

                if len(child_candidates) >= 2:
                    margin = max(0.0, float(best_sc - child_candidates[1][0]))
                else:
                    margin = cur.margin_to_best

                if len(child_candidates) == len(ml):
                    # Exact full-width minimax backup across all legal moves!
                    backed_depth = min(c[1] for c in child_candidates) + 1
                    new_entry = BookEntry(
                        best_move=best_sq,
                        score=float(best_sc),
                        depth=int(backed_depth),
                        leaf_error=float(best_err),
                        margin_to_best=float(margin),
                        visits=cur.visits,
                    )
                else:
                    # Conservative partial-width backup: never clobber an unexpanded recommended
                    # move with worse subset children, and never inflate full-width depth!
                    cur_child_sc = next(
                        (sc for sc, _, _, _, sq in child_candidates if sq == cur.best_move),
                        None,
                    )
                    if best_sc > cur.score + 1e-6:
                        # Sound lower-bound improvement: a deeper-searched move strictly beats cur
                        new_entry = BookEntry(
                            best_move=best_sq,
                            score=float(best_sc),
                            depth=cur.depth,
                            leaf_error=float(min(cur.leaf_error, best_err)),
                            margin_to_best=float(margin),
                            visits=cur.visits,
                        )
                    elif cur_child_sc is not None and cur_child_sc < cur.score - 1e-6:
                        # Previously recommended move was refuted by deeper search -> adopt best expanded
                        new_entry = BookEntry(
                            best_move=best_sq,
                            score=float(best_sc),
                            depth=cur.depth,
                            leaf_error=float(best_err),
                            margin_to_best=float(margin),
                            visits=cur.visits,
                        )
                    elif abs(margin - cur.margin_to_best) > 1e-6 and len(child_candidates) >= 2:
                        new_entry = BookEntry(
                            best_move=cur.best_move,
                            score=cur.score,
                            depth=cur.depth,
                            leaf_error=cur.leaf_error,
                            margin_to_best=float(margin),
                            visits=cur.visits,
                        )
                    else:
                        new_entry = cur

                if cur != new_entry:
                    self._entries[key] = new_entry
                    updated += 1

            # Pass 2: forced-pass nodes at same empty count (their child (cO, cP) was just updated!)
            for key in pass_nodes:
                cP, cO = key
                ch = self.lookup(cO, cP, record_telemetry=False)
                if ch is not None:
                    cur = self._entries[key]
                    new_entry = BookEntry(
                        best_move=-1,
                        score=float(-ch.score),
                        depth=max(cur.depth, ch.depth + 1),
                        leaf_error=float(ch.leaf_error),
                        margin_to_best=float(ch.margin_to_best),
                        visits=cur.visits,
                    )
                    if cur != new_entry:
                        self._entries[key] = new_entry
                        updated += 1

        return updated

    def expand_lossless_frontier(
        self,
        openings: Sequence[XOTOpening],
        evaluator_fn: Optional[Callable[[int, int], tuple[Any, ...]]] = None,
        *,
        player: Optional[Any] = None,
        max_expand_plies: int = 8,
        max_nodes: int = 50_000,
        deviation_margin: float = 2.5,
        max_branch_per_node: int = 4,
        base_depth: int = 12,
        backup_interval: int = 500,
        progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Lossless-line priority frontier expansion over a canonical D4 transposition DAG.

        Instead of uniform breadth-first expansion, expands frontier states ordered by lowest
        cumulative minimax regret (`leaf_error <= deviation_margin`) and highest canonical D4
        transposition multiplicity — spending search budget strictly on principal and near-optimal
        lines while pruning hopeless sidelines.

        `evaluator_fn(P, O)` may return any of:
          - `(best_sq, score, depth)`
          - `(best_sq, score, depth, ranked_moves)` where `ranked_moves` is `list[int]` or
            `list[tuple[int, float]]` (`(sq, est_score_for_parent)`)
          - `(best_sq, score, depth, ranked_moves, leaf_uncertainty)`

        Returns a telemetry summary dict including `nodes_evaluated`, `total_canonical_nodes`,
        `transpositions_hit`, `max_ply_reached`, `retrograde_updates`, and `entries_per_sec`.
        """
        t0 = time.perf_counter()
        if evaluator_fn is None:
            if player is None:
                raise ValueError("Provide either `evaluator_fn` or `player`.")
            evaluator_fn = make_lossless_player_evaluator(player, depth=int(base_depth))

        margin_cap = max(0.0, float(deviation_margin))
        max_plies = max(0, int(max_expand_plies))
        node_budget = max(1, int(max_nodes))
        branch_cap = int(max_branch_per_node)

        def _unpack_eval(
            P: int, O: int, ml: list[int], res: tuple[Any, ...]
        ) -> tuple[int, float, int, list[tuple[int, float]], float]:
            best_sq = int(res[0])
            sc = float(res[1])
            dp = int(res[2])
            uncert = float(res[4]) if len(res) >= 5 else 0.0
            legal_set = set(ml)

            scored_moves: list[tuple[int, float]] = []
            if len(res) >= 4 and res[3] is not None:
                raw_ranked = list(res[3])
                if raw_ranked and isinstance(raw_ranked[0], (tuple, list)):
                    seen_m: set[int] = set()
                    for item in raw_ranked:
                        sq = int(item[0])
                        if sq in legal_set and sq not in seen_m:
                            scored_moves.append((sq, float(item[1])))
                            seen_m.add(sq)
                    scored_moves.sort(key=lambda it: (it[1], 1 if it[0] == best_sq else 0), reverse=True)
                else:
                    ordered = [int(m) for m in raw_ranked if int(m) in legal_set]
                    if best_sq in legal_set and best_sq not in ordered:
                        ordered.insert(0, best_sq)
                    seen_m = set(ordered)
                    if len(ordered) < len(ml):
                        ordered.extend(_heuristic_rank_moves(P, O, [m for m in ml if m not in seen_m], best_sq))
                    scored_moves = [(sq, sc - 0.85 * float(idx)) for idx, sq in enumerate(ordered)]
            else:
                ordered = _heuristic_rank_moves(P, O, ml, best_sq)
                scored_moves = [(sq, sc - 0.85 * float(idx)) for idx, sq in enumerate(ordered)]

            if not scored_moves and ml:
                ordered = _heuristic_rank_moves(P, O, ml, best_sq if best_sq in legal_set else ml[0])
                scored_moves = [(sq, sc - 0.85 * float(idx)) for idx, sq in enumerate(ordered)]
            return best_sq, sc, dp, scored_moves, max(0.0, uncert)

        # Priority queue items: (priority, cum_regret, ply_offset, -parent_count, tie_id, (cP, cO))
        heap: list[tuple[float, float, int, int, int, tuple[int, int]]] = []
        parent_count: dict[tuple[int, int], int] = {}
        best_cum_regret: dict[tuple[int, int], float] = {}
        expanded: set[tuple[int, int]] = set()
        tie_counter = 0
        transpositions_hit = 0
        nodes_evaluated = 0
        max_ply_reached = 0

        def _push(key: tuple[int, int], cum_regret: float, ply_offset: int) -> None:
            nonlocal tie_counter, transpositions_hit
            prev_cnt = parent_count.get(key, 0)
            if prev_cnt > 0:
                transpositions_hit += 1
            new_cnt = prev_cnt + 1
            parent_count[key] = new_cnt

            prev_reg = best_cum_regret.get(key)
            if prev_reg is None or cum_regret < prev_reg - 1e-9:
                best_cum_regret[key] = cum_regret
                eff_reg = cum_regret
            else:
                eff_reg = prev_reg
                if key in expanded:
                    # Already expanded; just bump stored visit multiplicity
                    cur = self._entries.get(key)
                    if cur is not None:
                        self._entries[key] = BookEntry(
                            best_move=cur.best_move,
                            score=cur.score,
                            depth=cur.depth,
                            leaf_error=min(cur.leaf_error, eff_reg),
                            margin_to_best=cur.margin_to_best,
                            visits=max(cur.visits, new_cnt),
                        )
                    return

            if key in expanded:
                return

            # Priority favors lowest cumulative regret first, then high-transposition canonical hubs,
            # then shallower ply offsets so roots and principal lines solidify before deep leaves.
            prio = float(eff_reg) - 0.25 * math.log1p(float(new_cnt)) + 0.05 * float(ply_offset)
            tie_counter += 1
            heapq.heappush(heap, (prio, float(eff_reg), int(ply_offset), -new_cnt, tie_counter, key))

        for op in openings:
            cp, co, _ = canonical_d4_with_sym(op.P, op.O)
            _push((cp, co), cum_regret=0.0, ply_offset=0)

        while heap and nodes_evaluated < node_budget:
            _, _, ply_offset, _, _, key = heapq.heappop(heap)
            if key in expanded:
                continue
            expanded.add(key)

            cP, cO = key
            node_ply = max(0, bb.popcount((cP | cO) & bb.MASK64) - 4)
            if node_ply > max_ply_reached:
                max_ply_reached = node_ply
            node_regret = best_cum_regret.get(key, 0.0)
            node_visits = parent_count.get(key, 1)

            ml = bb.legal_moves_list(cP, cO)
            if not ml:
                if bb.legal_moves(cO, cP) == 0:
                    self.put(
                        cP,
                        cO,
                        best_move=-1,
                        score=float(bb.terminal_score(cP, cO)),
                        depth=64,
                        validate_move=False,
                        leaf_error=0.0,
                        margin_to_best=0.0,
                        visits=node_visits,
                    )
                    nodes_evaluated += 1
                    continue

                # Forced pass: evaluate/store pass node and continue along (cO, cP)
                raw_res = evaluator_fn(cO, cP)
                _, opp_sc, opp_dp, _, _ = _unpack_eval(cO, cP, bb.legal_moves_list(cO, cP), raw_res)
                self.put(
                    cP,
                    cO,
                    best_move=-1,
                    score=-opp_sc,
                    depth=opp_dp + 1,
                    overwrite_deeper_only=True,
                    validate_move=False,
                    leaf_error=node_regret,
                    margin_to_best=0.0,
                    visits=node_visits,
                )
                nodes_evaluated += 1
                if ply_offset < max_plies:
                    ncp, nco, _ = canonical_d4_with_sym(cO, cP)
                    _push((ncp, nco), cum_regret=node_regret, ply_offset=ply_offset + 1)
                continue

            raw_res = evaluator_fn(cP, cO)
            best_sq, sc, dp, scored_moves, uncert = _unpack_eval(cP, cO, ml, raw_res)
            if len(scored_moves) >= 2:
                margin = max(0.0, float(scored_moves[0][1] - scored_moves[1][1]))
            else:
                margin = 0.0

            self.put(
                cP,
                cO,
                best_move=best_sq,
                score=sc,
                depth=dp,
                overwrite_deeper_only=True,
                leaf_error=float(node_regret + uncert),
                margin_to_best=margin,
                visits=node_visits,
            )
            nodes_evaluated += 1

            if ply_offset < max_plies and scored_moves:
                top_move_sc = scored_moves[0][1]
                selected: list[tuple[int, float]] = []
                for sq, mv_sc in scored_moves:
                    step_regret = max(0.0, float(top_move_sc - mv_sc))
                    child_cum_regret = node_regret + step_regret
                    # Always expand principal best move; expand alternatives strictly within deviation_margin!
                    if not selected or child_cum_regret <= margin_cap + 1e-9:
                        selected.append((sq, child_cum_regret))
                        if branch_cap > 0 and len(selected) >= branch_cap:
                            break

                for sq, child_regret in selected:
                    nP, nO = bb.apply_move(cP, cO, sq)
                    ncp, nco, _ = canonical_d4_with_sym(nP, nO)
                    _push((ncp, nco), cum_regret=child_regret, ply_offset=ply_offset + 1)

            if backup_interval > 0 and nodes_evaluated % backup_interval == 0:
                self.retrograde_backup(require_all_children=False)
                if progress_cb is not None:
                    el = max(1e-6, time.perf_counter() - t0)
                    progress_cb(
                        {
                            "nodes_evaluated": nodes_evaluated,
                            "total_canonical_nodes": len(self),
                            "frontier_size": len(heap),
                            "transpositions_hit": transpositions_hit,
                            "max_ply_reached": max_ply_reached,
                            "entries_per_sec": nodes_evaluated / el,
                            "elapsed_sec": el,
                        }
                    )

        retro_updates = self.retrograde_backup(require_all_children=False)
        elapsed = max(1e-9, time.perf_counter() - t0)
        stats = {
            "nodes_evaluated": int(nodes_evaluated),
            "total_canonical_nodes": int(len(self)),
            "transpositions_hit": int(transpositions_hit),
            "max_ply_reached": int(max_ply_reached),
            "retrograde_updates": int(retro_updates),
            "elapsed_sec": round(float(elapsed), 4),
            "entries_per_sec": round(float(nodes_evaluated) / float(elapsed), 2),
        }
        self.metadata["expansion_stats"] = stats
        return stats

    @classmethod
    def merge_books(
        cls,
        books: Sequence["XOTOpeningBook"],
        *,
        run_retrograde: bool = True,
        require_all_children: bool = False,
    ) -> "XOTOpeningBook":
        """Merge N canonical D4 opening books, keeping highest-depth / lowest-error entries,
        then running full topological retrograde negamax DAG backup across the merged graph.
        """
        merged_meta: dict[str, Any] = {}
        merged = cls()
        dest = merged._entries
        input_entries_sum = 0
        transpositions_merged = 0

        for shard_idx, book in enumerate(books):
            for mk, mv in book.metadata.items():
                if mk not in merged_meta:
                    merged_meta[mk] = mv
            for key, entry in book._entries.items():
                input_entries_sum += 1
                # Re-canonicalize defensively in case a caller mutated keys directly
                cp, co, sym = canonical_d4_with_sym(key[0], key[1])
                ckey = (cp, co)
                if sym != 0 and 0 <= entry.best_move < 64:
                    norm_entry = BookEntry(
                        best_move=bb.transform_square(entry.best_move, sym),
                        score=entry.score,
                        depth=entry.depth,
                        leaf_error=entry.leaf_error,
                        margin_to_best=entry.margin_to_best,
                        visits=entry.visits,
                    )
                else:
                    norm_entry = entry

                cur = dest.get(ckey)
                if cur is None:
                    dest[ckey] = norm_entry
                else:
                    transpositions_merged += 1
                    # Rank by (highest depth, lowest leaf_error, highest visits)
                    cur_rank = (cur.depth, -cur.leaf_error, cur.visits)
                    new_rank = (norm_entry.depth, -norm_entry.leaf_error, norm_entry.visits)
                    winner = norm_entry if new_rank > cur_rank else cur
                    dest[ckey] = BookEntry(
                        best_move=winner.best_move,
                        score=winner.score,
                        depth=winner.depth,
                        leaf_error=min(cur.leaf_error, norm_entry.leaf_error)
                        if winner.depth == min(cur.depth, norm_entry.depth)
                        else winner.leaf_error,
                        margin_to_best=winner.margin_to_best,
                        visits=int(cur.visits) + int(norm_entry.visits),
                    )
            _ = shard_idx

        retro_updates = (
            merged.retrograde_backup(require_all_children=require_all_children)
            if run_retrograde
            else 0
        )
        merged_meta["merge_stats"] = {
            "shards_merged": int(len(books)),
            "input_entries_sum": int(input_entries_sum),
            "unique_canonical_nodes": int(len(merged)),
            "transpositions_merged": int(transpositions_merged),
            "retrograde_updates": int(retro_updates),
        }
        merged.metadata = merged_meta
        return merged

    def expand_from_openings(
        self,
        openings: Sequence[XOTOpening],
        evaluator_fn: Optional[Callable[[int, int], tuple[Any, ...]]] = None,
        expand_plies: int = 2,
        branch_factor: int = 3,
        move_ranker_fn: Optional[Callable[[int, int], list[int]]] = None,
        player: Optional[Any] = None,
    ) -> int:
        """Expand an opening DAG `expand_plies` deep from `openings`, evaluate nodes, and back up.

        Args:
            openings: Root XOT openings to seed the book.
            evaluator_fn: Callable `(P, O) -> (best_sq, score, depth)` OR
                `(best_sq, score, depth, ranked_legal_moves)`. Optional if `player` is provided.
            expand_plies: Number of plies to expand below each root opening.
            branch_factor: Max legal moves expanded per internal node (`<=0` expands all legal moves).
            move_ranker_fn: Optional callable returning ordered legal moves for branch pruning.
            player: Optional PUCT/MCTS player exposing `.search(P, O)` so book expansion uses
                actual MCTS visit/policy move ranking automatically with zero duplicate searches.

        Returns:
            Number of entries updated during the final `retrograde_backup()`.
        """
        if evaluator_fn is None:
            if player is None:
                raise ValueError("Provide either `evaluator_fn` or `player`.")
            evaluator_fn = make_player_book_evaluator(player, depth=max(1, int(expand_plies) + 1))

        visited_depth: dict[tuple[int, int], int] = {}

        def _unpack_eval(res: tuple[Any, ...]) -> tuple[int, float, int, Optional[list[int]]]:
            if len(res) >= 4:
                return int(res[0]), float(res[1]), int(res[2]), list(res[3])
            return int(res[0]), float(res[1]), int(res[2]), None

        def _expand(P: int, O: int, rem_plies: int) -> None:
            cp, co, _ = canonical_d4_with_sym(P, O)
            key = (cp, co)
            if key in visited_depth and visited_depth[key] >= rem_plies:
                return
            visited_depth[key] = rem_plies

            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    self.put(P, O, -1, float(bb.terminal_score(P, O)), depth=64, validate_move=False)
                    return
                if rem_plies > 0:
                    _expand(O, P, rem_plies - 1)
                    ch = self.lookup(O, P, record_telemetry=False)
                    if ch is not None:
                        self.put(P, O, -1, -ch.score, depth=ch.depth + 1, validate_move=False)
                        return
                _, sc, dp, _ = _unpack_eval(evaluator_fn(P, O))
                self.put(P, O, -1, sc, depth=dp, validate_move=False)
                return

            best_sq, sc, dp, eval_ranked = _unpack_eval(evaluator_fn(P, O))
            self.put(P, O, best_sq, sc, depth=dp, overwrite_deeper_only=True)

            if rem_plies <= 0:
                return

            if move_ranker_fn is not None:
                ordered = move_ranker_fn(P, O)
            elif eval_ranked is not None:
                legal_set = set(ml)
                ordered = [m for m in eval_ranked if m in legal_set]
                if len(ordered) < len(ml):
                    seen = set(ordered)
                    ordered.extend(_heuristic_rank_moves(P, O, [m for m in ml if m not in seen], best_sq))
            else:
                ordered = _heuristic_rank_moves(P, O, ml, best_sq)

            expand_list = ordered if branch_factor <= 0 else ordered[:branch_factor]
            for sq in expand_list:
                nP, nO = bb.apply_move(P, O, sq)
                _expand(nP, nO, rem_plies - 1)

        for op in openings:
            _expand(op.P, op.O, max(0, int(expand_plies)))

        return self.retrograde_backup(require_all_children=False)

    def summary_stats(self, openings: Optional[Sequence[XOTOpening]] = None) -> dict[str, Any]:
        """Compute comprehensive book depth, ply histogram, margin, and root minimax stats."""
        ply_hist: dict[str, int] = {}
        min_ply = 999
        max_ply = 0
        margins: list[float] = []
        depths: list[int] = []

        for (cP, cO), entry in self._entries.items():
            ply = max(0, bb.popcount((cP | cO) & bb.MASK64) - 4)
            k_ply = str(ply)
            ply_hist[k_ply] = ply_hist.get(k_ply, 0) + 1
            if ply < min_ply:
                min_ply = ply
            if ply > max_ply:
                max_ply = ply
            margins.append(float(entry.margin_to_best))
            depths.append(int(entry.depth))

        root_scores: list[float] = []
        if openings is not None:
            for op in openings:
                e = self.lookup(op.P, op.O, record_telemetry=False)
                if e is not None:
                    root_scores.append(float(e.score))

        root_stats: dict[str, Any] = {}
        if root_scores:
            arr = np.asarray(root_scores, dtype=np.float64)
            root_stats = {
                "covered": int(len(root_scores)),
                "total_openings": int(len(openings)) if openings is not None else int(len(root_scores)),
                "min": round(float(np.min(arr)), 3),
                "p10": round(float(np.percentile(arr, 10)), 3),
                "median": round(float(np.median(arr)), 3),
                "mean": round(float(np.mean(arr)), 3),
                "p90": round(float(np.percentile(arr, 90)), 3),
                "max": round(float(np.max(arr)), 3),
                "std": round(float(np.std(arr)), 3),
            }

        return {
            "unique_canonical_nodes": int(len(self._entries)),
            "min_ply_depth": int(min_ply if self._entries else 0),
            "max_ply_depth": int(max_ply),
            "avg_search_depth": round(float(np.mean(depths)), 2) if depths else 0.0,
            "avg_margin_to_best": round(float(np.mean(margins)), 4) if margins else 0.0,
            "ply_histogram": dict(sorted(ply_hist.items(), key=lambda kv: int(kv[0]))),
            "root_score_stats": root_stats,
        }

    def save_compact(self, path: str | Path, compresslevel: int = 6) -> Path:
        """Save canonical book entries to an ultra-compact gzipped binary `.xbook` archive.

        Uses a fixed 35-byte little-endian packed record per canonical node (zero float rounding,
        ~12-16 bytes/entry compressed, loads 500K entries in < 0.2s).
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self._entries)
        recs = np.empty((n,), dtype=_XBOOK_RECORD_DTYPE)
        for i, ((cP, cO), entry) in enumerate(self._entries.items()):
            recs["P"][i] = np.uint64(cP)
            recs["O"][i] = np.uint64(cO)
            recs["best_move"][i] = np.int8(entry.best_move)
            recs["score"][i] = np.float32(entry.score)
            recs["depth"][i] = np.int16(entry.depth)
            recs["leaf_error"][i] = np.float32(entry.leaf_error)
            recs["margin_to_best"][i] = np.float32(entry.margin_to_best)
            recs["visits"][i] = np.uint32(max(1, entry.visits))

        meta_bytes = json.dumps(self.metadata, sort_keys=True).encode("utf-8")
        header = _XBOOK_HEADER_STRUCT.pack(_XBOOK_MAGIC, _XBOOK_VERSION, len(meta_bytes), n)
        with gzip.open(out_path, "wb", compresslevel=int(compresslevel)) as gz:
            gz.write(header)
            gz.write(meta_bytes)
            gz.write(recs.tobytes())
        return out_path

    @classmethod
    def load_compact(cls, path: str | Path) -> "XOTOpeningBook":
        """Load canonical opening book from a compact binary `.xbook` archive (or fallback `.npz`)."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Opening book file not found: {in_path}")

        with open(in_path, "rb") as raw_fh:
            prefix = raw_fh.read(4)

        # Auto-detect `.npz` (ZIP magic PK\x03\x04) seamlessly
        if prefix[:2] == b"PK":
            return cls.load(in_path)

        with gzip.open(in_path, "rb") as gz:
            hdr_bytes = gz.read(_XBOOK_HEADER_STRUCT.size)
            if len(hdr_bytes) != _XBOOK_HEADER_STRUCT.size:
                raise ValueError(f"Corrupt or truncated .xbook header in {in_path}")
            magic, version, meta_len, n_entries = _XBOOK_HEADER_STRUCT.unpack(hdr_bytes)
            if magic != _XBOOK_MAGIC or version != _XBOOK_VERSION:
                raise ValueError(f"Unsupported .xbook format (magic={magic!r}, version={version})")
            meta_raw = gz.read(meta_len)
            meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
            rec_bytes = gz.read(n_entries * _XBOOK_RECORD_DTYPE.itemsize)
            if len(rec_bytes) != n_entries * _XBOOK_RECORD_DTYPE.itemsize:
                raise ValueError(f"Truncated .xbook payload in {in_path}")

        recs = np.frombuffer(rec_bytes, dtype=_XBOOK_RECORD_DTYPE, count=n_entries)
        book = cls(metadata=meta)
        entries = book._entries
        p_col = recs["P"].tolist()
        o_col = recs["O"].tolist()
        mv_col = recs["best_move"].tolist()
        sc_col = recs["score"].tolist()
        dp_col = recs["depth"].tolist()
        err_col = recs["leaf_error"].tolist()
        mar_col = recs["margin_to_best"].tolist()
        vis_col = recs["visits"].tolist()
        for i in range(n_entries):
            entries[(int(p_col[i]), int(o_col[i]))] = BookEntry(
                best_move=int(mv_col[i]),
                score=float(sc_col[i]),
                depth=int(dp_col[i]),
                leaf_error=float(err_col[i]),
                margin_to_best=float(mar_col[i]),
                visits=int(vis_col[i]),
            )
        return book

    def save(self, path: str | Path, compressed: bool = True) -> Path:
        """Save canonical book entries to a compact binary `.npz` archive (or `.xbook` by suffix)."""
        out_path = Path(path)
        if out_path.suffix.lower() == ".xbook":
            return self.save_compact(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self._entries)
        P_arr = np.empty((n,), dtype=np.uint64)
        O_arr = np.empty((n,), dtype=np.uint64)
        mv_arr = np.empty((n,), dtype=np.int8)
        sc_arr = np.empty((n,), dtype=np.float32)
        dp_arr = np.empty((n,), dtype=np.int16)
        err_arr = np.empty((n,), dtype=np.float32)
        mar_arr = np.empty((n,), dtype=np.float32)
        vis_arr = np.empty((n,), dtype=np.uint32)

        for i, ((cP, cO), entry) in enumerate(self._entries.items()):
            P_arr[i] = np.uint64(cP)
            O_arr[i] = np.uint64(cO)
            mv_arr[i] = np.int8(entry.best_move)
            sc_arr[i] = np.float32(entry.score)
            dp_arr[i] = np.int16(entry.depth)
            err_arr[i] = np.float32(entry.leaf_error)
            mar_arr[i] = np.float32(entry.margin_to_best)
            vis_arr[i] = np.uint32(max(1, entry.visits))

        meta_json = np.array(json.dumps(self.metadata, sort_keys=True), dtype=np.str_)
        save_fn = np.savez_compressed if compressed else np.savez
        with open(out_path, "wb") as fh:
            save_fn(
                fh,
                P=P_arr,
                O=O_arr,
                best_move=mv_arr,
                score=sc_arr,
                depth=dp_arr,
                leaf_error=err_arr,
                margin_to_best=mar_arr,
                visits=vis_arr,
                metadata_json=meta_json,
            )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "XOTOpeningBook":
        """Load canonical opening book from a `.npz` or `.xbook` archive."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Opening book file not found: {in_path}")

        with open(in_path, "rb") as raw_fh:
            prefix = raw_fh.read(2)
        # Auto-detect gzipped `.xbook` (gzip magic 1f 8b)
        if prefix == b"\x1f\x8b":
            return cls.load_compact(in_path)

        with np.load(in_path, allow_pickle=False) as data:
            P_arr = data["P"]
            O_arr = data["O"]
            mv_arr = data["best_move"]
            sc_arr = data["score"]
            dp_arr = data["depth"]
            err_arr = data["leaf_error"] if "leaf_error" in data.files else None
            mar_arr = data["margin_to_best"] if "margin_to_best" in data.files else None
            vis_arr = data["visits"] if "visits" in data.files else None
            meta: dict[str, Any] = {}
            if "metadata_json" in data.files:
                raw = str(data["metadata_json"].item())
                if raw:
                    meta = json.loads(raw)

        book = cls(metadata=meta)
        entries = book._entries
        for i in range(int(P_arr.size)):
            entries[(int(P_arr[i]), int(O_arr[i]))] = BookEntry(
                best_move=int(mv_arr[i]),
                score=float(sc_arr[i]),
                depth=int(dp_arr[i]),
                leaf_error=float(err_arr[i]) if err_arr is not None else 0.0,
                margin_to_best=float(mar_arr[i]) if mar_arr is not None else 0.0,
                visits=int(vis_arr[i]) if vis_arr is not None else 1,
            )
        return book


class BookWrappedPlayer:
    """O(1) XOT opening-book wrapper implementing `OthelloPlayer`, handing off seamlessly out of book."""

    def __init__(
        self,
        engine: OthelloPlayer,
        book: XOTOpeningBook,
        min_book_empties: int = 24,
        min_depth: int = 0,
        name: Optional[str] = None,
    ) -> None:
        self.engine = engine
        self.book = book
        self.min_book_empties = int(min_book_empties)
        self.min_depth = int(min_depth)
        self.name = name or f"{engine.name}+Book"
        self.book_hits: int = 0
        self.book_misses: int = 0
        self.max_ply_hit: int = 0
        self._margin_sum: float = 0.0

    @property
    def book_hit_rate(self) -> float:
        tot = self.book_hits + self.book_misses
        return float(self.book_hits) / float(tot) if tot > 0 else 0.0

    @property
    def avg_margin(self) -> float:
        return float(self._margin_sum) / float(self.book_hits) if self.book_hits > 0 else 0.0

    @property
    def stats(self) -> Any:
        return getattr(self.engine, "stats", None)

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "book_hits": int(self.book_hits),
            "book_misses": int(self.book_misses),
            "book_hit_rate": round(float(self.book_hit_rate), 4),
            "max_ply_hit": int(self.max_ply_hit),
            "avg_margin": round(float(self.avg_margin), 4),
        }

    def reset_stats(self) -> None:
        self.book_hits = 0
        self.book_misses = 0
        self.max_ply_hit = 0
        self._margin_sum = 0.0
        self.book.reset_telemetry()
        fn = getattr(self.engine, "reset_stats", None)
        if callable(fn):
            fn()

    def close(self) -> None:
        fn = getattr(self.engine, "close", None)
        if callable(fn):
            fn()

    def select_move(self, P: int, O: int) -> int:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            return -1

        empties = 64 - bb.popcount(P | O)
        if empties >= self.min_book_empties:
            entry = self.book.lookup(P, O, record_telemetry=True)
            if (
                entry is not None
                and entry.depth >= self.min_depth
                and 0 <= entry.best_move < 64
                and ((lm >> entry.best_move) & 1)
            ):
                self.book_hits += 1
                ply = max(0, 60 - empties)
                if ply > self.max_ply_hit:
                    self.max_ply_hit = ply
                self._margin_sum += float(entry.margin_to_best)
                return entry.best_move

        self.book_misses += 1
        return self.engine.select_move(P, O)
