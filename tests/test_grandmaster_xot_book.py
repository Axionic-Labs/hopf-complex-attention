"""Comprehensive verification suite for Championship Deep Retrograde XOT Opening Book System.

Verifies:
1. Canonical D4 transposition merging across all 8 symmetries & 4 shards (deduplication,
   highest-depth / lowest-`leaf_error` arbitration, cumulative visits, 8-way untransform).
2. Lossless-line priority frontier expansion (`expand_lossless_frontier`):
   - expands moves within `deviation_margin` discs of optimal play and strictly prunes blunders,
   - prioritizes high-transposition canonical D4 hubs over isolated equal-regret states,
   - accurately populates `leaf_error` and `margin_to_best`.
3. Multi-shard merge (`XOTOpeningBook.merge_books`) + exact topological retrograde negamax DAG
   correctness on a 2-ply synthetic known minimax DAG with cross-shard D4-rotated transpositions.
4. Compact binary `.xbook` save/load (`save_compact` / `load_compact`) bit-exactness across all
   fields + cross-format `.npz`/`.xbook` auto-detection + fast O(1) lookup telemetry
   (`book_hits`, `book_misses`, `max_ply_hit`, `avg_margin`).
5. Live `--smoke` CLI execution of `scripts/build_grandmaster_xot_book.py` (< 15s on CPU),
   verifying 2-shard merge, `.xbook` reload, JSON summary schema, and legal `BookWrappedPlayer` play.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import XOTOpening, generate_balanced_xot_openings
from othello_hopf.search.edax_bridge import CppPVSPlayer
from othello_hopf.search.xot_book import (
    BookEntry,
    BookWrappedPlayer,
    XOTOpeningBook,
    canonical_d4_with_sym,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOK_SCRIPT = REPO_ROOT / "scripts" / "build_grandmaster_xot_book.py"


def test_d4_transposition_merging_across_all_8_symmetries() -> None:
    """All 8 D4 symmetries inserted across 4 shards merge into 1 canonical entry with best depth/error."""
    openings = generate_balanced_xot_openings(num_openings=2, ply=8, seed=101, eval_depth=0)
    op = openings[0]
    P0, O0 = op.P, op.O
    ml = bb.legal_moves_list(P0, O0)
    assert len(ml) >= 3
    mv_weak, mv_best, mv_tie = ml[0], ml[1], ml[2]

    # Shard 0: shallow depth=6 (sym=0 & sym=1)
    s0 = XOTOpeningBook(metadata={"shard": 0})
    for sym in (0, 1):
        s0.put(
            bb.transform_bitboard(P0, sym),
            bb.transform_bitboard(O0, sym),
            best_move=bb.transform_square(mv_weak, sym),
            score=1.0,
            depth=6,
            leaf_error=1.5,
            margin_to_best=0.5,
            visits=2,
        )

    # Shard 1: deeper depth=14, higher leaf_error=1.2 (sym=2 & sym=3)
    s1 = XOTOpeningBook(metadata={"shard": 1})
    for sym in (2, 3):
        s1.put(
            bb.transform_bitboard(P0, sym),
            bb.transform_bitboard(O0, sym),
            best_move=bb.transform_square(mv_tie, sym),
            score=3.25,
            depth=14,
            leaf_error=1.2,
            margin_to_best=1.0,
            visits=3,
        )

    # Shard 2: same max depth=14, STRICTLY LOWER leaf_error=0.15 -> MUST WIN! (sym=4 & sym=5)
    s2 = XOTOpeningBook(metadata={"shard": 2})
    for sym in (4, 5):
        s2.put(
            bb.transform_bitboard(P0, sym),
            bb.transform_bitboard(O0, sym),
            best_move=bb.transform_square(mv_best, sym),
            score=5.75,
            depth=14,
            leaf_error=0.15,
            margin_to_best=2.4,
            visits=5,
        )

    # Shard 3: depth=10 (sym=6 & sym=7)
    s3 = XOTOpeningBook(metadata={"shard": 3})
    for sym in (6, 7):
        s3.put(
            bb.transform_bitboard(P0, sym),
            bb.transform_bitboard(O0, sym),
            best_move=bb.transform_square(mv_weak, sym),
            score=-1.0,
            depth=10,
            leaf_error=0.05,
            margin_to_best=0.8,
            visits=4,
        )

    merged = XOTOpeningBook.merge_books([s0, s1, s2, s3], run_retrograde=True)
    assert len(merged) == 1
    mstats = merged.metadata["merge_stats"]
    assert mstats["shards_merged"] == 4
    assert mstats["input_entries_sum"] == 4
    assert mstats["transpositions_merged"] == 3

    # Verify exact 8-way D4 lookup & inverse-symmetry untransform on ALL 8 orientations!
    merged.reset_telemetry()
    for sym in range(8):
        ps = bb.transform_bitboard(P0, sym)
        os_ = bb.transform_bitboard(O0, sym)
        entry = merged.lookup(ps, os_)
        assert entry is not None, f"Missing lookup for sym={sym}"
        expected_mv = bb.transform_square(mv_best, sym)
        assert entry.best_move == expected_mv
        assert ((bb.legal_moves(ps, os_) >> entry.best_move) & 1) == 1
        assert math.isclose(entry.score, 5.75, abs_tol=1e-5)
        assert entry.depth == 14
        assert math.isclose(entry.leaf_error, 0.15, abs_tol=1e-5)
        assert math.isclose(entry.margin_to_best, 2.4, abs_tol=1e-5)
        assert entry.visits == (2 + 3 + 5 + 4)

    # Check telemetry recorded all 8 hits + 1 miss on an absent board
    assert merged.lookup(bb.INITIAL_P, bb.INITIAL_O) is None
    assert merged.book_hits == 8
    assert merged.book_misses == 1
    assert merged.max_ply_hit == 8
    assert math.isclose(merged.avg_margin, 2.4, abs_tol=1e-5)


def test_lossless_frontier_priority_ordering_and_blunder_pruning() -> None:
    """Verify `expand_lossless_frontier` expands within `deviation_margin`, prunes blunders,
    and prioritizes high-transposition hubs over equal-regret isolated nodes."""
    openings = generate_balanced_xot_openings(num_openings=1, ply=8, seed=202, eval_depth=0)
    op = openings[0]
    P0, O0 = op.P, op.O
    cP0, cO0, _ = canonical_d4_with_sym(P0, O0)
    root_ml = bb.legal_moves_list(cP0, cO0)
    assert len(root_ml) >= 3

    mv_opt, mv_tight, mv_blunder = root_ml[0], root_ml[1], root_ml[2]
    c_opt = canonical_d4_with_sym(*bb.apply_move(cP0, cO0, mv_opt))[:2]
    c_tight = canonical_d4_with_sym(*bb.apply_move(cP0, cO0, mv_tight))[:2]
    c_blunder = canonical_d4_with_sym(*bb.apply_move(cP0, cO0, mv_blunder))[:2]
    assert len({c_opt, c_tight, c_blunder}) == 3

    eval_order: list[tuple[int, int]] = []

    def _synthetic_eval(P: int, O: int) -> tuple[int, float, int, list[tuple[int, float]], float]:
        key = canonical_d4_with_sym(P, O)[:2]
        eval_order.append(key)
        ml = bb.legal_moves_list(P, O)
        if key == (cP0, cO0):
            # Optimal=+4.0 (regret 0.0), Tight=+2.0 (regret 2.0 <= 2.5), Blunder=-8.0 (regret 12.0 > 2.5)
            scored = [(mv_opt, 4.0), (mv_tight, 2.0), (mv_blunder, -8.0)]
            for m in ml:
                if m not in (mv_opt, mv_tight, mv_blunder):
                    scored.append((m, -10.0))
            return mv_opt, 4.0, 10, scored, 0.05
        # For children, return best move with sharp 4-disc gap so only principal grandchild expands
        scored = [(ml[0], -1.0)] + [(m, -6.0) for m in ml[1:]]
        return ml[0], -1.0, 10, scored, 0.05

    book = XOTOpeningBook()
    stats = book.expand_lossless_frontier(
        [op],
        evaluator_fn=_synthetic_eval,
        max_expand_plies=2,
        max_nodes=12,
        deviation_margin=2.5,
        max_branch_per_node=4,
        backup_interval=0,
    )
    assert stats["nodes_evaluated"] >= 3
    # Optimal and tight-margin children MUST be expanded; blunder child MUST be pruned!
    assert (c_opt[0], c_opt[1]) in book
    assert (c_tight[0], c_tight[1]) in book
    assert (c_blunder[0], c_blunder[1]) not in book
    # Priority order: root first, then lowest-regret optimal child (0.0) BEFORE tight child (2.0)!
    assert eval_order[0] == (cP0, cO0)
    assert eval_order.index(c_opt) < eval_order.index(c_tight)

    root_entry = book.lookup(P0, O0, record_telemetry=False)
    assert root_entry is not None
    assert math.isclose(root_entry.leaf_error, 0.05, abs_tol=1e-4)

    # --- Transposition hub priority check ---
    # Find 2 distinct ply-6 boards that share a canonical ply-7 transposition child H
    # (in Othello, (B1, W1, B2) and (B2, W1, B1) frequently transpose at 3-ply horizon!).
    p1, o1 = bb.apply_move(bb.INITIAL_P, bb.INITIAL_O, bb.str_to_sq("f5"))
    p1, o1 = bb.apply_move(p1, o1, bb.str_to_sq("d6"))
    p1, o1 = bb.apply_move(p1, o1, bb.str_to_sq("c5"))
    grandchild_parents: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for m1 in bb.legal_moves_list(p1, o1):
        p2, o2 = bb.apply_move(p1, o1, m1)
        for m2 in bb.legal_moves_list(p2, o2):
            p3, o3 = bb.apply_move(p2, o2, m2)
            for m3 in bb.legal_moves_list(p3, o3):
                p4, o4 = bb.apply_move(p3, o3, m3)
                gk = canonical_d4_with_sym(p4, o4)[:2]
                grandchild_parents.setdefault(gk, []).append((p3, o3, m3))
    hub_key = None
    for gk, plist in grandchild_parents.items():
        distinct_parents = {canonical_d4_with_sym(x[0], x[1])[:2] for x in plist}
        if len(distinct_parents) >= 2:
            hub_key = gk
            break
    assert hub_key is not None, "Expected a shared canonical transposition child"

    # Build 2 distinct root openings that both have `hub_key` as a 0-regret child, while the first
    # root ALSO has an isolated 0-regret child `iso_key`.
    seen_p = set()
    two_roots: list[XOTOpening] = []
    hub_moves: dict[tuple[int, int], int] = {}
    for cp1, co1, m2 in grandchild_parents[hub_key]:
        pk = canonical_d4_with_sym(cp1, co1)[:2]
        if pk not in seen_p:
            seen_p.add(pk)
            # Map m2 into canonical pk orientation
            _, _, s_p = canonical_d4_with_sym(cp1, co1)
            hub_moves[pk] = bb.transform_square(m2, s_p)
            two_roots.append(XOTOpening(moves=(), P=cp1, O=co1))
            if len(two_roots) == 2:
                break

    hub_eval_order: list[tuple[int, int]] = []
    iso_key_holder: list[tuple[int, int]] = []

    def _hub_eval(P: int, O: int) -> tuple[int, float, int, list[tuple[int, float]], float]:
        key = canonical_d4_with_sym(P, O)[:2]
        hub_eval_order.append(key)
        ml = bb.legal_moves_list(P, O)
        if key in hub_moves:
            hm = hub_moves[key]
            # Give hub move and one alternative move identical 0.0 regret!
            other = [m for m in ml if m != hm]
            scored = [(hm, 2.0)]
            if other and not iso_key_holder:
                scored.append((other[0], 2.0))
                iso_key_holder.append(canonical_d4_with_sym(*bb.apply_move(P, O, other[0]))[:2])
            for m in other[1:]:
                scored.append((m, -9.0))
            return hm, 2.0, 8, scored, 0.0
        return ml[0], 0.0, 8, [(ml[0], 0.0)], 0.0

    hub_book = XOTOpeningBook()
    hub_book.expand_lossless_frontier(
        two_roots,
        evaluator_fn=_hub_eval,
        max_expand_plies=1,
        max_nodes=3,  # Evaluate both roots (2) + ONLY 1 child -> MUST pick shared transposition hub!
        deviation_margin=2.5,
        max_branch_per_node=4,
        backup_interval=0,
    )
    assert len(iso_key_holder) == 1
    assert hub_eval_order[2] == hub_key, (
        f"Expected high-transposition hub to be expanded before isolated child! order={hub_eval_order}"
    )


def test_multi_shard_merge_and_exact_retrograde_negamax_dag() -> None:
    """Verify exact 2-ply topological retrograde negamax DAG across 3 shards with D4 rotations."""
    op = generate_balanced_xot_openings(num_openings=1, ply=8, seed=303, eval_depth=0)[0]
    P0, O0 = op.P, op.O
    ml0 = bb.legal_moves_list(P0, O0)
    assert len(ml0) >= 3

    # Construct exact ground-truth leaf scores at ply 10 (grandchildren of root), distributed
    # across 3 shards in arbitrary D4 orientations!
    # At root (ply 8, MAX): best_root_sc = max_{m1 in ml0} ( - max_{m2 in ml1} ( - leaf_score(m1, m2) ) )
    # Notice: leaf_score is from ply-10 STM's perspective (= root's side!), so:
    #   ply-9 child score (opp STM) = max_{m2} (-leaf_score(m1, m2))
    #   ply-8 root score  (our STM) = max_{m1} (-child_score(m1)) = max_{m1} min_{m2} leaf_score(m1, m2)!
    shards = [XOTOpeningBook(metadata={"shard": i}) for i in range(3)]

    # Deliberately poison root in Shard 0 with wrong shallow move & score (depth=2)
    shards[0].put(P0, O0, best_move=ml0[0], score=-15.0, depth=2, leaf_error=3.0)

    expected_child_scores: dict[int, float] = {}
    leaf_idx = 0
    for idx1, m1 in enumerate(ml0):
        cP, cO = bb.apply_move(P0, O0, m1)
        ml1 = bb.legal_moves_list(cP, cO)
        assert ml1, "Expected non-pass ply-9 midgame child"
        # Poison ply-9 intermediate node with shallow wrong estimate in Shard (idx1 % 3)
        shards[idx1 % 3].put(cP, cO, best_move=ml1[0], score=20.0, depth=4, leaf_error=2.0)

        opp_child_vals: list[float] = []
        for idx2, m2 in enumerate(ml1):
            gP, gO = bb.apply_move(cP, cO, m2)
            ml2 = bb.legal_moves_list(gP, gO)
            gm = ml2[0] if ml2 else -1
            # Make idx1 == 2 strictly optimal for root: min_{m2} leaf = +7.5;
            # Make idx1 == 1 second-best for root: min_{m2} leaf = +3.0;
            # Make all other idx1 worse: min_{m2} leaf = -4.0 - idx1.
            if idx1 == 2:
                leaf_sc = 7.5 + float(idx2)  # min over m2 is +7.5 -> opp max(-leaf) = -7.5 -> root = +7.5!
            elif idx1 == 1:
                leaf_sc = 3.0 + float(idx2)  # min over m2 is +3.0 -> opp max(-leaf) = -3.0 -> root = +3.0!
            else:
                leaf_sc = -4.0 - float(idx1) + float(idx2)

            # Rotate grandchild into a non-trivial D4 symmetry and place in shard (leaf_idx % 3)
            sym = (leaf_idx % 7) + 1
            shards[leaf_idx % 3].put(
                bb.transform_bitboard(gP, sym),
                bb.transform_bitboard(gO, sym),
                best_move=bb.transform_square(gm, sym) if gm >= 0 else -1,
                score=leaf_sc,
                depth=12,
                leaf_error=0.25,
                validate_move=(gm >= 0),
            )
            opp_child_vals.append(-leaf_sc)
            leaf_idx += 1

        expected_child_scores[m1] = max(opp_child_vals)

    # Merge all 3 shards with full topological retrograde negamax DAG backup!
    merged = XOTOpeningBook.merge_books(shards, run_retrograde=True, require_all_children=True)

    # 1. Verify EVERY ply-9 intermediate child matches exact negamax from its D4-rotated leaves
    for m1 in ml0:
        cP, cO = bb.apply_move(P0, O0, m1)
        ce = merged.lookup(cP, cO, record_telemetry=False)
        assert ce is not None
        assert math.isclose(ce.score, expected_child_scores[m1], abs_tol=1e-5)
        assert ce.depth == 13  # min(leaf depth=12) + 1

    # 2. Verify ply-8 root recovered exact ground-truth move, score (+7.5), depth (14), & margin (4.5)!
    re = merged.lookup(P0, O0, record_telemetry=False)
    assert re is not None
    assert re.best_move == ml0[2]
    assert math.isclose(re.score, 7.5, abs_tol=1e-5)
    assert re.depth == 14  # min(child depth=13) + 1
    assert math.isclose(re.margin_to_best, 7.5 - 3.0, abs_tol=1e-5)
    assert math.isclose(re.leaf_error, 0.25, abs_tol=1e-5)


def test_compact_xbook_save_load_bit_exact_and_telemetry(tmp_path: Path) -> None:
    """Verify `.xbook` compact binary round-trip is bit-exact across all fields + cross-format safe."""
    openings = generate_balanced_xot_openings(num_openings=6, ply=8, seed=404, eval_depth=0)
    book = XOTOpeningBook(metadata={"version": "championship", "sims": 1024, "tags": ["d4", "lossless"]})

    expected: list[tuple[int, int, BookEntry]] = []
    for idx, op in enumerate(openings):
        ml = bb.legal_moves_list(op.P, op.O)
        mv = ml[idx % len(ml)]
        sc = float(-12.25 + 4.5 * idx)
        dp = 10 + idx
        err = float(0.125 * (idx + 1))
        mar = float(0.75 * (idx + 1))
        vis = 1 + 7 * idx
        book.put(
            op.P,
            op.O,
            best_move=mv,
            score=sc,
            depth=dp,
            leaf_error=err,
            margin_to_best=mar,
            visits=vis,
        )
        expected.append((op.P, op.O, BookEntry(mv, sc, dp, err, mar, vis)))

    xbook_path = tmp_path / "grandmaster.xbook"
    book.save_compact(xbook_path)
    assert xbook_path.exists() and xbook_path.stat().st_size > 0

    reloaded = XOTOpeningBook.load_compact(xbook_path)
    assert len(reloaded) == len(book)
    assert reloaded.metadata == book.metadata

    # Also verify cross-format safety: `load()` auto-detects `.xbook` and `load_compact()` detects `.npz`!
    via_load = XOTOpeningBook.load(xbook_path)
    assert len(via_load) == len(book)
    npz_path = tmp_path / "legacy.npz"
    book.save(npz_path)
    via_compact = XOTOpeningBook.load_compact(npz_path)
    assert len(via_compact) == len(book)

    for P, O, exp in expected:
        got = reloaded.lookup(P, O)
        assert got is not None
        assert got.best_move == exp.best_move
        assert math.isclose(got.score, exp.score, abs_tol=1e-6)
        assert got.depth == exp.depth
        assert math.isclose(got.leaf_error, exp.leaf_error, abs_tol=1e-6)
        assert math.isclose(got.margin_to_best, exp.margin_to_best, abs_tol=1e-6)
        assert got.visits == exp.visits

    # Verify O(1) lookup telemetry on BookOpeningBook and BookWrappedPlayer
    assert reloaded.book_hits == len(expected)
    assert reloaded.book_misses == 0
    assert reloaded.max_ply_hit == 8
    exp_avg_margin = sum(e.margin_to_best for _, _, e in expected) / len(expected)
    assert math.isclose(reloaded.avg_margin, exp_avg_margin, abs_tol=1e-5)

    wrapped = BookWrappedPlayer(
        engine=CppPVSPlayer(depth=1, exact_empties=0),
        book=reloaded,
        min_book_empties=24,
    )
    mv_out = wrapped.select_move(openings[0].P, openings[0].O)
    assert mv_out == expected[0][2].best_move
    assert wrapped.book_hits == 1
    assert wrapped.max_ply_hit == 8
    assert math.isclose(wrapped.avg_margin, expected[0][2].margin_to_best, abs_tol=1e-5)


def test_build_grandmaster_xot_book_cli_smoke(tmp_path: Path) -> None:
    """Run live `scripts/build_grandmaster_xot_book.py --smoke` on CPU and verify full pipeline."""
    out_book = tmp_path / "smoke_gm.xbook"
    out_summary = tmp_path / "smoke_gm_summary.json"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(BOOK_SCRIPT),
            "--smoke",
            "--out",
            str(out_book),
            "--summary-out",
            str(out_summary),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Smoke CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert elapsed < 30.0, f"Smoke CLI unexpectedly slow: {elapsed:.2f}s"
    assert out_book.exists() and out_book.stat().st_size > 0
    assert out_summary.exists()

    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    for key in (
        "unique_canonical_nodes",
        "transpositions_merged",
        "max_ply_depth",
        "root_score_stats",
        "entries_per_sec",
        "shard_reports",
    ):
        assert key in summary, f"Missing summary key {key!r}"

    assert summary["unique_canonical_nodes"] >= 8
    assert summary["max_ply_depth"] >= 9
    assert len(summary["shard_reports"]) == 2
    assert summary["entries_per_sec"] > 0.0
    assert summary["root_score_stats"]["covered"] == 8

    # Reload `.xbook` and verify BookWrappedPlayer serves legal book moves on the generated openings
    loaded = XOTOpeningBook.load_compact(out_book)
    assert len(loaded) == summary["unique_canonical_nodes"]

    ops = generate_balanced_xot_openings(num_openings=8, ply=8, seed=20261229, eval_depth=0)
    wrapped = BookWrappedPlayer(engine=CppPVSPlayer(depth=1, exact_empties=0), book=loaded)
    for op in ops:
        sq = wrapped.select_move(op.P, op.O)
        assert ((bb.legal_moves(op.P, op.O) >> sq) & 1) == 1
    assert wrapped.book_hits == len(ops)
    assert wrapped.book_hit_rate == pytest.approx(1.0)
