"""Balanced 8-ply XOT opening loader and deterministic generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from . import bitboard as bb


@dataclass(frozen=True)
class XOTOpening:
    """An 8-ply Othello opening."""

    moves: tuple[int, ...]
    P: int
    O: int
    eval_score: float = 0.0

    @property
    def move_str(self) -> str:
        return "".join(bb.sq_to_str(m) for m in self.moves)


def replay_moves(moves: list[int] | tuple[int, ...]) -> tuple[int, int]:
    """Replay a move list from the initial position and return (P, O) for side to move."""
    P, O = bb.INITIAL_P, bb.INITIAL_O
    for sq in moves:
        if sq == -1:
            P, O = O, P
        else:
            P, O = bb.apply_move(P, O, sq)
    return P, O


def parse_move_sequence(seq: str) -> tuple[int, ...]:
    """Parse an Othello transcript string like 'f5d6c3d3c4f4f6g5' into square indices."""
    s = seq.strip().lower().replace(" ", "")
    if len(s) % 2 != 0:
        raise ValueError(f"Odd-length Othello move sequence: {seq!r}")
    out: list[int] = []
    for i in range(0, len(s), 2):
        out.append(bb.str_to_sq(s[i : i + 2]))
    return tuple(out)


def load_xot_file(path: str | Path, max_openings: int | None = None) -> list[XOTOpening]:
    """Load standard XOT openings (one 8-ply move sequence per line, e.g. XOT 10,784 file)."""
    openings: list[XOTOpening] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw or raw.startswith("#") or raw.startswith(";"):
                continue
            token = raw.split()[0]
            moves = parse_move_sequence(token)
            P, O = replay_moves(moves)
            openings.append(XOTOpening(moves=moves, P=P, O=O))
            if max_openings is not None and len(openings) >= max_openings:
                break
    return openings


def generate_balanced_xot_openings(
    num_openings: int = 200,
    ply: int = 8,
    seed: int = 42,
    eval_depth: int = 4,
    max_abs_eval: float = 2.5,
) -> list[XOTOpening]:
    """Generate unique (modulo D4) balanced 8-ply XOT openings filtered by C++ PVS score."""
    rng = random.Random(seed)
    seen: set[tuple[int, int]] = set()
    openings: list[XOTOpening] = []
    attempts = 0
    max_attempts = max(num_openings * 60, 2000)

    while len(openings) < num_openings and attempts < max_attempts:
        attempts += 1
        P, O = bb.INITIAL_P, bb.INITIAL_O
        moves: list[int] = []
        valid = True
        for _ in range(ply):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    valid = False
                    break
                moves.append(-1)
                P, O = O, P
                continue
            sq = rng.choice(ml)
            moves.append(sq)
            P, O = bb.apply_move(P, O, sq)
        if not valid:
            continue
        key = bb.canonical_d4_key(P, O)
        if key in seen:
            continue
        if eval_depth > 0:
            _, score, _ = bb.search_best_move(P, O, depth=eval_depth, exact_empties=0)
            if abs(score) > max_abs_eval:
                continue
        else:
            score = 0.0
        seen.add(key)
        openings.append(XOTOpening(moves=tuple(moves), P=P, O=O, eval_score=score))

    return openings
