"""Compact bitboard datasets, fast C++ batch collator with D4 augmentation, XOT generator & Egaroucid importer."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..game import bitboard as bb
from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS, extract_features_batch
from ..game.xot import XOTOpening, generate_balanced_xot_openings, load_xot_file

IGNORE_INDEX = -100
PASS_MOVE_INDEX = 64

_BOARD_CHARS_ALPHA = frozenset("XxOo*BbWwPp.-_")
_BOARD_CHARS_NUMERIC_DOT = frozenset("01.-_")
_BOARD_CHARS_NUMERIC_012 = frozenset("012")
_TURN_CHARS = frozenset("XxOo*BbWwPp01")
_MOVE_PAIR_RE = re.compile(r"^(?:[a-h][1-8]|ps|pa)+$", re.IGNORECASE)
_SINGLE_MOVE_RE = re.compile(r"^(?:[a-h][1-8]|ps|pa|pass)$", re.IGNORECASE)
_SCORE_PAIR_RE = re.compile(r"^(\d{1,2})\s*[-:]\s*(\d{1,2})$")


class PositionRecord(NamedTuple):
    """Single compact bitboard position record."""

    P: int
    O: int
    disc_target: float
    best_move: int
    hardness: float
    game_id: int


class OthelloPositionDataset(Dataset):
    """Compact uint64 bitboard dataset (~26 bytes/position in RAM).

    Attributes:
        P: uint64 [N] side-to-move bitboards.
        O: uint64 [N] opponent bitboards.
        disc_target: float32 [N] target exact disc differential in [-64, +64] from P's view.
        best_move: int16 [N] best move index in [0..63], 64 for pass, or -100 if unavailable.
        hardness: float32 [N] tactical hardness |target - depth1_eval|.
        game_id: int32 [N] game identifier for zero-leakage train/val/test splitting.
    """

    def __init__(
        self,
        P: Sequence[int] | np.ndarray,
        O: Sequence[int] | np.ndarray,
        disc_target: Sequence[float] | np.ndarray,
        best_move: Optional[Sequence[int] | np.ndarray] = None,
        hardness: Optional[Sequence[float] | np.ndarray] = None,
        game_id: Optional[Sequence[int] | np.ndarray] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        self.P = np.ascontiguousarray(P, dtype=np.uint64).reshape(-1)
        self.O = np.ascontiguousarray(O, dtype=np.uint64).reshape(-1)
        self.disc_target = np.ascontiguousarray(disc_target, dtype=np.float32).reshape(-1)

        n = int(self.P.shape[0])
        if self.O.shape[0] != n or self.disc_target.shape[0] != n:
            raise ValueError(
                f"Mismatched dataset lengths: P={n}, O={self.O.shape[0]}, "
                f"disc_target={self.disc_target.shape[0]}"
            )

        if best_move is None:
            self.best_move = np.full(n, IGNORE_INDEX, dtype=np.int16)
        else:
            self.best_move = np.ascontiguousarray(best_move, dtype=np.int16).reshape(-1)
            if self.best_move.shape[0] != n:
                raise ValueError(f"Mismatched best_move length: {self.best_move.shape[0]} vs {n}")

        if hardness is None:
            self.hardness = np.zeros(n, dtype=np.float32)
        else:
            self.hardness = np.ascontiguousarray(hardness, dtype=np.float32).reshape(-1)
            if self.hardness.shape[0] != n:
                raise ValueError(f"Mismatched hardness length: {self.hardness.shape[0]} vs {n}")

        if game_id is None:
            self.game_id = np.arange(n, dtype=np.int32)
        else:
            self.game_id = np.ascontiguousarray(game_id, dtype=np.int32).reshape(-1)
            if self.game_id.shape[0] != n:
                raise ValueError(f"Mismatched game_id length: {self.game_id.shape[0]} vs {n}")

        self.metadata: dict = dict(metadata) if metadata is not None else {}

    def __len__(self) -> int:
        return int(self.P.shape[0])

    def __getitem__(self, idx: int) -> PositionRecord:
        return PositionRecord(
            P=int(self.P[idx]),
            O=int(self.O[idx]),
            disc_target=float(self.disc_target[idx]),
            best_move=int(self.best_move[idx]),
            hardness=float(self.hardness[idx]),
            game_id=int(self.game_id[idx]),
        )

    def subset(self, indices: Sequence[int] | np.ndarray) -> OthelloPositionDataset:
        idx = np.asarray(indices, dtype=np.int64)
        return OthelloPositionDataset(
            P=self.P[idx],
            O=self.O[idx],
            disc_target=self.disc_target[idx],
            best_move=self.best_move[idx],
            hardness=self.hardness[idx],
            game_id=self.game_id[idx],
            metadata=self.metadata,
        )

    def summary(self) -> dict[str, int | float]:
        n = len(self)
        if n == 0:
            return {
                "num_positions": 0,
                "num_games": 0,
                "policy_coverage": 0.0,
                "mean_abs_disc": 0.0,
                "mean_hardness": 0.0,
                "p75_hardness": 0.0,
                "mean_empties": 0.0,
            }
        occ = self.P | self.O
        empties = np.array([64 - int(x).bit_count() for x in occ], dtype=np.float32)
        has_pol = (self.best_move >= 0) & (self.best_move <= PASS_MOVE_INDEX)
        return {
            "num_positions": n,
            "num_games": int(np.unique(self.game_id).size),
            "policy_coverage": float(has_pol.mean()),
            "mean_abs_disc": float(np.abs(self.disc_target).mean()),
            "mean_hardness": float(self.hardness.mean()),
            "p75_hardness": float(np.percentile(self.hardness, 75.0)),
            "mean_empties": float(empties.mean()),
            "min_empties": int(empties.min()),
            "max_empties": int(empties.max()),
        }


class OthelloBatchCollator:
    """Fast DataLoader collator using C++20 `extract_features_batch` + exact 8-way D4 augmentation.

    Returns a dictionary with exact keys:
        - "spatial": float32 [B, 15, 8, 8]
        - "global": float32 [B, 6]
        - "disc_target": float32 [B]
        - "policy_target": int64 [B] (values in 0..64 or -100)
        - "legal_mask": bool [B, 65]
        - "hardness": float32 [B]
    """

    def __init__(self, augment_d4: bool = False, seed: Optional[int] = None) -> None:
        self.augment_d4 = bool(augment_d4)
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def __call__(
        self, batch: Sequence[PositionRecord | tuple | dict]
    ) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        if bsz == 0:
            return {
                "spatial": torch.empty((0, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32),
                "global": torch.empty((0, GLOBAL_FEATURES), dtype=torch.float32),
                "disc_target": torch.empty((0,), dtype=torch.float32),
                "policy_target": torch.empty((0,), dtype=torch.int64),
                "legal_mask": torch.empty((0, 65), dtype=torch.bool),
                "hardness": torch.empty((0,), dtype=torch.float32),
            }

        Ps = np.empty(bsz, dtype=np.uint64)
        Os = np.empty(bsz, dtype=np.uint64)
        disc_targets = np.empty(bsz, dtype=np.float32)
        policy_targets = np.empty(bsz, dtype=np.int64)
        hardness = np.empty(bsz, dtype=np.float32)

        first = batch[0]
        if isinstance(first, dict):
            for i, item in enumerate(batch):
                Ps[i] = np.uint64(int(item["P"]) & bb.MASK64)
                Os[i] = np.uint64(int(item["O"]) & bb.MASK64)
                disc_targets[i] = float(item["disc_target"])
                mv = int(item.get("best_move", IGNORE_INDEX))
                policy_targets[i] = mv if 0 <= mv <= PASS_MOVE_INDEX else IGNORE_INDEX
                hardness[i] = float(item.get("hardness", 0.0))
        else:
            for i, item in enumerate(batch):
                Ps[i] = np.uint64(int(item[0]) & bb.MASK64)
                Os[i] = np.uint64(int(item[1]) & bb.MASK64)
                disc_targets[i] = float(item[2])
                mv = int(item[3])
                policy_targets[i] = mv if 0 <= mv <= PASS_MOVE_INDEX else IGNORE_INDEX
                hardness[i] = float(item[4])

        if self.augment_d4:
            syms = self._rng.integers(0, 8, size=bsz)
            for i in range(bsz):
                sym = int(syms[i])
                if sym != 0:
                    Ps[i] = np.uint64(bb.transform_bitboard(int(Ps[i]), sym))
                    Os[i] = np.uint64(bb.transform_bitboard(int(Os[i]), sym))
                    mv = int(policy_targets[i])
                    if 0 <= mv < 64:
                        policy_targets[i] = bb.transform_square(mv, sym)

        spatial_np, global_np = extract_features_batch(Ps, Os)

        # Channel 3 of spatial features is exact legal_player [B, 8, 8]
        sq_legal = spatial_np[:, 3].reshape(bsz, 64) > 0.5
        pass_legal = ~sq_legal.any(axis=1, keepdims=True)
        legal_mask_np = np.concatenate([sq_legal, pass_legal], axis=1)

        return {
            "spatial": torch.from_numpy(spatial_np),
            "global": torch.from_numpy(global_np),
            "disc_target": torch.from_numpy(disc_targets),
            "policy_target": torch.from_numpy(policy_targets),
            "legal_mask": torch.from_numpy(legal_mask_np),
            "hardness": torch.from_numpy(hardness),
        }


def save_npz_dataset(
    dataset: OthelloPositionDataset,
    path: str | Path,
    compressed: bool = True,
) -> Path:
    """Save an `OthelloPositionDataset` to a compact `.npz` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = np.array(json.dumps(dataset.metadata, sort_keys=True), dtype=np.str_)
    save_fn = np.savez_compressed if compressed else np.savez
    with open(out_path, "wb") as fh:
        save_fn(
            fh,
            P=dataset.P,
            O=dataset.O,
            disc_target=dataset.disc_target,
            best_move=dataset.best_move,
            hardness=dataset.hardness,
            game_id=dataset.game_id,
            metadata_json=meta_json,
        )
    return out_path


def load_npz_dataset(path: str | Path) -> OthelloPositionDataset:
    """Load an `OthelloPositionDataset` from a `.npz` archive."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")
    with np.load(in_path, allow_pickle=False) as data:
        P = data["P"]
        O = data["O"]
        disc_target = data["disc_target"]
        best_move = data["best_move"] if "best_move" in data.files else None
        hardness = data["hardness"] if "hardness" in data.files else None
        game_id = data["game_id"] if "game_id" in data.files else None
        metadata: dict = {}
        if "metadata_json" in data.files:
            raw_meta = str(data["metadata_json"].item())
            if raw_meta:
                metadata = json.loads(raw_meta)
    return OthelloPositionDataset(
        P=P,
        O=O,
        disc_target=disc_target,
        best_move=best_move,
        hardness=hardness,
        game_id=game_id,
        metadata=metadata,
    )


def split_dataset_by_game(
    dataset: OthelloPositionDataset,
    val_frac: float = 0.15,
    seed: int = 42,
    test_frac: float = 0.0,
) -> (
    tuple[OthelloPositionDataset, OthelloPositionDataset]
    | tuple[OthelloPositionDataset, OthelloPositionDataset, OthelloPositionDataset]
):
    """Split dataset strictly at the `game_id` level (zero within-game leakage).

    Returns `(train_ds, val_ds)` when `test_frac <= 0`, or `(train_ds, val_ds, test_ds)`
    when `test_frac > 0`.
    """
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")
    if not (0.0 <= test_frac < 1.0):
        raise ValueError(f"test_frac must be in [0, 1), got {test_frac}")
    if val_frac + test_frac >= 1.0:
        raise ValueError(f"val_frac + test_frac must be < 1.0, got {val_frac + test_frac}")

    unique_games = np.unique(dataset.game_id)
    n_games = int(unique_games.size)
    rng = np.random.default_rng(seed)
    perm_games = rng.permutation(unique_games)

    if test_frac > 0.0:
        if n_games < 3:
            n_test = 1 if n_games >= 2 else 0
            n_val = 1 if n_games >= 3 else 0
        else:
            n_test = max(1, int(round(n_games * test_frac)))
            n_val = max(1, int(round(n_games * val_frac))) if val_frac > 0 else 0
            while n_test + n_val >= n_games:
                if n_test >= n_val and n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
        test_games = perm_games[:n_test]
        val_games = perm_games[n_test : n_test + n_val]
        train_games = perm_games[n_test + n_val :]

        test_mask = np.isin(dataset.game_id, test_games)
        val_mask = np.isin(dataset.game_id, val_games)
        train_mask = np.isin(dataset.game_id, train_games)
        return (
            dataset.subset(np.flatnonzero(train_mask)),
            dataset.subset(np.flatnonzero(val_mask)),
            dataset.subset(np.flatnonzero(test_mask)),
        )

    if n_games <= 1 or val_frac == 0.0:
        n_val = 0
    else:
        n_val = max(1, min(n_games - 1, int(round(n_games * val_frac))))

    val_games = perm_games[:n_val]
    train_games = perm_games[n_val:]
    val_mask = np.isin(dataset.game_id, val_games)
    train_mask = np.isin(dataset.game_id, train_games)
    return (
        dataset.subset(np.flatnonzero(train_mask)),
        dataset.subset(np.flatnonzero(val_mask)),
    )


def generate_xot_dataset(
    num_games: int = 200,
    search_depth: int = 4,
    exact_empties: int = 10,
    xot_file: Optional[str | Path] = None,
    seed: int = 42,
    epsilon: float = 0.20,
    playout_depth: int = 2,
    min_empties: int = 4,
    max_empties: int = 56,
    sample_prob: float = 1.0,
    deduplicate_d4: bool = True,
    verbose: bool = False,
) -> OthelloPositionDataset:
    """Generate a balanced XOT dataset with epsilon-greedy playouts, C++ PVS + exact endgame labels,
    D4 canonical deduplication, and tactical hardness = |target - depth1_eval|.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    bb.clear_tt()

    openings: list[XOTOpening]
    if xot_file is not None:
        loaded = load_xot_file(xot_file)
        if not loaded:
            raise ValueError(f"No valid XOT openings found in {xot_file}")
        if len(loaded) >= num_games:
            openings = rng.sample(loaded, num_games)
        else:
            openings = [loaded[i % len(loaded)] for i in range(num_games)]
            rng.shuffle(openings)
    else:
        openings = generate_balanced_xot_openings(
            num_openings=num_games,
            ply=8,
            seed=seed,
            eval_depth=min(4, max(2, search_depth)),
            max_abs_eval=3.0,
        )
        if len(openings) < num_games:
            extra = generate_balanced_xot_openings(
                num_openings=num_games - len(openings),
                ply=8,
                seed=seed + 10_000,
                eval_depth=0,
            )
            openings.extend(extra)
        if not openings:
            openings = [XOTOpening(moves=(), P=bb.INITIAL_P, O=bb.INITIAL_O)]

    Ps: list[int] = []
    Os: list[int] = []
    disc_targets: list[float] = []
    best_moves: list[int] = []
    hardnesses: list[float] = []
    game_ids: list[int] = []

    seen_d4: set[tuple[int, int]] = set()

    for gid in range(num_games):
        op = openings[gid % len(openings)]
        P, O = op.P, op.O

        for _step in range(64):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                empties = 64 - bb.popcount(P | O)
                if min_empties <= empties <= max_empties and (
                    sample_prob >= 1.0 or rng.random() < sample_prob
                ):
                    key = bb.canonical_d4_key(P, O) if deduplicate_d4 else None
                    if key is None or key not in seen_d4:
                        if key is not None:
                            seen_d4.add(key)
                        # Depth-1 eval BEFORE deeper search to avoid any TT reuse on forced pass
                        _, d1_eval, _ = bb.search_best_move(P, O, depth=1, exact_empties=0)
                        _, target, _ = bb.search_best_move(
                            P, O, depth=search_depth, exact_empties=exact_empties
                        )
                        Ps.append(P)
                        Os.append(O)
                        disc_targets.append(float(max(-64.0, min(64.0, target))))
                        best_moves.append(PASS_MOVE_INDEX)
                        hardnesses.append(abs(float(target) - float(d1_eval)))
                        game_ids.append(gid)
                P, O = O, P
                continue

            empties = 64 - bb.popcount(P | O)
            labeled_best_sq: Optional[int] = None

            if min_empties <= empties <= max_empties and (
                sample_prob >= 1.0 or rng.random() < sample_prob
            ):
                key = bb.canonical_d4_key(P, O) if deduplicate_d4 else None
                if key is None or key not in seen_d4:
                    if key is not None:
                        seen_d4.add(key)
                    _, d1_eval, _ = bb.search_best_move(P, O, depth=1, exact_empties=0)
                    best_sq, target, _ = bb.search_best_move(
                        P, O, depth=search_depth, exact_empties=exact_empties
                    )
                    labeled_best_sq = best_sq
                    Ps.append(P)
                    Os.append(O)
                    disc_targets.append(float(max(-64.0, min(64.0, target))))
                    best_moves.append(best_sq if 0 <= best_sq < 64 else IGNORE_INDEX)
                    hardnesses.append(abs(float(target) - float(d1_eval)))
                    game_ids.append(gid)

            if rng.random() < epsilon:
                chosen_sq = rng.choice(ml)
            elif labeled_best_sq is not None and 0 <= labeled_best_sq < 64:
                chosen_sq = labeled_best_sq
            else:
                chosen_sq, _, _ = bb.search_best_move(
                    P, O, depth=playout_depth, exact_empties=min(exact_empties, 8)
                )
                if chosen_sq < 0:
                    chosen_sq = rng.choice(ml)

            P, O = bb.apply_move(P, O, chosen_sq)

        if verbose and (gid + 1) % max(1, num_games // 10) == 0:
            dt = time.perf_counter() - t0
            print(
                f"[generate_xot_dataset] game {gid + 1}/{num_games} | "
                f"positions={len(Ps)} | elapsed={dt:.2f}s"
            )

    dt = time.perf_counter() - t0
    meta = {
        "source": "generate_xot_dataset",
        "num_games": int(num_games),
        "search_depth": int(search_depth),
        "exact_empties": int(exact_empties),
        "xot_file": str(xot_file) if xot_file is not None else None,
        "seed": int(seed),
        "epsilon": float(epsilon),
        "deduplicate_d4": bool(deduplicate_d4),
        "cpp_core": bb.has_cpp_core(),
        "generation_sec": round(dt, 3),
    }
    return OthelloPositionDataset(
        P=Ps,
        O=Os,
        disc_target=disc_targets,
        best_move=best_moves,
        hardness=hardnesses,
        game_id=game_ids,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Egaroucid / Edax Corpus Importer (64-char board+score AND move transcripts)
# ---------------------------------------------------------------------------

def _is_board_token(tok: str) -> bool:
    if len(tok) not in (64, 65):
        return False
    board_part = tok[:64]
    chars = set(board_part)
    if chars <= _BOARD_CHARS_ALPHA:
        return True
    if chars <= _BOARD_CHARS_NUMERIC_DOT and (chars & {".", "-", "_"}):
        return True
    if chars <= _BOARD_CHARS_NUMERIC_012:
        return True
    return False


def _parse_board_string(
    board_str: str, turn_char: Optional[str] = None
) -> tuple[int, int]:
    """Parse a 64-char Othello board string into canonical player-relative `(P, O)`."""
    if len(board_str) != 64:
        raise ValueError(f"Expected 64-char board string, got length {len(board_str)}")

    chars = set(board_str)
    side1 = 0
    side2 = 0

    if chars <= _BOARD_CHARS_NUMERIC_012:
        # 0 = empty, 1 = P/Black, 2 = O/White
        for sq, ch in enumerate(board_str):
            if ch == "1":
                side1 |= 1 << sq
            elif ch == "2":
                side2 |= 1 << sq
    elif chars <= _BOARD_CHARS_NUMERIC_DOT and (chars & {".", "-", "_"}):
        # Egaroucid numeric: 0 = Black/P, 1 = White/O, ./- = empty
        for sq, ch in enumerate(board_str):
            if ch == "0":
                side1 |= 1 << sq
            elif ch == "1":
                side2 |= 1 << sq
    else:
        for sq, ch in enumerate(board_str):
            if ch in ("X", "x", "*", "B", "b", "P", "p"):
                side1 |= 1 << sq
            elif ch in ("O", "o", "W", "w"):
                side2 |= 1 << sq
            elif ch in (".", "-", "_"):
                continue
            else:
                raise ValueError(f"Unrecognized board character {ch!r} at square {sq}")

    if turn_char is not None:
        tc = turn_char.strip()
        if tc in ("O", "o", "W", "w", "1") and not (chars <= _BOARD_CHARS_NUMERIC_012):
            return side2, side1
        if tc == "2" and (chars <= _BOARD_CHARS_NUMERIC_012):
            return side2, side1
    return side1, side2


def _try_parse_float(tok: str) -> Optional[float]:
    cleaned = tok.strip().rstrip("%,;")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_board_line(
    tokens: list[str],
) -> Optional[tuple[int, int, Optional[float], int]]:
    """Parse `<64-char board>[turn] [turn] [score] [best_move]` into `(P, O, score, best_move)`."""
    tok0 = tokens[0]
    if not _is_board_token(tok0):
        return None

    board_str = tok0[:64]
    turn_char: Optional[str] = tok0[64] if len(tok0) == 65 else None
    rest = tokens[1:]

    if turn_char is None and rest and len(rest[0]) == 1 and rest[0] in _TURN_CHARS:
        # Distinguish a turn char ('X', 'O', 'B', 'W', '*') from a numeric score ('0', '1')
        if rest[0] not in ("0", "1") or (len(rest) >= 2 and _try_parse_float(rest[1]) is not None):
            turn_char = rest[0]
            rest = rest[1:]

    P, O = _parse_board_string(board_str, turn_char=turn_char)

    score: Optional[float] = None
    best_move = IGNORE_INDEX
    for tok in rest:
        if score is None:
            pair_m = _SCORE_PAIR_RE.match(tok)
            if pair_m:
                s1, s2 = int(pair_m.group(1)), int(pair_m.group(2))
                score = float(s1 - s2)
                continue
            val = _try_parse_float(tok)
            if val is not None:
                score = max(-64.0, min(64.0, val))
                continue
        if best_move == IGNORE_INDEX and _SINGLE_MOVE_RE.match(tok):
            sq = bb.str_to_sq(tok)
            if sq == -1:
                best_move = PASS_MOVE_INDEX
            elif (bb.legal_moves(P, O) >> sq) & 1:
                best_move = sq

    return P, O, score, best_move


def _parse_transcript_line(tokens: list[str]) -> Optional[tuple[list[int], Optional[float]]]:
    """Parse a move-transcript line (compact `f5d6c3...` or space-separated `f5 d6 c3 ...`)
    with optional trailing Black disc-differential score.
    """
    moves: list[int] = []
    trailing_score: Optional[float] = None

    # Compact transcript in first token (e.g. "f5d6c3d3c4f4...")
    if len(tokens[0]) >= 4 and len(tokens[0]) % 2 == 0 and _MOVE_PAIR_RE.match(tokens[0]):
        seq = tokens[0].lower()
        for i in range(0, len(seq), 2):
            moves.append(bb.str_to_sq(seq[i : i + 2]))
        for tok in tokens[1:]:
            pair_m = _SCORE_PAIR_RE.match(tok)
            if pair_m:
                trailing_score = float(int(pair_m.group(1)) - int(pair_m.group(2)))
                break
            val = _try_parse_float(tok)
            if val is not None:
                trailing_score = max(-64.0, min(64.0, val))
                break
        return moves, trailing_score

    # Space-separated moves (e.g. "f5 d6 c3 d3 ...")
    move_tokens: list[str] = []
    idx = 0
    while idx < len(tokens) and _SINGLE_MOVE_RE.match(tokens[idx]):
        move_tokens.append(tokens[idx])
        idx += 1

    if len(move_tokens) >= 2:
        moves = [bb.str_to_sq(t) for t in move_tokens]
        for tok in tokens[idx:]:
            pair_m = _SCORE_PAIR_RE.match(tok)
            if pair_m:
                trailing_score = float(int(pair_m.group(1)) - int(pair_m.group(2)))
                break
            val = _try_parse_float(tok)
            if val is not None:
                trailing_score = max(-64.0, min(64.0, val))
                break
        return moves, trailing_score

    return None


def import_egaroucid_corpus(
    path: str | Path,
    max_positions: Optional[int] = None,
    min_empties: int = 1,
    max_empties: int = 58,
    relabel_depth: int = 0,
    exact_empties: int = 0,
    deduplicate_d4: bool = False,
    compute_hardness: bool = True,
) -> OthelloPositionDataset:
    """Import an Egaroucid / Edax training corpus from a file or directory.

    Automatically handles BOTH:
    1. 64-character board + score text files (e.g. Egaroucid `train_data` / Edax `.pos`).
    2. Move-transcript files (compact `f5d6c3...` or space-separated `f5 d6 c3 ...`,
       handling both implicit and explicit passes cleanly).
    """
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Egaroucid corpus path not found: {src_path}")

    files = sorted(p for p in src_path.rglob("*") if p.is_file()) if src_path.is_dir() else [src_path]

    Ps: list[int] = []
    Os: list[int] = []
    disc_targets: list[float] = []
    best_moves: list[int] = []
    hardnesses: list[float] = []
    game_ids: list[int] = []

    seen_d4: set[tuple[int, int]] = set()
    next_game_id = 0
    board_lines_parsed = 0
    transcript_games_parsed = 0
    skipped_lines = 0

    def _add_position(
        P: int, O: int, target: float, move: int, gid: int
    ) -> bool:
        if max_positions is not None and len(Ps) >= max_positions:
            return False
        empties = 64 - bb.popcount(P | O)
        if not (min_empties <= empties <= max_empties):
            return True
        if deduplicate_d4:
            key = bb.canonical_d4_key(P, O)
            if key in seen_d4:
                return True
            seen_d4.add(key)

        hard = 0.0
        if compute_hardness:
            _, d1_eval, _ = bb.search_best_move(P, O, depth=1, exact_empties=0)
            hard = abs(float(target) - float(d1_eval))

        Ps.append(P)
        Os.append(O)
        disc_targets.append(float(max(-64.0, min(64.0, target))))
        best_moves.append(move if 0 <= move <= PASS_MOVE_INDEX else IGNORE_INDEX)
        hardnesses.append(hard)
        game_ids.append(gid)
        return True

    reached_limit = False
    for file_path in files:
        if reached_limit:
            break
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            for raw_line in fh:
                if max_positions is not None and len(Ps) >= max_positions:
                    reached_limit = True
                    break
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith(";") or line.startswith("//"):
                    continue

                # Strip inline `#` or `//` comments; normalize `;` and `,` separators for Edax `.pos`
                for marker in ("#", "//"):
                    if marker in line:
                        line = line.split(marker, 1)[0].strip()
                if not line:
                    continue
                tokens = line.replace(";", " ").replace(",", " ").split()
                if not tokens:
                    continue

                # Format 1: 64-char board + score line
                parsed_board = _parse_board_line(tokens)
                if parsed_board is not None:
                    P, O, score, bmove = parsed_board
                    gid = next_game_id
                    next_game_id += 1
                    if score is None:
                        depth = max(1, relabel_depth) if relabel_depth > 0 else 4
                        sq, sc, _ = bb.search_best_move(
                            P, O, depth=depth, exact_empties=max(exact_empties, 8)
                        )
                        score = sc
                        if bmove == IGNORE_INDEX:
                            bmove = sq if 0 <= sq < 64 else (
                                PASS_MOVE_INDEX
                                if bb.legal_moves(P, O) == 0 and bb.legal_moves(O, P) != 0
                                else IGNORE_INDEX
                            )
                    board_lines_parsed += 1
                    if not _add_position(P, O, score, bmove, gid):
                        reached_limit = True
                        break
                    continue

                # Format 2: Move-transcript game line
                parsed_tr = _parse_transcript_line(tokens)
                if parsed_tr is not None:
                    moves, trailing_score = parsed_tr
                    P, O = bb.INITIAL_P, bb.INITIAL_O
                    black_to_move = True
                    trajectory: list[tuple[int, int, int, float]] = []
                    valid_game = True

                    for mv in moves:
                        lm = bb.legal_moves(P, O)
                        if mv == -1:
                            # Explicit pass token
                            if lm == 0 and bb.legal_moves(O, P) != 0:
                                trajectory.append((P, O, PASS_MOVE_INDEX, 1.0 if black_to_move else -1.0))
                                P, O = O, P
                                black_to_move = not black_to_move
                            continue

                        if lm == 0:
                            # Implicit pass in standard WThor/Egaroucid transcripts
                            if bb.legal_moves(O, P) == 0:
                                break
                            P, O = O, P
                            black_to_move = not black_to_move
                            lm = bb.legal_moves(P, O)

                        if not ((lm >> mv) & 1):
                            valid_game = False
                            break

                        trajectory.append((P, O, mv, 1.0 if black_to_move else -1.0))
                        P, O = bb.apply_move(P, O, mv)
                        black_to_move = not black_to_move

                    if not valid_game or not trajectory:
                        skipped_lines += 1
                        continue

                    if bb.is_terminal(P, O):
                        term_stm = float(bb.terminal_score(P, O))
                        final_black_diff = term_stm if black_to_move else -term_stm
                    elif trailing_score is not None:
                        final_black_diff = trailing_score
                    else:
                        # Incomplete transcript without score: evaluate final board
                        _, eval_stm, _ = bb.search_best_move(
                            P, O, depth=max(2, relabel_depth), exact_empties=max(exact_empties, 10)
                        )
                        final_black_diff = eval_stm if black_to_move else -eval_stm

                    gid = next_game_id
                    next_game_id += 1
                    transcript_games_parsed += 1

                    for pos_P, pos_O, played_mv, side_sign in trajectory:
                        if max_positions is not None and len(Ps) >= max_positions:
                            reached_limit = True
                            break
                        empties = 64 - bb.popcount(pos_P | pos_O)
                        if not (min_empties <= empties <= max_empties):
                            continue
                        if relabel_depth > 0:
                            sq, target, _ = bb.search_best_move(
                                pos_P, pos_O, depth=relabel_depth, exact_empties=exact_empties
                            )
                            mv_label = sq if 0 <= sq < 64 else (
                                PASS_MOVE_INDEX if played_mv == PASS_MOVE_INDEX else IGNORE_INDEX
                            )
                        elif exact_empties > 0 and empties <= exact_empties:
                            exact_val, _ = bb.exact_solve(pos_P, pos_O)
                            target = float(exact_val)
                            mv_label = played_mv
                        else:
                            target = side_sign * final_black_diff
                            mv_label = played_mv

                        if not _add_position(pos_P, pos_O, target, mv_label, gid):
                            reached_limit = True
                            break
                    continue

                skipped_lines += 1

    meta = {
        "source": "import_egaroucid_corpus",
        "path": str(src_path),
        "board_lines_parsed": board_lines_parsed,
        "transcript_games_parsed": transcript_games_parsed,
        "skipped_lines": skipped_lines,
        "relabel_depth": int(relabel_depth),
        "exact_empties": int(exact_empties),
        "deduplicate_d4": bool(deduplicate_d4),
    }
    return OthelloPositionDataset(
        P=Ps,
        O=Os,
        disc_target=disc_targets,
        best_move=best_moves,
        hardness=hardnesses,
        game_id=game_ids,
        metadata=meta,
    )
