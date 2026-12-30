"""Player protocol, C++ PVS player, Edax 4.6 subprocess bridge, and paired XOT tournament harness."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from ..game import bitboard as bb
from ..game.xot import XOTOpening, generate_balanced_xot_openings


@runtime_checkable
class OthelloPlayer(Protocol):
    """Unified player interface for neural, C++ PVS, and Edax 4.6 engines."""

    name: str

    def select_move(self, P: int, O: int) -> int:
        """Return a legal move square in [0..63], or -1 when forced to pass."""
        ...


class CppPVSPlayer:
    """Fast C++20 Principal Variation Search + exact endgame solver player."""

    def __init__(
        self,
        depth: int = 4,
        exact_empties: int = 10,
        name: Optional[str] = None,
    ) -> None:
        self.depth = int(depth)
        self.exact_empties = int(exact_empties)
        self.name = name or f"CppPVS-d{self.depth}-e{self.exact_empties}"
        self.positions_searched = 0
        self.total_nodes = 0

    def select_move(self, P: int, O: int) -> int:
        self.positions_searched += 1
        sq, _, nodes = bb.search_best_move(P, O, depth=self.depth, exact_empties=self.exact_empties)
        self.total_nodes += nodes
        return sq


# ---------------------------------------------------------------------------
# Edax 4.6 Subprocess Adapter with Binary Auto-Discovery
# ---------------------------------------------------------------------------

_EDAX_BINARY_NAMES = (
    "lEdax-x86-64-v3",
    "lEdax-x86-64-v2",
    "lEdax-x64-modern",
    "lEdax-x64",
    "lEdax-x86-64-modern",
    "lEdax-x86-64",
    "lEdax",
    "wEdax-x64-modern.exe",
    "wEdax-x64.exe",
    "wEdax-x86-64-modern.exe",
    "wEdax-x86-64.exe",
    "mEdax-x64",
    "edax",
    "edax.exe",
)

_EDAX_PLAY_RE = re.compile(
    r"(?:edax\s+plays|play)\s+([a-h][1-8]|ps|pa|pass|--)",
    re.IGNORECASE,
)
_EDAX_BARE_MOVE_RE = re.compile(r"^\s*([a-h][1-8]|ps|pa|pass|--)\s*$", re.IGNORECASE)


def board_to_edax_str(P: int, O: int) -> str:
    """Encode canonical `(P, O)` bitboards into a 64-char Edax string (`X`=P, `O`=O, `-`=empty)."""
    chars = []
    for sq in range(64):
        bit = 1 << sq
        if P & bit:
            chars.append("X")
        elif O & bit:
            chars.append("O")
        else:
            chars.append("-")
    return "".join(chars)


def find_edax_binary(edax_bin: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover an Edax 4.6 executable from explicit path, env vars, PATH, or standard dirs."""
    if edax_bin is not None:
        p = Path(edax_bin).expanduser().resolve()
        return p if p.is_file() else None

    for env_key in ("EDAX_BIN", "EDAX_PATH"):
        env_val = os.environ.get(env_key)
        if env_val:
            p = Path(env_val).expanduser().resolve()
            if p.is_file():
                return p

    for bin_name in _EDAX_BINARY_NAMES:
        found = shutil.which(bin_name)
        if found:
            return Path(found).resolve()

    repo_root = Path(__file__).resolve().parents[3]
    search_dirs = [
        Path.cwd() / "edax" / "bin",
        Path.cwd() / "third_party" / "edax" / "bin",
        Path.cwd() / "bin",
        repo_root / "edax" / "bin",
        repo_root / "third_party" / "edax" / "bin",
        repo_root / "bin",
        Path("/content/edax/bin"),
        Path("/content/edax-reversi/bin"),
        Path("/usr/local/bin"),
        Path.home() / "edax" / "bin",
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for bin_name in _EDAX_BINARY_NAMES:
            cand = directory / bin_name
            if cand.is_file():
                return cand.resolve()

    return None


def _find_edax_eval_file(edax_path: Path) -> Optional[Path]:
    candidates = [
        edax_path.parent / "data" / "eval.dat",
        edax_path.parent.parent / "data" / "eval.dat",
        edax_path.parent / "eval.dat",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class EdaxPlayer:
    """Clean persistent subprocess adapter for Edax 4.6 (with automatic binary & eval discovery)."""

    def __init__(
        self,
        level: int = 1,
        edax_bin: Optional[str | Path] = None,
        threads: int = 1,
        use_book: bool = False,
        hash_bits: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        resolved = find_edax_binary(edax_bin)
        if resolved is None:
            hint = f"Explicit path not found: {edax_bin}" if edax_bin else (
                "No Edax 4.6 binary discovered via EDAX_BIN, PATH, or ./edax/bin. "
                "Compile Edax via `bash scripts/colab_setup_edax.sh` or pass `--edax-bin`."
            )
            raise FileNotFoundError(hint)

        self.edax_bin = resolved
        self.eval_file = _find_edax_eval_file(resolved)
        self.level = int(level)
        self.threads = max(1, int(threads))
        self.use_book = bool(use_book)
        self.hash_bits = hash_bits
        self.name = name or f"Edax-L{self.level}"
        self.positions_searched = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    def _build_cmd(self) -> list[str]:
        cmd = [
            str(self.edax_bin),
            "-l",
            str(self.level),
            "-n",
            str(self.threads),
            "-book-usage",
            "on" if self.use_book else "off",
            "-verbose",
            "0",
            "-q",
        ]
        if self.eval_file is not None:
            cmd.extend(["-eval-file", str(self.eval_file)])
        if self.hash_bits is not None:
            cmd.extend(["-h", str(int(self.hash_bits))])
        return cmd

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        cwd = self.eval_file.parent.parent if self.eval_file is not None else self.edax_bin.parent
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            text=True,
            bufsize=1,
        )
        return self._proc

    def select_move(self, P: int, O: int) -> int:
        self.positions_searched += 1
        ml = bb.legal_moves_list(P, O)
        if not ml:
            return -1
        if len(ml) == 1:
            return ml[0]

        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None

        board_str = board_to_edax_str(P, O)
        try:
            proc.stdin.write(f"setboard {board_str} X\ngo\n")
            proc.stdin.flush()
        except BrokenPipeError as exc:
            err = proc.stderr.read() if proc.stderr is not None else ""
            self.close()
            raise RuntimeError(f"Edax subprocess pipe closed unexpectedly. stderr={err!r}") from exc

        legal_mask = bb.legal_moves(P, O)
        seen_lines: list[str] = []
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(
                    f"Edax exited before returning a move (seen={seen_lines!r}, stderr={err!r})"
                )
            stripped = line.strip()
            if not stripped:
                continue
            seen_lines.append(stripped)

            match = _EDAX_PLAY_RE.search(stripped)
            if match is None:
                match = _EDAX_BARE_MOVE_RE.match(stripped)
            if match is not None:
                token = match.group(1)
                sq = bb.str_to_sq(token)
                if sq < 0:
                    raise RuntimeError(
                        f"Edax returned pass {token!r} on a board with legal moves {[bb.sq_to_str(m) for m in ml]}"
                    )
                if not ((legal_mask >> sq) & 1):
                    raise RuntimeError(
                        f"Edax returned illegal move {token!r} (sq={sq}) for board {board_str}"
                    )
                return sq

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def __enter__(self) -> EdaxPlayer:
        self._ensure_started()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Egaroucid 7.x Console Subprocess Adapter (Tier-3 SOTA Benchmark Bridge)
# ---------------------------------------------------------------------------

_EGAROUCID_BINARY_NAMES = (
    "Egaroucid_for_Console.out",
    "Egaroucid_for_Console",
    "Egaroucid_for_Console.exe",
    "egaroucid_console",
    "egaroucid",
    "egaroucid.exe",
)

_EGAROUCID_MOVE_RE = re.compile(
    r"(?:^|\s|\||>)([a-h][1-8]|ps|pa|pass)(?:\s|$|\|)",
    re.IGNORECASE,
)


def find_egaroucid_binary(egaroucid_bin: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover an Egaroucid 7.x Console binary from explicit path, env, PATH, or standard dirs."""
    if egaroucid_bin is not None:
        p = Path(egaroucid_bin).expanduser().resolve()
        return p if p.is_file() else None

    for env_key in ("EGAROUCID_BIN", "EGAROUCID_PATH"):
        env_val = os.environ.get(env_key)
        if env_val:
            p = Path(env_val).expanduser().resolve()
            if p.is_file():
                return p

    for bin_name in _EGAROUCID_BINARY_NAMES:
        found = shutil.which(bin_name)
        if found:
            return Path(found).resolve()

    repo_root = Path(__file__).resolve().parents[3]
    search_dirs = [
        Path.cwd() / "third_party" / "egaroucid" / "bin",
        Path.cwd() / "third_party" / "egaroucid" / "build",
        Path.cwd() / "third_party" / "egaroucid",
        repo_root / "third_party" / "egaroucid" / "bin",
        repo_root / "third_party" / "egaroucid" / "build",
        repo_root / "third_party" / "egaroucid",
        Path("/content/egaroucid/bin"),
        Path("/usr/local/bin"),
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for bin_name in _EGAROUCID_BINARY_NAMES:
            cand = directory / bin_name
            if cand.is_file():
                return cand.resolve()
        # Also auto-discover official versioned Windows/Linux console zips (e.g. Egaroucid_for_Console_7_8_2_SIMD.exe)
        for pattern in ("Egaroucid_for_Console*.exe", "Egaroucid_for_Console*.out"):
            for cand in sorted(directory.rglob(pattern)):
                if cand.is_file():
                    return cand.resolve()
    return None


def _find_egaroucid_eval_file(eg_path: Path) -> Optional[Path]:
    candidates = [
        eg_path.parent / "resources" / "eval.egev2",
        eg_path.parent / "bin" / "resources" / "eval.egev2",
        eg_path.parent.parent / "bin" / "resources" / "eval.egev2",
        eg_path.parent.parent / "resources" / "eval.egev2",
        eg_path.parent / "eval.egev2",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class EgaroucidPlayer:
    """Persistent subprocess adapter for Egaroucid 7.x for Console (`OthelloPlayer` protocol).

    Supports BOTH:
      1. Fixed-level mode (`time_per_move_sec=None`, default): launches `-l <level> -t <threads>
         -nobook -quiet` for exact depth/level parity.
      2. True per-move wall-clock mode (`time_per_move_sec > 0`): launches `-time <init_sec>`
         and calibrates `settime X <rem_sec>` before every `go` to invert Egaroucid's internal
         game-level `time_allocate` schedule (which otherwise divides `-time <T>` across all
         remaining moves before the 24-empty exact endgame reserve!).

    Strictly validates every returned coordinate against legal bitboard moves.
    """

    def __init__(
        self,
        level: int = 10,
        egaroucid_bin: Optional[str | Path] = None,
        threads: int = 2,
        use_book: bool = False,
        eval_file: Optional[str | Path] = None,
        name: Optional[str] = None,
        time_per_move_sec: Optional[float] = None,
    ) -> None:
        resolved = find_egaroucid_binary(egaroucid_bin)
        if resolved is None:
            hint = f"Explicit Egaroucid path not found: {egaroucid_bin}" if egaroucid_bin else (
                "No Egaroucid_for_Console binary discovered via EGAROUCID_BIN, PATH, or "
                "third_party/egaroucid/bin. Compile via `bash scripts/colab_setup_edax.sh --with-egaroucid`."
            )
            raise FileNotFoundError(hint)

        if time_per_move_sec is not None and float(time_per_move_sec) <= 0.0:
            raise ValueError(f"time_per_move_sec must be > 0, got {time_per_move_sec!r}")

        self.egaroucid_bin = resolved
        self.eval_file = (
            Path(eval_file).expanduser().resolve()
            if eval_file is not None
            else _find_egaroucid_eval_file(resolved)
        )
        self.level = int(level)
        self.threads = max(1, int(threads))
        self.use_book = bool(use_book)
        self.time_per_move_sec: Optional[float] = (
            float(time_per_move_sec) if time_per_move_sec is not None else None
        )
        if name is not None:
            self.name = name
        elif self.time_per_move_sec is not None:
            self.name = f"Egaroucid-{self.time_per_move_sec:g}s"
        else:
            self.name = f"Egaroucid-L{self.level}"
        self.positions_searched = 0
        self.total_think_sec: float = 0.0
        self.timed_moves: int = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    @property
    def avg_ms_per_move(self) -> float:
        """Average measured wall-clock milliseconds per non-forced Egaroucid move."""
        if self.timed_moves <= 0:
            return 0.0
        return 1000.0 * self.total_think_sec / float(self.timed_moves)

    def _effective_time_per_move_sec(self) -> Optional[float]:
        """Resolve per-move wall-clock target (also covers `TimedEgaroucidPlayer` subclasses)."""
        if self.time_per_move_sec is not None:
            return self.time_per_move_sec
        sub_tpm = getattr(self, "move_time_sec", None)
        if sub_tpm is not None and float(sub_tpm) > 0.0:
            return float(sub_tpm)
        return None

    @staticmethod
    def calibrated_remaining_time_sec(time_per_move_sec: float, empties: int) -> int:
        """Compute integer `settime X <sec>` so Egaroucid spends `~time_per_move_sec` on this move.

        Empirically calibrated against `Egaroucid_for_Console 7.8.2`:
          - Egaroucid's `time_allocate` splits remaining game clock across the roughly
            `max(1, (empties - 24) / 2)` remaining midgame moves for the side to move before
            its ~24-empty exact endgame reserve.
          - Egaroucid's interactive `settime <color> <sec>` parses `<sec>` as an integer
            (values `< 1.0` truncate to `0s` emergency play), so we always clamp `>= 1`.
        """
        midgame_turns = max(1.0, 0.5 * float(max(0, int(empties) - 24)))
        return max(1, int(round(float(time_per_move_sec) * midgame_turns)))

    def _build_cmd(self) -> list[str]:
        if self.time_per_move_sec is not None:
            init_sec = max(1, int(round(self.time_per_move_sec * 16.0)))
            cmd = [
                str(self.egaroucid_bin),
                "-t",
                str(self.threads),
                "-time",
                str(init_sec),
                "-quiet",
            ]
        else:
            cmd = [
                str(self.egaroucid_bin),
                "-l",
                str(self.level),
                "-t",
                str(self.threads),
                "-quiet",
            ]
        if not self.use_book:
            cmd.append("-nobook")
        if self.eval_file is not None and self.eval_file.is_file():
            cmd.extend(["-eval", str(self.eval_file)])
        return cmd

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cwd = self.egaroucid_bin.parent
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            text=True,
            bufsize=1,
        )
        return self._proc

    def select_move(self, P: int, O: int) -> int:
        self.positions_searched += 1
        ml = bb.legal_moves_list(P, O)
        if not ml:
            return -1
        if len(ml) == 1:
            return ml[0]

        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None

        board_str = board_to_edax_str(P, O)
        eff_tpm = self._effective_time_per_move_sec()
        if eff_tpm is not None:
            empties = 64 - bb.popcount(P | O)
            rem_sec = self.calibrated_remaining_time_sec(eff_tpm, empties)
            payload = f"setboard {board_str} X\nsettime X {rem_sec}\ngo\n"
        else:
            payload = f"setboard {board_str} X\ngo\n"

        t0 = time.perf_counter()
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError as exc:
            err = proc.stderr.read() if proc.stderr is not None else ""
            self.close()
            raise RuntimeError(f"Egaroucid subprocess pipe closed. stderr={err!r}") from exc

        legal_mask = bb.legal_moves(P, O)
        seen_lines: list[str] = []
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(
                    f"Egaroucid exited before returning a move (seen={seen_lines!r}, stderr={err!r})"
                )
            stripped = line.strip()
            if not stripped:
                continue
            seen_lines.append(stripped)
            for match in _EGAROUCID_MOVE_RE.finditer(stripped):
                token = match.group(1)
                sq = bb.str_to_sq(token)
                if sq < 0:
                    if token.lower() in ("ps", "pa", "pass"):
                        raise RuntimeError(
                            f"Egaroucid returned pass {token!r} on a board with legal moves "
                            f"{[bb.sq_to_str(m) for m in ml]}"
                        )
                    continue
                if 0 <= sq < 64 and ((legal_mask >> sq) & 1):
                    self.total_think_sec += time.perf_counter() - t0
                    self.timed_moves += 1
                    return sq

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def __enter__(self) -> "EgaroucidPlayer":
        self._ensure_started()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Paired XOT Tournament Harness & Elo + 95% CI Statistics
# ---------------------------------------------------------------------------

def _score_to_elo(score_rate: float, eps: float = 1e-4) -> float:
    p = max(eps, min(1.0 - eps, float(score_rate)))
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    return 0.0 if elo == 0.0 else elo


def compute_elo_and_ci95(
    pair_scores: Sequence[float],
    wins_a: int,
    draws: int,
    losses_a: int,
) -> tuple[float, float, float]:
    """Compute Elo difference and paired-opening (pentanomial) 95% confidence interval.

    Uses the empirical variance across paired opening scores `s_i in {0, 0.25, 0.5, 0.75, 1.0}`
    (which cancels opening bias cleanly), with a Jeffreys/Bernoulli floor on uniform sweeps
    so the CI is always well-conditioned and finite.
    """
    total_games = wins_a + draws + losses_a
    if total_games <= 0:
        return 0.0, 0.0, 0.0

    score_rate = (wins_a + 0.5 * draws) / float(total_games)
    eps = 0.5 / float(total_games + 1)

    n_pairs = len(pair_scores)
    p_adj = (wins_a + 0.5 * draws + 0.5) / float(total_games + 1)
    se_floor = math.sqrt(p_adj * (1.0 - p_adj) / float(total_games))

    if n_pairs > 1:
        arr = np.asarray(pair_scores, dtype=np.float64)
        var_pairs = float(np.var(arr, ddof=1))
        se_paired = math.sqrt(var_pairs / float(n_pairs))
        se = max(se_paired, 0.5 * se_floor) if var_pairs > 0.0 else se_floor
    else:
        se = se_floor

    elo = _score_to_elo(score_rate, eps=eps)
    lo_rate = max(eps, min(1.0 - eps, score_rate - 1.96 * se))
    hi_rate = max(eps, min(1.0 - eps, score_rate + 1.96 * se))
    elo_lo = _score_to_elo(lo_rate, eps=eps)
    elo_hi = _score_to_elo(hi_rate, eps=eps)
    return float(elo), float(min(elo_lo, elo)), float(max(elo_hi, elo))


@dataclass
class MatchResult:
    """Complete result summary of a paired XOT Othello match."""

    player_a: str
    player_b: str
    num_openings: int
    total_games: int
    wins_a: int
    draws: int
    losses_a: int
    score_rate_a: float
    avg_disc_diff_a: float
    std_disc_diff_a: float
    elo_diff_a: float
    elo_ci95_low: float
    elo_ci95_high: float
    elapsed_sec: float
    game_disc_diffs_a: list[int] = field(default_factory=list)
    pair_outcomes: dict[str, int] = field(default_factory=dict)

    @property
    def elo_ci95_margin(self) -> float:
        return 0.5 * (self.elo_ci95_high - self.elo_ci95_low)

    def to_dict(self, include_games: bool = False) -> dict:
        data = {
            "player_a": self.player_a,
            "player_b": self.player_b,
            "num_openings": int(self.num_openings),
            "total_games": int(self.total_games),
            "wins_a": int(self.wins_a),
            "draws": int(self.draws),
            "losses_a": int(self.losses_a),
            "score_rate_a": round(float(self.score_rate_a), 4),
            "avg_disc_diff_a": round(float(self.avg_disc_diff_a), 3),
            "std_disc_diff_a": round(float(self.std_disc_diff_a), 3),
            "elo_diff_a": round(float(self.elo_diff_a), 2),
            "elo_ci95_low": round(float(self.elo_ci95_low), 2),
            "elo_ci95_high": round(float(self.elo_ci95_high), 2),
            "elo_ci95_margin": round(float(self.elo_ci95_margin), 2),
            "pair_outcomes": dict(self.pair_outcomes),
            "elapsed_sec": round(float(self.elapsed_sec), 3),
        }
        if include_games:
            data["game_disc_diffs_a"] = list(self.game_disc_diffs_a)
        return data

    def summary_str(self) -> str:
        return (
            f"{self.player_a} vs {self.player_b} "
            f"({self.total_games} games / {self.num_openings} paired XOT openings): "
            f"W-D-L = {self.wins_a}-{self.draws}-{self.losses_a} "
            f"(score={self.score_rate_a * 100.0:.1f}%) | "
            f"avg_disc={self.avg_disc_diff_a:+.2f} (std={self.std_disc_diff_a:.2f}) | "
            f"Elo={self.elo_diff_a:+.1f} [95% CI: {self.elo_ci95_low:+.1f}, {self.elo_ci95_high:+.1f}] | "
            f"time={self.elapsed_sec:.2f}s"
        )


def play_single_game(
    player_first: OthelloPlayer,
    player_second: OthelloPlayer,
    start_P: int = bb.INITIAL_P,
    start_O: int = bb.INITIAL_O,
) -> int:
    """Play one complete Othello game from `(start_P, start_O)`.

    Returns the exact WOF terminal disc differential from `player_first`'s perspective.
    """
    P, O = start_P, start_O
    first_to_move = True

    while True:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            if bb.legal_moves(O, P) == 0:
                score_stm = bb.terminal_score(P, O)
                return score_stm if first_to_move else -score_stm
            P, O = O, P
            first_to_move = not first_to_move
            continue

        actor = player_first if first_to_move else player_second
        sq = actor.select_move(P, O)
        if sq < 0 or sq >= 64 or not ((lm >> sq) & 1):
            raise ValueError(
                f"Player {actor.name!r} returned illegal move {sq} ({bb.sq_to_str(sq)}) "
                f"on board P={P:#x}, O={O:#x}"
            )
        P, O = bb.apply_move(P, O, sq)
        first_to_move = not first_to_move


def play_paired_xot_match(
    player_a: OthelloPlayer,
    player_b: OthelloPlayer,
    openings: Optional[Sequence[XOTOpening]] = None,
    num_openings: int = 20,
    seed: int = 42,
    verbose: bool = False,
) -> MatchResult:
    """Play a paired XOT match where every opening is played twice with colors swapped."""
    t0 = time.perf_counter()

    if openings is None:
        opening_list = generate_balanced_xot_openings(
            num_openings=num_openings,
            ply=8,
            seed=seed,
            eval_depth=4,
            max_abs_eval=3.0,
        )
        if len(opening_list) < num_openings:
            extra = generate_balanced_xot_openings(
                num_openings=num_openings - len(opening_list),
                ply=8,
                seed=seed + 10_000,
                eval_depth=0,
            )
            opening_list.extend(extra)
    else:
        opening_list = list(openings)

    n_openings = len(opening_list)
    if n_openings == 0:
        raise ValueError("Cannot play paired XOT match with 0 openings.")

    wins_a = 0
    draws = 0
    losses_a = 0
    game_diffs_a: list[int] = []
    pair_scores: list[float] = []
    pair_outcomes = {"WW": 0, "WD": 0, "WL_DD": 0, "LD": 0, "LL": 0}

    def _game_pts(diff: int) -> float:
        if diff > 0:
            return 1.0
        if diff < 0:
            return 0.0
        return 0.5

    for idx, op in enumerate(opening_list):
        # Game 1: A plays first (opening side-to-move)
        diff1 = play_single_game(player_a, player_b, op.P, op.O)
        # Game 2: B plays first, A plays second (negate B's diff)
        diff2 = -play_single_game(player_b, player_a, op.P, op.O)

        for d in (diff1, diff2):
            game_diffs_a.append(d)
            if d > 0:
                wins_a += 1
            elif d < 0:
                losses_a += 1
            else:
                draws += 1

        pts = _game_pts(diff1) + _game_pts(diff2)  # in {0.0, 0.5, 1.0, 1.5, 2.0}
        pair_scores.append(pts / 2.0)
        if pts == 2.0:
            pair_outcomes["WW"] += 1
        elif pts == 1.5:
            pair_outcomes["WD"] += 1
        elif pts == 1.0:
            pair_outcomes["WL_DD"] += 1
        elif pts == 0.5:
            pair_outcomes["LD"] += 1
        else:
            pair_outcomes["LL"] += 1

        if verbose:
            print(
                f"[pair {idx + 1}/{n_openings}] {op.move_str} | "
                f"g1={diff1:+d}, g2={diff2:+d} | running W-D-L={wins_a}-{draws}-{losses_a}"
            )

    total_games = 2 * n_openings
    score_rate = (wins_a + 0.5 * draws) / float(total_games)
    diffs_np = np.asarray(game_diffs_a, dtype=np.float64)
    avg_diff = float(diffs_np.mean())
    std_diff = float(diffs_np.std(ddof=1)) if total_games > 1 else 0.0
    elo_diff, elo_lo, elo_hi = compute_elo_and_ci95(pair_scores, wins_a, draws, losses_a)
    elapsed = time.perf_counter() - t0

    return MatchResult(
        player_a=player_a.name,
        player_b=player_b.name,
        num_openings=n_openings,
        total_games=total_games,
        wins_a=wins_a,
        draws=draws,
        losses_a=losses_a,
        score_rate_a=score_rate,
        avg_disc_diff_a=avg_diff,
        std_disc_diff_a=std_diff,
        elo_diff_a=elo_diff,
        elo_ci95_low=elo_lo,
        elo_ci95_high=elo_hi,
        elapsed_sec=elapsed,
        game_disc_diffs_a=game_diffs_a,
        pair_outcomes=pair_outcomes,
    )
