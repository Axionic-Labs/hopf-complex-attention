"""Go Official GTP v2 Subprocess Bridge (KataGo / GNU Go / Pachi) & Paired Gauntlet Harness.

Clean-room Track-2 Go tournament evaluation bridge providing:
1. `GoPlayer` Protocol: unified interface across `GoNeuralPlayer`, `KataGoGTPPlayer`,
   `GTPSubprocessPlayer`, and `InProcessGTPPlayer`.
2. `find_katago_binary(...)` & `GTPSubprocessPlayer` / `KataGoGTPPlayer`:
   - Launches official `katago gtp -model <model> -config <cfg>` (or any GTP v2 engine:
     GNU Go, Pachi, or `python -m othello_hopf.go.gtp_engine`) over clean persistent pipes.
   - Synchronizes `boardsize`, `clear_board`, `komi`, opening prefixes, opponent `play`,
     and `genmove`, strictly validating every returned vertex against `GoBoardAdapter`.
3. `generate_go_openings(...)`: balanced, D4-deduplicated opening prefixes for `9x9` or `19x19` Go.
4. `GoMatchResult` & `run_go_gauntlet(...)`:
   - Color-swapped paired matches with exact Tromp–Taylor Chinese scoring, resignation handling,
     separate `player_a_ms_per_move` / `player_b_ms_per_move` + `clock_ratio` logging,
     exact paired-opening bootstrap + analytical 95% Elo CIs, and JSON persistence.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from ..search.edax_bridge import _score_to_elo, compute_elo_and_ci95
from .board import GoBoardAdapter, GoState, _apply_d4_2d
from .gtp_engine import (
    GTPEngine,
    RESIGN_ACTION,
    action_to_vertex,
    format_gtp_color,
    vertex_to_action,
)


# ---------------------------------------------------------------------------
# 1. Unified `GoPlayer` Protocol & Binary Discovery
# ---------------------------------------------------------------------------

@runtime_checkable
class GoPlayer(Protocol):
    """Minimal protocol implemented by all Go neural and GTP players."""

    name: str

    def select_move(self, state: GoState) -> int:
        """Return legal action in `0..N^2-1`, `N^2` for pass, or `RESIGN_ACTION` (-2)."""
        ...


_KATAGO_BINARY_NAMES = (
    "katago",
    "katago.exe",
)


def find_katago_binary(katago_bin: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover a KataGo binary from explicit path, env, PATH, or standard lab dirs."""
    if katago_bin is not None:
        p = Path(katago_bin).expanduser().resolve()
        return p if p.is_file() else None

    for env_key in ("KATAGO_BIN", "KATAGO_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser().resolve()
            if p.is_file():
                return p

    for bname in _KATAGO_BINARY_NAMES:
        found = shutil.which(bname)
        if found:
            return Path(found).resolve()

    repo_root = Path(__file__).resolve().parents[3]
    for d in (
        Path.cwd() / "third_party" / "katago",
        Path.cwd() / "third_party" / "katago" / "bin",
        repo_root / "third_party" / "katago",
        repo_root / "third_party" / "katago" / "bin",
        Path("/usr/local/bin"),
    ):
        if not d.is_dir():
            continue
        for bname in _KATAGO_BINARY_NAMES:
            cand = d / bname
            if cand.is_file():
                return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# 2. Persistent GTP v2 Subprocess Bridge & `KataGoGTPPlayer`
# ---------------------------------------------------------------------------

class GTPSubprocessPlayer:
    """Clean persistent GTP v2 subprocess wrapper for KataGo, GNU Go, Pachi, or HopfV6-Go."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        board_size: int = 9,
        komi: float = 7.0,
        name: str = "GTPEngine",
        cwd: Optional[str | Path] = None,
        startup_commands: Sequence[str] = (),
    ) -> None:
        self.cmd = [str(c) for c in cmd]
        self.board_size = int(board_size)
        self.komi = float(komi)
        self.name = str(name)
        self.cwd = None if cwd is None else str(Path(cwd).resolve())
        self.startup_commands = list(startup_commands)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._synced_moves: int = 0
        self.total_elapsed_sec: float = 0.0
        self.moves_played: int = 0

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            text=True,
            bufsize=1,
        )
        for extra in self.startup_commands:
            self.send_command(extra)
        self.new_game(self.board_size, self.komi)
        return self._proc

    def send_command(self, command: str) -> str:
        """Send one GTP v2 command and return the stripped response payload (raising on `?`)."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None

        try:
            proc.stdin.write(command.strip() + "\n")
            proc.stdin.flush()
        except BrokenPipeError as exc:
            err = proc.stderr.read() if proc.stderr is not None else ""
            self.close()
            raise RuntimeError(f"GTP pipe closed on {command!r}: stderr={err!r}") from exc

        lines: list[str] = []
        started = False
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(f"GTP subprocess exited on {command!r} (seen={lines!r}, stderr={err!r})")
            stripped = line.rstrip("\r\n")
            if not started:
                if not stripped:
                    continue
                if stripped[0] in ("=", "?"):
                    started = True
                    lines.append(stripped)
            else:
                if stripped == "":
                    break
                lines.append(stripped)

        header = lines[0]
        body_first = header[1:].strip()
        # Strip optional numeric GTP ID prefix from response header if echoed
        if body_first and body_first.split()[0].isdigit():
            parts = body_first.split(None, 1)
            body_first = parts[1] if len(parts) > 1 else ""
        full_body = "\n".join([body_first] + lines[1:]).strip()
        if header.startswith("?"):
            raise RuntimeError(f"GTP error for {command!r}: {full_body}")
        return full_body

    def new_game(self, board_size: int, komi: float) -> None:
        self.board_size = int(board_size)
        self.komi = float(komi)
        if self._proc is None or self._proc.poll() is not None:
            self._ensure_started()
            return
        self.send_command(f"boardsize {self.board_size}")
        self.send_command("clear_board")
        self.send_command(f"komi {self.komi:.2f}")
        self._synced_moves = 0

    def notify_move(self, color: int, action: int) -> None:
        if action == RESIGN_ACTION:
            return
        self._ensure_started()
        v = action_to_vertex(action, self.board_size)
        self.send_command(f"play {format_gtp_color(color)} {v}")
        self._synced_moves += 1

    def select_move(self, state: GoState) -> int:
        self._ensure_started()
        t0 = time.perf_counter()
        resp = self.send_command(f"genmove {format_gtp_color(state.to_move)}")
        self.total_elapsed_sec += time.perf_counter() - t0
        self.moves_played += 1
        self._synced_moves += 1
        token = resp.strip().split()[0] if resp.strip() else "pass"
        return vertex_to_action(token, state.board_size)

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
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass

    def __enter__(self) -> "GTPSubprocessPlayer":
        self._ensure_started()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class KataGoGTPPlayer(GTPSubprocessPlayer):
    """Official `katago gtp` subprocess adapter with visit/time override flags."""

    def __init__(
        self,
        *,
        katago_bin: Optional[str | Path] = None,
        model_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
        max_visits: Optional[int] = None,
        max_time_sec: Optional[float] = None,
        board_size: int = 9,
        komi: float = 7.0,
        name: Optional[str] = None,
    ) -> None:
        resolved = find_katago_binary(katago_bin)
        if resolved is None:
            raise FileNotFoundError(
                f"KataGo binary not found ({katago_bin!r}). Set KATAGO_BIN or pass `katago_bin`."
            )
        self.katago_bin = resolved
        self.model_path = None if model_path is None else Path(model_path).expanduser().resolve()
        self.config_path = None if config_path is None else Path(config_path).expanduser().resolve()
        self.max_visits = max_visits
        self.max_time_sec = max_time_sec

        cmd = self.build_katago_cmd(
            resolved,
            model_path=self.model_path,
            config_path=self.config_path,
            max_visits=max_visits,
            max_time_sec=max_time_sec,
        )
        suffix = (
            f"v{max_visits}"
            if max_visits is not None
            else (f"{max_time_sec:g}s" if max_time_sec is not None else "default")
        )
        super().__init__(
            cmd=cmd,
            board_size=board_size,
            komi=komi,
            name=name or f"KataGo-{suffix}",
        )

    @staticmethod
    def build_katago_cmd(
        katago_bin: str | Path,
        *,
        model_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
        max_visits: Optional[int] = None,
        max_time_sec: Optional[float] = None,
    ) -> list[str]:
        """Construct canonical `katago gtp` CLI invocation cleanly (unit-testable without binary)."""
        cmd = [str(katago_bin), "gtp"]
        if model_path is not None:
            cmd.extend(["-model", str(model_path)])
        if config_path is not None:
            cmd.extend(["-config", str(config_path)])
        overrides: list[str] = ["rules=tromp-taylor"]
        if max_visits is not None:
            overrides.append(f"maxVisits={int(max_visits)}")
        if max_time_sec is not None:
            overrides.append(f"maxTime={float(max_time_sec):.3f}")
        if overrides:
            cmd.extend(["-override-config", ",".join(overrides)])
        return cmd


class InProcessGTPPlayer:
    """In-process GTP v2 driver exercising `GTPEngine.handle_line` directly with zero subprocesses."""

    def __init__(self, engine: GTPEngine, name: Optional[str] = None) -> None:
        self.engine = engine
        self.name = name or engine.engine_name
        self.board_size = engine.adapter.board_size
        self.komi = engine.komi

    def _send(self, cmd: str) -> str:
        resp, _ = self.engine.handle_line(cmd)
        text = resp.strip()
        if text.startswith("?"):
            raise RuntimeError(f"InProcessGTP error on {cmd!r}: {text}")
        return text[1:].strip() if text.startswith("=") else text

    def new_game(self, board_size: int, komi: float) -> None:
        self.board_size = int(board_size)
        self.komi = float(komi)
        self._send(f"boardsize {self.board_size}")
        self._send("clear_board")
        self._send(f"komi {self.komi:.2f}")

    def notify_move(self, color: int, action: int) -> None:
        if action == RESIGN_ACTION:
            return
        v = action_to_vertex(action, self.board_size)
        self._send(f"play {format_gtp_color(color)} {v}")

    def select_move(self, state: GoState) -> int:
        resp = self._send(f"genmove {format_gtp_color(state.to_move)}")
        tok = resp.strip().split()[0] if resp.strip() else "pass"
        return vertex_to_action(tok, state.board_size)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 3. Paired Go Opening Generator & Official Gauntlet Harness
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GoOpening:
    """Balanced paired Go opening prefix."""

    board_size: int
    moves: tuple[int, ...]  # alternating B, W, B, ... actions
    komi: float

    def move_str(self) -> str:
        return " ".join(action_to_vertex(m, self.board_size) for m in self.moves)


def generate_go_openings(
    num_openings: int = 20,
    *,
    board_size: int = 9,
    opening_plies: int = 4,
    komi: Optional[float] = None,
    seed: int = 42,
) -> list[GoOpening]:
    """Generate D4-deduplicated balanced Go opening prefixes (interior/3rd-5th line moves)."""
    adapter = GoBoardAdapter(board_size=board_size, komi=komi)
    eff_komi = adapter.default_komi if komi is None else float(komi)
    rng = np.random.default_rng(seed)

    # Candidate squares on lines 3..center for realistic balanced openings
    n = board_size
    cands: list[int] = []
    min_line = 2 if n >= 9 else 1
    for r in range(min_line, n - min_line):
        for c in range(min_line, n - min_line):
            cands.append(r * n + c)
    cand_arr = np.asarray(cands, dtype=np.int64)

    openings: list[GoOpening] = []
    seen_canon: set[bytes] = set()
    attempts = 0
    max_attempts = max(200, num_openings * 40)

    while len(openings) < num_openings and attempts < max_attempts:
        attempts += 1
        st = adapter.initial_state(komi=eff_komi)
        seq: list[int] = []
        ok = True
        for _ in range(opening_plies):
            legal = adapter.legal_action_mask(st)
            valid = [int(sq) for sq in cand_arr if legal[sq]]
            if not valid:
                ok = False
                break
            act = int(rng.choice(valid))
            seq.append(act)
            st = adapter.apply_action(st, act)
        if not ok:
            continue
        # Canonical D4 key across board
        rel = (st.board * np.int8(st.to_move)).astype(np.int8)
        canon = min(_apply_d4_2d(rel, s).tobytes() for s in range(8))
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        openings.append(GoOpening(board_size=n, moves=tuple(seq), komi=eff_komi))

    return openings


@dataclass
class GoMatchResult:
    """Complete result summary of a paired color-swapped Go gauntlet."""

    player_a: str
    player_b: str
    board_size: int
    komi: float
    num_openings: int
    total_games: int
    wins_a: int
    draws: int
    losses_a: int
    score_rate_a: float
    avg_score_diff_a: float
    elo_diff_a: float
    elo_ci95_low: float
    elo_ci95_high: float
    elo_ci95_bootstrap: tuple[float, float]
    player_a_elapsed_sec: float
    player_a_ms_per_move: float
    player_b_elapsed_sec: float
    player_b_ms_per_move: float
    clock_ratio: float
    pair_outcomes: dict[str, int] = field(default_factory=dict)
    game_scores_a: list[float] = field(default_factory=list)

    def to_dict(self, include_games: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "player_a": self.player_a,
            "player_b": self.player_b,
            "board_size": int(self.board_size),
            "komi": float(self.komi),
            "num_openings": int(self.num_openings),
            "total_games": int(self.total_games),
            "wins_a": int(self.wins_a),
            "draws": int(self.draws),
            "losses_a": int(self.losses_a),
            "score_rate_a": round(float(self.score_rate_a), 4),
            "avg_score_diff_a": round(float(self.avg_score_diff_a), 3),
            "elo_diff_a": round(float(self.elo_diff_a), 2),
            "elo_ci95_low": round(float(self.elo_ci95_low), 2),
            "elo_ci95_high": round(float(self.elo_ci95_high), 2),
            "elo_ci95_bootstrap": [
                round(float(self.elo_ci95_bootstrap[0]), 2),
                round(float(self.elo_ci95_bootstrap[1]), 2),
            ],
            "player_a_elapsed_sec": round(float(self.player_a_elapsed_sec), 3),
            "player_a_ms_per_move": round(float(self.player_a_ms_per_move), 3),
            "player_b_elapsed_sec": round(float(self.player_b_elapsed_sec), 3),
            "player_b_ms_per_move": round(float(self.player_b_ms_per_move), 3),
            "clock_ratio": round(float(self.clock_ratio), 4),
            "pair_outcomes": dict(self.pair_outcomes),
        }
        if include_games:
            d["game_scores_a"] = [round(float(s), 2) for s in self.game_scores_a]
        return d


def _play_single_go_game(
    black_player: GoPlayer,
    white_player: GoPlayer,
    adapter: GoBoardAdapter,
    opening: GoOpening,
    *,
    max_moves: int,
    clocks: dict[int, list[float]],  # key 0=black, 1=white -> [elapsed_sec, moves]
) -> tuple[float, int]:
    """Play one complete Go game from `opening`.

    Returns `(score_from_black_perspective, winner_color)` where winner_color is +1 (B), -1 (W), or 0.
    """
    for pl in (black_player, white_player):
        if hasattr(pl, "new_game"):
            pl.new_game(adapter.board_size, opening.komi)  # type: ignore[attr-defined]

    st = adapter.initial_state(komi=opening.komi)
    for mv in opening.moves:
        c_cur = st.to_move
        st = adapter.apply_action(st, mv)
        for pl in (black_player, white_player):
            if hasattr(pl, "notify_move"):
                pl.notify_move(c_cur, mv)  # type: ignore[attr-defined]

    while not adapter.is_terminal(st) and st.move_count < max_moves:
        is_black = st.to_move == 1
        actor = black_player if is_black else white_player
        other = white_player if is_black else black_player
        clk_idx = 0 if is_black else 1

        t0 = time.perf_counter()
        act = int(actor.select_move(st))
        clocks[clk_idx][0] += time.perf_counter() - t0
        clocks[clk_idx][1] += 1.0

        if act == RESIGN_ACTION:
            winner = -1 if is_black else 1
            return (float(-adapter.num_points) if is_black else float(adapter.num_points)), winner

        if not adapter.is_legal(st, act):
            raise ValueError(
                f"GoPlayer {actor.name!r} played illegal action {act} ({action_to_vertex(act, adapter.board_size)})"
            )

        color_played = st.to_move
        st = adapter.apply_action(st, act)
        if hasattr(other, "notify_move"):
            other.notify_move(color_played, act)  # type: ignore[attr-defined]

    black_end = GoState(
        board_size=adapter.board_size,
        board=st.board,
        to_move=1,
        komi=opening.komi,
        consecutive_passes=2,
    )
    score_black = float(adapter.terminal_reward(black_end))
    winner = 1 if score_black > 1e-6 else (-1 if score_black < -1e-6 else 0)
    return score_black, winner


def run_go_gauntlet(
    player_a: GoPlayer,
    player_b: GoPlayer,
    *,
    board_size: int = 9,
    komi: Optional[float] = None,
    openings: Optional[Sequence[GoOpening]] = None,
    num_openings: int = 10,
    opening_plies: int = 4,
    max_moves: Optional[int] = None,
    seed: int = 42,
    out_json: Optional[str | Path] = None,
    verbose: bool = False,
) -> GoMatchResult:
    """Run a paired color-swapped Go gauntlet with exact Tromp–Taylor scoring & per-player clocks."""
    adapter = GoBoardAdapter(board_size=board_size, komi=komi)
    eff_komi = adapter.default_komi if komi is None else float(komi)
    eff_max_moves = int(max_moves) if max_moves is not None else (140 if board_size == 9 else 420)

    op_list = (
        list(openings)
        if openings is not None
        else generate_go_openings(
            num_openings=num_openings,
            board_size=board_size,
            opening_plies=opening_plies,
            komi=eff_komi,
            seed=seed,
        )
    )
    if not op_list:
        raise ValueError("Cannot run Go gauntlet with 0 openings.")

    wins_a = draws = losses_a = 0
    scores_a: list[float] = []
    pair_scores: list[float] = []
    pair_outcomes = {"WW": 0, "WD": 0, "WL_DD": 0, "LD": 0, "LL": 0}
    a_sec = a_moves = b_sec = b_moves = 0.0

    for idx, op in enumerate(op_list):
        # Game 1: A = Black, B = White
        clk1 = {0: [0.0, 0.0], 1: [0.0, 0.0]}
        sc1_b, w1 = _play_single_go_game(player_a, player_b, adapter, op, max_moves=eff_max_moves, clocks=clk1)
        a_sec += clk1[0][0]
        a_moves += clk1[0][1]
        b_sec += clk1[1][0]
        b_moves += clk1[1][1]
        sc1_a = sc1_b
        p1 = 1.0 if w1 == 1 else (0.0 if w1 == -1 else 0.5)

        # Game 2: B = Black, A = White
        clk2 = {0: [0.0, 0.0], 1: [0.0, 0.0]}
        sc2_b, w2 = _play_single_go_game(player_b, player_a, adapter, op, max_moves=eff_max_moves, clocks=clk2)
        b_sec += clk2[0][0]
        b_moves += clk2[0][1]
        a_sec += clk2[1][0]
        a_moves += clk2[1][1]
        sc2_a = -sc2_b
        p2 = 1.0 if w2 == -1 else (0.0 if w2 == 1 else 0.5)

        for pts_g, sc_g in ((p1, sc1_a), (p2, sc2_a)):
            scores_a.append(sc_g)
            if pts_g == 1.0:
                wins_a += 1
            elif pts_g == 0.0:
                losses_a += 1
            else:
                draws += 1

        pair_pts = p1 + p2
        pair_scores.append(0.5 * pair_pts)
        if pair_pts == 2.0:
            pair_outcomes["WW"] += 1
        elif pair_pts == 1.5:
            pair_outcomes["WD"] += 1
        elif pair_pts == 1.0:
            pair_outcomes["WL_DD"] += 1
        elif pair_pts == 0.5:
            pair_outcomes["LD"] += 1
        else:
            pair_outcomes["LL"] += 1

        if verbose:
            print(
                f"[go-pair {idx+1}/{len(op_list)}] {op.move_str()} | "
                f"g1={sc1_a:+.1f} g2={sc2_a:+.1f} | W-D-L={wins_a}-{draws}-{losses_a}"
            )

    total_g = wins_a + draws + losses_a
    score_rate = (wins_a + 0.5 * draws) / float(max(1, total_g))
    avg_sc = float(np.mean(scores_a)) if scores_a else 0.0
    elo, elo_lo, elo_hi = compute_elo_and_ci95(pair_scores, wins_a, draws, losses_a)

    # Paired-opening bootstrap 95% Elo CI
    n_pairs = len(pair_scores)
    if n_pairs > 1:
        arr = np.asarray(pair_scores, dtype=np.float64)
        eps = 0.5 / float(2 * n_pairs + 1)
        rng = np.random.default_rng(seed + 7)
        idx_b = rng.integers(0, n_pairs, size=(2000, n_pairs))
        means = arr[idx_b].mean(axis=1)
        elos = np.array([_score_to_elo(float(m), eps=eps) for m in means], dtype=np.float64)
        b_lo, b_hi = np.percentile(elos, [2.5, 97.5])
        boot_ci = (float(b_lo), float(b_hi))
    else:
        boot_ci = (elo_lo, elo_hi)

    a_ms = 1000.0 * a_sec / max(1.0, a_moves)
    b_ms = 1000.0 * b_sec / max(1.0, b_moves)
    c_ratio = (a_ms / b_ms) if b_ms > 1e-6 else 0.0

    result = GoMatchResult(
        player_a=player_a.name,
        player_b=player_b.name,
        board_size=board_size,
        komi=eff_komi,
        num_openings=len(op_list),
        total_games=total_g,
        wins_a=wins_a,
        draws=draws,
        losses_a=losses_a,
        score_rate_a=score_rate,
        avg_score_diff_a=avg_sc,
        elo_diff_a=elo,
        elo_ci95_low=elo_lo,
        elo_ci95_high=elo_hi,
        elo_ci95_bootstrap=boot_ci,
        player_a_elapsed_sec=a_sec,
        player_a_ms_per_move=a_ms,
        player_b_elapsed_sec=b_sec,
        player_b_ms_per_move=b_ms,
        clock_ratio=c_ratio,
        pair_outcomes=pair_outcomes,
        game_scores_a=scores_a,
    )
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result.to_dict(include_games=True), indent=2), encoding="utf-8")
    return result
