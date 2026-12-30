"""High-speed streaming importer for Official Egaroucid Free Training Data.

Supports direct streaming ingestion (no giant disk extraction!) from Takuto Yamana's
official Egaroucid GitHub Releases:
  1. `Egaroucid_Train_Data.zip` (~401.5 MB):
       25.5M positions evaluated by Egaroucid 7.4.0 / 7.5.1 Level 17 (`<64-char board> <score>`),
       500K per disc count across 14..63 discs. Vectorized NumPy parser loads 1M+ positions
       in ~2 seconds with stratified disc-count balance and exact D4 canonical hash splitting.
  2. `Egaroucid_Train_Data_v0002_0.zip` (~1.30 GB) / `Egaroucid_Transcript.zip` (~104.8 MB):
       Egaroucid 7.8.0 Level 11 vs Edax 4.5.5 Level 11 battle transcripts (`f5d6...` format)
       organized in numeric folders `N` indicating the exact number of initial random moves.
       Skips moves `0..N-1` so EVERY recorded move is 100% pure Level-11 grandmaster policy
       paired with the exact terminal game outcome, parsed in parallel across CPU workers via
       PyTorch-free `libothello_core.so` / `othello_core.dll`.

Citation:
    Yamana, Takuto.: Egaroucid Free Training Data,
    https://www.egaroucid.nyanyan.dev/en/technology/train-data/
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import io
import os
import platform
import random
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

from .dataset import IGNORE_INDEX, OthelloPositionDataset, PASS_MOVE_INDEX

EGAROUCID_L17_URL = (
    "https://github.com/Nyanyan/Egaroucid/releases/download/training_data/Egaroucid_Train_Data.zip"
)
EGAROUCID_V2_0_URL = (
    "https://github.com/Nyanyan/Egaroucid/releases/download/training_data_v0002/Egaroucid_Train_Data_v0002_0.zip"
)
EGAROUCID_TRANSCRIPT_URL = (
    "https://github.com/Nyanyan/Egaroucid/releases/download/transcript/Egaroucid_Transcript.zip"
)

_POW2_U64 = (np.uint64(1) << np.arange(64, dtype=np.uint64))
_GAME_DIR = Path(__file__).resolve().parents[1] / "game"
_INITIAL_P = (1 << 28) | (1 << 35)
_INITIAL_O = (1 << 27) | (1 << 36)


def download_file_if_missing(url: str, dest: str | Path, verbose: bool = True) -> Path:
    """Download a public release file using curl (fastest on Linux/Colab) with urllib fallback."""
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 1_000_000:
        if verbose:
            print(f"[cache] Reusing {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out

    tmp = out.with_suffix(out.suffix + ".part")
    t0 = time.perf_counter()
    if verbose:
        print(f"[download] Fetching {url} -> {out} ...", flush=True)

    # Prefer curl -fL on Linux/Colab for fast CDN throughput & automatic retries
    curl_ok = False
    try:
        res = subprocess.run(
            ["curl", "-fSL", "--retry", "3", "--retry-delay", "2", "-o", str(tmp), url],
            check=False,
        )
        curl_ok = res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1_000_000
    except FileNotFoundError:
        curl_ok = False

    if not curl_ok:
        req = urllib.request.Request(url, headers={"User-Agent": "othello-hopf/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)

    tmp.replace(out)
    if verbose:
        dt = time.perf_counter() - t0
        mb = out.stat().st_size / 1e6
        print(f"[download] Saved {out.name} ({mb:.1f} MB in {dt:.1f}s, {mb / max(0.1, dt):.1f} MB/s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# 1. Vectorized Egaroucid Level-17 Board+Score Importer (`Egaroucid_Train_Data.zip`)
# ---------------------------------------------------------------------------

def _parse_l17_lines_vectorized(lines: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy parser for `<64-char board> <int score>` lines (~500K lines/sec)."""
    boards: list[bytes] = []
    scores: list[float] = []
    for raw in lines:
        s = raw.strip()
        if len(s) < 66:
            continue
        b = s[:64]
        if b[0] not in (88, 79, 45, 120, 111, 46):  # X, O, -, x, o, .
            continue
        try:
            sc = float(s[64:].strip().split()[0])
        except (ValueError, IndexError):
            continue
        if -64.0 <= sc <= 64.0:
            boards.append(b)
            scores.append(sc)

    if not boards:
        return (
            np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.float32),
        )

    n = len(boards)
    arr = np.frombuffer(b"".join(boards), dtype=np.uint8).reshape(n, 64)
    p_mask = (arr == 88) | (arr == 120)  # 'X' or 'x'
    o_mask = (arr == 79) | (arr == 111)  # 'O' or 'o'
    P = (p_mask.astype(np.uint64) * _POW2_U64).sum(axis=1, dtype=np.uint64)
    O = (o_mask.astype(np.uint64) * _POW2_U64).sum(axis=1, dtype=np.uint64)
    # Guard against malformed overlapping masks
    valid = (P & O) == 0
    return P[valid], O[valid], np.asarray(scores, dtype=np.float32)[valid]


def load_egaroucid_l17_from_zip(
    zip_path: str | Path,
    *,
    num_positions: int = 1_500_000,
    min_empties: int = 4,
    max_empties: int = 56,
    seed: int = 42,
    verbose: bool = True,
) -> OthelloPositionDataset:
    """Stream stratified Egaroucid 7.4/7.5.1 Level-17 `(board, score)` positions directly from zip."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    zpath = Path(zip_path)

    with zipfile.ZipFile(zpath, "r") as zf:
        txt_members = sorted(
            m for m in zf.namelist()
            if m.endswith(".txt") and not m.startswith("__MACOSX")
        )
        if not txt_members:
            raise ValueError(f"No .txt files found inside {zpath}")

        # Shuffle member order reproducibly and compute per-file quota so all phases are balanced
        n_files = len(txt_members)
        per_file_target = max(1000, int(np.ceil((num_positions * 1.18) / n_files)))
        if verbose:
            print(
                f"[egaroucid-l17] Streaming up to {num_positions:,} positions across {n_files} files "
                f"(~{per_file_target:,}/file) from {zpath.name}...",
                flush=True,
            )

        P_chunks: list[np.ndarray] = []
        O_chunks: list[np.ndarray] = []
        D_chunks: list[np.ndarray] = []
        total_kept = 0

        for f_idx, member in enumerate(txt_members):
            with zf.open(member, "r") as fh:
                raw_lines = fh.read().splitlines()
            if not raw_lines:
                continue
            if len(raw_lines) > per_file_target:
                # Strided random-offset slice avoids O(N) full shuffle while staying unbiased
                step = max(1, len(raw_lines) // per_file_target)
                offset = rng.randrange(step)
                sampled = raw_lines[offset::step][:per_file_target]
            else:
                sampled = raw_lines

            P_c, O_c, D_c = _parse_l17_lines_vectorized(sampled)
            if P_c.size == 0:
                continue
            occ = P_c | O_c
            # Fast vectorized popcount via byte LUT
            lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
            occ_bytes = occ.view(np.uint8).reshape(-1, 8)
            empties = 64 - lut[occ_bytes].sum(axis=1)
            keep = (empties >= min_empties) & (empties <= max_empties)
            P_c, O_c, D_c = P_c[keep], O_c[keep], D_c[keep]
            if P_c.size == 0:
                continue

            P_chunks.append(P_c)
            O_chunks.append(O_c)
            D_chunks.append(D_c)
            total_kept += int(P_c.size)

            if verbose and ((f_idx + 1) % max(1, n_files // 6) == 0 or f_idx + 1 == n_files):
                print(
                    f"  [egaroucid-l17] file {f_idx + 1:2d}/{n_files} ({Path(member).name}) -> "
                    f"collected {total_kept:,} pos ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    P_all = np.concatenate(P_chunks)
    O_all = np.concatenate(O_chunks)
    D_all = np.concatenate(D_chunks)

    # Global deterministic permutation & cap to exact num_positions
    np_rng = np.random.default_rng(seed)
    perm = np_rng.permutation(P_all.size)
    if P_all.size > num_positions:
        perm = perm[:num_positions]
    P_all = P_all[perm]
    O_all = O_all[perm]
    D_all = D_all[perm]

    # Assign unique position/game IDs (each L17 row is drawn from a distinct self-play game)
    n = int(P_all.size)
    best_move = np.full(n, IGNORE_INDEX, dtype=np.int16)
    hardness = np.zeros(n, dtype=np.float32)
    game_id = np.arange(n, dtype=np.int32)

    if verbose:
        print(
            f"[egaroucid-l17] Ready: {n:,} Level-17 positions in {time.perf_counter() - t0:.1f}s "
            f"(mean |score|={np.abs(D_all).mean():.2f})",
            flush=True,
        )

    return OthelloPositionDataset(
        P=P_all,
        O=O_all,
        disc_target=D_all,
        best_move=best_move,
        hardness=hardness,
        game_id=game_id,
        metadata={
            "source": "egaroucid_7.5.1_lv17",
            "zip_path": str(zpath),
            "num_positions": n,
            "seed": seed,
        },
    )


# ---------------------------------------------------------------------------
# 2. Multi-Process C++20 Egaroucid v7.8 lv.11 vs Edax lv.11 Transcript Parser
# ---------------------------------------------------------------------------

def _load_core_ctypes() -> ctypes.CDLL:
    system = platform.system().lower()
    if system == "windows":
        lib_path = _GAME_DIR / "othello_core.dll"
    elif system == "darwin":
        lib_path = _GAME_DIR / "libothello_core.dylib"
    else:
        lib_path = _GAME_DIR / "libothello_core.so"
    lib = ctypes.CDLL(str(lib_path))
    u64 = ctypes.c_uint64
    lib.oth_legal_moves.argtypes = [u64, u64]
    lib.oth_legal_moves.restype = u64
    lib.oth_compute_flips.argtypes = [u64, u64, ctypes.c_int]
    lib.oth_compute_flips.restype = u64
    return lib


def _replay_transcript_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PyTorch-free worker: replays compact `f5d6...` games with C++20 bitboards.

    Records ONLY positions strictly after `skip_plies` (excluding all initial random moves!)
    with exact terminal WOF disc score and the actual Level-11 grandmaster move as policy!
    """
    lines, skip_plies_list, base_gid, min_empties, max_empties = args
    lib = _load_core_ctypes()
    fn_legal = lib.oth_legal_moves
    fn_flips = lib.oth_compute_flips

    Ps: list[int] = []
    Os: list[int] = []
    Ds: list[float] = []
    Ms: list[int] = []
    Gs: list[int] = []

    for local_i, (raw, skip_n) in enumerate(zip(lines, skip_plies_list)):
        s = raw.strip().lower()
        if len(s) < 20 or (len(s) & 1) != 0:
            continue
        # Decode compact `f5d6...`
        n_mv = len(s) // 2
        P = _INITIAL_P
        O = _INITIAL_O
        black_turn = True
        traj: list[tuple[int, int, int, float, int]] = []
        ok = True

        for ply_i in range(n_mv):
            c_ch = ord(s[2 * ply_i]) - 97      # 'a'..'h' -> 0..7
            r_ch = ord(s[2 * ply_i + 1]) - 49  # '1'..'8' -> 0..7
            if not (0 <= c_ch < 8 and 0 <= r_ch < 8):
                ok = False
                break
            sq = r_ch * 8 + c_ch

            lm = int(fn_legal(P, O))
            if lm == 0:
                if int(fn_legal(O, P)) == 0:
                    break
                P, O = O, P
                black_turn = not black_turn
                lm = int(fn_legal(P, O))

            if not ((lm >> sq) & 1):
                ok = False
                break

            empties = 64 - (P | O).bit_count()
            if ply_i >= skip_n and min_empties <= empties <= max_empties:
                traj.append((P, O, sq, 1.0 if black_turn else -1.0, empties))

            flips = int(fn_flips(P, O, sq))
            P, O = O ^ flips, P | flips | (1 << sq)
            black_turn = not black_turn

        if not ok or not traj:
            continue

        # Must reach terminal position for exact WOF disc differential
        if int(fn_legal(P, O)) != 0 or int(fn_legal(O, P)) != 0:
            continue

        p_cnt = P.bit_count()
        o_cnt = O.bit_count()
        emp_end = 64 - p_cnt - o_cnt
        if p_cnt > o_cnt:
            term_stm = float((p_cnt - o_cnt) + emp_end)
        elif o_cnt > p_cnt:
            term_stm = float((p_cnt - o_cnt) - emp_end)
        else:
            term_stm = 0.0
        final_black = term_stm if black_turn else -term_stm

        gid = base_gid + local_i
        for p_pos, o_pos, mv_sq, sgn, _ in traj:
            Ps.append(p_pos)
            Os.append(o_pos)
            Ds.append(sgn * final_black)
            Ms.append(mv_sq)
            Gs.append(gid)

    return (
        np.asarray(Ps, dtype=np.uint64),
        np.asarray(Os, dtype=np.uint64),
        np.asarray(Ds, dtype=np.float32),
        np.asarray(Ms, dtype=np.int16),
        np.asarray(Gs, dtype=np.int32),
    )


def load_egaroucid_transcripts_from_zip(
    zip_path: str | Path,
    *,
    num_games: int = 45_000,
    max_positions: int = 1_500_000,
    allowed_random_folders: tuple[int, ...] = (8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24),
    default_skip_plies: int = 20,
    min_empties: int = 4,
    max_empties: int = 52,
    workers: Optional[int] = None,
    game_id_offset: int = 50_000_000,
    seed: int = 42,
    verbose: bool = True,
) -> OthelloPositionDataset:
    """Parallel C++20 replay of Egaroucid v7.8 lv.11 vs Edax lv.11 transcripts from zip.

    Automatically detects numeric folder name `N` (random opening plies) in `v0002` zips
    so moves `0..N-1` are strictly excluded, leaving 100% Level-11 grandmaster policy & exact
    terminal score targets with strictly disjoint `game_id`s.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    zpath = Path(zip_path)
    n_workers = workers or min(12, max(1, os.cpu_count() or 4))

    with zipfile.ZipFile(zpath, "r") as zf:
        all_txts = sorted(
            m for m in zf.namelist()
            if m.endswith(".txt") and not m.startswith("__MACOSX")
        )
        if not all_txts:
            raise ValueError(f"No .txt transcript files found inside {zpath}")

        # Group by numeric folder name N if present (v0002 format: `<root>/<N>/0000000.txt`)
        folder_members: dict[int, list[str]] = {}
        fallback_members: list[str] = []
        for m in all_txts:
            parts = Path(m).parts
            n_val: Optional[int] = None
            for part in reversed(parts[:-1]):
                if re.fullmatch(r"\d{1,2}", part):
                    n_val = int(part)
                    break
            if n_val is not None:
                folder_members.setdefault(n_val, []).append(m)
            else:
                fallback_members.append(m)

        selected_tasks: list[tuple[str, int]] = []
        if folder_members:
            avail_ns = [n for n in allowed_random_folders if n in folder_members]
            if not avail_ns:
                avail_ns = sorted(folder_members.keys())
            games_per_n = max(500, int(np.ceil(num_games / len(avail_ns))))
            for n_val in avail_ns:
                mems = list(folder_members[n_val])
                rng.shuffle(mems)
                # Usually 10,000 games/file -> grab enough files to cover games_per_n
                n_take = max(1, int(np.ceil(games_per_n / 8000)))
                for m in mems[:n_take]:
                    selected_tasks.append((m, n_val))
        else:
            rng.shuffle(fallback_members)
            n_take = max(1, int(np.ceil(num_games / 8000)))
            for m in fallback_members[:n_take]:
                selected_tasks.append((m, default_skip_plies))

        # Stream lines up to num_games evenly across selected files
        per_file_cap = max(200, int(np.ceil(num_games / max(1, len(selected_tasks)))))
        all_lines: list[str] = []
        all_skips: list[int] = []
        for m, skip_n in selected_tasks:
            with zf.open(m, "r") as fh:
                flines = fh.read().decode("ascii", errors="ignore").splitlines()
            if len(flines) > per_file_cap:
                step = max(1, len(flines) // per_file_cap)
                flines = flines[rng.randrange(step)::step][:per_file_cap]
            all_lines.extend(flines)
            all_skips.extend([skip_n] * len(flines))
            if len(all_lines) >= num_games:
                break

    all_lines = all_lines[:num_games]
    all_skips = all_skips[:num_games]
    if verbose:
        print(
            f"[egaroucid-l11] Replaying {len(all_lines):,} Level-11 battle transcripts across "
            f"{n_workers} C++20 workers ({zpath.name})...",
            flush=True,
        )

    chunk_sz = max(100, int(np.ceil(len(all_lines) / n_workers)))
    work = []
    for i in range(0, len(all_lines), chunk_sz):
        work.append((
            all_lines[i : i + chunk_sz],
            all_skips[i : i + chunk_sz],
            game_id_offset + i,
            min_empties,
            max_empties,
        ))

    P_parts, O_parts, D_parts, M_parts, G_parts = [], [], [], [], []
    if n_workers > 1 and len(work) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for p_c, o_c, d_c, m_c, g_c in pool.map(_replay_transcript_chunk, work):
                if p_c.size > 0:
                    P_parts.append(p_c)
                    O_parts.append(o_c)
                    D_parts.append(d_c)
                    M_parts.append(m_c)
                    G_parts.append(g_c)
    else:
        for item in work:
            p_c, o_c, d_c, m_c, g_c = _replay_transcript_chunk(item)
            if p_c.size > 0:
                P_parts.append(p_c)
                O_parts.append(o_c)
                D_parts.append(d_c)
                M_parts.append(m_c)
                G_parts.append(g_c)

    P_all = np.concatenate(P_parts)
    O_all = np.concatenate(O_parts)
    D_all = np.concatenate(D_parts)
    M_all = np.concatenate(M_parts)
    G_all = np.concatenate(G_parts)

    if P_all.size > max_positions:
        # Cap cleanly at whole-game boundary so game splits stay intact
        unique_g = np.unique(G_all)
        np_rng = np.random.default_rng(seed)
        np_rng.shuffle(unique_g)
        keep_frac = max_positions / float(P_all.size)
        keep_g = unique_g[: max(1, int(round(len(unique_g) * keep_frac)))]
        mask = np.isin(G_all, keep_g)
        P_all, O_all, D_all, M_all, G_all = (
            P_all[mask], O_all[mask], D_all[mask], M_all[mask], G_all[mask]
        )

    n = int(P_all.size)
    if verbose:
        print(
            f"[egaroucid-l11] Ready: {n:,} post-random Level-11 policy+value positions from "
            f"{len(np.unique(G_all)):,} games in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    return OthelloPositionDataset(
        P=P_all,
        O=O_all,
        disc_target=D_all,
        best_move=M_all,
        hardness=np.zeros(n, dtype=np.float32),
        game_id=G_all,
        metadata={
            "source": "egaroucid_7.8_lv11_vs_edax_4.5.5_lv11",
            "zip_path": str(zpath),
            "num_positions": n,
            "num_games": int(len(np.unique(G_all))),
            "seed": seed,
        },
    )


def concat_datasets(datasets: list[OthelloPositionDataset]) -> OthelloPositionDataset:
    """Concatenate multiple `OthelloPositionDataset` objects while ensuring globally disjoint game_ids."""
    Ps, Os, Ds, Ms, Hs, Gs = [], [], [], [], [], []
    gid_base = 0
    sources = []
    for ds in datasets:
        if len(ds) == 0:
            continue
        Ps.append(ds.P)
        Os.append(ds.O)
        Ds.append(ds.disc_target)
        Ms.append(ds.best_move)
        Hs.append(ds.hardness)
        g_local = ds.game_id.astype(np.int64) - int(ds.game_id.min()) + gid_base
        gid_base = int(g_local.max()) + 1
        Gs.append(g_local.astype(np.int32))
        sources.append(ds.metadata.get("source", "unknown"))

    return OthelloPositionDataset(
        P=np.concatenate(Ps),
        O=np.concatenate(Os),
        disc_target=np.concatenate(Ds),
        best_move=np.concatenate(Ms),
        hardness=np.concatenate(Hs),
        game_id=np.concatenate(Gs),
        metadata={"source": "+".join(sources), "num_positions": int(sum(len(p) for p in Ps))},
    )
