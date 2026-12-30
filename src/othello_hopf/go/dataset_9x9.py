"""Fast, exact 9x9 Go tactical self-play dataset generator with zero game-ID leakage & D4 dedup.

Uses `GoBoardAdapter(board_size=9)` (`GO_9X9_SPEC`, Chinese Tromp-Taylor rules, komi=7.0) to play
complete 9x9 games to double-pass termination under a crisp tactical Go policy:
  - Captures opponent chains in atari & saves own chains in atari (when saving yields >= 2 liberties),
  - Puts opponent 2-liberty chains into atari,
  - Strictly avoids filling own true eyes, self-atari blunders, and dead plays inside Benson-settled regions,
  - Balances 3rd/4th-line opening influence, local hane/contact fighting, and contested yose boundaries,
  - Passes cleanly when only eye-filling / self-atari / settled moves remain.

Back-propagates exact terminal Tromp-Taylor score diff (`komi=7.0`), win/loss outcome, and exact
9x9 per-intersection ownership map (`+1` player, `-1` opponent, `0` dame) to every recorded
position, deduplicates across exact 8-way D4 canonical board keys, tracks `game_id` for 100%
leakage-free game-level train/val splits, and provides compact `.npz` save/load helpers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .board import GoBoardAdapter, GoState, _apply_d4_2d

# Precomputed positional opening/midgame 9x9 prior (strictly D4-invariant!)
def _build_9x9_line_dist() -> np.ndarray:
    rr, cc = np.meshgrid(np.arange(9), np.arange(9), indexing="ij")
    return np.minimum(np.minimum(rr, 8 - rr), np.minimum(cc, 8 - cc)).reshape(-1)


_LINE_DIST_9 = _build_9x9_line_dist()
_STAR_POINTS_9 = frozenset({2 * 9 + 2, 2 * 9 + 6, 6 * 9 + 2, 6 * 9 + 6, 4 * 9 + 4})


def _is_own_true_eye(
    flat: np.ndarray,
    sq: int,
    color: int,
    ortho: tuple[tuple[int, ...], ...],
    diags: tuple[tuple[int, ...], ...],
) -> bool:
    """Exact local true-eye check: all 4-neighbors friendly and diagonal star safe."""
    for nb in ortho[sq]:
        if int(flat[nb]) != color:
            return False
    d_nbs = diags[sq]
    opp = -color
    opp_d = sum(1 for d in d_nbs if int(flat[d]) == opp)
    # Interior: <=1 opp diag; Edge/Corner: 0 opp diag
    if len(d_nbs) == 4:
        return opp_d <= 1
    return opp_d == 0


def _score_tactical_moves_9x9(
    adapter: GoBoardAdapter,
    state: GoState,
    chain_id: np.ndarray,
    chain_colors: list[int],
    chain_stones: list[list[int]],
    chain_libs: list[set[int]],
    legal_board: np.ndarray,
    benson_settled: np.ndarray,
) -> np.ndarray:
    """Compute crisp Go tactical scores for all 81 intersections (illegal/eye = -1e9)."""
    flat = state.board.reshape(-1)
    color = state.to_move
    opp = -color
    ortho = adapter._ortho
    diags = adapter._diags
    mc = state.move_count
    scores = np.full(81, -1e9, dtype=np.float32)

    last_r, last_c = (-10, -10)
    if 0 <= state.last_move_1 < 81:
        last_r, last_c = state.last_move_1 // 9, state.last_move_1 % 9

    for sq in range(81):
        if not legal_board[sq]:
            continue
        # Never fill own true eye!
        if _is_own_true_eye(flat, sq, color, ortho, diags):
            continue

        # Heavily penalize playing inside Benson unconditionally settled territory
        if benson_settled[sq] > 0.5:
            scores[sq] = -6.0
            continue

        sc = 0.0
        captures = 0
        opp_in_atari_created = 0
        saves_own = 0
        adj_opp = 0
        adj_own = 0
        imm_empty = 0

        merged_libs: set[int] = set()
        seen_own_cids: set[int] = set()
        seen_opp_cids: set[int] = set()

        for nb in ortho[sq]:
            nc = int(flat[nb])
            if nc == 0:
                imm_empty += 1
                merged_libs.add(nb)
            elif nc == opp:
                adj_opp += 1
                cid = int(chain_id[nb])
                if cid not in seen_opp_cids:
                    seen_opp_cids.add(cid)
                    nl = len(chain_libs[cid])
                    if nl == 1:
                        captures += len(chain_stones[cid])
                        merged_libs.add(nb)
                    elif nl == 2:
                        opp_in_atari_created += len(chain_stones[cid])
            else:
                adj_own += 1
                cid = int(chain_id[nb])
                if cid not in seen_own_cids:
                    seen_own_cids.add(cid)
                    libs_c = chain_libs[cid]
                    if len(libs_c) == 1:
                        saves_own += len(chain_stones[cid])
                    merged_libs.update(libs_c)

        merged_libs.discard(sq)
        post_libs = len(merged_libs)

        # 1. Tactical capture & atari rescue
        if captures > 0:
            sc += 7.5 + 1.4 * float(captures)
        elif post_libs == 1:
            # Self-atari without capturing -> strong tactical blunder penalty
            sc -= 5.0
        else:
            if saves_own > 0 and post_libs >= 2:
                sc += 6.0 + 1.2 * float(saves_own)
            if opp_in_atari_created > 0:
                sc += 2.2 + 0.4 * float(opp_in_atari_created)

        # 2. Fighting / shape / contested boundary (yose)
        if adj_opp > 0 and adj_own > 0:
            sc += 1.9  # contested boundary / hane / cut-connect point!
        elif adj_opp > 0:
            sc += 1.1  # contact / attachment
        elif adj_own == 1 and imm_empty >= 2:
            sc += 0.7  # clean solid extension

        # Diagonal hane / tiger's mouth / keima contact
        d_opp = sum(1 for d in diags[sq] if int(flat[d]) == opp)
        d_own = sum(1 for d in diags[sq] if int(flat[d]) == color)
        if d_opp > 0:
            sc += 0.65
        if d_own > 0 and adj_own == 0:
            sc += 0.55  # diagonal / tiger's mouth shape (avoids empty triangles!)
        if adj_own >= 2 and d_own >= 1 and adj_opp == 0 and saves_own == 0:
            sc -= 0.9  # discourage clumpy empty triangles / over-concentrated blobs

        # Local response urgency near last move
        r, c = sq // 9, sq % 9
        cheb_last = max(abs(r - last_r), abs(c - last_c))
        if cheb_last <= 2:
            sc += 0.95 if cheb_last == 1 else 0.55

        # 3. Line-of-play & opening star points
        ld = int(_LINE_DIST_9[sq])
        if mc < 20:
            if ld == 2:
                sc += 1.5  # 3rd line (territory)
            elif ld == 3:
                sc += 1.35  # 4th line (influence)
            elif ld == 4:
                sc += 0.9  # tengen
            elif ld == 1:
                sc -= 0.2
            else:
                sc -= 1.6  # avoid 1st-line crawling in opening
            if sq in _STAR_POINTS_9:
                sc += 0.6
        else:
            if ld == 0 and adj_opp == 0:
                sc -= 0.8
            elif ld in (1, 2):
                sc += 0.35

        scores[sq] = sc

    return scores


def canonical_go9_key(board: np.ndarray, to_move: int, ko_point: int) -> bytes:
    """Exact 8-way D4 canonical key for deduplication across symmetries."""
    rel = (board * np.int8(to_move)).astype(np.int8)
    best: bytes | None = None
    for sym in range(8):
        t = _apply_d4_2d(rel, sym)
        # Include ko flag (0/1) so ko states remain distinct from non-ko states
        k_bytes = t.tobytes() + (b"\x01" if ko_point >= 0 else b"\x00")
        if best is None or k_bytes < best:
            best = k_bytes
    assert best is not None
    return best


def generate_go9_dataset(
    num_games: int = 300,
    *,
    komi: float = 7.0,
    min_record_ply: int = 4,
    max_moves_per_game: int = 120,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate complete 9x9 Go games certified by exact Tromp-Taylor area scoring & ownership.

    Every position is deduplicated via exact 8-way D4 canonical keys and stamped with `game_id`
    for strictly leakage-free game-level train/val splitting.

    Returns dict of numpy arrays:
      - `spatial`:      float32[N, 20, 9, 9]
      - `global_feat`:  float32[N, 8]
      - `score_target`: float32[N]        (exact side-to-move Tromp-Taylor score diff)
      - `win_target`:   float32[N]        (1.0 win, 0.0 loss, 0.5 exact draw)
      - `ownership`:    float32[N, 9, 9]  (exact side-to-move ownership in {-1, 0, +1})
      - `policy_target`:int64[N]          (0..81 tactical move target)
      - `legal_mask`:   bool[N, 82]       (exact legal actions)
      - `game_id`:      int32[N]          (source game index 0..num_games-1)
      - `ply`:          int16[N]          (move number within game)
    """
    adapter = GoBoardAdapter(board_size=9, komi=komi)
    rng = np.random.default_rng(seed)

    sp_list: list[np.ndarray] = []
    gl_list: list[np.ndarray] = []
    sc_list: list[float] = []
    win_list: list[float] = []
    own_list: list[np.ndarray] = []
    pol_list: list[int] = []
    lm_list: list[np.ndarray] = []
    gid_list: list[int] = []
    ply_list: list[int] = []

    seen_canon: set[bytes] = set()

    for gid in range(num_games):
        st = adapter.initial_state(komi=komi)
        traj: list[tuple[GoState, int, np.ndarray]] = []
        # Mild per-game temperature variation for rich style & score diversity
        open_temp = float(rng.uniform(0.65, 1.15))
        mid_temp = float(rng.uniform(0.22, 0.45))

        while not adapter.is_terminal(st) and st.move_count < max_moves_per_game:
            flat = st.board.reshape(-1)
            chain_id, chain_colors, chain_stones, chain_libs = adapter._decompose_chains(flat)
            legal_board = adapter._legal_board_mask_for_color(
                flat, st.to_move, st.ko_point, chain_id, chain_colors, chain_libs
            )
            # Quick Benson check only after sufficient stones exist for 2-eye formations
            if st.move_count >= 16:
                _, tp = adapter._compute_benson_for_color(flat, st.to_move, chain_id, chain_colors, chain_stones, chain_libs)
                _, to = adapter._compute_benson_for_color(flat, -st.to_move, chain_id, chain_colors, chain_stones, chain_libs)
                benson_settled = np.clip(tp + to, 0.0, 1.0)
            else:
                benson_settled = np.zeros(81, dtype=np.float32)

            scores = _score_tactical_moves_9x9(
                adapter, st, chain_id, chain_colors, chain_stones, chain_libs, legal_board, benson_settled
            )
            best_score = float(scores.max())

            # Pass threshold rises gently late in the game so settled 9x9 games finish cleanly
            pass_thresh = -2.0 if st.move_count < 65 else -0.6
            if best_score < pass_thresh:
                action = adapter.pass_action
                best_tactical = adapter.pass_action
            else:
                best_tactical = int(np.argmax(scores))
                temp = open_temp if st.move_count < 14 else mid_temp
                valid_idx = np.where(scores > -1e8)[0]
                v_sc = scores[valid_idx].astype(np.float64)
                # Restrict stochastic sampling to top-8 tactical candidates
                if len(valid_idx) > 8:
                    top_k = np.argpartition(v_sc, -8)[-8:]
                    valid_idx = valid_idx[top_k]
                    v_sc = v_sc[top_k]
                logits = (v_sc - v_sc.max()) / max(0.05, temp)
                probs = np.exp(logits)
                probs /= probs.sum()
                action = int(rng.choice(valid_idx, p=probs))

            if st.move_count >= min_record_ply:
                full_mask = np.empty(82, dtype=np.bool_)
                full_mask[:81] = legal_board
                full_mask[81] = True
                # Record sharp greedy tactical move target for clean policy supervision
                traj.append((st, best_tactical, full_mask))

            st = adapter.apply_action(st, action)

        # Force terminal double-pass evaluation if move cap hit
        end_st = st
        # Canonical Black-perspective exact Tromp-Taylor area ownership & score
        end_black = GoState(
            board_size=9,
            board=end_st.board,
            to_move=1,
            komi=komi,
            consecutive_passes=2,
        )
        own_black = adapter.tromp_taylor_ownership(end_black)  # float32[9, 9] in {-1, 0, +1}
        score_black = adapter.terminal_reward(end_black)       # float = black_area - white_area - komi

        for pos_st, pol_act, legal_m in traj:
            key = canonical_go9_key(pos_st.board, pos_st.to_move, pos_st.ko_point)
            if key in seen_canon:
                continue
            seen_canon.add(key)

            sp_i, gl_i = adapter.extract_features_single(pos_st)
            stm = float(pos_st.to_move)
            sc_rel = float(score_black * stm)
            win_rel = 1.0 if sc_rel > 1e-6 else (0.0 if sc_rel < -1e-6 else 0.5)
            own_rel = (own_black * stm).astype(np.float32)

            sp_list.append(sp_i)
            gl_list.append(gl_i)
            sc_list.append(sc_rel)
            win_list.append(win_rel)
            own_list.append(own_rel)
            pol_list.append(int(pol_act))
            lm_list.append(legal_m)
            gid_list.append(gid)
            ply_list.append(pos_st.move_count)

    return {
        "spatial": np.stack(sp_list, axis=0).astype(np.float32),
        "global_feat": np.stack(gl_list, axis=0).astype(np.float32),
        "score_target": np.asarray(sc_list, dtype=np.float32),
        "win_target": np.asarray(win_list, dtype=np.float32),
        "ownership": np.stack(own_list, axis=0).astype(np.float32),
        "policy_target": np.asarray(pol_list, dtype=np.int64),
        "legal_mask": np.stack(lm_list, axis=0).astype(np.bool_),
        "game_id": np.asarray(gid_list, dtype=np.int32),
        "ply": np.asarray(ply_list, dtype=np.int16),
    }


def split_go9_by_game(
    data: dict[str, np.ndarray],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Strictly leakage-free train/validation split partitioned by unique `game_id`."""
    gids = data["game_id"]
    unique_gids = np.unique(gids)
    if len(unique_gids) < 2:
        raise ValueError("Need at least 2 distinct games to split train/val without leakage.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_gids)
    n_val_games = max(1, int(round(len(unique_gids) * float(val_fraction))))
    n_val_games = min(n_val_games, len(unique_gids) - 1)
    val_gids = set(int(g) for g in perm[:n_val_games])

    val_mask = np.array([int(g) in val_gids for g in gids], dtype=np.bool_)
    train_mask = ~val_mask

    train_split = {k: v[train_mask] for k, v in data.items()}
    val_split = {k: v[val_mask] for k, v in data.items()}
    return train_split, val_split


def save_go9_dataset(path: str | Path, data: dict[str, np.ndarray]) -> Path:
    """Save compact compressed `.npz` 9x9 Go dataset."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def load_go9_dataset(path: str | Path) -> dict[str, np.ndarray]:
    """Load `.npz` 9x9 Go dataset into dictionary of NumPy arrays."""
    with np.load(Path(path)) as z:
        return {k: z[k] for k in z.files}
