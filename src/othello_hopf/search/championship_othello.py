"""Championship World-#1 Othello Search Driver & Multi-Control Tournament Harness.

Clean-room Track-2 Othello championship module combining:
1. Two-Stage `Ex20+WDL27` Endgame Authority:
   - Exact full-score YBWC root solving at `empties <= exact_root_empties` (default 20..22).
   - Zero-window WDL root solving (`bitboard.solve_wdl_best_move`, gracefully falling back
     when not yet compiled) at `exact_root_empties < empties <= wdl_root_empties` (default 24..27):
     locks in mathematically proven Wins (and optionally Draws) immediately, while falling back
     to neural PUCT-MCTS on proven Losses or timeouts to maximize practical swindle/margin play.
2. Uncertainty-Weighted KataGo LCB & Dynamic Midgame Time Allocator:
   - Seamlessly consumes `HopfV6` uncertainty outputs `(value_mean, value_std, wdl_logits)` AND
     `HopfV5` / `HopfOthelloNet` / baseline models via clean duck-typing.
   - Dynamically scales per-move time budgets (`0.5x..2.2x` base budget) with time banking across
     high-entropy / high-uncertainty / razor-close midgame positions while cutting short on
     forced or decided lines.
3. Multi-Control Official Tournament Gauntlet Harness (`run_championship_gauntlet`):
   - Supports fixed-level opponents (`edax:18`, `edax:21`, `egaroucid:15`, `egaroucid:18`,
     `egaroucid:21`, `pvs:4`), real wall-clock controls (`edax:1s`, `edax:5s`, `edax:15s`,
     `egaroucid:1s`, `egaroucid:5s`, `egaroucid:15s`), and direct `OthelloPlayer` instances.
   - Always logs separate `bot_ms_per_move`, `opp_ms_per_move`, `clock_ratio`, paired-opening
     exact bootstrap & analytical 95% Elo CIs, and optional `XOTOpeningBook` hit statistics.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game import bitboard as bb
from ..game.features import extract_features_single
from ..game.xot import XOTOpening, generate_balanced_xot_openings
from ..models.hopf_net import HopfOutput
from .edax_bridge import (
    CppPVSPlayer,
    EdaxPlayer,
    EgaroucidPlayer,
    MatchResult,
    OthelloPlayer,
    _score_to_elo,
    board_to_edax_str,
    compute_elo_and_ci95,
    find_edax_binary,
    find_egaroucid_binary,
)
from .fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
)
from .mcts import BatchedPUCTPlayer, MCTSConfig, MCTSResult, MCTSStats, PASS_ACTION
from .xot_book import XOTOpeningBook

try:
    from ..kernels.triton_flash_ctc import TRITON_AVAILABLE as _FLASH_CTC_TRITON_AVAILABLE
except Exception:  # pragma: no cover - optional Triton dependency
    _FLASH_CTC_TRITON_AVAILABLE = False


def _auto_enable_flash_ctc(
    model: nn.Module,
    device: torch.device,
    *,
    enabled: bool = True,
) -> int:
    """Enable `use_flash_ctc=True` on all `HermitianCTCV6Attention` modules when Triton is available on CUDA.

    Strictly guarded on `TRITON_AVAILABLE and device.type == 'cuda'` so Windows/CPU/non-Triton
    environments stay on the fast dense PyTorch path with zero performance regression.
    Returns the number of attention modules upgraded.
    """
    if not (enabled and _FLASH_CTC_TRITON_AVAILABLE and device.type == "cuda"):
        return 0
    upgraded = 0
    for mod in model.modules():
        if hasattr(mod, "use_flash_ctc") and getattr(mod, "attn_mode", "hermitian_ctc") == "hermitian_ctc":
            if not getattr(mod, "use_flash_ctc", False):
                setattr(mod, "use_flash_ctc", True)
            upgraded += 1
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "use_flash_ctc"):
        setattr(cfg, "use_flash_ctc", True)
    bb_mod = getattr(model, "backbone", None)
    if bb_mod is not None and getattr(bb_mod, "cfg", None) is not None and hasattr(bb_mod.cfg, "use_flash_ctc"):
        setattr(bb_mod.cfg, "use_flash_ctc", True)
    return upgraded


# ---------------------------------------------------------------------------
# 1. Duck-Typed Output Extraction (HopfV6 + HopfV5 + HopfOthelloNet + Dicts)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RootEvalProbe:
    """Normalized single-position neural readout for dynamic time & LCB calibration."""

    disc_mean: float
    value_std: float
    wdl_probs: tuple[float, float, float]  # (p_loss, p_draw, p_win)
    policy_entropy: float                  # normalized in [0, 1]
    top2_prior_gap: float                  # p_top1 - p_top2 in [0, 1]


def _extract_model_tensors(
    out: Any,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Duck-type `(disc_mean [B], value_std [B] | None, wdl_logits [B, 3], policy_logits [B, 65])`.

    Supports `HopfV6Output` (value_mean/value_std or disc_diff/disc_std), `HopfOutput`,
    plain dicts, and `(disc, wdl, pol[, std])` tuples.
    """
    if isinstance(out, HopfOutput):
        v_std = getattr(out, "value_std", None)
        if v_std is None:
            v_std = getattr(out, "disc_std", None)
        return out.disc_diff, v_std, out.wdl_logits, out.policy_logits

    if isinstance(out, dict):
        disc = out.get("value_mean", out.get("disc_diff"))
        if disc is None:
            raise KeyError("Model dict output missing 'value_mean' / 'disc_diff'.")
        v_std = out.get("value_std", out.get("disc_std"))
        wdl = out.get("wdl_logits")
        if wdl is None and "wdl_probs" in out:
            wdl = torch.log(torch.as_tensor(out["wdl_probs"], dtype=torch.float32).clamp_min(1e-7))
        if wdl is None:
            raise KeyError("Model dict output missing 'wdl_logits' / 'wdl_probs'.")
        pol = out["policy_logits"]
        return (
            torch.as_tensor(disc),
            None if v_std is None else torch.as_tensor(v_std),
            torch.as_tensor(wdl),
            torch.as_tensor(pol),
        )

    # Generic dataclass / object (e.g., future HopfV6Output without hard import!)
    if hasattr(out, "policy_logits") and (hasattr(out, "value_mean") or hasattr(out, "disc_diff")):
        disc = getattr(out, "value_mean", None)
        if disc is None:
            disc = getattr(out, "disc_diff")
        v_std = getattr(out, "value_std", None)
        if v_std is None:
            v_std = getattr(out, "disc_std", None)
        if v_std is None and hasattr(out, "value_log_std"):
            v_std = torch.exp(torch.as_tensor(getattr(out, "value_log_std")).clamp(-4.0, 4.0))
        wdl = getattr(out, "wdl_logits", None)
        if wdl is None and hasattr(out, "wdl_probs"):
            wdl = torch.log(torch.as_tensor(getattr(out, "wdl_probs")).clamp_min(1e-7))
        if wdl is None:
            # Synthesize calibrated WDL logits from continuous disc differential if omitted
            d_t = torch.as_tensor(disc, dtype=torch.float32)
            w_p = torch.sigmoid(d_t / 6.0)
            l_p = 1.0 - w_p
            d_p = torch.exp(-0.5 * (d_t / 3.0) ** 2) * 0.15
            probs = torch.stack([l_p, d_p, w_p], dim=-1)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            wdl = torch.log(probs.clamp_min(1e-7))
        return (
            torch.as_tensor(disc),
            None if v_std is None else torch.as_tensor(v_std),
            torch.as_tensor(wdl),
            torch.as_tensor(getattr(out, "policy_logits")),
        )

    if isinstance(out, (tuple, list)) and len(out) >= 3:
        v_std = torch.as_tensor(out[3]) if len(out) >= 4 and out[3] is not None else None
        return (
            torch.as_tensor(out[0]),
            v_std,
            torch.as_tensor(out[1]),
            torch.as_tensor(out[2]),
        )

    raise TypeError(f"Unsupported Othello model output type: {type(out)!r}")


class _CompatOthelloModelAdapter(nn.Module):
    """Wraps any `HopfV6` / duck-typed Othello model into `HopfOutput`-compatible dict for PUCT."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.model(x_spatial, x_global)
        disc, v_std, wdl, pol = _extract_model_tensors(out)
        res = {
            "disc_diff": disc.reshape(-1),
            "wdl_logits": wdl,
            "policy_logits": pol,
        }
        if v_std is not None:
            res["value_std"] = v_std.reshape(-1)
        return res


# ---------------------------------------------------------------------------
# 2. Configuration, Telemetry & Dynamic Time Allocator
# ---------------------------------------------------------------------------

@dataclass
class ChampionshipOthelloConfig:
    """Configuration for `ChampionshipOthelloPlayer` (Ex20+WDL27 + Dynamic Clock + LCB)."""

    # Base neural PUCT search
    num_simulations: int = 1024
    batch_leaves: int = 64
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    score_weight: float = 0.12
    virtual_loss: float = 1.0
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    # Two-stage Ex20+WDL27 endgame authority
    exact_root_empties: int = 20
    wdl_root_empties: int = 27
    exact_leaf_empties: int = 10
    exact_threads: int = 0  # <=0 => auto min(12, cpu_count)
    exact_mt_min_empties: int = 18
    wdl_time_cap_ms: float = 150.0
    wdl_accept_draw: bool = True

    # Uncertainty-weighted KataGo LCB root selection
    use_uncertainty_lcb: bool = True
    lcb_z: float = 1.25
    lcb_min_visit_frac: float = 0.20
    uncertainty_lcb_scale: float = 0.35
    high_uncertainty_std_ref: float = 6.0

    # Dynamic midgame wall-clock allocator (`base_time_ms <= 0` => fixed sim count)
    base_time_ms: float = 0.0
    min_time_mult: float = 0.5
    max_time_mult: float = 2.2
    time_bank_cap_mult: float = 1.5
    decided_winrate_thresh: float = 0.96

    # Opening book & runtime backend
    book_min_empties: int = 24
    use_cpp_tree: bool = True
    use_amp: bool = True
    use_cuda_graph: bool = True
    use_triton_opt: bool = True
    tt_log2_entries: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChampionshipSearchStats:
    """Detailed telemetry across all search tiers of `ChampionshipOthelloPlayer`."""

    positions_searched: int = 0
    forced_moves: int = 0
    book_hits: int = 0
    exact_root_hits: int = 0
    wdl_root_hits: int = 0
    wdl_fallbacks: int = 0
    neural_searches: int = 0
    total_elapsed_sec: float = 0.0
    time_bank_ms: float = 0.0
    allocated_budgets_ms: list[float] = field(default_factory=list)

    @property
    def avg_ms_per_move(self) -> float:
        if self.positions_searched <= 0:
            return 0.0
        return 1000.0 * self.total_elapsed_sec / float(self.positions_searched)

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions_searched": int(self.positions_searched),
            "forced_moves": int(self.forced_moves),
            "book_hits": int(self.book_hits),
            "exact_root_hits": int(self.exact_root_hits),
            "wdl_root_hits": int(self.wdl_root_hits),
            "wdl_fallbacks": int(self.wdl_fallbacks),
            "neural_searches": int(self.neural_searches),
            "total_elapsed_sec": round(float(self.total_elapsed_sec), 4),
            "avg_ms_per_move": round(float(self.avg_ms_per_move), 3),
            "time_bank_ms": round(float(self.time_bank_ms), 2),
        }


def compute_dynamic_move_budget_ms(
    *,
    base_time_ms: float,
    empties: int,
    legal_count: int,
    wdl_probs: tuple[float, float, float],
    value_std: float,
    policy_entropy: float,
    top2_prior_gap: float,
    time_bank_ms: float = 0.0,
    min_time_mult: float = 0.5,
    max_time_mult: float = 2.2,
    decided_winrate_thresh: float = 0.96,
    high_uncertainty_std_ref: float = 6.0,
) -> tuple[float, float, str]:
    """Compute uncertainty- and phase-adaptive per-move wall-clock budget in milliseconds.

    Returns `(budget_ms, multiplier, reason)` with multiplier strictly bounded inside
    `[min_time_mult, max_time_mult]` (except forced moves which return `0.0`).
    """
    if base_time_ms <= 0.0 or legal_count <= 1:
        return 0.0, 0.0, "forced_or_fixed"

    p_loss, _p_draw, p_win = wdl_probs
    decisiveness = abs(float(p_win) - float(p_loss))  # 0.0 = dead even, 1.0 = decided
    closeness = max(0.0, 1.0 - decisiveness)
    norm_std = max(0.0, min(2.0, float(value_std) / max(1e-3, float(high_uncertainty_std_ref))))
    ent = max(0.0, min(1.0, float(policy_entropy)))
    gap = max(0.0, min(1.0, float(top2_prior_gap)))

    # 1. Cut short immediately on decided lines with low uncertainty & clear top move
    if decisiveness >= decided_winrate_thresh and norm_std < 0.35:
        mult = float(min_time_mult)
        return base_time_ms * mult, mult, "decided_cut"

    # 2. Phase curve: lighter in early opening, peak in critical midgame / pre-endgame cliff
    if empties >= 50:
        phase_mult = 0.65
    elif empties >= 42:
        phase_mult = 0.90
    elif empties >= 22:
        phase_mult = 1.15
    else:
        phase_mult = 0.85

    # 3. Criticality multiplier driven by WDL closeness, HopfV6 value_std, and policy contention
    contention = 0.5 * ent + 0.5 * (1.0 - gap)
    raw_mult = phase_mult * (0.65 + 0.45 * closeness + 0.45 * norm_std + 0.35 * contention)

    # Cap by available banked time so zero/negative bank never overshoots base_time_ms
    min_allowed_ms = base_time_ms * float(min_time_mult)
    max_allowed_ms = base_time_ms * float(max_time_mult)
    if time_bank_ms <= 0.0:
        max_allowed_ms = min(max_allowed_ms, max(min_allowed_ms, base_time_ms + time_bank_ms))
    elif raw_mult > 1.0:
        banked_cap = base_time_ms + time_bank_ms
        max_allowed_ms = min(max_allowed_ms, max(min_allowed_ms, banked_cap))

    budget_ms = max(min_allowed_ms, min(max_allowed_ms, base_time_ms * raw_mult))
    eff_mult = budget_ms / base_time_ms

    reason = (
        "high_uncertainty_extend"
        if eff_mult >= 1.25
        else ("quiet_trim" if eff_mult <= 0.75 else "nominal")
    )
    return float(budget_ms), float(eff_mult), reason


def _call_wdl_solver_if_available(
    P: int,
    O: int,
    *,
    num_threads: int,
    time_cap_ms: float,
) -> Optional[tuple[int, int, int]]:
    """Invoke `bitboard.solve_wdl_best_move` (or `wdl_best_move`) if compiled & exported.

    Returns `(best_sq, wdl_score, nodes)` where `wdl_score in {-1, 0, +1}` (or `-2` on timeout),
    or `None` when the WDL C++ entry point is not present yet.
    """
    fn = getattr(bb, "solve_wdl_best_move", None) or getattr(bb, "wdl_best_move", None)
    if fn is None:
        return None

    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "num_threads" in params:
            kwargs["num_threads"] = int(num_threads)
        elif "threads" in params:
            kwargs["threads"] = int(num_threads)
        if "time_cap_ms" in params:
            kwargs["time_cap_ms"] = float(time_cap_ms)
        elif "timeout_ms" in params:
            kwargs["timeout_ms"] = float(time_cap_ms)
        res = fn(P, O, **kwargs)
    except TypeError:
        res = fn(P, O)

    if res is None:
        return None
    if isinstance(res, tuple):
        if len(res) >= 3:
            return int(res[0]), int(res[1]), int(res[2])
        if len(res) == 2:
            return int(res[0]), int(res[1]), 0
    return None


def _select_uncertainty_lcb_move(
    *,
    legal_moves: Sequence[int],
    visits_per_move: dict[int, int],
    edge_qs: dict[int, float],
    default_move: int,
    lcb_z: float,
    lcb_min_visit_frac: float,
    value_std: float,
    uncertainty_lcb_scale: float,
    high_uncertainty_std_ref: float,
) -> int:
    """KataGo-style uncertainty-weighted Lower Confidence Bound root action selection."""
    if not visits_per_move or not edge_qs:
        return int(default_move)

    legal_set = set(int(m) for m in legal_moves)
    candidates = [
        (int(act), int(n), float(edge_qs[act]))
        for act, n in visits_per_move.items()
        if int(act) in legal_set and int(n) > 0 and act in edge_qs
    ]
    if len(candidates) <= 1:
        return int(candidates[0][0]) if candidates else int(default_move)

    max_n = max(c[1] for c in candidates)
    min_n = max(1, int(math.ceil(float(lcb_min_visit_frac) * float(max_n))))
    filtered = [c for c in candidates if c[1] >= min_n]
    if not filtered:
        filtered = candidates

    norm_std = max(0.0, min(2.0, float(value_std) / max(1e-3, float(high_uncertainty_std_ref))))
    z_eff = float(lcb_z) * (1.0 + float(uncertainty_lcb_scale) * norm_std)

    best_act = int(default_move)
    best_lcb = -1e18
    best_n = -1
    for act, n, q in filtered:
        lcb = q - z_eff / math.sqrt(float(n))
        if lcb > best_lcb + 1e-12 or (abs(lcb - best_lcb) <= 1e-12 and n > best_n):
            best_lcb = lcb
            best_act = act
            best_n = n
    return best_act


# ---------------------------------------------------------------------------
# 3. `ChampionshipOthelloPlayer`
# ---------------------------------------------------------------------------

class ChampionshipOthelloPlayer:
    """World-#1 Track-2 Othello championship player (`OthelloPlayer` protocol).

    Integrates:
      - Optional `XOTOpeningBook` O(1) opening lookup
      - Exact full-score YBWC root solving (`empties <= exact_root_empties`)
      - Zero-window WDL root solving (`exact_root_empties < empties <= wdl_root_empties`)
      - Uncertainty-weighted KataGo LCB & dynamic midgame wall-clock allocation
      - C++20 `FastCppPUCTPlayer` (with seamless Python `BatchedPUCTPlayer` fallback)
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ChampionshipOthelloConfig] = None,
        name: str = "HopfV6-Championship",
        device: Optional[str | torch.device] = None,
        book: Optional[XOTOpeningBook] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or ChampionshipOthelloConfig()
        self.name = str(name)
        self.book = book
        self.stats = ChampionshipSearchStats()
        self._raw_model = model

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._raw_model.to(self.device).eval()
        self._flash_ctc_modules = _auto_enable_flash_ctc(
            self._raw_model, self.device, enabled=bool(self.cfg.use_triton_opt)
        )

        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Wrap duck-typed/HopfV6 models cleanly if not already HopfOutput-producing
        self._adapted_model: nn.Module = _CompatOthelloModelAdapter(self._raw_model).to(self.device).eval()
        self._backend: Any
        self._using_cpp_tree = bool(self.cfg.use_cpp_tree and has_cpp_tree())
        self._eff_exact_leaf_empties = min(int(self.cfg.exact_leaf_empties), 10)

        if self._using_cpp_tree:
            fcfg = FastHybridConfig(
                num_simulations=int(self.cfg.num_simulations),
                batch_leaves=int(self.cfg.batch_leaves),
                c_puct=float(self.cfg.c_puct),
                fpu_reduction=float(self.cfg.fpu_reduction),
                score_weight=float(self.cfg.score_weight),
                virtual_loss=float(self.cfg.virtual_loss),
                dirichlet_alpha=float(self.cfg.dirichlet_alpha),
                dirichlet_eps=float(self.cfg.dirichlet_eps),
                exact_root_empties=int(self.cfg.exact_root_empties),
                exact_leaf_empties=int(self._eff_exact_leaf_empties),
                exact_threads=int(self.cfg.exact_threads),
                exact_mt_min_empties=int(self.cfg.exact_mt_min_empties),
                use_amp=bool(self.cfg.use_amp),
                use_cuda_graph=bool(self.cfg.use_cuda_graph and self.device.type == "cuda"),
                use_triton_opt=bool(self.cfg.use_triton_opt),
                tt_log2_entries=int(self.cfg.tt_log2_entries),
                time_budget_ms=float(self.cfg.base_time_ms),
            )
            self._backend = FastCppPUCTPlayer(
                model=self._adapted_model,
                config=fcfg,
                name=f"{self.name}-Backend",
                device=self.device,
                seed=seed,
            )
        else:
            mcfg = MCTSConfig(
                num_simulations=int(self.cfg.num_simulations),
                batch_leaves=int(self.cfg.batch_leaves),
                c_puct=float(self.cfg.c_puct),
                fpu_reduction=float(self.cfg.fpu_reduction),
                score_weight=float(self.cfg.score_weight),
                virtual_loss=float(self.cfg.virtual_loss),
                dirichlet_alpha=float(self.cfg.dirichlet_alpha),
                dirichlet_eps=float(self.cfg.dirichlet_eps),
                exact_endgame_empties=int(self.cfg.exact_root_empties),
                use_amp=bool(self.cfg.use_amp),
            )
            self._backend = BatchedPUCTPlayer(
                model=self._adapted_model,
                config=mcfg,
                name=f"{self.name}-PyBackend",
                device=self.device,
                seed=seed,
            )

    def _eff_exact_threads(self) -> int:
        if int(self.cfg.exact_threads) <= 0:
            return min(12, max(1, os.cpu_count() or 1))
        return int(self.cfg.exact_threads)

    def reset_time_bank(self) -> None:
        self.stats.time_bank_ms = 0.0

    def probe_root(self, P: int, O: int, legal_moves: Sequence[int]) -> RootEvalProbe:
        """Run 1 fast forward pass on `(P, O)` to read `(value_mean, value_std, wdl, entropy)`."""
        sp_np, gl_np = extract_features_single(P, O)
        x_sp = torch.from_numpy(sp_np).unsqueeze(0).to(self.device)
        x_gl = torch.from_numpy(gl_np).unsqueeze(0).to(self.device)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            raw = self._raw_model(x_sp, x_gl)
            disc_t, std_t, wdl_t, pol_t = _extract_model_tensors(raw)

        disc_mean = float(disc_t.float().reshape(-1)[0].item())
        wdl_p = F.softmax(wdl_t.float().reshape(1, 3), dim=-1)[0].detach().cpu().numpy()
        p_loss, p_draw, p_win = float(wdl_p[0]), float(wdl_p[1]), float(wdl_p[2])

        if std_t is not None:
            value_std = float(abs(std_t.float().reshape(-1)[0].item()))
        else:
            # Fallback epistemic proxy from WDL entropy when model has no explicit std head (e.g., HopfV5)
            wdl_ent = -sum(p * math.log(max(p, 1e-8)) for p in (p_loss, p_draw, p_win))
            value_std = float(self.cfg.high_uncertainty_std_ref) * (wdl_ent / math.log(3.0))

        pol_logits = pol_t.float().reshape(-1).detach().cpu().numpy()
        if len(legal_moves) >= 2:
            leg_logits = np.array([pol_logits[sq] for sq in legal_moves], dtype=np.float64)
            leg_logits -= leg_logits.max()
            probs = np.exp(leg_logits)
            probs /= max(1e-12, float(probs.sum()))
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
            norm_ent = ent / math.log(float(len(legal_moves)))
            sorted_p = np.sort(probs)[::-1]
            top2_gap = float(sorted_p[0] - sorted_p[1])
        else:
            norm_ent = 0.0
            top2_gap = 1.0

        return RootEvalProbe(
            disc_mean=disc_mean,
            value_std=value_std,
            wdl_probs=(p_loss, p_draw, p_win),
            policy_entropy=float(norm_ent),
            top2_prior_gap=float(top2_gap),
        )

    def _extract_root_edge_qs(self) -> dict[int, float]:
        """Read per-action mean Q values from the active backend if available."""
        if self._using_cpp_tree and hasattr(self._backend, "_root_acts") and hasattr(self._backend, "_root_qs"):
            n_act = len(self._backend._root_acts)
            qs: dict[int, float] = {}
            for i in range(n_act):
                act = int(self._backend._root_acts[i])
                vis = int(self._backend._root_visits[i])
                if vis > 0:
                    qs[act] = float(self._backend._root_qs[i])
            return qs
        return {}

    def search(
        self,
        P: int,
        O: int,
        *,
        temperature: float = 0.0,
        add_noise: bool = False,
        time_budget_ms: Optional[float] = None,
    ) -> MCTSResult:
        """Run full Championship Othello move selection with Ex20+WDL27 & dynamic clock."""
        t0 = time.perf_counter()
        self.stats.positions_searched += 1

        empties = 64 - bb.popcount(P | O)
        lm = bb.legal_moves(P, O)
        ml = bb.legal_moves_list(P, O)

        # 0. Forced pass or forced single move
        if not ml:
            self.stats.forced_moves += 1
            pol65 = np.zeros((65,), dtype=np.float32)
            if bb.legal_moves(O, P) == 0:
                sc = float(bb.terminal_score(P, O))
            else:
                pol65[PASS_ACTION] = 1.0
                sc = 0.0
            self.stats.total_elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=-1,
                root_disc_est=sc,
                root_q=float(math.tanh(sc / 24.0)),
                visit_policy_65=pol65,
                visits_per_move={PASS_ACTION: 1} if pol65[PASS_ACTION] > 0.0 else {},
                stats=MCTSStats(positions_searched=self.stats.positions_searched),
                exact_solved=(bb.legal_moves(O, P) == 0),
            )

        if len(ml) == 1:
            self.stats.forced_moves += 1
            only_sq = int(ml[0])
            pol65 = np.zeros((65,), dtype=np.float32)
            pol65[only_sq] = 1.0
            self.stats.total_elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=only_sq,
                root_disc_est=0.0,
                root_q=0.0,
                visit_policy_65=pol65,
                visits_per_move={only_sq: 1},
                stats=MCTSStats(positions_searched=self.stats.positions_searched),
                exact_solved=False,
            )

        # 1. Optional O(1) D4-invariant XOT Opening Book lookup
        if self.book is not None and empties >= int(self.cfg.book_min_empties):
            entry = self.book.lookup(P, O)
            if entry is not None and 0 <= entry.best_move < 64 and ((lm >> entry.best_move) & 1):
                self.stats.book_hits += 1
                pol65 = np.zeros((65,), dtype=np.float32)
                pol65[entry.best_move] = 1.0
                self.stats.total_elapsed_sec += time.perf_counter() - t0
                return MCTSResult(
                    best_move=int(entry.best_move),
                    root_disc_est=float(entry.score),
                    root_q=float(math.tanh(float(entry.score) / 24.0)),
                    visit_policy_65=pol65,
                    visits_per_move={int(entry.best_move): 1},
                    stats=MCTSStats(positions_searched=self.stats.positions_searched),
                    exact_solved=(entry.depth >= 64),
                )

        eff_threads = self._eff_exact_threads()
        base_ms = float(self.cfg.base_time_ms if time_budget_ms is None else time_budget_ms)

        # 2. Stage-1 Exact Endgame Root Authority (`empties <= exact_root_empties`)
        if self.cfg.exact_root_empties > 0 and empties <= int(self.cfg.exact_root_empties):
            if eff_threads > 1 and empties >= int(self.cfg.exact_mt_min_empties):
                best_sq, exact_diff, _ = bb.exact_best_move_mt(P, O, num_threads=eff_threads)
            else:
                best_sq, exact_diff, _ = bb.exact_best_move(P, O)
            if 0 <= best_sq < 64 and ((lm >> best_sq) & 1):
                self.stats.exact_root_hits += 1
                pol65 = np.zeros((65,), dtype=np.float32)
                pol65[best_sq] = 1.0
                wdl_v = 1.0 if exact_diff > 0 else (-1.0 if exact_diff < 0 else 0.0)
                root_q = float(wdl_v + float(self.cfg.score_weight) * math.tanh(float(exact_diff) / 24.0))
                el_sec = time.perf_counter() - t0
                if base_ms > 0.0:
                    cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
                    self.stats.time_bank_ms = max(
                        -3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + (base_ms - el_sec * 1000.0))
                    )
                self.stats.total_elapsed_sec += el_sec
                return MCTSResult(
                    best_move=int(best_sq),
                    root_disc_est=float(exact_diff),
                    root_q=root_q,
                    visit_policy_65=pol65,
                    visits_per_move={int(best_sq): 1},
                    stats=MCTSStats(positions_searched=self.stats.positions_searched, exact_endgame_calls=1),
                    exact_solved=True,
                )

        # 3. Stage-2 Zero-Window WDL Endgame Authority (`exact_root < empties <= wdl_root_empties`)
        wdl_spent_ms = 0.0
        allow_wdl = not (base_ms > 0.0 and self.stats.time_bank_ms < -0.5 * base_ms)
        if (
            allow_wdl
            and self.cfg.wdl_root_empties > self.cfg.exact_root_empties
            and empties <= int(self.cfg.wdl_root_empties)
        ):
            eff_wdl_cap = float(self.cfg.wdl_time_cap_ms)
            if base_ms > 0.0:
                eff_wdl_cap = min(eff_wdl_cap, max(5.0, 0.45 * base_ms))
            t_wdl = time.perf_counter()
            wdl_res = _call_wdl_solver_if_available(
                P,
                O,
                num_threads=eff_threads,
                time_cap_ms=eff_wdl_cap,
            )
            wdl_spent_ms = (time.perf_counter() - t_wdl) * 1000.0
            if wdl_res is not None:
                wdl_sq, wdl_val, _ = wdl_res
                accepted = (wdl_val > 0) or (wdl_val == 0 and bool(self.cfg.wdl_accept_draw))
                if accepted and 0 <= wdl_sq < 64 and ((lm >> wdl_sq) & 1):
                    self.stats.wdl_root_hits += 1
                    pol65 = np.zeros((65,), dtype=np.float32)
                    pol65[wdl_sq] = 1.0
                    est_disc = 4.0 if wdl_val > 0 else 0.0
                    root_q = float(1.0 if wdl_val > 0 else 0.0)
                    el_sec = time.perf_counter() - t0
                    if base_ms > 0.0:
                        cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
                        self.stats.time_bank_ms = max(
                            -3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + (base_ms - el_sec * 1000.0))
                        )
                    self.stats.total_elapsed_sec += el_sec
                    return MCTSResult(
                        best_move=int(wdl_sq),
                        root_disc_est=est_disc,
                        root_q=root_q,
                        visit_policy_65=pol65,
                        visits_per_move={int(wdl_sq): 1},
                        stats=MCTSStats(positions_searched=self.stats.positions_searched, exact_endgame_calls=1),
                        exact_solved=True,
                    )
                self.stats.wdl_fallbacks += 1

        # 4. Uncertainty Probe + Dynamic Midgame Time Allocator
        need_probe = (base_ms > 0.0) or bool(self.cfg.use_uncertainty_lcb)
        probe: Optional[RootEvalProbe] = self.probe_root(P, O, ml) if need_probe else None

        alloc_ms = 0.0
        if base_ms > 0.0 and probe is not None:
            alloc_ms, _, _ = compute_dynamic_move_budget_ms(
                base_time_ms=base_ms,
                empties=empties,
                legal_count=len(ml),
                wdl_probs=probe.wdl_probs,
                value_std=probe.value_std,
                policy_entropy=probe.policy_entropy,
                top2_prior_gap=probe.top2_prior_gap,
                time_bank_ms=self.stats.time_bank_ms,
                min_time_mult=float(self.cfg.min_time_mult),
                max_time_mult=float(self.cfg.max_time_mult),
                decided_winrate_thresh=float(self.cfg.decided_winrate_thresh),
                high_uncertainty_std_ref=float(self.cfg.high_uncertainty_std_ref),
            )
            pre_spent_ms = (time.perf_counter() - t0) * 1000.0
            rem_ms = max(1.0, alloc_ms - pre_spent_ms)
            self.stats.allocated_budgets_ms.append(float(alloc_ms))
            if self._using_cpp_tree:
                self._backend.cfg.time_budget_ms = float(rem_ms)
        elif self._using_cpp_tree:
            self._backend.cfg.time_budget_ms = 0.0

        # 5. Neural PUCT-MCTS Search
        self.stats.neural_searches += 1
        res: MCTSResult = self._backend.search(P, O, temperature=temperature, add_noise=add_noise)

        # Update time bank with total move wall-clock time (including WDL/probe overhead!)
        el_sec = time.perf_counter() - t0
        if base_ms > 0.0:
            used_ms = el_sec * 1000.0
            cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
            self.stats.time_bank_ms = max(
                -3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + (base_ms - used_ms))
            )

        # 6. Uncertainty-Weighted KataGo LCB Root Rescoring (greedy tournament mode)
        best_move = int(res.best_move)
        if (
            self.cfg.use_uncertainty_lcb
            and temperature <= 1e-4
            and not res.exact_solved
            and probe is not None
        ):
            edge_qs = self._extract_root_edge_qs()
            if edge_qs:
                best_move = _select_uncertainty_lcb_move(
                    legal_moves=ml,
                    visits_per_move=res.visits_per_move,
                    edge_qs=edge_qs,
                    default_move=best_move,
                    lcb_z=float(self.cfg.lcb_z),
                    lcb_min_visit_frac=float(self.cfg.lcb_min_visit_frac),
                    value_std=probe.value_std,
                    uncertainty_lcb_scale=float(self.cfg.uncertainty_lcb_scale),
                    high_uncertainty_std_ref=float(self.cfg.high_uncertainty_std_ref),
                )

        self.stats.total_elapsed_sec += time.perf_counter() - t0
        if best_move != res.best_move:
            return MCTSResult(
                best_move=best_move,
                root_disc_est=res.root_disc_est,
                root_q=res.root_q,
                visit_policy_65=res.visit_policy_65,
                visits_per_move=res.visits_per_move,
                stats=res.stats,
                laminar_disc_est=res.laminar_disc_est,
                gate_z2=res.gate_z2,
                exact_solved=res.exact_solved,
            )
        return res

    def select_move(self, P: int, O: int) -> int:
        """OthelloPlayer protocol: return legal move in [0..63] or -1 on forced pass."""
        return self.search(P, O, temperature=0.0, add_noise=False).best_move

    def close(self) -> None:
        if hasattr(self._backend, "close"):
            try:
                self._backend.close()
            except Exception:
                pass

    def __enter__(self) -> "ChampionshipOthelloPlayer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 4. Multi-Control Official Tournament Gauntlet Harness
# ---------------------------------------------------------------------------

class TimedEdaxPlayer(EdaxPlayer):
    """Edax 4.6/4.7 adapter supporting true per-move wall-clock `-move-time` controls."""

    def __init__(
        self,
        move_time_sec: float = 1.0,
        edax_bin: Optional[str | Path] = None,
        threads: int = 4,
        level: int = 60,
        use_book: bool = False,
        name: Optional[str] = None,
    ) -> None:
        self.move_time_sec = float(move_time_sec)
        label = name or f"Edax-{self.move_time_sec:g}s(t={threads})"
        super().__init__(
            level=level,
            edax_bin=edax_bin,
            threads=threads,
            use_book=use_book,
            name=label,
        )

    def _build_cmd(self) -> list[str]:
        cmd = super()._build_cmd()
        # Edax accepts `-move-time <seconds>` for genuine per-move wall-clock play
        cmd.extend(["-move-time", f"{self.move_time_sec:.3f}"])
        return cmd


class TimedEgaroucidPlayer(EgaroucidPlayer):
    """Egaroucid 7.x adapter supporting explicit wall-clock `-time` or honest level control."""

    def __init__(
        self,
        move_time_sec: float = 1.0,
        egaroucid_bin: Optional[str | Path] = None,
        threads: int = 4,
        level: int = 60,
        use_book: bool = False,
        name: Optional[str] = None,
    ) -> None:
        self.move_time_sec = float(move_time_sec)
        label = name or f"Egaroucid-{self.move_time_sec:g}s(t={threads})"
        super().__init__(
            level=level,
            egaroucid_bin=egaroucid_bin,
            threads=threads,
            use_book=use_book,
            name=label,
        )

    def _build_cmd(self) -> list[str]:
        cmd = [
            str(self.egaroucid_bin),
            "-t",
            str(self.threads),
            "-time",
            f"{self.move_time_sec:.3f}",
            "-quiet",
        ]
        if not self.use_book:
            cmd.append("-nobook")
        if self.eval_file is not None and self.eval_file.is_file():
            cmd.extend(["-eval", str(self.eval_file)])
        return cmd


class _TimedOthelloWrapper:
    """Measures exact wall-clock seconds and move counts independently for one `OthelloPlayer`."""

    def __init__(self, player: OthelloPlayer) -> None:
        self.player = player
        self.name = player.name
        self.elapsed_sec: float = 0.0
        self.moves_played: int = 0

    @property
    def ms_per_move(self) -> float:
        if self.moves_played <= 0:
            return 0.0
        return 1000.0 * self.elapsed_sec / float(self.moves_played)

    def select_move(self, P: int, O: int) -> int:
        t0 = time.perf_counter()
        mv = self.player.select_move(P, O)
        self.elapsed_sec += time.perf_counter() - t0
        self.moves_played += 1
        return mv


def build_gauntlet_opponent(
    spec: str | OthelloPlayer,
    *,
    threads: int = 4,
    edax_bin: Optional[str | Path] = None,
    egaroucid_bin: Optional[str | Path] = None,
) -> tuple[Optional[OthelloPlayer], str, bool]:
    """Build an official Othello gauntlet opponent from a spec string or existing player.

    Supported specs:
      - `"edax:18"`, `"edax:21"`               -> fixed-level Edax (`control="fixed_level"`)
      - `"edax:1s"`, `"edax:5s"`, `"edax:15s"` -> real `-move-time` Edax (`control="wall_clock"`)
      - `"egaroucid:15"`, `"egaroucid:21"`     -> fixed-level Egaroucid (`control="fixed_level"`)
      - `"egaroucid:1s"`, `"egaroucid:5s"`     -> real `-time` Egaroucid (`control="wall_clock"`)
      - `"pvs:4"`                              -> C++20 PVS (`control="fixed_depth"`)

    Returns `(player_or_None, control_mode, owns_player)`.
    """
    if not isinstance(spec, str):
        return spec, "custom_player", False

    kind, _, val = spec.partition(":")
    kind = kind.strip().lower()
    val = val.strip().lower()

    if kind == "edax":
        resolved = find_edax_binary(edax_bin)
        if resolved is None:
            return None, "binary_missing", False
        if val.endswith("s"):
            sec = float(val[:-1])
            return TimedEdaxPlayer(move_time_sec=sec, edax_bin=resolved, threads=threads), "wall_clock", True
        lvl = int(val)
        return EdaxPlayer(level=lvl, edax_bin=resolved, threads=threads, name=f"Edax-L{lvl}(t={threads})"), "fixed_level", True

    if kind == "egaroucid":
        resolved = find_egaroucid_binary(egaroucid_bin)
        if resolved is None:
            return None, "binary_missing", False
        if val.endswith("s"):
            sec = float(val[:-1])
            return TimedEgaroucidPlayer(move_time_sec=sec, egaroucid_bin=resolved, threads=threads), "wall_clock", True
        lvl = int(val)
        return EgaroucidPlayer(level=lvl, egaroucid_bin=resolved, threads=threads, name=f"Egaroucid-L{lvl}(t={threads})"), "fixed_level", True

    if kind == "pvs":
        depth = int(val)
        return CppPVSPlayer(depth=depth, exact_empties=10, name=f"CppPVS-d{depth}"), "fixed_depth", True

    raise ValueError(f"Unsupported Othello gauntlet opponent spec: {spec!r}")


def _bootstrap_paired_elo_ci95(
    pair_scores: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired-opening non-parametric bootstrap 95% Elo CI (cancels opening bias cleanly)."""
    n_pairs = len(pair_scores)
    if n_pairs <= 1:
        return 0.0, 0.0
    arr = np.asarray(pair_scores, dtype=np.float64)
    eps = 0.5 / float(2 * n_pairs + 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
    means = arr[idx].mean(axis=1)
    elos = np.array([_score_to_elo(float(m), eps=eps) for m in means], dtype=np.float64)
    lo, hi = np.percentile(elos, [2.5, 97.5])
    return float(lo), float(hi)


def _play_timed_othello_game(
    player_first: _TimedOthelloWrapper,
    player_second: _TimedOthelloWrapper,
    start_P: int,
    start_O: int,
) -> int:
    P, O = start_P, start_O
    first_to_move = True
    while True:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            if bb.legal_moves(O, P) == 0:
                sc = bb.terminal_score(P, O)
                return sc if first_to_move else -sc
            P, O = O, P
            first_to_move = not first_to_move
            continue
        actor = player_first if first_to_move else player_second
        sq = actor.select_move(P, O)
        if sq < 0 or sq >= 64 or not ((lm >> sq) & 1):
            raise ValueError(f"Player {actor.name!r} returned illegal move {sq}")
        P, O = bb.apply_move(P, O, sq)
        first_to_move = not first_to_move


@dataclass
class ChampionshipGauntletEntry:
    """Single opponent match report with separate bot/opponent clocks and bootstrap 95% Elo CI."""

    opponent: str
    spec: str
    control_mode: str
    status: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    score_rate: float = 0.0
    avg_disc_diff: float = 0.0
    elo_diff: float = 0.0
    elo_ci95_analytical: tuple[float, float] = (0.0, 0.0)
    elo_ci95_bootstrap: tuple[float, float] = (0.0, 0.0)
    bot_elapsed_sec: float = 0.0
    bot_ms_per_move: float = 0.0
    opp_elapsed_sec: float = 0.0
    opp_ms_per_move: float = 0.0
    clock_ratio: float = 0.0
    pair_outcomes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "opponent": self.opponent,
            "spec": self.spec,
            "control_mode": self.control_mode,
            "status": self.status,
            "games": int(self.games),
            "wins": int(self.wins),
            "draws": int(self.draws),
            "losses": int(self.losses),
            "score_rate": round(float(self.score_rate), 4),
            "avg_disc_diff": round(float(self.avg_disc_diff), 3),
            "elo_diff": round(float(self.elo_diff), 2),
            "elo_ci95_analytical": [round(self.elo_ci95_analytical[0], 2), round(self.elo_ci95_analytical[1], 2)],
            "elo_ci95_bootstrap": [round(self.elo_ci95_bootstrap[0], 2), round(self.elo_ci95_bootstrap[1], 2)],
            "bot_elapsed_sec": round(float(self.bot_elapsed_sec), 3),
            "bot_ms_per_move": round(float(self.bot_ms_per_move), 3),
            "opp_elapsed_sec": round(float(self.opp_elapsed_sec), 3),
            "opp_ms_per_move": round(float(self.opp_ms_per_move), 3),
            "clock_ratio": round(float(self.clock_ratio), 4),
            "pair_outcomes": dict(self.pair_outcomes),
        }


def run_championship_gauntlet(
    bot: OthelloPlayer,
    opponents: Sequence[str | OthelloPlayer],
    *,
    openings: Optional[Sequence[XOTOpening]] = None,
    num_openings: int = 30,
    seed: int = 2026,
    opp_threads: int = 4,
    edax_bin: Optional[str | Path] = None,
    egaroucid_bin: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run a multi-control paired XOT championship gauntlet with separate move-clock logging."""
    if openings is None:
        op_list = generate_balanced_xot_openings(
            num_openings=num_openings,
            ply=8,
            seed=seed,
            eval_depth=2 if num_openings <= 4 else 4,
            max_abs_eval=3.0,
        )
        if len(op_list) < num_openings:
            op_list.extend(
                generate_balanced_xot_openings(
                    num_openings=num_openings - len(op_list),
                    ply=8,
                    seed=seed + 10_000,
                    eval_depth=0,
                )
            )
    else:
        op_list = list(openings)

    entries: list[ChampionshipGauntletEntry] = []

    for opp_spec in opponents:
        spec_str = opp_spec if isinstance(opp_spec, str) else opp_spec.name
        opp_player, control_mode, owns_opp = build_gauntlet_opponent(
            opp_spec,
            threads=opp_threads,
            edax_bin=edax_bin,
            egaroucid_bin=egaroucid_bin,
        )
        if opp_player is None:
            entries.append(
                ChampionshipGauntletEntry(
                    opponent=spec_str,
                    spec=spec_str,
                    control_mode=control_mode,
                    status="skipped_binary_not_found",
                )
            )
            continue

        bot_w = _TimedOthelloWrapper(bot)
        opp_w = _TimedOthelloWrapper(opp_player)
        wins = draws = losses = 0
        diffs: list[int] = []
        pair_scores: list[float] = []
        pair_outcomes = {"WW": 0, "WD": 0, "WL_DD": 0, "LD": 0, "LL": 0}

        try:
            for op in op_list:
                if hasattr(bot, "reset_time_bank"):
                    bot.reset_time_bank()  # type: ignore[attr-defined]
                d1 = _play_timed_othello_game(bot_w, opp_w, op.P, op.O)
                if hasattr(bot, "reset_time_bank"):
                    bot.reset_time_bank()  # type: ignore[attr-defined]
                d2 = -_play_timed_othello_game(opp_w, bot_w, op.P, op.O)

                for d in (d1, d2):
                    diffs.append(d)
                    if d > 0:
                        wins += 1
                    elif d < 0:
                        losses += 1
                    else:
                        draws += 1

                pts = (1.0 if d1 > 0 else (0.0 if d1 < 0 else 0.5)) + (
                    1.0 if d2 > 0 else (0.0 if d2 < 0 else 0.5)
                )
                pair_scores.append(0.5 * pts)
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
        finally:
            if owns_opp and hasattr(opp_player, "close"):
                try:
                    opp_player.close()  # type: ignore[attr-defined]
                except Exception:
                    pass

        total_g = wins + draws + losses
        score_r = (wins + 0.5 * draws) / float(max(1, total_g))
        avg_d = float(np.mean(diffs)) if diffs else 0.0
        elo, elo_lo, elo_hi = compute_elo_and_ci95(pair_scores, wins, draws, losses)
        boot_lo, boot_hi = _bootstrap_paired_elo_ci95(pair_scores, seed=seed)
        bot_ms = bot_w.ms_per_move
        opp_ms = opp_w.ms_per_move
        c_ratio = (bot_ms / opp_ms) if opp_ms > 1e-6 else 0.0

        entry = ChampionshipGauntletEntry(
            opponent=opp_player.name,
            spec=spec_str,
            control_mode=control_mode,
            status="completed",
            games=total_g,
            wins=wins,
            draws=draws,
            losses=losses,
            score_rate=score_r,
            avg_disc_diff=avg_d,
            elo_diff=elo,
            elo_ci95_analytical=(elo_lo, elo_hi),
            elo_ci95_bootstrap=(boot_lo, boot_hi),
            bot_elapsed_sec=bot_w.elapsed_sec,
            bot_ms_per_move=bot_ms,
            opp_elapsed_sec=opp_w.elapsed_sec,
            opp_ms_per_move=opp_ms,
            clock_ratio=c_ratio,
            pair_outcomes=pair_outcomes,
        )
        entries.append(entry)
        if verbose:
            print(
                f"[gauntlet] {bot.name} vs {entry.opponent} ({control_mode}): "
                f"{wins}-{draws}-{losses} ({score_r*100:.1f}%, Elo={elo:+.1f} "
                f"[{boot_lo:+.1f}, {boot_hi:+.1f}]) | "
                f"clock: {bot_ms:.1f} vs {opp_ms:.1f} ms/mv ({c_ratio:.2f}x)"
            )

    report: dict[str, Any] = {
        "bot": bot.name,
        "num_openings": len(op_list),
        "matches": [e.to_dict() for e in entries],
    }
    if hasattr(bot, "stats") and hasattr(bot.stats, "to_dict"):
        report["bot_stats"] = bot.stats.to_dict()  # type: ignore[attr-defined]

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
