"""Domain-Agnostic SVoI-F_BV Meta-Reasoning Search Controller (Games & Formal Mathematics).

Runs the EXACT SAME Symplectic Value-of-Information Free-Energy (`SVoI-F_BV`) meta-search
algorithm over:
  - 8x8 Othello (`Ex20+WDL27` oracle + SVoI-F_BV MCTS)
  - 9x9 / 19x19 Go (Benson/Tromp-Taylor oracle + SVoI-F_BV MCTS)
  - Formal Mathematical Theorem Proving (`EquationalProofEnv` + exact BFS oracle + SVoI-F_BV MCTS)

Key SVoI-F_BV Meta-Reasoning Principles:
  1. System-1 vs. System-2 Compute Allocation:
     - Easy / low-uncertainty states halt early in latent space (`T = 1`) and stop tree search
       early when analytical Gaussian `root_top2_voi < voi_stop_thresh`.
     - High-uncertainty / high-entropy / high-surprise states escalate BOTH recurrent latent depth
       (`T -> T_max`) AND tree expansion budget (`adaptive_sims = base_sims * multiplier`).
  2. F_BV Variational Free-Energy Minimax Backups + Analytical Gaussian VoI Selection:
     - Replaces flat MCTS visit averaging with log-partition free-energy backups (`beta = 3.5`),
       rapidly surfacing sharp tactical refutations and short proof paths without dilution.
     - Adds closed-form Gaussian Value-of-Information `voi_weight * VoI(a)` focusing simulations
       on narrow-gap high-uncertainty decision forks.
  3. Canonical `state_hash()` Transposition Eval Cache:
     - Caches neural leaf evaluations keyed by `(env.domain, env.state_hash())` so transposed
       board states and equivalent algebraic proof subgoals reuse neural outputs in O(1).
  4. Exact Verifier Authority & Online In-Context Adaptation (`MetaEpisodeState`):
     - Defers immediately to exact symbolic/endgame oracles (`env.can_exact_verify()`) and tracks
       realized surprise `|v_search - v_prior|` across episode steps with zero weight-space drift.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from othello_hopf.core.universal_env import (
    MetaEpisodeState,
    MetaReasoningTrace,
    UniversalBoundaryValueEnv,
)
from othello_hopf.models.universal_meta_core import UniversalMultiDomainMetaNet
from othello_hopf.search.svoi_meta_search import (
    compute_root_top2_voi,
    fbv_free_energy_backup,
    gaussian_voi,
)


@dataclass
class UniversalMetaSearchConfig:
    base_sims: int = 48
    min_sims: int = 12
    max_sims: int = 192
    c_puct: float = 1.5
    uncertainty_lcb_beta: float = 0.25   # Risk-averse LCB penalty using predicted value_std
    min_latent_steps: int = 1
    max_latent_steps: int = 4
    halt_threshold: float = 0.85
    use_exact_verifier: bool = True
    single_player_max: bool = False      # True for Math theorem proving (max backup), False for 2-player zero-sum (negamax)

    # SVoI-F_BV Meta-Reasoning & Transposition Cache Controls
    use_svoi_fbv: bool = True
    f_bv_beta: float = 3.5
    voi_weight: float = 0.45
    voi_stop_thresh: float = 0.008
    min_sims_before_stop: int = 8
    use_transposition_cache: bool = True
    tt_max_entries: int = 100_000


class _MCTSNode:
    __slots__ = (
        "prior",
        "visits",
        "value_sum",
        "value_sq_sum",
        "std_sum",
        "prior_std",
        "fbv_value",
        "children",
    )

    def __init__(self, prior: float, prior_std: float = 0.35) -> None:
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.value_sq_sum = 0.0
        self.std_sum = 0.0
        self.prior_std = float(max(0.02, prior_std))
        self.fbv_value = 0.0
        self.children: dict[int, "_MCTSNode"] = {}

    @property
    def q_value(self) -> float:
        return self.value_sum / float(self.visits) if self.visits > 0 else 0.0

    @property
    def mean_std(self) -> float:
        return self.std_sum / float(self.visits) if self.visits > 0 else self.prior_std

    @property
    def posterior_std(self) -> float:
        if self.visits <= 1:
            return self.mean_std
        mean = self.q_value
        emp_var = max(0.0, (self.value_sq_sum / float(self.visits)) - mean * mean)
        ps = self.mean_std
        return math.sqrt((ps * ps + emp_var) / float(self.visits + 1))


class UniversalMetaSearch:
    """Unified SVoI-F_BV Value-of-Computation Meta-Search Controller over any `UniversalBoundaryValueEnv`."""

    def __init__(
        self,
        model: UniversalMultiDomainMetaNet,
        cfg: UniversalMetaSearchConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.cfg = cfg or UniversalMetaSearchConfig()
        self.device = torch.device(device)
        # Canonical (domain, state_hash) transposition eval cache
        self._tt_cache: OrderedDict[
            tuple[str, int], tuple[float, float, dict[int, float], float, int, list[float]]
        ] = OrderedDict()
        self.tt_lookups: int = 0
        self.tt_hits: int = 0

    def clear_cache(self) -> None:
        """Clear transposition cache and reset hit/lookup counters."""
        self._tt_cache.clear()
        self.tt_lookups = 0
        self.tt_hits = 0

    @property
    def tt_hit_rate(self) -> float:
        return float(self.tt_hits) / float(max(1, self.tt_lookups))

    @torch.no_grad()
    def _eval_state(
        self,
        env: UniversalBoundaryValueEnv,
        meta_state: MetaEpisodeState,
        max_steps: int,
        use_cache: bool = True,
    ) -> tuple[float, float, dict[int, float], float, int, list[float]]:
        cache_key: tuple[str, int] | None = None
        if use_cache and self.cfg.use_transposition_cache:
            self.tt_lookups += 1
            cache_key = (env.domain, int(env.state_hash()))
            cached = self._tt_cache.get(cache_key)
            if cached is not None:
                self.tt_hits += 1
                self._tt_cache.move_to_end(cache_key)
                return cached

        u_in = env.encode_universal(meta_state)
        u_in.node_features = u_in.node_features.to(self.device)
        u_in.rel_geom = u_in.rel_geom.to(self.device)
        u_in.dirichlet_mask = u_in.dirichlet_mask.to(self.device)
        u_in.dirichlet_sign = u_in.dirichlet_sign.to(self.device)
        u_in.global_features = u_in.global_features.to(self.device)
        u_in.meta_context = u_in.meta_context.to(self.device)
        if u_in.node_mask is not None:
            u_in.node_mask = u_in.node_mask.to(self.device)

        self.model.eval()
        out = self.model.forward_universal(
            u_in,
            max_steps=max_steps,
            min_steps=self.cfg.min_latent_steps,
            halt_threshold=self.cfg.halt_threshold,
        )

        # Map domain value into canonical [-1, +1] search utility
        if out.domain == "math_eq":
            v = float(out.value_mean[0].item())
            v_std = float(out.value_std[0].item())
        else:
            wdl_p = F.softmax(out.wdl_logits[0].float(), dim=-1)
            v = float((wdl_p[2] - wdl_p[0]).item())
            v_std = float(min(1.0, out.value_std[0].item() / 16.0))

        legal = env.legal_actions()
        if not legal:
            res = (v, v_std, {}, 0.0, out.latent_steps_used, [float(p[0].item()) for p in out.halting_probs])
        else:
            logits = out.policy_logits[0].float()
            legal_t = torch.tensor(legal, dtype=torch.long, device=logits.device)
            probs = F.softmax(logits.index_select(0, legal_t), dim=-1)
            priors = {a: float(probs[i].item()) for i, a in enumerate(legal)}
            ent = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum().item())
            max_ent = math.log(max(2, len(legal)))
            norm_ent = min(1.0, ent / max_ent)
            res = (v, v_std, priors, norm_ent, out.latent_steps_used, [float(p[0].item()) for p in out.halting_probs])

        if cache_key is not None:
            self._tt_cache[cache_key] = res
            if len(self._tt_cache) > int(self.cfg.tt_max_entries):
                self._tt_cache.popitem(last=False)
        return res

    def _select_child(
        self,
        node: _MCTSNode,
        *,
        is_single_player: bool,
        eff_voi_weight: float,
    ) -> tuple[int, _MCTSNode]:
        sqrt_n = math.sqrt(max(1, node.visits))
        items = list(node.children.items())
        use_svoi = bool(self.cfg.use_svoi_fbv)

        q_list: list[float] = []
        s_list: list[float] = []
        for _, ch in items:
            raw_v = ch.fbv_value if (use_svoi and ch.visits > 0) else ch.q_value
            q_p = raw_v if is_single_player else (-raw_v)
            q_list.append(q_p)
            s_list.append(ch.posterior_std)

        top1_i = 0
        top2_i = -1
        for i in range(1, len(q_list)):
            if q_list[i] > q_list[top1_i]:
                top2_i = top1_i
                top1_i = i
            elif top2_i == -1 or q_list[i] > q_list[top2_i]:
                top2_i = i

        best_score = -1e9
        best_act = -1
        best_child: _MCTSNode | None = None
        for i, (act, ch) in enumerate(items):
            q_p = q_list[i]
            u = self.cfg.c_puct * ch.prior * sqrt_n / float(1 + ch.visits)
            voi_bonus = 0.0
            if use_svoi and eff_voi_weight > 0.0 and len(items) > 1:
                rival_i = top2_i if i == top1_i else top1_i
                if rival_i >= 0:
                    gap = abs(q_p - q_list[rival_i])
                    tau = math.sqrt(s_list[i] * s_list[i] + s_list[rival_i] * s_list[rival_i] + 1e-12)
                    voi_bonus = eff_voi_weight * gaussian_voi(gap, tau)
            sc = q_p + u + voi_bonus
            if sc > best_score:
                best_score = sc
                best_act = act
                best_child = ch

        assert best_child is not None
        return best_act, best_child

    def select_action(
        self,
        env: UniversalBoundaryValueEnv,
        meta_state: MetaEpisodeState | None = None,
    ) -> MetaReasoningTrace:
        if meta_state is None:
            meta_state = MetaEpisodeState(domain_id=1.0 if env.domain == "math_eq" else 0.0)

        tt_hits_before = self.tt_hits
        tt_lookups_before = self.tt_lookups

        # 1. Exact Verifier Authority (Ex20+WDL27 / exact symbolic prover)
        if self.cfg.use_exact_verifier and env.can_exact_verify():
            verified = env.exact_verify_action_and_value()
            if verified is not None and verified[0] >= 0:
                act, val = verified
                return MetaReasoningTrace(
                    domain=env.domain,
                    selected_action=int(act),
                    latent_steps_used=0,
                    tree_sims_used=0,
                    value_mean=float(val),
                    value_std=0.0,
                    policy_entropy=0.0,
                    exact_verified=True,
                    meta_difficulty=meta_state.difficulty_est,
                    extra={"use_svoi_fbv": bool(self.cfg.use_svoi_fbv), "tt_hits": 0, "tt_lookups": 0},
                )

        legal = env.legal_actions()
        if len(legal) == 1:
            return MetaReasoningTrace(
                domain=env.domain,
                selected_action=int(legal[0]),
                latent_steps_used=0,
                tree_sims_used=0,
                value_mean=0.0,
                value_std=0.0,
                policy_entropy=0.0,
                exact_verified=False,
                meta_difficulty=meta_state.difficulty_est,
                extra={"use_svoi_fbv": bool(self.cfg.use_svoi_fbv), "tt_hits": 0, "tt_lookups": 0},
            )

        # 2. Root Meta-Evaluation: adapt latent depth T & tree simulation budget via Value-of-Computation!
        root_v, root_std, root_priors, root_ent, root_steps, halt_probs = self._eval_state(
            env, meta_state, max_steps=self.cfg.max_latent_steps, use_cache=True
        )
        complexity = 0.40 * root_std + 0.35 * root_ent + 0.25 * meta_state.difficulty_est
        sim_mult = 0.55 + 1.80 * complexity
        n_sims_target = int(round(self.cfg.base_sims * sim_mult))
        n_sims_target = max(self.cfg.min_sims, min(self.cfg.max_sims, n_sims_target))

        root = _MCTSNode(prior=1.0, prior_std=root_std)
        for a, p in root_priors.items():
            root.children[a] = _MCTSNode(prior=p, prior_std=root_std)

        is_single_player = self.cfg.single_player_max or (env.domain == "math_eq")
        use_svoi = bool(self.cfg.use_svoi_fbv)
        eff_voi_weight = float(self.cfg.voi_weight) * (1.0 + 0.35 * float(meta_state.surprise_ema))
        min_stop_sims = min(n_sims_target, max(4, int(self.cfg.min_sims_before_stop)))

        sims_executed = 0
        voi_early_stopped = False
        last_top2_voi = 0.0

        # 3. SVoI-F_BV (or Classical PUCT) Tree Search with Canonical `state_hash()` TT Cache
        for sim_i in range(n_sims_target):
            if use_svoi and sim_i >= min_stop_sims and len(root.children) >= 2:
                ch_m = [
                    (ch.fbv_value if is_single_player else -ch.fbv_value)
                    for ch in root.children.values()
                    if ch.visits > 0
                ]
                ch_s = [ch.posterior_std for ch in root.children.values() if ch.visits > 0]
                ch_n = [ch.visits for ch in root.children.values() if ch.visits > 0]
                if len(ch_n) >= 2:
                    last_top2_voi = compute_root_top2_voi(ch_m, ch_s, ch_n)
                    sn = sorted(ch_n, reverse=True)
                    if last_top2_voi < float(self.cfg.voi_stop_thresh) and sn[0] >= 2 * sn[1]:
                        voi_early_stopped = True
                        break

            sim_env = env.clone()
            node = root
            path: list[_MCTSNode] = [root]

            while node.children and not sim_env.is_terminal():
                best_act, best_child = self._select_child(
                    node, is_single_player=is_single_player, eff_voi_weight=eff_voi_weight
                )
                sim_env.step(best_act)
                node = best_child
                path.append(node)

            if sim_env.is_terminal():
                leaf_v = float(sim_env.exact_outcome())
                leaf_std = 0.0
            else:
                leaf_v, leaf_std, leaf_priors, _, _, _ = self._eval_state(
                    sim_env, meta_state, max_steps=1, use_cache=True
                )
                for a, p in leaf_priors.items():
                    node.children[a] = _MCTSNode(prior=p, prior_std=leaf_std)

            # Backup linear mean, Welford variance, AND F_BV Free-Energy Minimax!
            v_cur = leaf_v
            for nd in reversed(path):
                nd.visits += 1
                nd.value_sum += v_cur
                nd.value_sq_sum += v_cur * v_cur
                nd.std_sum += leaf_std
                if use_svoi and nd.children:
                    ch_qs = [
                        (ch.fbv_value if is_single_player else -ch.fbv_value)
                        for ch in nd.children.values()
                        if ch.visits > 0
                    ]
                    ch_ns = [ch.visits for ch in nd.children.values() if ch.visits > 0]
                    nd.fbv_value = (
                        fbv_free_energy_backup(ch_qs, ch_ns, beta=float(self.cfg.f_bv_beta))
                        if ch_qs
                        else nd.q_value
                    )
                else:
                    nd.fbv_value = nd.q_value
                if not is_single_player:
                    v_cur = -v_cur
            sims_executed += 1

        # 4. Uncertainty-Aware LCB + F_BV Root Move Selection
        best_act = legal[0]
        best_lcb = -1e9
        for act, ch in root.children.items():
            if ch.visits == 0:
                continue
            raw_v = ch.fbv_value if use_svoi else ch.q_value
            q = raw_v if is_single_player else (-raw_v)
            lcb = q - self.cfg.uncertainty_lcb_beta * ch.mean_std / math.sqrt(float(ch.visits)) + 0.02 * math.log1p(ch.visits)
            if lcb > best_lcb:
                best_lcb = lcb
                best_act = act

        chosen_ch = root.children[best_act]
        chosen_raw = chosen_ch.fbv_value if use_svoi else chosen_ch.q_value
        search_v = chosen_raw if is_single_player else (-chosen_raw)
        realized_surprise = abs(search_v - root_v)
        u_root = env.encode_universal(meta_state)
        bc_frac = float(u_root.dirichlet_mask.mean().item())
        meta_state.update(
            surprise=realized_surprise,
            policy_entropy=root_ent,
            value_std=root_std,
            boundary_frac=bc_frac,
        )

        step_tt_hits = self.tt_hits - tt_hits_before
        step_tt_lookups = self.tt_lookups - tt_lookups_before

        return MetaReasoningTrace(
            domain=env.domain,
            selected_action=int(best_act),
            latent_steps_used=root_steps,
            tree_sims_used=sims_executed,
            value_mean=float(search_v),
            value_std=float(root_std),
            policy_entropy=float(root_ent),
            halting_probs=halt_probs,
            exact_verified=False,
            meta_difficulty=meta_state.difficulty_est,
            extra={
                "use_svoi_fbv": use_svoi,
                "root_prior_v": root_v,
                "fbv_root_value": float(root.fbv_value),
                "realized_surprise": realized_surprise,
                "voi_early_stopped": voi_early_stopped,
                "root_top2_voi": float(last_top2_voi),
                "tt_hits": int(step_tt_hits),
                "tt_lookups": int(step_tt_lookups),
                "tt_hit_rate": float(step_tt_hits) / float(max(1, step_tt_lookups)),
            },
        )
