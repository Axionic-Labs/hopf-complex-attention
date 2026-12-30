"""Universal Boundary-Value Episode & Meta-Reasoning Environment Interface.

Unifies 8x8 Othello, 9x9/19x19 Go, and Formal Mathematical Proof Search under a single
domain-agnostic representation:
    Episode E = { (Z_tokens, G_rel, chi_bc, x_global, meta_context), R_exact }

Any domain implementing `UniversalBoundaryValueEnv` can plug directly into:
  1. `HopfV6MetaReasoningCore` (shared complex-phase reasoning trunk + adaptive T-step loop)
  2. `UniversalMetaSearch` (Value-of-Computation controller allocating latent depth T vs. tree sims)
  3. Multi-domain cross-transfer training (Othello <-> Go <-> Symbolic/Formal Mathematics)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import torch


@dataclass
class UniversalGraphInput:
    """Domain-agnostic tokenized graph/lattice representation consumed by the shared reasoning core.

    Attributes:
        node_features: [B, N, F_in] float32 per-node/square attributes.
        rel_geom: [B, K_rel, N, N] or [K_rel, N, N] float32 pairwise relational tensor.
            - On 2D lattices (Othello 8x8, Go 9x9/19x19): exact D4-invariant geometry (K_rel=10).
            - On Math Proof DAGs: exact S_N-permutation-equivariant structural relations
              (shortest distance, parent/child, sibling, shared-variable, equality/implication,
              subgoal/axiom links, padded/projected to K_rel=10).
        dirichlet_mask: [B, N] float32 in [0, 1] marking provably immutable boundary anchors:
            - Othello: exact 4-axis stable discs chi^bc.
            - Go: Benson unconditional life / immortal chains.
            - Math: verified axioms, proved lemmas, and locked ground-truth equalities.
        dirichlet_sign: [B, N] float32 in [-1, +1] polarity of boundary anchor (+1 own/goal, -1 opp/contradiction).
        global_features: [B, G_in] float32 domain-invariant global scalars.
        meta_context: [B, M_ctx] float32 episode-level meta-reasoning memory:
            [domain_id_norm, normalized_step, recent_surprise_ema, recent_entropy_ema,
             recent_uncertainty_ema, budget_remaining, verified_boundary_frac, difficulty_est].
        node_mask: Optional [B, N] bool mask for variable-size Math DAGs (True = valid node).
        domain: Domain tag ("othello" | "go9" | "go19" | "math_eq").
    """

    node_features: torch.Tensor
    rel_geom: torch.Tensor
    dirichlet_mask: torch.Tensor
    dirichlet_sign: torch.Tensor
    global_features: torch.Tensor
    meta_context: torch.Tensor
    node_mask: torch.Tensor | None = None
    domain: str = "generic"


@dataclass
class MetaEpisodeState:
    """Running online meta-reasoning telemetry tracked across steps of an episode.

    Enables zero-shot in-context adaptation (modulating phase coherence, spatial/graph
    screening, and latent thinking depth T) without fragile gradient steps on weights.
    """

    domain_id: float = 0.0
    step_idx: int = 0
    max_steps: int = 64
    surprise_ema: float = 0.0
    entropy_ema: float = 0.5
    uncertainty_ema: float = 0.5
    budget_remaining: float = 1.0
    boundary_frac: float = 0.0
    difficulty_est: float = 0.5
    ema_alpha: float = 0.30

    def update(
        self,
        *,
        surprise: float,
        policy_entropy: float,
        value_std: float,
        boundary_frac: float,
        budget_remaining: float | None = None,
    ) -> None:
        a = self.ema_alpha
        self.step_idx += 1
        self.surprise_ema = (1.0 - a) * self.surprise_ema + a * float(min(1.0, max(0.0, surprise)))
        self.entropy_ema = (1.0 - a) * self.entropy_ema + a * float(min(1.0, max(0.0, policy_entropy)))
        self.uncertainty_ema = (1.0 - a) * self.uncertainty_ema + a * float(min(1.0, max(0.0, value_std)))
        self.boundary_frac = float(min(1.0, max(0.0, boundary_frac)))
        if budget_remaining is not None:
            self.budget_remaining = float(min(1.0, max(0.0, budget_remaining)))
        self.difficulty_est = float(
            min(1.0, max(0.0, 0.45 * self.surprise_ema + 0.30 * self.uncertainty_ema + 0.25 * self.entropy_ema))
        )

    def to_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.tensor(
            [
                self.domain_id,
                min(1.0, float(self.step_idx) / float(max(1, self.max_steps))),
                self.surprise_ema,
                self.entropy_ema,
                self.uncertainty_ema,
                self.budget_remaining,
                self.boundary_frac,
                self.difficulty_est,
            ],
            dtype=torch.float32,
            device=device,
        )


META_CONTEXT_DIM = 8
UNIVERSAL_REL_DIM = 10


class UniversalBoundaryValueEnv(Protocol):
    """Protocol implemented by Othello, Go 9x9/19x19, and Mathematical Proof environments."""

    domain: str
    action_space_size: int

    def clone(self) -> "UniversalBoundaryValueEnv": ...

    def legal_actions(self) -> list[int]: ...

    def step(self, action: int) -> None: ...

    def is_terminal(self) -> bool: ...

    def exact_outcome(self) -> float:
        """Exact verifier outcome in [-1, +1] for current player (games) or {0, +1} (math proof)."""
        ...

    def can_exact_verify(self) -> bool:
        """Whether an exact oracle (Ex20+WDL27, Benson, symbolic prover) can resolve this state."""
        ...

    def exact_verify_action_and_value(self) -> tuple[int, float] | None: ...

    def encode_universal(self, meta_state: MetaEpisodeState | None = None) -> UniversalGraphInput: ...

    def state_hash(self) -> int: ...


@dataclass
class MetaReasoningTrace:
    """Diagnostic record of meta-reasoning compute allocation on a single decision."""

    domain: str
    selected_action: int
    latent_steps_used: int
    tree_sims_used: int
    value_mean: float
    value_std: float
    policy_entropy: float
    halting_probs: list[float] = field(default_factory=list)
    exact_verified: bool = False
    meta_difficulty: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
