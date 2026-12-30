"""Universal Boundary-Value Game specification and adapter protocol.

Unifies Milestone #1 (Othello 8x8), Milestone #2 (Go 9x9 -> 19x19), and general
abstract strategy games under a single mathematically exact schema:

    G = (Lambda, G_sym, H_hol, chi^bc, H_*(Lambda), T_defect, Phi_phase, R)

Every primitive maps directly to exact discrete combinatorics, lattice symmetry
groups, algebraic topology, and associative parallel-transport schedules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Protocol, Sequence, TypeVar, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    ArrayF32 = NDArray[np.float32]
    ArrayBool = NDArray[np.bool_]
else:
    ArrayF32 = Any
    ArrayBool = Any

StateT = TypeVar("StateT")


# ---------------------------------------------------------------------------
# Symmetry, Lattice Topology, Dirichlet BC, and Homology Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymmetryGroupSpec:
    """Exact board and local-lattice symmetry specification.

    Explicitly separates the global color-preserving board automorphism group
    (``order``) from the local bulk lattice point group (``local_point_group``)
    and any color-swapping symmetries (e.g., Hex diagonal reflections).
    """

    name: str
    order: int
    local_point_group: str
    local_point_order: int
    has_rotations: bool
    has_reflections: bool
    reflection_flips_chirality: bool
    inverse_table: tuple[int, ...]
    color_swap_symmetries: int = 0

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError(f"Symmetry group order must be >= 1, got {self.order}.")
        if self.local_point_order < 1:
            raise ValueError(
                f"Local point group order must be >= 1, got {self.local_point_order}."
            )
        if self.color_swap_symmetries < 0:
            raise ValueError(
                f"color_swap_symmetries must be >= 0, got {self.color_swap_symmetries}."
            )
        if len(self.inverse_table) != self.order:
            raise ValueError(
                f"inverse_table length ({len(self.inverse_table)}) must equal order ({self.order})."
            )
        if self.inverse_table[0] != 0:
            raise ValueError("Group identity element 0 must satisfy inv(0) == 0.")
        for g, g_inv in enumerate(self.inverse_table):
            if not (0 <= g_inv < self.order):
                raise ValueError(f"Invalid group inverse index {g_inv} for element {g}.")
            if self.inverse_table[g_inv] != g:
                raise ValueError(
                    f"Group inverse table is not an involution at g={g}: inv(inv({g})) != {g}."
                )

    @property
    def full_board_plus_color_order(self) -> int:
        """Total symmetry count including optional color-swapping automorphisms."""
        return self.order + self.color_swap_symmetries


@dataclass(frozen=True)
class LatticeTopology:
    """Discrete 2D cell-complex topology, ray/jump transport orbits, and plaquettes."""

    name: str
    board_shape: tuple[int, int]
    connectivity: int
    dual_connectivity: int
    ray_families: tuple[tuple[tuple[int, int], ...], ...]
    plaquette_shape: tuple[int, int] = (2, 2)
    has_cyclic_perimeter: bool = True
    jump_families: tuple[tuple[tuple[int, int], ...], ...] = ()

    def __post_init__(self) -> None:
        h, w = self.board_shape
        ph, pw = self.plaquette_shape
        if h < 2 or w < 2:
            raise ValueError(f"board_shape must be >= (2, 2), got {self.board_shape}.")
        if ph < 1 or pw < 1 or ph > h or pw > w:
            raise ValueError(
                f"Invalid plaquette_shape {self.plaquette_shape} for board {self.board_shape}."
            )
        if self.connectivity not in (4, 6, 8):
            raise ValueError(f"connectivity must be in (4, 6, 8), got {self.connectivity}.")
        if self.dual_connectivity not in (4, 6, 8):
            raise ValueError(
                f"dual_connectivity must be in (4, 6, 8), got {self.dual_connectivity}."
            )
        for fam in self.ray_families:
            if not fam:
                raise ValueError("Ray family cannot be empty.")
            for dr, dc in fam:
                if dr == 0 and dc == 0:
                    raise ValueError("Ray direction cannot be (0, 0).")
        for fam in self.jump_families:
            if not fam:
                raise ValueError("Jump family cannot be empty.")
            for dr, dc in fam:
                if dr == 0 and dc == 0:
                    raise ValueError("Jump offset cannot be (0, 0).")

    @property
    def height(self) -> int:
        return self.board_shape[0]

    @property
    def width(self) -> int:
        return self.board_shape[1]

    @property
    def num_vertices(self) -> int:
        return self.height * self.width

    @property
    def plaquette_grid_shape(self) -> tuple[int, int]:
        ph, pw = self.plaquette_shape
        return (self.height - ph + 1, self.width - pw + 1)

    @property
    def num_plaquettes(self) -> int:
        gh, gw = self.plaquette_grid_shape
        return gh * gw

    @property
    def perimeter_length(self) -> int:
        if not self.has_cyclic_perimeter:
            return 0
        return 2 * (self.height + self.width) - 4

    @property
    def max_ray_length(self) -> int:
        return max(self.height, self.width)

    @property
    def kogge_stone_steps(self) -> int:
        """Exact associative parallel prefix scan depth ceil(log2(max_ray_length))."""
        return math.ceil(math.log2(self.max_ray_length))

    @property
    def num_rays(self) -> int:
        return sum(len(fam) for fam in self.ray_families)

    @property
    def num_jumps(self) -> int:
        return sum(len(fam) for fam in self.jump_families)


@dataclass(frozen=True)
class DirichletBCSpec:
    """Exact Dirichlet boundary condition (chi^bc) specification."""

    name: str
    channel_names: tuple[str, ...]
    exact_monotone: bool = True
    supports_stiffness_mask: bool = True
    default_max_stiffness: float = 0.85

    def __post_init__(self) -> None:
        if not (0.0 <= self.default_max_stiffness <= 1.0):
            raise ValueError(
                f"default_max_stiffness must lie in [0, 1], got {self.default_max_stiffness}."
            )


@dataclass(frozen=True)
class HomologySpec:
    """Discrete algebraic topology (H_0 / H_1 Betti invariants) specification."""

    compute_betti0: bool
    compute_betti1: bool
    betti0_target: str
    betti1_target: str
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class BoundaryValueGameSpec:
    """Complete universal Boundary-Value Game specification.

    Couples lattice topology, symmetry group, Dirichlet boundary conditions,
    exact homology invariants, feature schemas, phase-tree routing, temporal
    defects, and terminal verifier structure.
    """

    name: str
    family: str
    description: str
    symmetry: SymmetryGroupSpec
    topology: LatticeTopology
    dirichlet_bc: DirichletBCSpec
    homology: HomologySpec
    spatial_channels: int
    spatial_channel_names: tuple[str, ...]
    global_features: int
    global_feature_names: tuple[str, ...]
    pooling_zones: tuple[str, ...]
    action_space_size: int
    score_range: tuple[float, float]
    num_phase_leaves: int
    phase_scale: float
    verifier_regime: str
    has_pass_action: bool = True
    has_ownership_head: bool = False
    default_komi: float = 0.0
    phase_scalar_index: int = 0
    temporal_defects: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.spatial_channel_names) != self.spatial_channels:
            raise ValueError(
                f"{self.name}: spatial_channel_names length ({len(self.spatial_channel_names)}) "
                f"!= spatial_channels ({self.spatial_channels})."
            )
        if len(set(self.spatial_channel_names)) != self.spatial_channels:
            raise ValueError(f"{self.name}: duplicate spatial_channel_names detected.")
        if len(self.global_feature_names) != self.global_features:
            raise ValueError(
                f"{self.name}: global_feature_names length ({len(self.global_feature_names)}) "
                f"!= global_features ({self.global_features})."
            )
        if len(set(self.global_feature_names)) != self.global_features:
            raise ValueError(f"{self.name}: duplicate global_feature_names detected.")

        sp_set = set(self.spatial_channel_names)
        for ch in self.dirichlet_bc.channel_names:
            if ch not in sp_set:
                raise ValueError(
                    f"{self.name}: Dirichlet BC channel '{ch}' missing from spatial_channel_names."
                )
        for ch in self.homology.channel_names:
            if ch not in sp_set:
                raise ValueError(
                    f"{self.name}: Homology channel '{ch}' missing from spatial_channel_names."
                )

        expected_actions = self.topology.num_vertices + (1 if self.has_pass_action else 0)
        if self.action_space_size != expected_actions:
            raise ValueError(
                f"{self.name}: action_space_size ({self.action_space_size}) != "
                f"num_vertices + pass ({expected_actions})."
            )
        lo, hi = self.score_range
        if lo >= hi:
            raise ValueError(f"{self.name}: invalid score_range {self.score_range}.")
        if self.num_phase_leaves < 1:
            raise ValueError(f"{self.name}: num_phase_leaves must be >= 1.")
        if self.phase_scale <= 0.0:
            raise ValueError(f"{self.name}: phase_scale must be > 0.")
        if not (0 <= self.phase_scalar_index < self.global_features):
            raise ValueError(
                f"{self.name}: phase_scalar_index {self.phase_scalar_index} out of range "
                f"[0, {self.global_features})."
            )

    def spatial_channel_index(self, name: str) -> int:
        """Return exact integer index of a named spatial channel."""
        return self.spatial_channel_names.index(name)

    def global_feature_index(self, name: str) -> int:
        """Return exact integer index of a named global scalar feature."""
        return self.global_feature_names.index(name)

    def dirichlet_channel_indices(self) -> tuple[int, ...]:
        """Return spatial channel indices corresponding to chi^bc Dirichlet boundaries."""
        return tuple(self.spatial_channel_index(ch) for ch in self.dirichlet_bc.channel_names)

    def homology_channel_indices(self) -> tuple[int, ...]:
        """Return spatial channel indices corresponding to exact Betti homology channels."""
        return tuple(self.spatial_channel_index(ch) for ch in self.homology.channel_names)


# ---------------------------------------------------------------------------
# Universal Game Engine Adapter Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class BoundaryValueAdapter(Protocol, Generic[StateT]):
    """Game-agnostic protocol bridging a game core to Hopf-Rotor / Keldysh-GBDT / F_BV.

    Implementations (e.g., C++20 Othello bitboard core, Go 9x9/19x19 engine)
    provide canonical side-to-move states, exact Dirichlet boundary masks,
    exact topological homology features, symmetry transforms, and terminal verifiers.
    """

    @property
    def spec(self) -> BoundaryValueGameSpec:
        """Return the immutable BoundaryValueGameSpec for this game."""
        ...

    def initial_state(self) -> StateT:
        """Return the canonical initial position (side-to-move relative)."""
        ...

    def legal_action_mask(self, state: StateT) -> ArrayBool:
        """Return boolean legal-move mask of shape ``(action_space_size,)``."""
        ...

    def apply_action(self, state: StateT, action: int) -> StateT:
        """Advance state by ``action`` and return next canonical side-to-move state."""
        ...

    def is_terminal(self, state: StateT) -> bool:
        """Return True iff the game has terminated."""
        ...

    def terminal_reward(self, state: StateT) -> float:
        """Return exact terminal verifier score R(y) from side-to-move perspective."""
        ...

    def compute_dirichlet_bc(self, state: StateT) -> ArrayF32:
        """Compute exact Dirichlet boundary masks chi^bc of shape ``(K_bc, H, W)``."""
        ...

    def compute_homology(self, state: StateT) -> dict[str, ArrayF32 | float]:
        """Compute exact discrete homology invariants (beta_0, beta_1, component/eye maps)."""
        ...

    def extract_features(self, states: Sequence[StateT]) -> tuple[ArrayF32, ArrayF32]:
        """Extract batched ``(spatial [B, C, H, W], global [B, G])`` float32 arrays."""
        ...

    def apply_symmetry_spatial(self, spatial: ArrayF32, sym: int) -> ArrayF32:
        """Apply exact group element ``sym in [0..order-1]`` to ``(..., H, W)`` array."""
        ...

    def apply_symmetry_policy(self, policy: ArrayF32, sym: int) -> ArrayF32:
        """Apply exact group element ``sym in [0..order-1]`` to ``(..., action_space_size)``."""
        ...


# ---------------------------------------------------------------------------
# Canonical Shared Symmetry & Direction Orbits
# ---------------------------------------------------------------------------

D4_SYMMETRY = SymmetryGroupSpec(
    name="D4",
    order=8,
    local_point_group="D4",
    local_point_order=8,
    has_rotations=True,
    has_reflections=True,
    reflection_flips_chirality=True,
    # 0=id, 1=cw90, 2=180, 3=ccw90, 4=flipH, 5=anti-diag, 6=flipV, 7=transpose
    inverse_table=(0, 3, 2, 1, 4, 5, 6, 7),
    color_swap_symmetries=0,
)

_CARDINAL_RAYS: tuple[tuple[int, int], ...] = ((0, 1), (0, -1), (1, 0), (-1, 0))
_DIAGONAL_RAYS: tuple[tuple[int, int], ...] = ((1, 1), (-1, -1), (1, -1), (-1, 1))
_GO_KEIMA_JUMPS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (-1, 2),
    (-2, 1),
    (1, -2),
    (2, -1),
    (-1, -2),
    (-2, -1),
)
_GO_IKKEN_TOBI_JUMPS: tuple[tuple[int, int], ...] = ((0, 2), (0, -2), (2, 0), (-2, 0))


# ---------------------------------------------------------------------------
# Concrete Registered Game Specifications
# ---------------------------------------------------------------------------

OTHELLO_8X8_SPEC = BoundaryValueGameSpec(
    name="othello_8x8",
    family="othello",
    description=(
        "8x8 Othello with D4 gauge symmetry, 8-ray 3-step Kogge-Stone bracketing holonomy, "
        "28-square chiral perimeter ring, exact 4-axis stable-disc Dirichlet BC, and "
        "exact 4-connected empty-region Betti-0 parity."
    ),
    symmetry=D4_SYMMETRY,
    topology=LatticeTopology(
        name="square_8x8",
        board_shape=(8, 8),
        connectivity=8,
        dual_connectivity=4,
        ray_families=(_CARDINAL_RAYS, _DIAGONAL_RAYS),
        plaquette_shape=(2, 2),
        has_cyclic_perimeter=True,
        jump_families=(),
    ),
    dirichlet_bc=DirichletBCSpec(
        name="exact_4axis_stable_discs",
        channel_names=("stable_player_bc", "stable_opponent_bc"),
        exact_monotone=True,
        supports_stiffness_mask=True,
        default_max_stiffness=0.85,
    ),
    homology=HomologySpec(
        compute_betti0=True,
        compute_betti1=False,
        betti0_target="empty_4conn_component_parity",
        betti1_target="none",
        channel_names=("betti0_odd_hole", "betti0_hole_size_inv"),
    ),
    spatial_channels=15,
    spatial_channel_names=(
        "player_disc",
        "opponent_disc",
        "empty",
        "legal_player",
        "legal_opponent",
        "stable_player_bc",
        "stable_opponent_bc",
        "frontier_player",
        "frontier_opponent",
        "betti0_odd_hole",
        "betti0_hole_size_inv",
        "geom_corner",
        "geom_c_square",
        "geom_x_square",
        "geom_edge",
    ),
    global_features=6,
    global_feature_names=(
        "empties_norm",
        "global_parity",
        "beta0_odd_norm",
        "mobility_diff_norm",
        "stable_diff_norm",
        "disc_diff_norm",
    ),
    pooling_zones=("global", "corner", "c_square", "x_square", "edge", "bulk"),
    action_space_size=65,
    has_pass_action=True,
    score_range=(-64.0, 64.0),
    has_ownership_head=False,
    default_komi=0.0,
    num_phase_leaves=15,
    phase_scalar_index=0,
    phase_scale=60.0,
    temporal_defects=(),
    verifier_regime="exact_retrograde_le24_empties_disc_diff",
)


_GO_SPATIAL_CHANNEL_NAMES: tuple[str, ...] = (
    "player_stone",
    "opponent_stone",
    "empty",
    "legal_player",
    "legal_opponent",
    "benson_alive_player_bc",
    "benson_alive_opponent_bc",
    "benson_territory_player_bc",
    "benson_territory_opponent_bc",
    "betti0_atari",
    "betti0_pre_atari",
    "betti0_liberties_inv",
    "betti1_eye_player",
    "betti1_eye_opponent",
    "ko_forbidden_defect",
    "last_move_1",
    "last_move_2",
    "geom_line1_edge",
    "geom_line2",
    "geom_line3_4",
)

_GO_GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "stone_density_norm",
    "komi_stm_norm",
    "pass_count_norm",
    "ko_active",
    "beta0_chains_diff_norm",
    "beta1_eyes_diff_norm",
    "benson_alive_diff_norm",
    "stone_diff_norm",
)

_GO_DIRICHLET_BC = DirichletBCSpec(
    name="benson_unconditional_life_and_territory",
    channel_names=(
        "benson_alive_player_bc",
        "benson_alive_opponent_bc",
        "benson_territory_player_bc",
        "benson_territory_opponent_bc",
    ),
    exact_monotone=True,
    supports_stiffness_mask=True,
    default_max_stiffness=0.90,
)

_GO_HOMOLOGY = HomologySpec(
    compute_betti0=True,
    compute_betti1=True,
    betti0_target="stone_4conn_chains_and_liberties",
    betti1_target="enclosed_eye_cycles_and_vital_regions",
    channel_names=(
        "betti0_atari",
        "betti0_pre_atari",
        "betti0_liberties_inv",
        "betti1_eye_player",
        "betti1_eye_opponent",
    ),
)

_GO_POOLING_ZONES: tuple[str, ...] = (
    "global",
    "corner",
    "line1_edge",
    "line2",
    "line3_4",
    "center_bulk",
)

_GO_TEMPORAL_DEFECTS: tuple[str, ...] = (
    "ko_forbidden_point",
    "superko_cycle",
    "seki_frustration",
)


def _make_go_spec(
    board_size: int,
    *,
    default_komi: float,
    num_phase_leaves: int,
) -> BoundaryValueGameSpec:
    n_sq = board_size * board_size
    max_score = float(n_sq + 15)  # accommodates arbitrary komi up to +/-15
    return BoundaryValueGameSpec(
        name=f"go_{board_size}x{board_size}",
        family="go",
        description=(
            f"{board_size}x{board_size} Go with D4 gauge symmetry, 8-ray "
            f"{math.ceil(math.log2(board_size))}-step Kogge-Stone ladder holonomy, "
            "keima/ikken-tobi jump stencils, exact Benson unconditional-life Dirichlet BC, "
            "Betti-0 chain-liberty & Betti-1 two-eye homology, and ko/seki boundary defects."
        ),
        symmetry=D4_SYMMETRY,
        topology=LatticeTopology(
            name=f"square_{board_size}x{board_size}",
            board_shape=(board_size, board_size),
            connectivity=4,
            dual_connectivity=4,
            ray_families=(_CARDINAL_RAYS, _DIAGONAL_RAYS),
            plaquette_shape=(2, 2),
            has_cyclic_perimeter=True,
            jump_families=(_GO_KEIMA_JUMPS, _GO_IKKEN_TOBI_JUMPS),
        ),
        dirichlet_bc=_GO_DIRICHLET_BC,
        homology=_GO_HOMOLOGY,
        spatial_channels=len(_GO_SPATIAL_CHANNEL_NAMES),
        spatial_channel_names=_GO_SPATIAL_CHANNEL_NAMES,
        global_features=len(_GO_GLOBAL_FEATURE_NAMES),
        global_feature_names=_GO_GLOBAL_FEATURE_NAMES,
        pooling_zones=_GO_POOLING_ZONES,
        action_space_size=n_sq + 1,
        has_pass_action=True,
        score_range=(-max_score, max_score),
        has_ownership_head=True,
        default_komi=default_komi,
        num_phase_leaves=num_phase_leaves,
        phase_scalar_index=0,
        phase_scale=float(n_sq),
        temporal_defects=_GO_TEMPORAL_DEFECTS,
        verifier_regime="tromp_taylor_chinese_area_scoring_with_ownership",
    )


GO_9X9_SPEC = _make_go_spec(9, default_komi=7.0, num_phase_leaves=12)
GO_19X19_SPEC = _make_go_spec(19, default_komi=7.5, num_phase_leaves=16)


# ---------------------------------------------------------------------------
# Game Specification Registry
# ---------------------------------------------------------------------------

_GAME_REGISTRY: dict[str, BoundaryValueGameSpec] = {
    OTHELLO_8X8_SPEC.name: OTHELLO_8X8_SPEC,
    GO_9X9_SPEC.name: GO_9X9_SPEC,
    GO_19X19_SPEC.name: GO_19X19_SPEC,
}

_GAME_ALIASES: dict[str, str] = {
    "othello": "othello_8x8",
    "reversi": "othello_8x8",
    "go9": "go_9x9",
    "go_9": "go_9x9",
    "go19": "go_19x19",
    "go_19": "go_19x19",
}


def register_game_spec(spec: BoundaryValueGameSpec, *, overwrite: bool = False) -> None:
    """Register a custom BoundaryValueGameSpec (e.g., Hex, Chess, Shogi, Amazons)."""
    key = spec.name.strip().lower()
    if not key:
        raise ValueError("Game specification name cannot be empty.")
    if key in _GAME_REGISTRY and not overwrite:
        raise ValueError(
            f"Game spec '{key}' is already registered; pass overwrite=True to replace it."
        )
    _GAME_REGISTRY[key] = spec


def get_game_spec(name: str) -> BoundaryValueGameSpec:
    """Look up a registered BoundaryValueGameSpec by canonical name or alias."""
    raw = name.strip().lower()
    key = _GAME_ALIASES.get(raw, raw)
    if key not in _GAME_REGISTRY:
        available = ", ".join(sorted(_GAME_REGISTRY))
        raise KeyError(f"Unknown game spec '{name}'. Registered specs: [{available}].")
    return _GAME_REGISTRY[key]


def list_game_specs() -> tuple[str, ...]:
    """Return sorted canonical names of all registered BoundaryValueGameSpec instances."""
    return tuple(sorted(_GAME_REGISTRY))
