"""Universal Boundary-Value Game abstractions for multi-game gauge-topological AI."""

from .game_spec import (
    D4_SYMMETRY,
    GO_9X9_SPEC,
    GO_19X19_SPEC,
    OTHELLO_8X8_SPEC,
    BoundaryValueAdapter,
    BoundaryValueGameSpec,
    DirichletBCSpec,
    HomologySpec,
    LatticeTopology,
    SymmetryGroupSpec,
    get_game_spec,
    list_game_specs,
    register_game_spec,
)

from .universal_env import (
    META_CONTEXT_DIM,
    UNIVERSAL_REL_DIM,
    MetaEpisodeState,
    MetaReasoningTrace,
    UniversalBoundaryValueEnv,
    UniversalGraphInput,
)


def __getattr__(name: str):
    if name == "OthelloUniversalEnv":
        from .othello_universal_adapter import OthelloUniversalEnv

        return OthelloUniversalEnv
    if name == "GoUniversalEnv":
        from .go_universal_adapter import GoUniversalEnv

        return GoUniversalEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "D4_SYMMETRY",
    "GO_9X9_SPEC",
    "GO_19X19_SPEC",
    "META_CONTEXT_DIM",
    "OTHELLO_8X8_SPEC",
    "UNIVERSAL_REL_DIM",
    "BoundaryValueAdapter",
    "BoundaryValueGameSpec",
    "DirichletBCSpec",
    "GoUniversalEnv",
    "HomologySpec",
    "LatticeTopology",
    "MetaEpisodeState",
    "MetaReasoningTrace",
    "OthelloUniversalEnv",
    "SymmetryGroupSpec",
    "UniversalBoundaryValueEnv",
    "UniversalGraphInput",
    "get_game_spec",
    "list_game_specs",
    "register_game_spec",
]
