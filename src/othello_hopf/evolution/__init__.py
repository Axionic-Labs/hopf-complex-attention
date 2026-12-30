"""Rule-Based Evolutionary Architecture & Hyper-Efficiency Search Engine.

Combines:
- Symbolic Physics & Hardware Grammar Production Rules (R1 MAC Cap, R2 TensorCore HMMA Alignment,
  R3 Exact D4 Symmetry & Gauge Hygiene, R4 Diagnostic Rule-Guided Mutation),
- Multi-Objective NSGA-II Non-Dominated Pareto Sorting & Crowding Distance,
- 2D MAP-Elites Quality-Diversity Archive (Throughput Tier x MAC Efficiency),
- Fast BF16 Proxy Evaluator with Fingerprint Deduplication Cache,
- CMA-like Evolutionary Search-Parameter Optimizer (`SearchGenome`, `evolve_search_params`).
"""

from .arch_evo import (
    ArchGenome,
    ArchiveEntry,
    DiagnosticMutator,
    EvolutionaryArchSearch,
    EvolutionConfig,
    MAPElitesArchive,
    RuleBasedValidator,
    SearchEvolutionReport,
    SearchGenome,
    ValidationResult,
    build_seed_population,
    compute_efficiency_score,
    crowding_distance,
    estimate_genome_macs,
    evaluate_genome_proxy,
    evolve_search_params,
    fast_non_dominated_sort,
    nsga2_select,
    verify_d4_equivariance,
)

__all__ = [
    "ArchGenome",
    "ArchiveEntry",
    "ValidationResult",
    "RuleBasedValidator",
    "DiagnosticMutator",
    "MAPElitesArchive",
    "EvolutionConfig",
    "EvolutionaryArchSearch",
    "SearchGenome",
    "SearchEvolutionReport",
    "estimate_genome_macs",
    "compute_efficiency_score",
    "fast_non_dominated_sort",
    "crowding_distance",
    "nsga2_select",
    "build_seed_population",
    "verify_d4_equivariance",
    "evaluate_genome_proxy",
    "evolve_search_params",
]
