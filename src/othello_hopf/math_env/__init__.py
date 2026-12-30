"""Exact-verifier mathematical reasoning environments for cross-domain meta-transfer."""

from .equational_proof import (
    A,
    B,
    C,
    MATH_ACTION_SPACE,
    MATH_GLOBAL_DIM,
    MATH_NODE_FEAT_DIM,
    ONE,
    TACTICS,
    ZERO,
    EquationalProofEnv,
    Expr,
    add,
    generate_random_theorem,
    mul,
    neg,
)

__all__ = [
    "A",
    "B",
    "C",
    "MATH_ACTION_SPACE",
    "MATH_GLOBAL_DIM",
    "MATH_NODE_FEAT_DIM",
    "ONE",
    "TACTICS",
    "ZERO",
    "EquationalProofEnv",
    "Expr",
    "add",
    "generate_random_theorem",
    "mul",
    "neg",
]
