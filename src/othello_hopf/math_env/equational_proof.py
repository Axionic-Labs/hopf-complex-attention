"""Exact-Verifier Mathematical Equational Reasoning & Proof-DAG Environment.

Bridges the Boundary-Value Complex-Phase Reasoning Core directly from strategy games
(Othello, Go) to formal mathematical reasoning via a clean, exact-verifier equational
theorem-proving environment:

  Problem: Given a current algebraic/group-theoretic expression DAG `expr` and a target
  expression `goal` (e.g., prove `((a + b) * 1) + (0 + (-a)) = b` or multi-step ring /
  group / distributive / involution identities), apply sound equational rewrite tactics
  to transform `expr` into `goal` within `max_steps`.

  Boundary-Value Correspondence (exact structural parallel to Othello & Go):
    - Tokens N: AST nodes of both the current proof state and the target goal DAG.
    - Pairwise Relations G_rel [10, N, N]: Strictly S_N permutation-equivariant graph
      relations (normalized shortest-path distance, parent->child, child->parent, sibling,
      same-operator, same-variable/binding, current-to-goal structural match, subtree
      containment, root-anchor, involution-inverse pair).
    - Dirichlet Boundary Conditions chi^bc [N]: Proven immutable ground-truth anchors
      (target goal nodes + subtrees already structurally proven identical to target subtrees!).
    - Exact Verifier R(y): Deterministic canonical AST equality (`expr == goal`) + exact
      BFS shortest-proof oracle for supervised/RL meta-training!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import random
from typing import Any

import torch

from othello_hopf.core.universal_env import (
    META_CONTEXT_DIM,
    UNIVERSAL_REL_DIM,
    MetaEpisodeState,
    UniversalGraphInput,
)

# Symbolic vocabulary for exact algebraic/group equational reasoning
OP_VOCAB = ("VAR_A", "VAR_B", "VAR_C", "CONST_0", "CONST_1", "ADD", "MUL", "NEG", "GOAL_ROOT")
OP_TO_ID = {op: i for i, op in enumerate(OP_VOCAB)}
MATH_NODE_FEAT_DIM = len(OP_VOCAB) + 5  # one-hot op (9) + [is_goal_side, depth_norm, is_leaf, is_matched_bc, is_root]
MATH_GLOBAL_DIM = 6

# Fixed, sound equational rewrite tactics (applied at the top-matching or indexed redex)
# Action = tactic_id * MAX_REDEX_SLOTS + slot_idx, keeping a compact, finite tactical action space.
TACTICS = (
    "ADD_ZERO_R",     # x + 0 -> x
    "ADD_ZERO_L",     # 0 + x -> x
    "MUL_ONE_R",      # x * 1 -> x
    "MUL_ONE_L",      # 1 * x -> x
    "MUL_ZERO_R",     # x * 0 -> 0
    "MUL_ZERO_L",     # 0 * x -> 0
    "DOUBLE_NEG",     # -(-x) -> x
    "NEG_ZERO",       # -0 -> 0
    "ADD_INV_R",      # x + (-x) -> 0
    "ADD_INV_L",      # (-x) + x -> 0
    "ADD_COMM",       # x + y -> y + x
    "MUL_COMM",       # x * y -> y * x
    "ADD_ASSOC_R",    # (x + y) + z -> x + (y + z)
    "ADD_ASSOC_L",    # x + (y + z) -> (x + y) + z
    "DIST_L",         # x * (y + z) -> (x * y) + (x * z)
    "FACTOR_L",       # (x * y) + (x * z) -> x * (y + z)
)
NUM_TACTICS = len(TACTICS)
MAX_SUBTREE_SLOTS = 4  # Apply tactic at up to 4 canonical preorder positions (root + 3 deepest/leftmost redexes)
MATH_ACTION_SPACE = NUM_TACTICS * MAX_SUBTREE_SLOTS


@dataclass(frozen=True)
class Expr:
    """Immutable algebraic AST node (hashable for exact verification & BFS proof oracles)."""

    op: str
    args: tuple["Expr", ...] = ()

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def pretty(self) -> str:
        if not self.args:
            return self.op.replace("VAR_", "").replace("CONST_", "")
        if self.op == "NEG":
            return f"(-{self.args[0].pretty()})"
        sym = "+" if self.op == "ADD" else "*"
        return f"({self.args[0].pretty()} {sym} {self.args[1].pretty()})"


# Canonical atomic expressions
A = Expr("VAR_A")
B = Expr("VAR_B")
C = Expr("VAR_C")
ZERO = Expr("CONST_0")
ONE = Expr("CONST_1")


def add(x: Expr, y: Expr) -> Expr:
    return Expr("ADD", (x, y))


def mul(x: Expr, y: Expr) -> Expr:
    return Expr("MUL", (x, y))


def neg(x: Expr) -> Expr:
    return Expr("NEG", (x,))


def _rewrite_root(e: Expr, tactic: str) -> Expr | None:
    """Apply a single sound equational axiom at the root of `e`, or return None if inapplicable."""
    if tactic == "ADD_ZERO_R" and e.op == "ADD" and e.args[1] == ZERO:
        return e.args[0]
    if tactic == "ADD_ZERO_L" and e.op == "ADD" and e.args[0] == ZERO:
        return e.args[1]
    if tactic == "MUL_ONE_R" and e.op == "MUL" and e.args[1] == ONE:
        return e.args[0]
    if tactic == "MUL_ONE_L" and e.op == "MUL" and e.args[0] == ONE:
        return e.args[1]
    if tactic == "MUL_ZERO_R" and e.op == "MUL" and e.args[1] == ZERO:
        return ZERO
    if tactic == "MUL_ZERO_L" and e.op == "MUL" and e.args[0] == ZERO:
        return ZERO
    if tactic == "DOUBLE_NEG" and e.op == "NEG" and e.args[0].op == "NEG":
        return e.args[0].args[0]
    if tactic == "NEG_ZERO" and e.op == "NEG" and e.args[0] == ZERO:
        return ZERO
    if tactic == "ADD_INV_R" and e.op == "ADD" and e.args[1].op == "NEG" and e.args[1].args[0] == e.args[0]:
        return ZERO
    if tactic == "ADD_INV_L" and e.op == "ADD" and e.args[0].op == "NEG" and e.args[0].args[0] == e.args[1]:
        return ZERO
    if tactic == "ADD_COMM" and e.op == "ADD" and e.args[0] != e.args[1]:
        return add(e.args[1], e.args[0])
    if tactic == "MUL_COMM" and e.op == "MUL" and e.args[0] != e.args[1]:
        return mul(e.args[1], e.args[0])
    if tactic == "ADD_ASSOC_R" and e.op == "ADD" and e.args[0].op == "ADD":
        x, y = e.args[0].args
        z = e.args[1]
        return add(x, add(y, z))
    if tactic == "ADD_ASSOC_L" and e.op == "ADD" and e.args[1].op == "ADD":
        x = e.args[0]
        y, z = e.args[1].args
        return add(add(x, y), z)
    if tactic == "DIST_L" and e.op == "MUL" and e.args[1].op == "ADD":
        x = e.args[0]
        y, z = e.args[1].args
        return add(mul(x, y), mul(x, z))
    if (
        tactic == "FACTOR_L"
        and e.op == "ADD"
        and e.args[0].op == "MUL"
        and e.args[1].op == "MUL"
        and e.args[0].args[0] == e.args[1].args[0]
    ):
        x = e.args[0].args[0]
        y = e.args[0].args[1]
        z = e.args[1].args[1]
        return mul(x, add(y, z))
    return None


def _collect_redex_paths(e: Expr, tactic: str) -> list[tuple[int, ...]]:
    """Find all preorder paths in AST `e` where `tactic` is applicable."""
    paths: list[tuple[int, ...]] = []

    def dfs(node: Expr, path: tuple[int, ...]) -> None:
        if _rewrite_root(node, tactic) is not None:
            paths.append(path)
        for idx, child in enumerate(node.args):
            dfs(child, path + (idx,))

    dfs(e, ())
    return paths


def _apply_at_path(e: Expr, path: tuple[int, ...], tactic: str) -> Expr:
    if not path:
        out = _rewrite_root(e, tactic)
        if out is None:
            raise ValueError(f"Tactic {tactic} not applicable at root of {e.pretty()}")
        return out
    idx = path[0]
    new_child = _apply_at_path(e.args[idx], path[1:], tactic)
    new_args = list(e.args)
    new_args[idx] = new_child
    return Expr(e.op, tuple(new_args))


def generate_random_theorem(rng: random.Random, min_steps: int = 2, max_steps: int = 5) -> tuple[Expr, Expr, int]:
    """Generate a guaranteed-provable algebraic identity by reverse-expanding from a clean target."""
    atoms = [A, B, C]
    # Pick a clean goal expression
    kind = rng.randint(0, 3)
    if kind == 0:
        goal = rng.choice(atoms)
    elif kind == 1:
        x, y = rng.sample(atoms, 2)
        goal = add(x, y)
    elif kind == 2:
        x, y = rng.sample(atoms, 2)
        goal = mul(x, y)
    else:
        x, y, z = rng.sample(atoms, 3)
        goal = mul(x, add(y, z))

    cur = goal
    n_expand = rng.randint(min_steps, max_steps)

    def expand_once(node: Expr) -> Expr:
        # Recursively choose whether to expand at root or a child
        if node.args and rng.random() < 0.55:
            ci = rng.randrange(len(node.args))
            new_args = list(node.args)
            new_args[ci] = expand_once(node.args[ci])
            return Expr(node.op, tuple(new_args))
        mode = rng.randint(0, 7)
        if mode == 0:
            return add(node, ZERO)
        if mode == 1:
            return add(ZERO, node)
        if mode == 2:
            return mul(node, ONE)
        if mode == 3:
            return mul(ONE, node)
        if mode == 4:
            return neg(neg(node))
        if mode == 5:
            v = rng.choice(atoms)
            return add(node, add(v, neg(v)))
        if mode == 6:
            v = rng.choice(atoms)
            return add(node, mul(v, ZERO))
        if node.op == "MUL" and node.args[1].op == "ADD":
            return add(mul(node.args[0], node.args[1].args[0]), mul(node.args[0], node.args[1].args[1]))
        if node.op == "ADD":
            return add(node.args[1], node.args[0])
        return add(node, neg(ZERO))

    for _ in range(n_expand):
        cand = expand_once(cur)
        if cand.size() <= 18:
            cur = cand
    if cur == goal:
        cur = add(mul(cur, ONE), ZERO)
    return cur, goal, n_expand


class EquationalProofEnv:
    """Exact-verifier algebraic theorem-proving environment implementing `UniversalBoundaryValueEnv`."""

    domain: str = "math_eq"
    action_space_size: int = MATH_ACTION_SPACE

    def __init__(
        self,
        start_expr: Expr,
        goal_expr: Expr,
        max_steps: int = 12,
        max_nodes: int = 32,
    ) -> None:
        self.expr = start_expr
        self.goal = goal_expr
        self.max_steps = int(max_steps)
        self.max_nodes = int(max_nodes)
        self.steps = 0
        self.history: list[int] = []

    @classmethod
    def random_theorem(cls, seed: int | None = None, min_steps: int = 2, max_steps: int = 4) -> "EquationalProofEnv":
        rng = random.Random(seed)
        s, g, _ = generate_random_theorem(rng, min_steps=min_steps, max_steps=max_steps)
        return cls(s, g, max_steps=max(10, max_steps * 3))

    def clone(self) -> "EquationalProofEnv":
        c = EquationalProofEnv(self.expr, self.goal, max_steps=self.max_steps, max_nodes=self.max_nodes)
        c.steps = self.steps
        c.history = list(self.history)
        return c

    def is_proved(self) -> bool:
        return self.expr == self.goal

    def is_terminal(self) -> bool:
        return self.is_proved() or self.steps >= self.max_steps or len(self.legal_actions()) == 0

    def exact_outcome(self) -> float:
        return 1.0 if self.is_proved() else -1.0

    def legal_actions(self) -> list[int]:
        if self.is_proved() or self.steps >= self.max_steps:
            return []
        acts: list[int] = []
        for t_idx, tactic in enumerate(TACTICS):
            paths = _collect_redex_paths(self.expr, tactic)
            for s_idx in range(min(MAX_SUBTREE_SLOTS, len(paths))):
                acts.append(t_idx * MAX_SUBTREE_SLOTS + s_idx)
        return acts

    def step(self, action: int) -> None:
        t_idx = int(action) // MAX_SUBTREE_SLOTS
        s_idx = int(action) % MAX_SUBTREE_SLOTS
        tactic = TACTICS[t_idx]
        paths = _collect_redex_paths(self.expr, tactic)
        if s_idx >= len(paths):
            raise ValueError(f"Illegal math tactic action {action} on {self.expr.pretty()}")
        nxt = _apply_at_path(self.expr, paths[s_idx], tactic)
        if nxt.size() <= self.max_nodes:
            self.expr = nxt
        self.steps += 1
        self.history.append(int(action))

    def can_exact_verify(self) -> bool:
        return self.is_proved() or self.expr.size() <= 14

    def exact_verify_action_and_value(self, max_bfs_nodes: int = 256) -> tuple[int, float] | None:
        """Exact bounded BFS equational proof oracle (gives ground-truth shortest proof action)."""
        if self.is_proved():
            return (-1, 1.0)
        q: deque[tuple[Expr, int | None, int]] = deque([(self.expr, None, 0)])
        seen: set[Expr] = {self.expr}
        expanded = 0
        rem = max(1, min(6, self.max_steps - self.steps))
        while q and expanded < max_bfs_nodes:
            cur, first_act, depth = q.popleft()
            if depth >= rem:
                continue
            expanded += 1
            for t_idx, tactic in enumerate(TACTICS):
                paths = _collect_redex_paths(cur, tactic)
                for s_idx in range(min(MAX_SUBTREE_SLOTS, len(paths))):
                    act = t_idx * MAX_SUBTREE_SLOTS + s_idx
                    nxt = _apply_at_path(cur, paths[s_idx], tactic)
                    if nxt == self.goal:
                        return (first_act if first_act is not None else act, 1.0)
                    if nxt.size() <= 20 and nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, first_act if first_act is not None else act, depth + 1))
        return None

    def state_hash(self) -> int:
        raw = f"{self.expr.pretty()}=={self.goal.pretty()}|{self.steps}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

    def _collect_goal_subtrees(self) -> set[Expr]:
        subs: set[Expr] = set()

        def dfs(n: Expr) -> None:
            subs.add(n)
            for c in n.args:
                dfs(c)

        dfs(self.goal)
        return subs

    def encode_universal(self, meta_state: MetaEpisodeState | None = None) -> UniversalGraphInput:
        """Encode current proof state + goal DAG into an S_N permutation-equivariant UniversalGraphInput."""
        goal_subs = self._collect_goal_subtrees()
        nodes: list[dict[str, Any]] = []
        edges: list[tuple[int, int]] = []

        def add_tree(root: Expr, is_goal: bool) -> None:
            def dfs(n: Expr, parent: int, depth: int) -> int:
                if len(nodes) >= self.max_nodes:
                    return -1
                idx = len(nodes)
                nodes.append(
                    {
                        "expr": n,
                        "op": n.op,
                        "is_goal": is_goal,
                        "depth": depth,
                        "is_leaf": len(n.args) == 0,
                        "is_root": parent < 0,
                        "parent": parent,
                        "is_bc": is_goal or (n in goal_subs),
                    }
                )
                if parent >= 0:
                    edges.append((parent, idx))
                for c in n.args:
                    dfs(c, idx, depth + 1)
                return idx

            dfs(root, -1, 0)

        add_tree(self.expr, is_goal=False)
        add_tree(self.goal, is_goal=True)
        N = max(1, len(nodes))

        # Node feature tensor [1, N, MATH_NODE_FEAT_DIM]
        feat = torch.zeros((1, N, MATH_NODE_FEAT_DIM), dtype=torch.float32)
        d_mask = torch.zeros((1, N), dtype=torch.float32)
        d_sign = torch.zeros((1, N), dtype=torch.float32)
        for i, nd in enumerate(nodes):
            feat[0, i, OP_TO_ID.get(nd["op"], 0)] = 1.0
            feat[0, i, len(OP_VOCAB) + 0] = 1.0 if nd["is_goal"] else 0.0
            feat[0, i, len(OP_VOCAB) + 1] = min(1.0, float(nd["depth"]) / 8.0)
            feat[0, i, len(OP_VOCAB) + 2] = 1.0 if nd["is_leaf"] else 0.0
            feat[0, i, len(OP_VOCAB) + 3] = 1.0 if nd["is_bc"] else 0.0
            feat[0, i, len(OP_VOCAB) + 4] = 1.0 if nd["is_root"] else 0.0
            if nd["is_bc"]:
                d_mask[0, i] = 1.0
                d_sign[0, i] = 1.0 if nd["is_goal"] else 0.5

        # Strictly S_N permutation-equivariant 10-channel pairwise graph relations [1, 10, N, N]
        # Compute undirected all-pairs shortest path distance via BFS
        adj: list[list[int]] = [[] for _ in range(N)]
        parent_set: set[tuple[int, int]] = set()
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
            parent_set.add((u, v))

        dist = [[N for _ in range(N)] for _ in range(N)]
        for s in range(N):
            dist[s][s] = 0
            dq = deque([s])
            while dq:
                u = dq.popleft()
                for v in adj[u]:
                    if dist[s][v] > dist[s][u] + 1:
                        dist[s][v] = dist[s][u] + 1
                        dq.append(v)

        rel = torch.zeros((1, UNIVERSAL_REL_DIM, N, N), dtype=torch.float32)
        max_d = float(max(1, N - 1))
        for i in range(N):
            ni = nodes[i]
            for j in range(N):
                nj = nodes[j]
                d_ij = dist[i][j]
                rel[0, 0, i, j] = min(1.0, float(d_ij) / max_d)                           # ch 0: normalized graph distance (ALiBi!)
                rel[0, 1, i, j] = 1.0 if (i, j) in parent_set else 0.0                    # ch 1: parent -> child
                rel[0, 2, i, j] = 1.0 if (j, i) in parent_set else 0.0                    # ch 2: child -> parent
                rel[0, 3, i, j] = 1.0 if (i != j and ni["parent"] >= 0 and ni["parent"] == nj["parent"]) else 0.0  # ch 3: sibling
                rel[0, 4, i, j] = 1.0 if (i != j and ni["op"] == nj["op"]) else 0.0       # ch 4: same symbol/operator
                rel[0, 5, i, j] = 1.0 if (i != j and ni["expr"] == nj["expr"]) else 0.0   # ch 5: exact subtree equality!
                rel[0, 6, i, j] = 1.0 if (ni["is_goal"] == nj["is_goal"] and i != j) else 0.0  # ch 6: same side (expr vs goal)
                rel[0, 7, i, j] = 1.0 if (ni["is_goal"] != nj["is_goal"] and ni["expr"] == nj["expr"]) else 0.0  # ch 7: cross-side match!
                rel[0, 8, i, j] = 1.0 if (ni["is_bc"] and nj["is_bc"] and i != j) else 0.0  # ch 8: boundary-boundary anchor link
                rel[0, 9, i, j] = 1.0 if (ni["is_root"] or nj["is_root"]) and i != j else 0.0  # ch 9: root-broadcast link

        bc_frac = float(d_mask.mean().item())
        g_feat = torch.tensor(
            [[
                min(1.0, float(self.steps) / float(max(1, self.max_steps))),
                min(1.0, float(self.expr.size()) / float(self.max_nodes)),
                min(1.0, float(self.goal.size()) / float(self.max_nodes)),
                min(1.0, float(len(self.legal_actions())) / 16.0),
                bc_frac,
                1.0 if self.is_proved() else 0.0,
            ]],
            dtype=torch.float32,
        )

        if meta_state is None:
            ms = MetaEpisodeState(domain_id=1.0, step_idx=self.steps, max_steps=self.max_steps, boundary_frac=bc_frac)
            m_ctx = ms.to_tensor().unsqueeze(0)
        else:
            m_ctx = meta_state.to_tensor().unsqueeze(0)

        return UniversalGraphInput(
            node_features=feat,
            rel_geom=rel,
            dirichlet_mask=d_mask,
            dirichlet_sign=d_sign,
            global_features=g_feat,
            meta_context=m_ctx,
            node_mask=torch.ones((1, N), dtype=torch.bool),
            domain=self.domain,
        )
