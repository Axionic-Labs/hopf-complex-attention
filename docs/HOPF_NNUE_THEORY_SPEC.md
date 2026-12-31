# Hopf-NNUE (`HOPFNNU1`) Theory, Architecture & Bit-Exact Binary Specification

**Division 1 — Chief Theoretical Physicist & Hopf-NNUE Architecture Lead**  
**Reference Implementation:** [hopf_nnue.py](../src/othello_hopf/models/hopf_nnue.py)  
**Verification Suite:** [test_hopf_nnue_model.py](../tests/test_hopf_nnue_model.py)  
**Bitboard Parity Target:** [othello_core.cpp](../cpp/othello_core.cpp) (`sq = r * 8 + c`, `0..63`)

---

## 1. Executive Summary & Clean-Room Design Principles

**Hopf-NNUE** (*Dihedral-Equivariant Complex-Phase Quadrature NNUE*) is a 100% clean-room neural evaluation architecture designed to fuse:
1. **Exact $D_4 \times \mathbb{Z}_2$ gauge symmetry** over 10 canonical Othello pattern families (`F0..F9`, `42` board instances, `114,696` total pattern states);
2. **$O(\text{flips})$ incremental `int16` spinor accumulation** in absolute color coordinates `(B, W)` with zero turn-switch recomputation;
3. **Hopf Complex-Phase Quadrature bilinear cross-pattern coupling** $q_j = (u_j \cdot v_j) \gg 8$ (exact 6-instruction AVX2 `_mm256_mulhi_epi16` evaluation in ~2 CPU cycles) paired with 8 exact global boundary-value observables (mobility, potential mobility, Dirichlet boundary stability $\chi^{\mathrm{bc}}$, disc differential, and $\beta_0$ last-move parity);
4. **Stage-conditioned nonlinear MLP + direct antisymmetric linear residual** across `15` game stages (`stage = min(14, max(0, (discs - 4) >> 2))`);
5. **Self-contained bit-exact `HOPFNNU1` (`.hnnue`) binary format** (`18,228,720` bytes = `17.384 MiB` with `240` embedded Multi-ProbCut calibration entries and IEEE CRC32 integrity verification).

Wave 2 C++20 AVX2 search (`othello_hopf_nnue.cpp`) and RTX 4050 distillation training MUST reproduce the exact integer pipeline specified below with **strictly `0` integer discrepancy** against `HopfNNUEQuantized.eval_int16_reference`.

---

## 2. Bitboard & Ternary Encoding Conventions (`othello_core.cpp` Parity)

- **Square indexing:** `sq = r * 8 + c` where `r ∈ {0..7}` (rank `1..8`) and `c ∈ {0..7}` (file `a..h`), bit mask `1ULL << sq`.
- **Standard $D_4$ group indexing** (identical to `othello::masks().d4_map` in `cpp/othello_core.cpp` and `bitboard.D4_MAP`):
  | `sym` | Name | `(r, c) -> (r', c')` | Inverse |
  |---:|---|---|---:|
  | `0` | `id` | `(r, c)` | `0` |
  | `1` | `cw90` | `(c, 7 - r)` | `3` |
  | `2` | `180` | `(7 - r, 7 - c)` | `2` |
  | `3` | `ccw90` | `(7 - c, r)` | `1` |
  | `4` | `flipH` | `(r, 7 - c)` | `4` |
  | `5` | `anti-diag` | `(7 - c, 7 - r)` | `5` |
  | `6` | `flipV` | `(7 - r, c)` | `6` |
  | `7` | `transpose` | `(c, r)` | `7` |
- **Absolute-color ternary digits** for `(B, W)` with `B & W == 0`:
  $$d(\mathrm{sq}) = \begin{cases} 0 & \text{if empty} \\ 1 & \text{if } (B \gg \mathrm{sq}) \mathbin{\&} 1 = 1 \text{ (Black)} \\ 2 & \text{if } (W \gg \mathrm{sq}) \mathbin{\&} 1 = 1 \text{ (White)} \end{cases}$$
- **Base-3 pattern index** for instance $i$ with family offset $\mathrm{off}_i$ and ordered squares $(q_0, \dots, q_{L-1})$:
  $$g_i(B, W) \;=\; \mathrm{off}_i + \sum_{k=0}^{L-1} d(q_k)\, 3^k \;\in\; \{0, \dots, 114695\}.$$
- **Game stage** (`0..14`):
  $$\mathrm{discs} = \operatorname{popcount}(B \mid W), \qquad \mathrm{stage} = \begin{cases} 0 & \text{if } \mathrm{discs} \le 4 \\ \min\!\big(14,\; (\mathrm{discs} - 4) \gg 2\big) & \text{otherwise.} \end{cases}$$
- **Side-to-move convention:** `stm = 0` denotes Black to move (`(P, O) = (B, W)`), `stm = 1` denotes White to move (`(P, O) = (W, B)`).

---

## 3. Canonical $D_4$-Orbit Pattern Families (`F0..F9`, 42 Instances, `114,696` States)

### 3.1 Family Summary & Burnside Quotient Counts

| ID | Name | $L$ | Base Squares `(r, c)` | Coset `sym`s | Inst | Mirror Involution $\pi_f$ | Flat Offset | States $3^L$ | $E$-Orbits | $L$-Orbits | $L$-Zeros |
|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| `F0` | `edge2x` | `10` | `(0,0)..(0,7),(1,1),(1,6)` | `0,1,2,3` | `4` | `[7,6,5,4,3,2,1,0,9,8]` | `0` | `59,049` | `29,646` | `14,762` | `243` |
| `F1` | `corner2x4` | `8` | `(0,0)..(0,3),(1,0)..(1,3)` | `0..7` | `8` | `[0,1,2,3,4,5,6,7]` (chiral) | `59,049` | `6,561` | `6,561` | `3,280` | `1` |
| `F2` | `corner3x3` | `9` | `(0,0)..(0,2),(1,0)..(1,2),(2,0)..(2,2)` | `0,1,2,3` | `4` | `[0,3,6,1,4,7,2,5,8]` (transpose) | `65,610` | `19,683` | `10,206` | `5,096` | `27` |
| `F3` | `row2` | `8` | `(1,0)..(1,7)` | `0,1,2,3` | `4` | `[7,6,5,4,3,2,1,0]` | `85,293` | `6,561` | `3,321` | `1,640` | `81` |
| `F4` | `row3` | `8` | `(2,0)..(2,7)` | `0,1,2,3` | `4` | `[7,6,5,4,3,2,1,0]` | `91,854` | `6,561` | `3,321` | `1,640` | `81` |
| `F5` | `row4` | `8` | `(3,0)..(3,7)` | `0,1,2,3` | `4` | `[7,6,5,4,3,2,1,0]` | `98,415` | `6,561` | `3,321` | `1,640` | `81` |
| `F6` | `diag8` | `8` | `(0,0),(1,1),..,(7,7)` | `0,1` | `2` | `[7,6,5,4,3,2,1,0]` | `104,976` | `6,561` | `3,321` | `1,640` | `81` |
| `F7` | `diag7` | `7` | `(0,1),(1,2),..,(6,7)` | `0,1,2,3` | `4` | `[6,5,4,3,2,1,0]` | `111,537` | `2,187` | `1,134` | `560` | `27` |
| `F8` | `diag6` | `6` | `(0,2),(1,3),..,(5,7)` | `0,1,2,3` | `4` | `[5,4,3,2,1,0]` | `113,724` | `729` | `378` | `182` | `27` |
| `F9` | `diag5` | `5` | `(0,3),(1,4),..,(4,7)` | `0,1,2,3` | `4` | `[4,3,2,1,0]` | `114,453` | `243` | `135` | `65` | `9` |
| **Total** | — | — | — | — | **`42`** | — | — | **`114,696`** | **`61,344`** | **`30,505`** | **`658`** |

- **Square-to-pattern incidence:** `324` total incidences across `64` squares (`min = 4`, `avg = 5.0625`, `max = 8`). C++20 stores a static fixed-capacity table `SqIncidence sq_inc[64]` with `uint8_t count <= 8`, `uint8_t inst[8]`, `int32_t stride[8]`.

### 3.2 Exact 42-Instance Square Index Table (`inst 0..41`, `sq = r*8 + c`)

C++20 MUST use these exact ordered square tuples (digit weight $3^k$ at position $k = 0 \dots L-1$):

```text
inst  0 (F0, sym=0, off=     0): [ 0,  1,  2,  3,  4,  5,  6,  7,  9, 14]
inst  1 (F0, sym=1, off=     0): [ 7, 15, 23, 31, 39, 47, 55, 63, 14, 54]
inst  2 (F0, sym=2, off=     0): [63, 62, 61, 60, 59, 58, 57, 56, 54, 49]
inst  3 (F0, sym=3, off=     0): [56, 48, 40, 32, 24, 16,  8,  0, 49,  9]
inst  4 (F1, sym=0, off= 59049): [ 0,  1,  2,  3,  8,  9, 10, 11]
inst  5 (F1, sym=1, off= 59049): [ 7, 15, 23, 31,  6, 14, 22, 30]
inst  6 (F1, sym=2, off= 59049): [63, 62, 61, 60, 55, 54, 53, 52]
inst  7 (F1, sym=3, off= 59049): [56, 48, 40, 32, 57, 49, 41, 33]
inst  8 (F1, sym=4, off= 59049): [ 7,  6,  5,  4, 15, 14, 13, 12]
inst  9 (F1, sym=5, off= 59049): [63, 55, 47, 39, 62, 54, 46, 38]
inst 10 (F1, sym=6, off= 59049): [56, 57, 58, 59, 48, 49, 50, 51]
inst 11 (F1, sym=7, off= 59049): [ 0,  8, 16, 24,  1,  9, 17, 25]
inst 12 (F2, sym=0, off= 65610): [ 0,  1,  2,  8,  9, 10, 16, 17, 18]
inst 13 (F2, sym=1, off= 65610): [ 7, 15, 23,  6, 14, 22,  5, 13, 21]
inst 14 (F2, sym=2, off= 65610): [63, 62, 61, 55, 54, 53, 47, 46, 45]
inst 15 (F2, sym=3, off= 65610): [56, 48, 40, 57, 49, 41, 58, 50, 42]
inst 16 (F3, sym=0, off= 85293): [ 8,  9, 10, 11, 12, 13, 14, 15]
inst 17 (F3, sym=1, off= 85293): [ 6, 14, 22, 30, 38, 46, 54, 62]
inst 18 (F3, sym=2, off= 85293): [55, 54, 53, 52, 51, 50, 49, 48]
inst 19 (F3, sym=3, off= 85293): [57, 49, 41, 33, 25, 17,  9,  1]
inst 20 (F4, sym=0, off= 91854): [16, 17, 18, 19, 20, 21, 22, 23]
inst 21 (F4, sym=1, off= 91854): [ 5, 13, 21, 29, 37, 45, 53, 61]
inst 22 (F4, sym=2, off= 91854): [47, 46, 45, 44, 43, 42, 41, 40]
inst 23 (F4, sym=3, off= 91854): [58, 50, 42, 34, 26, 18, 10,  2]
inst 24 (F5, sym=0, off= 98415): [24, 25, 26, 27, 28, 29, 30, 31]
inst 25 (F5, sym=1, off= 98415): [ 4, 12, 20, 28, 36, 44, 52, 60]
inst 26 (F5, sym=2, off= 98415): [39, 38, 37, 36, 35, 34, 33, 32]
inst 27 (F5, sym=3, off= 98415): [59, 51, 43, 35, 27, 19, 11,  3]
inst 28 (F6, sym=0, off=104976): [ 0,  9, 18, 27, 36, 45, 54, 63]
inst 29 (F6, sym=1, off=104976): [ 7, 14, 21, 28, 35, 42, 49, 56]
inst 30 (F7, sym=0, off=111537): [ 1, 10, 19, 28, 37, 46, 55]
inst 31 (F7, sym=1, off=111537): [15, 22, 29, 36, 43, 50, 57]
inst 32 (F7, sym=2, off=111537): [62, 53, 44, 35, 26, 17,  8]
inst 33 (F7, sym=3, off=111537): [48, 41, 34, 27, 20, 13,  6]
inst 34 (F8, sym=0, off=113724): [ 2, 11, 20, 29, 38, 47]
inst 35 (F8, sym=1, off=113724): [23, 30, 37, 44, 51, 58]
inst 36 (F8, sym=2, off=113724): [61, 52, 43, 34, 25, 16]
inst 37 (F8, sym=3, off=113724): [40, 33, 26, 19, 12,  5]
inst 38 (F9, sym=0, off=114453): [ 3, 12, 21, 30, 39]
inst 39 (F9, sym=1, off=114453): [31, 38, 45, 52, 59]
inst 40 (F9, sym=2, off=114453): [60, 51, 42, 33, 24]
inst 41 (F9, sym=3, off=114453): [32, 25, 18, 11,  4]
```

---

## 4. Mathematical Theorems & Symmetry Proofs

### Theorem 1 (Burnside Quotient Compression & Exact $D_4 \times \mathbb{Z}_2$ Invariance)

For each family $f \in \{0,\dots,9\}$, let $H_f \le D_4$ be the stabilizer of the base square set, $\mu_f$ the induced mirror involution on $\{0,\dots,3^{L_f}-1\}$ (with $p_f$ swapped pairs and $f_f = L_f - 2p_f$ fixed squares), and $\kappa_f$ the color-conjugation involution (`0->0, 1<->2`). Note $\mu_f \kappa_f = \kappa_f \mu_f$, so $G_f = \langle \mu_f, \kappa_f \rangle \cong \mathbb{Z}_2 \times \mathbb{Z}_2$ (or $\mathbb{Z}_2$ for chiral `F1`).

1. **Spinor Embedding Equivariance:** Let $G_f$ act on state-channel pairs $(s, c) \in \{0,\dots,3^{L_f}-1\} \times \{0, 1\}$ by $\mu_f(s, c) = (\mu_f(s), c)$ and $\kappa_f(s, c) = (\kappa_f(s), 1-c)$. A table $E = (E_B, E_W)$ satisfies both $D_4$ mirror invariance $E_c[\mu_f(s)] = E_c[s]$ and $\mathbb{Z}_2$ color equivariance $E_B[\kappa_f(s)] = E_W[s]$ if and only if $E_c[s]$ is constant on every $G_f$-orbit. By Burnside's lemma, the exact number of free orbit vectors is:
   $$|\mathcal{O}_E(f)| = \begin{cases} 3^{L_f} & \text{if } \mu_f = \mathrm{id}\; (\text{F1}), \\ \dfrac{3^{L_f} + 3^{p_f + f_f}}{2} & \text{if } \mu_f \ne \mathrm{id}, \end{cases} \qquad \sum_{f=0}^{9} |\mathcal{O}_E(f)| = 61{,}344.$$
   In particular, anti-palindromic states satisfying $\mu_f(s) = \kappa_f(s)$ automatically satisfy $E_B[s] = E_W[s]$.
2. **Antisymmetric Linear Residual:** A stage table $L_s$ satisfies $L_s[\mu_f(g)] = L_s[g]$ and $L_s[\kappa_f(g)] = -L_s[g]$ if and only if $L_s[g] \equiv 0$ on the $3^{p_f}$ anti-palindromic states ($\mu_f(g) = \kappa_f(g)$, which includes all-empty $0$) and is signed-constant on every non-self-conjugate orbit pair, giving:
   $$|\mathcal{O}_L(f)| = \begin{cases} \dfrac{3^{L_f} - 1}{2} & \text{if } \mu_f = \mathrm{id}, \\ \dfrac{3^{L_f} + 3^{p_f + f_f} - 3^{p_f} - 1}{4} & \text{if } \mu_f \ne \mathrm{id}, \end{cases} \qquad \sum_{f=0}^{9} |\mathcal{O}_L(f)| = 30{,}505.$$
3. **Exact Coset Bijection & Bit-Zero Discrepancy:** Because the selected coset representatives form a complete left transversal of $H_f$ in $D_4$, any $g \in D_4$ permutes the instances of family $f$ bijectively modulo $\mu_f$. Quantizing `E_canon` (`[61344, 32]`) and `L_canon` (`[15, 30505]`) **before** expanding into `E` (`[114696, 64]`) and `L` (`[15, 114696]`) guarantees that even rounding ties cannot break symmetry; hence for all $g \in D_4$ and all boards $(B, W)$:
   $$\mathrm{eval}_{\mathrm{int16}}(g(B), g(W), \mathrm{stm}) \;\equiv\; \mathrm{eval}_{\mathrm{int16}}(B, W, \mathrm{stm}), \qquad \mathrm{eval}_{\mathrm{int16}}(B, W, 0) \;\equiv\; \mathrm{eval}_{\mathrm{int16}}(W, B, 1). \quad \blacksquare$$

#### Exact Parameter Counts

| Component | Free Canonical Trainable (`HopfNNUE`) | Materialized Runtime (`.hnnue`) | Compression |
|---|---:|---:|---:|
| `acc_bias` (`[32]`) | `32` | `32` | `1.00×` |
| Shared Spinor Table `E` | `1,963,008` (`61,344 × 32`) | `7,340,544` (`114,696 × 64`) | `3.74×` |
| Stage Linear Table `L` (`15` stages) | `457,575` (`15 × 30,505`) | `1,720,440` (`15 × 114,696`) | `3.76×` |
| Stage MLP (`W1, b1, W2, b2`, `15` stages) | `50,895` (`15 × 3,393`) | `50,895` (`15 × 3,393`) | `1.00×` |
| **Total** | **`2,471,510`** (`2.47M`) | **`9,111,911`** (`9.11M`) | **`3.69×`** |

---

### Theorem 2 (Overflow-Free Abelian `int16` Accumulator & $O(\text{flips})$ Exactness)

Enforce `|acc_bias[j]| <= 512` and `|E[g, j]| <= 740` during quantization (`|acc_bias_f| <= 4.0`, `|E_f| <= 5.78125`). Then for every legal board `(B, W)`, every incremental square update `acc <- acc - E[old] + E[new]` (or `acc + E[new] - E[old]`), and every $D_4$ permutation of the `42` instances:
$$|\mathrm{acc}_{\text{any intermediate}}| \;\le\; 512 + 43 \cdot 740 \;=\; 32{,}332 \;<\; 32{,}767 \;=\; \mathrm{INT16\_MAX}.$$
Therefore `int16` addition and subtraction never experience signed overflow in any evaluation order, forming an exact abelian group homomorphism. Consequently:
1. Incremental `update_accumulator_move` / `undo_accumulator_move` over arbitrary move histories matches from-scratch `init_accumulator` with **exact `0` bit discrepancy**.
2. Batched per-instance updates (collapsing multiple flips hitting the same instance into a single `E[new] - E[old]`) are **bit-identical** to square-by-square updates.
3. All `42` additions commute identically across all $8$ $D_4$ symmetries. $\blacksquare$

---

### Theorem 3 (Hopf Complex-Phase Quadrature & Exact 6-Op AVX2 Equivalence)

Interpret the clamped side-to-move spinor pair $(u_j, v_j) \in [-256, 255]^2$ (`scale = 128`) as a complex spinor $\psi_j = u_j + i v_j$. Its real bilinear quadrature observable is:
$$q_j \;=\; \big(\mathrm{int32}(u_j) \cdot \mathrm{int32}(v_j)\big) \gg 8 \;\in\; [-255, +256],$$
which corresponds in floating point to $q_j^{\mathrm{f}} = \frac{1}{2} u_j^{\mathrm{f}} v_j^{\mathrm{f}} \in [-2, +2]$ and captures **global second-order cross-pattern multiplicative interactions** (every `acc_me[j]` and `acc_opp[j]` aggregates all 42 patterns across the board, so $u_j v_j$ couples distant corners, edges, and diagonals before Layer 1!).

**Exact AVX2 Identity:** For every $(u, v) \in [-256, 255]^2$:
1. $a = u \ll 4 \in [-4096, 4080]$ and $b = v \ll 4 \in [-4096, 4080]$ fit strictly inside `int16` with zero overflow.
2. `_mm256_mulhi_epi16(a, b)` computes exact signed $\lfloor (a \cdot b) / 65536 \rfloor = \lfloor (256\,u v) / 65536 \rfloor = \lfloor (u v) / 256 \rfloor = (u \cdot v) \gg 8$.

Hence ALL `32` Hopf quadrature features execute in **6 AVX2 instructions** (`2` cycles) with **exact `0` bit discrepancy** across all `262,144` input pairs! $\blacksquare$

---

## 5. Exact 8 Global Boundary-Value Features (Side-to-Move Perspective)

Given side-to-move bitboard `P` and opponent bitboard `O` (`occ = P | O`, `empty = ~occ`):

```cpp
inline uint64_t adj8_mask(uint64_t x) noexcept {
    return shift_e(x) | shift_w(x) | shift_s(x) | shift_n(x) |
           shift_se(x) | shift_nw(x) | shift_sw(x) | shift_ne(x);
}
```

| Index | Name | Exact Integer Formula (`int16`) | Range | Float Equiv (`g / 128`) |
|---:|---|---|---:|---|
| `g[0]` | `my_mob` | `popcnt(legal_moves(P, O)) * 8` | `[0, 264]` | `my_mob / 16.0` |
| `g[1]` | `opp_mob` | `popcnt(legal_moves(O, P)) * 8` | `[0, 264]` | `opp_mob / 16.0` |
| `g[2]` | `my_pot_mob` | `popcnt(empty & adj8_mask(O)) * 4` | `[0, 240]` | `my_pot_mob / 32.0` |
| `g[3]` | `opp_pot_mob` | `popcnt(empty & adj8_mask(P)) * 4` | `[0, 240]` | `opp_pot_mob / 32.0` |
| `g[4]` | `my_chi_bc` | `popcnt(stable_P) * 4` (via `compute_stable_both`) | `[0, 256]` | `my_chi_bc / 32.0` |
| `g[5]` | `opp_chi_bc` | `popcnt(stable_O) * 4` (via `compute_stable_both`) | `[0, 256]` | `opp_chi_bc / 32.0` |
| `g[6]` | `disc_diff` | `(popcnt(P) - popcnt(O)) * 4` | `[-256, +256]` | `disc_diff / 32.0` |
| `g[7]` | `empty_parity` | `(popcnt(empty) & 1) ? +128 : -128` | `{-128, +128}` | `±1.0` ($\beta_0$ parity) |

`stable_P, stable_O` MUST use the exact 4-axis SWAR + 3-step Kogge-Stone + fixed-point Dirichlet propagation `othello::compute_stable_both(P, O, occ, sp, so)` from `cpp/othello_core.cpp`.

---

## 6. Exact Fixed-Point Inference Pipeline (`0` Discrepancy C++20 Reference)

All shifts `>>` on signed `int32_t` are standard C++20 two's-complement arithmetic right shifts ($\lfloor x / 2^k \rfloor$). Note that during `.hnnue` export, `b1` and `b2` ALREADY include a `+64` half-LSB rounding offset (`round(b1_f * 16384) + 64`, `round(b2_f * 32768) + 64`), so runtime uses plain `>> 7` with zero extra add instructions and zero rounding bias!

```cpp
// Given incremental state: int16_t acc[64] (0..31=B, 32..63=W), uint32_t gidx[42],
// absolute bitboards (B, W), discs = popcnt(B | W), side-to-move stm in {0, 1}:

const int stage = (discs <= 4) ? 0 : std::min(14, (discs - 4) >> 2);
const uint64_t P = (stm == 0) ? B : W;
const uint64_t O = (stm == 0) ? W : B;
const int16_t* acc_me  = (stm == 0) ? &acc[0]  : &acc[32];
const int16_t* acc_opp = (stm == 0) ? &acc[32] : &acc[0];

// 1. Assemble 104-element int16 input vector x[104]
//    AVX2 computes x[0..95] directly in 6 __m256i registers!
alignas(32) int16_t x[104];
for (int j = 0; j < 32; ++j) {
    const int32_t u = std::clamp<int32_t>(acc_me[j],  -256, 255);
    const int32_t v = std::clamp<int32_t>(acc_opp[j], -256, 255);
    x[j]      = static_cast<int16_t>(u > 0 ? u : 0);      // r_u in [0, 255]
    x[32 + j] = static_cast<int16_t>(v > 0 ? v : 0);      // r_v in [0, 255]
    x[64 + j] = static_cast<int16_t>((u * v) >> 8);       // q   in [-255, 256]
    // AVX2 exact eq: _mm256_mulhi_epi16(_mm256_slli_epi16(vu, 4), _mm256_slli_epi16(vv, 4))
}
extract_global_features_int16(P, O, &x[96]);              // g[0..7]

// 2. Stage MLP Layer 1: 104 -> 32 (max |dot| = 104 * 32767 * 264 = 8.99e8 < INT32_MAX)
alignas(32) int16_t h1[32];
for (int h = 0; h < 32; ++h) {
    int32_t sum = b1[stage][h];
    const int16_t* w = W1[stage][h];
    for (int i = 0; i < 104; ++i) sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    h1[h] = static_cast<int16_t>(std::clamp<int32_t>(sum >> 7, 0, 255));
}

// 3. Stage MLP Layer 2: 32 -> 1 (max |dot| = 32 * 32767 * 255 = 2.67e8 < INT32_MAX)
int32_t mlp_raw = b2[stage];
for (int h = 0; h < 32; ++h) {
    mlp_raw += static_cast<int32_t>(W2[stage][h]) * static_cast<int32_t>(h1[h]);
}
const int32_t v_mlp_q8 = mlp_raw >> 7; // 1/256 disc units

// 4. Direct Stage-Specific Antisymmetric Linear Residual (1/256 disc units)
int32_t v_lin = 0;
const int16_t* L_s = L[stage];
for (int i = 0; i < 42; ++i) v_lin += static_cast<int32_t>(L_s[gidx[i]]);
if (stm == 1) v_lin = -v_lin;

// 5. Final Clamped Score in 1/256 disc units ([-16384, +16384] == [-64.0, +64.0] discs)
const int32_t score_q8 = std::clamp<int32_t>(v_lin + v_mlp_q8, -16384, 16384);
```

### AVX2 Performance Budget (per leaf evaluation)
- Incremental accumulator update (avg `1 + 4 = 5` changed squares × `5.06` pattern incidences ≈ `25` updates × `4` AVX2 `vpaddw/vpsubw`): **~35 ns** (and batched per instance collapses same-line flips to ~18 unique instances!).
- `u, v, r_u, r_v, q` computation in registers: **~3 ns**.
- `104 -> 32` Layer 1 (`32 × (6 × _mm256_madd_epi16 + 1 × _mm_madd_epi16)` = `224` FMA-equivalent ops, 4-way unrolled across hidden neurons): **~22 ns**.
- `32 -> 1` Layer 2 (`2 × _mm256_madd_epi16`): **~2 ns**.
- `42`-element `L[stage]` linear sum + 8 global features: **~18 ns**.
- **Total leaf evaluation latency:** **~55–80 ns/node (~12–18M evals/s single core, >100M evals/s on 8 threads!)** — matching or exceeding Egaroucid 7.x's speed while adding global nonlinear cross-pattern Hopf quadrature coupling and exact Dirichlet $\chi^{\mathrm{bc}}$ boundary conditions!

---

## 7. Bit-Exact `HOPFNNU1` Binary Format (`.hnnue`)

All multibyte integers and IEEE-754 `float32` values are **little-endian**.

### 7.1 Header Layout (`64` bytes, offset `0..63`)

| Offset | Size | C++ Type | Field | Canonical Value |
|---:|---:|---|---|---|
| `0` | `8` | `char[8]` | `magic` | `"HOPFNNU1"` (no NUL terminator) |
| `8` | `4` | `uint32_t` | `version` | `1` |
| `12` | `2` | `uint16_t` | `num_stages` | `15` |
| `14` | `2` | `uint16_t` | `num_families` | `10` |
| `16` | `2` | `uint16_t` | `num_instances` | `42` |
| `18` | `2` | `uint16_t` | `acc_half_dim` | `32` |
| `20` | `2` | `uint16_t` | `hidden_dim` | `32` |
| `22` | `2` | `uint16_t` | `global_dim` | `8` |
| `24` | `2` | `uint16_t` | `score_scale` | `256` |
| `26` | `2` | `uint16_t` | `acc_scale` | `128` |
| `28` | `2` | `uint16_t` | `w1_scale` | `128` |
| `30` | `2` | `uint16_t` | `w2_scale` | `256` |
| `32` | `4` | `uint32_t` | `total_states` | `114696` |
| `36` | `4` | `uint32_t` | `flags` | Bit `0`: `D4_TIED (1)`, Bit `1`: `Z2_TIED (2)`, Bit `2`: `HAS_MPC_TABLE (4)` |
| `40` | `4` | `uint32_t` | `mpc_entry_count` | Number of 16B `MpcEntry` records (default `240`) |
| `44` | `4` | `uint32_t` | `payload_crc32` | IEEE 802.3 CRC32 (`zlib.crc32`) over bytes `[64 .. EOF)` |
| `48` | `16` | `uint8_t[16]` | `reserved` | Zero-filled (`0`) |

### 7.2 Payload Sections (Row-Major C Contiguous)

| Section | Byte Offset | Shape | Dtype | Elements | Bytes | Alignment |
|---|---:|---|---|---:|---:|---:|
| `acc_bias` | `64` | `[32]` | `int16_t` | `32` | `64` | `64 B` |
| `E` (`[E_B, E_W]`) | `128` | `[114696, 64]` | `int16_t` | `7,340,544` | `14,681,088` | `64 B` (`128 B`/row) |
| `L` | `14,681,216` | `[15, 114696]` | `int16_t` | `1,720,440` | `3,440,880` | `64 B` |
| `W1` | `18,122,096` | `[15, 32, 104]` | `int16_t` | `49,920` | `99,840` | `16 B` |
| `b1` | `18,221,936` | `[15, 32]` | `int32_t` | `480` | `1,920` | `16 B` |
| `W2` | `18,223,856` | `[15, 32]` | `int16_t` | `480` | `960` | `16 B` |
| `b2` | `18,224,816` | `[15]` | `int32_t` | `15` | `60` | `16 B` |
| `pad_mpc` | `18,224,876` | `[4]` | `uint8_t` | `4` | `4` | `4 B` (zeroes) |
| `mpc_table` | `18,224,880` | `[M]` | `MpcEntry` (`16 B`) | `240` (default) | `3,840` | `16 B` |
| **Total File Size** | **`18,228,720`** | — | — | — | **`18,228,720 B`** (`17.384 MiB`) | `16 B` |

### 7.3 Embedded Multi-ProbCut Record (`MpcEntry`, `16` bytes)

```cpp
struct MpcEntry {
    uint8_t d_shallow; // Shallow probe depth (e.g. 1..8)
    uint8_t d_deep;    // Target search depth (e.g. 3..22)
    uint8_t stage;     // Game stage in [0..14]
    uint8_t reserved;  // 0
    float   a;         // Regression slope in v_deep = a * v_shallow + b + N(0, sigma^2)
    float   b;         // Regression intercept (disc units)
    float   sigma;     // Residual standard deviation (disc units)
};
static_assert(sizeof(MpcEntry) == 16, "MpcEntry must be 16 bytes");
```

Default `16` canonical `(d_shallow, d_deep)` pairs across `15` stages (`240` records):
`(1,3), (2,4), (1,5), (2,6), (3,7), (4,8), (3,9), (4,10), (5,11), (4,12), (5,13), (6,14), (6,16), (6,18), (8,20), (8,22)`.

---

## 8. Wave-2 PyTorch Distillation & QAT Protocol (RTX 4050)

1. **Quotient-Orbit Training Efficiency:** Because `HopfNNUE` parameterizes `E_canon` (`[61344, 32]`) and `L_canon` (`[15, 30505]`) directly on the $(D_4 \times \mathbb{Z}_2)$ quotient space, **every board automatically trains its entire symmetry orbit** (`~3.7×` fewer parameters in AdamW, `< 40 MB` GPU VRAM for model + Adam moments on RTX 4050).
2. **Stage-Aware Distillation Schedule:**
   - Phase A (Float Warmup): `forward(g_idx, g_feats, stage, quant_aware=False)` with Huber/MSE loss against deep exact/Egaroucid-style disc targets (`[-64, +64]`), AdamW (`lr=2e-3` cosine decay, zero weight decay on `b1, b2, acc_bias`).
   - Phase B (QAT Fine-Tune): enable `quant_aware=True` (Straight-Through Estimator matching exact `HOPFNNU1` fixed-point grids) and call `model.enforce_symmetries()` after optimizer steps to keep `E_canon` strictly inside `±740/128` and `acc_bias` inside `±512/128`.
   - Phase C (Export & MPC Calibration): call `model.export_hnnue("weights/hopf_nnue_v1.hnnue", mpc_table=calibrated_mpc)` and verify `0` integer discrepancy between Python `HopfNNUEQuantized.eval_int16_reference` and C++20 `othello_hopf_nnue.cpp`!
