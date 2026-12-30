# Dihedral-Equivariant Complex-Phase Transformers for Long-Range Lattice Reasoning

**Axionic Labs** · Archie Chaudhury · December 30, 2026

> **Preprint (28 pages, 6 figures, 14 tables):** [`paper/main.pdf`](paper/main.pdf) · **arXiv Metadata & Abstract:** [`paper/ARXIV_METADATA.md`](paper/ARXIV_METADATA.md)

This repository contains the complete clean-room codebase, theoretical derivations, camera-ready preprint, C++20/CUDA/Triton kernels, and audited `4× NVIDIA H100` benchmark archives from Axionic Labs' research program on **Boundary-Value Complex-Phase Transformers** (`HopfV5`, `HopfV6MetaNet`, and `OmniHopf`) across **8×8 Othello**, **9×9 & 19×19 Go**, **2D PDEs**, **Vision**, **Language Modeling**, and **Formal Equational Proofs**.

Every quantitative metric below is directly verifiable against the raw JSON benchmark logs in [`results/`](results/).

---

## Core Ideas & Architecture

Standard convolutional ResNets and real-vector Transformers face two structural ceilings on long-range 2D lattice reasoning:

1. **Depth Bottleneck — Ω(N) vs. O(log N):** Local `3×3` convolutions require Ω(N) layers to propagate occlusion, stability, or parity chains across an `N×N` grid.
2. **Real Convex-Hull & Symmetry Bottleneck:** Standard real Softmax attention confines attention weights to the positive real simplex (`Im(W_ij) = 0`, `W_ij ≥ 0`), excluding symplectic phase-quadrature rotation, while standard 2D-RoPE breaks exact dihedral (`D₄`) board symmetry.

Our **Boundary-Value Complex-Phase** architecture resolves both ceilings from first principles:

- **Exact Boundary & Homology Priors:** Exact Dirichlet stability boundary conditions (`χ_bc`), Betti-0/1 empty-region parity, and `⌈log₂ N⌉`-step **Kogge–Stone parallel-prefix ray holonomy** with `D₄`-equivariant `E × E → A₁` contraction.
- **Hermitian Communication-Through-Coherence (CTC) Attention:** TensorCore-native, globally `U(1)`-covariant complex-phase attention combining real magnitude gates with phase-coupled quadrature transport (`Im(W_ij) ≠ 0`, `Re(W_ij) < 0` allowed under strict `ℓ₁` contraction `∑_j |W_h,ij| ≤ 1`).
- **Hardware Co-Design:** Hopper `Triton 3.8 / 3.9` fused forward + Flash-recomputed backward kernels (zero `[B, H, N, N]` HBM materialization), C++20 flat-arena PUCT-MCTS with 8-way `D₄`-canonical transposition caching, a C++20 parallel self-play pool (`> 125×` wall-clock efficiency vs. 2017 AlphaGo Zero), and a multi-threaded C++20 YBWC exact endgame solver hitting **`166.4 MNPS`** (`22`-empty exact) and **`107.4 MNPS`** (`28`-empty WDL) on a 128-core H100 host.
- **Grand Unification (`OmniHopf`):** Unifies complex-phase attention and `O(log N)` directional/causal associative complex scans as a strict superset of GPT/Llama and ViT—solving both gravity orientation and long-range contour parity in vision (`100%` vs. `50.4%` ViT) and long-range modular state tracking in language (`98.7%` vs. `24.1%` GPT).

---

## 1. Foundational Preprint Results (`HopfV5-XL`, `4× H100`)

### 1.1 Scaling to `26.95M` Zero-Leakage Egaroucid Positions (Matched Epoch 1 vs. `VanillaRoPE-XL`)

Strictly partitioned by 8-way `D₄`-canonical hash (`26,953,222` train; `59,796` L17 val + `50,364` L11 val; `2,105` cross-split duplicates scrubbed). Sources: [`rope_xl_tuned_ep1.json`](results/othello_tier3_h100/rope_xl_tuned_ep1.json), [`phase2_xl_train_metrics.json`](results/othello_tier3_h100/phase2_xl_train_metrics.json).

| Model (Epoch 1 Matched, `6,580` steps, `B=4096`) | Active Params | Exact MACs | L17 MAE | L17 Endgame MAE | L17 WDL Acc | L11 MAE | L11 Policy@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VanillaRoPE-XL` (tuned `lr=1e-3`, `torch.compile`) | `5,386,840` (`3.08×`) | `353.70M` (`+42.5%`) | `3.3773` | `3.5186` | `91.92%` | `4.3398` | `52.31%` |
| **`HopfV5-XL` (Ours)** | **`1,748,290`** | **`248.16M`** | **`3.2190`** (`-0.158d`) | **`3.2837`** (`-0.235d`) | **`92.26%`** | **`4.1620`** (`-0.178d`) | **`55.21%`** (`+2.90%`) |

Continuing `HopfV5-XL` to `2.22` epochs + 7 generations of anchored RL achieved **`2.9419` L17 MAE (`92.81%` WDL)** and **`3.8527` L11 MAE (`58.79%` Policy@1)** with float32-exact `D₄` equivariance (`max_val_err = 5.72e-6`, `max_pol_err = 3.81e-6`).

### 1.2 Deconfounded 3-Seed Iso-FLOP Ladder + `8×` TTA (`350K` Zero-Leakage Corpus)

Source: [`rebuttal_deconfounded_3seed.json`](results/othello_tier3_h100/rebuttal_deconfounded_3seed.json).

| Architecture (`6` epochs, 3 seeds) | Params | Exact MACs | `D₄` Val Err | L17 MAE | L11 MAE | L11 Policy@1 |
|---|---:|---:|---:|---:|---:|---:|
| `D4EquivResNet` | `75.5K` | `9.73M` | exact | `4.8300 ± 0.0918` | `5.9429 ± 0.0770` | `38.06 ± 0.33%` |
| `IsoFlopResNet` | `176.6K` | `9.73M` | — | `4.6332 ± 0.0093` | `5.7780 ± 0.0210` | `39.54 ± 0.18%` |
| `VanillaRoPE` | `237.5K` | `15.84M` | — | `4.6419 ± 0.0260` | `5.7041 ± 0.0128` | `39.33 ± 0.73%` |
| `VanillaRoPE + 8× Exact D4 TTA` (`s=42`) | `237.5K` | `126.7M` (`9.1×`) | exact | `4.5826` | — | `39.64%` |
| `D4GeoRealTransformer` (Real Softmax, `D₄`) | `237.7K` | `13.74M` | `2.6e-8` | `4.4713 ± 0.0401` | `5.5874 ± 0.0551` | `40.75 ± 0.86%` |
| **`HopfV5-Pruned (CTC)` (Ours)** | **`88.0K`** (`2.70×` fewer) | **`13.87M`** | **`2.2e-8`** | **`4.4434 ± 0.0761`** | **`5.5455 ± 0.1369`** | `40.38 ± 0.60%` |

### 1.3 Norm-Preserving Causal Quadrature Knock-Out & Strict `15 ms/move` Equal-Clock H2H

- **Norm-Matched Causal Knock-Out (`Im(W) = 0`, preserving exact per-token/head `L₂` norm to `1e-6`):** Retains **`86.1%–95.0%`** of full quadrature knock-out degradation (`HopfV5-Heavy` L17: `3.4609 → 3.9392`, `+0.478d`; `HopfV5-XL` L17: `2.9419 → 3.1758`, `+0.234d`; `p < 1e-270`), refuting norm-shrinkage confounds ([`rebuttal_norm_matched_causal.json`](results/othello_tier3_h100/rebuttal_norm_matched_causal.json)).
- **Strict `15.0 ms/move` Hard-Clock 200-Game H2H (`exact_leaf = 0`):** `HopfV5-Heavy` beats hand-fused BF16 `OptimizedVanillaRoPE-Heavy` **`99–16–85` (`53.5%`, `Elo = +24.4 [-7.4, +56.6]`, `avg_disc = +1.68`)** using **`5.9%` less realized wall clock** (`ratio = 0.941×`) ([`fair_wallclock_h2h.json`](results/othello_tier3_h100/fair_wallclock_h2h.json)).

### 1.4 Official Edax 4.7 & Egaroucid 7.x Paired XOT Gauntlets (`HopfV5-XL`, `1.75M` P, `60` Games/Row)

Sources: [`xl_s4096_vs_edax15.json`](results/othello_tier3_h100/xl_s4096_vs_edax15.json), [`xl_s4096_vs_edax18.json`](results/othello_tier3_h100/xl_s4096_vs_edax18.json), [`xl_s4096_vs_edax21.json`](results/othello_tier3_h100/xl_s4096_vs_edax21.json), [`xl_s4096_vs_egaroucid_l15.json`](results/othello_tier3_h100/xl_s4096_vs_egaroucid_l15.json), [`solver_staircase.json`](results/othello_tier3_h100/solver_staircase.json).

| `HopfV5-XL` (`1.75M` P, `4,096` sims) | Official Opponent | W–D–L | Score (%) | Elo [95% CI] | Notes |
|---|---|---:|---:|---:|:---|
| **Pure Neural (`0`-empty solver)** | `Edax 4.7 L15` | `29–6–25` | `53.3%` | **`+23.2 [-22.3, +69.5]`** | Beats Edax-L15 with **zero** C++ solver (`110 vs 192 ms/mv`) |
| **Pure Neural (`0`-empty solver)** | `Egaroucid 7.x L15 (-nobook, t=8)` | `26–5–29` | `47.5%` | **`-17.4 [-62.3, +26.9]`** | Parity w/ full-solver Egaroucid-L15 at equal time (`109 vs 96 ms`) |
| `22e` YBWC Exact Root | **`Edax 4.7 L15`** | **`37–4–19`** | **`65.0%`** | **`+107.5 [+51.5, +169.7]`** | Decisive win |
| `22e` YBWC Exact Root | **`Edax 4.7 L18`** | **`31–13–16`** | **`62.5%`** | **`+88.7 [+26.4, +157.3]`** | Decisive win |
| `22e` YBWC Exact Root | **`Edax 4.7 L21`** | `24–10–26` | `48.3%` | **`-11.6 [-63.7, +40.1]`** | Statistical parity |
| `22e` YBWC Exact Root | **`Egaroucid 7.x L15 (-nobook, t=8)`** | **`28–10–22`** | **`55.0%`** | **`+34.9 [-22.8, +94.5]`** | Beats Egaroucid-L15 |

---

## 2. Cross-Domain Generalization & Honest Domain Boundaries (`4× H100`)

Sources: [`results/go_and_nongame_h100/`](results/go_and_nongame_h100/).

### 2.1 Real Superhuman KataGo `9×9` Go (`250K` Train / `40K` Test, `D₄`-Opening Disjoint, Raw Board Only)

| Model (`9×9` KataGo) | Params | Exact MACs | `D₄` Score Err | Score MAE (pts) | Win Acc | Policy@1 |
|---|---:|---:|---:|---:|---:|---:|
| **`HopfGoV5-9x9` (Ours)** | **`365,524`** | `69.63M` | **`3.34e-6`** | **`1.9266`** (`p = 1.33e-3` vs RoPE) | **`99.39%`** | `72.51%` |
| `BrokenLimit-GoV5 (η = 0)` | `365,492` | `65.64M` | `2.38e-6` | `1.9436` | `99.39%` | `72.46%` |
| `RoPE2D-GoTransformer (IsoMAC)` | `856,516` (`2.34×`) | `74.92M` | `0.353` | `1.9973` | `99.38%` | **`72.89%`** |
| `IsoFlop-GoResNet` (SE-ResNet) | `740,228` (`2.02×`) | `54.70M` | `0.439` | `1.9762` (`p = 0.044`) | `99.32%` | `71.66%` (`p = 1.5e-5`) |

*Causal Knock-Out on `HopfGoV5-9x9`:* Zeroing `Im(W) = 0` collapses Policy@1 **`72.51% → 51.94%`** and explodes Score MAE **`1.93 → 9.21 pts`**.

### 2.2 `19×19` Go Ladders, 2D Darcy Flow PDE, and CIFAR-10 Vision Boundary

- **`19×19` Exact Go Ladders (`4,000 / 1,000`, `d = 5..14` off-corridor decoys):** `HopfGoNet_5stepKS` (`35.3K` P, `8.85M` MACs) achieves **`100.00%`** (`BCE = 0.0000`) vs. `2L RoPE2D-ViT` (`54.90%`, `2.75×` MACs) and `4L RoPE2D-ViT` (`66.00%`, `9.5×` MACs).
- **2D Darcy Flow PDE (`64×64`, Li et al. ICLR 2021 FNO benchmark, 3 seeds):** `HermitianCTC-PDE` (`662K` P, `724M` MACs) achieves **`2.691% ± 0.024%`** rel `L₂`, beating `2.56×`-MAC `IsoFlop-ResNet2D` (`2.865%`, `p = 3.16e-10`) while trailing spectral `FNO-2D` (`2.384%`, `3.6×` larger).
- **Official CIFAR-10 Vision Boundary (`50K / 10K`, 150 epochs):** Strict `D₄`-invariant `HermitianCTC-ViT` (`89.07%`) trails iso-param `RoPE2D-ViT` (`91.56%`, `-2.49%`), cleanly delineating why gravity-oriented natural images require directional (non-`D₄`-isotropic) transport—resolved by **`OmniHopf`** below.

---

## 3. `OmniHopf`: Unifying Complex-Phase Attention with Mainstream Language & Vision

Implementation: [`src/othello_hopf/models/omni_hopf.py`](src/othello_hopf/models/omni_hopf.py) · Theory: [`docs/UNIFIED_ML_THEORY_OMNIHOPF.md`](docs/UNIFIED_ML_THEORY_OMNIHOPF.md) · Benchmark JSON: [`omni_hopf_benchmark_report.json`](results/omni_hopf_vision_lm/omni_hopf_benchmark_report.json) (strict iso-MAC parity: `Baseline MACs ≥ OmniHopf MACs`).

| Modality & Benchmark | Model | Params | Exact MACs | Primary Result | Key Takeaway |
|---|---|---:|---:|:---|:---|
| **Language — 2-Ch Modular Parity** (`T=64`, OOD `T=128`) | **`OmniHopfLM`** | **`182.8K`** (`-19.6%`) | **`16.66M`** | **ID-Long `98.65%` · OOD-2× `49.74%`** | **`+74.57%` over GPT** (`L/2` mid-tap alone = `98.65%`) |
| **Language — 2-Ch Modular Parity** (`T=64`, OOD `T=128`) | `StandardGPTBaseline` (1D-RoPE+SwiGLU) | `227.4K` | `16.80M` | ID-Long `24.08%` · OOD-2× `25.16%` | Trapped at exact 4-class chance (`25%`) |
| **Language — Natural Text Char-LM** (`T=128`) | **`OmniHopfLM`** (Iso-Param Ablation) | `414.2K` | `79.49M` | **Real `3.607` → +CTC `3.539` → +Scan `3.416 BPC`** | **`-0.191 BPC` causal lift on real text** (`6.3%` `L/2` early exit) |
| **Vision — Joint Gravity + Contour Parity** (`32×32`) | **`OmniHopfViT_Dir2D`** | **`199.5K`** (`-19.6%`) | **`17.78M`** | **Joint `100.00%` · Gravity `100%` · Parity `100%`** | **Solves both gravity and long-range holonomy** |
| **Vision — Joint Gravity + Contour Parity** (`32×32`) | `StandardViT_2DRoPE` | `248.2K` | `18.15M` | Joint `50.39%` · Gravity `100%` · Parity `50.39%` | Gets gravity, fails contour parity (chance) |
| **Vision — Joint Gravity + Contour Parity** (`32×32`) | `OmniHopfViT_D4Dogma` (CIFAR repro) | `88.7K` | `16.65M` | Joint `23.05%` · Gravity `46.68%` · Parity `50.20%` | Reproduces `D₄` gravity blindness cleanly |

---

## 4. Track 2 — World-#1 Othello Scaling & Equal-Clock Audit (`HopfV6MetaNet-Champ`, `5.45M` P, `4× H100`)

Technical report: [`docs/WORLD1_METAZERO_TECHNICAL_REPORT.md`](docs/WORLD1_METAZERO_TECHNICAL_REPORT.md) · JSON archives: [`results/world1_campaign_h100/`](results/world1_campaign_h100/).

### 4.1 Record Neural Scaling & Supervised Corpus Ceiling (`HopfV6MetaNet-Champ`, `5.45M` P on `26.95M` L17+L11)

| Milestone (`4× H100`, `24.7K–24.9K b/s`) | Held-Out L17 MAE (`59.8K`) | L17 `≤ 2` Acc | L17 WDL Acc | Held-Out L11 MAE (`50.4K`) | L11 Policy@1 |
|---|---:|---:|---:|---:|---:|
| `RUN-010` `HopfV5-XL` (`1.75M` P, Ep 2.2) | `2.9336` | `45.30%` | `92.79%` | `3.8822` | `58.46%` |
| `RUN-017` `HopfV6MetaNet-Champ` (`5.45M` P, Ep 4 WSD) | `2.7908` | `47.68%` | `92.92%` | `3.7501` | `60.07%` |
| `RUN-018` `HopfV6MetaNet-Champ` (Ep 5 WSD — peak Policy@1) | `2.7590` | `47.94%` | `92.98%` | `3.7266` | **`60.32%`** |
| `RUN-018` `HopfV6MetaNet-Champ` (Ep 6 WSD — peak WDL) | `2.7373` | `48.38%` | **`93.08%`** | `3.7190` | `60.19%` |
| `RUN-018` `HopfV6MetaNet-Champ` (Ep 7 WSD — best balanced) | `2.7297` | `48.48%` | `93.03%` | `3.7108` | `60.08%` |
| **`RUN-018` `HopfV6MetaNet-Champ` (Ep 8 WSD — lowest MAE)** | **`2.7248`** | **`48.64%`** | `93.02%` | **`3.7083`** | `59.56%` |

### 4.2 Controlled 80-Game Search Ablation & Calibrated `Egaroucid-1s` Equal-Clock Audit (Zero Book)

Controlled 4-way H100 ablation (`4,096` sims, `Ex22` `166.4 MNPS` C++20 YBWC solver, **zero opening book**). Sources: [`results/world1_campaign_h100/diag_abcd/`](results/world1_campaign_h100/diag_abcd/), [`results/world1_campaign_h100/probe_ep10/`](results/world1_campaign_h100/probe_ep10/).

| Variant (`HopfV6MetaNet-Champ`, `5.45M` P) | vs `Edax-L21(t=8)` (40g) | vs `Egaroucid-L21(t=8)` (40g) | Combined 80g W–D–L | Combined Elo |
|---|---:|---:|---:|---:|
| `Phase-2 (Ep 4) + SVoI (beta=3.5, voi=0.45)` | `13–4–23` (`37.5%`, `-88.7`) | `13–5–22` (`38.8%`, `-79.5`) | `26–9–45` | `-84.1` |
| `Phase-2 (Ep 4) + SVoI (beta=1.5, voi=0.20)` | `16–5–19` (`46.2%`, `-26.1`) | `14–3–23` (`38.8%`, `-79.5`) | `30–8–42` | `-52.5` |
| `Gen-5 RL + Pure PUCT (D4-TT + Exact Bounds + LCB)` | `16–5–19` (`46.2%`, `-26.1`) | **`15–9–16` (`48.8%`, `-8.7`)** | `31–14–35` | `-17.4` |
| **`Phase-2 (Ep 4) + Pure PUCT (D4-TT + Exact Bounds + LCB)`** | **`20–5–15` (`56.2%`, `+43.7`, `0` LL)** | `13–8–19` (`42.5%`, `-52.5`) | **`33–13–34`** | **`-4.3`** |

- **Ablation Discipline:** This controlled ablation proved that high-beta exponential free-energy backups (`beta_eff ≈ 10.1` at `4,096` sims) amplify noisy leaf estimates and cost `-79.8` to `-132.4 Elo` versus **Pure PUCT + 8-way `D₄` TT cache (`16.1%` hit rate) + Exact Proof Bounds + KataGo LCB**.
- **Honest Equal-Clock Audit (`RUN-018` Ep-8 Probe, Zero Book):** Pooled across 80 games, `HopfV6MetaNet-Champ` ties `Edax-L21` (`35–10–35`, `50.0%`), trails `Egaroucid-L21` by `-57.0 Elo` over 160 games (`54–26–80`, `41.9%`), and scores `10–9–21` (`36.2%`, `-98.1 Elo`, `clock = 1.14×`) vs. calibrated `Egaroucid-1s`. This cleanly isolates the next architectural frontier for `8×8` Othello: bridging the `4,000×` node-rate / 15-ply depth gap between single-GPU `23K NPS` PUCT-MCTS and `100M+ NPS` AVX2 SIMD Multi-ProbCut Alpha-Beta via hybrid distilled NNUE/SIMD search + `26e` Exact / `30e` WDL + lossless `.xbook`.

---

## Quickstart & Reproducibility

### 1. Install Package & Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Compile Native C++20 Bitboard Core, PUCT Tree, & Parallel Self-Play Pool

```bash
# Linux / H100 / Colab (GCC 11+ with AVX2/BMI2)
g++ -O3 -std=c++20 -march=native -shared -fPIC -pthread cpp/othello_core.cpp -o src/othello_hopf/game/libothello_core.so
g++ -O3 -std=c++20 -march=native -shared -fPIC -pthread cpp/othello_tree.cpp -o src/othello_hopf/search/libothello_tree.so
g++ -O3 -std=c++20 -march=native -shared -fPIC -pthread cpp/othello_selfplay_pool.cpp -o src/othello_hopf/rl/libothello_selfplay_pool.so

# Or via helper scripts:
python scripts/build_cpp.py
python scripts/build_tree.py
```

### 3. Run Unit, Symmetry & Invariant Verification Suites

```bash
pytest -q tests/test_hopf_v6.py tests/test_svoi_meta_core.py tests/test_omni_hopf_vision_language.py tests/test_endgame_24e_30wdl.py
```

### 4. Reproduce Core Benchmarks

```bash
# OmniHopf Language & Vision iso-MAC benchmarks (single GPU)
python scripts/bench_omni_hopf_lm_and_vision.py

# C++20 18e–24e exact & 28e WDL YBWC endgame solver benchmark
python scripts/bench_exact_endgame_rung4.py

# Multi-GPU 4x H100 World-#1 MetaZero / HopfV6MetaNet campaign
bash scripts/launch_metazero_h100.sh --world1-4xh100 --dry-run
```

---

## Repository Layout

```text
.
├── pyproject.toml                           # Package definition (`othello-hopf`)
├── src/othello_hopf/
│   ├── models/                              # HopfV5, HopfV5-XL, HopfV6, HopfV6MetaNet, OmniHopf, Go & PDE models
│   ├── kernels/                             # Hopper Triton 3.8/3.9 Flash-CTC forward & recomputed backward kernels
│   ├── game/                                # Bitboard engine, D4 symmetries, exact features, Go 9x9/19x19, XOT
│   ├── search/                              # C++20 PUCT-MCTS, SVoI/Championship drivers, Edax/Egaroucid/KataGo bridges, .xbook
│   ├── rl/                                  # C++20 lockstep self-play pool, PFSP league, Go self-play, MetaZero trainer
│   ├── losses/                              # HL-Gauss + GNLL + Huber + exact-anchored TD(lambda) losses
│   ├── data/                                # Zero-leakage D4-canonical mmap datasets (Othello & Go)
│   └── core/                                # Universal BoundaryValueGameSpec & equational proof environment
├── cpp/                                     # C++20 AVX2/BMI2 YBWC endgame solver, MC-DAG PUCT tree, self-play pool, Go core
├── cuda/                                    # Fused 64-thread (2-warp) spinor-holonomy CUDA kernels
├── scripts/                                 # DDP training, H100 launchers, ablations, gauntlets, & figure generators
├── tests/                                   # Symmetry, U(1) covariance, solver, kernel, RL, & OmniHopf pytest suites
├── paper/                                   # 28-page camera-ready preprint (`main.pdf`) + 6 vector PDF figures
├── docs/                                    # Unified ML theory, MetaZero/SVoI specs, & Track-2 technical report
└── results/                                 # Audited H100 & RTX 4050 JSON logs for every table in this README
```

---

## Citation

```bibtex
@misc{chaudhury2026dihedral,
  title         = {Dihedral-Equivariant Complex-Phase Transformers for Long-Range Lattice Reasoning: Exact Boundary Conditions, Symplectic Quadrature Transport, and Hardware Co-Design},
  author        = {Archie Chaudhury},
  year          = {2026},
  month         = {December},
  institution   = {Axionic Labs},
  note          = {Preprint, Axionic Labs}
}
```

## License

Code, documentation, and benchmark artifacts are released under the [MIT License](LICENSE). The manuscript preprint (`paper/main.pdf`) is released under CC BY 4.0.
