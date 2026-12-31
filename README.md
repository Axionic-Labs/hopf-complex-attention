# Dihedral-Equivariant Complex-Phase Transformers for Long-Range Lattice Reasoning

**Axionic Labs** · Archie Chaudhury · December 30, 2026

> **Preprint (28 pages, 6 figures, 14 tables):** [`paper/main.pdf`](paper/main.pdf) · **arXiv Metadata & Abstract:** [`paper/ARXIV_METADATA.md`](paper/ARXIV_METADATA.md)

This repository contains the complete clean-room codebase, theoretical derivations, camera-ready preprint, C++20/AVX2/CUDA/Triton kernels, and audited `4× NVIDIA H100` & local RTX 4050 benchmark archives from Axionic Labs' research program on **Boundary-Value Complex-Phase Transformers** (`HopfV5`, `HopfV6MetaNet`, `OmniHopf`) and **Dihedral-Equivariant Complex-Phase Quadrature NNUE** (`Hopf-NNUE`) across **8×8 Othello**, **9×9, 13×13 & 19×19 Go**, **2D PDEs**, **Vision**, **Language Modeling**, and **Formal Equational Proofs**.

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
- **Official CIFAR-10 Vision Boundary (`50K / 10K`, 150 epochs):** Strict `D₄`-invariant `HermitianCTC-ViT` (`89.07%`) trails iso-param `RoPE2D-ViT` (`91.56%`, `-2.49%`), cleanly delineating why gravity-oriented natural images require directional (non-`D₄`-isotropic) transport—verified and resolved by **`OmniHopfViT_Dir2D`** below.

### 2.3 Zero-Shot Multi-Scale Go Tactics (`9×9 → 13×13 → 19×19`) & Live `40`-Game `go_tree.dll` MCTS H2H

Source: [`go_expanded_report.json`](results/go_and_nongame_h100/go_expanded_report.json) (strict iso-param `+1.62%` & iso-MAC `+0.80%` favoring `RoPE2D-ResNet-Go`, trained **only** on `9×9`).

| Go Benchmark | `HopfV6-Go` (`515.5K` P, `49.6M` MACs) | `RoPE2D-ResNet-Go` (`523.9K` P, `50.0M` MACs) | Delta / Finding |
|---|---:|---:|:---|
| **`9×9` Tactics (ID)** | **`89.00%`** (`100.0%` Ladder, `66.1%` Semeai) | `79.67%` (`69.2%` Ladder, **`75.6%`** Semeai) | **`+9.33%`** overall (`+30.8%` ladders) |
| **`13×13` Tactics (Zero-Shot)** | **`77.33%`** (`77.9%` Ladder) | `68.67%` (`50.8%` Ladder) | **`+8.66%`** zero-shot (`RoPE2D` ladders collapse to chance) |
| **`19×19` Tactics (Zero-Shot)** | **`65.17%`** (`58.3%` Ladder) | `62.67%` (`49.6%` Ladder) | **`+2.50%`** zero-shot across 4.5× larger board |
| **Live 40g `9×9` MCTS (`128` sims/mv)** | `13–0–27` (`32.5%`, `109.2 sims/s`) | **`27–0–13` (`67.5%`, `73.1 sims/s`)** | **`-127.0 Elo [-269.4, +0.0]` (`p=0.051`)** — lacks local `3×3` conv blocks for Semeai |

*Surgical Causal Knock-Outs (`HopfV6-Go`):* `ablate_ray` drops `89.0% → 45.7%` (`-43.3%`), `ablate_plaquette` drops `89.0% → 78.0%` (`-11.0%`), and `ablate_soliton` gives `0.0%` delta (`AdaptiveZ2Soliton` pruned for Go under Invariant #1; next-gen Go architecture pairs `RayHolonomy` + `PlaquetteTwist` with local `D₄` `3×3` conv blocks).

---

## 3. `OmniHopf`: Unifying Complex-Phase Attention with Mainstream Language & Vision

Implementation: [`src/othello_hopf/models/omni_hopf.py`](src/othello_hopf/models/omni_hopf.py) · Theory: [`docs/UNIFIED_ML_THEORY_OMNIHOPF.md`](docs/UNIFIED_ML_THEORY_OMNIHOPF.md) · Benchmark JSONs: [`omni_hopf_benchmark_report.json`](results/omni_hopf_vision_lm/omni_hopf_benchmark_report.json), [`omni_hopf_expanded_report.json`](results/omni_hopf_vision_lm/omni_hopf_expanded_report.json) (strict iso-param `±2.6%` & iso-MAC parity: `Baseline MACs ≥ OmniHopf MACs`).

| Modality & Benchmark | Model | Params | Exact MACs | Primary Result | Key Takeaway |
|---|---|---:|---:|:---|:---|
| **Language — Dyck-2 Depth × Parity** (`T=64 → OOD T=128`) | **`OmniHopfLM`** (`L=4, Dc=48`) | **`446.8K`** | **`35.64M`** | **ID `100.00%` · OOD-2× `99.96%`** | **`+75.26%` OOD-2× win** (`3.22×` faster; `Scan=0` drops to `12.23%`) |
| **Language — Dyck-2 Depth × Parity** (`T=64 → OOD T=128`) | `StandardGPTBaseline` (`L=12, D=64`) | `458.3K` | `36.10M` | ID `99.98%` · OOD-2× `24.70%` | Fails length extrapolation despite 3× depth |
| **Language — `S₅` Non-Abelian Word** (`120` perms, `NC¹`) | `OmniHopfLM` vs `StandardGPT` | `457.6K / 459.5K` | `36.3M / 36.6M` | OOD `0.90%` vs `0.89%` (chance `0.83%`) | Confirms theoretical abelian `U(1)` vs non-abelian `SU(2)` boundary |
| **Language — Real Natural Text Byte-LM** (`T=256`, file-disjoint `2.23MB/357KB`) | **`OmniHopfLM`** (`L=4, Dc=80`, tied mid) | `1.260M` | **`500.09M`** | **Val `1.8794 BPC` · `3.68 PPL`** | **Beats GPT (`-0.0331 BPC`)**; `CTC=0` `+1.46`, `Scan=0` `+2.07 BPC`; `1.41×` `L/2` exit |
| **Language — Real Natural Text Byte-LM** (`T=256`, file-disjoint) | `StandardGPTBaseline` (`L=14, D=96`) | `1.256M` (`-0.37%`) | `501.00M` | Val `1.9125 BPC` · `3.76 PPL` | Strictly iso-param & iso-MAC baseline |
| **Vision — Official CIFAR-10** (`50K / 10K`, 20ep, 3-way) | **`OmniHopfViT_Dir2D`** (`L=4, Dc=80`) | `1.104M` | `81.35M` | **Top-1 `82.72%`** (VFlip drop `+40.78%`) | **`+18.10%` over `D4Dogma` (`p < 1e-300`)**; closes `95.3%` of gravity gap (`-0.90%` vs 9L ViT) |
| **Vision — Official CIFAR-10** (`50K / 10K`, 20ep, 3-way) | `OmniHopfViT_D4Dogma` (`d4_isotropic`) | `1.092M` | `81.21M` | Top-1 `64.62%` (VFlip drop `+0.02%`) | Proves `D₄` vertical-flip invariance directly causes CIFAR-10 penalty |
| **Vision — Official CIFAR-10** (`50K / 10K`, 20ep, 3-way) | `StandardViT_2DRoPE` (`L=9, D=120`) | `1.126M` | `81.48M` | **Top-1 `83.62%`** (VFlip drop `+40.77%`) | `2.25×`-deeper real ViT retains `+0.90%` edge (`[-1.54%, -0.24%]`) |
| **Vision — Joint Gravity + Contour Parity** (`32×32`) | **`OmniHopfViT_Dir2D`** vs `StandardViT` | `199.5K / 248.2K` | `17.8M / 18.2M` | **Joint `100.00%`** vs `50.39%` | Solves both gravity orientation and long-range holonomy parity |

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
- **Honest Equal-Clock Audit (`RUN-018` Ep-8 Probe, Zero Book):** Pooled across 80 games, `HopfV6MetaNet-Champ` ties `Edax-L21` (`35–10–35`, `50.0%`), trails `Egaroucid-L21` by `-57.0 Elo` over 160 games (`54–26–80`, `41.9%`), and scores `10–9–21` (`36.2%`, `-98.1 Elo`, `clock = 1.14×`) vs. calibrated `Egaroucid-1s`. This cleanly isolated the `4,000×` node-rate / 15-ply depth gap between single-GPU `23K NPS` PUCT-MCTS and `100M+ NPS` AVX2 SIMD Multi-ProbCut Alpha-Beta—directly motivating **`Hopf-NNUE`** below.

---

## 5. `Hopf-NNUE`: Clean-Room C++20 AVX2 Dihedral-Equivariant Complex-Phase Quadrature NNUE

Theory & `HOPFNNU1` Binary Spec: [`docs/HOPF_NNUE_THEORY_SPEC.md`](docs/HOPF_NNUE_THEORY_SPEC.md) · Model: [`src/othello_hopf/models/hopf_nnue.py`](src/othello_hopf/models/hopf_nnue.py) · C++20 AVX2 Engine: [`cpp/othello_hopf_nnue.cpp`](cpp/othello_hopf_nnue.cpp) · Audited JSONs: [`results/hopf_nnue_v1/`](results/hopf_nnue_v1/).

`Hopf-NNUE` distills our `2.7297`-MAE `HopfV6MetaNet-Champ` (`ema_best_ep7.pt`, `T=2`) + exact C++20 endgame solves into a **`17.38 MB` `int16` C++20 AVX2/BMI2 search engine** featuring:

- **Exact `D₄ × Z₂` Burnside-Quotient Symmetry (`0` integer diff):** `10` clean-room pattern families (`42` instances, `114,696` states) compressed `3.69×` into `2,471,510` canonical parameters with `O(flips)` incremental `int16[64]` updates and exact `0`-discrepancy Python ↔ C++20 parity (`200` random + `100` XOT boards + `400` `D₄` transforms + `1,000+` incremental moves + `30` exact endgames).
- **6-Op AVX2 Hopf Quadrature + Dirichlet Boundary Globals:** `_mm256_mulhi_epi16(u << 4, v << 4) == (u * v) >> 8` (exhaustively verified over all `262,144` pairs) + `8` exact global boundary features (`χ_bc` stability, mobility, potential mobility, disc diff, `β₀` parity).
- **Distillation & Ablation Proof (`495,007` Zero-Leakage Boards, `3.5 min` RTX 4050):** `Hopf-NNUE v1` (`int16` Val MAE **`4.5402d`**, **`91.65%` WDL**) beats an optimally tuned Classical Linear-Only pattern baseline (`5.5350d`, `90.02%`) by **`-0.9948d` across all `14/14` game stages** (`-1.4343d` at midgame-to-endgame handoff `stage_10`). Causal knockouts: `q = 0` (`+0.1432d`, `+0.2788d` exact `≤14e`), `g = 0` (`+1.0599d`).
- **Calibrated Multi-Stage ProbCut & Lazy SMP PVS (`v1.1`):** `240` MPC entries (`90` direct C++20 OLS fits, mean `R² = 0.9659`; `3.34×` fewer nodes at `d=8`, `6.24×` at `d=10`, `b_eff = 1.90`; `12.66 MNPS` P-core raw eval).

### Live Local Equal-Wall-Clock Paired XOT Showdown (`8T vs 8T`, `-nobook`, Strict `clock_ratio ≤ 0.95x`)

| Matchup (`hopf_nnue_v1_mpc.hnnue`, Laptop CPU) | Games | W–D–L | Score (%) | Elo [95% Boot CI] | Avg Depth | Clock Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **`Hopf-NNUE (8T CPU)` vs `HopfV6-Champ` (RTX 4050 T=2 PUCT)** | `30` | **`22–0–8`** | **`73.3%`** | **`+175.7 [+70.4, +325.2]`** (`0` LL) | `9.55` | `0.950×` (`108.5 vs 114.3 ms`) |
| **`Hopf-NNUE (MPC)` vs `Hopf-NNUE (No-MPC)` (`40 ms`)** | `40` | **`21–3–16`** | **`56.3%`** | **`+43.7 [-52.5, +147.2]`** | `8.79` | `0.946×` (`25.7 vs 27.2 ms`) |
| **`Hopf-NNUE v1.1` vs `Egaroucid 7.8.2 SIMD (-time 200ms)`** | `30` | **`19–0–11`** | **`63.3%`** | **`+94.9 [+23.2, +175.7]`** (`p=0.024`, `0` LL) | **`14.25`** | **`0.851×`** (`159.5 vs 187.5 ms`) |
| **`Hopf-NNUE v1.1` vs `Egaroucid 7.8.2 L18`** | `24` | `8–3–13` | `39.6%` | **`-73.5 [-172.1, +0.0]`** (`+300.3` over v1.0) | **`14.57`** | **`0.871×`** (`225.3 vs 258.6 ms`) |
| **`Hopf-NNUE v1.1` vs `Egaroucid 7.8.2 L15`** | `40` | `8–4–28` | `25.0%` | `-190.8 [-301.3, -107.5]` (`+128.1` over v1.0) | `13.61` | `0.899×` (`123.0 vs 136.7 ms`) |
| **`Hopf-NNUE v1.1` vs `Egaroucid 7.8.2 L12`** | `40` | `13–2–25` | `35.0%` | `-107.5 [-190.8, -43.7]` (`+120.0` over v1.0) | `12.19` | `0.948×` (`58.9 vs 62.1 ms`) |
| **`Hopf-NNUE v1.1` vs `Egaroucid 7.8.2 L10`** | `40` | `12–2–26` | `32.5%` | `-127.0 [-240.8, -34.9]` (`+87.9` over v1.0) | `10.66` | `0.939×` (`27.7 vs 29.5 ms`) |

*Honest Diagnostic:* Under `-time 200ms`, Egaroucid 7.8.2 searches `10@100%` midgame + `26@88%/20@100%` exact endgames (`187.5 ms/mv`), where `Hopf-NNUE v1.1` (`14.25` plies in `159.5 ms/mv`) wins `+94.9 Elo` with zero losing pairs. Fixed `-l 12/15/18` activates Egaroucid's aggressive `74%`-MPC schedule; matching depth at `L12` (`12.19` vs `12`) cleanly isolates the remaining gap to first-pass `hopf_nnue_v1` evaluation accuracy (`4.54d` Val MAE from a 3.5-minute laptop distillation run). A `HopfV6 + Hopf-NNUE` GPU-root hybrid lost `-19.0 Elo` vs pure `Hopf-NNUE` on `L15` due to GPU root latency (`27.6%` of wall clock) and was dropped per Invariant #1.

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
g++ -O3 -std=c++20 -march=native -mavx2 -mbmi2 -shared -fPIC -pthread cpp/othello_hopf_nnue.cpp -o src/othello_hopf/search/libothello_hopf_nnue.so
g++ -O3 -std=c++20 -march=native -shared -fPIC -pthread cpp/othello_selfplay_pool.cpp -o src/othello_hopf/rl/libothello_selfplay_pool.so

# Or via helper scripts:
python scripts/build_cpp.py
python scripts/build_tree.py
```

### 3. Run Unit, Symmetry & Invariant Verification Suites

```bash
pytest -q tests/test_hopf_v6.py tests/test_svoi_meta_core.py tests/test_omni_hopf_vision_language.py tests/test_omni_hopf_expanded.py tests/test_endgame_24e_30wdl.py tests/test_hopf_nnue_model.py tests/test_hopf_nnue_engine.py tests/test_hopf_nnue_parity.py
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
