# arXiv Submission Metadata & Upload Checklist

Ready-to-paste fields for **https://arxiv.org/submit** (`arxiv_submission.tar.gz`).

---

## 1. Stamped Author & Date Metadata
Already embedded in `main.tex` and `arxiv_submission.tar.gz`:
- **Author:** `Archie Chaudhury`
- **Affiliation:** `Axionic Labs`
- **Date:** `December 30, 2026`

---

## 2. Copy-Paste arXiv Form Fields

### Title
```text
Dihedral-Equivariant Complex-Phase Transformers for Long-Range Lattice Reasoning: Exact Boundary Conditions, Symplectic Quadrature Transport, and Hardware Co-Design
```

### Categories
- **Primary Category:** `cs.LG` (Machine Learning)
- **Cross-List Categories:** `cs.AI` (Artificial Intelligence), `cs.NE` (Neural and Evolutionary Computing) *(optional: `math-ph` only if desired; `cs.LG` + `cs.AI` is the cleanest primary/secondary pair for NeurIPS/ICLR/NMI reviewers)*

### Comments
```text
28 pages, 6 figures, 14 tables. Full reproducibility specifications, hyperparameters, and O(N^2) hardware scaling analysis in Appendices A-D.
```

### License
- **Recommended:** `CC BY 4.0` (standard for NeurIPS/ICLR/Nature Machine Intelligence preprints)

### Abstract (arXiv Plain-Text + MathJax Ready — Strictly `< 1,920` Characters!)
```text
Convolutional ResNets and real-vector Transformers face two structural ceilings on long-range 2D lattice reasoning: 3x3 convolutions require Omega(N) depth for occlusion or parity chains across an NxN grid, while real Softmax attention confines heads to the real convex hull (lacking symplectic quadrature rotation, Im(W_ij) != 0) and 2D-RoPE breaks exact dihedral symmetry (D_4).

We formulate lattice reasoning as a discrete Boundary-Value Field uniting exact Dirichlet stability boundaries (chi^bc), Betti-0/1 homology, ceil(log_2 N)-step Kogge-Stone ray holonomy with D_4-equivariant E x E -> A_1 contraction, chiral perimeter inflow, and TensorCore-native Hermitian CTC complex-phase attention. Guided by a 10-operator accuracy-per-MAC audit, we distill a globally U(1)-covariant, D_4-equivariant architecture (HopfV5) with formal O(log N) vs. Omega(N) depth and SO(2) convex-hull separations, paired with Hopper Triton 3.8 forward/Flash-backward kernels, C++20 arena PUCT-MCTS, and an 8-thread YBWC solver (62-104 MNPS).

Across 3-seed 123K Othello benchmarks and an iso-FLOP one-factor ladder (incl. 8x TTA), HopfV5 sweeps MAE, WDL, and Policy@1 with float32-exact D_4 equivariance (6.7e-8). Scaled to 26.95M zero-leakage Egaroucid positions on 4x H100, HopfV5-XL (1.75M params) beats 3.08x-larger, +42.5%-MAC VanillaRoPE-XL at Epoch 1 (-0.158d L17, +2.90% Policy@1), beats Edax 4.7 L15 (+107.5 Elo) and L18 (+88.7 Elo), ties Edax L21 (-11.6 Elo), and edges Egaroucid 7.x L15 (+34.9 Elo; pure-neural 0-empty matches L15 at equal time). Norm-preserving causal knock-outs confirm quadrature transport drives accuracy (86.1%-95.0% retention, p < 10^-270). Cross-domain tests verify 100% 19x19 Go ladders (vs. 54.9%-66.0% 2D-RoPE), #1 Score MAE on 250K/40K KataGo 9x9 Go (1.927 pts, p = 1.33e-3), and 100% 16x16 SignedRayParity2D, while 2D Darcy PDE and CIFAR-10 delineate domain boundaries.
```

---

## 3. Contents of `arxiv_submission.tar.gz`
- `main.tex` — arXiv root manuscript (`\pdfoutput=1`, pure 7-bit ASCII, `inputenc`/`fontenc`, clean `figures/*.pdf` paths)
- `appendices.tex` — Reproducibility Appendices A–D
- `main.bbl` — Pre-compiled BibTeX bibliography (all 46 cited references; verified standalone compilation with zero `.bib` needed)
- `figures/fig1_hopfv5_architecture.pdf` … `figures/fig6_wilson_soliton_localization.pdf` — All 6 PDF 1.4 vector figures

## 4. 5-Step arXiv Upload Flow
1. Go to **https://arxiv.org/submit** $\to$ **Start New Submission** (`cs.LG` primary, `cs.AI` secondary, `CC BY 4.0`).
2. Upload **`docs/arxiv_submission/arxiv_submission.tar.gz`**.
3. Click **Process Files** — AutoTeX detects `\pdfoutput=1` and `main.tex` + `main.bbl` and builds the PDF automatically.
4. Click **View PDF** to inspect all 28 pages (figures, tables, equations, references).
5. Paste the Title, Abstract, and Comments from Section 2 above and click **Submit Article**!
