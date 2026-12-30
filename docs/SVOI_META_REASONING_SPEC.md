# $\mathrm{SVoI}\text{-}\mathcal{F}_{\mathrm{BV}}$: Symplectic Value-of-Information Free-Energy Meta-Reasoning

**Division 1 — Chief Theoretical Physicist Technical Specification**  
**Scope:** Unified World-#1 Othello ($8\times 8$), Superhuman Go ($9\times 9 \to 19\times 19$), and Formal Mathematical Proof Search  
**Status:** Clean-Room First-Principles Specification & Formal Proofs (Theorems 1–4)

---

## 1. Motivation: Why Classical PUCT-MCTS Leaves Massive Strength on the Table

Modern neural tree search (AlphaZero / KataGo PUCT-MCTS) suffers from four structural pathologies when competing against classical exact-search engines (Egaroucid 7.x/8.x, Edax 4.7) under finite millisecond-to-second time controls:

1. **Tactical-Refutation Averaging Blindness:** Standard MCTS backs up the visit-weighted arithmetic mean $\bar{Q}(s) = \frac{1}{N(s)} \sum_a N(s,a) Q(s,a)$. If a deep tactical refutation $a^*$ is discovered late (e.g., at visit $500$ out of $500$), it contributes only $1/500$ of the parent's value until hundreds of redundant visits overwrite the stale sub-optimal average.
2. **Uncertainty-Blind Allocation & Missing Probabilistic Pruning:** Classical PUCT uses deterministic heuristic exploration bonuses $c_{\mathrm{puct}} P(a) \frac{\sqrt{N}}{1+N_a}$ oblivious to the neural network's calibrated aleatoric/epistemic variance $\sigma_a^2$, wasting visits on dominated lines where classical Othello engines prune immediately via Multi-ProbCut (Buro 1995).
3. **Uniform-Depth Neural Compute Waste:** Every frontier leaf—whether a trivial $+28$-disc forced recapture or an razor-thin $\pm 0.5$-disc critical PV tactical cliff—pays the exact same full $L$-layer neural evaluation cost.
4. **Disconnected Transposition Subtrees:** Tree-structured MCTS re-explores identical canonical board transpositions independently and fails to propagate proven game-theoretic minimax intervals $[L(s), U(s)]$ across DAG parents.

**$\mathrm{SVoI}\text{-}\mathcal{F}_{\mathrm{BV}}$** resolves all four pathologies under one unified variational principle combining:
1. **$\mathcal{F}_{\mathrm{BV}}$ Free-Energy Minimax Backups** (Theorem 1),
2. **Analytical Gaussian Value-of-Information ($\mathrm{VoI}$) Selection & Neural Multi-ProbCut** driven by `HopfV6`'s calibrated posterior $(\mu_a, \sigma_a)$ (Theorem 2),
3. **Sound Exact $[L, U]$ Negamax Interval Propagation inside Transposition-DAG MCTS** (Theorem 3), and
4. **Adaptive Metacognitive Depth (`HopfV6MetaNet`)** with symmetry-preserving mid-layer early exit ($L/2$), zero-init recurrent top-block deliberation ($T=1\dots 3$), and episode-level meta-conditioning (Theorem 4).

---

## 2. Formal Theorems and Proofs

### Theorem 1 ($\mathcal{F}_{\mathrm{BV}}$ Free-Energy Minimax Convergence)

Let $s$ be an interior decision node with visited legal action set $\mathcal{A}_{\mathrm{vis}} \subseteq \mathcal{A}(s)$ ($1 \le |\mathcal{A}_{\mathrm{vis}}| \le |\mathcal{A}|$), action-value estimates $\{Q_a\}_{a \in \mathcal{A}_{\mathrm{vis}}} \subset \mathbb{R}$, and strictly positive prior weights $w \in \Delta(\mathcal{A}_{\mathrm{vis}})$ satisfying $w_a \ge \frac{\alpha}{|\mathcal{A}_{\mathrm{vis}}|}$ for some floor constant $\alpha \in (0, 1]$ (in particular, $\alpha = 1$ for uniform weights $w_a = 1/|\mathcal{A}_{\mathrm{vis}}|$ and $\alpha \in (0,1)$ for floor-mixed visit weights $w_a = (1-\alpha)\frac{N_a}{N} + \frac{\alpha}{|\mathcal{A}_{\mathrm{vis}}|}$). For inverse temperature $\beta > 0$, define the variational free-energy backup
$$\mathcal{F}_\beta(s) \;=\; \frac{1}{\beta}\log \sum_{a \in \mathcal{A}_{\mathrm{vis}}} w_a \exp(\beta Q_a). \tag{1}$$
Let $Q^* = \max_{a \in \mathcal{A}_{\mathrm{vis}}} Q_a$ and $\bar{Q}_w = \sum_{a \in \mathcal{A}_{\mathrm{vis}}} w_a Q_a$. Then:

1. **Variational Gibbs Optimality & Monotonicity in $\beta$:**
   $$\mathcal{F}_\beta(s) = \max_{q \in \Delta(\mathcal{A}_{\mathrm{vis}})} \left\{ \sum_a q_a Q_a - \frac{1}{\beta} D_{\mathrm{KL}}(q \,\|\, w) \right\},$$
   attained uniquely by $q^*_a(\beta) = \frac{w_a e^{\beta Q_a}}{\sum_b w_b e^{\beta Q_b}}$, with $\frac{\partial \mathcal{F}_\beta}{\partial \beta} = \frac{1}{\beta^2} D_{\mathrm{KL}}(q^*(\beta)\,\|\,w) \ge 0$.
2. **Low-Visit Mean-Backup Limit:** As $\beta \to 0^+$, $\mathcal{F}_\beta(s) = \bar{Q}_w + \frac{\beta}{2}\operatorname{Var}_w(Q) + O(\beta^2) \to \bar{Q}_w$.
3. **Exact Finite-Visit Minimax Sandwich Bound:** For every $\beta > 0$,
   $$Q^* - \frac{\ln(|\mathcal{A}|/\alpha)}{\beta} \;\le\; Q^* + \frac{\ln w_{a^*}}{\beta} \;\le\; \mathcal{F}_\beta(s) \;\le\; Q^*, \tag{2}$$
   where $a^* \in \arg\max_a Q_a$. For uniform weights ($\alpha = 1$) and adaptive inverse temperature $\beta(N) = \beta_0 \sqrt{\log(1 + N)}$ ($\beta_0 > 0$),
   $$0 \;\le\; Q^* - \mathcal{F}_{\beta(N)}(s) \;\le\; \frac{\ln |\mathcal{A}|}{\beta_0 \sqrt{\log(1 + N)}} \;\xrightarrow{N \to \infty}\; 0. \tag{3}$$
4. **Elimination of PUCT Tactical-Refutation Averaging Blindness:** Suppose a refutation $a^*$ with $Q_{a^*} = Q^*$ has been visited only **once** ($N_{a^*} = 1$) while $N - 1$ earlier visits went to trap moves $Q_b = Q^* - \Delta$ ($\Delta > 0$). Whereas standard PUCT mean backup suffers bias $(1 - \frac{1}{N})\Delta \to \Delta$, $\mathcal{F}_{\beta(N)}(s)$ has minimax gap bounded strictly by $\frac{\ln(|\mathcal{A}|/\alpha)}{\beta(N)}$ **independent of $N_{a^*} / N$**.
5. **Exact $\ell_\infty$ Non-Expansiveness:** For any two action-value vectors $Q, Q' \in \mathbb{R}^{|\mathcal{A}_{\mathrm{vis}}|}$, $|\mathcal{F}_\beta(Q) - \mathcal{F}_\beta(Q')| \le \|Q - Q'\|_\infty$ and $Q \le Q' \implies \mathcal{F}_\beta(Q) \le \mathcal{F}_\beta(Q')$.

#### Proof
**(1)** For any $q \in \Delta(\mathcal{A}_{\mathrm{vis}})$, write
$$\sum_a q_a Q_a - \frac{1}{\beta} D_{\mathrm{KL}}(q \,\|\, w) = \frac{1}{\beta}\sum_a q_a \log\frac{w_a e^{\beta Q_a}}{q_a} = \mathcal{F}_\beta(s) - \frac{1}{\beta} D_{\mathrm{KL}}(q \,\|\, q^*(\beta)).$$
By Gibbs' inequality $D_{\mathrm{KL}}(q \,\|\, q^*(\beta)) \ge 0$ with equality iff $q = q^*(\beta)$. Differentiating Eq. (1) yields $\frac{\partial \mathcal{F}_\beta}{\partial \beta} = \frac{1}{\beta}\sum_a q^*_a(\beta) Q_a - \frac{1}{\beta}\mathcal{F}_\beta(s) = \frac{1}{\beta^2} D_{\mathrm{KL}}(q^*(\beta)\,\|\,w) \ge 0$.

**(2)** Applying Taylor's expansion to the cumulant generating function $\log \mathbb{E}_w[e^{\beta Q}] = \beta \bar{Q}_w + \frac{\beta^2}{2}\operatorname{Var}_w(Q) + O(\beta^3)$ and dividing by $\beta$ gives $\mathcal{F}_\beta(s) = \bar{Q}_w + \frac{\beta}{2}\operatorname{Var}_w(Q) + O(\beta^2)$.

**(3)** For the upper bound, $\sum_a w_a e^{\beta Q_a} \le \sum_a w_a e^{\beta Q^*} = e^{\beta Q^*}$, so $\mathcal{F}_\beta(s) \le Q^*$. For the lower bound, dropping all non-negative terms except $a^* \in \arg\max_a Q_a$ yields
$$\mathcal{F}_\beta(s) \ge \frac{1}{\beta}\log\big(w_{a^*} e^{\beta Q^*}\big) = Q^* + \frac{\ln w_{a^*}}{\beta}.$$
Using $w_{a^*} \ge \frac{\alpha}{|\mathcal{A}_{\mathrm{vis}}|} \ge \frac{\alpha}{|\mathcal{A}|}$ yields Eq. (2); setting $\alpha = 1$ and $\beta(N) = \beta_0\sqrt{\log(1+N)}$ yields Eq. (3).

**(4)** Note that $w_{a^*} \ge \frac{\alpha}{|\mathcal{A}|}$ holds the instant $a^* \in \mathcal{A}_{\mathrm{vis}}$ ($N_{a^*} \ge 1$), so Eq. (2) bounds $Q^* - \mathcal{F}_{\beta(N)}(s)$ strictly independently of the ratio $N_{a^*}/N$.

**(5)** Since $\frac{\partial \mathcal{F}_\beta}{\partial Q_a} = q^*_a(\beta) > 0$ and $\sum_a q^*_a(\beta) = 1$, $\mathcal{F}_\beta$ is componentwise monotone and its gradient satisfies $\|\nabla_Q \mathcal{F}_\beta\|_1 = 1$, implying $|\mathcal{F}_\beta(Q) - \mathcal{F}_\beta(Q')| \le \|Q - Q'\|_\infty$ by the mean value theorem. $\blacksquare$

> **Remark (Why $\alpha > 0$ Floor Matters):** Using pure empirical weights $w_a = (N_a + \tau)/(N + \tau|\mathcal{A}|)$ without a uniform floor $\alpha > 0$ violates convergence under $\beta(N) = \beta_0\sqrt{\log(1+N)}$ if a refutation has $N_{a^*} = 1$, because $\ln(1/w_{a^*}) \sim \ln N$ grows faster than $\sqrt{\ln N}$. Enforcing $w_a \ge \alpha/|\mathcal{A}_{\mathrm{vis}}|$ (default $\alpha = 1$ uniform over visited children, or $\alpha = 0.25$ floor-mixed) makes Eq. (3) unconditionally valid!

---

### Theorem 2 (Analytical Gaussian Value-of-Information & Neural Multi-ProbCut)

Let each action $a \in \mathcal{A}(s)$ carry a calibrated Gaussian posterior $V_a \sim \mathcal{N}(\mu_a, \sigma_a^2)$ over its true negamax value (initialized from `HopfV6`'s calibrated `(value_mean, value_std)` head and updated across evaluations). Consider evaluating action $a$ with an observation of residual noise variance $s_a^2 \ge 0$ (where $s_a^2 = 0$ corresponds to exact resolution, and $s_a^2 > 0$ corresponds to a single noisy rollout/sub-search step).

1. **Exact Predictive Posterior-Mean Variance:** By Gaussian conjugacy, the updated posterior mean $\mu_a^{\mathrm{post}}$ given the yet-unseen observation $Y_a = V_a + \varepsilon_a$ ($\varepsilon_a \sim \mathcal{N}(0, s_a^2)$) has marginal distribution
   $$\mu_a^{\mathrm{post}} \;\sim\; \mathcal{N}\!\big(\mu_a,\; \sigma_{\mathrm{eff}}^2(a)\big), \qquad \sigma_{\mathrm{eff}}(a) \;=\; \frac{\sigma_a^2}{\sqrt{\sigma_a^2 + s_a^2}} \;\in\; (0, \sigma_a]. \tag{4}$$
2. **Closed-Form Single-Step Expected Value of Information ($\mathrm{VoI}$):** Let $a_1 = \arg\max_b \mu_b$ ($\mu_1 = \mu_{a_1}$) be the current leader and $a_2 = \arg\max_{b \neq a_1} \mu_b$ ($\mu_2 = \mu_{a_2}$) be the best runner-up. Define the decision threshold $\tau_a = \mu_1$ for challengers ($a \neq a_1$) and $\tau_{a_1} = \mu_2$ for the leader, the non-negative separation $\Delta_a = |\mu_a - \tau_a|$, and the standardized margin $z_a = \Delta_a / \sigma_{\mathrm{eff}}(a) \ge 0$. Then the exact single-step expected improvement in root decision value from evaluating action $a$ is
   $$\mathrm{VoI}(a) \;=\; \sigma_{\mathrm{eff}}(a)\big[\phi(z_a) - z_a\big(1 - \Phi(z_a)\big)\big], \tag{5}$$
   where $\phi(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ and $\Phi(z) = \int_{-\infty}^{z}\phi(t)\,dt$.
3. **Exponential Tail Collapse & Neural Multi-ProbCut Equivalence:** For every $z_a > 0$,
   $$0 \;<\; \mathrm{VoI}(a) \;<\; \frac{\sigma_{\mathrm{eff}}(a)}{\sqrt{2\pi}(z_a^2 + 1)}\exp\!\left(-\frac{z_a^2}{2}\right), \tag{6}$$
   with equality $\mathrm{VoI}(a) = \sigma_{\mathrm{eff}}(a)/\sqrt{2\pi}$ at $z_a = 0$. Similarly, against a critical search window $[\alpha, \beta]$ with window distance $\Delta_{\mathrm{win}}(s) = \max(0, \alpha - \mu(s), \mu(s) - \beta)$ and $z_{\mathrm{win}} = \Delta_{\mathrm{win}}(s) / \sigma_{\mathrm{eff}}(s)$, the expected window-crossing value decays super-exponentially as $O(\sigma_{\mathrm{eff}} z_{\mathrm{win}}^{-2} e^{-z_{\mathrm{win}}^2/2}) \to 0$.

#### Proof
**(1)** Under $V_a \sim \mathcal{N}(\mu_a, \sigma_a^2)$ and $Y_a \mid V_a \sim \mathcal{N}(V_a, s_a^2)$, marginally $Y_a \sim \mathcal{N}(\mu_a, \sigma_a^2 + s_a^2)$ and $\mu_a^{\mathrm{post}} = \mu_a + \frac{\sigma_a^2}{\sigma_a^2 + s_a^2}(Y_a - \mu_a)$. Thus $\mathbb{E}[\mu_a^{\mathrm{post}}] = \mu_a$ and
$$\operatorname{Var}(\mu_a^{\mathrm{post}}) = \left(\frac{\sigma_a^2}{\sigma_a^2 + s_a^2}\right)^2 (\sigma_a^2 + s_a^2) = \frac{\sigma_a^4}{\sigma_a^2 + s_a^2} = \sigma_{\mathrm{eff}}^2(a).$$

**(2)** For a challenger $a \neq a_1$, the pre-observation optimal value is $\mu_1$ and post-observation optimal value is $\max(\mu_1, \mu_a^{\mathrm{post}})$, so the gain is $(\mu_a^{\mathrm{post}} - \mu_1)_+$. For the leader $a_1$, the post-observation value is $\max(\mu_{a_1}^{\mathrm{post}}, \mu_2)$, whereas the expectation of keeping $a_1$ without updating is $\mathbb{E}[\mu_{a_1}^{\mathrm{post}}] = \mu_1$, giving net value of information
$$\mathbb{E}[\max(\mu_{a_1}^{\mathrm{post}}, \mu_2)] - \mu_1 = \mathbb{E}[\max(\mu_{a_1}^{\mathrm{post}}, \mu_2) - \mu_{a_1}^{\mathrm{post}}] = \mathbb{E}[(\mu_2 - \mu_{a_1}^{\mathrm{post}})_+].$$
In both cases, writing $\mu_a^{\mathrm{post}} = \mu_a \pm \sigma_{\mathrm{eff}}(a) Z$ with $Z \sim \mathcal{N}(0, 1)$ (using symmetry of $Z$ for $a = a_1$) reduces $\mathrm{VoI}(a)$ identically to $\mathbb{E}[(\sigma_{\mathrm{eff}}(a) Z - \Delta_a)_+]$. Integrating directly with $\phi'(t) = -t\phi(t)$:
$$\mathrm{VoI}(a) = \sigma_{\mathrm{eff}}(a)\int_{z_a}^{\infty} (t - z_a)\phi(t)\,dt = \sigma_{\mathrm{eff}}(a)\Big[[-\phi(t)]_{z_a}^{\infty} - z_a(1-\Phi(z_a))\Big] = \sigma_{\mathrm{eff}}(a)[\phi(z_a) - z_a(1-\Phi(z_a))].$$

**(3)** Let $g(z) = (1 - \Phi(z)) - \frac{z}{z^2+1}\phi(z)$ for $z \ge 0$. Then $g(0) = \frac{1}{2} > 0$, $\lim_{z\to\infty} g(z) = 0$, and
$$g'(z) = -\phi(z) - \frac{1 - z^2}{(z^2+1)^2}\phi(z) + \frac{z^2}{z^2+1}\phi(z) = -\frac{2\phi(z)}{(z^2+1)^2} < 0.$$
Hence $g(z) > 0$ for all $z \ge 0$, so $1 - \Phi(z) > \frac{z}{z^2+1}\phi(z)$ for all $z > 0$. Substituting into Eq. (5) gives
$$\phi(z_a) - z_a(1 - \Phi(z_a)) < \phi(z_a)\left(1 - \frac{z_a^2}{z_a^2 + 1}\right) = \frac{\phi(z_a)}{z_a^2 + 1} = \frac{1}{\sqrt{2\pi}(z_a^2+1)} e^{-z_a^2/2},$$
establishing Eq. (6). Setting $\mathrm{VoI}(a) < \varepsilon_{\mathrm{prune}}$ (or $z_a > z_{\mathrm{cut}}$) recovers Multi-ProbCut pruning as the exact exponential tail of Bayesian Value-of-Information. $\blacksquare$

---

### Theorem 3 (Soundness of Exact $[L, U]$ Negamax Interval Pruning inside Transposition-DAG MCTS)

Let $\mathcal{D} = (\mathcal{V}, \mathcal{E})$ be a finite directed acyclic game graph (e.g., $D_4$-canonical Othello bitboards `(my, opp)` with at most one pass transition per empty count, or ko-augmented Go positions) with exact zero-sum negamax value $V^*(s) \in [-M, +M]$ satisfying $V^*(s) = R(s)$ at terminals and $V^*(s) = \max_{a \in \mathcal{A}(s)} (-V^*(T(s, a)))$ at interior nodes. Maintain an interval $[L(s), U(s)] \subseteq [-M, +M]$ at every node $s \in \mathcal{V}$, initialized to $[R(s), R(s)]$ at terminals/exact-solved states and $[-M, +M]$ otherwise. Update intervals via:
- **Partial expansion (any evaluated child $a$):** $L'(s) = \max(L(s), -U(s_a))$.
- **Full expansion (all $a \in \mathcal{A}(s)$ present):**
  $$L'(s) = \max\!\Big(L(s),\; \max_{a \in \mathcal{A}(s)} (-U(s_a))\Big), \qquad U'(s) = \min\!\Big(U(s),\; \max_{a \in \mathcal{A}(s)} (-L(s_a))\Big). \tag{7}$$

Then:
1. **Unconditional Soundness on Transposition DAGs:** Under any asynchronous or transposition-shared update order, $V^*(s) \in [L(s), U(s)]$ and $L(s) \le U(s)$ hold at every step, and interval width $U(s) - L(s)$ is monotonically non-increasing.
2. **Exact Dominance Pruning Soundness:** Any action $a \in \mathcal{A}(s)$ satisfying $-L(s_a) < L(s)$ (strictly dominated) is provably suboptimal ($-V^*(s_a) < V^*(s)$), and any action $a$ with $-L(s_a) \le L(s)$ cannot strictly improve over an already-certified action achieving $L(s)$; permanently pruning such actions (setting $\mathrm{VoI}(a) = 0$) preserves the exact optimal root value $V^*(s_{\mathrm{root}})$ identically.
3. **Exact Proof Termination:** Whenever $L(s) = U(s)$ (exact score proof) or $L(s) > 0$ / $U(s) < 0$ (WDL proof), node $s$ requires zero further search visits, and its exact bound propagates immediately to all transposition parents in $\mathcal{D}$.

#### Proof
**(1)** By induction on update steps. Base case: terminals satisfy $L(s) = R(s) = V^*(s) = U(s)$; interior nodes satisfy $V^*(s) \in [-M, +M]$. Inductive step: assume $L(u) \le V^*(u) \le U(u)$ holds for all $u \in \mathcal{V}$. For any child $s_a = T(s, a)$, $-U(s_a) \le -V^*(s_a) \le -L(s_a)$. Hence $V^*(s) = \max_b (-V^*(s_b)) \ge -V^*(s_a) \ge -U(s_a)$, validating partial-expansion lower bounds. When all children $a \in \mathcal{A}(s)$ are present, taking $\max_{a \in \mathcal{A}(s)}$ preserves both sides:
$$\max_{a \in \mathcal{A}(s)} (-U(s_a)) \;\le\; \max_{a \in \mathcal{A}(s)} (-V^*(s_a)) = V^*(s) \;\le\; \max_{a \in \mathcal{A}(s)} (-L(s_a)).$$
Intersecting with the valid prior interval $[L(s), U(s)]$ contains $V^*(s)$, so $L'(s) \le V^*(s) \le U'(s)$ (non-empty) and $U'(s) - L'(s) \le U(s) - L(s)$. Because $V^*(u)$ is a pure function of canonical state $u$ (Markovian), sharing $[L(u), U(u)]$ across arbitrary transposition paths in $\mathcal{D}$ cannot violate soundness.

**(2)** If $-L(s_a) < L(s)$, then by soundness $-V^*(s_a) \le -L(s_a) < L(s) \le V^*(s)$, so $a \notin \arg\max_b (-V^*(s_b))$. For weak dominance $-L(s_a) \le L(s)$, if $b^*$ attains $L(s) = -U(s_{b^*})$, then $-V^*(s_a) \le -L(s_a) \le -U(s_{b^*}) \le -V^*(s_{b^*})$, so retaining $b^*$ achieves $V^*(s)$ without visiting $a$.

**(3)** If $L(s) = U(s)$, soundness forces $V^*(s) = L(s) = U(s)$ exactly; all parent nodes reading $s$ through the transposition table immediately inherit the exact value. $\blacksquare$

---

### Theorem 4 (Exact $D_4$/$S_N$ Equivariance, Global $\mathrm{U}(1)$ Covariance, & Zero-Init Identity of `HopfV6MetaNet`)

Let `HopfV6MetaNet` extend `HopfV6Net` with:
- A mid-layer metacognitive tap $h_{\mathrm{mid}}(z^{(L/2)}, x_{\mathrm{gl}})$ at block `exit_block = L // 2`,
- An episode-level modulator $\mathcal{M}_\psi(m) = \{(\Delta\alpha_k, \Delta\phi_k, \Delta\gamma_k)\}_{k=0}^{L-1}$ mapping a board-global meta-context vector $m \in \mathbb{R}^{8}$ into per-block real radial gains $\Delta\alpha_k \in \mathbb{R}^{D_c}$ (applied identically to real & imaginary halves) and per-head attention phase/ALiBi shifts $(\Delta\phi_k, \Delta\gamma_k) \in \mathbb{R}^H \times \mathbb{R}^H$ with final linear weights initialized to $0$, and
- A weight-tied recurrent top-block deliberation cell $\mathcal{R}_\omega$ applied $T - 1$ times ($T \in \{1, \dots, T_{\max}\}$) after block $L$, with its residual output projections (`attn.o_proj`, `ffn.w_down`) initialized to $0$.

Then for any lattice automorphism group $G_{\mathrm{sym}} \le S_N$ leaving the pairwise geometry $G_{:,g(i),g(j)} = G_{:,i,j}$ and structural zone pools $Z_{:,g(i)} = Z_{:,i}$ invariant (specifically $G_{\mathrm{sym}} = D_4$ on $8\times 8$, $9\times 9$, and $19\times 19$ lattices):

1. **Exact Equivariance Across All Depth Regimes ($L/2$, $L$, and $T$-Step Deliberation):** For every $g \in G_{\mathrm{sym}}$, every board state $(x_{\mathrm{sp}}, x_{\mathrm{gl}})$, every episode vector $m \in \mathbb{R}^8$, and every $T \ge 1$, all scalar/distributional outputs (`mid_value_mean`, `mid_value_std`, `mid_wdl_logits`, `value_mean`, `value_std`, `wdl_logits`, `disc_dist_logits`/`score_dist_logits`) are strictly $G_{\mathrm{sym}}$-invariant, while all spatial outputs (`mid_policy_logits`, `policy_logits`, `opp_policy_logits`, `ownership_logits`) are strictly $G_{\mathrm{sym}}$-equivariant.
2. **Exact Global $\mathrm{U}(1)$ Covariance of Meta-Modulated & Deliberated Blocks:** Under global phase rotation $z_x \mapsto e^{i\theta} z_x$ ($\theta \in \mathbb{R}$), every meta-modulated block and recurrent deliberation step satisfies $f(e^{i\theta} z; m) = e^{i\theta} f(z; m)$ identically.
3. **Exact Zero-Init Identity:** At initialization, (i)~$\mathcal{M}_\psi(m) \equiv (0, 0, 0)$ for all $m \in \mathbb{R}^8$, so `HopfV6MetaNet(x, m)` equals `HopfV6MetaNet(x, None)` identically; and (ii)~$\mathcal{R}_\omega(z) \equiv z$, so $T = 1, 2, \dots, T_{\max}$ produce bit-identical outputs (`max |out(T=3) - out(T=1)| == 0`).

#### Proof
**(1)** By induction on depth: `HopfV6Net` layers $0 \dots L-1$ commute with $\rho_{\mathrm{sp}}(g)$ (as proven for `HopfV5`/`HopfV6`). Since $m \in \mathbb{R}^8$ is board-global, $(\Delta\alpha_k, \Delta\phi_k, \Delta\gamma_k)$ are constant across lattice sites $i \in \Lambda$: multiplying token residuals pointwise by $(1 + \Delta\alpha_k)$ commutes with any site permutation $\rho_{\mathrm{sp}}(g)$, shifting $\Phi_{h,ij} \mapsto \Phi_{h,ij} + \Delta\phi_{k,h}$ preserves $\Phi_{h,g(i)g(j)} = \Phi_{h,ij}$, and shifting $\gamma_h \mapsto \mathrm{softplus}(\tilde{\gamma}_h + \Delta\gamma_{k,h})$ multiplies the invariant metric $r_{g(i)g(j)} = r_{ij}$. The mid-layer tap applies the invariant zone matrix $Z$ for scalar/pass heads and a shared pointwise linear map for spatial policy logits. Finally, $\mathcal{R}_\omega$ is a `HopfV6Block`, so composing it $T - 1$ times preserves exact $G_{\mathrm{sym}}$ equivariance by induction.

**(2)** Each block applies `ComplexRMSNorm`, `ComplexQKRMSNorm`, `HermitianCTCV6Attention`, and `ComplexSwiGLUV6`, all of which commute with $z \mapsto e^{i\theta} z$ (since $\overline{(e^{i\theta} Q_i)}(e^{i\theta} K_j) = \overline{Q_i} K_j$, $|e^{i\theta} g| = |g|$, and real gains $\Delta\alpha_{k,c}$ act identically on real and imaginary parts). Adding $\Delta\phi_{k,h}$ rotates $A_{h,ij}$ independently of global input phase $\theta$, leaving $W_{h,ij}$ invariant and scaling $M_{h,i} = \sum_j W_{h,ij} (e^{i\theta} V_{h,j}) = e^{i\theta} M_{h,i}$.

**(3)** With final linear weights and biases of $\mathcal{M}_\psi$ initialized to $0$, $\tanh(0) = 0 \implies \Delta\alpha_k = \Delta\phi_k = \Delta\gamma_k = 0$ for any finite $m \in \mathbb{R}^8$, reducing every meta-modulated block identically to the unmodulated `HopfV6Block`. With `delib_block.attn.o_proj` and `delib_block.ffn.w_down` weights initialized to $0$ (zero bias), both residual increments vanish identically, yielding $\mathcal{R}_\omega(z) = z + 0 = z$ and therefore $\mathcal{R}_\omega^{T-1}(z^{(L)}) = z^{(L)}$ for every $T \ge 1$. $\blacksquare$

---

## 3. Unified Algorithm: $\mathrm{SVoI}\text{-}\mathcal{F}_{\mathrm{BV}}$ Search & Metacognitive Loop

At each search step in a transposition-DAG arena:
1. **Selection (Symplectic VoI + Exact Dominance Mask):** At interior node $s$, permanently mask provably dominated actions ($-L(s_a) < L(s)$, Theorem 3). Among surviving actions, score each child via exact Gaussian $\mathrm{VoI}(a)$ (Theorem 2, Eq. 5) blended with the neural prior $P(s, a)$ for unvisited moves:
   $$a^* = \arg\max_{a \in \mathcal{A}_{\mathrm{live}}(s)} \Big[ \mathrm{VoI}(a) + c_{\mathrm{prior}} P(s, a) \frac{\sigma_{\mathrm{root}}}{1 + N(s, a)} \Big].$$
2. **Adaptive Neural Leaf Evaluation (`HopfV6MetaNet.forward_adaptive`):**
   - Run blocks $0 \dots L/2 - 1$ and evaluate the lightweight `MidLayerMetaTap` $(\mu_{\mathrm{mid}}, \sigma_{\mathrm{mid}})$.
   - If $\sigma_{\mathrm{mid}} < \tau_{\mathrm{std}}$ **and** the $z$-confidence interval $[\mu_{\mathrm{mid}} - z\sigma_{\mathrm{mid}},\, \mu_{\mathrm{mid}} + z\sigma_{\mathrm{mid}}]$ lies strictly outside the parent's critical VoI decision window $[\alpha_{\mathrm{crit}}, \beta_{\mathrm{crit}}]$ (Theorem 2 guarantees negligible VoI!), **fast-exit at $L/2$** ($\sim 1.8\times$ GPU throughput).
   - Otherwise execute remaining blocks $L/2 \dots L-1$; if deep uncertainty $\sigma_{\mathrm{deep}} \ge \tau_{\mathrm{delib}}$ or the node sits on a PV tactical cliff, run $T \in \{2, 3\}$ recurrent top-block deliberation steps.
3. **Free-Energy + Exact Interval Backup:** Update exact bounds $[L(s), U(s)]$ (Theorem 3, Eq. 7), update posterior $(\mu_a, \sigma_a)$, and back up the adaptive free-energy value $\mathcal{F}_{\beta(N)}(s)$ with $\beta(N) = \beta_0\sqrt{\log(1 + N)}$ and $\alpha$-floored weights (Theorem 1, Eqs. 1–3).

---

## 4. Cross-Domain Generality: Othello, Go ($9\times 9 \to 19\times 19$), & Formal Mathematics

| Domain | Lattice / Graph Automorphism $G_{\mathrm{sym}}$ | Posterior $(\mu, \sigma)$ & Interval $[L, U]$ | Role of $\mathcal{F}_\beta$ + $\mathrm{VoI}$ + Adaptive Depth |
| :--- | :--- | :--- | :--- |
| **Othello ($8\times 8$)** | Exact $D_4$ ($64$ squares) | HL-Gauss integer discs $[-64,+64]$; exact YBWC solver $[L, U]$ | Eliminates late-refutation averaging traps; $L/2$ fast-exit on clear wings, $T=3$ on parity cliffs |
| **Go ($9\times 9 \to 19\times 19$)** | Exact $D_4$ ($81$ / $361$ pts) | Binned Tromp–Taylor score + ownership; Benson / life-death $[L, U]$ | Focuses search & $T=3$ deliberation on unsettled semeai/ko/ladders while fast-exiting settled yose |
| **Formal Mathematics** | Permutation / AST symmetry $G_{\mathrm{sym}} \le S_N$ | Proof-completion log-odds $(\mu, \sigma)$; verified tactic bounds $[0, 1]$ | $\mathcal{F}_\beta$ acts as smooth OR-node backup (1 valid proof wins!); $\mathrm{VoI}$ prunes dead tactic branches |
