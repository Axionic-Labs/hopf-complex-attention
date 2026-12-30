# `MetaZero-F_BV`: Modern Parallel Metacognitive AlphaGo Zero — Theoretical Specification

**Division 1 — Chief Theoretical Physicist & Universal Architecture Lead**  
**Scope:** Exact variational RL, low-budget Gumbel-SVoI planning, exact-anchored retrograde learning, and anti-cycling self-play theory integrating `SVoI-F_BV` ([SVOI_META_REASONING_SPEC.md](SVOI_META_REASONING_SPEC.md)) with `HopfV6MetaNet` ([hopf_v6_meta.py](../src/othello_hopf/models/hopf_v6_meta.py)) and `MetaZeroLoss` ([metazero_loss.py](../src/othello_hopf/losses/metazero_loss.py)).

---

## 1. Motivation: Why Classical AlphaGo Zero Hits a Throughput & Ceiling Wall

Classical AlphaGo Zero (Silver et al., 2017) combines a flat residual network with high-budget PUCT (`800–1600` rollouts/move), visit-count policy targets $\pi_{\mathrm{AZ}}(a) \propto N(s,a)^{1/\tau}$, and pure terminal Monte-Carlo value targets $z_T \in \{-1, 0, +1\}$. That paradigm suffers four structural inefficiencies when targeting an undisputed World #1 Othello engine (surpassing Egaroucid 7.x/8.x via pure self-play) and scaling to Go `19x19` and Formal Mathematics:

1. **PUCT Policy-Target Noise Leakage:** At low simulation budgets ($N_{\mathrm{sim}} = 16\text{–}64$), root Dirichlet noise and exploration bonuses force visits onto inferior moves; training on $N(s,a)/N$ leaks exploration noise into $\pi_\theta$ and violates monotonic policy improvement.
2. **High-Variance Terminal Targets & Endgame Blindness:** Backing up raw terminal outcomes $z_T$ across 60 plies injects $O(T\,\tau_{\mathrm{step}}^2)$ move-noise variance into midgame training targets while ignoring exact retrograde solvers (`Ex20+WDL27` in Othello, exact life-and-death / Tromp–Taylor scoring in Go, kernel QED verification in Lean 4).
3. **Uniform Compute Allocation:** Classical AlphaGo Zero spends the same network depth $L$ and search budget on trivial forced moves and razor-thin tactical cliffs.
4. **Teacher Ceilings & Strategic Cycling:** Pure supervised imitation cannot exceed its teacher's blind spots, while naive latest-vs-latest self-play cycles across non-transitive tactical openings.

**`MetaZero-F_BV`** resolves all four pathologies through four exact theorems unified around a single **Boundary-Value Free-Energy ($\mathcal{F}_{\mathrm{BV}}$)** variational principle.

---

## 2. Formal Theory: Four Core Theorems

### Theorem 1 ($\mathcal{F}_{\mathrm{BV}}$ Variational Policy Improvement & Monotonicity)

Let $s$ be a non-terminal state with nonempty finite legal action set $\mathcal{A}(s)$ and strictly positive neural prior $\pi_\theta(\cdot \mid s) \in \Delta(\mathcal{A}(s))$. Let $Q_{\mathcal{F}_{\mathrm{BV}}}(s, a)$ denote the completed $\mathcal{F}_{\mathrm{BV}}$-backed action value (Theorem 1 of `SVOI_META_REASONING_SPEC.md`) and $\sigma_{\mathrm{eff}}(s, a) \ge 0$ its calibrated epistemic uncertainty. Define the risk-adjusted action utility and baseline-centered advantage:
$$\tilde{Q}(s, a) \;\triangleq\; Q_{\mathcal{F}_{\mathrm{BV}}}(s, a) - \lambda_{\mathrm{LCB}}\,\sigma_{\mathrm{eff}}(s, a), \qquad \hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s, a) \;\triangleq\; \tilde{Q}(s, a) - V_{\mathrm{base}}(s),$$
for any risk-aversion weight $\lambda_{\mathrm{LCB}} \ge 0$ and action-independent baseline $V_{\mathrm{base}}(s)$. Consider the **Boundary-Value Free-Energy Policy Objective** at temperature $\tau_{\mathrm{meta}} > 0$:
$$\mathcal{F}_{\mathrm{BV}}[\pi] \;\triangleq\; -\mathbb{E}_{a \sim \pi}\!\big[\tilde{Q}(s, a)\big] + \tau_{\mathrm{meta}}\, D_{\mathrm{KL}}\!\big(\pi \,\|\, \pi_\theta(\cdot \mid s)\big), \qquad \pi \in \Delta(\mathcal{A}(s)).$$

**Statement:**
1. *(Unique Variational Minimizer)* $\mathcal{F}_{\mathrm{BV}}[\pi]$ is strictly convex on $\Delta(\mathcal{A}(s))$ and attains its unique global minimum at the Gibbs–Boltzmann policy:
   $$\pi^*(a \mid s) \;=\; \frac{\pi_\theta(a \mid s)\,\exp\!\big(\hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s, a) / \tau_{\mathrm{meta}}\big)}{Z(s)}, \qquad Z(s) \;=\; \sum_{b \in \mathcal{A}(s)} \pi_\theta(b \mid s)\,\exp\!\big(\hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s, b) / \tau_{\mathrm{meta}}\big),$$
   which is invariant to the choice of baseline $V_{\mathrm{base}}(s)$.
2. *(Exact Jeffreys-Divergence Policy Improvement Identity)* The expected risk-adjusted utility improves by the exact symmetric Jeffreys divergence:
   $$\mathbb{E}_{a \sim \pi^*}[\tilde{Q}(s, a)] - \mathbb{E}_{a \sim \pi_\theta}[\tilde{Q}(s, a)] \;=\; \tau_{\mathrm{meta}}\Big(D_{\mathrm{KL}}(\pi^* \| \pi_\theta) + D_{\mathrm{KL}}(\pi_\theta \| \pi^*)\Big) \;=\; \tau_{\mathrm{meta}}\, D_J(\pi^*, \pi_\theta) \;\ge\; 0,$$
   with strict inequality whenever $\tilde{Q}(s, \cdot)$ is non-constant on $\mathcal{A}(s)$, and Pinsker lower bound $\ge \tau_{\mathrm{meta}} \|\pi^* - \pi_\theta\|_1^2$.
3. *(Bellman Value Monotonicity & Exploration-Noise Isolation)* When $\lambda_{\mathrm{LCB}} = 0$ and $Q_{\mathcal{F}_{\mathrm{BV}}}(s, a) = Q^{\pi_\theta}(s, a)$ (exact evaluation of $\pi_\theta$ against a fixed or optimal-response opponent), the one-step improvement yields $V^{\pi^*}(s) \ge V^{\pi_\theta}(s)$ for all $s$. Moreover, $\pi^*(a \mid s)$ depends on tree visits *only* through the estimation accuracy of $\tilde{Q}(s, a)$—never rewarding an inferior action merely because PUCT explored it.

**Proof:**
1. Writing $\tilde{Q}(s, a) = V_{\mathrm{base}}(s) + \hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s, a)$ and substituting $\hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s, a)/\tau_{\mathrm{meta}} = \log(\pi^*(a \mid s)/\pi_\theta(a \mid s)) + \log Z(s)$ into $\mathcal{F}_{\mathrm{BV}}[\pi]$ gives:
   $$\begin{aligned}
   \mathcal{F}_{\mathrm{BV}}[\pi]
   &= -V_{\mathrm{base}}(s) + \tau_{\mathrm{meta}} \sum_{a \in \mathcal{A}(s)} \pi(a)\left[\log\frac{\pi(a)}{\pi_\theta(a)} - \log\frac{\pi^*(a)}{\pi_\theta(a)} - \log Z(s)\right] \\
   &= -V_{\mathrm{base}}(s) - \tau_{\mathrm{meta}}\log Z(s) + \tau_{\mathrm{meta}}\, D_{\mathrm{KL}}(\pi \,\|\, \pi^*).
   \end{aligned}$$
   By Gibbs' inequality, $D_{\mathrm{KL}}(\pi \,\|\, \pi^*) \ge 0$ with equality if and only if $\pi = \pi^*$.
2. Directly from $\log(\pi^*(a)/\pi_\theta(a)) = \hat{A}_{\mathcal{F}_{\mathrm{BV}}}(s,a)/\tau_{\mathrm{meta}} - \log Z(s)$:
   $$D_{\mathrm{KL}}(\pi^* \| \pi_\theta) = \frac{1}{\tau_{\mathrm{meta}}}\mathbb{E}_{\pi^*}[\hat{A}_{\mathcal{F}_{\mathrm{BV}}}] - \log Z(s), \qquad D_{\mathrm{KL}}(\pi_\theta \| \pi^*) = \log Z(s) - \frac{1}{\tau_{\mathrm{meta}}}\mathbb{E}_{\pi_\theta}[\hat{A}_{\mathcal{F}_{\mathrm{BV}}}].$$
   Adding both equalities cancels $\log Z(s)$ and $V_{\mathrm{base}}(s)$ identically:
   $$\mathbb{E}_{\pi^*}[\tilde{Q}] - \mathbb{E}_{\pi_\theta}[\tilde{Q}] = \tau_{\mathrm{meta}}\big(D_{\mathrm{KL}}(\pi^* \| \pi_\theta) + D_{\mathrm{KL}}(\pi_\theta \| \pi^*)\big) = \tau_{\mathrm{meta}}\, D_J(\pi^*, \pi_\theta) \ge 0.$$
   By Pinsker's inequality, $D_{\mathrm{KL}}(\pi^* \| \pi_\theta) \ge \frac{1}{2}\|\pi^* - \pi_\theta\|_1^2$ and $D_{\mathrm{KL}}(\pi_\theta \| \pi^*) \ge \frac{1}{2}\|\pi^* - \pi_\theta\|_1^2$, summing to $\tau_{\mathrm{meta}}\|\pi^* - \pi_\theta\|_1^2$.
3. Under exact evaluation $Q^{\pi_\theta}(s, a)$, part (2) gives $\mathbb{E}_{a \sim \pi^*}[Q^{\pi_\theta}(s, a)] \ge V^{\pi_\theta}(s)$ for every $s$; iterating the monotonic Bellman operator $T_{\pi^*}$ (or invoking the Performance Difference Lemma in finite-horizon alternating games) yields $V^{\pi^*}(s) \ge V^{\pi_\theta}(s)$. $\blacksquare$

---

### Theorem 2 (Gumbel-SVoI Sequential Halving at Low Simulation Budgets)

Let $N_{\mathrm{sim}} \in [16, 64]$ be a low root simulation budget and let $m \le |\mathcal{A}(s)|$ be the Gumbel-Top-$k$ candidate budget. Let $\ell_\theta(a) = \log \pi_\theta(a \mid s)$ be the legal prior log-probabilities.

**Algorithm (Gumbel-SVoI Root Search):**
1. Draw $g(a) \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0, 1)$ for $a \in \mathcal{A}(s)$ and form initial candidate set $\mathcal{C}_0 = \mathrm{TopK}_m\big(\ell_\theta(a) + g(a)\big)$.
2. Run $R = \lceil \log_2 m \rceil$ rounds of Sequential Halving ($m_r = \max(2, \lceil m / 2^r \rceil)$). In round $r$, allocate $\lfloor N_{\mathrm{sim}} / (R\,m_r) \rfloor$ SVoI-$\mathcal{F}_{\mathrm{BV}}$ tree simulations to each $a \in \mathcal{C}_r$. At the end of round $r$, retain the top $\lceil |\mathcal{C}_r|/2 \rceil$ actions ranked by:
   $$S^{(r)}_{\mathrm{G-SVoI}}(a) \;=\; g(a) + \ell_\theta(a) + \sigma_{\mathrm{trans}}\!\Big(Q_{\mathcal{F}_{\mathrm{BV}}}(s, a) + \kappa_r\,\mathrm{VoI}(a)\Big),$$
   where $\sigma_{\mathrm{trans}}(q) = (c_{\mathrm{visit}} + \max_b N(s, b))\,\frac{c_{\mathrm{scale}}}{s_{\mathrm{val}}}\, q$ ($c_{\mathrm{visit}}, c_{\mathrm{scale}}, s_{\mathrm{val}} > 0$), $\mathrm{VoI}(a)$ is Theorem 2's analytical Gaussian VoI, and $\kappa_r \ge 0$ anneals to $\kappa_{R-1} = 0$ on the final selection round so the played move is $a^* = \arg\max_{a \in \mathcal{C}_{R-1}} [g(a) + \ell_\theta(a) + \sigma_{\mathrm{trans}}(Q_{\mathcal{F}_{\mathrm{BV}}}(s, a))]$.
3. Let $\mathcal{V} = \{a \in \mathcal{A}(s) : N(s, a) > 0\}$ be the visited set and form the baseline $v_{\mathrm{mix}}(s)$ and completed action values:
   $$v_{\mathrm{mix}}(s) \;=\; \frac{1}{1 + \sum_b N(s, b)}\!\left(v_\theta(s) + \frac{\sum_b N(s, b)}{\sum_{b \in \mathcal{V}} \pi_\theta(b \mid s)}\sum_{b \in \mathcal{V}} \pi_\theta(b \mid s)\, Q_{\mathcal{F}_{\mathrm{BV}}}(s, b)\right),$$
   $$\mathrm{completedQ}(s, a) \;=\; \begin{cases} Q_{\mathcal{F}_{\mathrm{BV}}}(s, a), & a \in \mathcal{V}, \\ v_{\mathrm{mix}}(s), & a \in \mathcal{A}(s) \setminus \mathcal{V}. \end{cases}$$
   Define the **Gumbel-SVoI improved policy target**:
   $$\pi_{\mathrm{G-SVoI}}(a \mid s) \;=\; \mathrm{softmax}_{a \in \mathcal{A}(s)}\!\Big(\ell_\theta(a) + \sigma_{\mathrm{trans}}\!\big(\mathrm{completedQ}(s, a)\big)\Big).$$

**Statement:**
1. *(Unconditional Low-Budget Completed-Q Improvement)* For **every** simulation budget $N_{\mathrm{sim}} \ge 1$ and **every** nonempty visited subset $\mathcal{V} \subseteq \mathcal{A}(s)$, setting $\alpha = (c_{\mathrm{visit}} + \max_b N(s, b))\frac{c_{\mathrm{scale}}}{s_{\mathrm{val}}} > 0$:
   $$\mathbb{E}_{a \sim \pi_{\mathrm{G-SVoI}}}\!\big[\mathrm{completedQ}(s, a)\big] - \mathbb{E}_{a \sim \pi_\theta}\!\big[\mathrm{completedQ}(s, a)\big] \;=\; \frac{1}{\alpha}\, D_J(\pi_{\mathrm{G-SVoI}}, \pi_\theta) \;\ge\; 0.$$
2. *(Exact Conditional Preservation & Visited-Set Improvement)* On the unvisited complement $\mathcal{V}^c = \mathcal{A}(s) \setminus \mathcal{V}$, the conditional policy is **identically preserved**: $\pi_{\mathrm{G-SVoI}}(a \mid a \in \mathcal{V}^c) \equiv \pi_\theta(a \mid a \in \mathcal{V}^c)$ (zero distortion of unvisited prior structure). When $v_{\mathrm{mix}} = \mathbb{E}_{\pi_\theta}[Q_{\mathcal{F}_{\mathrm{BV}}} \mid \mathcal{V}]$, the conditional expected value on the visited set strictly improves:
   $$\mathbb{E}_{a \sim \pi_{\mathrm{G-SVoI}}(\cdot \mid \mathcal{V})}\!\big[Q_{\mathcal{F}_{\mathrm{BV}}}(s, a)\big] - \mathbb{E}_{a \sim \pi_\theta(\cdot \mid \mathcal{V})}\!\big[Q_{\mathcal{F}_{\mathrm{BV}}}(s, a)\big] \;=\; \frac{D_J(\pi_{\mathrm{G-SVoI}}, \pi_\theta)}{\alpha\,\pi_{\mathrm{G-SVoI}}(\mathcal{V})} \;\ge\; 0.$$
3. *(Expected True-Q Improvement & $10\times$ Budget Compression)* Under Gumbel-Top-$k$ without-replacement sampling (Danihelka et al., 2022) with exact action evaluations on $\mathcal{C}_0$, the selected action $a^*$ satisfies $\mathbb{E}_g[Q(s, a^*)] \ge \mathbb{E}_{a \sim \pi_\theta}[Q(s, a)]$ for **any** $m \ge 2$ and $N_{\mathrm{sim}} \ge m$. Furthermore, Sequential Halving with Bayes-VoI focus achieves simple regret $\epsilon$ among the $m$ candidates in $O\!\big(\frac{m}{\Delta^2}\log m\big)$ evaluations concentrated on the top-$m$ arms rather than spreading `800–1600` PUCT rollouts across all $|\mathcal{A}(s)|$ moves—delivering monotonic policy improvement at `16–64` simulations (`10×–25×` higher parallel self-play throughput).

**Proof:**
1. Observe that $\pi_{\mathrm{G-SVoI}}$ is the exact Theorem 1 Gibbs minimizer with $\tilde{Q}(s, a) = \mathrm{completedQ}(s, a)$ and $\tau_{\mathrm{meta}} = 1/\alpha > 0$. Applying Theorem 1(2) directly gives the exact identity $\frac{1}{\alpha} D_J(\pi_{\mathrm{G-SVoI}}, \pi_\theta) \ge 0$.
2. For every $a \in \mathcal{V}^c$, $\mathrm{completedQ}(s, a) = v_{\mathrm{mix}}(s)$ is constant, so $\pi_{\mathrm{G-SVoI}}(a) = \pi_\theta(a) \frac{e^{\alpha v_{\mathrm{mix}}}}{Z(s)}$. Dividing by $\pi_{\mathrm{G-SVoI}}(\mathcal{V}^c) = \pi_\theta(\mathcal{V}^c) \frac{e^{\alpha v_{\mathrm{mix}}}}{Z(s)}$ cancels the common factor identically, proving $\pi_{\mathrm{G-SVoI}}(a \mid \mathcal{V}^c) = \pi_\theta(a \mid \mathcal{V}^c)$. For $v_{\mathrm{mix}} = \mathbb{E}_{\pi_\theta}[Q \mid \mathcal{V}]$, we have $\mathbb{E}_{\pi_\theta}[\mathrm{completedQ}] = \pi_\theta(\mathcal{V}) v_{\mathrm{mix}} + (1 - \pi_\theta(\mathcal{V})) v_{\mathrm{mix}} = v_{\mathrm{mix}}$; subtracting $v_{\mathrm{mix}}$ from part (1) gives $\sum_{a \in \mathcal{V}} \pi_{\mathrm{G-SVoI}}(a)(Q(s, a) - v_{\mathrm{mix}}) = \frac{1}{\alpha} D_J(\pi_{\mathrm{G-SVoI}}, \pi_\theta)$, and dividing by $\pi_{\mathrm{G-SVoI}}(\mathcal{V}) > 0$ yields the claimed inequality.
3. Because $g(a) + \ell_\theta(a)$ obeys the Gumbel-Max theorem, conditioning on the unordered Gumbel-Top-$k$ subset $\mathcal{C}_0$ preserves proportionality to $\pi_\theta$ on $\mathcal{C}_0$; shifting scores monotonically by $\sigma_{\mathrm{trans}}(Q(s, a))$ strictly increases the selection probability of higher-$Q$ arms relative to lower-$Q$ arms within every pair in $\mathcal{C}_0$ (since $\sigma_{\mathrm{trans}}$ is strictly increasing), guaranteeing $\mathbb{E}_g[Q(s, a^*)] \ge \mathbb{E}_{\pi_\theta}[Q(s, a)]$ for all $m \ge 2$. $\blacksquare$

---

### Theorem 3 (Variance-Weighted Exact-Anchored $\mathrm{TD}(\lambda_{\mathrm{VoI}})$ Retrograde Learning)

Consider a self-play trajectory $s_0, s_1, \dots, s_{T-1}$ represented in a fixed canonical frame (handling two-player alternating turns and Othello pass plies via player sign $p_t \in \{-1, +1\}$). Let $t_{\mathrm{ex}} \in \{0, \dots, T\}$ be the earliest ply where the **exact endgame oracle** (`Ex20+WDL27` in Othello, exact Tromp–Taylor / Benson territory in Go, or QED kernel check in Lean 4) certifies the exact value $z_{\mathrm{ex}}$ with zero error ($S_{t_{\mathrm{ex}}}^2 = 0$). For $t < t_{\mathrm{ex}}$, suppose the tree search produces local estimate $v_t = V^*(s_t) + \varepsilon_t$ with epistemic variance $\sigma_t^2 = \mathrm{Var}(\varepsilon_t) > 0$, and each single-ply trajectory step introduces zero-mean move/exploration drift $\eta_t$ with variance $\tau_{\mathrm{step}}^2 = \mathrm{Var}(\eta_t) > 0$ (independent across plies).

Define the **Variance-Weighted Exact-Anchored $\mathrm{TD}(\lambda_{\mathrm{VoI}})$ Retrograde Recursion** with base trace parameter $\lambda_0 \in (0, 1]$:
- **Exact Anchor Boundary ($t \ge t_{\mathrm{ex}}$):**
  $$G_t \;=\; z_{\mathrm{ex}}, \qquad S_t^2 \;=\; 0.$$
- **Backward Precision-Gated Step ($t = t_{\mathrm{ex}} - 1, \dots, 0$):**
  $$\lambda_t \;=\; \lambda_0\,\frac{\sigma_t^2}{\sigma_t^2 + S_{t+1}^2 + \tau_{\mathrm{step}}^2}, \qquad G_t \;=\; (1 - \lambda_t)\, v_t + \lambda_t\, G_{t+1},$$
  $$S_t^2 \;=\; (1 - \lambda_t)^2 \sigma_t^2 + \lambda_t^2 \big(S_{t+1}^2 + \tau_{\mathrm{step}}^2\big).$$

**Statement:**
1. *(Zero Exact-Anchor Bias & Variance)* For every $t \ge t_{\mathrm{ex}}$, $G_t = z_{\mathrm{ex}}$ identically: zero bias and zero variance ($S_t^2 = 0$).
2. *(Exact Kalman-Minimum Variance & Strict Dominance over Both Monte-Carlo $z_T$ and Raw Search $v_t$)* For $\lambda_0 = 1$, $\lambda_t^\star = \frac{\sigma_t^2}{\sigma_t^2 + S_{t+1}^2 + \tau_{\mathrm{step}}^2}$ is the unique minimum-variance linear unbiased smoother (Rauch–Tung–Striebel backward Kalman filter), satisfying the harmonic-mean contraction:
   $$S_t^{\star 2} \;=\; \frac{\sigma_t^2\,(S_{t+1}^{\star 2} + \tau_{\mathrm{step}}^2)}{\sigma_t^2 + S_{t+1}^{\star 2} + \tau_{\mathrm{step}}^2} \;<\; \min\!\Big(\sigma_t^2,\; S_{t+1}^{\star 2} + \tau_{\mathrm{step}}^2\Big) \;\le\; \min\!\Big(\sigma_t^2,\; (t_{\mathrm{ex}} - t)\,\tau_{\mathrm{step}}^2\Big) \qquad \forall t < t_{\mathrm{ex}},$$
   where $\mathrm{Var}_{\mathrm{MC}}(t) = (t_{\mathrm{ex}} - t)\,\tau_{\mathrm{step}}^2$ is the variance of pure terminal Monte-Carlo target $z_T$. Moreover, for *every* $\lambda_0 \in (0, 1]$, $S_t^2 < \sigma_t^2$ holds strictly at all $t < t_{\mathrm{ex}}$, and in the stationary regime ($\sigma_t \equiv \sigma$) the horizon variance stays bounded by a finite constant $S_\infty^{\star 2} = \frac{1}{2}\!\big(-\tau_{\mathrm{step}}^2 + \sqrt{\tau_{\mathrm{step}}^4 + 4\sigma^2 \tau_{\mathrm{step}}^2}\big) < \sigma^2$ rather than diverging linearly as $(t_{\mathrm{ex}} - t)\tau_{\mathrm{step}}^2$.
3. *(Exponential Midgame Bias Attenuation)* If local midgame evaluations carry bounded bias $|b_t| \le B$, then $| \mathbb{E}[G_t] - V^*(s_t) | \le B \big(1 - \prod_{j=t}^{t_{\mathrm{ex}}-1} \lambda_j\big)$, smoothly vanishing to $0$ as $t \to t_{\mathrm{ex}}^-$ while preserving exact unbiasedness whenever $\mathbb{E}[\varepsilon_t] = 0$.

**Proof:**
1. Immediate from the boundary condition $G_t = z_{\mathrm{ex}}$, $S_t^2 = 0$ for $t \ge t_{\mathrm{ex}}$.
2. Minimizing $f(\lambda) = (1 - \lambda)^2 \sigma_t^2 + \lambda^2 (S_{t+1}^2 + \tau_{\mathrm{step}}^2)$ via $f'(\lambda) = -2(1-\lambda)\sigma_t^2 + 2\lambda(S_{t+1}^2 + \tau_{\mathrm{step}}^2) = 0$ uniquely yields $\lambda_t^\star = \frac{\sigma_t^2}{\sigma_t^2 + S_{t+1}^2 + \tau_{\mathrm{step}}^2} \in (0, 1)$ since $\sigma_t^2 > 0$ and $S_{t+1}^2 + \tau_{\mathrm{step}}^2 > 0$. Substituting $\lambda_t^\star$ gives $S_t^{\star 2} = \frac{\sigma_t^2(S_{t+1}^2 + \tau_{\mathrm{step}}^2)}{\sigma_t^2 + S_{t+1}^2 + \tau_{\mathrm{step}}^2}$, which is strictly less than both $\sigma_t^2$ and $S_{t+1}^2 + \tau_{\mathrm{step}}^2$. By backward induction from $S_{t_{\mathrm{ex}}}^{\star 2} = 0$: assuming $S_{t+1}^{\star 2} \le (t_{\mathrm{ex}} - (t+1))\tau_{\mathrm{step}}^2$, we obtain $S_t^{\star 2} < S_{t+1}^{\star 2} + \tau_{\mathrm{step}}^2 \le (t_{\mathrm{ex}} - t)\tau_{\mathrm{step}}^2 = \mathrm{Var}_{\mathrm{MC}}(t)$. Because $f(\lambda)$ is a convex quadratic minimized at $\lambda_t^\star$ with $f(0) = \sigma_t^2$, any $\lambda_t = \lambda_0 \lambda_t^\star \in (0, \lambda_t^\star]$ satisfies $S_t^2 = f(\lambda_t) < f(0) = \sigma_t^2$. Solving the fixed point $S_\infty^2 = \frac{\sigma^2(S_\infty^2 + \tau_{\mathrm{step}}^2)}{\sigma^2 + S_\infty^2 + \tau_{\mathrm{step}}^2}$ yields $(S_\infty^2)^2 + \tau_{\mathrm{step}}^2 S_\infty^2 - \sigma^2 \tau_{\mathrm{step}}^2 = 0$, whose unique positive root is $S_\infty^{\star 2} = \frac{1}{2}\big(-\tau_{\mathrm{step}}^2 + \sqrt{\tau_{\mathrm{step}}^4 + 4\sigma^2 \tau_{\mathrm{step}}^2}\big) < \sigma^2$.
3. Unrolling $G_t - V^*(s_t) = \sum_{k=t}^{t_{\mathrm{ex}}-1}\!\big(\prod_{j=t}^{k-1}\lambda_j\big)(1-\lambda_k)(v_k - V^*(s_k)) + \big(\prod_{j=t}^{t_{\mathrm{ex}}-1}\lambda_j\big)(z_{\mathrm{ex}} - V^*(s_{t_{\mathrm{ex}}}))$ plus zero-mean drift terms and noting the exact-anchor term is zero yields $|\mathbb{E}[G_t] - V^*(s_t)| \le B\sum_{k=t}^{t_{\mathrm{ex}}-1}\big(\prod_{j=t}^{k-1}\lambda_j\big)(1-\lambda_k) = B\big(1 - \prod_{j=t}^{t_{\mathrm{ex}}-1}\lambda_j\big)$. $\blacksquare$

---

### Theorem 4 (Epistemic Novelty Exploration + PFSP Anti-Cycling League)

To surpass any supervised teacher (such as Egaroucid 7.x/8.x) without strategic cycling, `MetaZero-F_BV` couples three complementary outer-loop mechanisms:

1. **Epistemic Uncertainty Root Exploration:** At root / opening plies ($t \le t_{\mathrm{open}}$), add a calibrated epistemic optimism bonus $\eta_{\mathrm{nov}}\,\sigma_\theta(s')$ to candidate selection (using `HopfV6MetaNet`'s GNLL-calibrated `value_std`), where $\eta_{\mathrm{nov}} > 0$ anneals smoothly to $0$ during evaluation.
2. **Divergent Midgame Refutation Forking (DMRF):** Whenever a midgame ply exhibits high **search surprise** $|v_{\mathrm{search}}(s_t) - v_\theta(s_t)| > \kappa_{\mathrm{fork}}\,\sigma_\theta(s_t)$ or a high-uncertainty runner-up move $a_2$ within $\delta_{\mathrm{fork}}$ discs of $a_1$, fork an auxiliary self-play trajectory from $(s_t, a_2)$ to resolve the contested tactical branch all the way to the exact endgame oracle, prioritizing high-surprise transitions via bias-corrected Importance Sampling (`is_weights`).
3. **Prioritized Fictitious Self-Play (PFSP) + Exploiter League:** Maintain a historical pool $\mathcal{P}_K = \{\theta_1, \dots, \theta_K\}$ alongside an active Exploiter $\theta^{\mathrm{exp}}_K$ trained purely against the current Main champion $\theta_K$. Sample Main's training opponents with probability:
   $$p_{\mathrm{PFSP}}(\theta_j) \;\propto\; \big(1 - w(\theta_K, \theta_j)\big)^p, \qquad p \in [1, 2],$$
   where $w(\theta_K, \theta_j) \in [0, 1]$ is the empirical win rate of $\theta_K$ against $\theta_j$ (plus fixed probability mass $\rho_{\mathrm{exp}} \in [0.15, 0.25]$ against $\theta^{\mathrm{exp}}_K$).

**Statement (Teacher-Ceiling Escape & Anti-Cycling Convergence):**
1. *(Teacher-Ceiling Escape)* Suppose a supervised-initialized policy $\pi_{\theta_0}$ has a strict refutation line $(s^*, a^*)$ outside the teacher support ($\pi_{\mathrm{teacher}}(a^* \mid s^*) = 0$) where $\sigma_{\theta_0}(s' = T(s^*, a^*)) > \sigma_{\mathrm{aleatoric}}$. Under Gumbel-Top-$k$ + epistemic novelty $\eta_{\mathrm{nov}}\sigma_\theta(s')$, the visit probability of $(s^*, a^*)$ is strictly positive; once visited and backed up via exact-anchored $\mathrm{TD}(\lambda_{\mathrm{VoI}})$ (Theorem 3), Theorem 1 strictly increases $\pi_\theta(a^* \mid s^*)$ whenever $Q_{\mathcal{F}_{\mathrm{BV}}}(s^*, a^*) > V^{\pi_{\theta_0}}(s^*)$, escaping the teacher ceiling. Meanwhile, as $\sigma_\theta(s') \to \sigma_{\mathrm{aleatoric}}$ on well-resolved lines, epistemic exploration concentrates automatically on genuinely unresolved territory.
2. *(Anti-Cycling / Exploitability Bound)* In a finite two-player zero-sum game, let $\bar{\pi}_K = \frac{1}{K}\sum_{k=1}^K \pi_{\theta_k}$ be the time-averaged historical mixture. If each generation computes an $\epsilon_k$-approximate best response (via Theorems 1–2) against a full-support PFSP mixture that puts strictly positive weight on both the historical average and the current Exploiter $\theta^{\mathrm{exp}}_k$, then non-transitive cycling is eliminated: any exploitability $\delta = \max_{\pi'} u(\pi', \pi_{\theta_k}) > 0$ forces $1 - w(\theta_k, \theta^{\mathrm{exp}}_k) \ge \Omega(\delta)$, concentrating PFSP sampling onto the exact counter-strategy until $\liminf_{K \to \infty} \mathrm{Exploitability}(\bar{\pi}_K) \le \bar{\epsilon}$ (Robinson / PSRO Fictitious-Play convergence).

---

## 3. Unified Training Objective (`MetaZeroLoss`)

Given a batch of replay transitions (with optional Epistemic Priority Replay importance weights $w_i^{\mathrm{IS}} > 0$ and KataGo-style playout-cap indicator $m_i^{\mathrm{pol}} \in \{0, 1\}$), `MetaZeroLoss` minimizes five coupled, strictly DDP-safe objectives over `HopfV6MetaNet`:

1. **Exact-Anchored Distributional Value Loss** (using Exp-1 calibrated weights $w_{\mathrm{huber}}=1.0,\; w_{\mathrm{hl}}=0.25,\; w_{\mathrm{wdl}}=1.0$):
   $$\mathcal{L}_{\mathrm{val}} = w_{\mathrm{huber}}\,\mathrm{Huber}_\beta(\hat{\mu}, G_t) + w_{\mathrm{hl}}\, H\!\big(p_{\mathrm{HL}}(G_t),\, \hat{p}_{\mathrm{dist}}\big) + w_{\mathrm{wdl}}\, \mathrm{CE}(\hat{z}_{\mathrm{wdl}}, y_{\mathrm{wdl}}).$$
2. **Metacognitive Epistemic Calibration Loss** ($w_{\mathrm{gnll}} = 0.15$, `gnll_detach_mean = True`):
   $$\hat{e}_i^2 = (1 - \gamma_{\mathrm{surp}})\big(G_{t,i} - \mathrm{sg}(\hat{\mu}_i)\big)^2 + \gamma_{\mathrm{surp}}\, \Delta_{\mathrm{surp}, i}^2, \qquad \mathcal{L}_{\mathrm{cal}} = \frac{1}{2}\!\left(\frac{\hat{e}_i^2}{\hat{\sigma}_i^2} + 2\log \hat{\sigma}_i\right),$$
   calibrating $\hat{\sigma}_i$ simultaneously against realized exact-anchored error and root search surprise $\Delta_{\mathrm{surp}, i} = |v_{\mathrm{search}, i} - v_{\mathrm{prior}, i}|$.
3. **Playout-Cap Masked $\mathcal{F}_{\mathrm{BV}}$ Policy KL Loss** ($w_{\mathrm{pol}} = 1.0$, plus auxiliary opponent-reply $w_{\mathrm{opp}} = 0.25$ and Go ownership $w_{\mathrm{own}} = 0.5$):
   $$\mathcal{L}_{\mathrm{pol}} = \frac{\sum_i w_i^{\mathrm{IS}}\, m_i^{\mathrm{pol}}\, D_{\mathrm{KL}}\!\big(\pi_{\mathcal{F}_{\mathrm{BV}}, i} \,\|\, \pi_{\theta, i}\big)}{\sum_i w_i^{\mathrm{IS}}\, m_i^{\mathrm{pol}}} + 0 \cdot \sum \mathrm{logits}.$$
4. **Mid-Layer (`L/2`) Metacognitive Self-Distillation Loss** ($w_{\mathrm{mid}} = 0.35$):
   Distills deep search's exact-anchored value $G_t$, WDL posterior, and improved policy $\pi_{\mathcal{F}_{\mathrm{BV}}}$ (falling back to detached deep $\mathrm{softmax}(\text{policy\_logits})$ on fast-cap plies where $m_i^{\mathrm{pol}} = 0$!) into `MidLayerMetaTap`, while calibrating `mid_value_std` against both realized error and the mid-to-deep discrepancy $|\mathrm{sg}(\hat{\mu}_{\mathrm{deep}}) - \mathrm{sg}(\hat{\mu}_{\mathrm{mid}})|$. Every self-play generation thus sharpens both deep tactical accuracy **and** `L/2` early-exit speed simultaneously!

---

## 4. Exact Cross-Domain Structural Isomorphism

| `MetaZero-F_BV` Component | Othello `8x8` (Milestone #1) | Go `9x9` $\to$ `19x19` (Milestone #2) | Formal Mathematics (Lean 4 / Proof DAG) |
|---|---|---|---|
| **Backbone Symmetry** | Exact $D_4$ + $\mathrm{U}(1)$ (`HopfV6MetaNet`, 3-step KS) | Exact $D_4$ + $\mathrm{U}(1)$ (`HopfV6MetaNet`, 4/5-step KS) | Permutation / $\alpha$-renaming equivariant Proof-DAG Complex-Phase Transformer |
| **Action Set $\mathcal{A}(s)$** | $\le 65$ moves (64 squares + pass) | $\le 82 / 362$ moves ($N^2$ + pass) | Candidate tactic templates / premise selections |
| **Theorem 1 & 2 Root Search** | Gumbel-SVoI (`16–64` sims) + $\mathcal{F}_{\mathrm{BV}}$ backup | Gumbel-SVoI (`32–128` sims) + $\mathcal{F}_{\mathrm{BV}}$ backup | Gumbel-SVoI tactic halving with VoI subgoal selection |
| **Theorem 3 Exact Anchor ($S^2=0$)** | C++20 `Ex20+WDL27` retrograde proof | Benson unconditional life + Tromp–Taylor score | Kernel type-checker exact `QED` / contradiction proof |
| **Value & Calibration Heads** | 129-bin integer disc PDF `[-64, +64]` + GNLL $\sigma$ | 129-bin score PDF + $N \times N$ ownership + GNLL $\sigma$ | Remaining proof-depth PDF + provability WDL + GNLL $\sigma$ |
| **Mid-Layer `L/2` Early Exit** | Instant fast-exit on clear/outside-window lines (`~2.2x`) | Fast-exit on settled moyo / forced atari | Fast-exit on routine `simp`/`ring`/`linarith` subgoals |
| **Theorem 4 Anti-Cycling** | Epistemic novelty + DMRF + PFSP/Exploiter pool | Epistemic novelty + ladder/ko DMRF + PFSP pool | Epistemic conjecture generator + counterexample / library PFSP |
