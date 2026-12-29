# CSGM in Lean 4

Zero-dependency Lean 4 (`leanprover/lean4:v4.23.0`) formalization of the theoretical results in:

> **Compressed Sensing using Generative Models**  
> Ashish Bora, Ajil Jalal, Eric Price, and Alexandros G. Dimakis  
> *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70, and [arXiv:1703.03208](https://arxiv.org/abs/1703.03208) (full Appendix A proofs).

## Highlights

- **Zero external dependencies** (no Mathlib): builds cleanly on stock `leanprover/lean4:v4.23.0`.
- **Zero `sorry`s, zero warnings, zero custom axioms**: every headline theorem uses only Lean's standard kernel axioms (`propext`, `Classical.choice`, `Quot.sound`, or a subset thereof).
- **Machine-checked non-vacuity**: all theorems are polymorphic over `OrderedField R` / `SqrtField R` and `ProbSpace Ω R`, and the project constructs concrete zero-axiom models `CSGM.Q` (`OrderedField`), Dedekind reals `CSGM.Real` (`SqrtField`), and `ProbSpace.pointMass` (`ProbSpace`).
- **Full geometric proof of Lemma 8.3** (hyperplane arrangements in $\mathbb{R}^k$): proves both the Schläfli/Matoušek recurrence $f(c, k) \le (c+1)^k$ and the actual geometric covering of all of $\mathbb{R}^k$ (including points lying on arbitrary intersections of hyperplanes via infinitesimal perturbation) by at most $f(c, k)$ closed sign cells.
- **Exact paper constants**: instantiating Lemma 4.3 at $\gamma = 1 - \alpha = 4/5$ ($\alpha = 1/5$) recovers the exact constants $6, 3, 2$ (Theorem 1.1) and $6, 3, 2, 2$ (Theorem 1.2).

## Paper-to-Lean 1-to-1 Mapping

| Paper Reference | Mathematical Statement | Lean Declaration(s) | Module | Proof Status |
|---|---|---|---|---|
| **Definition 1** (Sec. 4, p. 3) | Set-Restricted Eigenvalue Condition $\mathrm{S\text{-}REC}(S, \gamma, \delta)$ | `SatisfiesSREC` | `CSGM/SREC.lean` | Exact definition |
| **Definition 2** (App. A, p. 13) | Subgamma random variable | `IsSubgamma` | `CSGM/Prob.lean` | Exact definition |
| **Lemma 8.1** (App. A, p. 13) | S-REC pairwise distance bound $\|x_1 - x_2\|_2 \le (\varepsilon_1 + \varepsilon_2 + \delta)/\gamma$ | `lemma_8_1_pairwise_bound` | `CSGM/SREC.lean` | Unconditional |
| **Lemma 4.3** (Sec. 4 & App. A.3) | S-REC + fixed-vector norm upper bound $\implies$ $\ell_2/\ell_2$ recovery with prob. $\ge 1 - 2p$ | `lemma_4_3_deterministic`, `lemma_4_3_recovery`, `recovery_constants_four_fifths` | `CSGM/Recovery.lean` | Unconditional (deterministic) + finite union bound |
| **Lemma 8.4** (App. A.4, p. 18) | Composition of $L_f$- and $L_g$-Lipschitz maps is $(L_f L_g)$-Lipschitz | `lemma_8_4_lipschitz_comp` | `CSGM/Lipschitz.lean` | Unconditional |
| **Lemma 8.5** (App. A.4, p. 18) | $d$-layer neural net (width $\le c$, $|W_{ij}| \le w_{\max}$, $M$-Lipschitz $\sigma$) is $(M c w_{\max})^d$-Lipschitz | `BoundedNeuralNet`, `lemma_8_5_neural_net_lipschitz` | `CSGM/Lipschitz.lean` | Unconditional |
| **Lemma 8.2** (App. A.1, pp. 13–15) | Chaining nearest-neighbor projection bound $\|A(x - x_0)\|_2 = O(\delta_0)$ along nested nets | `lemma_8_2_chaining_deterministic`, `lemma_8_2_chaining_prob` | `CSGM/Lipschitz.lean` | Unconditional chaining + explicit JL/op-norm bridge |
| **Lemma 4.1** (Sec. 4 & App. A.1) | S-REC$(G(B^k(r)), 1-\alpha, \delta)$ for $L$-Lipschitz generators | `lemma_4_1_lipschitz_srec_deterministic`, `lemma_4_1_lipschitz_srec` | `CSGM/Lipschitz.lean` | Unconditional reduction + explicit JL/chaining bridge |
| **Lemma 8.3** (App. A.2, p. 17) | $c$ hyperplanes in $\mathbb{R}^k$ induce $\le f(c, k) \le (c+1)^k$ regions covering $\mathbb{R}^k$ | `arrangementBound`, `arrangementBound_le_pow`, `lemma_8_3_strict_regions`, `lemma_8_3_hyperplane_arrangement` | `CSGM/Hyperplane.lean` | Unconditional (full geometric proof) |
| **Lemma 4.2** (Sec. 4 & App. A.2) | $d$-layer 2-piece piecewise-linear / ReLU net is a union of $\le f(c,k)^d \le (c+1)^{kd}$ affine $k$-subspaces; S-REC$(G(\mathbb{R}^k), 1-\alpha, 0)$ | `plnet_piecewise_affine`, `affineMap_diff_inSpan`, `lemma_4_2_relu_srec_deterministic`, `lemma_4_2_relu_srec` | `CSGM/ReLU.lean` | Unconditional geometry + explicit OSE bridge |
| **Theorem 1.1** (Sec. 1, p. 2) | ReLU / piecewise-linear network recovery: $\|G(\hat z) - x^*\|_2 \le 6\|G(z^*) - x^*\|_2 + 3\|\eta\|_2 + 2\varepsilon$ | `theorem_1_1_relu_recovery`, `theorem_1_1_end_to_end` | `CSGM/ReLU.lean` | Wired from Lemma 4.2 + Lemma 4.3 at $\gamma = 4/5$ |
| **Theorem 1.2** (Sec. 1, p. 2) | $L$-Lipschitz generator recovery: $\|G(\hat z) - x^*\|_2 \le 6\|G(z^*) - x^*\|_2 + 3\|\eta\|_2 + 2\varepsilon + 2\delta$ | `theorem_1_2_lipschitz_recovery`, `theorem_1_2_end_to_end` | `CSGM/Lipschitz.lean` | Wired from Lemma 4.1 + Lemma 4.3 at $\gamma = 4/5$ |

## Cross-Area Bridges (Theorems A–D)

| Bridge | Mathematical Result | Lean Declaration(s) | Module | Proof Status |
|---|---|---|---|---|
| **Theorem A** (Tropical Geometry) | Vector-valued tropical rational maps $G = f - g$ covered by $\le \mathrm{arrangementBound}(M, k) \le (M+1)^k$ affine $k$-subspaces; Tropical S-REC & exact $(6, 3, 2)$ recovery | `tropical_piecewise_affine`, `theorem_A_tropical_srec`, `theorem_A_tropical_recovery` | `CSGM/Tropical.lean` | Unconditional geometry + explicit OSE/norm bridge |
| **Theorem B** (Matroid-Rank Arrangements) | Rank-factored layers $W_\ell = U_\ell V_\ell$ (rank $r_\ell \le k$) reduce region bound to $\prod_\ell \mathrm{arrangementBound}(c_\ell, r_\ell)$; exact rank-1 identity $f(c,1) = c+1$ & exponential $(c+1)^{(k-1)d}$ separation | `arrangementBound_one`, `rank_one_exponential_separation`, `rank_factored_hyperplane_arrangement`, `rank_plnet_piecewise_affine`, `theorem_B_matroid_rank_srec`, `theorem_B_matroid_rank_recovery` | `CSGM/MatroidRank.lean` | Unconditional geometry + explicit OSE/norm bridge |
| **Theorem C** (Graphic Arrangements & Acyclic Orientations) | Realizable strict sign patterns of graphic arrangements $\mathcal{A}_\Gamma$ are acyclic orientations (Stanley 1973); unconditional $k!$ permutation cover & graphic-layer S-REC / recovery | `graphic_strict_cell_acyclic`, `graphic_arrangement_factorial_cover`, `graphic_layer_piecewise_affine`, `theorem_C_graphic_srec`, `theorem_C_graphic_recovery` | `CSGM/Graphic.lean` | Unconditional combinatorics + explicit OSE/norm bridge |
| **Theorem D** (Coding Theory & Dimension Barrier) | S-REC preserves $r$-separated Euclidean codes; zero-slack S-REC on a linearly independent affine $k$-subspace forces $m \ge k$; operator-norm perturbation stability | `srec_packing_transfer`, `linIndep_le_dim`, `theorem_D_srec_dim_lower_bound`, `srec_perturbation_stability` | `CSGM/CodingBarrier.lean` | Unconditional |

## Unconditional Proofs vs. Explicit Probabilistic Bridge Hypotheses

In the paper (Section 1, p. 2), the authors note that the Gaussian matrix assumption is used *only* through standard distributional Johnson–Lindenstrauss, operator-norm, and oblivious subspace embedding concentration bounds. Rather than asserting these as global Lean `axiom`s, we make them **explicit, non-vacuous theorem hypotheses** in `CSGM/Prob.lean`:

- **Unconditionally formalized (no probabilistic assumptions at all)**:
  - Cauchy–Schwarz, $\ell_2$ triangle inequality, and Frobenius/entrywise operator-norm bound (`CSGM/Euclidean.lean`)
  - Exact geometric series $\sum_{i=0}^{\ell-1} 2^{-i} \le 2$ and $\sum_{i=0}^{\ell-1} i 2^{-i} \le 2$ (`CSGM/Field.lean`)
  - Lemma 8.1 (`CSGM/SREC.lean`), Deterministic Lemma 4.3 & exact $6,3,2,2$ constants at $\gamma = 4/5$ (`CSGM/Recovery.lean`)
  - Lemmas 8.4 & 8.5, Lipschitz image nets, Deterministic Lemma 8.2 chaining, Deterministic Lemma 4.1 (`CSGM/Lipschitz.lean`)
  - Full geometric Lemma 8.3 hyperplane arrangement theorem (`CSGM/Hyperplane.lean`)
  - Piecewise-affine union-of-$k$-subspaces decomposition (`plnet_piecewise_affine`), pairwise difference $(2k+1)$-subspace covering (`affineMap_diff_inSpan`), Deterministic Lemma 4.2 (`CSGM/ReLU.lean`)
  - Zero-axiom constructions of `CSGM.Q` (`CSGM/Rat.lean`) and Dedekind reals `CSGM.Real` (`CSGM/Real.lean`)
- **Explicit probabilistic bridge hypotheses** (passed as arguments to the probabilistic versions of Lemmas 4.1, 4.2, 4.3, 8.2 and Theorems 1.1, 1.2):
  - `HasNormUpperBound`: $\mathbb{P}(\|Ax\|_2 \le 2\|x\|_2) \ge 1 - p$ (Lemma 4.3, Hypothesis (2))
  - `HasDistJLLower` / `HasDistJLUpper`: distributional JL lower/upper tails (Lemmas 8.2 & 4.1)
  - `HasOpNormBound`: $\mathbb{P}(\|A\| \le M_A) \ge 1 - p_{\text{op}}$ (Vershynin Cor. 5.35, Lemma 8.2)
  - `HasObliviousSubspaceEmbedding`: $\mathbb{P}(\forall v \in U, \|Av\|_2 \ge (1-\alpha)\|v\|_2) \ge 1 - p_{\text{sub}}$ for $\dim U \le 2k+1$ (Lemma 4.2)

### Subtle Rigor Improvements Over the Paper's Appendix Sketches
1. **Lemma 4.2 pairwise union bound**: To conclude $\mathrm{S\text{-}REC}(G(\mathbb{R}^k), 1-\alpha, 0)$ for *all* pairs $x_1, x_2 \in G(\mathbb{R}^k)$ (possibly lying in *different* $k$-faces), we union bound over all $N^2 \le f(c, k)^{2d} \le (c+1)^{2kd}$ pairwise difference subspaces of dimension $\le 2k+1$ (preserving $m = \Omega(kd \log c / \alpha^2)$ while closing the cross-face gap).
2. **Lemma 8.2 chaining triangle factor**: Using $x_i \in N_i$ closest to $x$ gives $\|x_{i+1} - x_i\|_2 \le \frac{3}{2}\delta_i$ rigorously by the triangle inequality, yielding the explicit constant $3(1 + C_0) + 3 C_1 + M_A / 2^\ell$.
3. **Lemma 8.3 boundary points**: Points lying on hyperplanes (e.g., at ReLU kinks) are covered rigorously via a finite-avoidance perturbation lemma in any ordered field, guaranteeing every $z \in \mathbb{R}^k$ lies in a closed cell of one of the $\le f(c, k)$ regions.

## Module Layout

- `CSGM/Field.lean` — `OrderedField`, `SqrtField`, `finSum`, `natSum`, exact geometric & arithmetico-geometric series bounds
- `CSGM/Euclidean.lean` — `Vec`, `Mat`, inner product, $\ell_2$-norm, Cauchy–Schwarz, triangle inequality, entrywise operator-norm bound
- `CSGM/Prob.lean` — `ProbSpace`, finite union bounds, Dirac witness, Definition 2 (`IsSubgamma`), JL/OSE bridge predicates
- `CSGM/SREC.lean` — Definition 1 (`SatisfiesSREC`), Lemma 8.1
- `CSGM/Recovery.lean` — Lemma 4.3 (deterministic & probabilistic), $\gamma = 4/5$ exact constants
- `CSGM/Lipschitz.lean` — Lemmas 8.4, 8.5, 8.2, 4.1, and Theorem 1.2 (including end-to-end wiring)
- `CSGM/Hyperplane.lean` — Lemma 8.3 (exact recurrence, polynomial bound, full geometric proof)
- `CSGM/ReLU.lean` — 2-piece piecewise-linear activations (`relu`, `leakyRelu`), `PLNet`, union of affine subspaces, Lemma 4.2, and Theorem 1.1 (including end-to-end wiring)
- `CSGM/Rat.lean` — Zero-dependency exact rationals `CSGM.Q` (`OrderedField`)
- `CSGM/Real.lean` — Zero-dependency Dedekind reals `CSGM.Real` (`SqrtField`)
- `CSGM/Tropical.lean` — Theorem A: tropical polynomials, tropical rational maps, normal-fan pairwise-comparison bound, Tropical S-REC & recovery
- `CSGM/MatroidRank.lean` — Theorem B: rank-factored hyperplane arrangements, bottleneck/LoRA `RankPLNet`, exact rank-1 separation, Matroid-Rank S-REC & recovery
- `CSGM/Graphic.lean` — Theorem C: graphic arrangements, acyclic orientations, unconditional $k!$ permutation cover, Graphic-Layer S-REC & recovery
- `CSGM/CodingBarrier.lean` — Theorem D: Euclidean code/packing transfer, unconditional $m \ge k$ dimension barrier via Gaussian elimination, S-REC perturbation stability
- `CSGM.lean` — Root library re-exporting all 14 modules
- `Statements.lean` — Headline theorem index, non-vacuity witness `example`s over `CSGM.Real`, and `#print axioms` audit

## Build & Verification

```bash
lake build
lake env lean Statements.lean
```
