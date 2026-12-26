/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models"
(Ashish Bora, Ajil Jalal, Eric Price, Alexandros G. Dimakis, ICML 2017 / arXiv:1703.03208).

This file checks every headline Definition, Lemma, and Theorem in exact 1-to-1
correspondence with the paper, verifies concrete instantiation over `CSGM.Real`,
and audits `#print axioms` on every headline declaration.
-/
import CSGM

open CSGM

/-! ## 1. Non-Vacuity Witnesses (Zero Custom Axioms) -/

#check (inferInstance : OrderedField CSGM.Q)
#check (inferInstance : SqrtField CSGM.Real)
#check (@ProbSpace.pointMass Unit CSGM.Real _ ())

/-! ## 2. Paper Definitions, Lemmas, and Theorems -/

-- Definition 1 (Section 4, p. 3): Set-Restricted Eigenvalue Condition S-REC(S, γ, δ)
#check @SatisfiesSREC

-- Definition 2 (Appendix A, p. 13): Subgamma random variable
#check @IsSubgamma

-- Lemma 8.1 (Appendix A, p. 13): S-REC pairwise distance bound
#check @lemma_8_1_pairwise_bound

-- Lemma 4.3 (Section 4, p. 4 & Appendix A.3, p. 18): S-REC + norm preservation ⇒ recovery
#check @lemma_4_3_deterministic
#check @lemma_4_3_recovery
#check @recovery_constants_four_fifths

-- Lemma 8.4 (Appendix A.4, p. 18): Composition of Lipschitz functions
#check @lemma_8_4_lipschitz_comp

-- Lemma 8.5 (Appendix A.4, p. 18): Lipschitz bound `(M c w_max)^d` for `d`-layer neural networks
#check @lemma_8_5_neural_net_lipschitz

-- Lemma 8.2 (Appendix A.1, pp. 13–15): Chaining nearest-neighbor projection bound
#check @lemma_8_2_chaining_deterministic
#check @lemma_8_2_chaining_prob

-- Lemma 4.1 (Section 4, p. 4 & Appendix A.1, pp. 15–16): S-REC for L-Lipschitz generators
#check @lemma_4_1_lipschitz_srec_deterministic
#check @lemma_4_1_lipschitz_srec

-- Lemma 8.3 (Appendix A.2, p. 17): Hyperplane arrangement region bound `f(c, k) ≤ (c + 1)^k`
#check @arrangementBound
#check @arrangementBound_le_pow
#check @lemma_8_3_strict_regions
#check @lemma_8_3_hyperplane_arrangement

-- Lemma 4.2 (Section 4, p. 4 & Appendix A.2, p. 17): S-REC for d-layer ReLU / piecewise-linear nets
#check @plnet_piecewise_affine
#check @arrangementBound_pow_le
#check @affineMap_diff_inSpan
#check @lemma_4_2_relu_srec_deterministic
#check @lemma_4_2_relu_srec

-- Theorem 1.1 (Section 1, p. 2): Main recovery theorem for ReLU / piecewise-linear networks
#check @theorem_1_1_relu_recovery
#check @theorem_1_1_end_to_end

-- Theorem 1.2 (Section 1, p. 2): Main recovery theorem for L-Lipschitz generative models
#check @theorem_1_2_lipschitz_recovery
#check @theorem_1_2_end_to_end

/-! ## 3. Concrete Instantiation at `CSGM.Real` -/

example {m n : Nat} (A : Mat CSGM.Real m n) (S : Vec CSGM.Real n → Prop)
    (y : Vec CSGM.Real m) (γ δ ε₁ ε₂ : CSGM.Real) (hγ : (0 : CSGM.Real) < γ)
    (hSREC : SatisfiesSREC A S γ δ) {x₁ x₂ : Vec CSGM.Real n} (hx₁ : S x₁) (hx₂ : S x₂)
    (h1 : norm (vecSub (matVec A x₁) y) ≤ ε₁) (h2 : norm (vecSub (matVec A x₂) y) ≤ ε₂) :
    norm (vecSub x₁ x₂) ≤ (ε₁ + ε₂ + δ) / γ :=
  lemma_8_1_pairwise_bound hγ hSREC hx₁ hx₂ h1 h2

example (c d k n : Nat) (G : PLNet CSGM.Real c d k n) :
    ∃ pieces : List (AffineMap CSGM.Real k n),
      pieces.length ≤ (arrangementBound c k) ^ d ∧
      ∀ z : Vec CSGM.Real k, ∃ F ∈ pieces, G.eval z = F.eval z :=
  plnet_piecewise_affine G

/-! ## 4. Axiom Audit (Standard Axioms Only: `propext`, `Classical.choice`, `Quot.sound`) -/

#print axioms lemma_8_1_pairwise_bound
#print axioms lemma_4_3_deterministic
#print axioms lemma_4_3_recovery
#print axioms recovery_constants_four_fifths
#print axioms lemma_8_4_lipschitz_comp
#print axioms lemma_8_5_neural_net_lipschitz
#print axioms lemma_8_2_chaining_deterministic
#print axioms lemma_8_2_chaining_prob
#print axioms lemma_4_1_lipschitz_srec_deterministic
#print axioms lemma_4_1_lipschitz_srec
#print axioms arrangementBound_le_pow
#print axioms lemma_8_3_strict_regions
#print axioms lemma_8_3_hyperplane_arrangement
#print axioms plnet_piecewise_affine
#print axioms affineMap_diff_inSpan
#print axioms lemma_4_2_relu_srec_deterministic
#print axioms lemma_4_2_relu_srec
#print axioms theorem_1_1_relu_recovery
#print axioms theorem_1_1_end_to_end
#print axioms theorem_1_2_lipschitz_recovery
#print axioms theorem_1_2_end_to_end
