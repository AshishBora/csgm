/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module formalizes:
- Definition 1: Set-Restricted Eigenvalue Condition `S-REC(S, γ, δ)`
- Lemma 8.1: S-REC pairwise distance bound from measurement residuals
-/
import CSGM.Euclidean

namespace CSGM

section SREC

variable {R : Type} [SqrtField R]

/-- **Definition 1** (Section 4, p. 3):
    Set-Restricted Eigenvalue Condition `S-REC(S, γ, δ)`.
    A matrix `A ∈ R^{m × n}` satisfies `S-REC(S, γ, δ)` if for all `x₁, x₂ ∈ S`,
    `‖A(x₁ - x₂)‖₂ ≥ γ ‖x₁ - x₂‖₂ - δ`. -/
def SatisfiesSREC {m n : Nat} (A : Mat R m n) (S : Vec R n → Prop) (γ δ : R) : Prop :=
  ∀ x₁ x₂ : Vec R n, S x₁ → S x₂ →
    γ * norm (vecSub x₁ x₂) - δ ≤ norm (matVec A (vecSub x₁ x₂))

/-- Monotonicity of S-REC with respect to subsets `S' ⊆ S`. -/
theorem srec_mono_set {m n : Nat} {A : Mat R m n} {S S' : Vec R n → Prop} {γ δ : R}
    (hA : SatisfiesSREC A S γ δ) (hsub : ∀ x, S' x → S x) :
    SatisfiesSREC A S' γ δ :=
  fun x₁ x₂ hx₁ hx₂ => hA x₁ x₂ (hsub x₁ hx₁) (hsub x₂ hx₂)

/-- Monotonicity of S-REC with respect to smaller `γ'` and larger `δ'`. -/
theorem srec_mono_params {m n : Nat} {A : Mat R m n} {S : Vec R n → Prop}
    {γ γ' δ δ' : R}
    (hA : SatisfiesSREC A S γ δ) (hγ : γ' ≤ γ) (hδ : δ ≤ δ') :
    SatisfiesSREC A S γ' δ' := by
  intro x₁ x₂ hx₁ hx₂
  have h1 : γ' * norm (vecSub x₁ x₂) ≤ γ * norm (vecSub x₁ x₂) :=
    OrderedField.mul_le_mul_of_nonneg_right hγ (norm_nonneg _)
  have h2 : γ' * norm (vecSub x₁ x₂) - δ' ≤ γ * norm (vecSub x₁ x₂) - δ :=
    OrderedField.sub_le_sub h1 hδ
  exact OrderedField.le_trans h2 (hA x₁ x₂ hx₁ hx₂)

/-- **Lemma 8.1** (Appendix A, p. 13):
    If `A` satisfies `S-REC(S, γ, δ)` with `γ > 0`, and `x₁, x₂ ∈ S` satisfy
    `‖A x₁ - y‖₂ ≤ ε₁` and `‖A x₂ - y‖₂ ≤ ε₂`, then
    `‖x₁ - x₂‖₂ ≤ (ε₁ + ε₂ + δ) / γ`. -/
theorem lemma_8_1_pairwise_bound {m n : Nat}
    {A : Mat R m n} {S : Vec R n → Prop} {y : Vec R m} {γ δ ε₁ ε₂ : R}
    (hγ : (0 : R) < γ)
    (hSREC : SatisfiesSREC A S γ δ)
    {x₁ x₂ : Vec R n} (hx₁ : S x₁) (hx₂ : S x₂)
    (h1 : norm (vecSub (matVec A x₁) y) ≤ ε₁)
    (h2 : norm (vecSub (matVec A x₂) y) ≤ ε₂) :
    norm (vecSub x₁ x₂) ≤ (ε₁ + ε₂ + δ) / γ := by
  rw [OrderedField.le_div_iff hγ]
  have hsrec := hSREC x₁ x₂ hx₁ hx₂
  -- `γ * ‖x₁ - x₂‖ ≤ ‖A(x₁ - x₂)‖ + δ`
  have hstep1 : norm (vecSub x₁ x₂) * γ ≤ norm (matVec A (vecSub x₁ x₂)) + δ := by
    rw [OrderedField.mul_comm]
    have hadd := OrderedField.add_le_add_right hsrec δ
    have hcancel : γ * norm (vecSub x₁ x₂) - δ + δ = γ * norm (vecSub x₁ x₂) := by
      show γ * norm (vecSub x₁ x₂) + -δ + δ = γ * norm (vecSub x₁ x₂)
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [hcancel] at hadd
    exact hadd
  -- `‖A(x₁ - x₂)‖ = ‖(A x₁ - y) - (A x₂ - y)‖ ≤ ‖A x₁ - y‖ + ‖A x₂ - y‖ ≤ ε₁ + ε₂`
  have hstep2 : norm (matVec A (vecSub x₁ x₂)) ≤ ε₁ + ε₂ := by
    rw [matVec_sub, vecSub_eq_sub_sub (matVec A x₁) (matVec A x₂) y]
    exact OrderedField.le_trans (norm_sub_le _ _) (OrderedField.add_le_add h1 h2)
  exact OrderedField.le_trans hstep1 (OrderedField.add_le_add_right hstep2 δ)

end SREC

end CSGM
