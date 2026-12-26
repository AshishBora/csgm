/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module formalizes:
- Approximate measurement-error minimizers
- Deterministic Lemma 4.3 (S-REC + fixed-vector norm preservation => recovery)
- Probabilistic Lemma 4.3 (with probability ≥ 1 - 2p)
- Exact paper-constant specialization at γ = 4/5 (giving constants 6, 3, 2, 2)
-/
import CSGM.SREC
import CSGM.Prob

namespace CSGM

section Recovery

variable {R : Type} [SqrtField R]

/-- `xhat ∈ S` is an `ε`-approximate minimizer of `‖y - A x‖₂` over `x ∈ S`. -/
def IsApproxMinimizer {m n : Nat} (S : Vec R n → Prop) (A : Mat R m n)
    (y : Vec R m) (xhat : Vec R n) (ε : R) : Prop :=
  S xhat ∧ ∀ x : Vec R n, S x →
    norm (vecSub y (matVec A xhat)) ≤ norm (vecSub y (matVec A x)) + ε

/-- **Deterministic Lemma 4.3** (Section 4, p. 4 & Appendix A.3, p. 18):
    Suppose `A` satisfies `S-REC(S, γ, δ)` with `γ > 0`, `y = A x* + η`,
    `xhat ∈ S` is an `ε`-approximate minimizer of `‖y - A x‖₂` over `S`,
    and `x ∈ S` satisfies `‖A(x - x*)‖₂ ≤ 2 ‖x - x*‖₂`.
    Then:
      `‖xhat - x*‖₂ ≤ (4/γ + 1) ‖x* - x‖₂ + (1/γ) (2 ‖η‖₂ + ε + δ)`. -/
theorem lemma_4_3_deterministic {m n : Nat}
    {A : Mat R m n} {S : Vec R n → Prop} {γ δ ε : R}
    (hγ : (0 : R) < γ)
    (hSREC : SatisfiesSREC A S γ δ)
    {xstar x xhat : Vec R n} {η : Vec R m}
    (hx : S x)
    (hmin : IsApproxMinimizer S A (vecAdd (matVec A xstar) η) xhat ε)
    (hnorm : norm (matVec A (vecSub x xstar)) ≤ (2 : R) * norm (vecSub x xstar)) :
    norm (vecSub xhat xstar)
      ≤ ((4 : R) / γ + 1) * norm (vecSub xstar x)
        + ((1 : R) / γ) * ((2 : R) * norm η + ε + δ) := by
  let y := vecAdd (matVec A xstar) η
  have hhat_mem : S xhat := hmin.1
  have hhat_opt : norm (vecSub y (matVec A xhat)) ≤ norm (vecSub y (matVec A x)) + ε :=
    hmin.2 x hx
  -- Step 1: Bound `‖A x - y‖ = ‖A(x - x*) - η‖ ≤ ‖A(x - x*)‖ + ‖η‖`
  have hAxy : norm (vecSub (matVec A x) y) ≤ norm (matVec A (vecSub x xstar)) + norm η := by
    have heq : vecSub (matVec A x) y = vecSub (matVec A (vecSub x xstar)) η := by
      funext i
      rw [matVec_sub]
      show matVec A x i + -(matVec A xstar i + η i) = (matVec A x i + -(matVec A xstar i)) + -(η i)
      rw [OrderedField.neg_add, OrderedField.add_assoc]
    rw [heq]
    exact norm_sub_le _ _
  -- Step 2: Apply Lemma 8.1 to `x` and `xhat`
  have h81 : norm (vecSub x xhat)
      ≤ (norm (vecSub (matVec A x) y) + (norm (vecSub (matVec A x) y) + ε) + δ) / γ := by
    apply lemma_8_1_pairwise_bound hγ hSREC hx hhat_mem (OrderedField.le_refl _)
    rw [norm_sub_comm (matVec A xhat) y, norm_sub_comm (matVec A x) y]
    exact hhat_opt
  -- Step 3: Simplify numerator using `2 ‖A x - y‖ ≤ 4 ‖x* - x‖ + 2 ‖η‖`
  have h2Axy : norm (vecSub (matVec A x) y) + (norm (vecSub (matVec A x) y) + ε) + δ
      ≤ (4 : R) * norm (vecSub xstar x) + ((2 : R) * norm η + ε + δ) := by
    have hsum : norm (vecSub (matVec A x) y) + norm (vecSub (matVec A x) y)
        ≤ (4 : R) * norm (vecSub xstar x) + (2 : R) * norm η := by
      have h1 : norm (vecSub (matVec A x) y) ≤ (2 : R) * norm (vecSub xstar x) + norm η := by
        rw [norm_sub_comm x xstar] at hnorm
        exact OrderedField.le_trans hAxy (OrderedField.add_le_add_right hnorm (norm η))
      have h2 := OrderedField.add_le_add h1 h1
      have h4 : (2 : R) * norm (vecSub xstar x) + norm η
          + ((2 : R) * norm (vecSub xstar x) + norm η)
          = (4 : R) * norm (vecSub xstar x) + (2 : R) * norm η := by
        have h22 : (2 : R) + (2 : R) = (4 : R) := by
          show ((1 : R) + 1) + ((1 : R) + 1) = (1 : R) + 1 + 1 + 1
          rw [← OrderedField.add_assoc]
        have h11 : (1 : R) + (1 : R) = (2 : R) := rfl
        calc ((2 : R) * norm (vecSub xstar x) + norm η) + ((2 : R) * norm (vecSub xstar x) + norm η)
            = ((2 : R) * norm (vecSub xstar x) + (2 : R) * norm (vecSub xstar x))
                + (norm η + norm η) := by
                rw [OrderedField.add_assoc, ← OrderedField.add_assoc (norm η),
                    OrderedField.add_comm (norm η) ((2 : R) * norm (vecSub xstar x)),
                    OrderedField.add_assoc ((2 : R) * norm (vecSub xstar x)),
                    ← OrderedField.add_assoc]
          _ = ((2 : R) + (2 : R)) * norm (vecSub xstar x) + ((1 : R) + (1 : R)) * norm η := by
                rw [OrderedField.right_distrib, OrderedField.right_distrib, OrderedField.one_mul]
          _ = (4 : R) * norm (vecSub xstar x) + (2 : R) * norm η := by rw [h22, h11]
      rw [h4] at h2
      exact h2
    have hreassoc : norm (vecSub (matVec A x) y) + (norm (vecSub (matVec A x) y) + ε) + δ
        = (norm (vecSub (matVec A x) y) + norm (vecSub (matVec A x) y)) + ε + δ := by
      rw [← OrderedField.add_assoc (norm (vecSub (matVec A x) y))]
    rw [hreassoc]
    have h3 := OrderedField.add_le_add_right (OrderedField.add_le_add_right hsum ε) δ
    have hreassoc2 : ((4 : R) * norm (vecSub xstar x) + (2 : R) * norm η) + ε + δ
        = (4 : R) * norm (vecSub xstar x) + ((2 : R) * norm η + ε + δ) := by
      rw [OrderedField.add_assoc ((4 : R) * norm (vecSub xstar x)),
          OrderedField.add_assoc ((4 : R) * norm (vecSub xstar x))]
    rw [hreassoc2] at h3
    exact h3
  have hdist : norm (vecSub x xhat)
      ≤ ((4 : R) * norm (vecSub xstar x) + ((2 : R) * norm η + ε + δ)) / γ :=
    OrderedField.le_trans h81 (OrderedField.div_le_div_of_nonneg_right h2Axy (OrderedField.le_of_lt hγ))
  -- Step 4: Triangle inequality `‖xhat - x*‖ ≤ ‖x* - x‖ + ‖x - xhat‖`
  have htri : norm (vecSub xhat xstar) ≤ norm (vecSub xstar x) + norm (vecSub x xhat) := by
    rw [norm_sub_comm xhat xstar]
    exact norm_triangle xstar x xhat
  have hfinal := OrderedField.le_trans htri (OrderedField.add_le_add_left hdist (norm (vecSub xstar x)))
  -- Step 5: Algebraic rearrangement of RHS
  have hrhs : norm (vecSub xstar x) + ((4 : R) * norm (vecSub xstar x) + ((2 : R) * norm η + ε + δ)) / γ
      = ((4 : R) / γ + 1) * norm (vecSub xstar x) + ((1 : R) / γ) * ((2 : R) * norm η + ε + δ) := by
    rw [OrderedField.add_div, OrderedField.right_distrib, OrderedField.one_mul]
    have h4mul : ((4 : R) * norm (vecSub xstar x)) / γ = ((4 : R) / γ) * norm (vecSub xstar x) := by
      show ((4 : R) * norm (vecSub xstar x)) * OrderedField.inv γ
          = ((4 : R) * OrderedField.inv γ) * norm (vecSub xstar x)
      rw [OrderedField.mul_assoc, OrderedField.mul_comm (norm (vecSub xstar x)),
          ← OrderedField.mul_assoc]
    have h1mul : ((2 : R) * norm η + ε + δ) / γ = ((1 : R) / γ) * ((2 : R) * norm η + ε + δ) := by
      show ((2 : R) * norm η + ε + δ) * OrderedField.inv γ
          = ((1 : R) * OrderedField.inv γ) * ((2 : R) * norm η + ε + δ)
      rw [OrderedField.one_mul, OrderedField.mul_comm]
    rw [h4mul, h1mul, ← OrderedField.add_assoc,
        OrderedField.add_comm (norm (vecSub xstar x)) (((4 : R) / γ) * norm (vecSub xstar x))]
  rw [← hrhs]
  exact hfinal

/-- **Probabilistic Lemma 4.3** (Section 4, p. 4 & Appendix A.3, p. 18):
    Let `A(ω) ∈ R^{m × n}` be a random matrix that:
    (1) satisfies `S-REC(S, γ, δ)` with probability `≥ 1 - p`, and
    (2) has `HasNormUpperBound P A p` (for every fixed `v`, `ℙ(‖A v‖₂ ≤ 2 ‖v‖₂) ≥ 1 - p`).
    Then for any fixed `x* ∈ Rⁿ`, any fixed `x ∈ S` (e.g. `x = argmin_{u ∈ S} ‖x* - u‖₂`),
    and any noise `η ∈ Rᵐ`, with probability at least `1 - 2p`, EVERY `ε`-approximate
    minimizer `xhat ∈ S` of `‖(A x* + η) - A u‖₂` satisfies:
      `‖xhat - x*‖₂ ≤ (4/γ + 1) ‖x* - x‖₂ + (1/γ) (2 ‖η‖₂ + ε + δ)`. -/
theorem lemma_4_3_recovery {Ω : Type} {m n : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n) (S : Vec R n → Prop)
    {γ δ ε p : R} (hγ : (0 : R) < γ)
    (hSREC_prob : 1 - p ≤ P.prob (fun ω => SatisfiesSREC (A ω) S γ δ))
    (hNorm_prob : HasNormUpperBound P A p)
    (xstar x : Vec R n) (hx : S x) (η : Vec R m) :
    1 - (2 : R) * p ≤ P.prob (fun ω =>
      ∀ xhat : Vec R n,
        IsApproxMinimizer S (A ω) (vecAdd (matVec (A ω) xstar) η) xhat ε →
        norm (vecSub xhat xstar)
          ≤ ((4 : R) / γ + 1) * norm (vecSub xstar x)
            + ((1 : R) / γ) * ((2 : R) * norm η + ε + δ)) := by
  have h2p : (2 : R) * p = p + p := by
    show ((1 : R) + 1) * p = p + p
    rw [OrderedField.right_distrib, OrderedField.one_mul]
  rw [h2p]
  have hinter := ProbSpace.prob_inter_ge P hSREC_prob (hNorm_prob (vecSub x xstar))
  refine OrderedField.le_trans hinter (P.prob_mono ?_)
  intro ω ⟨hsrec, hnorm⟩ xhat hmin
  exact lemma_4_3_deterministic hγ hsrec hx hmin hnorm

/-- Specialization of the Lemma 4.3 constants at `γ = 4/5` (i.e., `α = 1/5`):
    `4/γ + 1 = 6`, `2/γ = 5/2 ≤ 3`, `1/γ = 5/4 ≤ 2`.
    This yields the exact constants `6, 3, 2, 2` of Theorems 1.1 and 1.2! -/
theorem recovery_constants_four_fifths {a b c d : R}
    (hb : (0 : R) ≤ b) (hc : (0 : R) ≤ c) (hd : (0 : R) ≤ d) :
    ((4 : R) / ((4 : R) / (5 : R)) + 1) * a
      + ((1 : R) / ((4 : R) / (5 : R))) * ((2 : R) * b + c + d)
      ≤ (6 : R) * a + (3 : R) * b + (2 : R) * c + (2 : R) * d := by
  have h4pos : (0 : R) < (4 : R) := OrderedField.ofNat_pos (n := 4) (by decide)
  have h5pos : (0 : R) < (5 : R) := OrderedField.ofNat_pos (n := 5) (by decide)
  have h4ne : (4 : R) ≠ 0 := OrderedField.ne_of_gt h4pos
  have h5ne : (5 : R) ≠ 0 := OrderedField.ne_of_gt h5pos
  have h45pos : (0 : R) < (4 : R) / (5 : R) := OrderedField.div_pos h4pos h5pos
  have h45ne : (4 : R) / (5 : R) ≠ 0 := OrderedField.ne_of_gt h45pos
  have hinv45 : (1 : R) / ((4 : R) / (5 : R)) = (5 : R) / (4 : R) := by
    apply OrderedField.le_antisymm
    · rw [OrderedField.div_le_iff h45pos]
      have h1 : ((5 : R) / (4 : R)) * ((4 : R) / (5 : R)) = 1 := by
        show ((5 : R) * OrderedField.inv (4 : R)) * ((4 : R) * OrderedField.inv (5 : R)) = 1
        rw [OrderedField.mul_assoc (5 : R), ← OrderedField.mul_assoc (OrderedField.inv (4 : R)),
            OrderedField.inv_mul_cancel h4ne, OrderedField.one_mul,
            OrderedField.mul_inv_cancel (5 : R) h5ne]
      rw [h1]; exact OrderedField.le_refl 1
    · rw [OrderedField.le_div_iff h45pos]
      have h1 : ((5 : R) / (4 : R)) * ((4 : R) / (5 : R)) = 1 := by
        show ((5 : R) * OrderedField.inv (4 : R)) * ((4 : R) * OrderedField.inv (5 : R)) = 1
        rw [OrderedField.mul_assoc (5 : R), ← OrderedField.mul_assoc (OrderedField.inv (4 : R)),
            OrderedField.inv_mul_cancel h4ne, OrderedField.one_mul,
            OrderedField.mul_inv_cancel (5 : R) h5ne]
      rw [h1]; exact OrderedField.le_refl 1
  have h4div45 : (4 : R) / ((4 : R) / (5 : R)) = (5 : R) := by
    have hmul : (4 : R) / ((4 : R) / (5 : R)) = (4 : R) * ((1 : R) / ((4 : R) / (5 : R))) := by
      show (4 : R) * OrderedField.inv ((4 : R) / (5 : R))
          = (4 : R) * ((1 : R) * OrderedField.inv ((4 : R) / (5 : R)))
      rw [OrderedField.one_mul]
    rw [hmul, hinv45, OrderedField.div_mul_cancel h4ne]
  have h51 : (5 : R) + 1 = (6 : R) := rfl
  rw [h4div45, h51, hinv45]
  -- Expand `(5/4) * (2b + c + d) = (5/4)*(2b) + (5/4)*c + (5/4)*d`
  rw [OrderedField.left_distrib, OrderedField.left_distrib]
  have hb_le : ((5 : R) / (4 : R)) * ((2 : R) * b) ≤ (3 : R) * b := by
    rw [← OrderedField.mul_assoc]
    apply OrderedField.mul_le_mul_of_nonneg_right _ hb
    have h52 : ((5 : R) / (4 : R)) * (2 : R) ≤ (3 : R) := by
      have hcomm : ((5 : R) / (4 : R)) * (2 : R) = ((5 : R) * (2 : R)) / (4 : R) := by
        show ((5 : R) * OrderedField.inv (4 : R)) * (2 : R) = ((5 : R) * (2 : R)) * OrderedField.inv (4 : R)
        rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv (4 : R)) (2 : R),
            ← OrderedField.mul_assoc]
      rw [hcomm, OrderedField.div_le_iff h4pos]
      have h10 : (5 : R) * (2 : R) = ofNat R 10 := (OrderedField.ofNat_mul 5 2).symm
      have h12 : (3 : R) * (4 : R) = ofNat R 12 := (OrderedField.ofNat_mul 3 4).symm
      rw [h10, h12]
      exact OrderedField.ofNat_le_ofNat (by decide)
    exact h52
  have h54_le_2 : (5 : R) / (4 : R) ≤ (2 : R) := by
    rw [OrderedField.div_le_iff h4pos]
    have h8 : (2 : R) * (4 : R) = ofNat R 8 := (OrderedField.ofNat_mul 2 4).symm
    rw [h8]
    exact OrderedField.ofNat_le_ofNat (by decide)
  have hc_le : ((5 : R) / (4 : R)) * c ≤ (2 : R) * c :=
    OrderedField.mul_le_mul_of_nonneg_right h54_le_2 hc
  have hd_le : ((5 : R) / (4 : R)) * d ≤ (2 : R) * d :=
    OrderedField.mul_le_mul_of_nonneg_right h54_le_2 hd
  have hsum := OrderedField.add_le_add (OrderedField.add_le_add hb_le hc_le) hd_le
  have hfull := OrderedField.add_le_add_left hsum ((6 : R) * a)
  rw [OrderedField.add_assoc ((6 : R) * a) ((3 : R) * b),
      OrderedField.add_assoc ((6 : R) * a)]
  exact hfull

end Recovery

end CSGM
