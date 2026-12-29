/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
cross-area bridges from "Compressed Sensing using Generative Models" (Bora et al., ICML 2017).

This module formalizes **Theorem D (Coding-Theoretic Packing Transfer, Zero-Slack
Dimension Barrier `m ≥ k`, and Perturbation Stability of S-REC)**:
- Theorem D.1 (`srec_packing_transfer`): If `A` satisfies `S-REC(S, γ, δ)`, then `A` maps
  every `r`-separated Euclidean code `C ⊆ S` (with `γ r > δ`) injectively to a
  `(γ r - δ)`-separated code `A(C) ⊆ Rᵐ` of the same cardinality.
- Theorem D.2 (`srec_zero_slack_injective_on_subspace` & `srec_zero_slack_dim_lower_bound`):
  If `A ∈ R^{m × n}` satisfies zero-slack `S-REC(S, γ, 0)` (`γ > 0`) on a set `S`
  containing an affine `k`-subspace `p + span(v₁, ..., vₖ)` with linearly independent
  `v₁, ..., vₖ`, then `A` is injective on `span(v₁, ..., vₖ)` AND necessarily `m ≥ k`!
  (Proved unconditionally via Steinitz-style Gaussian elimination in `Vec R m`.)
- Theorem D.3 (`srec_perturbation_stability`): Operator-norm perturbation stability of S-REC.
-/
import CSGM.SREC

namespace CSGM

section CodingAndPerturbation

variable {R : Type} [SqrtField R]

/-- A finite `r`-separated Euclidean code (packing) inside `S ⊆ Rⁿ`. -/
def IsSeparatedCode {n N : Nat} (S : Vec R n → Prop) (C : Fin N → Vec R n) (r : R) : Prop :=
  (∀ i : Fin N, S (C i)) ∧
  (∀ i j : Fin N, i ≠ j → r ≤ norm (vecSub (C i) (C j)))

/-- **Theorem D.1 (Coding-Theoretic Packing Transfer)**:
    If `A ∈ R^{m × n}` satisfies `S-REC(S, γ, δ)` (`γ ≥ 0`) and `C : Fin N → Rⁿ` is an
    `r`-separated Euclidean code in `S`, then `A ∘ C : Fin N → Rᵐ` is a `(γ r - δ)`-separated
    code in `Rᵐ`. Moreover, whenever `δ < γ r`, `A ∘ C` is strictly injective on `Fin N`
    (preserving code cardinality `N`). -/
theorem srec_packing_transfer {m n N : Nat}
    {A : Mat R m n} {S : Vec R n → Prop} {γ δ r : R}
    (hγ : (0 : R) ≤ γ)
    (hSREC : SatisfiesSREC A S γ δ)
    {C : Fin N → Vec R n} (hC : IsSeparatedCode S C r) :
    (∀ i j : Fin N, i ≠ j → γ * r - δ ≤ norm (vecSub (matVec A (C i)) (matVec A (C j)))) ∧
    (δ < γ * r → ∀ i j : Fin N, matVec A (C i) = matVec A (C j) → i = j) := by
  have hsep : ∀ i j : Fin N, i ≠ j → γ * r - δ ≤ norm (vecSub (matVec A (C i)) (matVec A (C j))) := by
    intro i j hij
    rw [← matVec_sub]
    have h1 := OrderedField.mul_le_mul_of_nonneg_left (hC.2 i j hij) hγ
    have h2 := OrderedField.sub_le_sub_right h1 δ
    exact OrderedField.le_trans h2 (hSREC (C i) (C j) (hC.1 i) (hC.1 j))
  refine ⟨hsep, ?_⟩
  intro hpos i j heq
  apply Classical.byContradiction
  intro hne
  have h1 := hsep i j hne
  rw [heq, vecSub_self, norm_zero] at h1
  have h2 := OrderedField.add_le_add_right h1 δ
  have hl : γ * r - δ + δ = γ * r := by
    show γ * r + -δ + δ = γ * r
    rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
  rw [hl, OrderedField.zero_add] at h2
  exact OrderedField.not_le_of_lt hpos h2

/-- **Theorem D.3 (Perturbation Stability of S-REC)**:
    If `A` satisfies `S-REC(S, γ, δ)` and `A'` is a perturbed measurement matrix satisfying
    `‖(A - A')(x₁ - x₂)‖₂ ≤ η ‖x₁ - x₂‖₂` for all `x₁, x₂ ∈ S`, then `A'` satisfies
    `S-REC(S, γ - η, δ)`. -/
theorem srec_perturbation_stability {m n : Nat}
    {A A' : Mat R m n} {S : Vec R n → Prop} {γ δ η : R}
    (hSREC : SatisfiesSREC A S γ δ)
    (hpert : ∀ x₁ x₂ : Vec R n, S x₁ → S x₂ →
      norm (vecSub (matVec A (vecSub x₁ x₂)) (matVec A' (vecSub x₁ x₂)))
        ≤ η * norm (vecSub x₁ x₂)) :
    SatisfiesSREC A' S (γ - η) δ := by
  intro x₁ x₂ hx₁ hx₂
  let d := vecSub x₁ x₂
  have h1 := hSREC x₁ x₂ hx₁ hx₂
  have htri : norm (matVec A d) ≤ norm (vecSub (matVec A d) (matVec A' d)) + norm (matVec A' d) := by
    have heq : matVec A d = vecAdd (vecSub (matVec A d) (matVec A' d)) (matVec A' d) := by
      funext i
      show matVec A d i = (matVec A d i + -(matVec A' d i)) + matVec A' d i
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    have hadd := norm_add_le (vecSub (matVec A d) (matVec A' d)) (matVec A' d)
    rw [← heq] at hadd
    exact hadd
  have h2 := OrderedField.le_trans h1
    (OrderedField.le_trans htri (OrderedField.add_le_add_right (hpert x₁ x₂ hx₁ hx₂) _))
  -- Subtract `η * ‖d‖` from both sides
  have hsub := OrderedField.sub_le_sub_right h2 (η * norm d)
  have hl : (γ * norm d - δ) - η * norm d = (γ - η) * norm d - δ := by
    rw [OrderedField.sub_mul]
    show (γ * norm d + -δ) + -(η * norm d) = (γ * norm d + -(η * norm d)) + -δ
    rw [OrderedField.add_assoc, OrderedField.add_comm (-δ) (-(η * norm d)), ← OrderedField.add_assoc]
  have hr : (η * norm d + norm (matVec A' d)) - η * norm d = norm (matVec A' d) := by
    show (η * norm d + norm (matVec A' d)) + -(η * norm d) = norm (matVec A' d)
    rw [OrderedField.add_comm (η * norm d), OrderedField.add_assoc,
        OrderedField.add_right_neg, OrderedField.add_zero]
  rw [hl, hr] at hsub
  exact hsub

end CodingAndPerturbation

section DimensionBarrier

variable {R : Type} [OrderedField R]

/-- Linear combination `∑_{r : Fin k} c_r · B_r` in `Vec R n`. -/
def linComb {n k : Nat} (B : Fin k → Vec R n) (c : Fin k → R) : Vec R n :=
  fun j => finSum (fun r : Fin k => c r * B r j)

/-- A family `B : Fin k → Vec R n` is linearly independent if `linComb B c = 0 → c = 0`. -/
def IsLinIndep {n k : Nat} (B : Fin k → Vec R n) : Prop :=
  ∀ c : Fin k → R, linComb B c = vecZero n → ∀ r : Fin k, c r = 0

/-- Helper: `linComb` is preserved under matrix-vector multiplication:
    `A (∑ c_r B_r) = ∑ c_r (A B_r)`. -/
theorem matVec_linComb {m n k : Nat} (A : Mat R m n) (B : Fin k → Vec R n) (c : Fin k → R) :
    matVec A (linComb B c) = linComb (fun r => matVec A (B r)) c := by
  funext i
  unfold matVec linComb dot
  have hswap : ∀ {p q : Nat} (f : Fin p → Fin q → R),
      finSum (fun j : Fin p => finSum (fun r : Fin q => f j r))
        = finSum (fun r : Fin q => finSum (fun j : Fin p => f j r)) := by
    intro p
    induction p with
    | zero => intro q _; exact (finSum_zero q).symm
    | succ p' ihp =>
      intro q f
      show finSum (fun j : Fin p' => finSum (fun r : Fin q => f j.castSucc r))
           + finSum (fun r : Fin q => f (Fin.last p') r)
        = finSum (fun r : Fin q => finSum (fun j : Fin p' => f j.castSucc r) + f (Fin.last p') r)
      rw [finSum_add, ihp (fun j r => f j.castSucc r)]
  calc finSum (fun j : Fin n => A i j * finSum (fun r : Fin k => c r * B r j))
      = finSum (fun j : Fin n => finSum (fun r : Fin k => A i j * (c r * B r j))) :=
          finSum_congr fun j => (finSum_mul_left (A i j) _).symm
    _ = finSum (fun r : Fin k => finSum (fun j : Fin n => A i j * (c r * B r j))) :=
          hswap (fun j r => A i j * (c r * B r j))
    _ = finSum (fun r : Fin k => finSum (fun j : Fin n => c r * (A i j * B r j))) :=
          finSum_congr fun r => finSum_congr fun j => by
            rw [← OrderedField.mul_assoc, OrderedField.mul_comm (A i j) (c r), OrderedField.mul_assoc]
    _ = finSum (fun r : Fin k => c r * finSum (fun j : Fin n => A i j * B r j)) :=
          finSum_congr fun r => finSum_mul_left (c r) _

/-- Elementary dimension theorem over any `OrderedField R`:
    a linearly independent family of `k` vectors in `Vec R m` requires `k ≤ m`!
    Proved unconditionally by induction on `m` via Gaussian elimination on the last coordinate. -/
theorem linIndep_le_dim :
    ∀ {m k : Nat} (V : Fin k → Vec R m), IsLinIndep V → k ≤ m
  | 0, 0, _, _ => Nat.le_refl 0
  | 0, k + 1, V, hlin => by
    exfalso
    have hzero : linComb V (fun _ => (1 : R)) = vecZero 0 :=
      funext fun j => Fin.elim0 j
    have h1 := hlin (fun _ => (1 : R)) hzero ⟨0, Nat.zero_lt_succ k⟩
    exact OrderedField.zero_ne_one h1.symm
  | m + 1, 0, _, _ => Nat.zero_le (m + 1)
  | m + 1, k + 1, V, hlin => by
    -- Look at the last coordinate `Fin.last m` of all `k + 1` vectors `V r (Fin.last m)`
    by_cases hall0 : ∀ r : Fin (k + 1), V r (Fin.last m) = 0
    · -- All `k + 1` vectors live in `Vec R m`!
      let V' : Fin (k + 1) → Vec R m := fun r j => V r j.castSucc
      have hlin' : IsLinIndep V' := by
        intro c hc
        apply hlin c
        funext j
        by_cases hj : j = Fin.last m
        · subst hj
          show finSum (fun r : Fin (k + 1) => c r * V r (Fin.last m)) = 0
          calc finSum (fun r : Fin (k + 1) => c r * V r (Fin.last m))
              = finSum (fun _ : Fin (k + 1) => (0 : R)) :=
                  finSum_congr fun r => by rw [hall0 r, OrderedField.mul_zero]
            _ = 0 := finSum_zero _
        · have hlt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun h => hj (Fin.ext h))
          have hcj := congrFun hc ⟨j.val, hlt⟩
          have hjeq : (⟨j.val, hlt⟩ : Fin m).castSucc = j := Fin.ext rfl
          rw [← hjeq]
          exact hcj
      have hle := linIndep_le_dim V' hlin'
      exact Nat.le_trans hle (Nat.le_succ m)
    · -- Some vector `V p` has `V p (Fin.last m) ≠ 0`; eliminate the last coordinate from the other `k` vectors!
      obtain ⟨p, hp⟩ := Classical.not_forall.mp hall0
      -- Define `k` vectors in `Vec R m`: `W q j := V (succAbove p q) j.castSucc - (V (succAbove p q) (last m) / V p (last m)) * V p j.castSucc`
      let sa : Fin k → Fin (k + 1) := fun q => if q.val < p.val then q.castSucc else q.succ
      let α : Fin k → R := fun q => V (sa q) (Fin.last m) / V p (Fin.last m)
      let W : Fin k → Vec R m := fun q j => V (sa q) j.castSucc - α q * V p j.castSucc
      have hlinW : IsLinIndep W := by
        intro c hc
        -- Lift `c : Fin k → R` to `cfull : Fin (k + 1) → R` with `cfull (sa q) = c q` and `cfull p = -∑ c_q α_q`
        let cfull : Fin (k + 1) → R := fun r =>
          if h : r = p then -(finSum (fun q : Fin k => c q * α q))
          else if hlt : r.val < p.val then c ⟨r.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ p.isLt)⟩
          else c ⟨r.val - 1, by have : r.val ≠ p.val := fun heq => h (Fin.ext heq); omega⟩
        have hcfull_p : cfull p = -(finSum (fun q : Fin k => c q * α q)) := by
          dsimp only [cfull]; rw [dif_pos rfl]
        have hcfull_sa : ∀ q : Fin k, cfull (sa q) = c q := by
          intro q
          dsimp only [cfull, sa]
          by_cases hlt : q.val < p.val
          · rw [if_pos hlt]
            have hne : q.castSucc ≠ p := fun h => by
              have hv : q.val = p.val := congrArg Fin.val h
              omega
            have hlt' : q.castSucc.val < p.val := hlt
            rw [dif_neg hne, dif_pos hlt']; rfl
          · rw [if_neg hlt]
            have hne : q.succ ≠ p := fun h => by
              have hv : q.val + 1 = p.val := congrArg Fin.val h
              omega
            have hnotlt : ¬ (q.succ.val < p.val) := by show ¬ (q.val + 1 < p.val); omega
            rw [dif_neg hne, dif_neg hnotlt]
            exact congrArg c (Fin.ext (by show q.val + 1 - 1 = q.val; omega))
        -- Prove `linComb V cfull = 0` by splitting `finSum` at index `p`!
        have hsplit_p : ∀ f : Fin (k + 1) → R, finSum f = f p + finSum (fun q : Fin k => f (sa q)) := by
          intro f
          -- Reuse induction on `k` directly
          have hgen : ∀ {d : Nat} (f : Fin (d + 1) → R) (idx : Fin (d + 1)),
              finSum f = f idx + finSum (fun q : Fin d => f (if q.val < idx.val then q.castSucc else q.succ)) := by
            intro d
            induction d with
            | zero =>
              intro f idx
              have h0 : idx = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ idx.isLt))
              subst h0
              show (0 : R) + f ⟨0, _⟩ = f ⟨0, _⟩ + (0 : R)
              rw [OrderedField.zero_add, OrderedField.add_zero]
            | succ d' ihd =>
              intro f idx
              by_cases hlast : idx = Fin.last (d' + 1)
              · subst hlast
                show finSum (fun i : Fin (d' + 1) => f i.castSucc) + f (Fin.last (d' + 1))
                    = f (Fin.last (d' + 1)) + finSum (fun q : Fin (d' + 1) => f (if q.val < (Fin.last (d' + 1)).val then q.castSucc else q.succ))
                rw [OrderedField.add_comm]
                congr 1
                exact finSum_congr fun q => by
                  have hltq : q.val < (Fin.last (d' + 1)).val := q.isLt
                  rw [if_pos hltq]
              · have hlt : idx.val < d' + 1 := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp idx.isLt) (fun h => hlast (Fin.ext h))
                let idx' : Fin (d' + 1) := ⟨idx.val, hlt⟩
                have hpre := ihd (fun i : Fin (d' + 1) => f i.castSucc) idx'
                have hieq : idx'.castSucc = idx := Fin.ext rfl
                rw [hieq] at hpre
                show finSum (fun i : Fin (d' + 1) => f i.castSucc) + f (Fin.last (d' + 1))
                    = f idx + (finSum (fun q : Fin d' => f (if q.castSucc.val < idx.val then q.castSucc.castSucc else q.castSucc.succ))
                               + f (if (Fin.last d').val < idx.val then (Fin.last d').castSucc else (Fin.last d').succ))
                rw [hpre, OrderedField.add_assoc]
                congr 1
                have hnl : ¬ ((Fin.last d').val < idx.val) := by show ¬ (d' < idx.val); omega
                rw [if_neg hnl]
                have hlast_eq : (Fin.last d').succ = Fin.last (d' + 1) := Fin.ext rfl
                rw [hlast_eq]
                congr 1
                apply finSum_congr
                intro q
                by_cases hq : q.val < idx.val
                · have hq1 : q.val < idx'.val := hq
                  have hq2 : q.castSucc.val < idx.val := hq
                  rw [if_pos hq1, if_pos hq2]
                · have hq1 : ¬ (q.val < idx'.val) := hq
                  have hq2 : ¬ (q.castSucc.val < idx.val) := hq
                  rw [if_neg hq1, if_neg hq2]
                  exact congrArg f (Fin.ext rfl)
          exact hgen f p
        have hcomb0 : linComb V cfull = vecZero (m + 1) := by
          funext j
          show finSum (fun r : Fin (k + 1) => cfull r * V r j) = 0
          rw [hsplit_p, hcfull_p]
          have hsa_eq : finSum (fun q : Fin k => cfull (sa q) * V (sa q) j)
              = finSum (fun q : Fin k => c q * V (sa q) j) :=
            finSum_congr fun q => by rw [hcfull_sa q]
          rw [hsa_eq]
          by_cases hj : j = Fin.last m
          · subst hj
            have h1 : finSum (fun q : Fin k => c q * V (sa q) (Fin.last m))
                = finSum (fun q : Fin k => c q * α q) * V p (Fin.last m) := by
              rw [← finSum_mul_right]
              exact finSum_congr fun q => by
                dsimp only [α]
                rw [OrderedField.mul_assoc, OrderedField.mul_div_cancel hp]
            rw [h1, OrderedField.neg_mul, OrderedField.add_left_neg]
          · have hlt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun h => hj (Fin.ext h))
            let j' : Fin m := ⟨j.val, hlt⟩
            have hjeq : j'.castSucc = j := Fin.ext rfl
            rw [← hjeq]
            have hcj := congrFun hc j'
            show -(finSum (fun q : Fin k => c q * α q)) * V p j'.castSucc
                 + finSum (fun q : Fin k => c q * V (sa q) j'.castSucc) = 0
            have hW_exp : finSum (fun q : Fin k => c q * W q j')
                = finSum (fun q : Fin k => c q * V (sa q) j'.castSucc)
                  + -(finSum (fun q : Fin k => c q * α q)) * V p j'.castSucc := by
              have hterm : finSum (fun q : Fin k => c q * W q j')
                  = finSum (fun q : Fin k => c q * V (sa q) j'.castSucc + -(c q * α q * V p j'.castSucc)) :=
                finSum_congr fun q => by
                  dsimp only [W]
                  rw [OrderedField.mul_sub, ← OrderedField.mul_assoc (c q)]
                  rfl
              rw [hterm, finSum_add]
              congr 1
              calc finSum (fun q : Fin k => -(c q * α q * V p j'.castSucc))
                  = finSum (fun q : Fin k => (-1 : R) * (c q * α q * V p j'.castSucc)) :=
                      finSum_congr fun q => by rw [OrderedField.neg_mul, OrderedField.one_mul]
                _ = (-1 : R) * finSum (fun q : Fin k => (c q * α q) * V p j'.castSucc) := finSum_mul_left _ _
                _ = (-1 : R) * (finSum (fun q : Fin k => c q * α q) * V p j'.castSucc) := by rw [finSum_mul_right]
                _ = -(finSum (fun q : Fin k => c q * α q)) * V p j'.castSucc := by
                      rw [OrderedField.neg_mul, OrderedField.one_mul, OrderedField.neg_mul]
            rw [OrderedField.add_comm, ← hW_exp]
            exact hcj
        intro q
        rw [← hcfull_sa q]
        exact hlin cfull hcomb0 (sa q)
      have hle := linIndep_le_dim W hlinW
      exact Nat.succ_le_succ hle

end DimensionBarrier

section SRECDimensionBarrier

variable {R : Type} [SqrtField R]

/-- Helper: `norm u = 0 → u = vecZero n`. -/
theorem vec_eq_zero_of_norm_eq_zero {n : Nat} {u : Vec R n} (h : norm u = 0) : u = vecZero n := by
  have hsq : normSq u = 0 := by
    rw [← norm_sq u, h, OrderedField.mul_zero]
  funext i
  apply Classical.byContradiction
  intro hne
  have hpos : (0 : R) < u i * u i := by
    rcases OrderedField.lt_or_ge (0 : R) (u i) with hlt | hge
    · exact OrderedField.mul_pos hlt hlt
    · have hneg : (0 : R) < -(u i) := by
        apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg hge)
        intro heq
        have h0 := congrArg (fun x => -x) heq; dsimp at h0
        rw [OrderedField.neg_zero, OrderedField.neg_neg] at h0
        exact hne h0.symm
      have := OrderedField.mul_pos hneg hneg
      rw [OrderedField.neg_mul_neg] at this
      exact this
  have hsum_pos : ∀ {d : Nat} (f : Fin d → R), (∀ j, (0 : R) ≤ f j) →
      (∃ j, (0 : R) < f j) → (0 : R) < finSum f := by
    intro d
    induction d with
    | zero => intro _ _ ⟨j, _⟩; exact Fin.elim0 j
    | succ p ihp =>
      intro f hf ⟨j, hj⟩
      unfold finSum
      by_cases hlp : j = Fin.last p
      · subst hlp
        have h1 := OrderedField.add_le_add_right (finSum_nonneg (fun j' : Fin p => hf j'.castSucc)) (f (Fin.last p))
        rw [OrderedField.zero_add] at h1
        exact OrderedField.lt_of_lt_of_le hj h1
      · have hlt : j.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun h => hlp (Fin.ext h))
        have hpre := ihp (fun j' : Fin p => f j'.castSucc) (fun j' => hf j'.castSucc) ⟨⟨j.val, hlt⟩, hj⟩
        have h1 := OrderedField.add_le_add_left (hf (Fin.last p)) (finSum (fun j' : Fin p => f j'.castSucc))
        rw [OrderedField.add_zero] at h1
        exact OrderedField.lt_of_lt_of_le hpre h1
  have hgt : (0 : R) < normSq u :=
    hsum_pos (fun j => u j * u j) (fun j => OrderedField.sq_nonneg (u j)) ⟨i, hpos⟩
  rw [hsq] at hgt
  exact OrderedField.not_le_of_lt hgt (OrderedField.le_refl 0)

/-- **Theorem D.2 (Zero-Slack S-REC Dimension Barrier `m ≥ k`)**:
    Suppose `A ∈ R^{m × n}` satisfies zero-slack `S-REC(S, γ, 0)` with `γ > 0`,
    and `S` contains an affine `k`-subspace `p + span(B)` where `B : Fin k → Vec R n`
    is linearly independent (`IsLinIndep B`). Then:
    1. `A` preserves linear independence of `B` (`IsLinIndep (fun r => matVec A (B r))`), AND
    2. Necessarily `k ≤ m` (no fewer than `k` linear measurements can satisfy zero-slack S-REC!). -/
theorem theorem_D_srec_dim_lower_bound {m n k : Nat}
    {A : Mat R m n} {S : Vec R n → Prop} {γ : R}
    (hγ : (0 : R) < γ)
    (hSREC : SatisfiesSREC A S γ 0)
    (p : Vec R n) (B : Fin k → Vec R n)
    (hIndep : IsLinIndep B)
    (hsub : ∀ c : Fin k → R, S (vecAdd p (linComb B c))) :
    IsLinIndep (fun r => matVec A (B r)) ∧ k ≤ m := by
  have hAindep : IsLinIndep (fun r => matVec A (B r)) := by
    intro c hc
    have hzeroA : matVec A (linComb B c) = vecZero m := by
      rw [matVec_linComb]
      exact hc
    -- Apply S-REC to `x₁ = p + linComb B c ∈ S` and `x₂ = p = p + linComb B 0 ∈ S`
    have hx1 : S (vecAdd p (linComb B c)) := hsub c
    have hx2 : S p := by
      have h0 : vecAdd p (linComb B (fun _ => (0 : R))) = p := by
        funext j
        show p j + finSum (fun r : Fin k => (0 : R) * B r j) = p j
        have hz : finSum (fun r : Fin k => (0 : R) * B r j) = 0 := by
          calc finSum (fun r : Fin k => (0 : R) * B r j)
              = finSum (fun _ : Fin k => (0 : R)) := finSum_congr fun _ => OrderedField.zero_mul _
            _ = 0 := finSum_zero k
        rw [hz, OrderedField.add_zero]
      rw [← h0]
      exact hsub (fun _ => 0)
    have hdiff : vecSub (vecAdd p (linComb B c)) p = linComb B c := by
      funext j
      show (p j + linComb B c j) + -(p j) = linComb B c j
      rw [OrderedField.add_comm (p j), OrderedField.add_assoc,
          OrderedField.add_right_neg, OrderedField.add_zero]
    have hs := hSREC (vecAdd p (linComb B c)) p hx1 hx2
    rw [hdiff, OrderedField.sub_zero, hzeroA, norm_zero] at hs
    have hnorm0 : norm (linComb B c) = 0 := by
      apply OrderedField.le_antisymm _ (norm_nonneg _)
      have h1 := OrderedField.mul_le_mul_of_nonneg_left hs (OrderedField.inv_nonneg (OrderedField.le_of_lt hγ))
      rw [← OrderedField.mul_assoc, OrderedField.inv_mul_cancel (OrderedField.ne_of_gt hγ),
          OrderedField.one_mul, OrderedField.mul_zero] at h1
      exact h1
    exact hIndep c (vec_eq_zero_of_norm_eq_zero hnorm0)
  exact ⟨hAindep, linIndep_le_dim (fun r => matVec A (B r)) hAindep⟩

end SRECDimensionBarrier

end CSGM
