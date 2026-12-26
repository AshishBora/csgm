/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module defines finite-dimensional Euclidean vectors `Vec R n = Fin n → R`,
matrices `Mat R m n`, inner products, the ℓ₂-norm, Cauchy-Schwarz, the triangle
inequality, and the entrywise operator-norm bound used in Lemma 8.5.
-/
import CSGM.Field

namespace CSGM

/-- `n`-dimensional vector over `R`. -/
abbrev Vec (R : Type) (n : Nat) := Fin n → R

/-- `m × n` matrix over `R`. -/
abbrev Mat (R : Type) (m n : Nat) := Fin m → Fin n → R

section VecOps

variable {R : Type} [OrderedField R]

def vecZero (n : Nat) : Vec R n := fun _ => 0
def vecAdd {n : Nat} (u v : Vec R n) : Vec R n := fun i => u i + v i
def vecNeg {n : Nat} (u : Vec R n) : Vec R n := fun i => -(u i)
def vecSub {n : Nat} (u v : Vec R n) : Vec R n := fun i => u i - v i
def vecSmul {n : Nat} (c : R) (u : Vec R n) : Vec R n := fun i => c * u i

/-- Euclidean inner product `⟨u, v⟩ = ∑ᵢ uᵢ vᵢ`. -/
def dot {n : Nat} (u v : Vec R n) : R := finSum (fun i => u i * v i)

/-- Squared ℓ₂-norm `‖u‖₂² = ∑ᵢ uᵢ²`. -/
def normSq {n : Nat} (u : Vec R n) : R := dot u u

/-- Matrix-vector multiplication `(A x)ᵢ = ∑ⱼ Aᵢⱼ xⱼ`. -/
def matVec {m n : Nat} (A : Mat R m n) (x : Vec R n) : Vec R m :=
  fun i => dot (A i) x

theorem vecSub_eq_add_neg {n : Nat} (u v : Vec R n) :
    vecSub u v = vecAdd u (vecNeg v) := rfl

theorem vecAdd_comm {n : Nat} (u v : Vec R n) : vecAdd u v = vecAdd v u :=
  funext fun i => OrderedField.add_comm (u i) (v i)

theorem vecAdd_assoc {n : Nat} (u v w : Vec R n) :
    vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) :=
  funext fun i => OrderedField.add_assoc (u i) (v i) (w i)

theorem vecSub_self {n : Nat} (u : Vec R n) : vecSub u u = vecZero n :=
  funext fun i => OrderedField.sub_self (u i)

theorem vecNeg_sub {n : Nat} (u v : Vec R n) : vecNeg (vecSub u v) = vecSub v u :=
  funext fun i => OrderedField.neg_sub (u i) (v i)

theorem vecSub_add_sub {n : Nat} (u v w : Vec R n) :
    vecAdd (vecSub u v) (vecSub v w) = vecSub u w := by
  funext i
  show (u i + -(v i)) + (v i + -(w i)) = u i + -(w i)
  rw [OrderedField.add_assoc, ← OrderedField.add_assoc (-(v i)),
      OrderedField.add_left_neg, OrderedField.zero_add]

theorem vecSub_eq_sub_sub {n : Nat} (a b c : Vec R n) :
    vecSub a b = vecSub (vecSub a c) (vecSub b c) := by
  funext i
  show a i + -(b i) = (a i + -(c i)) + -((b i + -(c i)))
  rw [OrderedField.neg_add, OrderedField.neg_neg]
  calc a i + -(b i)
      = a i + (-(b i) + 0) := by rw [OrderedField.add_zero]
    _ = a i + (-(b i) + (-(c i) + c i)) := by rw [OrderedField.add_left_neg]
    _ = a i + ((-(b i) + -(c i)) + c i) := by rw [← OrderedField.add_assoc (-(b i))]
    _ = a i + ((-(c i) + -(b i)) + c i) := by rw [OrderedField.add_comm (-(b i)) (-(c i))]
    _ = a i + (-(c i) + (-(b i) + c i)) := by rw [OrderedField.add_assoc (-(c i))]
    _ = (a i + -(c i)) + (-(b i) + c i) := (OrderedField.add_assoc _ _ _).symm

theorem dot_comm {n : Nat} (u v : Vec R n) : dot u v = dot v u :=
  finSum_congr fun i => OrderedField.mul_comm (u i) (v i)

theorem dot_add_right {n : Nat} (u v w : Vec R n) :
    dot u (vecAdd v w) = dot u v + dot u w := by
  unfold dot
  rw [← finSum_add]
  exact finSum_congr fun i => OrderedField.left_distrib (u i) (v i) (w i)

theorem dot_add_left {n : Nat} (u v w : Vec R n) :
    dot (vecAdd u v) w = dot u w + dot v w := by
  rw [dot_comm, dot_add_right, dot_comm w u, dot_comm w v]

theorem dot_neg_right {n : Nat} (u v : Vec R n) :
    dot u (vecNeg v) = -(dot u v) := by
  apply OrderedField.add_left_cancel (c := dot u v)
  rw [← dot_add_right, OrderedField.add_right_neg]
  have hz : dot u (vecAdd v (vecNeg v)) = 0 := by
    unfold dot
    calc finSum (fun i => u i * vecAdd v (vecNeg v) i)
        = finSum (fun _ : Fin n => (0 : R)) := finSum_congr fun i => by
            show u i * (v i + -(v i)) = 0
            rw [OrderedField.add_right_neg, OrderedField.mul_zero]
      _ = 0 := finSum_zero n
  exact hz

theorem dot_sub_right {n : Nat} (u v w : Vec R n) :
    dot u (vecSub v w) = dot u v - dot u w := by
  rw [vecSub_eq_add_neg, dot_add_right, dot_neg_right]
  rfl

theorem dot_smul_right {n : Nat} (u : Vec R n) (c : R) (v : Vec R n) :
    dot u (vecSmul c v) = c * dot u v := by
  unfold dot
  rw [← finSum_mul_left]
  exact finSum_congr fun i => by
    show u i * (c * v i) = c * (u i * v i)
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm (u i) c, OrderedField.mul_assoc]

theorem dot_smul_left {n : Nat} (c : R) (u v : Vec R n) :
    dot (vecSmul c u) v = c * dot u v := by
  rw [dot_comm, dot_smul_right, dot_comm]

theorem dot_zero_right {n : Nat} (u : Vec R n) : dot u (vecZero n) = 0 := by
  unfold dot
  calc finSum (fun i => u i * vecZero n i)
      = finSum (fun _ : Fin n => (0 : R)) := finSum_congr fun i => OrderedField.mul_zero (u i)
    _ = 0 := finSum_zero n

theorem matVec_add {m n : Nat} (A : Mat R m n) (u v : Vec R n) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) :=
  funext fun i => dot_add_right (A i) u v

theorem matVec_sub {m n : Nat} (A : Mat R m n) (u v : Vec R n) :
    matVec A (vecSub u v) = vecSub (matVec A u) (matVec A v) :=
  funext fun i => dot_sub_right (A i) u v

theorem matVec_neg {m n : Nat} (A : Mat R m n) (u : Vec R n) :
    matVec A (vecNeg u) = vecNeg (matVec A u) :=
  funext fun i => dot_neg_right (A i) u

theorem matVec_smul {m n : Nat} (A : Mat R m n) (c : R) (u : Vec R n) :
    matVec A (vecSmul c u) = vecSmul c (matVec A u) :=
  funext fun i => dot_smul_right (A i) c u

theorem matVec_zero {m n : Nat} (A : Mat R m n) :
    matVec A (vecZero n) = vecZero m :=
  funext fun i => dot_zero_right (A i)

theorem normSq_nonneg {n : Nat} (u : Vec R n) : (0 : R) ≤ normSq u :=
  finSum_nonneg fun i => OrderedField.sq_nonneg (u i)

theorem normSq_zero (n : Nat) : normSq (vecZero (R := R) n) = 0 :=
  dot_zero_right (vecZero n)

theorem normSq_neg {n : Nat} (u : Vec R n) : normSq (vecNeg u) = normSq u :=
  finSum_congr fun i => OrderedField.neg_mul_neg (u i) (u i)

theorem normSq_smul {n : Nat} (c : R) (u : Vec R n) :
    normSq (vecSmul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dot_smul_left, dot_smul_right, OrderedField.mul_assoc]

theorem normSq_add {n : Nat} (u v : Vec R n) :
    normSq (vecAdd u v) = normSq u + (2 : R) * dot u v + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u]
  have h2 : (2 : R) * dot u v = dot u v + dot u v := by
    show ((1 : R) + 1) * dot u v = dot u v + dot u v
    rw [OrderedField.right_distrib, OrderedField.one_mul]
  rw [h2]
  calc (dot u u + dot u v) + (dot u v + dot v v)
      = ((dot u u + dot u v) + dot u v) + dot v v := (OrderedField.add_assoc _ _ _).symm
    _ = (dot u u + (dot u v + dot u v)) + dot v v := by rw [OrderedField.add_assoc (dot u u)]

theorem normSq_sub {n : Nat} (u v : Vec R n) :
    normSq (vecSub u v) = normSq u - (2 : R) * dot u v + normSq v := by
  rw [vecSub_eq_add_neg, normSq_add, dot_neg_right, normSq_neg, OrderedField.mul_neg]
  rfl

/-- Algebraic Cauchy-Schwarz inequality: `(⟨u, v⟩)² ≤ ‖u‖₂² · ‖v‖₂²`. -/
theorem cauchy_schwarz_sq {n : Nat} (u v : Vec R n) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  by_cases hv : normSq v = 0
  · -- If `‖v‖² = 0`, then every `v i = 0`, so `⟨u, v⟩ = 0`.
    have hv0 : ∀ i : Fin n, v i = 0 := by
      intro i
      apply Classical.byContradiction
      intro hne
      have hpos : (0 : R) < v i * v i := by
        rcases OrderedField.lt_or_ge (0 : R) (v i) with h | h
        · exact OrderedField.mul_pos h h
        · have hneg : (0 : R) < -(v i) := by
            apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg h)
            intro heq
            have h1 := congrArg (fun x => -x) heq
            dsimp at h1
            rw [OrderedField.neg_zero, OrderedField.neg_neg] at h1
            exact hne h1.symm
          have := OrderedField.mul_pos hneg hneg
          rw [OrderedField.neg_mul_neg] at this
          exact this
      -- Since `v i ^ 2 > 0` and all terms are `≥ 0`, `finSum (v^2) > 0`, contradicting `hv`.
      have hsum_pos : ∀ {k : Nat} (f : Fin k → R), (∀ j, (0 : R) ≤ f j) →
          (∃ j, (0 : R) < f j) → (0 : R) < finSum f := by
        intro k
        induction k with
        | zero => intro _ _ ⟨j, _⟩; exact Fin.elim0 j
        | succ m ih =>
          intro f hf ⟨j, hj⟩
          unfold finSum
          by_cases hlast : j = Fin.last m
          · subst hlast
            have hpre := finSum_nonneg (fun j' : Fin m => hf j'.castSucc)
            have h1 := OrderedField.add_le_add_right hpre (f (Fin.last m))
            rw [OrderedField.zero_add] at h1
            exact OrderedField.lt_of_lt_of_le hj h1
          · have hlt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun heq => by
              apply hlast; exact Fin.ext heq)
            have hpre := ih (fun j' : Fin m => f j'.castSucc) (fun j' => hf j'.castSucc)
              ⟨⟨j.val, hlt⟩, hj⟩
            have h1 := OrderedField.add_le_add_left (hf (Fin.last m)) (finSum (fun j' : Fin m => f j'.castSucc))
            rw [OrderedField.add_zero] at h1
            exact OrderedField.lt_of_lt_of_le hpre h1
      have hgt : (0 : R) < normSq v :=
        hsum_pos (fun j => v j * v j) (fun j => OrderedField.sq_nonneg (v j)) ⟨i, hpos⟩
      rw [hv] at hgt
      exact OrderedField.not_le_of_lt hgt (OrderedField.le_refl 0)
    have hdot : dot u v = 0 := by
      unfold dot
      calc finSum (fun i => u i * v i)
          = finSum (fun _ : Fin n => (0 : R)) := finSum_congr fun i => by rw [hv0 i, OrderedField.mul_zero]
        _ = 0 := finSum_zero n
    rw [hdot, hv, OrderedField.mul_zero, OrderedField.mul_zero]
    exact OrderedField.le_refl 0
  · -- `‖v‖² > 0`: expand `0 ≤ ‖‖v‖² · u - ⟨u, v⟩ · v‖² = ‖v‖² · (‖u‖² ‖v‖² - ⟨u, v⟩²)`.
    have hv_pos : (0 : R) < normSq v :=
      OrderedField.lt_of_le_of_ne (normSq_nonneg v) (Ne.symm hv)
    let w := vecSub (vecSmul (normSq v) u) (vecSmul (dot u v) v)
    have hw : (0 : R) ≤ normSq w := normSq_nonneg w
    have hexpand : normSq w = normSq v * (normSq u * normSq v - dot u v * dot u v) := by
      dsimp only [w]
      rw [normSq_sub, normSq_smul, normSq_smul, dot_smul_left, dot_smul_right]
      have h1 : (normSq v * normSq v) * normSq u
          = normSq v * (normSq u * normSq v) := by
        rw [OrderedField.mul_assoc, OrderedField.mul_comm (normSq v) (normSq u)]
      have h2 : (2 : R) * (normSq v * (dot u v * dot u v))
          = normSq v * (dot u v * dot u v) + normSq v * (dot u v * dot u v) := by
        show ((1 : R) + 1) * _ = _
        rw [OrderedField.right_distrib, OrderedField.one_mul]
      have h3 : (dot u v * dot u v) * normSq v = normSq v * (dot u v * dot u v) :=
        OrderedField.mul_comm _ _
      rw [h1, h2, h3]
      show normSq v * (normSq u * normSq v)
          + -(normSq v * (dot u v * dot u v) + normSq v * (dot u v * dot u v))
          + normSq v * (dot u v * dot u v)
        = normSq v * (normSq u * normSq v - dot u v * dot u v)
      rw [OrderedField.neg_add, OrderedField.add_assoc, OrderedField.add_assoc,
          OrderedField.add_left_neg, OrderedField.add_zero, OrderedField.mul_sub]
      rfl
    rw [hexpand] at hw
    apply OrderedField.sub_nonneg.mp
    have hinv := OrderedField.inv_nonneg (OrderedField.le_of_lt hv_pos)
    have hmul := OrderedField.mul_le_mul_of_nonneg_left hw hinv
    rw [OrderedField.mul_zero, ← OrderedField.mul_assoc,
        OrderedField.inv_mul_cancel hv, OrderedField.one_mul] at hmul
    exact hmul

end VecOps

section NormProps

variable {R : Type} [SqrtField R]

/-- Euclidean ℓ₂-norm `‖u‖₂ = √(∑ᵢ uᵢ²)`. -/
def norm {n : Nat} (u : Vec R n) : R := SqrtField.sqrt (normSq u)

theorem norm_nonneg {n : Nat} (u : Vec R n) : (0 : R) ≤ norm u :=
  SqrtField.sqrt_nonneg (normSq u) (normSq_nonneg u)

theorem norm_sq {n : Nat} (u : Vec R n) : norm u * norm u = normSq u :=
  SqrtField.sq_sqrt (normSq u) (normSq_nonneg u)

theorem norm_zero (n : Nat) : norm (vecZero (R := R) n) = 0 := by
  unfold norm
  rw [normSq_zero, SqrtField.sqrt_zero]

theorem norm_neg {n : Nat} (u : Vec R n) : norm (vecNeg u) = norm u := by
  unfold norm
  rw [normSq_neg]

theorem norm_sub_comm {n : Nat} (u v : Vec R n) :
    norm (vecSub u v) = norm (vecSub v u) := by
  rw [← vecNeg_sub u v, norm_neg]

theorem norm_smul {n : Nat} (c : R) (u : Vec R n) :
    norm (vecSmul c u) = absVal c * norm u := by
  unfold norm
  rw [normSq_smul, SqrtField.sqrt_mul (OrderedField.sq_nonneg c) (normSq_nonneg u),
      SqrtField.sqrt_sq_eq_abs]

/-- Cauchy-Schwarz in norm form: `|⟨u, v⟩| ≤ ‖u‖₂ · ‖v‖₂`. -/
theorem cauchy_schwarz {n : Nat} (u v : Vec R n) :
    absVal (dot u v) ≤ norm u * norm v := by
  have h1 : absVal (dot u v) * absVal (dot u v) ≤ (norm u * norm v) * (norm u * norm v) := by
    rw [OrderedField.absVal_mul_absVal]
    have hr : (norm u * norm v) * (norm u * norm v) = normSq u * normSq v := by
      calc (norm u * norm v) * (norm u * norm v)
          = (norm u * norm u) * (norm v * norm v) := by
              rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (norm v),
                  OrderedField.mul_comm (norm v) (norm u),
                  OrderedField.mul_assoc (norm u), ← OrderedField.mul_assoc]
        _ = normSq u * normSq v := by rw [norm_sq, norm_sq]
    rw [hr]
    exact cauchy_schwarz_sq u v
  have h2 := SqrtField.sqrt_le_sqrt (OrderedField.sq_nonneg (absVal (dot u v))) h1
  rw [SqrtField.sqrt_sq (OrderedField.absVal_nonneg _),
      SqrtField.sqrt_sq (OrderedField.mul_nonneg (norm_nonneg u) (norm_nonneg v))] at h2
  exact h2

theorem dot_le_norm_mul_norm {n : Nat} (u v : Vec R n) :
    dot u v ≤ norm u * norm v :=
  OrderedField.le_trans (OrderedField.le_absVal (dot u v)) (cauchy_schwarz u v)

/-- Triangle inequality for Euclidean ℓ₂-norm: `‖u + v‖₂ ≤ ‖u‖₂ + ‖v‖₂`. -/
theorem norm_add_le {n : Nat} (u v : Vec R n) :
    norm (vecAdd u v) ≤ norm u + norm v := by
  apply SqrtField.sqrt_le_of_le_sq (normSq_nonneg _)
    (OrderedField.add_nonneg (norm_nonneg u) (norm_nonneg v))
  rw [normSq_add]
  have hr : (norm u + norm v) * (norm u + norm v)
      = normSq u + (2 : R) * (norm u * norm v) + normSq v := by
    rw [OrderedField.left_distrib, OrderedField.right_distrib, OrderedField.right_distrib]
    rw [norm_sq, norm_sq, OrderedField.mul_comm (norm v) (norm u)]
    have h2 : (2 : R) * (norm u * norm v) = norm u * norm v + norm u * norm v := by
      show ((1 : R) + 1) * _ = _
      rw [OrderedField.right_distrib, OrderedField.one_mul]
    rw [h2]
    calc (normSq u + norm u * norm v) + (norm u * norm v + normSq v)
        = ((normSq u + norm u * norm v) + norm u * norm v) + normSq v :=
            (OrderedField.add_assoc _ _ _).symm
      _ = (normSq u + (norm u * norm v + norm u * norm v)) + normSq v := by
            rw [OrderedField.add_assoc (normSq u)]
  rw [hr]
  have hcs := OrderedField.mul_le_mul_of_nonneg_left (dot_le_norm_mul_norm u v)
    (OrderedField.le_of_lt OrderedField.two_pos)
  exact OrderedField.add_le_add_right (OrderedField.add_le_add_left hcs (normSq u)) (normSq v)

theorem norm_sub_le {n : Nat} (u v : Vec R n) :
    norm (vecSub u v) ≤ norm u + norm v := by
  rw [vecSub_eq_add_neg]
  have h := norm_add_le u (vecNeg v)
  rw [norm_neg] at h
  exact h

theorem norm_triangle {n : Nat} (x y z : Vec R n) :
    norm (vecSub x z) ≤ norm (vecSub x y) + norm (vecSub y z) := by
  rw [← vecSub_add_sub x y z]
  exact norm_add_le (vecSub x y) (vecSub y z)

/-- Frobenius / entrywise operator-norm bound (used in Lemma 8.5):
    if `|Wᵢⱼ| ≤ wmax` for all `i : Fin m, j : Fin n`, then
    `‖W x‖₂² ≤ m · n · wmax² · ‖x‖₂²`. -/
theorem matVec_normSq_le_entry_bound {m n : Nat} (W : Mat R m n) (wmax : R)
    (hw_nonneg : (0 : R) ≤ wmax)
    (hw : ∀ (i : Fin m) (j : Fin n), absVal (W i j) ≤ wmax)
    (x : Vec R n) :
    normSq (matVec W x) ≤ (ofNat R m * ofNat R n) * (wmax * wmax) * normSq x := by
  unfold normSq dot
  have hrow : ∀ i : Fin m,
      matVec W x i * matVec W x i ≤ ofNat R n * (wmax * wmax) * normSq x := by
    intro i
    have hcs := cauchy_schwarz_sq (W i) x
    have hrow_sq : normSq (W i) ≤ ofNat R n * (wmax * wmax) := by
      unfold normSq dot
      rw [← finSum_const n (wmax * wmax)]
      apply finSum_le_finSum
      intro j
      rw [← OrderedField.absVal_mul_absVal (W i j)]
      exact OrderedField.mul_le_mul (hw i j) (hw i j)
        (OrderedField.absVal_nonneg _) hw_nonneg
    exact OrderedField.le_trans hcs
      (OrderedField.mul_le_mul_of_nonneg_right hrow_sq (normSq_nonneg x))
  calc finSum (fun i : Fin m => matVec W x i * matVec W x i)
      ≤ finSum (fun _ : Fin m => ofNat R n * (wmax * wmax) * normSq x) :=
        finSum_le_finSum hrow
    _ = ofNat R m * (ofNat R n * (wmax * wmax) * normSq x) :=
        finSum_const m _
    _ = (ofNat R m * ofNat R n) * (wmax * wmax) * normSq x := by
        rw [OrderedField.mul_assoc (ofNat R m), OrderedField.mul_assoc (ofNat R m)]

/-- Entrywise operator-norm bound with uniform layer-width cap `m ≤ c, n ≤ c`:
    `‖W x‖₂ ≤ c · wmax · ‖x‖₂`. -/
theorem matVec_norm_le_width_bound {m n c : Nat} (W : Mat R m n) (wmax : R)
    (hw_nonneg : (0 : R) ≤ wmax)
    (hm : m ≤ c) (hn : n ≤ c)
    (hw : ∀ (i : Fin m) (j : Fin n), absVal (W i j) ≤ wmax)
    (x : Vec R n) :
    norm (matVec W x) ≤ ofNat R c * wmax * norm x := by
  have hc : (0 : R) ≤ ofNat R c := OrderedField.ofNat_nonneg c
  have hrhs_nonneg : (0 : R) ≤ ofNat R c * wmax * norm x :=
    OrderedField.mul_nonneg (OrderedField.mul_nonneg hc hw_nonneg) (norm_nonneg x)
  apply SqrtField.sqrt_le_of_le_sq (normSq_nonneg _) hrhs_nonneg
  have h1 := matVec_normSq_le_entry_bound W wmax hw_nonneg hw x
  have hmn : ofNat R m * ofNat R n ≤ ofNat R c * ofNat R c :=
    OrderedField.mul_le_mul (OrderedField.ofNat_le_ofNat hm) (OrderedField.ofNat_le_ofNat hn)
      (OrderedField.ofNat_nonneg n) hc
  have h2 : (ofNat R m * ofNat R n) * (wmax * wmax) * normSq x
      ≤ (ofNat R c * ofNat R c) * (wmax * wmax) * normSq x :=
    OrderedField.mul_le_mul_of_nonneg_right
      (OrderedField.mul_le_mul_of_nonneg_right hmn (OrderedField.sq_nonneg wmax))
      (normSq_nonneg x)
  have h3 : (ofNat R c * ofNat R c) * (wmax * wmax) * normSq x
      = (ofNat R c * wmax * norm x) * (ofNat R c * wmax * norm x) := by
    rw [← norm_sq x]
    have hsq_mul : ∀ a b : R, (a * a) * (b * b) = (a * b) * (a * b) := by
      intro a b
      calc (a * a) * (b * b)
          = a * (a * (b * b)) := OrderedField.mul_assoc a a (b * b)
        _ = a * ((a * b) * b) := by rw [← OrderedField.mul_assoc a b b]
        _ = a * ((b * a) * b) := by rw [OrderedField.mul_comm a b]
        _ = a * (b * (a * b)) := by rw [OrderedField.mul_assoc b a b]
        _ = (a * b) * (a * b) := (OrderedField.mul_assoc a b (a * b)).symm
    rw [hsq_mul (ofNat R c) wmax, hsq_mul (ofNat R c * wmax) (norm x)]
  rw [← h3]
  exact OrderedField.le_trans h1 h2

end NormProps

end CSGM
