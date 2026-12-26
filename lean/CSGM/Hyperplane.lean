/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module formalizes **Lemma 8.3** (Appendix A.2, p. 17):
- Exact Schläfli / Zaslavsky / Matoušek recurrence `arrangementBound c k`
- Polynomial upper bound `arrangementBound c k ≤ (c + 1)^k`
- Full geometric proof in `Rᵏ` (over any `OrderedField R`):
  1. `lemma_8_3_strict_regions`: `c` affine hyperplanes in `Rᵏ` induce at most
     `arrangementBound c k` strict sign patterns.
  2. `lemma_8_3_hyperplane_arrangement`: `c` affine hyperplanes in `Rᵏ` cover ALL
     of `Rᵏ` (including points lying on any number of hyperplanes) by at most
     `arrangementBound c k` closed half-space cells `inClosedCell H s`.
-/
import CSGM.Euclidean

namespace CSGM

/-- Exact Matoušek / Schläfli hyperplane arrangement recurrence (Lemma 8.3):
    `f(0, k) = 1`, `f(c, 0) = 1`, `f(c + 1, k + 1) = f(c, k + 1) + f(c, k)`. -/
def arrangementBound : Nat → Nat → Nat
  | 0, _ => 1
  | _ + 1, 0 => 1
  | c + 1, k + 1 => arrangementBound c (k + 1) + arrangementBound c k

theorem arrangementBound_zero_left (k : Nat) : arrangementBound 0 k = 1 := rfl

theorem arrangementBound_zero_right (c : Nat) : arrangementBound c 0 = 1 := by
  cases c <;> rfl

theorem arrangementBound_succ_succ (c k : Nat) :
    arrangementBound (c + 1) (k + 1) = arrangementBound c (k + 1) + arrangementBound c k := rfl

theorem arrangementBound_pos (c k : Nat) : 0 < arrangementBound c k := by
  induction c generalizing k with
  | zero => exact Nat.zero_lt_one
  | succ c ih =>
    cases k with
    | zero => exact Nat.zero_lt_one
    | succ k =>
      rw [arrangementBound_succ_succ]
      exact Nat.add_pos_left (ih (k + 1)) _

theorem arrangementBound_mono_left {c₁ c₂ : Nat} (h : c₁ ≤ c₂) (k : Nat) :
    arrangementBound c₁ k ≤ arrangementBound c₂ k := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  clear h
  induction d generalizing k with
  | zero => exact Nat.le_refl _
  | succ d ih =>
    have hstep : ∀ n m : Nat, arrangementBound n m ≤ arrangementBound (n + 1) m := by
      intro n m
      cases m with
      | zero => rw [arrangementBound_zero_right, arrangementBound_zero_right]; exact Nat.le_refl 1
      | succ m => rw [arrangementBound_succ_succ]; exact Nat.le_add_right _ _
    exact Nat.le_trans (ih k) (hstep (c₁ + d) k)

/-- Polynomial upper bound: `arrangementBound c k ≤ (c + 1)^k` (hence `O(c^k)`). -/
theorem arrangementBound_le_pow (c k : Nat) : arrangementBound c k ≤ (c + 1) ^ k := by
  induction c generalizing k with
  | zero =>
    rw [arrangementBound_zero_left, Nat.zero_add, Nat.one_pow]
    exact Nat.le_refl 1
  | succ c ih =>
    cases k with
    | zero =>
      rw [arrangementBound_zero_right, Nat.pow_zero]
      exact Nat.le_refl 1
    | succ k =>
      rw [arrangementBound_succ_succ]
      have h1 := ih (k + 1)
      have h2 := ih k
      -- Need `(c + 1)^(k + 1) + (c + 1)^k ≤ (c + 2)^(k + 1)`
      have hpow : (c + 1) ^ (k + 1) + (c + 1) ^ k ≤ (c + 2) ^ (k + 1) := by
        have hstep : (c + 1) ^ (k + 1) + (c + 1) ^ k = (c + 1) ^ k * (c + 2) := by
          rw [Nat.pow_succ]
          have h1 : (c + 1) ^ k * (c + 1) + (c + 1) ^ k
              = (c + 1) ^ k * (c + 1) + (c + 1) ^ k * 1 := by rw [Nat.mul_one]
          rw [h1, ← Nat.mul_add]
        rw [hstep, Nat.pow_succ]
        exact Nat.mul_le_mul_right (c + 2) (Nat.pow_le_pow_left (by omega) k)
      exact Nat.le_trans (Nat.add_le_add h1 h2) hpow

/-- For `c ≥ 1`, `arrangementBound c k ≤ (2 * c)^k`. -/
theorem arrangementBound_le_two_mul_pow {c : Nat} (hc : 1 ≤ c) (k : Nat) :
    arrangementBound c k ≤ (2 * c) ^ k :=
  Nat.le_trans (arrangementBound_le_pow c k) (Nat.pow_le_pow_left (by omega) k)

section GeometricArrangement

variable {R : Type} [OrderedField R]

/-- An affine functional `h(z) = ⟨w, z⟩ + b` on `Rᵏ`. -/
structure AffineFunc (R : Type) [OrderedField R] (k : Nat) where
  w : Vec R k
  b : R

def AffineFunc.eval {k : Nat} (h : AffineFunc R k) (z : Vec R k) : R :=
  dot h.w z + h.b

/-- Strict sign cell for `c` affine functionals `H`:
    `s i = true` means `H i (z) > 0`, `s i = false` means `H i (z) < 0`. -/
def inStrictCell {c k : Nat} (H : Fin c → AffineFunc R k)
    (s : Fin c → Bool) (z : Vec R k) : Prop :=
  ∀ i : Fin c, (s i = true → (0 : R) < (H i).eval z) ∧
               (s i = false → (H i).eval z < 0)

/-- Closed sign cell for `c` affine functionals `H`:
    `s i = true` means `H i (z) ≥ 0`, `s i = false` means `H i (z) ≤ 0`. -/
def inClosedCell {c k : Nat} (H : Fin c → AffineFunc R k)
    (s : Fin c → Bool) (z : Vec R k) : Prop :=
  ∀ i : Fin c, (s i = true → (0 : R) ≤ (H i).eval z) ∧
               (s i = false → (H i).eval z ≤ 0)

theorem inClosedCell_of_inStrictCell {c k : Nat} {H : Fin c → AffineFunc R k}
    {s : Fin c → Bool} {z : Vec R k} (h : inStrictCell H s z) :
    inClosedCell H s z :=
  fun i => ⟨fun ht => OrderedField.le_of_lt ((h i).1 ht),
            fun hf => OrderedField.le_of_lt ((h i).2 hf)⟩

/-- Helper: prepend a boolean sign to `s : Fin c → Bool`. -/
def consSign {c : Nat} (b : Bool) (s : Fin c → Bool) : Fin (c + 1) → Bool :=
  Fin.cases b s

/-- Helper: affine combination `(1 - t) * z₁ + t * z₂` of two vectors. -/
def affineComb {k : Nat} (t : R) (z₁ z₂ : Vec R k) : Vec R k :=
  vecAdd (vecSmul (1 - t) z₁) (vecSmul t z₂)

theorem affineFunc_eval_comb {k : Nat} (h : AffineFunc R k) (t : R) (z₁ z₂ : Vec R k) :
    h.eval (affineComb t z₁ z₂) = (1 - t) * h.eval z₁ + t * h.eval z₂ := by
  unfold AffineFunc.eval affineComb
  rw [dot_add_right, dot_smul_right, dot_smul_right]
  rw [OrderedField.left_distrib, OrderedField.left_distrib]
  have hb : (1 - t) * h.b + t * h.b = h.b := by
    rw [← OrderedField.right_distrib]
    have h1 : (1 - t) + t = (1 : R) := by
      show (1 + -t) + t = 1
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [h1, OrderedField.one_mul]
  calc ((1 - t) * dot h.w z₁ + t * dot h.w z₂) + h.b
      = ((1 - t) * dot h.w z₁ + t * dot h.w z₂) + ((1 - t) * h.b + t * h.b) := by rw [hb]
    _ = ((1 - t) * dot h.w z₁ + (1 - t) * h.b) + (t * dot h.w z₂ + t * h.b) := by
          rw [OrderedField.add_assoc ((1 - t) * dot h.w z₁),
              ← OrderedField.add_assoc (t * dot h.w z₂),
              OrderedField.add_comm (t * dot h.w z₂) ((1 - t) * h.b),
              OrderedField.add_assoc ((1 - t) * h.b),
              ← OrderedField.add_assoc ((1 - t) * dot h.w z₁)]

/-- Linear IVT: if `h(z₋) < 0 < h(z₊)`, there exists `t ∈ (0, 1)` with
    `h((1 - t) z₋ + t z₊) = 0`. -/
theorem linear_ivt {k : Nat} (h : AffineFunc R k) {z₁ z₂ : Vec R k}
    (h1 : h.eval z₁ < 0) (h2 : (0 : R) < h.eval z₂) :
    ∃ t : R, (0 : R) < t ∧ t < 1 ∧ h.eval (affineComb t z₁ z₂) = 0 := by
  let a := h.eval z₁
  let b := h.eval z₂
  have hneg_a : (0 : R) < -a := by
    apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg (OrderedField.le_of_lt h1))
    intro heq
    have h0 := congrArg (fun x => -x) heq
    dsimp at h0
    rw [OrderedField.neg_zero, OrderedField.neg_neg] at h0
    exact OrderedField.ne_of_lt h1 h0.symm
  have hba_pos : (0 : R) < b - a := by
    show (0 : R) < b + -a
    exact OrderedField.add_pos h2 hneg_a
  have hba_ne : b - a ≠ 0 := OrderedField.ne_of_gt hba_pos
  let t := (-a) / (b - a)
  have ht_pos : (0 : R) < t := OrderedField.div_pos hneg_a hba_pos
  have h1mt : 1 - t = b / (b - a) := by
    have hsum : b / (b - a) + (-a) / (b - a) = 1 := by
      rw [← OrderedField.add_div]
      exact OrderedField.div_self hba_ne
    apply OrderedField.add_right_cancel (c := t)
    have hl : (1 - t) + t = 1 := by
      show (1 + -t) + t = 1
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [hl, hsum]
  have ht_lt1 : t < 1 := by
    have hpos : (0 : R) < 1 - t := by
      rw [h1mt]
      exact OrderedField.div_pos h2 hba_pos
    apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mp (OrderedField.le_of_lt hpos))
    intro heq
    rw [heq, OrderedField.sub_self] at hpos
    exact OrderedField.not_le_of_lt hpos (OrderedField.le_refl 0)
  refine ⟨t, ht_pos, ht_lt1, ?_⟩
  rw [affineFunc_eval_comb, h1mt]
  show (b / (b - a)) * a + ((-a) / (b - a)) * b = 0
  have hcomm1 : (b / (b - a)) * a = (b * a) / (b - a) := by
    show (b * OrderedField.inv (b - a)) * a = (b * a) * OrderedField.inv (b - a)
    rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv (b - a)) a,
        ← OrderedField.mul_assoc]
  have hcomm2 : ((-a) / (b - a)) * b = -(b * a) / (b - a) := by
    show ((-a) * OrderedField.inv (b - a)) * b = (-(b * a)) * OrderedField.inv (b - a)
    rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv (b - a)) b,
        ← OrderedField.mul_assoc, OrderedField.neg_mul, OrderedField.mul_comm a b]
  rw [hcomm1, hcomm2, ← OrderedField.add_div, OrderedField.add_right_neg]
  show (0 : R) * OrderedField.inv (b - a) = 0
  exact OrderedField.zero_mul _

/-- Strict convex combination preserves strict signs (`> 0` or `< 0`). -/
theorem strict_comb_preserves_sign {t a b : R} (ht0 : (0 : R) < t) (ht1 : t < 1) :
    ((0 : R) < a → (0 : R) < b → (0 : R) < (1 - t) * a + t * b) ∧
    (a < 0 → b < 0 → (1 - t) * a + t * b < 0) := by
  have h1mt : (0 : R) < 1 - t := by
    apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mpr (OrderedField.le_of_lt ht1))
    intro heq
    have h1 : 1 = t := by
      apply OrderedField.add_right_cancel (c := -t)
      rw [OrderedField.add_right_neg]
      exact heq.symm
    exact OrderedField.ne_of_lt ht1 h1.symm
  constructor
  · intro ha hb
    exact OrderedField.add_pos (OrderedField.mul_pos h1mt ha) (OrderedField.mul_pos ht0 hb)
  · intro ha hb
    have hna : (0 : R) < -a := by
      apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg (OrderedField.le_of_lt ha))
      intro heq
      have h0 := congrArg (fun x => -x) heq; dsimp at h0
      rw [OrderedField.neg_zero, OrderedField.neg_neg] at h0
      exact OrderedField.ne_of_lt ha h0.symm
    have hnb : (0 : R) < -b := by
      apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg (OrderedField.le_of_lt hb))
      intro heq
      have h0 := congrArg (fun x => -x) heq; dsimp at h0
      rw [OrderedField.neg_zero, OrderedField.neg_neg] at h0
      exact OrderedField.ne_of_lt hb h0.symm
    have hpos := OrderedField.add_pos (OrderedField.mul_pos h1mt hna) (OrderedField.mul_pos ht0 hnb)
    rw [OrderedField.mul_neg, OrderedField.mul_neg, ← OrderedField.neg_add] at hpos
    have hle := OrderedField.neg_le_neg (OrderedField.le_of_lt hpos)
    rw [OrderedField.neg_neg, OrderedField.neg_zero] at hle
    apply OrderedField.lt_of_le_of_ne hle
    intro heq
    rw [heq, OrderedField.neg_zero] at hpos
    exact OrderedField.not_le_of_lt hpos (OrderedField.le_refl 0)

/-- Order-preserving injection `Fin k ↪ Fin (k + 1)` skipping `idx`. -/
def succAbove {k : Nat} (idx : Fin (k + 1)) (j : Fin k) : Fin (k + 1) :=
  if j.val < idx.val then j.castSucc else j.succ

/-- Split `finSum` over `Fin (k + 1)` into coordinate `idx` and the remaining `Fin k`. -/
def dropIdx {k : Nat} (idx : Fin (k + 1)) (z : Vec R (k + 1)) : Vec R k :=
  fun j => z (succAbove idx j)

def insertIdx {k : Nat} (idx : Fin (k + 1)) (val : R) (t : Vec R k) : Vec R (k + 1) :=
  fun i =>
    if h : i = idx then val
    else
      if hlt : i.val < idx.val then t ⟨i.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ idx.isLt)⟩
      else t ⟨i.val - 1, by
        have hne : i.val ≠ idx.val := fun heq => h (Fin.ext heq)
        omega⟩

omit [OrderedField R] in
theorem insertIdx_self {k : Nat} (idx : Fin (k + 1)) (val : R) (t : Vec R k) :
    insertIdx idx val t idx = val := by
  unfold insertIdx
  rw [dif_pos rfl]

omit [OrderedField R] in
theorem insertIdx_succAbove {k : Nat} (idx : Fin (k + 1)) (val : R) (t : Vec R k) (j : Fin k) :
    insertIdx idx val t (succAbove idx j) = t j := by
  unfold insertIdx succAbove
  by_cases hlt : j.val < idx.val
  · rw [if_pos hlt]
    have hne : j.castSucc ≠ idx := fun heq => by
      have : j.val = idx.val := congrArg Fin.val heq
      omega
    have hlt' : j.castSucc.val < idx.val := hlt
    rw [dif_neg hne, dif_pos hlt']
    rfl
  · rw [if_neg hlt]
    have hge : idx.val ≤ j.val := Nat.not_lt.mp hlt
    have hne : j.succ ≠ idx := fun heq => by
      have : j.val + 1 = idx.val := congrArg Fin.val heq
      omega
    have hnotlt : ¬ (j.succ.val < idx.val) := by
      show ¬ (j.val + 1 < idx.val); omega
    rw [dif_neg hne, dif_neg hnotlt]
    have heq : (⟨j.succ.val - 1, by have := j.isLt; omega⟩ : Fin k) = j :=
      Fin.ext (by show j.val + 1 - 1 = j.val; omega)
    exact congrArg t heq

omit [OrderedField R] in
theorem insertIdx_dropIdx {k : Nat} (idx : Fin (k + 1)) (z : Vec R (k + 1)) :
    insertIdx idx (z idx) (dropIdx idx z) = z := by
  funext i
  unfold insertIdx dropIdx
  by_cases heq : i = idx
  · subst heq; rw [dif_pos rfl]
  · rw [dif_neg heq]
    by_cases hlt : i.val < idx.val
    · rw [dif_pos hlt]
      have hsucc : succAbove idx ⟨i.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ idx.isLt)⟩ = i := by
        unfold succAbove
        rw [if_pos hlt]
        exact Fin.ext rfl
      rw [hsucc]
    · rw [dif_neg hlt]
      have hne : i.val ≠ idx.val := fun h => heq (Fin.ext h)
      have hgt : idx.val < i.val := by omega
      have hsucc : succAbove idx ⟨i.val - 1, by have := i.isLt; omega⟩ = i := by
        unfold succAbove
        have hnotlt : ¬ (i.val - 1 < idx.val) := by omega
        rw [if_neg hnotlt]
        exact Fin.ext (by show i.val - 1 + 1 = i.val; omega)
      rw [hsucc]

/-- Splitting a finite sum over `Fin (k + 1)` at an arbitrary index `idx`. -/
theorem finSum_split_at {k : Nat} (f : Fin (k + 1) → R) (idx : Fin (k + 1)) :
    finSum f = f idx + finSum (fun j : Fin k => f (succAbove idx j)) := by
  induction k with
  | zero =>
    have hidx : idx = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ idx.isLt))
    subst hidx
    show (0 : R) + f ⟨0, _⟩ = f ⟨0, _⟩ + (0 : R)
    rw [OrderedField.zero_add, OrderedField.add_zero]
  | succ m ih =>
    by_cases hlast : idx = Fin.last (m + 1)
    · subst hlast
      show finSum (fun i : Fin (m + 1) => f i.castSucc) + f (Fin.last (m + 1))
          = f (Fin.last (m + 1)) + finSum (fun j : Fin (m + 1) => f (succAbove (Fin.last (m + 1)) j))
      rw [OrderedField.add_comm]
      congr 1
      apply finSum_congr
      intro j
      have hcast : succAbove (Fin.last (m + 1)) j = j.castSucc := by
        unfold succAbove
        have hltj : j.val < (Fin.last (m + 1)).val := j.isLt
        rw [if_pos hltj]
      rw [hcast]
    · have hlt : idx.val < m + 1 :=
        Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp idx.isLt) (fun h => hlast (Fin.ext h))
      let idx' : Fin (m + 1) := ⟨idx.val, hlt⟩
      have hidx_eq : idx'.castSucc = idx := Fin.ext rfl
      have hpre := ih (fun i : Fin (m + 1) => f i.castSucc) idx'
      rw [hidx_eq] at hpre
      -- Express `finSum f = finSum (f ∘ castSucc) + f (last (m + 1))`
      show finSum (fun i : Fin (m + 1) => f i.castSucc) + f (Fin.last (m + 1))
          = f idx + (finSum (fun j : Fin m => f (succAbove idx j.castSucc))
                     + f (succAbove idx (Fin.last m)))
      rw [hpre, OrderedField.add_assoc]
      congr 1
      have hlast_sa : succAbove idx (Fin.last m) = Fin.last (m + 1) := by
        unfold succAbove
        have hnotlt : ¬ ((Fin.last m).val < idx.val) := by
          show ¬ (m < idx.val); omega
        rw [if_neg hnotlt]
        exact Fin.ext rfl
      rw [hlast_sa]
      congr 1
      apply finSum_congr
      intro j
      have hsa : (succAbove idx' j).castSucc = succAbove idx j.castSucc := by
        unfold succAbove
        by_cases hj : j.val < idx.val
        · have hj1 : j.val < idx'.val := hj
          have hj2 : j.castSucc.val < idx.val := hj
          rw [if_pos hj1, if_pos hj2]
        · have hj1 : ¬ (j.val < idx'.val) := hj
          have hj2 : ¬ (j.castSucc.val < idx.val) := hj
          rw [if_neg hj1, if_neg hj2]
          exact Fin.ext rfl
      rw [hsa]

/-- Hyperplane parameterization: given `h₀` on `R^{k+1}` with `h₀.w idx ≠ 0`,
    embed `t : Rᵏ` into `{z ∈ R^{k+1} | h₀(z) = 0}` by solving for coordinate `idx`. -/
def hyperplaneEmbed {k : Nat} (h₀ : AffineFunc R (k + 1)) (idx : Fin (k + 1))
    (t : Vec R k) : Vec R (k + 1) :=
  let num := -(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j))
  insertIdx idx (num / h₀.w idx) t

theorem hyperplaneEmbed_eval_zero {k : Nat} (h₀ : AffineFunc R (k + 1))
    (idx : Fin (k + 1)) (hw : h₀.w idx ≠ 0) (t : Vec R k) :
    h₀.eval (hyperplaneEmbed h₀ idx t) = 0 := by
  unfold AffineFunc.eval dot hyperplaneEmbed
  rw [finSum_split_at _ idx, insertIdx_self]
  have hrest : finSum (fun j : Fin k => h₀.w (succAbove idx j)
      * insertIdx idx (-(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j)) / h₀.w idx) t (succAbove idx j))
      = finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j) :=
    finSum_congr fun j => by rw [insertIdx_succAbove]
  rw [hrest, OrderedField.div_mul_cancel hw]
  let S := finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j)
  show (-(h₀.b + S) + S) + h₀.b = 0
  calc (-(h₀.b + S) + S) + h₀.b
      = -(h₀.b + S) + (S + h₀.b) := OrderedField.add_assoc _ _ _
    _ = -(h₀.b + S) + (h₀.b + S) := by rw [OrderedField.add_comm S h₀.b]
    _ = 0 := OrderedField.add_left_neg _

theorem hyperplaneEmbed_surj {k : Nat} (h₀ : AffineFunc R (k + 1))
    (idx : Fin (k + 1)) (hw : h₀.w idx ≠ 0) (z : Vec R (k + 1))
    (hz : h₀.eval z = 0) :
    hyperplaneEmbed h₀ idx (dropIdx idx z) = z := by
  unfold hyperplaneEmbed
  have hsolve : -(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * dropIdx idx z j)) / h₀.w idx = z idx := by
    unfold AffineFunc.eval dot at hz
    rw [finSum_split_at _ idx] at hz
    have h1 : h₀.w idx * z idx = -(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j))) := by
      apply OrderedField.add_right_cancel (c := h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j)))
      rw [OrderedField.add_left_neg]
      calc h₀.w idx * z idx + (h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j)))
          = h₀.w idx * z idx + (finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j)) + h₀.b) := by
              rw [OrderedField.add_comm h₀.b]
        _ = (h₀.w idx * z idx + finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j))) + h₀.b :=
              (OrderedField.add_assoc _ _ _).symm
        _ = 0 := hz
    show (-(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * z (succAbove idx j)))) * OrderedField.inv (h₀.w idx) = z idx
    rw [← h1, OrderedField.mul_comm (h₀.w idx) (z idx), OrderedField.mul_assoc,
        OrderedField.mul_inv_cancel _ hw, OrderedField.mul_one]
  dsimp only
  rw [hsolve]
  exact insertIdx_dropIdx idx z

/-- Pullback of an affine functional `h` on `R^{k+1}` along `hyperplaneEmbed h₀ idx`. -/
def pullbackHyperplane {k : Nat} (h₀ h : AffineFunc R (k + 1)) (idx : Fin (k + 1)) :
    AffineFunc R k where
  w := fun j => h.w (succAbove idx j) - (h.w idx / h₀.w idx) * h₀.w (succAbove idx j)
  b := h.b - (h.w idx / h₀.w idx) * h₀.b

theorem pullbackHyperplane_eval {k : Nat} (h₀ h : AffineFunc R (k + 1)) (idx : Fin (k + 1))
    (t : Vec R k) :
    (pullbackHyperplane h₀ h idx).eval t = h.eval (hyperplaneEmbed h₀ idx t) := by
  unfold AffineFunc.eval dot pullbackHyperplane hyperplaneEmbed
  rw [finSum_split_at _ idx, insertIdx_self]
  have hrest : finSum (fun j : Fin k => h.w (succAbove idx j)
      * insertIdx idx (-(h₀.b + finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j)) / h₀.w idx) t (succAbove idx j))
      = finSum (fun j : Fin k => h.w (succAbove idx j) * t j) :=
    finSum_congr fun j => by rw [insertIdx_succAbove]
  rw [hrest]
  let c := h.w idx / h₀.w idx
  let S₀ := finSum (fun j : Fin k => h₀.w (succAbove idx j) * t j)
  let S₁ := finSum (fun j : Fin k => h.w (succAbove idx j) * t j)
  -- LHS sum = `S₁ - c * S₀`
  have hlhs : finSum (fun j : Fin k => (h.w (succAbove idx j) - c * h₀.w (succAbove idx j)) * t j)
      = S₁ + -(c * S₀) := by
    have h1 : finSum (fun j : Fin k => (h.w (succAbove idx j) - c * h₀.w (succAbove idx j)) * t j)
        = finSum (fun j : Fin k => h.w (succAbove idx j) * t j + -(c * (h₀.w (succAbove idx j) * t j))) :=
      finSum_congr fun j => by
        rw [OrderedField.sub_mul, OrderedField.mul_assoc c]
        rfl
    rw [h1, finSum_add]
    congr 1
    have hneg : finSum (fun j : Fin k => -(c * (h₀.w (succAbove idx j) * t j)))
        = (-c) * S₀ := by
      rw [← finSum_mul_left]
      exact finSum_congr fun j => (OrderedField.neg_mul c _).symm
    rw [hneg, OrderedField.neg_mul]
  change finSum (fun j : Fin k => (h.w (succAbove idx j) - c * h₀.w (succAbove idx j)) * t j)
      + (h.b - c * h₀.b) = (h.w idx * (-(h₀.b + S₀) / h₀.w idx) + S₁) + h.b
  rw [hlhs]
  -- RHS first term = `-c * (h₀.b + S₀)`
  have hrhs1 : h.w idx * (-(h₀.b + S₀) / h₀.w idx) = -(c * (h₀.b + S₀)) := by
    show h.w idx * ((-(h₀.b + S₀)) * OrderedField.inv (h₀.w idx))
        = -((h.w idx * OrderedField.inv (h₀.w idx)) * (h₀.b + S₀))
    calc h.w idx * ((-(h₀.b + S₀)) * OrderedField.inv (h₀.w idx))
        = h.w idx * -( (h₀.b + S₀) * OrderedField.inv (h₀.w idx) ) := by
            rw [OrderedField.neg_mul]
      _ = -(h.w idx * ((h₀.b + S₀) * OrderedField.inv (h₀.w idx))) :=
            OrderedField.mul_neg _ _
      _ = -(h.w idx * (OrderedField.inv (h₀.w idx) * (h₀.b + S₀))) := by
            rw [OrderedField.mul_comm (h₀.b + S₀) (OrderedField.inv (h₀.w idx))]
      _ = -((h.w idx * OrderedField.inv (h₀.w idx)) * (h₀.b + S₀)) := by
            rw [OrderedField.mul_assoc]
  rw [hrhs1, OrderedField.left_distrib c h₀.b S₀, OrderedField.neg_add]
  -- Both sides equal `S₁ + -(c * S₀) + (h.b + -(c * h₀.b))`
  show (S₁ + -(c * S₀)) + (h.b + -(c * h₀.b)) = ((-(c * h₀.b) + -(c * S₀)) + S₁) + h.b
  calc (S₁ + -(c * S₀)) + (h.b + -(c * h₀.b))
      = ((S₁ + -(c * S₀)) + -(c * h₀.b)) + h.b := by
          rw [OrderedField.add_comm h.b (-(c * h₀.b)), ← OrderedField.add_assoc]
    _ = ((-(c * h₀.b) + (-(c * S₀) + S₁))) + h.b := by
          rw [OrderedField.add_comm (S₁ + -(c * S₀)) (-(c * h₀.b)),
              OrderedField.add_comm S₁ (-(c * S₀))]
    _ = ((-(c * h₀.b) + -(c * S₀)) + S₁) + h.b := by
          rw [← OrderedField.add_assoc (-(c * h₀.b))]

/-- **Lemma 8.3 (Strict Sign Regions)** (Appendix A.2, p. 17):
    `c` affine hyperplanes `H : Fin c → AffineFunc R k` in `Rᵏ` produce at most
    `arrangementBound c k` distinct strict sign patterns `s : Fin c → Bool`. -/
theorem lemma_8_3_strict_regions :
    ∀ (c k : Nat) (H : Fin c → AffineFunc R k),
      ∃ patterns : List (Fin c → Bool),
        patterns.length ≤ arrangementBound c k ∧
        ∀ (s : Fin c → Bool), (∃ z : Vec R k, inStrictCell H s z) → s ∈ patterns
  | 0, k, _ => by
    refine ⟨[Fin.elim0], Nat.le_refl 1, ?_⟩
    intro s _
    have hs : s = Fin.elim0 := funext fun i => Fin.elim0 i
    subst hs
    exact List.Mem.head _
  | c + 1, 0, H => by
    let s₀ : Fin (c + 1) → Bool := fun i =>
      open Classical in if (0 : R) < (H i).eval Fin.elim0 then true else false
    refine ⟨[s₀], Nat.le_refl 1, ?_⟩
    intro s ⟨z, hz⟩
    have hz0 : z = Fin.elim0 := funext fun j => Fin.elim0 j
    subst hz0
    have hs : s = s₀ := by
      funext i
      dsimp only [s₀]
      cases hsi : s i
      · have hlt := (hz i).2 hsi
        rw [if_neg (OrderedField.not_lt_of_le (OrderedField.le_of_lt hlt))]
      · have hgt := (hz i).1 hsi
        rw [if_pos hgt]
    subst hs
    exact List.Mem.head _
  | c + 1, k + 1, H => by
    let h₀ := H 0
    let Htail : Fin c → AffineFunc R (k + 1) := fun i => H i.succ
    obtain ⟨P, hPlen, hPcov⟩ := lemma_8_3_strict_regions c (k + 1) Htail
    by_cases hconst : ∀ idx : Fin (k + 1), h₀.w idx = 0
    · -- `h₀` is constant on `R^{k+1}`! Every strict cell has the same sign on `h₀`.
      let b₀ : Bool := open Classical in if (0 : R) < h₀.b then true else false
      refine ⟨P.map (consSign b₀), ?_, ?_⟩
      · rw [List.length_map, arrangementBound_succ_succ]
        exact Nat.le_trans hPlen (Nat.le_add_right _ _)
      · intro s ⟨z, hz⟩
        let stail : Fin c → Bool := fun i => s i.succ
        have hztail : inStrictCell Htail stail z := fun i => hz i.succ
        have hmem : stail ∈ P := hPcov stail ⟨z, hztail⟩
        have heval0 : h₀.eval z = h₀.b := by
          unfold AffineFunc.eval dot
          have hzero : finSum (fun j : Fin (k + 1) => h₀.w j * z j) = 0 := by
            calc finSum (fun j : Fin (k + 1) => h₀.w j * z j)
                = finSum (fun _ : Fin (k + 1) => (0 : R)) :=
                  finSum_congr fun j => by rw [hconst j, OrderedField.zero_mul]
              _ = 0 := finSum_zero _
          rw [hzero, OrderedField.zero_add]
        have hs0 : s 0 = b₀ := by
          dsimp only [b₀]
          cases hval : s 0
          · have hlt := (hz 0).2 hval
            rw [show (H 0).eval z = h₀.b from heval0] at hlt
            rw [if_neg (OrderedField.not_lt_of_le (OrderedField.le_of_lt hlt))]
          · have hgt := (hz 0).1 hval
            rw [show (H 0).eval z = h₀.b from heval0] at hgt
            rw [if_pos hgt]
        have hseq : s = consSign b₀ stail := by
          funext i
          refine Fin.cases ?_ (fun j => rfl) i
          exact hs0
        rw [hseq]
        exact List.mem_map_of_mem hmem
    · -- `h₀` has some nonzero weight `h₀.w idx ≠ 0`: eliminate coordinate `idx`!
      have hex : ∃ idx : Fin (k + 1), h₀.w idx ≠ 0 := Classical.not_forall.mp hconst
      obtain ⟨idx, hidx⟩ := hex
      let Hsub : Fin c → AffineFunc R k := fun i => pullbackHyperplane h₀ (Htail i) idx
      obtain ⟨Q, hQlen, hQcov⟩ := lemma_8_3_strict_regions c k Hsub
      -- Preferred sign for each `s ∈ P`: `true` if some point in strict cell `s` has `h₀ > 0`, else `false`.
      let pref : (Fin c → Bool) → Bool := fun s =>
        open Classical in
        if ∃ z : Vec R (k + 1), inStrictCell Htail s z ∧ (0 : R) < h₀.eval z then true else false
      let list1 := P.map (fun s => consSign (pref s) s)
      let list2 := Q.map (consSign false)
      refine ⟨list1 ++ list2, ?_, ?_⟩
      · rw [List.length_append, List.length_map, List.length_map, arrangementBound_succ_succ]
        exact Nat.add_le_add hPlen hQlen
      · intro s ⟨z, hz⟩
        let stail : Fin c → Bool := fun i => s i.succ
        have hztail : inStrictCell Htail stail z := fun i => hz i.succ
        have hmemP : stail ∈ P := hPcov stail ⟨z, hztail⟩
        cases hs0 : s 0
        · -- `h₀(z) < 0`
          have hlt0 : h₀.eval z < 0 := (hz 0).2 hs0
          have hseq : s = consSign false stail := by
            funext i
            refine Fin.cases hs0 (fun j => rfl) i
          rw [hseq]
          by_cases hpos_ex : ∃ zpos : Vec R (k + 1), inStrictCell Htail stail zpos ∧ (0 : R) < h₀.eval zpos
          · -- Both `+` and `-` exist in strict cell `stail`: Linear IVT puts `stail` in `Q`!
            obtain ⟨zpos, hzpos_cell, hzpos_pos⟩ := hpos_ex
            obtain ⟨t, ht0, ht1, hmid0⟩ := linear_ivt h₀ hlt0 hzpos_pos
            let zmid := affineComb t z zpos
            have hmid_cell : inStrictCell Htail stail zmid := by
              intro i
              constructor
              · intro ht
                rw [affineFunc_eval_comb]
                exact (strict_comb_preserves_sign ht0 ht1).1 ((hztail i).1 ht) ((hzpos_cell i).1 ht)
              · intro hf
                rw [affineFunc_eval_comb]
                exact (strict_comb_preserves_sign ht0 ht1).2 ((hztail i).2 hf) ((hzpos_cell i).2 hf)
            have hsurj := hyperplaneEmbed_surj h₀ idx hidx zmid hmid0
            have hsub_cell : inStrictCell Hsub stail (dropIdx idx zmid) := by
              intro i
              have heq : (Hsub i).eval (dropIdx idx zmid) = (Htail i).eval zmid := by
                dsimp only [Hsub]
                rw [pullbackHyperplane_eval, hsurj]
              rw [heq]
              exact hmid_cell i
            have hmemQ : stail ∈ Q := hQcov stail ⟨dropIdx idx zmid, hsub_cell⟩
            exact List.mem_append_right list1 (List.mem_map_of_mem hmemQ)
          · -- No `+` witness in strict cell `stail`, so `pref stail = false`!
            have hpref : pref stail = false := by
              dsimp only [pref]
              rw [if_neg hpos_ex]
            rw [← hpref]
            exact List.mem_append_left list2 (List.mem_map_of_mem hmemP)
        · -- `h₀(z) > 0`, so `pref stail = true`!
          have hgt0 : (0 : R) < h₀.eval z := (hz 0).1 hs0
          have hpref : pref stail = true := by
            dsimp only [pref]
            rw [if_pos ⟨z, hztail, hgt0⟩]
          have hseq : s = consSign (pref stail) stail := by
            funext i
            refine Fin.cases ?_ (fun j => rfl) i
            rw [hs0, hpref]
            rfl
          rw [hseq]
          exact List.mem_append_left list2 (List.mem_map_of_mem hmemP)

/-- Helper: finite avoidance in an ordered field — given `m` nonzero vectors `W : Fin m → Vec R k`,
    there exists a direction `u : Vec R k` not orthogonal to any `W i`. -/
theorem exists_non_orthogonal_dir {k : Nat} :
    ∀ (m : Nat) (W : Fin m → Vec R k),
      (∀ i : Fin m, ∃ j : Fin k, W i j ≠ 0) →
      ∃ u : Vec R k, ∀ i : Fin m, dot (W i) u ≠ 0
  | 0, _, _ => ⟨vecZero k, fun i => Fin.elim0 i⟩
  | m + 1, W, hW => by
    obtain ⟨u, hu⟩ := exists_non_orthogonal_dir m (fun i => W i.castSucc) (fun i => hW i.castSucc)
    by_cases hlast : dot (W (Fin.last m)) u ≠ 0
    · refine ⟨u, fun i => ?_⟩
      by_cases hi : i = Fin.last m
      · subst hi; exact hlast
      · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hi (Fin.ext h))
        exact hu ⟨i.val, hlt⟩
    · -- `dot (W (last m)) u = 0`, while `v := W (last m)` has `dot v v > 0`.
      let v := W (Fin.last m)
      have hv_pos : (0 : R) < dot v v := by
        obtain ⟨j₀, hj₀⟩ := hW (Fin.last m)
        have hpos_j : (0 : R) < v j₀ * v j₀ := by
          rcases OrderedField.lt_or_ge (0 : R) (v j₀) with h | h
          · exact OrderedField.mul_pos h h
          · have hneg : (0 : R) < -(v j₀) := by
              apply OrderedField.lt_of_le_of_ne (OrderedField.neg_nonneg h)
              intro heq
              have h0 := congrArg (fun x => -x) heq; dsimp at h0
              rw [OrderedField.neg_zero, OrderedField.neg_neg] at h0
              exact hj₀ h0.symm
            have := OrderedField.mul_pos hneg hneg
            rw [OrderedField.neg_mul_neg] at this
            exact this
        -- Sum of nonneg terms with one strictly positive term is strictly positive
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
              have hpre := finSum_nonneg (fun j' : Fin p => hf j'.castSucc)
              have h1 := OrderedField.add_le_add_right hpre (f (Fin.last p))
              rw [OrderedField.zero_add] at h1
              exact OrderedField.lt_of_lt_of_le hj h1
            · have hlt : j.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt)
                (fun h => hlp (Fin.ext h))
              have hpre := ihp (fun j' : Fin p => f j'.castSucc) (fun j' => hf j'.castSucc) ⟨⟨j.val, hlt⟩, hj⟩
              have h1 := OrderedField.add_le_add_left (hf (Fin.last p)) (finSum (fun j' : Fin p => f j'.castSucc))
              rw [OrderedField.add_zero] at h1
              exact OrderedField.lt_of_lt_of_le hpre h1
        exact hsum_pos (fun j => v j * v j) (fun j => OrderedField.sq_nonneg (v j)) ⟨j₀, hpos_j⟩
      -- Pick `t > 0` strictly larger than `|dot (W i) u / dot (W i) v|` for all `i < m`
      let t : R := (1 : R) + finSum (fun i : Fin m => absVal (dot (W i.castSucc) u / dot (W i.castSucc) v))
      have ht_pos : (0 : R) < t := by
        have hnonneg : (0 : R) ≤ finSum (fun i : Fin m => absVal (dot (W i.castSucc) u / dot (W i.castSucc) v)) :=
          finSum_nonneg fun i => OrderedField.absVal_nonneg _
        have h1 := OrderedField.add_le_add_left hnonneg (1 : R)
        rw [OrderedField.add_zero] at h1
        exact OrderedField.lt_of_lt_of_le OrderedField.zero_lt_one h1
      refine ⟨vecAdd u (vecSmul t v), fun i => ?_⟩
      rw [dot_add_right, dot_smul_right]
      by_cases hi : i = Fin.last m
      · subst hi
        have h0 : dot v u = 0 := Classical.byContradiction hlast
        rw [h0, OrderedField.zero_add]
        exact OrderedField.ne_of_gt (OrderedField.mul_pos ht_pos hv_pos)
      · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hi (Fin.ext h))
        let i' : Fin m := ⟨i.val, hlt⟩
        have hieq : i'.castSucc = i := Fin.ext rfl
        rw [← hieq]
        by_cases hdv : dot (W i'.castSucc) v = 0
        · rw [hdv, OrderedField.mul_zero, OrderedField.add_zero]
          exact hu i'
        · intro heq0
          -- Then `t = -(dot (W i') u / dot (W i') v)`, contradicting `t ≥ 1 + |dot (W i') u / dot (W i') v|`!
          have ht_eq : t = -(dot (W i'.castSucc) u / dot (W i'.castSucc) v) := by
            have h1 : t * dot (W i'.castSucc) v = -(dot (W i'.castSucc) u) := by
              apply OrderedField.add_left_cancel (c := dot (W i'.castSucc) u)
              rw [heq0, OrderedField.add_right_neg]
            calc t = (t * dot (W i'.castSucc) v) * OrderedField.inv (dot (W i'.castSucc) v) := by
                    rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ hdv, OrderedField.mul_one]
              _ = (-(dot (W i'.castSucc) u)) * OrderedField.inv (dot (W i'.castSucc) v) := by rw [h1]
              _ = -(dot (W i'.castSucc) u / dot (W i'.castSucc) v) := OrderedField.neg_mul _ _
          -- Show `absVal (dot (W i') u / dot (W i') v) ≤ finSum (...)`
          have hterm_le : absVal (dot (W i'.castSucc) u / dot (W i'.castSucc) v)
              ≤ finSum (fun r : Fin m => absVal (dot (W r.castSucc) u / dot (W r.castSucc) v)) := by
            have hle_sum : ∀ {d : Nat} (f : Fin d → R), (∀ r, (0 : R) ≤ f r) →
                ∀ r : Fin d, f r ≤ finSum f := by
              intro d
              induction d with
              | zero => intro _ _ r; exact Fin.elim0 r
              | succ p ihp =>
                intro f hf r
                unfold finSum
                by_cases hlp : r = Fin.last p
                · subst hlp
                  have h1 := OrderedField.add_le_add_right (finSum_nonneg (fun j : Fin p => hf j.castSucc)) (f (Fin.last p))
                  rw [OrderedField.zero_add] at h1
                  exact h1
                · have hlt' : r.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp r.isLt)
                    (fun h => hlp (Fin.ext h))
                  have hpre := ihp (fun j : Fin p => f j.castSucc) (fun j => hf j.castSucc) ⟨r.val, hlt'⟩
                  have h1 := OrderedField.add_le_add_left (hf (Fin.last p)) (finSum (fun j : Fin p => f j.castSucc))
                  rw [OrderedField.add_zero] at h1
                  exact OrderedField.le_trans hpre h1
            exact hle_sum (fun r : Fin m => absVal (dot (W r.castSucc) u / dot (W r.castSucc) v))
              (fun r => OrderedField.absVal_nonneg _) i'
          have hle_t : t ≤ absVal (dot (W i'.castSucc) u / dot (W i'.castSucc) v) := by
            rw [ht_eq]
            exact OrderedField.neg_le_absVal _
          have h1le0 : (1 : R) + absVal (dot (W i'.castSucc) u / dot (W i'.castSucc) v)
              ≤ absVal (dot (W i'.castSucc) u / dot (W i'.castSucc) v) :=
            OrderedField.le_trans (OrderedField.add_le_add_left hterm_le (1 : R)) hle_t
          have h1le0' := OrderedField.add_le_add_right h1le0 (-(absVal (dot (W i'.castSucc) u / dot (W i'.castSucc) v)))
          rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero] at h1le0'
          exact OrderedField.not_le_of_lt OrderedField.zero_lt_one h1le0'

/-- Perturbation lemma: for any `c` affine functionals `H` on `Rᵏ` and any `z ∈ Rᵏ`,
    there exists a sign pattern `s : Fin c → Bool` such that `inClosedCell H s z` holds
    AND `s` is realized as a strict sign pattern on the non-identically-zero hyperplanes
    (so every point `z ∈ Rᵏ`, even on hyperplanes, is covered by the `≤ arrangementBound c k`
    closed cells!). -/
theorem lemma_8_3_hyperplane_arrangement (c k : Nat) (H : Fin c → AffineFunc R k) :
    ∃ patterns : List (Fin c → Bool),
      patterns.length ≤ arrangementBound c k ∧
      ∀ z : Vec R k, ∃ s ∈ patterns, inClosedCell H s z := by
  -- Replace any identically-zero hyperplane `(w = 0 ∧ b = 0)` by the constant `+1` functional
  -- (whose closed cell `true` contains all of `Rᵏ`, matching `0 ≥ 0`!).
  let H' : Fin c → AffineFunc R k := fun i =>
    open Classical in
    if (∀ j : Fin k, (H i).w j = 0) ∧ (H i).b = 0 then ⟨vecZero k, 1⟩ else H i
  obtain ⟨patterns, hlen, hcov⟩ := lemma_8_3_strict_regions c k H'
  refine ⟨patterns, hlen, ?_⟩
  intro z
  -- Collect indices `i` where `(H' i).w ≠ 0` by passing a family of nonzero vectors to `exists_non_orthogonal_dir`
  -- Easier: use `W i := if ∃ j, (H' i).w j ≠ 0 then (H' i).w else ...` — wait: if `k = 0`, every `H' i` has `w = 0`!
  cases k with
  | zero =>
    -- In `R⁰`, every `H' i` has `(H' i).eval z = (H' i).b ≠ 0`!
    let s : Fin c → Bool := fun i =>
      open Classical in if (0 : R) < (H' i).eval z then true else false
    have hstrict : inStrictCell H' s z := by
      intro i
      have hne : (H' i).eval z ≠ 0 := by
        dsimp only [H']
        have hw0 : ∀ j : Fin 0, (H i).w j = 0 := fun j => Fin.elim0 j
        by_cases hb0 : (H i).b = 0
        · rw [if_pos ⟨hw0, hb0⟩]
          show (0 : R) + 1 ≠ 0
          rw [OrderedField.zero_add]
          exact OrderedField.zero_ne_one.symm
        · rw [if_neg (fun h => hb0 h.2)]
          show (0 : R) + (H i).b ≠ 0
          rw [OrderedField.zero_add]
          exact hb0
      dsimp only [s]
      constructor
      · intro ht
        by_cases hgt : (0 : R) < (H' i).eval z
        · exact hgt
        · rw [if_neg hgt] at ht; contradiction
      · intro hf
        by_cases hgt : (0 : R) < (H' i).eval z
        · rw [if_pos hgt] at hf; contradiction
        · rcases OrderedField.lt_or_ge (0 : R) ((H' i).eval z) with h | h
          · exact absurd h hgt
          · exact OrderedField.lt_of_le_of_ne h hne
    refine ⟨s, hcov s ⟨z, hstrict⟩, ?_⟩
    intro i
    have hcl := inClosedCell_of_inStrictCell hstrict i
    dsimp only [H'] at hcl
    have hw0 : ∀ j : Fin 0, (H i).w j = 0 := fun j => Fin.elim0 j
    by_cases hb0 : (H i).b = 0
    · have heval0 : (H i).eval z = 0 := by
        show (0 : R) + (H i).b = 0
        rw [OrderedField.zero_add, hb0]
      rw [heval0]
      exact ⟨fun _ => OrderedField.le_refl 0, fun _ => OrderedField.le_refl 0⟩
    · rw [if_neg (fun h => hb0 h.2)] at hcl
      exact hcl
  | succ k' =>
    -- In `R^{k'+1}`, pick a nonzero vector `e₀` for padding any constant `H' i`
    let e₀ : Vec R (k' + 1) := fun j => if j.val = 0 then 1 else 0
    let W : Fin c → Vec R (k' + 1) := fun i =>
      open Classical in if ∃ j : Fin (k' + 1), (H' i).w j ≠ 0 then (H' i).w else e₀
    have hW_nz : ∀ i : Fin c, ∃ j : Fin (k' + 1), W i j ≠ 0 := by
      intro i
      dsimp only [W]
      split
      · assumption
      · exact ⟨⟨0, Nat.zero_lt_succ k'⟩, by
          dsimp only [e₀]; rw [if_pos rfl]; exact OrderedField.zero_ne_one.symm⟩
    obtain ⟨u, hu⟩ := exists_non_orthogonal_dir c W hW_nz
    -- Choose `ε > 0` small enough so `z' = z + ε u` keeps every nonzero `(H' i).eval z` strictly same-sign
    -- Specifically, `M := 1 + ∑_i |dot (H' i).w u / (H' i).eval z|`, `ε := 1 / (2 * M)`.
    let M : R := (1 : R) + finSum (fun i : Fin c =>
      open Classical in
      if (H' i).eval z = 0 then (0 : R)
      else absVal (dot (H' i).w u / (H' i).eval z))
    have hM_ge1 : (1 : R) ≤ M := by
      have hnn : (0 : R) ≤ finSum (fun i : Fin c =>
          open Classical in
          if (H' i).eval z = 0 then (0 : R)
          else absVal (dot (H' i).w u / (H' i).eval z)) :=
        finSum_nonneg fun i => by
          split
          · exact OrderedField.le_refl 0
          · exact OrderedField.absVal_nonneg _
      have h1 := OrderedField.add_le_add_left hnn (1 : R)
      rw [OrderedField.add_zero] at h1
      exact h1
    have hM_pos : (0 : R) < M := OrderedField.lt_of_lt_of_le OrderedField.zero_lt_one hM_ge1
    let ε : R := (1 : R) / ((2 : R) * M)
    have h2M_pos : (0 : R) < (2 : R) * M := OrderedField.mul_pos OrderedField.two_pos hM_pos
    have hε_pos : (0 : R) < ε := OrderedField.div_pos OrderedField.zero_lt_one h2M_pos
    let z' := vecAdd z (vecSmul ε u)
    have heval' : ∀ i : Fin c, (H' i).eval z' = (H' i).eval z + ε * dot (H' i).w u := by
      intro i
      unfold AffineFunc.eval z'
      rw [dot_add_right, dot_smul_right, OrderedField.add_assoc,
          OrderedField.add_comm (ε * dot (H' i).w u) (H' i).b, ← OrderedField.add_assoc]
    -- Key bound: whenever `(H' i).eval z ≠ 0`, `|ε * dot (H' i).w u| < |(H' i).eval z|`
    have hsmall : ∀ i : Fin c, (H' i).eval z ≠ 0 →
        absVal (ε * dot (H' i).w u) < absVal ((H' i).eval z) := by
      intro i hne
      have hterm_le : absVal (dot (H' i).w u / (H' i).eval z) ≤ M := by
        have hle_sum : ∀ {d : Nat} (f : Fin d → R), (∀ r, (0 : R) ≤ f r) →
            ∀ r : Fin d, f r ≤ finSum f := by
          intro d
          induction d with
          | zero => intro _ _ r; exact Fin.elim0 r
          | succ p ihp =>
            intro f hf r
            unfold finSum
            by_cases hlp : r = Fin.last p
            · subst hlp
              have h1 := OrderedField.add_le_add_right (finSum_nonneg (fun j : Fin p => hf j.castSucc)) (f (Fin.last p))
              rw [OrderedField.zero_add] at h1
              exact h1
            · have hlt' : r.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp r.isLt)
                (fun h => hlp (Fin.ext h))
              have hpre := ihp (fun j : Fin p => f j.castSucc) (fun j => hf j.castSucc) ⟨r.val, hlt'⟩
              have h1 := OrderedField.add_le_add_left (hf (Fin.last p)) (finSum (fun j : Fin p => f j.castSucc))
              rw [OrderedField.add_zero] at h1
              exact OrderedField.le_trans hpre h1
        have hfi := hle_sum (fun r : Fin c =>
          open Classical in
          if (H' r).eval z = 0 then (0 : R)
          else absVal (dot (H' r).w u / (H' r).eval z))
          (fun r => by dsimp only; split; exact OrderedField.le_refl 0; exact OrderedField.absVal_nonneg _) i
        rw [if_neg hne] at hfi
        have h1 := OrderedField.add_le_add_right OrderedField.zero_le_one
          (finSum (fun r : Fin c => open Classical in
            if (H' r).eval z = 0 then (0 : R)
            else absVal (dot (H' r).w u / (H' r).eval z)))
        rw [OrderedField.zero_add] at h1
        exact OrderedField.le_trans hfi h1
      -- Show `|ε * d| = ε * |d|` and `ε * |d / v| ≤ 1/2 < 1`
      have habs_v_pos : (0 : R) < absVal ((H' i).eval z) := by
        apply OrderedField.lt_of_le_of_ne (OrderedField.absVal_nonneg _)
        intro heq
        have hsq := OrderedField.absVal_mul_absVal ((H' i).eval z)
        rw [← heq, OrderedField.mul_zero] at hsq
        -- `v * v = 0 → v = 0`
        have h1 := congrArg (fun x => x * OrderedField.inv ((H' i).eval z)) hsq.symm
        dsimp at h1
        rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ hne, OrderedField.mul_one,
            OrderedField.zero_mul] at h1
        exact hne h1
      -- `|a * b| = |a| * |b|` helper
      have habs_mul : ∀ a b : R, absVal (a * b) = absVal a * absVal b := by
        intro a b
        have hsq : absVal (a * b) * absVal (a * b) = (absVal a * absVal b) * (absVal a * absVal b) := by
          rw [OrderedField.absVal_mul_absVal]
          calc (a * b) * (a * b)
              = (a * a) * (b * b) := by
                  rw [OrderedField.mul_assoc a b, ← OrderedField.mul_assoc b a b,
                      OrderedField.mul_comm b a, OrderedField.mul_assoc a b b, ← OrderedField.mul_assoc]
            _ = (absVal a * absVal a) * (absVal b * absVal b) := by
                  rw [OrderedField.absVal_mul_absVal, OrderedField.absVal_mul_absVal]
            _ = (absVal a * absVal b) * (absVal a * absVal b) := by
                  calc (absVal a * absVal a) * (absVal b * absVal b)
                      = absVal a * (absVal a * (absVal b * absVal b)) := OrderedField.mul_assoc _ _ _
                    _ = absVal a * ((absVal a * absVal b) * absVal b) := by
                          rw [← OrderedField.mul_assoc (absVal a) (absVal b)]
                    _ = absVal a * ((absVal b * absVal a) * absVal b) := by
                          rw [OrderedField.mul_comm (absVal a) (absVal b)]
                    _ = absVal a * (absVal b * (absVal a * absVal b)) := by
                          rw [OrderedField.mul_assoc (absVal b) (absVal a)]
                    _ = (absVal a * absVal b) * (absVal a * absVal b) :=
                          (OrderedField.mul_assoc (absVal a) (absVal b) _).symm
        -- Since both sides ≥ 0 and squares are equal, they are equal
        have hnn1 := OrderedField.absVal_nonneg (a * b)
        have hnn2 := OrderedField.mul_nonneg (OrderedField.absVal_nonneg a) (OrderedField.absVal_nonneg b)
        rcases OrderedField.le_total (absVal (a * b)) (absVal a * absVal b) with h | h
        · apply OrderedField.le_antisymm h
          rcases OrderedField.lt_or_ge (absVal (a * b)) (absVal a * absVal b) with hlt | hge
          · exfalso
            have hdiff : (0 : R) < (absVal a * absVal b) - absVal (a * b) := by
              apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mpr h)
              intro heq0
              have : absVal a * absVal b = absVal (a * b) := by
                apply OrderedField.add_right_cancel (c := -absVal (a * b))
                rw [OrderedField.add_right_neg]; exact heq0.symm
              exact OrderedField.ne_of_lt hlt this.symm
            have hsum_pos : (0 : R) < (absVal a * absVal b) + absVal (a * b) := by
              have h1 := OrderedField.add_le_add_left hnn1 (absVal a * absVal b)
              rw [OrderedField.add_zero] at h1
              exact OrderedField.lt_of_lt_of_le (OrderedField.lt_of_le_of_lt hnn1 hlt) h1
            have hprod_pos := OrderedField.mul_pos hdiff hsum_pos
            have hzero : ((absVal a * absVal b) - absVal (a * b)) * ((absVal a * absVal b) + absVal (a * b)) = 0 := by
              rw [OrderedField.sub_mul, OrderedField.left_distrib, OrderedField.left_distrib, ← hsq,
                  OrderedField.mul_comm (absVal (a * b)) (absVal a * absVal b)]
              show (absVal (a * b) * absVal (a * b) + absVal a * absVal b * absVal (a * b))
                  + -(absVal a * absVal b * absVal (a * b) + absVal (a * b) * absVal (a * b)) = 0
              rw [OrderedField.add_comm (absVal a * absVal b * absVal (a * b))]
              exact OrderedField.add_right_neg _
            rw [hzero] at hprod_pos
            exact OrderedField.not_le_of_lt hprod_pos (OrderedField.le_refl 0)
          · exact hge
        · apply OrderedField.le_antisymm _ h
          rcases OrderedField.lt_or_ge (absVal a * absVal b) (absVal (a * b)) with hlt | hge
          · exfalso
            have hdiff : (0 : R) < absVal (a * b) - (absVal a * absVal b) := by
              apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mpr h)
              intro heq0
              have : absVal (a * b) = absVal a * absVal b := by
                apply OrderedField.add_right_cancel (c := -(absVal a * absVal b))
                rw [OrderedField.add_right_neg]; exact heq0.symm
              exact OrderedField.ne_of_lt hlt this.symm
            have hsum_pos : (0 : R) < absVal (a * b) + (absVal a * absVal b) := by
              have h1 := OrderedField.add_le_add_left hnn2 (absVal (a * b))
              rw [OrderedField.add_zero] at h1
              exact OrderedField.lt_of_lt_of_le (OrderedField.lt_of_le_of_lt hnn2 hlt) h1
            have hprod_pos := OrderedField.mul_pos hdiff hsum_pos
            have hzero : (absVal (a * b) - (absVal a * absVal b)) * (absVal (a * b) + (absVal a * absVal b)) = 0 := by
              rw [OrderedField.sub_mul, OrderedField.left_distrib, OrderedField.left_distrib, hsq,
                  OrderedField.mul_comm (absVal a * absVal b) (absVal (a * b))]
              show ((absVal a * absVal b) * (absVal a * absVal b) + absVal (a * b) * (absVal a * absVal b))
                  + -(absVal (a * b) * (absVal a * absVal b) + (absVal a * absVal b) * (absVal a * absVal b)) = 0
              rw [OrderedField.add_comm (absVal (a * b) * (absVal a * absVal b))]
              exact OrderedField.add_right_neg _
            rw [hzero] at hprod_pos
            exact OrderedField.not_le_of_lt hprod_pos (OrderedField.le_refl 0)
          · exact hge
      have hd_eq : dot (H' i).w u = (dot (H' i).w u / (H' i).eval z) * (H' i).eval z :=
        (OrderedField.mul_div_cancel hne).symm
      rw [hd_eq, ← OrderedField.mul_assoc, habs_mul, habs_mul,
          OrderedField.absVal_of_nonneg (OrderedField.le_of_lt hε_pos)]
      have hhalf : ε * absVal (dot (H' i).w u / (H' i).eval z) < 1 := by
        have hle1 : ε * absVal (dot (H' i).w u / (H' i).eval z) ≤ ε * M :=
          OrderedField.mul_le_mul_of_nonneg_left hterm_le (OrderedField.le_of_lt hε_pos)
        have hεM : ε * M = (1 : R) / (2 : R) := by
          dsimp only [ε]
          have h2ne : (2 : R) ≠ 0 := OrderedField.ne_of_gt OrderedField.two_pos
          have hMne : M ≠ 0 := OrderedField.ne_of_gt hM_pos
          have h2Mne : (2 : R) * M ≠ 0 := OrderedField.ne_of_gt h2M_pos
          apply OrderedField.le_antisymm
          · rw [OrderedField.le_div_iff OrderedField.two_pos]
            have h1 : ((1 : R) / ((2 : R) * M)) * M * (2 : R) = 1 := by
              rw [OrderedField.mul_assoc, OrderedField.mul_comm M (2 : R),
                  OrderedField.mul_div_cancel h2Mne]
            rw [h1]; exact OrderedField.le_refl 1
          · rw [OrderedField.div_le_iff OrderedField.two_pos]
            have h1 : ((1 : R) / ((2 : R) * M)) * M * (2 : R) = 1 := by
              rw [OrderedField.mul_assoc, OrderedField.mul_comm M (2 : R),
                  OrderedField.mul_div_cancel h2Mne]
            rw [h1]; exact OrderedField.le_refl 1
        have hhalf_lt1 : (1 : R) / (2 : R) < 1 := by
          apply OrderedField.lt_of_le_of_ne
          · rw [OrderedField.div_le_iff OrderedField.two_pos, OrderedField.one_mul]
            exact OrderedField.ofNat_le_ofNat (by decide)
          · intro heq
            have h1 := congrArg (fun x => x * (2 : R)) heq
            dsimp at h1
            rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt OrderedField.two_pos),
                OrderedField.one_mul] at h1
            have h21 : (1 : R) = (1 : R) + 1 := h1
            have h01 : (0 : R) = 1 := by
              apply OrderedField.add_left_cancel (c := (1 : R))
              rw [OrderedField.add_zero]; exact h21
            exact OrderedField.zero_ne_one h01
        exact OrderedField.lt_of_le_of_lt (OrderedField.le_trans hle1 (by rw [hεM]; exact OrderedField.le_refl _)) hhalf_lt1
      have hdiff : (0 : R) < (1 - ε * absVal (dot (H' i).w u / (H' i).eval z)) * absVal ((H' i).eval z) := by
        have h1m : (0 : R) < 1 - ε * absVal (dot (H' i).w u / (H' i).eval z) := by
          apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mpr (OrderedField.le_of_lt hhalf))
          intro heq
          have : (1 : R) = ε * absVal (dot (H' i).w u / (H' i).eval z) := by
            apply OrderedField.add_right_cancel (c := -(ε * absVal (dot (H' i).w u / (H' i).eval z)))
            rw [OrderedField.add_right_neg]; exact heq.symm
          exact OrderedField.ne_of_lt hhalf this.symm
        exact OrderedField.mul_pos h1m habs_v_pos
      rw [OrderedField.sub_mul, OrderedField.one_mul] at hdiff
      apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mp (OrderedField.le_of_lt hdiff))
      intro heq
      rw [heq, OrderedField.sub_self] at hdiff
      exact OrderedField.not_le_of_lt hdiff (OrderedField.le_refl 0)
    -- Show `(H' i).eval z' ≠ 0` for all `i`!
    have hne' : ∀ i : Fin c, (H' i).eval z' ≠ 0 := by
      intro i
      rw [heval' i]
      by_cases hz0 : (H' i).eval z = 0
      · rw [hz0, OrderedField.zero_add]
        -- Since `H' i` is NOT identically zero and `(H' i).eval z = 0`, we must have `(H' i).w ≠ 0`!
        have hw_nz : ∃ j : Fin (k' + 1), (H' i).w j ≠ 0 := by
          apply Classical.byContradiction
          intro hnot
          have hall0 : ∀ j : Fin (k' + 1), (H' i).w j = 0 := fun j =>
            Classical.byContradiction (fun hne => hnot ⟨j, hne⟩)
          have hb0 : (H' i).b = 0 := by
            unfold AffineFunc.eval dot at hz0
            have hsum0 : finSum (fun j : Fin (k' + 1) => (H' i).w j * z j) = 0 := by
              calc finSum (fun j : Fin (k' + 1) => (H' i).w j * z j)
                  = finSum (fun _ : Fin (k' + 1) => (0 : R)) :=
                    finSum_congr fun j => by rw [hall0 j, OrderedField.zero_mul]
                _ = 0 := finSum_zero _
            rw [hsum0, OrderedField.zero_add] at hz0
            exact hz0
          -- Contradiction with definition of `H' i`!
          dsimp only [H'] at hall0 hb0
          by_cases horig : (∀ j : Fin (k' + 1), (H i).w j = 0) ∧ (H i).b = 0
          · rw [if_pos horig] at hb0
            exact OrderedField.zero_ne_one hb0.symm
          · rw [if_neg horig] at hall0 hb0
            exact horig ⟨hall0, hb0⟩
        have hWi : W i = (H' i).w := by
          dsimp only [W]; rw [if_pos hw_nz]
        have hdot_ne : dot (H' i).w u ≠ 0 := by
          rw [← hWi]; exact hu i
        intro heq
        have h1 := congrArg (fun x => OrderedField.inv ε * x) heq
        dsimp at h1
        rw [← OrderedField.mul_assoc, OrderedField.inv_mul_cancel (OrderedField.ne_of_gt hε_pos),
            OrderedField.one_mul, OrderedField.mul_zero] at h1
        exact hdot_ne h1
      · intro heq
        have hsm := hsmall i hz0
        have hneg : ε * dot (H' i).w u = -((H' i).eval z) := by
          apply OrderedField.add_left_cancel (c := (H' i).eval z)
          rw [heq, OrderedField.add_right_neg]
        rw [hneg, OrderedField.absVal_neg] at hsm
        exact OrderedField.not_le_of_lt hsm (OrderedField.le_refl _)
    -- Define strict sign pattern `s` of `z'` on `H'`
    let s : Fin c → Bool := fun i =>
      open Classical in if (0 : R) < (H' i).eval z' then true else false
    have hstrict : inStrictCell H' s z' := by
      intro i
      dsimp only [s]
      constructor
      · intro ht
        by_cases hgt : (0 : R) < (H' i).eval z'
        · exact hgt
        · rw [if_neg hgt] at ht; contradiction
      · intro hf
        by_cases hgt : (0 : R) < (H' i).eval z'
        · rw [if_pos hgt] at hf; contradiction
        · rcases OrderedField.lt_or_ge (0 : R) ((H' i).eval z') with h | h
          · exact absurd h hgt
          · exact OrderedField.lt_of_le_of_ne h (hne' i)
    refine ⟨s, hcov s ⟨z', hstrict⟩, ?_⟩
    -- Finally, verify `inClosedCell H s z`!
    intro i
    by_cases horig : (∀ j : Fin (k' + 1), (H i).w j = 0) ∧ (H i).b = 0
    · have heval0 : (H i).eval z = 0 := by
        unfold AffineFunc.eval dot
        have hsum0 : finSum (fun j : Fin (k' + 1) => (H i).w j * z j) = 0 := by
          calc finSum (fun j : Fin (k' + 1) => (H i).w j * z j)
              = finSum (fun _ : Fin (k' + 1) => (0 : R)) :=
                finSum_congr fun j => by rw [horig.1 j, OrderedField.zero_mul]
            _ = 0 := finSum_zero _
        rw [hsum0, horig.2, OrderedField.zero_add]
      rw [heval0]
      exact ⟨fun _ => OrderedField.le_refl 0, fun _ => OrderedField.le_refl 0⟩
    · have hHi_eq : H' i = H i := by dsimp only [H']; rw [if_neg horig]
      rw [← hHi_eq]
      constructor
      · intro ht
        have hgt' := (hstrict i).1 ht
        rw [heval' i] at hgt'
        rcases OrderedField.le_total (0 : R) ((H' i).eval z) with hle | hge
        · exact hle
        · by_cases hz0 : (H' i).eval z = 0
          · rw [hz0]; exact OrderedField.le_refl 0
          · exfalso
            have hsm := hsmall i hz0
            have hneg_abs : absVal ((H' i).eval z) = -((H' i).eval z) := by
              rw [← OrderedField.absVal_neg, OrderedField.absVal_of_nonneg (OrderedField.neg_nonneg hge)]
            rw [hneg_abs] at hsm
            have hlt_neg : ε * dot (H' i).w u < -((H' i).eval z) :=
              OrderedField.lt_of_le_of_lt (OrderedField.le_absVal _) hsm
            have hadd := OrderedField.add_le_add_left (OrderedField.le_of_lt hlt_neg) ((H' i).eval z)
            rw [OrderedField.add_right_neg] at hadd
            exact OrderedField.not_le_of_lt hgt' hadd
      · intro hf
        have hlt' := (hstrict i).2 hf
        rw [heval' i] at hlt'
        rcases OrderedField.le_total ((H' i).eval z) (0 : R) with hle | hge
        · exact hle
        · by_cases hz0 : (H' i).eval z = 0
          · rw [hz0]; exact OrderedField.le_refl 0
          · exfalso
            have hsm := hsmall i hz0
            rw [OrderedField.absVal_of_nonneg hge] at hsm
            have hneg_lt : -(ε * dot (H' i).w u) < (H' i).eval z :=
              OrderedField.lt_of_le_of_lt (OrderedField.neg_le_absVal _) hsm
            have hadd := OrderedField.add_le_add_right (OrderedField.le_of_lt hneg_lt) (ε * dot (H' i).w u)
            rw [OrderedField.add_left_neg] at hadd
            exact OrderedField.not_le_of_lt hlt' hadd

end GeometricArrangement

end CSGM
