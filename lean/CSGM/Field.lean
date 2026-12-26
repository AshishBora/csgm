/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module defines the algebraic scalar hierarchy (`OrderedField`, `SqrtField`),
basic ordered-field lemmas, finite sums over `Fin n`, and geometric series bounds
used in chaining (Lemma 8.2).
-/

namespace CSGM

/-- A linearly ordered field. All algebraic, geometric, and combinatorial theorems
    in this project are polymorphic over `OrderedField R` or `SqrtField R`, and
    instantiated concretely by Dedekind reals `CSGM.Real` (proving non-vacuity). -/
class OrderedField (R : Type) extends
    Zero R, One R, Add R, Neg R, Mul R, LE R, LT R where
  inv : R → R
  -- Addition axioms
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, (0 : R) + a = a
  add_left_neg : ∀ a : R, (-a) + a = 0
  -- Multiplication axioms
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, (1 : R) * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  zero_ne_one : (0 : R) ≠ 1
  mul_inv_cancel : ∀ a : R, a ≠ 0 → a * inv a = 1
  inv_zero : inv (0 : R) = 0
  -- Order axioms
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : R, a < b ↔ a ≤ b ∧ ¬ b ≤ a
  add_le_add_left : ∀ {a b : R}, a ≤ b → ∀ c : R, c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, (0 : R) ≤ a → (0 : R) ≤ b → (0 : R) ≤ a * b

/-- An ordered field equipped with square roots of non-negative elements
    (needed for the Euclidean ℓ₂-norm `‖x‖₂ = √(∑ xᵢ²)`). -/
class SqrtField (R : Type) extends OrderedField R where
  sqrt : R → R
  sqrt_nonneg : ∀ x : R, (0 : R) ≤ x → (0 : R) ≤ sqrt x
  sq_sqrt : ∀ x : R, (0 : R) ≤ x → sqrt x * sqrt x = x

section NotationInstances

variable {R : Type} [OrderedField R]

instance : Sub R := ⟨fun a b => a + (-b)⟩
instance : Div R := ⟨fun a b => a * OrderedField.inv b⟩

/-- Natural number cast into an `OrderedField`. -/
def ofNat (R : Type) [OrderedField R] : Nat → R
  | 0 => 0
  | 1 => 1
  | n + 2 => ofNat R (n + 1) + 1

instance (n : Nat) : OfNat R n := ⟨ofNat R n⟩

/-- Absolute value in an `OrderedField` (using classical choice on `0 ≤ a`). -/
noncomputable def absVal (a : R) : R :=
  open Classical in if (0 : R) ≤ a then a else -a

/-- Maximum of two elements in an `OrderedField`. -/
noncomputable def maxVal (a b : R) : R :=
  open Classical in if a ≤ b then b else a

/-- Natural number power in an `OrderedField`. -/
def fpow (a : R) : Nat → R
  | 0 => 1
  | n + 1 => fpow a n * a

end NotationInstances

namespace OrderedField

variable {R : Type} [OrderedField R]

theorem add_zero (a : R) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem add_right_neg (a : R) : a + (-a) = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_left_neg]

theorem sub_eq_add_neg (a b : R) : a - b = a + (-b) := rfl

theorem sub_self (a : R) : a - a = 0 := add_right_neg a

theorem sub_zero (a : R) : a - 0 = a := by
  have h0 : -(0 : R) = 0 := by
    have := OrderedField.add_left_neg (0 : R)
    rw [add_zero] at this
    exact this
  show a + -(0 : R) = a
  rw [h0, add_zero]

theorem neg_zero : -(0 : R) = 0 := by
  have := OrderedField.add_left_neg (0 : R)
  rw [add_zero] at this
  exact this

theorem add_left_cancel {a b c : R} (h : c + a = c + b) : a = b := by
  have h1 := congrArg (fun x => (-c) + x) h
  dsimp at h1
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, OrderedField.add_left_neg,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c] at h
  exact add_left_cancel h

theorem neg_neg (a : R) : -(-a) = a := by
  apply add_left_cancel (c := -a)
  rw [add_right_neg, OrderedField.add_left_neg]

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  apply add_left_cancel (c := a + b)
  rw [add_right_neg]
  symm
  calc (a + b) + (-a + -b)
      = (b + a) + (-a + -b) := by rw [OrderedField.add_comm a b]
    _ = ((b + a) + -a) + -b := (OrderedField.add_assoc (b + a) (-a) (-b)).symm
    _ = (b + (a + -a)) + -b := by rw [OrderedField.add_assoc b a (-a)]
    _ = (b + 0) + -b := by rw [add_right_neg]
    _ = b + -b := by rw [add_zero]
    _ = 0 := add_right_neg b

theorem neg_sub (a b : R) : -(a - b) = b - a := by
  show -(a + -b) = b + -a
  rw [neg_add, neg_neg, OrderedField.add_comm]

theorem mul_one (a : R) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib, OrderedField.mul_comm c a,
      OrderedField.mul_comm c b]

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (c := a * 0)
  rw [← OrderedField.left_distrib, add_zero, add_zero]

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  apply add_left_cancel (c := a * b)
  rw [← OrderedField.left_distrib, add_right_neg, mul_zero, add_right_neg]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  show a * (b + -c) = a * b + -(a * c)
  rw [OrderedField.left_distrib, mul_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.mul_comm, mul_sub, OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem inv_mul_cancel {a : R} (ha : a ≠ 0) : OrderedField.inv a * a = 1 := by
  rw [OrderedField.mul_comm, OrderedField.mul_inv_cancel a ha]

theorem mul_div_cancel {a b : R} (hb : b ≠ 0) : (a / b) * b = a := by
  show (a * OrderedField.inv b) * b = a
  rw [OrderedField.mul_assoc, inv_mul_cancel hb, mul_one]

theorem div_mul_cancel {a b : R} (hb : b ≠ 0) : b * (a / b) = a := by
  rw [OrderedField.mul_comm, mul_div_cancel hb]

theorem mul_div_assoc (a b c : R) : a * (b / c) = (a * b) / c := by
  show a * (b * OrderedField.inv c) = (a * b) * OrderedField.inv c
  rw [OrderedField.mul_assoc]

theorem add_div (a b c : R) : (a + b) / c = a / c + b / c := by
  show (a + b) * OrderedField.inv c = a * OrderedField.inv c + b * OrderedField.inv c
  exact right_distrib a b (OrderedField.inv c)

theorem div_one (a : R) : a / 1 = a := by
  have h1 : OrderedField.inv (1 : R) = 1 := by
    have h := OrderedField.mul_inv_cancel (1 : R) OrderedField.zero_ne_one.symm
    rw [OrderedField.one_mul] at h
    exact h
  show a * OrderedField.inv 1 = a
  rw [h1, mul_one]

theorem div_self {a : R} (ha : a ≠ 0) : a / a = 1 :=
  OrderedField.mul_inv_cancel a ha

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left h c

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrderedField.le_trans (add_le_add_right h1 c) (OrderedField.add_le_add_left h2 b)

theorem sub_nonneg {a b : R} : (0 : R) ≤ b - a ↔ a ≤ b := by
  constructor
  · intro h
    have h1 := add_le_add_right h a
    rw [OrderedField.zero_add] at h1
    have h2 : b - a + a = b := by
      show b + -a + a = b
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
    rw [h2] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-a)
    rw [add_right_neg] at h1
    exact h1

theorem neg_le_neg {a b : R} (h : a ≤ b) : -b ≤ -a := by
  have h1 := OrderedField.add_le_add_left h (-a + -b)
  have hl : (-a + -b) + a = -b := by
    rw [OrderedField.add_comm (-a) (-b), OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
  have hr : (-a + -b) + b = -a := by
    rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
  rw [hl, hr] at h1
  exact h1

theorem neg_nonneg {a : R} (h : a ≤ 0) : (0 : R) ≤ -a := by
  have := neg_le_neg h
  rw [neg_zero] at this
  exact this

theorem neg_nonpos {a : R} (h : (0 : R) ≤ a) : -a ≤ 0 := by
  have := neg_le_neg h
  rw [neg_zero] at this
  exact this

theorem sub_le_sub_left {a b : R} (h : a ≤ b) (c : R) : c - b ≤ c - a :=
  OrderedField.add_le_add_left (neg_le_neg h) c

theorem sub_le_sub_right {a b : R} (h : a ≤ b) (c : R) : a - c ≤ b - c :=
  add_le_add_right h (-c)

theorem sub_le_sub {a b c d : R} (h1 : a ≤ b) (h2 : d ≤ c) : a - c ≤ b - d :=
  add_le_add h1 (neg_le_neg h2)

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).1

theorem not_le_of_lt {a b : R} (h : a < b) : ¬ (b ≤ a) :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).2

theorem ne_of_lt {a b : R} (h : a < b) : a ≠ b := by
  intro heq
  subst heq
  exact not_le_of_lt h (OrderedField.le_refl a)

theorem ne_of_gt {a b : R} (h : b < a) : a ≠ b :=
  (ne_of_lt h).symm

theorem lt_of_le_of_ne {a b : R} (h1 : a ≤ b) (h2 : a ≠ b) : a < b := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨h1, fun hba => h2 (OrderedField.le_antisymm h1 hba)⟩

theorem lt_of_le_of_lt {a b c : R} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans h1 (le_of_lt h2), fun hca => ?_⟩
  exact not_le_of_lt h2 (OrderedField.le_trans hca h1)

theorem lt_of_lt_of_le {a b c : R} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans (le_of_lt h1) h2, fun hca => ?_⟩
  exact not_le_of_lt h1 (OrderedField.le_trans h2 hca)

theorem lt_trans {a b c : R} (h1 : a < b) (h2 : b < c) : a < c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem not_lt_of_le {a b : R} (h : a ≤ b) : ¬ (b < a) :=
  fun hlt => not_le_of_lt hlt h

theorem lt_or_ge (a b : R) : a < b ∨ b ≤ a := by
  rcases OrderedField.le_total a b with hab | hba
  · by_cases hba' : b ≤ a
    · exact Or.inr hba'
    · exact Or.inl ((OrderedField.lt_iff_le_not_le a b).mpr ⟨hab, hba'⟩)
  · exact Or.inr hba

theorem sq_nonneg (a : R) : (0 : R) ≤ a * a := by
  rcases OrderedField.le_total (0 : R) a with h | h
  · exact OrderedField.mul_nonneg h h
  · have h' := neg_nonneg h
    have := OrderedField.mul_nonneg h' h'
    rw [neg_mul_neg] at this
    exact this

theorem zero_le_one : (0 : R) ≤ 1 := by
  have := sq_nonneg (1 : R)
  rw [mul_one] at this
  exact this

theorem zero_lt_one : (0 : R) < 1 :=
  lt_of_le_of_ne zero_le_one OrderedField.zero_ne_one

theorem mul_le_mul_of_nonneg_left {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) : c * a ≤ c * b := by
  apply sub_nonneg.mp
  rw [← mul_sub]
  exact OrderedField.mul_nonneg hc (sub_nonneg.mpr h)

theorem mul_le_mul_of_nonneg_right {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_le_mul {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) (hc : (0 : R) ≤ c) (hb : (0 : R) ≤ b) :
    a * c ≤ b * d :=
  OrderedField.le_trans (mul_le_mul_of_nonneg_right h1 hc) (mul_le_mul_of_nonneg_left h2 hb)

theorem mul_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  apply lt_of_le_of_ne (OrderedField.mul_nonneg (le_of_lt ha) (le_of_lt hb))
  intro heq
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hb0 : b ≠ 0 := ne_of_gt hb
  have h1 := congrArg (fun x => OrderedField.inv a * x) heq.symm
  dsimp at h1
  rw [← OrderedField.mul_assoc, inv_mul_cancel ha0, OrderedField.one_mul, mul_zero] at h1
  exact hb0 h1

theorem inv_pos {a : R} (ha : (0 : R) < a) : (0 : R) < OrderedField.inv a := by
  rcases lt_or_ge (0 : R) (OrderedField.inv a) with h | h
  · exact h
  · exfalso
    have h1 := mul_le_mul_of_nonneg_left h (le_of_lt ha)
    rw [OrderedField.mul_inv_cancel a (ne_of_gt ha), mul_zero] at h1
    exact not_le_of_lt zero_lt_one h1

theorem inv_nonneg {a : R} (ha : (0 : R) ≤ a) : (0 : R) ≤ OrderedField.inv a := by
  by_cases h0 : a = 0
  · subst h0; rw [OrderedField.inv_zero]; exact OrderedField.le_refl 0
  · exact le_of_lt (inv_pos (lt_of_le_of_ne ha (Ne.symm h0)))

theorem div_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a / b :=
  OrderedField.mul_nonneg ha (inv_nonneg hb)

theorem div_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a / b :=
  mul_pos ha (inv_pos hb)

theorem div_le_div_of_nonneg_right {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) : a / c ≤ b / c :=
  mul_le_mul_of_nonneg_right h (inv_nonneg hc)

theorem le_div_iff {a b c : R} (hc : (0 : R) < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rw [mul_div_cancel (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := div_le_div_of_nonneg_right h (le_of_lt hc)
    have h2 : (a * c) / c = a := by
      show (a * c) * OrderedField.inv c = a
      rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c (ne_of_gt hc), mul_one]
    rw [h2] at h1
    exact h1

theorem div_le_iff {a b c : R} (hc : (0 : R) < c) : a / c ≤ b ↔ a ≤ b * c := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rw [mul_div_cancel (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := div_le_div_of_nonneg_right h (le_of_lt hc)
    have h2 : (b * c) / c = b := by
      show (b * c) * OrderedField.inv c = b
      rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c (ne_of_gt hc), mul_one]
    rw [h2] at h1
    exact h1

theorem add_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a + b := by
  have h1 := OrderedField.add_le_add_left (le_of_lt hb) a
  rw [add_zero] at h1
  exact lt_of_lt_of_le ha h1

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := add_le_add ha hb
  rw [OrderedField.zero_add] at h
  exact h

theorem ofNat_zero : ofNat R 0 = 0 := rfl

theorem ofNat_succ (n : Nat) : ofNat R (n + 1) = ofNat R n + 1 := by
  cases n with
  | zero => exact (OrderedField.zero_add (1 : R)).symm
  | succ k => rfl

theorem ofNat_nonneg (n : Nat) : (0 : R) ≤ ofNat R n := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ k ih => rw [ofNat_succ]; exact add_nonneg ih zero_le_one

theorem ofNat_pos {n : Nat} (hn : 0 < n) : (0 : R) < ofNat R n := by
  cases n with
  | zero => contradiction
  | succ k =>
    rw [ofNat_succ]
    have h1 := OrderedField.add_le_add_left (ofNat_nonneg (R := R) k) (1 : R)
    rw [add_zero, OrderedField.add_comm] at h1
    exact lt_of_lt_of_le zero_lt_one h1

theorem ofNat_add (m n : Nat) : ofNat R (m + n) = ofNat R m + ofNat R n := by
  induction n with
  | zero => rw [Nat.add_zero, ofNat_zero, add_zero]
  | succ k ih =>
    rw [Nat.add_succ, ofNat_succ, ih, ofNat_succ, OrderedField.add_assoc]

theorem ofNat_mul (m n : Nat) : ofNat R (m * n) = ofNat R m * ofNat R n := by
  induction n with
  | zero => rw [Nat.mul_zero, ofNat_zero, mul_zero]
  | succ k ih =>
    rw [Nat.mul_succ, ofNat_add, ih, ofNat_succ, OrderedField.left_distrib, mul_one]

theorem ofNat_le_ofNat {m n : Nat} (h : m ≤ n) : ofNat R m ≤ ofNat R n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [ofNat_add]
  have h1 := OrderedField.add_le_add_left (ofNat_nonneg (R := R) k) (ofNat R m)
  rw [add_zero] at h1
  exact h1

theorem fpow_nonneg {a : R} (ha : (0 : R) ≤ a) (n : Nat) : (0 : R) ≤ fpow a n := by
  induction n with
  | zero => exact zero_le_one
  | succ k ih => exact OrderedField.mul_nonneg ih ha

theorem fpow_pos {a : R} (ha : (0 : R) < a) (n : Nat) : (0 : R) < fpow a n := by
  induction n with
  | zero => exact zero_lt_one
  | succ k ih => exact mul_pos ih ha

theorem fpow_add (a : R) (m n : Nat) : fpow a (m + n) = fpow a m * fpow a n := by
  induction n with
  | zero => rw [Nat.add_zero]; exact (mul_one _).symm
  | succ k ih =>
    rw [Nat.add_succ]
    show fpow a (m + k) * a = fpow a m * (fpow a k * a)
    rw [ih, OrderedField.mul_assoc]

theorem fpow_ofNat (a : Nat) (n : Nat) : fpow (ofNat R a) n = ofNat R (a ^ n) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [Nat.pow_succ, ofNat_mul, ← ih]
    rfl

theorem two_pos : (0 : R) < (2 : R) :=
  ofNat_pos (n := 2) (by decide)

theorem absVal_nonneg (a : R) : (0 : R) ≤ absVal a := by
  unfold absVal
  split
  · assumption
  · rename_i h
    rcases OrderedField.le_total (0 : R) a with hle | hge
    · exact absurd hle h
    · exact neg_nonneg hge

theorem le_absVal (a : R) : a ≤ absVal a := by
  unfold absVal
  split
  · exact OrderedField.le_refl a
  · rename_i h
    rcases OrderedField.le_total (0 : R) a with hle | hge
    · exact absurd hle h
    · exact OrderedField.le_trans hge (neg_nonneg hge)

theorem neg_le_absVal (a : R) : -a ≤ absVal a := by
  unfold absVal
  split
  · rename_i h
    exact OrderedField.le_trans (neg_nonpos h) h
  · exact OrderedField.le_refl (-a)

theorem absVal_le_iff {a b : R} : absVal a ≤ b ↔ -b ≤ a ∧ a ≤ b := by
  constructor
  · intro h
    refine ⟨?_, OrderedField.le_trans (le_absVal a) h⟩
    have h1 := neg_le_neg (OrderedField.le_trans (neg_le_absVal a) h)
    rw [neg_neg] at h1
    exact h1
  · rintro ⟨h1, h2⟩
    unfold absVal
    split
    · exact h2
    · have h3 := neg_le_neg h1
      rw [neg_neg] at h3
      exact h3

theorem absVal_mul_absVal (a : R) : absVal a * absVal a = a * a := by
  unfold absVal
  split
  · rfl
  · exact neg_mul_neg a a

theorem absVal_of_nonneg {a : R} (h : (0 : R) ≤ a) : absVal a = a := by
  unfold absVal
  rw [if_pos h]

theorem absVal_neg (a : R) : absVal (-a) = absVal a := by
  apply OrderedField.le_antisymm
  · rw [absVal_le_iff]
    exact ⟨by have := neg_le_neg (le_absVal a); exact this, neg_le_absVal a⟩
  · rw [absVal_le_iff]
    refine ⟨?_, ?_⟩
    · have h := neg_le_neg (le_absVal (-a))
      rw [neg_neg] at h
      exact h
    · have := neg_le_absVal (-a); rw [neg_neg] at this; exact this

end OrderedField

namespace SqrtField

variable {R : Type} [SqrtField R]

theorem sqrt_zero : SqrtField.sqrt (0 : R) = 0 := by
  have hsq : SqrtField.sqrt (0 : R) * SqrtField.sqrt (0 : R) = 0 :=
    SqrtField.sq_sqrt 0 (OrderedField.le_refl 0)
  apply Classical.byContradiction
  intro hne
  have h1 := congrArg (fun x => OrderedField.inv (SqrtField.sqrt (0 : R)) * x) hsq
  dsimp at h1
  rw [← OrderedField.mul_assoc, OrderedField.inv_mul_cancel hne, OrderedField.one_mul,
      OrderedField.mul_zero] at h1
  exact hne h1

theorem sqrt_le_sqrt {a b : R} (ha : (0 : R) ≤ a) (hab : a ≤ b) :
    SqrtField.sqrt a ≤ SqrtField.sqrt b := by
  have hb : (0 : R) ≤ b := OrderedField.le_trans ha hab
  rcases OrderedField.le_total (SqrtField.sqrt a) (SqrtField.sqrt b) with h | h
  · exact h
  · have hsq : SqrtField.sqrt b * SqrtField.sqrt b ≤ SqrtField.sqrt a * SqrtField.sqrt a :=
      OrderedField.mul_le_mul h h (SqrtField.sqrt_nonneg b hb) (SqrtField.sqrt_nonneg a ha)
    rw [SqrtField.sq_sqrt b hb, SqrtField.sq_sqrt a ha] at hsq
    have heq : a = b := OrderedField.le_antisymm hab hsq
    subst heq
    exact OrderedField.le_refl _

theorem sqrt_sq {a : R} (ha : (0 : R) ≤ a) : SqrtField.sqrt (a * a) = a := by
  have hsq_nonneg : (0 : R) ≤ a * a := OrderedField.sq_nonneg a
  have hs := SqrtField.sqrt_nonneg (a * a) hsq_nonneg
  have hmul : (SqrtField.sqrt (a * a) - a) * (SqrtField.sqrt (a * a) + a) = 0 := by
    rw [OrderedField.sub_mul, OrderedField.left_distrib, OrderedField.left_distrib]
    rw [SqrtField.sq_sqrt (a * a) hsq_nonneg]
    rw [OrderedField.mul_comm a (SqrtField.sqrt (a * a))]
    show (a * a + SqrtField.sqrt (a * a) * a) + -(SqrtField.sqrt (a * a) * a + a * a) = 0
    rw [OrderedField.add_comm (SqrtField.sqrt (a * a) * a) (a * a)]
    exact OrderedField.add_right_neg _
  by_cases hsum : SqrtField.sqrt (a * a) + a = 0
  · have ha0 : a = 0 := by
      apply OrderedField.le_antisymm _ ha
      have h1 := OrderedField.add_le_add_right hs a
      rw [hsum, OrderedField.zero_add] at h1
      exact h1
    subst ha0
    rw [OrderedField.mul_zero, sqrt_zero]
  · have h1 := congrArg (fun x => x * OrderedField.inv (SqrtField.sqrt (a * a) + a)) hmul
    dsimp at h1
    rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ hsum, OrderedField.mul_one,
        OrderedField.zero_mul] at h1
    have h2 := congrArg (fun x => x + a) h1
    dsimp at h2
    have h3 : SqrtField.sqrt (a * a) - a + a = SqrtField.sqrt (a * a) := by
      show SqrtField.sqrt (a * a) + -a + a = SqrtField.sqrt (a * a)
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [h3, OrderedField.zero_add] at h2
    exact h2

theorem sqrt_sq_eq_abs (a : R) : SqrtField.sqrt (a * a) = absVal a := by
  rw [← OrderedField.absVal_mul_absVal a]
  exact sqrt_sq (OrderedField.absVal_nonneg a)

theorem sqrt_mul {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) :
    SqrtField.sqrt (a * b) = SqrtField.sqrt a * SqrtField.sqrt b := by
  have hab : (0 : R) ≤ a * b := OrderedField.mul_nonneg ha hb
  have hr : (0 : R) ≤ SqrtField.sqrt a * SqrtField.sqrt b :=
    OrderedField.mul_nonneg (SqrtField.sqrt_nonneg a ha) (SqrtField.sqrt_nonneg b hb)
  have hsq : (SqrtField.sqrt a * SqrtField.sqrt b) * (SqrtField.sqrt a * SqrtField.sqrt b) = a * b := by
    calc (SqrtField.sqrt a * SqrtField.sqrt b) * (SqrtField.sqrt a * SqrtField.sqrt b)
        = (SqrtField.sqrt a * SqrtField.sqrt a) * (SqrtField.sqrt b * SqrtField.sqrt b) := by
            rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (SqrtField.sqrt b),
                OrderedField.mul_comm (SqrtField.sqrt b) (SqrtField.sqrt a),
                OrderedField.mul_assoc (SqrtField.sqrt a), ← OrderedField.mul_assoc]
      _ = a * b := by rw [SqrtField.sq_sqrt a ha, SqrtField.sq_sqrt b hb]
  rw [← hsq, sqrt_sq hr]

theorem le_sqrt_of_sq_le {a b : R} (ha : (0 : R) ≤ a) (h : a * a ≤ b) :
    a ≤ SqrtField.sqrt b := by
  have h1 := sqrt_le_sqrt (OrderedField.sq_nonneg a) h
  rw [sqrt_sq ha] at h1
  exact h1

theorem sqrt_le_of_le_sq {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) (h : a ≤ b * b) :
    SqrtField.sqrt a ≤ b := by
  have h1 := sqrt_le_sqrt ha h
  rw [sqrt_sq hb] at h1
  exact h1

end SqrtField

section FinSum

variable {R : Type} [OrderedField R]

/-- Finite sum over `Fin n`. -/
def finSum : {n : Nat} → (Fin n → R) → R
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold finSum
    rw [ih, OrderedField.zero_add]

theorem finSum_add {n : Nat} (f g : Fin n → R) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => exact (OrderedField.zero_add (0 : R)).symm
  | succ k ih =>
    unfold finSum
    rw [ih]
    calc (finSum (fun i : Fin k => f i.castSucc) + finSum (fun i : Fin k => g i.castSucc))
           + (f (Fin.last k) + g (Fin.last k))
        = finSum (fun i : Fin k => f i.castSucc) + (finSum (fun i : Fin k => g i.castSucc)
           + (f (Fin.last k) + g (Fin.last k))) := OrderedField.add_assoc _ _ _
      _ = finSum (fun i : Fin k => f i.castSucc) + ((finSum (fun i : Fin k => g i.castSucc)
           + f (Fin.last k)) + g (Fin.last k)) := by
             rw [← OrderedField.add_assoc (finSum (fun i : Fin k => g i.castSucc))]
      _ = finSum (fun i : Fin k => f i.castSucc) + ((f (Fin.last k)
           + finSum (fun i : Fin k => g i.castSucc)) + g (Fin.last k)) := by
             rw [OrderedField.add_comm (finSum (fun i : Fin k => g i.castSucc)) (f (Fin.last k))]
      _ = finSum (fun i : Fin k => f i.castSucc) + (f (Fin.last k)
           + (finSum (fun i : Fin k => g i.castSucc) + g (Fin.last k))) := by
             rw [OrderedField.add_assoc (f (Fin.last k))]
      _ = (finSum (fun i : Fin k => f i.castSucc) + f (Fin.last k))
           + (finSum (fun i : Fin k => g i.castSucc) + g (Fin.last k)) :=
             (OrderedField.add_assoc _ _ _).symm

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => exact (OrderedField.mul_zero c).symm
  | succ k ih =>
    unfold finSum
    rw [ih, OrderedField.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => exact (OrderedField.zero_mul c).symm
  | succ k ih =>
    unfold finSum
    rw [ih, OrderedField.right_distrib]

theorem finSum_nonneg {n : Nat} {f : Fin n → R} (h : ∀ i, (0 : R) ≤ f i) :
    (0 : R) ≤ finSum f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ k ih =>
    unfold finSum
    exact OrderedField.add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last k))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → R} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ k ih =>
    unfold finSum
    exact OrderedField.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last k))

theorem finSum_const (n : Nat) (c : R) :
    finSum (fun _ : Fin n => c) = ofNat R n * c := by
  induction n with
  | zero => exact (OrderedField.zero_mul c).symm
  | succ k ih =>
    unfold finSum
    rw [ih, OrderedField.ofNat_succ, OrderedField.right_distrib, OrderedField.one_mul]

theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  have heq : f = g := funext h
  rw [heq]

/-- Recursive sum over `0, 1, ..., l - 1`. -/
def natSum (f : Nat → R) : Nat → R
  | 0 => 0
  | n + 1 => natSum f n + f n

theorem natSum_nonneg {f : Nat → R} (h : ∀ i, (0 : R) ≤ f i) (n : Nat) :
    (0 : R) ≤ natSum f n := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ k ih => exact OrderedField.add_nonneg ih (h k)

theorem natSum_le_natSum {f g : Nat → R} (n : Nat) (h : ∀ i, i < n → f i ≤ g i) :
    natSum f n ≤ natSum g n := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ k ih =>
    exact OrderedField.add_le_add
      (ih (fun i hi => h i (Nat.lt_succ_of_lt hi)))
      (h k (Nat.lt_succ_self k))

theorem natSum_add (f g : Nat → R) (n : Nat) :
    natSum (fun i => f i + g i) n = natSum f n + natSum g n := by
  induction n with
  | zero => exact (OrderedField.zero_add (0 : R)).symm
  | succ k ih =>
    show natSum (fun i => f i + g i) k + (f k + g k) = (natSum f k + f k) + (natSum g k + g k)
    rw [ih]
    calc (natSum f k + natSum g k) + (f k + g k)
        = natSum f k + (natSum g k + (f k + g k)) := OrderedField.add_assoc _ _ _
      _ = natSum f k + ((natSum g k + f k) + g k) := by rw [← OrderedField.add_assoc (natSum g k)]
      _ = natSum f k + ((f k + natSum g k) + g k) := by rw [OrderedField.add_comm (natSum g k) (f k)]
      _ = natSum f k + (f k + (natSum g k + g k)) := by rw [OrderedField.add_assoc (f k)]
      _ = (natSum f k + f k) + (natSum g k + g k) := (OrderedField.add_assoc _ _ _).symm

theorem natSum_mul_left (c : R) (f : Nat → R) (n : Nat) :
    natSum (fun i => c * f i) n = c * natSum f n := by
  induction n with
  | zero => exact (OrderedField.mul_zero c).symm
  | succ k ih =>
    show natSum (fun i => c * f i) k + c * f k = c * (natSum f k + f k)
    rw [ih, OrderedField.left_distrib]

/-- Exact geometric sum: `∑_{i=0}^{l-1} 2^{-i} = 2 - 2 / 2^l ≤ 2`. -/
theorem geom_half_sum_exact (l : Nat) :
    natSum (fun i => (1 : R) / fpow (2 : R) i) l = (2 : R) - (2 : R) / fpow (2 : R) l := by
  induction l with
  | zero =>
    show (0 : R) = (2 : R) - (2 : R) / (1 : R)
    rw [OrderedField.div_one, OrderedField.sub_self]
  | succ k ih =>
    show natSum (fun i => (1 : R) / fpow (2 : R) i) k + (1 : R) / fpow (2 : R) k
        = (2 : R) - (2 : R) / (fpow (2 : R) k * (2 : R))
    rw [ih]
    have h2 : (2 : R) ≠ 0 := OrderedField.ne_of_gt OrderedField.two_pos
    have hpow : fpow (2 : R) k ≠ 0 :=
      OrderedField.ne_of_gt (OrderedField.fpow_pos OrderedField.two_pos k)
    have h2div : (2 : R) / (fpow (2 : R) k * (2 : R)) = (1 : R) / fpow (2 : R) k := by
      show (2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))
          = (1 : R) * OrderedField.inv (fpow (2 : R) k)
      have hmul : (fpow (2 : R) k * (2 : R)) ≠ 0 :=
        OrderedField.ne_of_gt (OrderedField.mul_pos
          (OrderedField.fpow_pos OrderedField.two_pos k) OrderedField.two_pos)
      have hkey : ((2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * fpow (2 : R) k = 1 := by
        calc ((2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * fpow (2 : R) k
            = (fpow (2 : R) k * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R)) := by
                rw [OrderedField.mul_comm _ (fpow (2 : R) k), ← OrderedField.mul_assoc]
          _ = 1 := OrderedField.mul_inv_cancel _ hmul
      calc (2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))
          = ((2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * (fpow (2 : R) k * OrderedField.inv (fpow (2 : R) k)) := by
              rw [OrderedField.mul_inv_cancel _ hpow, OrderedField.mul_one]
        _ = (((2 : R) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * fpow (2 : R) k) * OrderedField.inv (fpow (2 : R) k) := by
              rw [← OrderedField.mul_assoc]
        _ = (1 : R) * OrderedField.inv (fpow (2 : R) k) := by rw [hkey]
    rw [h2div]
    have htwo : (2 : R) / fpow (2 : R) k = (1 : R) / fpow (2 : R) k + (1 : R) / fpow (2 : R) k := by
      rw [← OrderedField.add_div]
      rfl
    show (2 : R) + -((2 : R) / fpow (2 : R) k) + (1 : R) / fpow (2 : R) k
        = (2 : R) + -((1 : R) / fpow (2 : R) k)
    rw [htwo, OrderedField.neg_add, OrderedField.add_assoc, OrderedField.add_assoc,
        OrderedField.add_left_neg, OrderedField.add_zero]

theorem geom_half_sum_le_two (l : Nat) :
    natSum (fun i => (1 : R) / fpow (2 : R) i) l ≤ (2 : R) := by
  rw [geom_half_sum_exact l]
  have hnonneg : (0 : R) ≤ (2 : R) / fpow (2 : R) l :=
    OrderedField.div_nonneg (OrderedField.le_of_lt OrderedField.two_pos)
      (OrderedField.le_of_lt (OrderedField.fpow_pos OrderedField.two_pos l))
  have h1 := OrderedField.sub_le_sub_left hnonneg (2 : R)
  rw [OrderedField.sub_zero] at h1
  exact h1

/-- Exact arithmetico-geometric sum: `∑_{i=0}^{l-1} i / 2^i = 2 - (l + 1) / 2^{l-1}`
    (proved cleanly via `2 - (2 * l + 2) / 2^l ≤ 2`). -/
theorem arith_geom_half_sum_exact (l : Nat) :
    natSum (fun i => ofNat R i / fpow (2 : R) i) l
      = (2 : R) - (ofNat R (2 * l + 2)) / fpow (2 : R) l := by
  induction l with
  | zero =>
    show (0 : R) = (2 : R) - ofNat R 2 / (1 : R)
    rw [OrderedField.div_one]
    exact (OrderedField.sub_self (2 : R)).symm
  | succ k ih =>
    show natSum (fun i => ofNat R i / fpow (2 : R) i) k + ofNat R k / fpow (2 : R) k
        = (2 : R) - ofNat R (2 * (k + 1) + 2) / (fpow (2 : R) k * (2 : R))
    rw [ih]
    have hpow : fpow (2 : R) k ≠ 0 :=
      OrderedField.ne_of_gt (OrderedField.fpow_pos OrderedField.two_pos k)
    have hmul : (fpow (2 : R) k * (2 : R)) ≠ 0 :=
      OrderedField.ne_of_gt (OrderedField.mul_pos
        (OrderedField.fpow_pos OrderedField.two_pos k) OrderedField.two_pos)
    have h2n : ofNat R (2 * (k + 1) + 2) = ofNat R (k + 2) * (2 : R) := by
      have hnat : 2 * (k + 1) + 2 = (k + 2) * 2 := by omega
      rw [hnat, OrderedField.ofNat_mul]
      rfl
    have hdiv : ofNat R (2 * (k + 1) + 2) / (fpow (2 : R) k * (2 : R))
        = ofNat R (k + 2) / fpow (2 : R) k := by
      rw [h2n]
      have hkey : ((ofNat R (k + 2) * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * fpow (2 : R) k
          = ofNat R (k + 2) := by
        calc ((ofNat R (k + 2) * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R))) * fpow (2 : R) k
            = ofNat R (k + 2) * ((fpow (2 : R) k * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R))) := by
                rw [OrderedField.mul_assoc (ofNat R (k + 2)),
                    OrderedField.mul_assoc (ofNat R (k + 2)),
                    OrderedField.mul_comm _ (fpow (2 : R) k),
                    ← OrderedField.mul_assoc (fpow (2 : R) k),
                    OrderedField.mul_comm (fpow (2 : R) k) (2 : R),
                    OrderedField.mul_comm (2 : R) (fpow (2 : R) k)]
          _ = ofNat R (k + 2) := by rw [OrderedField.mul_inv_cancel _ hmul, OrderedField.mul_one]
      calc (ofNat R (k + 2) * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R))
          = ((ofNat R (k + 2) * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R)))
              * (fpow (2 : R) k * OrderedField.inv (fpow (2 : R) k)) := by
                rw [OrderedField.mul_inv_cancel _ hpow, OrderedField.mul_one]
        _ = (((ofNat R (k + 2) * (2 : R)) * OrderedField.inv (fpow (2 : R) k * (2 : R)))
              * fpow (2 : R) k) * OrderedField.inv (fpow (2 : R) k) := by
                rw [← OrderedField.mul_assoc]
        _ = ofNat R (k + 2) * OrderedField.inv (fpow (2 : R) k) := by rw [hkey]
    rw [hdiv]
    have hsplit : ofNat R (2 * k + 2) = ofNat R (k + 2) + ofNat R k := by
      have hnat : 2 * k + 2 = (k + 2) + k := by omega
      rw [hnat, OrderedField.ofNat_add]
    show (2 : R) + -(ofNat R (2 * k + 2) / fpow (2 : R) k) + ofNat R k / fpow (2 : R) k
        = (2 : R) + -(ofNat R (k + 2) / fpow (2 : R) k)
    rw [hsplit, OrderedField.add_div, OrderedField.neg_add, OrderedField.add_assoc,
        OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]

theorem arith_geom_half_sum_le_two (l : Nat) :
    natSum (fun i => ofNat R i / fpow (2 : R) i) l ≤ (2 : R) := by
  rw [arith_geom_half_sum_exact l]
  have hnonneg : (0 : R) ≤ ofNat R (2 * l + 2) / fpow (2 : R) l :=
    OrderedField.div_nonneg (OrderedField.ofNat_nonneg _)
      (OrderedField.le_of_lt (OrderedField.fpow_pos OrderedField.two_pos l))
  have h1 := OrderedField.sub_le_sub_left hnonneg (2 : R)
  rw [OrderedField.sub_zero] at h1
  exact h1

end FinSum

end CSGM
