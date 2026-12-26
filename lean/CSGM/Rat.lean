/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module constructs exact rational numbers `CSGM.Q` as a quotient of `Int × PosNat`
and proves `OrderedField CSGM.Q` with zero external dependencies and zero custom axioms.
It serves as the base for Dedekind reals `CSGM.Real` (`SqrtField CSGM.Real`),
machine-checking non-vacuity of the scalar typeclass hierarchy.
-/
import CSGM.Field

namespace CSGM

/-- Raw rational pair `num / den` with `0 < den`. -/
structure RawQ where
  num : Int
  den : Nat
  den_pos : 0 < den

/-- Equivalence of fractions: `a/b ≈ c/d ↔ a * d = c * b`. -/
def RawQ.equiv (x y : RawQ) : Prop :=
  x.num * (y.den : Int) = y.num * (x.den : Int)

theorem RawQ.equiv_refl (x : RawQ) : RawQ.equiv x x := rfl

theorem RawQ.equiv_symm {x y : RawQ} (h : RawQ.equiv x y) : RawQ.equiv y x := h.symm

theorem RawQ.equiv_trans {x y z : RawQ} (h1 : RawQ.equiv x y) (h2 : RawQ.equiv y z) :
    RawQ.equiv x z := by
  unfold RawQ.equiv at *
  have hy : (y.den : Int) ≠ 0 := by have := y.den_pos; omega
  have h : x.num * (z.den : Int) * (y.den : Int) = z.num * (x.den : Int) * (y.den : Int) := by
    calc x.num * (z.den : Int) * (y.den : Int)
        = (x.num * (y.den : Int)) * (z.den : Int) := by
            rw [Int.mul_assoc, Int.mul_comm (z.den : Int) (y.den : Int), ← Int.mul_assoc]
      _ = (y.num * (x.den : Int)) * (z.den : Int) := by rw [h1]
      _ = (y.num * (z.den : Int)) * (x.den : Int) := by
            rw [Int.mul_assoc, Int.mul_comm (x.den : Int) (z.den : Int), ← Int.mul_assoc]
      _ = (z.num * (y.den : Int)) * (x.den : Int) := by rw [h2]
      _ = z.num * (x.den : Int) * (y.den : Int) := by
            rw [Int.mul_assoc, Int.mul_comm (y.den : Int) (x.den : Int), ← Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_right hy h

instance RawQ.setoid : Setoid RawQ where
  r := RawQ.equiv
  iseqv := ⟨RawQ.equiv_refl, RawQ.equiv_symm, RawQ.equiv_trans⟩

/-- Exact rational numbers `ℚ`. -/
def Q : Type := Quotient RawQ.setoid

namespace Q

def mk (num : Int) (den : Nat) (h : 0 < den) : Q := Quotient.mk RawQ.setoid ⟨num, den, h⟩

def zero : Q := mk 0 1 (by decide)
def one : Q := mk 1 1 (by decide)

def addRaw (x y : RawQ) : RawQ :=
  ⟨x.num * (y.den : Int) + y.num * (x.den : Int), x.den * y.den, Nat.mul_pos x.den_pos y.den_pos⟩

def negRaw (x : RawQ) : RawQ := ⟨-x.num, x.den, x.den_pos⟩

def mulRaw (x y : RawQ) : RawQ :=
  ⟨x.num * y.num, x.den * y.den, Nat.mul_pos x.den_pos y.den_pos⟩

def invRaw (x : RawQ) : RawQ :=
  if h : x.num > 0 then ⟨(x.den : Int), x.num.toNat, by omega⟩
  else if h2 : x.num < 0 then ⟨-(x.den : Int), (-x.num).toNat, by omega⟩
  else ⟨0, 1, by decide⟩

def leRaw (x y : RawQ) : Prop :=
  x.num * (y.den : Int) ≤ y.num * (x.den : Int)

theorem add_wd (x₁ y₁ x₂ y₂ : RawQ) (hx : RawQ.equiv x₁ x₂) (hy : RawQ.equiv y₁ y₂) :
    RawQ.equiv (addRaw x₁ y₁) (addRaw x₂ y₂) := by
  unfold RawQ.equiv addRaw at *
  dsimp only
  have hcast : ∀ a b : Nat, ((a * b : Nat) : Int) = (a : Int) * (b : Int) := Int.natCast_mul
  rw [hcast, hcast, Int.add_mul, Int.add_mul]
  have h1 : x₁.num * (y₁.den : Int) * ((x₂.den : Int) * (y₂.den : Int))
      = x₂.num * (y₂.den : Int) * ((x₁.den : Int) * (y₁.den : Int)) := by
    calc x₁.num * (y₁.den : Int) * ((x₂.den : Int) * (y₂.den : Int))
        = (x₁.num * (x₂.den : Int)) * ((y₁.den : Int) * (y₂.den : Int)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc (y₁.den : Int) (x₂.den : Int),
                Int.mul_comm (y₁.den : Int) (x₂.den : Int), Int.mul_assoc (x₂.den : Int), ← Int.mul_assoc]
      _ = (x₂.num * (x₁.den : Int)) * ((y₁.den : Int) * (y₂.den : Int)) := by rw [hx]
      _ = x₂.num * (y₂.den : Int) * ((x₁.den : Int) * (y₁.den : Int)) := by
            rw [Int.mul_assoc x₂.num, Int.mul_comm (y₁.den : Int) (y₂.den : Int),
                ← Int.mul_assoc (x₁.den : Int) (y₂.den : Int), Int.mul_comm (x₁.den : Int) (y₂.den : Int),
                Int.mul_assoc (y₂.den : Int), ← Int.mul_assoc]
  have h2 : y₁.num * (x₁.den : Int) * ((x₂.den : Int) * (y₂.den : Int))
      = y₂.num * (x₂.den : Int) * ((x₁.den : Int) * (y₁.den : Int)) := by
    calc y₁.num * (x₁.den : Int) * ((x₂.den : Int) * (y₂.den : Int))
        = (y₁.num * (y₂.den : Int)) * ((x₁.den : Int) * (x₂.den : Int)) := by
            rw [Int.mul_assoc, Int.mul_comm (x₂.den : Int) (y₂.den : Int),
                ← Int.mul_assoc (x₁.den : Int) (y₂.den : Int), Int.mul_comm (x₁.den : Int) (y₂.den : Int),
                Int.mul_assoc (y₂.den : Int), ← Int.mul_assoc]
      _ = (y₂.num * (y₁.den : Int)) * ((x₁.den : Int) * (x₂.den : Int)) := by rw [hy]
      _ = y₂.num * (x₂.den : Int) * ((x₁.den : Int) * (y₁.den : Int)) := by
            rw [Int.mul_assoc y₂.num, Int.mul_comm (x₁.den : Int) (x₂.den : Int),
                ← Int.mul_assoc (y₁.den : Int) (x₂.den : Int), Int.mul_comm (y₁.den : Int) (x₂.den : Int),
                Int.mul_assoc (x₂.den : Int), Int.mul_comm (y₁.den : Int) (x₁.den : Int), ← Int.mul_assoc]
  rw [h1, h2]

theorem neg_wd (x₁ x₂ : RawQ) (hx : RawQ.equiv x₁ x₂) :
    RawQ.equiv (negRaw x₁) (negRaw x₂) := by
  unfold RawQ.equiv negRaw at *
  dsimp only
  rw [Int.neg_mul, Int.neg_mul, hx]

theorem mul_wd (x₁ y₁ x₂ y₂ : RawQ) (hx : RawQ.equiv x₁ x₂) (hy : RawQ.equiv y₁ y₂) :
    RawQ.equiv (mulRaw x₁ y₁) (mulRaw x₂ y₂) := by
  unfold RawQ.equiv mulRaw at *
  dsimp only
  rw [Int.natCast_mul, Int.natCast_mul]
  calc x₁.num * y₁.num * ((x₂.den : Int) * (y₂.den : Int))
      = (x₁.num * (x₂.den : Int)) * (y₁.num * (y₂.den : Int)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc y₁.num (x₂.den : Int),
              Int.mul_comm y₁.num (x₂.den : Int), Int.mul_assoc (x₂.den : Int), ← Int.mul_assoc]
    _ = (x₂.num * (x₁.den : Int)) * (y₂.num * (y₁.den : Int)) := by rw [hx, hy]
    _ = x₂.num * y₂.num * ((x₁.den : Int) * (y₁.den : Int)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (x₁.den : Int) y₂.num,
              Int.mul_comm (x₁.den : Int) y₂.num, Int.mul_assoc y₂.num, ← Int.mul_assoc]

theorem inv_wd (x₁ x₂ : RawQ) (hx : RawQ.equiv x₁ x₂) :
    RawQ.equiv (invRaw x₁) (invRaw x₂) := by
  unfold RawQ.equiv invRaw at *
  have hd1 : (0 : Int) < (x₁.den : Int) := by have := x₁.den_pos; omega
  have hd2 : (0 : Int) < (x₂.den : Int) := by have := x₂.den_pos; omega
  by_cases h1 : x₁.num > 0
  · have h2 : x₂.num > 0 := by
      have hp : x₁.num * (x₂.den : Int) > 0 := Int.mul_pos h1 hd2
      rw [hx] at hp
      by_cases hle : x₂.num ≤ 0
      · have hnp : x₂.num * (x₁.den : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hle (Int.le_of_lt hd1)
        omega
      · omega
    rw [dif_pos h1, dif_pos h2]
    dsimp only
    have he1 : (x₁.num.toNat : Int) = x₁.num := by omega
    have he2 : (x₂.num.toNat : Int) = x₂.num := by omega
    rw [he1, he2, Int.mul_comm (x₁.den : Int) x₂.num, Int.mul_comm (x₂.den : Int) x₁.num]
    exact hx.symm
  · by_cases h1n : x₁.num < 0
    · have h2n : x₂.num < 0 := by
        have hp : (-x₁.num) * (x₂.den : Int) > 0 := Int.mul_pos (by omega) hd2
        rw [Int.neg_mul, hx, ← Int.neg_mul] at hp
        by_cases hge : x₂.num ≥ 0
        · have hnp : (-x₂.num) * (x₁.den : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (Int.le_of_lt hd1)
          omega
        · omega
      have h2not : ¬ (x₂.num > 0) := by omega
      rw [dif_neg h1, dif_pos h1n, dif_neg h2not, dif_pos h2n]
      dsimp only
      have he1 : ((-x₁.num).toNat : Int) = -x₁.num := by omega
      have he2 : ((-x₂.num).toNat : Int) = -x₂.num := by omega
      rw [he1, he2, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.neg_mul, Int.mul_neg, Int.neg_neg,
          Int.mul_comm (x₁.den : Int) x₂.num, Int.mul_comm (x₂.den : Int) x₁.num]
      exact hx.symm
    · have h10 : x₁.num = 0 := by omega
      have h20 : x₂.num = 0 := by
        rw [h10, Int.zero_mul] at hx
        exact Int.eq_of_mul_eq_mul_right (by omega : (x₁.den : Int) ≠ 0) (by rw [Int.zero_mul]; exact hx.symm)
      rw [dif_neg h1, dif_neg h1n, dif_neg (by omega), dif_neg (by omega)]

theorem le_wd (x₁ y₁ x₂ y₂ : RawQ) (hx : RawQ.equiv x₁ x₂) (hy : RawQ.equiv y₁ y₂) :
    leRaw x₁ y₁ = leRaw x₂ y₂ := by
  apply propext
  unfold leRaw RawQ.equiv at *
  have hd1 : (0 : Int) < (x₁.den : Int) := by have := x₁.den_pos; omega
  have hd2 : (0 : Int) < (x₂.den : Int) := by have := x₂.den_pos; omega
  have he1 : (0 : Int) < (y₁.den : Int) := by have := y₁.den_pos; omega
  have he2 : (0 : Int) < (y₂.den : Int) := by have := y₂.den_pos; omega
  have hmul_pos : ∀ {a b c : Int}, 0 < c → (a ≤ b ↔ a * c ≤ b * c) := by
    intro a b c hc
    constructor
    · intro h; exact Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hc)
    · intro h
      by_cases hgt : b < a
      · have h1 : (a - b) * c > 0 := Int.mul_pos (by omega) hc
        rw [Int.sub_mul] at h1; omega
      · omega
  have h12 : (x₁.num * (y₁.den : Int)) * ((x₂.den : Int) * (y₂.den : Int))
      = (x₂.num * (y₂.den : Int)) * ((x₁.den : Int) * (y₁.den : Int)) := by
    calc (x₁.num * (y₁.den : Int)) * ((x₂.den : Int) * (y₂.den : Int))
        = (x₁.num * (x₂.den : Int)) * ((y₁.den : Int) * (y₂.den : Int)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc (y₁.den : Int) (x₂.den : Int),
                Int.mul_comm (y₁.den : Int) (x₂.den : Int), Int.mul_assoc (x₂.den : Int), ← Int.mul_assoc]
      _ = (x₂.num * (x₁.den : Int)) * ((y₁.den : Int) * (y₂.den : Int)) := by rw [hx]
      _ = (x₂.num * (y₂.den : Int)) * ((x₁.den : Int) * (y₁.den : Int)) := by
            rw [Int.mul_assoc x₂.num, Int.mul_comm (y₁.den : Int) (y₂.den : Int),
                ← Int.mul_assoc (x₁.den : Int) (y₂.den : Int), Int.mul_comm (x₁.den : Int) (y₂.den : Int),
                Int.mul_assoc (y₂.den : Int), ← Int.mul_assoc]
  have h21 : (y₁.num * (x₁.den : Int)) * ((x₂.den : Int) * (y₂.den : Int))
      = (y₂.num * (x₂.den : Int)) * ((x₁.den : Int) * (y₁.den : Int)) := by
    calc (y₁.num * (x₁.den : Int)) * ((x₂.den : Int) * (y₂.den : Int))
        = (y₁.num * (y₂.den : Int)) * ((x₁.den : Int) * (x₂.den : Int)) := by
            rw [Int.mul_assoc, Int.mul_comm (x₂.den : Int) (y₂.den : Int),
                ← Int.mul_assoc (x₁.den : Int) (y₂.den : Int), Int.mul_comm (x₁.den : Int) (y₂.den : Int),
                Int.mul_assoc (y₂.den : Int), ← Int.mul_assoc]
      _ = (y₂.num * (y₁.den : Int)) * ((x₁.den : Int) * (x₂.den : Int)) := by rw [hy]
      _ = (y₂.num * (x₂.den : Int)) * ((x₁.den : Int) * (y₁.den : Int)) := by
            rw [Int.mul_assoc y₂.num, Int.mul_comm (x₁.den : Int) (x₂.den : Int),
                ← Int.mul_assoc (y₁.den : Int) (x₂.den : Int), Int.mul_comm (y₁.den : Int) (x₂.den : Int),
                Int.mul_assoc (x₂.den : Int), Int.mul_comm (y₁.den : Int) (x₁.den : Int), ← Int.mul_assoc]
  rw [hmul_pos (Int.mul_pos hd2 he2), h12, h21, ← hmul_pos (Int.mul_pos hd1 he1)]

def add : Q → Q → Q := Quotient.lift₂ (fun x y => Quotient.mk RawQ.setoid (addRaw x y))
  (fun _ _ _ _ hx hy => Quotient.sound (add_wd _ _ _ _ hx hy))

def neg : Q → Q := Quotient.lift (fun x => Quotient.mk RawQ.setoid (negRaw x))
  (fun _ _ hx => Quotient.sound (neg_wd _ _ hx))

def mul : Q → Q → Q := Quotient.lift₂ (fun x y => Quotient.mk RawQ.setoid (mulRaw x y))
  (fun _ _ _ _ hx hy => Quotient.sound (mul_wd _ _ _ _ hx hy))

def inv : Q → Q := Quotient.lift (fun x => Quotient.mk RawQ.setoid (invRaw x))
  (fun _ _ hx => Quotient.sound (inv_wd _ _ hx))

def le : Q → Q → Prop := Quotient.lift₂ leRaw le_wd

def lt (x y : Q) : Prop := le x y ∧ ¬ le y x

/-- `CSGM.Q` is a linearly ordered field (zero external dependencies, zero custom axioms). -/
instance : OrderedField Q where
  zero := zero
  one := one
  add := add
  neg := neg
  mul := mul
  inv := inv
  le := le
  lt := lt
  add_assoc a b c := Quotient.inductionOn₃ a b c fun x y z => Quotient.sound (by
    show RawQ.equiv (addRaw (addRaw x y) z) (addRaw x (addRaw y z))
    unfold RawQ.equiv addRaw
    dsimp only
    simp only [Int.natCast_mul, Int.add_mul, Int.add_assoc]
    congr 1
    · ac_rfl
    · congr 1 <;> ac_rfl)
  add_comm a b := Quotient.inductionOn₂ a b fun x y => Quotient.sound (by
    show RawQ.equiv (addRaw x y) (addRaw y x)
    unfold RawQ.equiv addRaw; dsimp only
    rw [Int.natCast_mul, Int.natCast_mul, Int.add_comm, Int.mul_comm (y.den : Int) (x.den : Int)])
  zero_add a := Quotient.inductionOn a fun x => Quotient.sound (by
    show RawQ.equiv (addRaw ⟨0, 1, by decide⟩ x) x
    unfold RawQ.equiv addRaw; dsimp only
    rw [Int.zero_mul, Int.zero_add, Nat.one_mul]; change x.num * (1 : Int) * _ = _; rw [Int.mul_one])
  add_left_neg a := Quotient.inductionOn a fun x => Quotient.sound (by
    show RawQ.equiv (addRaw (negRaw x) x) ⟨0, 1, by decide⟩
    unfold RawQ.equiv addRaw negRaw; dsimp only
    rw [Int.neg_mul, Int.add_left_neg, Int.zero_mul, Int.zero_mul])
  mul_assoc a b c := Quotient.inductionOn₃ a b c fun x y z => Quotient.sound (by
    show RawQ.equiv (mulRaw (mulRaw x y) z) (mulRaw x (mulRaw y z))
    unfold RawQ.equiv mulRaw; dsimp only
    rw [Nat.mul_assoc]; ac_rfl)
  mul_comm a b := Quotient.inductionOn₂ a b fun x y => Quotient.sound (by
    show RawQ.equiv (mulRaw x y) (mulRaw y x)
    unfold RawQ.equiv mulRaw; dsimp only
    rw [Int.mul_comm x.num y.num, Nat.mul_comm x.den y.den])
  one_mul a := Quotient.inductionOn a fun x => Quotient.sound (by
    show RawQ.equiv (mulRaw ⟨1, 1, by decide⟩ x) x
    unfold RawQ.equiv mulRaw; dsimp only
    rw [Int.one_mul, Nat.one_mul])
  left_distrib a b c := Quotient.inductionOn₃ a b c fun x y z => Quotient.sound (by
    show RawQ.equiv (mulRaw x (addRaw y z)) (addRaw (mulRaw x y) (mulRaw x z))
    unfold RawQ.equiv mulRaw addRaw; dsimp only
    rw [Int.mul_add, Int.add_mul, Int.add_mul,
        Int.natCast_mul, Int.natCast_mul, Int.natCast_mul, Int.natCast_mul, Int.natCast_mul]
    congr 1 <;> ac_rfl)
  zero_ne_one := by
    intro h
    have heq : RawQ.equiv ⟨0, 1, by decide⟩ ⟨1, 1, by decide⟩ := Quotient.exact h
    unfold RawQ.equiv at heq
    dsimp only at heq
    omega
  mul_inv_cancel a ha := Quotient.inductionOn a (fun x hx => Quotient.sound (by
    show RawQ.equiv (mulRaw x (invRaw x)) ⟨1, 1, by decide⟩
    have hnz : x.num ≠ 0 := by
      intro h0
      apply hx
      exact Quotient.sound (by
        show RawQ.equiv x ⟨0, 1, by decide⟩
        unfold RawQ.equiv; dsimp only; rw [h0, Int.zero_mul, Int.zero_mul])
    unfold RawQ.equiv mulRaw invRaw
    by_cases hp : x.num > 0
    · rw [dif_pos hp]; dsimp only
      rw [Int.natCast_mul, Int.one_mul]
      change x.num * (x.den : Int) * (1 : Int) = (x.den : Int) * (x.num.toNat : Int)
      have he : (x.num.toNat : Int) = x.num := by omega
      rw [Int.mul_one, he, Int.mul_comm]
    · have hn : x.num < 0 := by omega
      rw [dif_neg hp, dif_pos hn]; dsimp only
      rw [Int.natCast_mul, Int.one_mul]
      change x.num * -(x.den : Int) * (1 : Int) = (x.den : Int) * ((-x.num).toNat : Int)
      have he : ((-x.num).toNat : Int) = -x.num := by omega
      rw [Int.mul_one, he, Int.mul_neg, Int.mul_neg, Int.mul_comm]
    )) ha
  inv_zero := Quotient.sound (by
    show RawQ.equiv (invRaw ⟨0, 1, by decide⟩) ⟨0, 1, by decide⟩
    unfold invRaw; dsimp only
    rw [dif_neg (by decide), dif_neg (by decide)]
    rfl)
  le_refl a := Quotient.inductionOn a fun x => Int.le_refl _
  le_trans {a b c} := Quotient.inductionOn₃ a b c fun x y z h1 h2 => by
    show leRaw x z
    unfold leRaw at *
    have hy : (0 : Int) < (y.den : Int) := by have := y.den_pos; omega
    have hmul : x.num * (z.den : Int) * (y.den : Int) ≤ z.num * (x.den : Int) * (y.den : Int) := by
      have h1' := Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt (show (0 : Int) < (z.den : Int) by have := z.den_pos; omega))
      have h2' := Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt (show (0 : Int) < (x.den : Int) by have := x.den_pos; omega))
      have he1 : x.num * (z.den : Int) * (y.den : Int) = x.num * (y.den : Int) * (z.den : Int) := by ac_rfl
      have he2 : y.num * (x.den : Int) * (z.den : Int) = y.num * (z.den : Int) * (x.den : Int) := by ac_rfl
      have he3 : z.num * (y.den : Int) * (x.den : Int) = z.num * (x.den : Int) * (y.den : Int) := by ac_rfl
      rw [he1, ← he3]
      exact Int.le_trans h1' (by rw [he2]; exact h2')
    by_cases hgt : z.num * (x.den : Int) < x.num * (z.den : Int)
    · have hpos : (x.num * (z.den : Int) - z.num * (x.den : Int)) * (y.den : Int) > 0 :=
        Int.mul_pos (by omega) hy
      rw [Int.sub_mul] at hpos; omega
    · omega
  le_antisymm {a b} := Quotient.inductionOn₂ a b fun x y h1 h2 => Quotient.sound (by
    show RawQ.equiv x y
    have h1' : leRaw x y := h1
    have h2' : leRaw y x := h2
    unfold leRaw at h1' h2'
    unfold RawQ.equiv
    exact Int.le_antisymm h1' h2')
  le_total a b := Quotient.inductionOn₂ a b fun x y => by
    show leRaw x y ∨ leRaw y x
    unfold leRaw
    omega
  lt_iff_le_not_le _ _ := Iff.rfl
  add_le_add_left {a b} h c := Quotient.inductionOn₃ a b c (fun x y z hxy => by
    show leRaw (addRaw z x) (addRaw z y)
    have hxy' : leRaw x y := hxy
    unfold leRaw at hxy' ⊢; unfold addRaw; dsimp only
    rw [Int.natCast_mul, Int.natCast_mul, Int.add_mul, Int.add_mul]
    have h1 : z.num * (x.den : Int) * ((z.den : Int) * (y.den : Int))
        = z.num * (y.den : Int) * ((z.den : Int) * (x.den : Int)) := by ac_rfl
    have h2 : x.num * (z.den : Int) * ((z.den : Int) * (y.den : Int))
        ≤ y.num * (z.den : Int) * ((z.den : Int) * (x.den : Int)) := by
      have hz2 : (0 : Int) ≤ (z.den : Int) * (z.den : Int) := by
        have := z.den_pos; exact Int.mul_nonneg (by omega) (by omega)
      have hm := Int.mul_le_mul_of_nonneg_right hxy' hz2
      have hl : x.num * (z.den : Int) * ((z.den : Int) * (y.den : Int))
          = (x.num * (y.den : Int)) * ((z.den : Int) * (z.den : Int)) := by ac_rfl
      have hr : y.num * (z.den : Int) * ((z.den : Int) * (x.den : Int))
          = (y.num * (x.den : Int)) * ((z.den : Int) * (z.den : Int)) := by ac_rfl
      rw [hl, hr]; exact hm
    rw [h1]
    exact Int.add_le_add_left h2 _) h
  mul_nonneg {a b} := Quotient.inductionOn₂ a b fun x y hx hy => by
    show leRaw ⟨0, 1, by decide⟩ (mulRaw x y)
    have hx' : leRaw ⟨0, 1, by decide⟩ x := hx
    have hy' : leRaw ⟨0, 1, by decide⟩ y := hy
    unfold leRaw at hx' hy' ⊢; unfold mulRaw; dsimp only at hx' hy' ⊢
    change (0 : Int) * (x.den : Int) ≤ x.num * (1 : Int) at hx'
    change (0 : Int) * (y.den : Int) ≤ y.num * (1 : Int) at hy'
    change (0 : Int) * ((x.den * y.den : Nat) : Int) ≤ x.num * y.num * (1 : Int)
    rw [Int.zero_mul, Int.mul_one] at hx' hy' ⊢
    exact Int.mul_nonneg hx' hy'

end Q

end CSGM
