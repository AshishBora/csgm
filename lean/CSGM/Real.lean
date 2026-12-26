/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module constructs the real numbers `CSGM.Real` via non-negative Dedekind cuts
(`NNReal`) over `CSGM.Q` and their Grothendieck group `Quotient (NNReal × NNReal)`,
and proves `instance : SqrtField CSGM.Real` with zero external dependencies and
zero custom axioms. This machine-checks that `SqrtField` is consistent and inhabited,
confirming that every polymorphic theorem in `CSGM` is non-vacuous.
-/
import CSGM.Rat

namespace CSGM

namespace Q

theorem archimedean (u : Q) : ∃ n : Nat, u ≤ ofNat Q n := by
  refine Quotient.inductionOn u (fun x => ?_)
  refine ⟨x.num.toNat, ?_⟩
  have hofNat : ∀ k : Nat, ofNat Q k = Q.mk (k : Int) 1 (by decide) := by
    intro k
    induction k with
    | zero => rfl
    | succ m ih =>
      rw [OrderedField.ofNat_succ, ih]
      apply Quotient.sound
      show RawQ.equiv (addRaw ⟨(m : Int), 1, by decide⟩ ⟨1, 1, by decide⟩) ⟨((m + 1 : Nat) : Int), 1, by decide⟩
      unfold RawQ.equiv addRaw; dsimp only
      omega
  rw [hofNat]
  show leRaw x ⟨(x.num.toNat : Int), 1, by decide⟩
  unfold leRaw; dsimp only
  have hd : (1 : Int) ≤ (x.den : Int) := by have := x.den_pos; omega
  have h1 : x.num * (1 : Int) ≤ (x.num.toNat : Int) := by omega
  have h2 : (x.num.toNat : Int) * (1 : Int) ≤ (x.num.toNat : Int) * (x.den : Int) :=
    Int.mul_le_mul_of_nonneg_left hd (by omega)
  omega

theorem lt_of_not_le {a b : Q} (h : ¬ b ≤ a) : a < b := by
  rcases OrderedField.lt_or_ge a b with hlt | hge
  · exact hlt
  · exact absurd hge h

theorem sub_pos_of_lt {a b : Q} (h : a < b) : (0 : Q) < b - a := by
  apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mpr (OrderedField.le_of_lt h))
  intro heq
  have h1 : b = a := by
    apply OrderedField.add_right_cancel (c := -a)
    rw [OrderedField.add_right_neg]; exact heq.symm
  exact OrderedField.ne_of_lt h h1.symm

theorem dense_mid {a b : Q} (h : a < b) : ∃ m : Q, a < m ∧ m < b := by
  let m := (a + b) / (2 : Q)
  have h2 : (0 : Q) < (2 : Q) := OrderedField.two_pos
  have h2ne : (2 : Q) ≠ 0 := OrderedField.ne_of_gt h2
  have ha2 : a * (2 : Q) = a + a := by
    rw [OrderedField.mul_comm]
    show ((1 : Q) + 1) * a = a + a
    rw [OrderedField.right_distrib, OrderedField.one_mul]
  have hb2 : b * (2 : Q) = b + b := by
    rw [OrderedField.mul_comm]
    show ((1 : Q) + 1) * b = b + b
    rw [OrderedField.right_distrib, OrderedField.one_mul]
  refine ⟨m, ?_, ?_⟩
  · apply lt_of_not_le
    intro hle
    have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt h2)
    rw [OrderedField.mul_div_cancel h2ne, ha2] at h1
    have h2' := OrderedField.add_le_add_left (OrderedField.le_of_lt h) a
    have heq : a + b = a + a := OrderedField.le_antisymm h1 h2'
    exact OrderedField.ne_of_lt h (OrderedField.add_left_cancel heq).symm
  · apply lt_of_not_le
    intro hle
    have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt h2)
    rw [OrderedField.mul_div_cancel h2ne, hb2] at h1
    have h2' := OrderedField.add_le_add_right (OrderedField.le_of_lt h) b
    have heq : b + b = a + b := OrderedField.le_antisymm h1 h2'
    exact OrderedField.ne_of_lt h (OrderedField.add_right_cancel heq).symm

end Q

/-- Non-negative Dedekind cuts over `CSGM.Q`. -/
structure NNReal where
  cut : Q → Prop
  neg_mem : ∀ q : Q, q < 0 → cut q
  upper_bound : ∃ u : Q, ¬ cut u
  downward : ∀ {p q : Q}, p ≤ q → cut q → cut p
  open_above : ∀ {q : Q}, cut q → ∃ r : Q, q < r ∧ cut r

namespace NNReal

theorem ext {x y : NNReal} (h : ∀ q : Q, x.cut q ↔ y.cut q) : x = y := by
  cases x; cases y
  congr
  funext q
  exact propext (h q)

theorem not_mem_of_le {x : NNReal} {p q : Q} (hp : ¬ x.cut p) (hpq : p ≤ q) : ¬ x.cut q :=
  fun hq => hp (x.downward hpq hq)

theorem lt_of_mem_not_mem {x : NNReal} {p q : Q} (hp : x.cut p) (hq : ¬ x.cut q) : p < q :=
  Q.lt_of_not_le (fun hle => hq (x.downward hle hp))

/-- Universal Archimedean gap lemma: for any `x : NNReal` and `δ > 0`, there exists `a : Q`
    such that `x.cut a` and `¬ x.cut (a + δ)`. -/
theorem exists_cut_gap (x : NNReal) {δ : Q} (hδ : (0 : Q) < δ) :
    ∃ a : Q, x.cut a ∧ ¬ x.cut (a + δ) := by
  obtain ⟨u, hu⟩ := x.upper_bound
  obtain ⟨N, hN⟩ := Q.archimedean ((u + δ) / δ)
  have hstep : ∀ n : Nat, ¬ x.cut (-(δ) + ofNat Q n * δ) →
      ∃ a : Q, x.cut a ∧ ¬ x.cut (a + δ) := by
    intro n
    induction n with
    | zero =>
      intro h0
      exfalso
      rw [OrderedField.ofNat_zero, OrderedField.zero_mul, OrderedField.add_zero] at h0
      have hneg : -δ < (0 : Q) := by
        apply Q.lt_of_not_le
        intro hle
        have h1 := OrderedField.neg_le_neg hle
        rw [OrderedField.neg_neg, OrderedField.neg_zero] at h1
        exact OrderedField.not_le_of_lt hδ h1
      exact h0 (x.neg_mem (-δ) hneg)
    | succ k ih =>
      intro hk1
      by_cases hk : x.cut (-δ + ofNat Q k * δ)
      · refine ⟨-δ + ofNat Q k * δ, hk, ?_⟩
        have heq : (-δ + ofNat Q k * δ) + δ = -δ + ofNat Q (k + 1) * δ := by
          rw [OrderedField.ofNat_succ, OrderedField.right_distrib, OrderedField.one_mul,
              OrderedField.add_assoc]
        rw [heq]
        exact hk1
      · exact ih hk
  apply hstep N
  apply not_mem_of_le hu
  have h1 := (OrderedField.div_le_iff hδ).mp hN
  have h2 : u ≤ -δ + ofNat Q N * δ := by
    have hadd := OrderedField.add_le_add_left h1 (-δ)
    have hl : -δ + (u + δ) = u := by
      rw [OrderedField.add_comm u δ, ← OrderedField.add_assoc, OrderedField.add_left_neg,
          OrderedField.zero_add]
    rw [hl] at hadd
    exact hadd
  exact h2

/-- Positive Archimedean gap lemma: if `x.cut 0` (i.e., `x > 0`), we can choose `0 ≤ a`. -/
theorem exists_pos_cut_gap (x : NNReal) (hx : x.cut 0) {δ : Q} (hδ : (0 : Q) < δ) :
    ∃ a : Q, (0 : Q) ≤ a ∧ x.cut a ∧ ¬ x.cut (a + δ) := by
  obtain ⟨u, hu⟩ := x.upper_bound
  obtain ⟨N, hN⟩ := Q.archimedean (u / δ)
  have hstep : ∀ n : Nat, ¬ x.cut (ofNat Q n * δ) →
      ∃ a : Q, (0 : Q) ≤ a ∧ x.cut a ∧ ¬ x.cut (a + δ) := by
    intro n
    induction n with
    | zero =>
      intro h0
      rw [OrderedField.ofNat_zero, OrderedField.zero_mul] at h0
      exact absurd hx h0
    | succ k ih =>
      intro hk1
      by_cases hk : x.cut (ofNat Q k * δ)
      · refine ⟨ofNat Q k * δ, OrderedField.mul_nonneg (OrderedField.ofNat_nonneg k) (OrderedField.le_of_lt hδ), hk, ?_⟩
        have heq : ofNat Q k * δ + δ = ofNat Q (k + 1) * δ := by
          rw [OrderedField.ofNat_succ, OrderedField.right_distrib, OrderedField.one_mul]
        rw [heq]; exact hk1
      · exact ih hk
  apply hstep N
  exact not_mem_of_le hu ((OrderedField.div_le_iff hδ).mp hN)

def zero : NNReal where
  cut q := q < 0
  neg_mem _ h := h
  upper_bound := ⟨0, fun h => OrderedField.not_le_of_lt h (OrderedField.le_refl 0)⟩
  downward hpq hq := OrderedField.lt_of_le_of_lt hpq hq
  open_above hq := Q.dense_mid hq

def one : NNReal where
  cut q := q < 1
  neg_mem _ h := OrderedField.lt_trans h OrderedField.zero_lt_one
  upper_bound := ⟨1, fun h => OrderedField.not_le_of_lt h (OrderedField.le_refl 1)⟩
  downward hpq hq := OrderedField.lt_of_le_of_lt hpq hq
  open_above hq := Q.dense_mid hq

def le (x y : NNReal) : Prop := ∀ q : Q, x.cut q → y.cut q

theorem le_refl (x : NNReal) : le x x := fun _ h => h
theorem le_trans {x y z : NNReal} (h1 : le x y) (h2 : le y z) : le x z := fun q h => h2 q (h1 q h)
theorem le_antisymm {x y : NNReal} (h1 : le x y) (h2 : le y x) : x = y := ext fun q => ⟨h1 q, h2 q⟩
theorem le_total (x y : NNReal) : le x y ∨ le y x := by
  by_cases h : le x y
  · exact Or.inl h
  · right
    intro q hq
    have hex : ∃ p : Q, x.cut p ∧ ¬ y.cut p := by
      apply Classical.byContradiction
      intro hnot
      apply h
      intro p hp
      apply Classical.byContradiction
      intro hny
      exact hnot ⟨p, hp, hny⟩
    obtain ⟨p, hxp, hnyp⟩ := hex
    have hqp : q < p := lt_of_mem_not_mem hq hnyp
    exact x.downward (OrderedField.le_of_lt hqp) hxp

def add (x y : NNReal) : NNReal where
  cut q := ∃ a b : Q, x.cut a ∧ y.cut b ∧ q = a + b
  neg_mem q hq := by
    have h2 : (0 : Q) < (2 : Q) := OrderedField.two_pos
    have hhalf : q / (2 : Q) < 0 := by
      apply Q.lt_of_not_le
      intro hle
      have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt h2)
      rw [OrderedField.zero_mul, OrderedField.mul_div_cancel (OrderedField.ne_of_gt h2)] at h1
      exact OrderedField.not_le_of_lt hq h1
    refine ⟨q / (2 : Q), q / (2 : Q), x.neg_mem _ hhalf, y.neg_mem _ hhalf, ?_⟩
    rw [← OrderedField.add_div]
    have h2q : q + q = q * (2 : Q) := by
      rw [OrderedField.mul_comm]
      show q + q = ((1 : Q) + 1) * q
      rw [OrderedField.right_distrib, OrderedField.one_mul]
    rw [h2q]
    show q = (q * (2 : Q)) * OrderedField.inv (2 : Q)
    rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt h2), OrderedField.mul_one]
  upper_bound := by
    obtain ⟨u, hu⟩ := x.upper_bound
    obtain ⟨v, hv⟩ := y.upper_bound
    refine ⟨u + v, ?_⟩
    rintro ⟨a, b, ha, hb, heq⟩
    have h1 : a < u := lt_of_mem_not_mem ha hu
    have h2 : b < v := lt_of_mem_not_mem hb hv
    have hsum : a + b < u + v := by
      have hle := OrderedField.add_le_add (OrderedField.le_of_lt h1) (OrderedField.le_of_lt h2)
      apply OrderedField.lt_of_le_of_ne hle
      intro he
      have hle1 : u ≤ a := by
        have h3 := OrderedField.add_le_add_left (OrderedField.le_of_lt h2) u
        rw [← he] at h3
        have h4 := OrderedField.add_le_add_right h3 (-b)
        rw [OrderedField.add_assoc a b (-b), OrderedField.add_right_neg, OrderedField.add_zero] at h4
        have h5 : u + b + -b = u := by
          rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
        rw [h5] at h4
        exact h4
      exact OrderedField.not_le_of_lt h1 hle1
    rw [← heq] at hsum
    exact OrderedField.not_le_of_lt hsum (OrderedField.le_refl _)
  downward {p q} hpq := by
    rintro ⟨a, b, ha, hb, rfl⟩
    refine ⟨p - b, b, x.downward ?_ ha, hb, ?_⟩
    · have h1 := OrderedField.sub_le_sub_right hpq b
      have h2 : a + b - b = a := by
        show a + b + -b = a
        rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
      rw [h2] at h1
      exact h1
    · show p = p + -b + b
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
  open_above {q} := by
    rintro ⟨a, b, ha, hb, rfl⟩
    obtain ⟨a', ha', ha'mem⟩ := x.open_above ha
    refine ⟨a' + b, ?_, ⟨a', b, ha'mem, hb, rfl⟩⟩
    apply OrderedField.lt_of_le_of_ne (OrderedField.add_le_add_right (OrderedField.le_of_lt ha') b)
    intro heq
    exact OrderedField.ne_of_lt ha' (OrderedField.add_right_cancel heq)

theorem add_comm (x y : NNReal) : add x y = add y x := ext fun q => by
  constructor <;> (rintro ⟨a, b, ha, hb, rfl⟩; exact ⟨b, a, hb, ha, OrderedField.add_comm a b⟩)

theorem add_assoc (x y z : NNReal) : add (add x y) z = add x (add y z) := ext fun q => by
  constructor
  · rintro ⟨ab, c, ⟨a, b, ha, hb, rfl⟩, hc, rfl⟩
    exact ⟨a, b + c, ha, ⟨b, c, hb, hc, rfl⟩, OrderedField.add_assoc a b c⟩
  · rintro ⟨a, bc, ha, ⟨b, c, hb, hc, rfl⟩, rfl⟩
    exact ⟨a + b, c, ⟨a, b, ha, hb, rfl⟩, hc, (OrderedField.add_assoc a b c).symm⟩

theorem zero_add (x : NNReal) : add zero x = x := ext fun q => by
  constructor
  · rintro ⟨a, b, ha, hb, rfl⟩
    have hle : a + b ≤ b := by
      have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt ha) b
      rw [OrderedField.zero_add] at h1; exact h1
    exact x.downward hle hb
  · intro hq
    obtain ⟨r, hqr, hrmem⟩ := x.open_above hq
    refine ⟨q - r, r, ?_, hrmem, ?_⟩
    · show q - r < 0
      apply Q.lt_of_not_le
      intro hle
      exact OrderedField.not_le_of_lt hqr (OrderedField.sub_nonneg.mp hle)
    · show q = q + -r + r
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]

theorem add_le_add_left {x y : NNReal} (h : le x y) (z : NNReal) : le (add z x) (add z y) := by
  rintro q ⟨a, b, ha, hb, rfl⟩
  exact ⟨a, b, ha, h b hb, rfl⟩

theorem add_le_cancel_left {x y z : NNReal} (h : le (add z x) (add z y)) : le x y := by
  intro q hq
  obtain ⟨r, hqr, hrmem⟩ := x.open_above hq
  have hδ : (0 : Q) < r - q := by
    apply Q.lt_of_not_le
    intro hle
    have h1 := OrderedField.add_le_add_right hle q
    rw [OrderedField.zero_add] at h1
    have h2 : r - q + q = r := by
      show r + -q + q = r; rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [h2] at h1
    exact OrderedField.not_le_of_lt hqr h1
  obtain ⟨a, ha, hna⟩ := exists_cut_gap z hδ
  have hmem : (add z y).cut (a + r) := h (a + r) ⟨a, r, ha, hrmem, rfl⟩
  obtain ⟨a', b', ha', hb', heq⟩ := hmem
  have ha'lt : a' < a + (r - q) := lt_of_mem_not_mem ha' hna
  have hqb' : q ≤ b' := by
    have h1 : a + r = a' + b' := heq
    have h2 : a' + b' ≤ (a + (r - q)) + b' := OrderedField.add_le_add_right (OrderedField.le_of_lt ha'lt) b'
    rw [← h1] at h2
    have h3 : (a + (r - q)) + b' = (a + r) + (b' - q) := by
      show (a + (r + -q)) + b' = (a + r) + (b' + -q)
      rw [← OrderedField.add_assoc a r (-q), OrderedField.add_assoc (a + r),
          OrderedField.add_comm (-q) b']
    rw [h3] at h2
    have h4 := OrderedField.add_le_add_left h2 (-(a + r))
    rw [OrderedField.add_left_neg, ← OrderedField.add_assoc, OrderedField.add_left_neg,
        OrderedField.zero_add] at h4
    exact OrderedField.sub_nonneg.mp h4
  exact y.downward hqb' hb'

def mul (x y : NNReal) : NNReal where
  cut q := q < 0 ∨ ∃ a b : Q, (0 : Q) ≤ a ∧ (0 : Q) ≤ b ∧ x.cut a ∧ y.cut b ∧ q < a * b
  neg_mem _ h := Or.inl h
  upper_bound := by
    obtain ⟨u, hu⟩ := x.upper_bound
    obtain ⟨v, hv⟩ := y.upper_bound
    have hu0 : (0 : Q) ≤ u := by
      apply Classical.byContradiction; intro h
      exact hu (x.neg_mem u (Q.lt_of_not_le h))
    have hv0 : (0 : Q) ≤ v := by
      apply Classical.byContradiction; intro h
      exact hv (y.neg_mem v (Q.lt_of_not_le h))
    refine ⟨u * v, ?_⟩
    rintro (hneg | ⟨a, b, ha0, hb0, ha, hb, hq⟩)
    · exact OrderedField.not_le_of_lt hneg (OrderedField.mul_nonneg hu0 hv0)
    · have h1 := OrderedField.mul_le_mul (OrderedField.le_of_lt (lt_of_mem_not_mem ha hu))
        (OrderedField.le_of_lt (lt_of_mem_not_mem hb hv)) hb0 hu0
      exact OrderedField.not_le_of_lt hq h1
  downward {p q} hpq := by
    rintro (hneg | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact Or.inl (OrderedField.lt_of_le_of_lt hpq hneg)
    · exact Or.inr ⟨a, b, ha0, hb0, ha, hb, OrderedField.lt_of_le_of_lt hpq hlt⟩
  open_above {q} := by
    rintro (hneg | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · obtain ⟨m, hqm, hm0⟩ := Q.dense_mid hneg
      exact ⟨m, hqm, Or.inl hm0⟩
    · obtain ⟨m, hqm, hmab⟩ := Q.dense_mid hlt
      exact ⟨m, hqm, Or.inr ⟨a, b, ha0, hb0, ha, hb, hmab⟩⟩

theorem mul_comm (x y : NNReal) : mul x y = mul y x := ext fun q => by
  constructor
  · rintro (h | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact Or.inl h
    · exact Or.inr ⟨b, a, hb0, ha0, hb, ha, by rw [OrderedField.mul_comm]; exact hlt⟩
  · rintro (h | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact Or.inl h
    · exact Or.inr ⟨b, a, hb0, ha0, hb, ha, by rw [OrderedField.mul_comm]; exact hlt⟩

theorem one_mul (x : NNReal) : mul one x = x := ext fun q => by
  constructor
  · rintro (h | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact x.neg_mem q h
    · have ha1 : a ≤ 1 := OrderedField.le_of_lt ha
      have hab : a * b ≤ b := by
        have h := OrderedField.mul_le_mul_of_nonneg_right ha1 hb0
        rw [OrderedField.one_mul] at h; exact h
      exact x.downward (OrderedField.le_trans (OrderedField.le_of_lt hlt) hab) hb
  · intro hq
    rcases OrderedField.lt_or_ge q 0 with hneg | hnn
    · exact Or.inl hneg
    · obtain ⟨b, hqb, hbmem⟩ := x.open_above hq
      have hb_pos : (0 : Q) < b := OrderedField.lt_of_le_of_lt hnn hqb
      have hqb_lt1 : q / b < 1 := by
        apply Q.lt_of_not_le
        intro hle
        have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt hb_pos)
        rw [OrderedField.one_mul, OrderedField.mul_div_cancel (OrderedField.ne_of_gt hb_pos)] at h1
        exact OrderedField.not_le_of_lt hqb h1
      obtain ⟨a, hqa, ha1⟩ := Q.dense_mid hqb_lt1
      have ha0 : (0 : Q) ≤ a := OrderedField.le_trans (OrderedField.div_nonneg hnn (OrderedField.le_of_lt hb_pos))
        (OrderedField.le_of_lt hqa)
      refine Or.inr ⟨a, b, ha0, OrderedField.le_of_lt hb_pos, ha1, hbmem, ?_⟩
      apply Q.lt_of_not_le
      intro hle
      have h1 := OrderedField.div_le_div_of_nonneg_right hle (OrderedField.le_of_lt hb_pos)
      have hab : (a * b) / b = a := by
        show (a * b) * OrderedField.inv b = a
        rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt hb_pos), OrderedField.mul_one]
      rw [hab] at h1
      exact OrderedField.not_le_of_lt hqa h1

theorem mul_assoc (x y z : NNReal) : mul (mul x y) z = mul x (mul y z) := ext fun q => by
  constructor
  · rintro (h | ⟨ab, c, hab0, hc0, hab, hc, hlt⟩)
    · exact Or.inl h
    · rcases hab with hneg | ⟨a, b, ha0, hb0, ha, hb, hablt⟩
      · exact absurd hab0 (OrderedField.not_le_of_lt hneg)
      · obtain ⟨b', hbb', hb'mem⟩ := y.open_above hb
        obtain ⟨c', hcc', hc'mem⟩ := z.open_above hc
        have hb'0 : (0 : Q) ≤ b' := OrderedField.le_trans hb0 (OrderedField.le_of_lt hbb')
        have hc'0 : (0 : Q) ≤ c' := OrderedField.le_trans hc0 (OrderedField.le_of_lt hcc')
        have hbc_lt : b * c < b' * c' := by
          have h1 : b * c ≤ b' * c := OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt hbb') hc0
          have h2 : b' * c < b' * c' := by
            have hb'pos : (0 : Q) < b' := OrderedField.lt_of_le_of_lt hb0 hbb'
            have hdiff := OrderedField.mul_pos hb'pos (Q.sub_pos_of_lt hcc')
            rw [OrderedField.mul_sub] at hdiff
            exact Q.lt_of_not_le (fun hle => OrderedField.not_le_of_lt hdiff (by
              have hsub := OrderedField.sub_le_sub_right hle (b' * c)
              rw [OrderedField.sub_self] at hsub; exact hsub))
          exact OrderedField.lt_of_le_of_lt h1 h2
        refine Or.inr ⟨a, b * c, ha0, OrderedField.mul_nonneg hb0 hc0, ha,
          Or.inr ⟨b', c', hb'0, hc'0, hb'mem, hc'mem, hbc_lt⟩, ?_⟩
        rw [← OrderedField.mul_assoc]
        exact OrderedField.lt_of_lt_of_le hlt (OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt hablt) hc0)
  · rintro (h | ⟨a, bc, ha0, hbc0, ha, hbc, hlt⟩)
    · exact Or.inl h
    · rcases hbc with hneg | ⟨b, c, hb0, hc0, hb, hc, hbclt⟩
      · exact absurd hbc0 (OrderedField.not_le_of_lt hneg)
      · obtain ⟨a', haa', ha'mem⟩ := x.open_above ha
        obtain ⟨b', hbb', hb'mem⟩ := y.open_above hb
        have ha'0 : (0 : Q) ≤ a' := OrderedField.le_trans ha0 (OrderedField.le_of_lt haa')
        have hb'0 : (0 : Q) ≤ b' := OrderedField.le_trans hb0 (OrderedField.le_of_lt hbb')
        have hab_lt : a * b < a' * b' := by
          have h1 : a * b ≤ a' * b := OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt haa') hb0
          have h2 : a' * b < a' * b' := by
            have ha'pos : (0 : Q) < a' := OrderedField.lt_of_le_of_lt ha0 haa'
            have hdiff := OrderedField.mul_pos ha'pos (Q.sub_pos_of_lt hbb')
            rw [OrderedField.mul_sub] at hdiff
            exact Q.lt_of_not_le (fun hle => OrderedField.not_le_of_lt hdiff (by
              have hsub := OrderedField.sub_le_sub_right hle (a' * b)
              rw [OrderedField.sub_self] at hsub; exact hsub))
          exact OrderedField.lt_of_le_of_lt h1 h2
        refine Or.inr ⟨a * b, c, OrderedField.mul_nonneg ha0 hb0, hc0,
          Or.inr ⟨a', b', ha'0, hb'0, ha'mem, hb'mem, hab_lt⟩, hc, ?_⟩
        rw [OrderedField.mul_assoc]
        exact OrderedField.lt_of_lt_of_le hlt (OrderedField.mul_le_mul_of_nonneg_left (OrderedField.le_of_lt hbclt) ha0)

theorem left_distrib (x y z : NNReal) : mul x (add y z) = add (mul x y) (mul x z) := ext fun q => by
  constructor
  · rintro (hneg | ⟨a, bc, ha0, hbc0, ha, ⟨b, c, hb, hc, rfl⟩, hlt⟩)
    · exact (add (mul x y) (mul x z)).neg_mem q hneg
    · rcases OrderedField.lt_or_ge q 0 with hqneg | hqnn
      · exact (add (mul x y) (mul x z)).neg_mem q hqneg
      · -- Since `0 ≤ q < a * (b + c)`, we must have `0 < a` and `0 < b + c`
        have hapos : (0 : Q) < a := by
          apply Q.lt_of_not_le; intro hle
          have ha_eq0 : a = 0 := OrderedField.le_antisymm hle ha0
          rw [ha_eq0, OrderedField.zero_mul] at hlt
          exact OrderedField.not_le_of_lt hlt hqnn
        obtain ⟨b', hbb', hb'mem⟩ := y.open_above hb
        obtain ⟨c', hcc', hc'mem⟩ := z.open_above hc
        have hlt' : q < a * b + a * c := by rw [← OrderedField.left_distrib]; exact hlt
        let δ := (a * b + a * c - q) / (2 : Q)
        have hδ_pos : (0 : Q) < δ :=
          OrderedField.div_pos (Q.sub_pos_of_lt hlt') OrderedField.two_pos
        refine ⟨a * b - δ, a * c - δ, ?_, ?_, ?_⟩
        · rcases OrderedField.lt_or_ge (a * b - δ) 0 with h1 | h1
          · exact Or.inl h1
          · have hbpos : (0 : Q) ≤ b := by
              apply Classical.byContradiction; intro hnot
              have hbn := Q.lt_of_not_le hnot
              have hab_neg : a * b < 0 := by
                have hp := OrderedField.mul_pos hapos (Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hbn (by
                  have := OrderedField.neg_le_neg h; rw [OrderedField.neg_neg, OrderedField.neg_zero] at this; exact this)))
                rw [OrderedField.mul_neg] at hp
                exact Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hp (OrderedField.neg_nonpos h))
              have hdiff_neg : a * b - δ < 0 := by
                have hle := OrderedField.sub_le_sub (OrderedField.le_of_lt hab_neg) (OrderedField.le_of_lt hδ_pos)
                rw [OrderedField.sub_zero] at hle
                exact OrderedField.lt_of_lt_of_le (by
                  show a * b + -δ < 0 + -0
                  have h1' := OrderedField.add_le_add_right (OrderedField.le_of_lt hab_neg) (-δ)
                  rw [OrderedField.zero_add] at h1'
                  exact OrderedField.lt_of_le_of_lt h1' (Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hδ_pos (by
                    have := OrderedField.neg_le_neg h; rw [OrderedField.neg_neg, OrderedField.neg_zero] at this; exact this))))
                  (by rw [OrderedField.neg_zero, OrderedField.add_zero]; exact OrderedField.le_refl 0)
              exact OrderedField.not_le_of_lt hdiff_neg h1
            refine Or.inr ⟨a, b, ha0, hbpos, ha, hb, ?_⟩
            apply Q.lt_of_not_le; intro hle
            have h1 := OrderedField.sub_le_sub_left hle (a * b)
            have h2 : a * b - (a * b - δ) = δ := by
              show a * b + -(a * b + -δ) = δ
              rw [OrderedField.neg_add, OrderedField.neg_neg, ← OrderedField.add_assoc,
                  OrderedField.add_right_neg, OrderedField.zero_add]
            rw [h2, OrderedField.sub_self] at h1
            exact OrderedField.not_le_of_lt hδ_pos h1
        · rcases OrderedField.lt_or_ge (a * c - δ) 0 with h1 | h1
          · exact Or.inl h1
          · have hcpos : (0 : Q) ≤ c := by
              apply Classical.byContradiction; intro hnot
              have hcn := Q.lt_of_not_le hnot
              have hac_neg : a * c < 0 := by
                have hp := OrderedField.mul_pos hapos (Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hcn (by
                  have := OrderedField.neg_le_neg h; rw [OrderedField.neg_neg, OrderedField.neg_zero] at this; exact this)))
                rw [OrderedField.mul_neg] at hp
                exact Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hp (OrderedField.neg_nonpos h))
              have hdiff_neg : a * c - δ < 0 := by
                have h1' := OrderedField.add_le_add_right (OrderedField.le_of_lt hac_neg) (-δ)
                rw [OrderedField.zero_add] at h1'
                exact OrderedField.lt_of_le_of_lt h1' (Q.lt_of_not_le (fun h => OrderedField.not_le_of_lt hδ_pos (by
                  have := OrderedField.neg_le_neg h; rw [OrderedField.neg_neg, OrderedField.neg_zero] at this; exact this)))
              exact OrderedField.not_le_of_lt hdiff_neg h1
            refine Or.inr ⟨a, c, ha0, hcpos, ha, hc, ?_⟩
            apply Q.lt_of_not_le; intro hle
            have h1 := OrderedField.sub_le_sub_left hle (a * c)
            have h2 : a * c - (a * c - δ) = δ := by
              show a * c + -(a * c + -δ) = δ
              rw [OrderedField.neg_add, OrderedField.neg_neg, ← OrderedField.add_assoc,
                  OrderedField.add_right_neg, OrderedField.zero_add]
            rw [h2, OrderedField.sub_self] at h1
            exact OrderedField.not_le_of_lt hδ_pos h1
        · -- Show `q = (a * b - δ) + (a * c - δ)`
          have h2δ : δ + δ = a * b + a * c - q := by
            dsimp only [δ]
            rw [← OrderedField.add_div]
            have h2m : (a * b + a * c - q) + (a * b + a * c - q) = (a * b + a * c - q) * (2 : Q) := by
              rw [OrderedField.mul_comm (a * b + a * c - q) (2 : Q)]
              show _ = ((1 : Q) + 1) * _
              rw [OrderedField.right_distrib, OrderedField.one_mul]
            rw [h2m]
            show ((a * b + a * c - q) * (2 : Q)) * OrderedField.inv (2 : Q) = _
            rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt OrderedField.two_pos),
                OrderedField.mul_one]
          have hsum : (a * b - δ) + (a * c - δ) = (a * b + a * c) - (δ + δ) := by
            show (a * b + -δ) + (a * c + -δ) = (a * b + a * c) + -(δ + δ)
            rw [OrderedField.neg_add]
            calc (a * b + -δ) + (a * c + -δ)
                = a * b + (-δ + (a * c + -δ)) := OrderedField.add_assoc _ _ _
              _ = a * b + ((-δ + a * c) + -δ) := by rw [← OrderedField.add_assoc (-δ)]
              _ = a * b + ((a * c + -δ) + -δ) := by rw [OrderedField.add_comm (-δ) (a * c)]
              _ = a * b + (a * c + (-δ + -δ)) := by rw [OrderedField.add_assoc (a * c)]
              _ = (a * b + a * c) + (-δ + -δ) := (OrderedField.add_assoc _ _ _).symm
          rw [hsum, h2δ]
          show q = (a * b + a * c) + -(a * b + a * c + -q)
          rw [OrderedField.neg_add, OrderedField.neg_neg, ← OrderedField.add_assoc,
              OrderedField.add_right_neg, OrderedField.zero_add]
  · rintro ⟨p₁, p₂, hp₁, hp₂, rfl⟩
    rcases OrderedField.lt_or_ge (p₁ + p₂) 0 with hneg | hnn
    · exact Or.inl hneg
    · -- At least one of `p₁, p₂` is `≥ 0`, and if one is `< 0`, we can bound using the other
      rcases hp₁ with hp₁neg | ⟨a₁, b, ha₁0, hb0, ha₁, hb, hp₁lt⟩
      · rcases hp₂ with hp₂neg | ⟨a₂, c, ha₂0, hc0, ha₂, hc, hp₂lt⟩
        · exfalso
          have hsum_neg : p₁ + p₂ < 0 := by
            have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt hp₁neg) p₂
            rw [OrderedField.zero_add] at h1
            exact OrderedField.lt_of_le_of_lt h1 hp₂neg
          exact OrderedField.not_le_of_lt hsum_neg hnn
        · -- `p₁ < 0`, `p₂ < a₂ * c`: pick `b < 0` close to `0` so `a₂ * b > p₁`
          have ha₂pos : (0 : Q) < a₂ := by
            apply Q.lt_of_not_le; intro hle
            have ha0 : a₂ = 0 := OrderedField.le_antisymm hle ha₂0
            rw [ha0, OrderedField.zero_mul] at hp₂lt
            have hsum_neg : p₁ + p₂ < 0 := by
              have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt hp₁neg) p₂
              rw [OrderedField.zero_add] at h1
              exact OrderedField.lt_of_le_of_lt h1 hp₂lt
            exact OrderedField.not_le_of_lt hsum_neg hnn
          let b := p₁ / a₂
          have hbneg : b < 0 := by
            apply Q.lt_of_not_le; intro hle
            have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt ha₂pos)
            rw [OrderedField.zero_mul, OrderedField.mul_div_cancel (OrderedField.ne_of_gt ha₂pos)] at h1
            exact OrderedField.not_le_of_lt hp₁neg h1
          have hbc_lt : p₁ + p₂ < a₂ * (b + c) := by
            rw [OrderedField.left_distrib, OrderedField.div_mul_cancel (OrderedField.ne_of_gt ha₂pos)]
            apply OrderedField.lt_of_le_of_ne (OrderedField.add_le_add_left (OrderedField.le_of_lt hp₂lt) p₁)
            intro heq
            exact OrderedField.ne_of_lt hp₂lt (OrderedField.add_left_cancel heq)
          have hbc0 : (0 : Q) ≤ b + c := by
            apply Classical.byContradiction; intro hnot
            have hlt0 := Q.lt_of_not_le hnot
            have hmneg : a₂ * (b + c) ≤ 0 := by
              have h := OrderedField.mul_le_mul_of_nonneg_left (OrderedField.le_of_lt hlt0) ha₂0
              rw [OrderedField.mul_zero] at h; exact h
            exact OrderedField.not_le_of_lt (OrderedField.lt_of_le_of_lt hnn hbc_lt) hmneg
          exact Or.inr ⟨a₂, b + c, ha₂0, hbc0, ha₂, ⟨b, c, y.neg_mem b hbneg, hc, rfl⟩, hbc_lt⟩
      · rcases hp₂ with hp₂neg | ⟨a₂, c, ha₂0, hc0, ha₂, hc, hp₂lt⟩
        · -- Symmetric case: `p₁ < a₁ * b`, `p₂ < 0`
          have ha₁pos : (0 : Q) < a₁ := by
            apply Q.lt_of_not_le; intro hle
            have ha0 : a₁ = 0 := OrderedField.le_antisymm hle ha₁0
            rw [ha0, OrderedField.zero_mul] at hp₁lt
            have hsum_neg : p₁ + p₂ < 0 := by
              have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt hp₁lt) p₂
              rw [OrderedField.zero_add] at h1
              exact OrderedField.lt_of_le_of_lt h1 hp₂neg
            exact OrderedField.not_le_of_lt hsum_neg hnn
          let c := p₂ / a₁
          have hcneg : c < 0 := by
            apply Q.lt_of_not_le; intro hle
            have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt ha₁pos)
            rw [OrderedField.zero_mul, OrderedField.mul_div_cancel (OrderedField.ne_of_gt ha₁pos)] at h1
            exact OrderedField.not_le_of_lt hp₂neg h1
          have hbc_lt : p₁ + p₂ < a₁ * (b + c) := by
            rw [OrderedField.left_distrib, OrderedField.div_mul_cancel (OrderedField.ne_of_gt ha₁pos)]
            apply OrderedField.lt_of_le_of_ne (OrderedField.add_le_add_right (OrderedField.le_of_lt hp₁lt) p₂)
            intro heq
            exact OrderedField.ne_of_lt hp₁lt (OrderedField.add_right_cancel heq)
          have hbc0 : (0 : Q) ≤ b + c := by
            apply Classical.byContradiction; intro hnot
            have hlt0 := Q.lt_of_not_le hnot
            have hmneg : a₁ * (b + c) ≤ 0 := by
              have h := OrderedField.mul_le_mul_of_nonneg_left (OrderedField.le_of_lt hlt0) ha₁0
              rw [OrderedField.mul_zero] at h; exact h
            exact OrderedField.not_le_of_lt (OrderedField.lt_of_le_of_lt hnn hbc_lt) hmneg
          exact Or.inr ⟨a₁, b + c, ha₁0, hbc0, ha₁, ⟨b, c, hb, z.neg_mem c hcneg, rfl⟩, hbc_lt⟩
        · -- Both positive: take `a = max(a₁, a₂)`
          let a := maxVal a₁ a₂
          have ha_mem : x.cut a := by
            dsimp only [a, maxVal]; split; exact ha₂; exact ha₁
          have ha0 : (0 : Q) ≤ a := by
            dsimp only [a, maxVal]; split; exact ha₂0; exact ha₁0
          have ha1_le : a₁ ≤ a := by
            dsimp only [a, maxVal]; split; assumption; exact OrderedField.le_refl _
          have ha2_le : a₂ ≤ a := by
            dsimp only [a, maxVal]; split; exact OrderedField.le_refl _
            rename_i h; rcases OrderedField.le_total a₁ a₂ with h1 | h2
            · exact absurd h1 h
            · exact h2
          refine Or.inr ⟨a, b + c, ha0, OrderedField.add_nonneg hb0 hc0, ha_mem, ⟨b, c, hb, hc, rfl⟩, ?_⟩
          rw [OrderedField.left_distrib]
          have h1 : p₁ < a * b := OrderedField.lt_of_lt_of_le hp₁lt (OrderedField.mul_le_mul_of_nonneg_right ha1_le hb0)
          have h2 : p₂ < a * c := OrderedField.lt_of_lt_of_le hp₂lt (OrderedField.mul_le_mul_of_nonneg_right ha2_le hc0)
          have hle := OrderedField.add_le_add (OrderedField.le_of_lt h1) (OrderedField.le_of_lt h2)
          apply OrderedField.lt_of_le_of_ne hle
          intro heq
          have h3 : a * b ≤ p₁ := by
            have h4 := OrderedField.add_le_add_left (OrderedField.le_of_lt h2) (a * b)
            rw [← heq] at h4
            have h5 := OrderedField.add_le_add_right h4 (-p₂)
            rw [OrderedField.add_assoc p₁ p₂ (-p₂), OrderedField.add_right_neg, OrderedField.add_zero] at h5
            have h6 : a * b + p₂ + -p₂ = a * b := by
              rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
            rw [h6] at h5; exact h5
          exact OrderedField.not_le_of_lt h1 h3

theorem zero_mul (x : NNReal) : mul zero x = zero := ext fun q => by
  constructor
  · rintro (h | ⟨a, _, ha0, _, ha, _, _⟩)
    · exact h
    · exact absurd ha0 (OrderedField.not_le_of_lt ha)
  · intro h; exact Or.inl h

/-- Multiplicative inverse on positive `NNReal` (and `zero` at `zero`). -/
noncomputable def inv (x : NNReal) : NNReal :=
  open Classical in
  if hx : x.cut 0 then
    { cut := fun q => q < 0 ∨ ((0 : Q) ≤ q ∧ ∃ s : Q, (0 : Q) < s ∧ q * s < 1 ∧ ¬ x.cut s)
      neg_mem := fun _ h => Or.inl h
      upper_bound := by
        obtain ⟨r, hr0, hrmem⟩ := x.open_above hx
        refine ⟨(1 : Q) / r, ?_⟩
        rintro (hneg | ⟨_, s, _, hqs, hns⟩)
        · exact OrderedField.not_le_of_lt hneg (OrderedField.div_nonneg OrderedField.zero_le_one (OrderedField.le_of_lt hr0))
        · have hrs : r < s := lt_of_mem_not_mem hrmem hns
          have h1 : (1 : Q) < ((1 : Q) / r) * s := by
            have h := OrderedField.mul_le_mul_of_nonneg_left (OrderedField.le_of_lt hrs)
              (OrderedField.div_nonneg OrderedField.zero_le_one (OrderedField.le_of_lt hr0))
            rw [OrderedField.mul_comm ((1 : Q) / r) r, OrderedField.div_mul_cancel (OrderedField.ne_of_gt hr0)] at h
            apply OrderedField.lt_of_le_of_ne h
            intro heq
            have h2 := congrArg (fun t => r * t) heq
            dsimp at h2
            rw [OrderedField.mul_one, ← OrderedField.mul_assoc,
                OrderedField.div_mul_cancel (OrderedField.ne_of_gt hr0), OrderedField.one_mul] at h2
            exact OrderedField.ne_of_lt hrs h2
          exact OrderedField.not_le_of_lt hqs (OrderedField.le_of_lt h1)
      downward := fun {p q} hpq hq => by
        rcases hq with hneg | ⟨_, s, hs0, hqs, hns⟩
        · exact Or.inl (OrderedField.lt_of_le_of_lt hpq hneg)
        · rcases OrderedField.lt_or_ge p 0 with hpneg | hpnn
          · exact Or.inl hpneg
          · exact Or.inr ⟨hpnn, s, hs0,
              OrderedField.lt_of_le_of_lt (OrderedField.mul_le_mul_of_nonneg_right hpq (OrderedField.le_of_lt hs0)) hqs,
              hns⟩
      open_above := fun {q} hq => by
        rcases hq with hneg | ⟨hqnn, s, hs0, hqs, hns⟩
        · obtain ⟨m, hqm, hm0⟩ := Q.dense_mid hneg
          exact ⟨m, hqm, Or.inl hm0⟩
        · have hqlts : q < (1 : Q) / s := by
            apply Q.lt_of_not_le; intro hle
            have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt hs0)
            rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt hs0)] at h1
            exact OrderedField.not_le_of_lt hqs h1
          obtain ⟨m, hqm, hms⟩ := Q.dense_mid hqlts
          refine ⟨m, hqm, Or.inr ⟨OrderedField.le_trans hqnn (OrderedField.le_of_lt hqm), s, hs0, ?_, hns⟩⟩
          apply Q.lt_of_not_le; intro hle
          have h1 := OrderedField.div_le_div_of_nonneg_right hle (OrderedField.le_of_lt hs0)
          have hm : (m * s) / s = m := by
            show (m * s) * OrderedField.inv s = m
            rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt hs0), OrderedField.mul_one]
          rw [hm] at h1
          exact OrderedField.not_le_of_lt hms h1 }
  else zero

theorem mul_inv_cancel (x : NNReal) (hx : x ≠ zero) : mul x (inv x) = one := by
  have hx0 : x.cut 0 := by
    apply Classical.byContradiction; intro hnot
    apply hx; apply ext; intro q; constructor
    · intro hq; exact lt_of_mem_not_mem hq hnot
    · intro hq; exact x.neg_mem q hq
  apply ext; intro q; constructor
  · rintro (hneg | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact OrderedField.lt_trans hneg OrderedField.zero_lt_one
    · unfold inv at hb; rw [dif_pos hx0] at hb
      rcases hb with hbneg | ⟨_, s, _, hbs, hns⟩
      · exact absurd hb0 (OrderedField.not_le_of_lt hbneg)
      · have has : a < s := lt_of_mem_not_mem ha hns
        have h1 : a * b ≤ s * b := OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt has) hb0
        rw [OrderedField.mul_comm s b] at h1
        exact OrderedField.lt_trans (OrderedField.lt_of_lt_of_le hlt h1) hbs
  · intro hq1
    rcases OrderedField.lt_or_ge q 0 with hneg | hqnn
    · exact Or.inl hneg
    · -- `0 ≤ q < 1`: pick `q < q' < 1`, use `exists_pos_cut_gap` with small `δ`
      obtain ⟨q', hqq', hq'1⟩ := Q.dense_mid hq1
      have hq'pos : (0 : Q) < q' := OrderedField.lt_of_le_of_lt hqnn hqq'
      obtain ⟨r₀, hr₀pos, hr₀mem⟩ := x.open_above hx0
      have h1mq' : (0 : Q) < 1 - q' := Q.sub_pos_of_lt hq'1
      let δ := r₀ * (1 - q') / (2 : Q)
      have hδ_pos : (0 : Q) < δ :=
        OrderedField.div_pos (OrderedField.mul_pos hr₀pos h1mq') OrderedField.two_pos
      obtain ⟨a, ha0, hamem, hna⟩ := exists_pos_cut_gap x hx0 hδ_pos
      have ha_pos : (0 : Q) < a + δ := by
        have h1 := OrderedField.add_le_add_right ha0 δ
        rw [OrderedField.zero_add] at h1
        exact OrderedField.lt_of_lt_of_le hδ_pos h1
      -- Since `r₀ ∈ x.cut` and `a + δ ∉ x.cut`, `r₀ < a + δ`, so `δ < (1 - q') * (a + δ)`!
      have hr0_lt : r₀ < a + δ := lt_of_mem_not_mem hr₀mem hna
      have hδ_lt : δ < (1 - q') * (a + δ) := by
        have h1 : δ < r₀ * (1 - q') := by
          dsimp only [δ]
          have hpos := OrderedField.mul_pos hr₀pos h1mq'
          apply Q.lt_of_not_le; intro hle
          have hm := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt OrderedField.two_pos)
          rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt OrderedField.two_pos)] at hm
          have h2 : (r₀ * (1 - q')) * (2 : Q) = r₀ * (1 - q') + r₀ * (1 - q') := by
            rw [OrderedField.mul_comm]
            show ((1 : Q) + 1) * _ = _
            rw [OrderedField.right_distrib, OrderedField.one_mul]
          rw [h2] at hm
          have hsub := OrderedField.add_le_add_left hm (-(r₀ * (1 - q')))
          rw [OrderedField.add_left_neg, ← OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.zero_add] at hsub
          exact OrderedField.not_le_of_lt hpos hsub
        have h2 : r₀ * (1 - q') ≤ (a + δ) * (1 - q') :=
          OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt hr0_lt) (OrderedField.le_of_lt h1mq')
        rw [OrderedField.mul_comm (a + δ) (1 - q')] at h2
        exact OrderedField.lt_of_lt_of_le h1 h2
      -- Therefore `q' * (a + δ) < a`, so `q' / (a + δ)` is in `(inv x).cut` and `q < a * (q' / (a + δ))`?
      -- Wait: `q * (a + δ) < q' * (a + δ) < a`, so `b := q' / (a + δ)` satisfies `b * (a + δ) = q' < 1`!
      -- And `a * b = a * q' / (a + δ)` — wait, we want `q < a * b`!
      -- Use `q'' = (q + q') / 2`? Even simpler: `q < q' * q'` if we pick `q'` with `q < q' * q'`, OR
      -- pick `b := q' / (a + δ)` and notice `a * (1 / (a + δ)) > q'`, so `a * (q' / (a + δ)) > q' * q'`!
      -- Even simpler: pick `b := (q + (1 : Q)) / ((2 : Q) * (a + δ))`? Let's just use `b := (q' + 1) / ((2 : Q) * (a + δ))`!
      -- Wait: if `q' < (a / (a + δ))`, then `a * ((q' + 1) / (2 * (a + δ))) > q' * ((q' + 1) / 2) > q' * q'`!
      -- And if we instead chose `q'` with `q < q'`, then `q < a / (a + δ)` ALREADY holds because `q < q' < a / (a + δ)`!
      -- So pick `b := (q / a + 1 / (a + δ)) / 2`! Wait: `q / a < 1 / (a + δ) ↔ q * (a + δ) < a`!
      have hqa_lt : q * (a + δ) < a := by
        have h1 : q' * (a + δ) < a := by
          have hsub := OrderedField.sub_le_sub_left (OrderedField.le_of_lt hδ_lt) (a + δ)
          have hl : (a + δ) - (1 - q') * (a + δ) = q' * (a + δ) := by
            rw [OrderedField.sub_mul, OrderedField.one_mul]
            show (a + δ) + -((a + δ) + -(q' * (a + δ))) = q' * (a + δ)
            rw [OrderedField.neg_add, OrderedField.neg_neg, ← OrderedField.add_assoc,
                OrderedField.add_right_neg, OrderedField.zero_add]
          have hr : (a + δ) - δ = a := by
            show a + δ + -δ = a
            rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
          rw [hl, hr] at hsub
          apply OrderedField.lt_of_le_of_ne hsub
          intro heq
          have h2 : δ = (1 - q') * (a + δ) := by
            rw [OrderedField.sub_mul, OrderedField.one_mul, heq]
            show δ = a + δ + -a
            rw [OrderedField.add_comm a δ, OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
          exact OrderedField.ne_of_lt hδ_lt h2
        have h2 : q * (a + δ) ≤ q' * (a + δ) :=
          OrderedField.mul_le_mul_of_nonneg_right (OrderedField.le_of_lt hqq') (OrderedField.le_of_lt ha_pos)
        exact OrderedField.lt_of_le_of_lt h2 h1
      have ha_strict_pos : (0 : Q) < a :=
        OrderedField.lt_of_le_of_lt (OrderedField.mul_nonneg hqnn (OrderedField.le_of_lt ha_pos)) hqa_lt
      have hq_div_lt : q / a < (1 : Q) / (a + δ) := by
        apply Q.lt_of_not_le; intro hle
        have h1 := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt ha_strict_pos)
        rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt ha_strict_pos)] at h1
        have h2 := OrderedField.mul_le_mul_of_nonneg_right h1 (OrderedField.le_of_lt ha_pos)
        have hl : ((1 : Q) / (a + δ)) * a * (a + δ) = a := by
          rw [OrderedField.mul_assoc, OrderedField.mul_comm a (a + δ), ← OrderedField.mul_assoc,
              OrderedField.mul_div_cancel (OrderedField.ne_of_gt ha_pos), OrderedField.one_mul]
        rw [hl] at h2
        exact OrderedField.not_le_of_lt hqa_lt h2
      obtain ⟨b, hqb, hb_lt⟩ := Q.dense_mid hq_div_lt
      have hb0 : (0 : Q) ≤ b :=
        OrderedField.le_trans (OrderedField.div_nonneg hqnn (OrderedField.le_of_lt ha_strict_pos)) (OrderedField.le_of_lt hqb)
      refine Or.inr ⟨a, b, ha0, hb0, hamem, ?_, ?_⟩
      · unfold inv; rw [dif_pos hx0]
        refine Or.inr ⟨hb0, a + δ, ha_pos, ?_, hna⟩
        apply Q.lt_of_not_le; intro hle
        have h1 := OrderedField.div_le_div_of_nonneg_right hle (OrderedField.le_of_lt ha_pos)
        have hm : (b * (a + δ)) / (a + δ) = b := by
          show (b * (a + δ)) * OrderedField.inv (a + δ) = b
          rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt ha_pos), OrderedField.mul_one]
        rw [hm] at h1
        exact OrderedField.not_le_of_lt hb_lt h1
      · apply Q.lt_of_not_le; intro hle
        have h1 := OrderedField.div_le_div_of_nonneg_right hle (OrderedField.le_of_lt ha_strict_pos)
        have hm : (a * b) / a = b := by
          rw [OrderedField.mul_comm a b]
          show (b * a) * OrderedField.inv a = b
          rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel _ (OrderedField.ne_of_gt ha_strict_pos), OrderedField.mul_one]
        rw [hm] at h1
        exact OrderedField.not_le_of_lt hqb h1

/-- Square root of a non-negative Dedekind cut: `cut q ↔ q < 0 ∨ (0 ≤ q ∧ x.cut (q * q))`. -/
def sqrt (x : NNReal) : NNReal where
  cut q := q < 0 ∨ ((0 : Q) ≤ q ∧ x.cut (q * q))
  neg_mem _ h := Or.inl h
  upper_bound := by
    obtain ⟨u, hu⟩ := x.upper_bound
    have hu0 : (0 : Q) ≤ u := by
      apply Classical.byContradiction; intro h
      exact hu (x.neg_mem u (Q.lt_of_not_le h))
    refine ⟨u + 1, ?_⟩
    rintro (hneg | ⟨_, hmem⟩)
    · exact OrderedField.not_le_of_lt hneg (OrderedField.add_nonneg hu0 OrderedField.zero_le_one)
    · have hle : u ≤ (u + 1) * (u + 1) := by
        have h1 : u ≤ u + 1 := by
          have h := OrderedField.add_le_add_left (OrderedField.zero_le_one (R := Q)) u
          rw [OrderedField.add_zero] at h; exact h
        have h2 : (1 : Q) ≤ u + 1 := by
          have h := OrderedField.add_le_add_right hu0 (1 : Q)
          rw [OrderedField.zero_add] at h; exact h
        have h3 := OrderedField.mul_le_mul h1 h2 OrderedField.zero_le_one (OrderedField.add_nonneg hu0 OrderedField.zero_le_one)
        rw [OrderedField.mul_one] at h3; exact h3
      exact hu (x.downward hle hmem)
  downward {p q} hpq := by
    rintro (hneg | ⟨_, hq⟩)
    · exact Or.inl (OrderedField.lt_of_le_of_lt hpq hneg)
    · rcases OrderedField.lt_or_ge p 0 with hpneg | hpnn
      · exact Or.inl hpneg
      · exact Or.inr ⟨hpnn, x.downward (OrderedField.mul_le_mul hpq hpq hpnn (OrderedField.le_trans hpnn hpq)) hq⟩
  open_above {q} := by
    rintro (hneg | ⟨hqnn, hq⟩)
    · obtain ⟨m, hqm, hm0⟩ := Q.dense_mid hneg
      exact ⟨m, hqm, Or.inl hm0⟩
    · obtain ⟨r, hqr, hrmem⟩ := x.open_above hq
      -- Choose `ε > 0` small enough that `(q + ε)² ≤ r`: `ε := min(1, (r - q²) / (2*q + 2))`
      have hdiff : (0 : Q) < r - q * q := Q.sub_pos_of_lt hqr
      have hden : (0 : Q) < (2 : Q) * q + (2 : Q) := by
        have h1 := OrderedField.add_le_add_right (OrderedField.mul_nonneg (OrderedField.ofNat_nonneg 2) hqnn) (2 : Q)
        rw [OrderedField.zero_add] at h1
        exact OrderedField.lt_of_lt_of_le OrderedField.two_pos h1
      let ε1 := (r - q * q) / ((2 : Q) * q + (2 : Q))
      have hε1_pos : (0 : Q) < ε1 := OrderedField.div_pos hdiff hden
      let ε := open Classical in if ε1 ≤ 1 then ε1 else 1
      have hε_pos : (0 : Q) < ε := by
        dsimp only [ε]; split; exact hε1_pos; exact OrderedField.zero_lt_one
      have hε_le1 : ε ≤ 1 := by
        dsimp only [ε]; split; assumption; exact OrderedField.le_refl 1
      have hε_le_ε1 : ε ≤ ε1 := by
        dsimp only [ε]; split; exact OrderedField.le_refl _
        rename_i h; exact OrderedField.le_of_lt (Q.lt_of_not_le h)
      refine ⟨q + ε, ?_, Or.inr ⟨OrderedField.add_nonneg hqnn (OrderedField.le_of_lt hε_pos), x.downward ?_ hrmem⟩⟩
      · have h1 := OrderedField.add_le_add_left (OrderedField.le_of_lt hε_pos) q
        rw [OrderedField.add_zero] at h1
        apply OrderedField.lt_of_le_of_ne h1
        intro heq
        have h0 : (0 : Q) = ε := OrderedField.add_left_cancel (by rw [OrderedField.add_zero]; exact heq)
        exact OrderedField.ne_of_lt hε_pos h0
      · -- `(q + ε)² = q² + ε * (2 q + ε) ≤ q² + ε * (2 q + 2) ≤ q² + (r - q²) = r`
        have hexp : (q + ε) * (q + ε) = q * q + ε * ((2 : Q) * q + ε) := by
          rw [OrderedField.left_distrib, OrderedField.right_distrib, OrderedField.right_distrib,
              OrderedField.left_distrib, OrderedField.mul_comm q ε]
          have h2q : ε * ((2 : Q) * q) = ε * q + ε * q := by
            rw [← OrderedField.mul_assoc, OrderedField.mul_comm ε (2 : Q), OrderedField.mul_assoc]
            show ((1 : Q) + 1) * (ε * q) = ε * q + ε * q
            rw [OrderedField.right_distrib, OrderedField.one_mul]
          rw [h2q]
          calc (q * q + ε * q) + (ε * q + ε * ε)
              = q * q + (ε * q + (ε * q + ε * ε)) := OrderedField.add_assoc _ _ _
            _ = q * q + ((ε * q + ε * q) + ε * ε) := by rw [← OrderedField.add_assoc (ε * q)]
        rw [hexp]
        have hstep1 : ε * ((2 : Q) * q + ε) ≤ ε * ((2 : Q) * q + (2 : Q)) :=
          OrderedField.mul_le_mul_of_nonneg_left
            (OrderedField.add_le_add_left (OrderedField.le_trans hε_le1 (OrderedField.ofNat_le_ofNat (by decide))) _)
            (OrderedField.le_of_lt hε_pos)
        have hstep2 : ε * ((2 : Q) * q + (2 : Q)) ≤ r - q * q := by
          have h := OrderedField.mul_le_mul_of_nonneg_right hε_le_ε1 (OrderedField.le_of_lt hden)
          rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt hden)] at h
          exact h
        have hstep3 := OrderedField.add_le_add_left (OrderedField.le_trans hstep1 hstep2) (q * q)
        have hr_eq : q * q + (r - q * q) = r := by
          show q * q + (r + -(q * q)) = r
          rw [OrderedField.add_comm r (-(q * q)), ← OrderedField.add_assoc,
              OrderedField.add_right_neg, OrderedField.zero_add]
        rw [hr_eq] at hstep3
        exact hstep3

theorem sq_sqrt (x : NNReal) : mul (sqrt x) (sqrt x) = x := ext fun q => by
  constructor
  · rintro (hneg | ⟨a, b, ha0, hb0, ha, hb, hlt⟩)
    · exact x.neg_mem q hneg
    · rcases ha with haneg | ⟨_, ha2⟩
      · exact absurd ha0 (OrderedField.not_le_of_lt haneg)
      · rcases hb with hbneg | ⟨_, hb2⟩
        · exact absurd hb0 (OrderedField.not_le_of_lt hbneg)
        · let m := maxVal a b
          have hm_mem : x.cut (m * m) := by
            dsimp only [m, maxVal]; split; exact hb2; exact ha2
          have hm_ge_a : a ≤ m := by
            dsimp only [m, maxVal]; split; assumption; exact OrderedField.le_refl _
          have hm_ge_b : b ≤ m := by
            dsimp only [m, maxVal]; split; exact OrderedField.le_refl _
            rename_i h; exact OrderedField.le_of_lt (Q.lt_of_not_le h)
          have hab_le : a * b ≤ m * m :=
            OrderedField.mul_le_mul hm_ge_a hm_ge_b hb0 (OrderedField.le_trans ha0 hm_ge_a)
          exact x.downward (OrderedField.le_trans (OrderedField.le_of_lt hlt) hab_le) hm_mem
  · intro hq
    rcases OrderedField.lt_or_ge q 0 with hneg | hqnn
    · exact Or.inl hneg
    · -- `0 ≤ q` and `x.cut q`: pick `q < r` with `x.cut r`, find `a` near `sqrt x` via `exists_pos_cut_gap`
      obtain ⟨r, hqr, hrmem⟩ := x.open_above hq
      have hdiff : (0 : Q) < r - q := Q.sub_pos_of_lt hqr
      have hsqrt_pos : (sqrt x).cut 0 := Or.inr ⟨OrderedField.le_refl 0, by
        rw [OrderedField.mul_zero]; exact x.downward hqnn hq⟩
      obtain ⟨u, hu⟩ := (sqrt x).upper_bound
      have hu0 : (0 : Q) ≤ u := by
        apply Classical.byContradiction; intro h
        exact hu ((sqrt x).neg_mem u (Q.lt_of_not_le h))
      let δ := (r - q) / ((2 : Q) * u + (2 : Q))
      have hden : (0 : Q) < (2 : Q) * u + (2 : Q) := by
        have h1 := OrderedField.add_le_add_right (OrderedField.mul_nonneg (OrderedField.ofNat_nonneg 2) hu0) (2 : Q)
        rw [OrderedField.zero_add] at h1
        exact OrderedField.lt_of_lt_of_le OrderedField.two_pos h1
      have hδ_pos : (0 : Q) < δ := OrderedField.div_pos hdiff hden
      let δ' := open Classical in if δ ≤ 1 then δ else 1
      have hδ'_pos : (0 : Q) < δ' := by dsimp only [δ']; split; exact hδ_pos; exact OrderedField.zero_lt_one
      have hδ'_le1 : δ' ≤ 1 := by dsimp only [δ']; split; assumption; exact OrderedField.le_refl 1
      have hδ'_le : δ' ≤ δ := by
        dsimp only [δ']; split; exact OrderedField.le_refl _
        rename_i h; exact OrderedField.le_of_lt (Q.lt_of_not_le h)
      obtain ⟨a, ha0, hamem, hna⟩ := exists_pos_cut_gap (sqrt x) hsqrt_pos hδ'_pos
      have hau : a ≤ u := OrderedField.le_of_lt (lt_of_mem_not_mem hamem hu)
      -- Since `a + δ' ∉ (sqrt x).cut`, `¬ x.cut ((a + δ')²)`, so `r < (a + δ')²`
      have hnot_sq : ¬ x.cut ((a + δ') * (a + δ')) := by
        intro hmem
        exact hna (Or.inr ⟨OrderedField.add_nonneg ha0 (OrderedField.le_of_lt hδ'_pos), hmem⟩)
      have hr_lt : r < (a + δ') * (a + δ') := lt_of_mem_not_mem hrmem hnot_sq
      -- And `(a + δ')² - a² = δ' * (2 a + δ') ≤ δ' * (2 u + 2) ≤ r - q`, so `q < a * a`!
      have hexp : (a + δ') * (a + δ') = a * a + δ' * ((2 : Q) * a + δ') := by
        rw [OrderedField.left_distrib, OrderedField.right_distrib, OrderedField.right_distrib,
            OrderedField.left_distrib, OrderedField.mul_comm a δ']
        have h2a : δ' * ((2 : Q) * a) = δ' * a + δ' * a := by
          rw [← OrderedField.mul_assoc, OrderedField.mul_comm δ' (2 : Q), OrderedField.mul_assoc]
          show ((1 : Q) + 1) * (δ' * a) = δ' * a + δ' * a
          rw [OrderedField.right_distrib, OrderedField.one_mul]
        rw [h2a]
        calc (a * a + δ' * a) + (δ' * a + δ' * δ')
            = a * a + (δ' * a + (δ' * a + δ' * δ')) := OrderedField.add_assoc _ _ _
          _ = a * a + ((δ' * a + δ' * a) + δ' * δ') := by rw [← OrderedField.add_assoc (δ' * a)]
      have hbound : δ' * ((2 : Q) * a + δ') ≤ r - q := by
        have h1 : (2 : Q) * a + δ' ≤ (2 : Q) * u + (2 : Q) :=
          OrderedField.add_le_add (OrderedField.mul_le_mul_of_nonneg_left hau (OrderedField.ofNat_nonneg 2))
            (OrderedField.le_trans hδ'_le1 (OrderedField.ofNat_le_ofNat (by decide)))
        have h2 := OrderedField.mul_le_mul_of_nonneg_left h1 (OrderedField.le_of_lt hδ'_pos)
        have h3 := OrderedField.mul_le_mul_of_nonneg_right hδ'_le (OrderedField.le_of_lt hden)
        rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt hden)] at h3
        exact OrderedField.le_trans h2 h3
      have hq_lt_aa : q < a * a := by
        rw [hexp] at hr_lt
        have h1 : r < a * a + (r - q) := OrderedField.lt_of_lt_of_le hr_lt (OrderedField.add_le_add_left hbound (a * a))
        apply Q.lt_of_not_le; intro hle
        have h2 := OrderedField.add_le_add_right hle (r - q)
        have h3 : q + (r - q) = r := by
          show q + (r + -q) = r
          rw [OrderedField.add_comm r (-q), ← OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.zero_add]
        rw [h3] at h2
        exact OrderedField.not_le_of_lt h1 h2
      exact Or.inr ⟨a, a, ha0, ha0, hamem, hamem, hq_lt_aa⟩

/-- Subtraction on `NNReal` for `y ≤ x`: `∃ z, y + z = x`. -/
theorem exists_add_of_le {x y : NNReal} (h : le y x) : ∃ z : NNReal, add y z = x := by
  let z : NNReal :=
    { cut := fun q => q < 0 ∨ ∃ r : Q, q < r ∧ ∀ a : Q, y.cut a → x.cut (a + r)
      neg_mem := fun _ hq => Or.inl hq
      upper_bound := by
        obtain ⟨u, hu⟩ := x.upper_bound
        refine ⟨u + 1, ?_⟩
        rintro (hneg | ⟨r, hr, hall⟩)
        · have hu0 : (0 : Q) ≤ u := by
            apply Classical.byContradiction; intro hnot
            exact hu (x.neg_mem u (Q.lt_of_not_le hnot))
          exact OrderedField.not_le_of_lt hneg (OrderedField.add_nonneg hu0 OrderedField.zero_le_one)
        · have hm1 : (-1 : Q) < 0 := Q.lt_of_not_le (fun hle => OrderedField.not_le_of_lt OrderedField.zero_lt_one (by
            have := OrderedField.neg_le_neg hle; rw [OrderedField.neg_neg, OrderedField.neg_zero] at this; exact this))
          have hmem := hall (-1) (y.neg_mem (-1) hm1)
          have hle : u ≤ (-1 : Q) + r := by
            have h1 := OrderedField.add_le_add_left (OrderedField.le_of_lt hr) (-1 : Q)
            have hl : (-1 : Q) + (u + 1) = u := by
              rw [OrderedField.add_comm u 1, ← OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.zero_add]
            rw [hl] at h1; exact h1
          exact hu (x.downward hle hmem)
      downward := fun {p q} hpq hq => by
        rcases hq with hneg | ⟨r, hr, hall⟩
        · exact Or.inl (OrderedField.lt_of_le_of_lt hpq hneg)
        · exact Or.inr ⟨r, OrderedField.lt_of_le_of_lt hpq hr, hall⟩
      open_above := fun {q} hq => by
        rcases hq with hneg | ⟨r, hr, hall⟩
        · obtain ⟨m, hqm, hm0⟩ := Q.dense_mid hneg
          exact ⟨m, hqm, Or.inl hm0⟩
        · obtain ⟨m, hqm, hmr⟩ := Q.dense_mid hr
          exact ⟨m, hqm, Or.inr ⟨r, hmr, hall⟩⟩ }
  refine ⟨z, ext fun q => ?_⟩
  constructor
  · rintro ⟨a, b, ha, hb, rfl⟩
    rcases hb with hbneg | ⟨r, hbr, hall⟩
    · have hle : a + b ≤ a := by
        have h1 := OrderedField.add_le_add_left (OrderedField.le_of_lt hbneg) a
        rw [OrderedField.add_zero] at h1; exact h1
      exact h _ (y.downward hle ha)
    · exact x.downward (OrderedField.add_le_add_left (OrderedField.le_of_lt hbr) a) (hall a ha)
  · intro hq
    obtain ⟨q', hqq', hq'mem⟩ := x.open_above hq
    let δ := (q' - q) / (2 : Q)
    have hδ_pos : (0 : Q) < δ :=
      OrderedField.div_pos (Q.sub_pos_of_lt hqq') OrderedField.two_pos
    obtain ⟨a, hamem, hna⟩ := exists_cut_gap y hδ_pos
    refine ⟨a, q - a, hamem, Or.inr ⟨q' - (a + δ), ?_, ?_⟩, ?_⟩
    · -- Show `q - a < q' - (a + δ)` (since `δ < q' - q`)
      have hδ_lt : δ < q' - q := by
        dsimp only [δ]
        have hdiff : (0 : Q) < q' - q := Q.sub_pos_of_lt hqq'
        apply Q.lt_of_not_le; intro hle
        have hm := OrderedField.mul_le_mul_of_nonneg_right hle (OrderedField.le_of_lt OrderedField.two_pos)
        rw [OrderedField.mul_div_cancel (OrderedField.ne_of_gt OrderedField.two_pos)] at hm
        have h2 : (q' - q) * (2 : Q) = (q' - q) + (q' - q) := by
          rw [OrderedField.mul_comm]; show ((1 : Q) + 1) * _ = _; rw [OrderedField.right_distrib, OrderedField.one_mul]
        rw [h2] at hm
        have hsub := OrderedField.add_le_add_left hm (-(q' - q))
        rw [OrderedField.add_left_neg, ← OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.zero_add] at hsub
        exact OrderedField.not_le_of_lt hdiff hsub
      apply Q.lt_of_not_le; intro hle
      have h1 := OrderedField.add_le_add_right hle (a + δ)
      have hl : (q' - (a + δ)) + (a + δ) = q' := by
        show q' + -(a + δ) + (a + δ) = q'
        rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
      have hr : (q - a) + (a + δ) = q + δ := by
        show (q + -a) + (a + δ) = q + δ
        rw [OrderedField.add_assoc q (-a), ← OrderedField.add_assoc (-a) a,
            OrderedField.add_left_neg, OrderedField.zero_add]
      rw [hl, hr] at h1
      have h2 := OrderedField.add_le_add_right h1 (-q)
      have hr2 : (q + δ) + -q = δ := by
        rw [OrderedField.add_comm q δ, OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
      rw [hr2] at h2
      exact OrderedField.not_le_of_lt hδ_lt h2
    · intro a' ha'
      have ha'lt : a' < a + δ := lt_of_mem_not_mem ha' hna
      have hle : a' + (q' - (a + δ)) ≤ q' := by
        have h1 := OrderedField.add_le_add_right (OrderedField.le_of_lt ha'lt) (q' - (a + δ))
        have hr : (a + δ) + (q' - (a + δ)) = q' := by
          show (a + δ) + (q' + -(a + δ)) = q'
          rw [OrderedField.add_comm q' (-(a + δ)), ← OrderedField.add_assoc,
              OrderedField.add_right_neg, OrderedField.zero_add]
        rw [hr] at h1; exact h1
      exact x.downward hle hq'mem
    · show q = a + (q + -a)
      rw [OrderedField.add_comm q (-a), ← OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.zero_add]

theorem zero_ne_one : zero ≠ one := by
  intro h
  have h1 : zero.cut 0 ↔ one.cut 0 := by rw [h]
  have h0 : zero.cut 0 := h1.mpr OrderedField.zero_lt_one
  exact OrderedField.not_le_of_lt h0 (OrderedField.le_refl 0)

theorem add_zero (x : NNReal) : add x zero = x := by rw [add_comm, zero_add]
theorem mul_one (x : NNReal) : mul x one = x := by rw [mul_comm, one_mul]
theorem mul_zero (x : NNReal) : mul x zero = zero := by rw [mul_comm, zero_mul]
theorem right_distrib (x y z : NNReal) : mul (add x y) z = add (mul x z) (mul y z) := by
  rw [mul_comm, left_distrib, mul_comm z x, mul_comm z y]

theorem add_right_cancel {x y z : NNReal} (h : add x z = add y z) : x = y := by
  rw [add_comm x z, add_comm y z] at h
  apply le_antisymm
  · exact add_le_cancel_left (by rw [h]; exact le_refl _)
  · exact add_le_cancel_left (by rw [h]; exact le_refl _)

instance : Std.Associative add := ⟨add_assoc⟩
instance : Std.Commutative add := ⟨add_comm⟩

end NNReal

/-! ### Grothendieck Group Construction of `CSGM.Real` -/

/-- Equivalence on `NNReal × NNReal`: `(a, b) ≈ (c, d) ↔ a + d = c + b`. -/
def Real.equiv (p q : NNReal × NNReal) : Prop :=
  NNReal.add p.1 q.2 = NNReal.add q.1 p.2

theorem Real.equiv_refl (p : NNReal × NNReal) : Real.equiv p p := rfl
theorem Real.equiv_symm {p q : NNReal × NNReal} (h : Real.equiv p q) : Real.equiv q p := h.symm
theorem Real.equiv_trans {p q r : NNReal × NNReal} (h1 : Real.equiv p q) (h2 : Real.equiv q r) :
    Real.equiv p r := by
  unfold Real.equiv at *
  apply NNReal.add_right_cancel (z := q.2)
  calc NNReal.add (NNReal.add p.1 r.2) q.2
      = NNReal.add (NNReal.add p.1 q.2) r.2 := by
          rw [NNReal.add_assoc, NNReal.add_comm r.2 q.2, ← NNReal.add_assoc]
    _ = NNReal.add (NNReal.add q.1 p.2) r.2 := by rw [h1]
    _ = NNReal.add (NNReal.add q.1 r.2) p.2 := by
          rw [NNReal.add_assoc, NNReal.add_comm p.2 r.2, ← NNReal.add_assoc]
    _ = NNReal.add (NNReal.add r.1 q.2) p.2 := by rw [h2]
    _ = NNReal.add (NNReal.add r.1 p.2) q.2 := by
          rw [NNReal.add_assoc, NNReal.add_comm q.2 p.2, ← NNReal.add_assoc]

instance Real.setoid : Setoid (NNReal × NNReal) where
  r := Real.equiv
  iseqv := ⟨Real.equiv_refl, Real.equiv_symm, Real.equiv_trans⟩

/-- Concrete Dedekind real numbers `ℝ` (zero external dependencies, zero custom axioms). -/
def Real : Type := Quotient Real.setoid

namespace Real

def mk (a b : NNReal) : Real := Quotient.mk Real.setoid (a, b)
def zero : Real := mk NNReal.zero NNReal.zero
def one : Real := mk NNReal.one NNReal.zero

def addPair (p q : NNReal × NNReal) : NNReal × NNReal := (NNReal.add p.1 q.1, NNReal.add p.2 q.2)
def negPair (p : NNReal × NNReal) : NNReal × NNReal := (p.2, p.1)
def mulPair (p q : NNReal × NNReal) : NNReal × NNReal :=
  (NNReal.add (NNReal.mul p.1 q.1) (NNReal.mul p.2 q.2),
   NNReal.add (NNReal.mul p.1 q.2) (NNReal.mul p.2 q.1))
def lePair (p q : NNReal × NNReal) : Prop := NNReal.le (NNReal.add p.1 q.2) (NNReal.add q.1 p.2)

theorem add_wd (p₁ q₁ p₂ q₂ : NNReal × NNReal) (hp : Real.equiv p₁ p₂) (hq : Real.equiv q₁ q₂) :
    Real.equiv (addPair p₁ q₁) (addPair p₂ q₂) := by
  unfold Real.equiv addPair at *; dsimp only
  calc NNReal.add (NNReal.add p₁.1 q₁.1) (NNReal.add p₂.2 q₂.2)
      = NNReal.add (NNReal.add p₁.1 p₂.2) (NNReal.add q₁.1 q₂.2) := by
          rw [NNReal.add_assoc, ← NNReal.add_assoc q₁.1 p₂.2, NNReal.add_comm q₁.1 p₂.2,
              NNReal.add_assoc p₂.2, ← NNReal.add_assoc]
    _ = NNReal.add (NNReal.add p₂.1 p₁.2) (NNReal.add q₂.1 q₁.2) := by rw [hp, hq]
    _ = NNReal.add (NNReal.add p₂.1 q₂.1) (NNReal.add p₁.2 q₁.2) := by
          rw [NNReal.add_assoc, ← NNReal.add_assoc p₁.2 q₂.1, NNReal.add_comm p₁.2 q₂.1,
              NNReal.add_assoc q₂.1, ← NNReal.add_assoc]

theorem neg_wd (p₁ p₂ : NNReal × NNReal) (hp : Real.equiv p₁ p₂) :
    Real.equiv (negPair p₁) (negPair p₂) := by
  unfold Real.equiv negPair at *; dsimp only
  rw [NNReal.add_comm p₁.2 p₂.1, NNReal.add_comm p₂.2 p₁.1]
  exact hp.symm

theorem mul_wd (p₁ q₁ p₂ q₂ : NNReal × NNReal) (hp : Real.equiv p₁ p₂) (hq : Real.equiv q₁ q₂) :
    Real.equiv (mulPair p₁ q₁) (mulPair p₂ q₂) := by
  have hleft : ∀ a b c : NNReal × NNReal, Real.equiv a b → Real.equiv (mulPair a c) (mulPair b c) := by
    intro a b c hab
    unfold Real.equiv mulPair at *; dsimp only
    have h1 : NNReal.add (NNReal.add (NNReal.mul a.1 c.1) (NNReal.mul a.2 c.2))
                         (NNReal.add (NNReal.mul b.1 c.2) (NNReal.mul b.2 c.1))
        = NNReal.add (NNReal.mul (NNReal.add a.1 b.2) c.1) (NNReal.mul (NNReal.add a.2 b.1) c.2) := by
      rw [NNReal.right_distrib, NNReal.right_distrib]; ac_rfl
    have h2 : NNReal.add (NNReal.add (NNReal.mul b.1 c.1) (NNReal.mul b.2 c.2))
                         (NNReal.add (NNReal.mul a.1 c.2) (NNReal.mul a.2 c.1))
        = NNReal.add (NNReal.mul (NNReal.add b.1 a.2) c.1) (NNReal.mul (NNReal.add b.2 a.1) c.2) := by
      rw [NNReal.right_distrib, NNReal.right_distrib]; ac_rfl
    rw [h1, h2, hab, NNReal.add_comm a.2 b.1, NNReal.add_comm b.2 a.1, hab]
  have hcomm : ∀ a b : NNReal × NNReal, mulPair a b = mulPair b a := by
    intro a b; unfold mulPair
    congr 1
    · rw [NNReal.mul_comm a.1 b.1, NNReal.mul_comm a.2 b.2]
    · rw [NNReal.mul_comm a.1 b.2, NNReal.mul_comm a.2 b.1, NNReal.add_comm]
  apply Real.equiv_trans (hleft p₁ p₂ q₁ hp)
  rw [hcomm p₂ q₁, hcomm p₂ q₂]
  exact hleft q₁ q₂ p₂ hq

theorem le_wd (p₁ q₁ p₂ q₂ : NNReal × NNReal) (hp : Real.equiv p₁ p₂) (hq : Real.equiv q₁ q₂) :
    lePair p₁ q₁ = lePair p₂ q₂ := by
  apply propext
  unfold lePair Real.equiv at *
  constructor
  · intro h
    apply NNReal.add_le_cancel_left (z := NNReal.add p₁.2 q₁.2)
    have hl : NNReal.add (NNReal.add p₁.2 q₁.2) (NNReal.add p₂.1 q₂.2)
        = NNReal.add (NNReal.add p₁.1 q₁.2) (NNReal.add p₂.2 q₂.2) := by
      calc NNReal.add (NNReal.add p₁.2 q₁.2) (NNReal.add p₂.1 q₂.2)
          = NNReal.add (NNReal.add p₂.1 p₁.2) (NNReal.add q₁.2 q₂.2) := by
              rw [NNReal.add_comm p₁.2 q₁.2, NNReal.add_assoc, ← NNReal.add_assoc p₁.2 p₂.1,
                  NNReal.add_comm p₁.2 p₂.1, NNReal.add_comm q₁.2, NNReal.add_assoc (NNReal.add p₂.1 p₁.2)]
              -- swap `q₁.2` and `q₂.2`?
              rw [NNReal.add_comm q₂.2 q₁.2]
        _ = NNReal.add (NNReal.add p₁.1 p₂.2) (NNReal.add q₁.2 q₂.2) := by rw [← hp]
        _ = NNReal.add (NNReal.add p₁.1 q₁.2) (NNReal.add p₂.2 q₂.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc p₂.2 q₁.2, NNReal.add_comm p₂.2 q₁.2,
                  NNReal.add_assoc q₁.2, ← NNReal.add_assoc]
    have hr : NNReal.add (NNReal.add p₁.2 q₁.2) (NNReal.add q₂.1 p₂.2)
        = NNReal.add (NNReal.add q₁.1 p₁.2) (NNReal.add p₂.2 q₂.2) := by
      calc NNReal.add (NNReal.add p₁.2 q₁.2) (NNReal.add q₂.1 p₂.2)
          = NNReal.add (NNReal.add q₂.1 q₁.2) (NNReal.add p₁.2 p₂.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc q₁.2 q₂.1, NNReal.add_comm q₁.2 q₂.1,
                  NNReal.add_comm p₁.2, NNReal.add_assoc (NNReal.add q₂.1 q₁.2), NNReal.add_comm p₂.2 p₁.2]
        _ = NNReal.add (NNReal.add q₁.1 q₂.2) (NNReal.add p₁.2 p₂.2) := by rw [← hq]
        _ = NNReal.add (NNReal.add q₁.1 p₁.2) (NNReal.add p₂.2 q₂.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc q₂.2 p₁.2, NNReal.add_comm q₂.2 p₁.2,
                  NNReal.add_assoc p₁.2, ← NNReal.add_assoc, NNReal.add_comm q₂.2 p₂.2]
    rw [hl, hr, NNReal.add_comm (NNReal.add p₁.1 q₁.2), NNReal.add_comm (NNReal.add q₁.1 p₁.2)]
    exact NNReal.add_le_add_left h _
  · intro h
    apply NNReal.add_le_cancel_left (z := NNReal.add p₂.2 q₂.2)
    have hl : NNReal.add (NNReal.add p₂.2 q₂.2) (NNReal.add p₁.1 q₁.2)
        = NNReal.add (NNReal.add p₂.1 q₂.2) (NNReal.add p₁.2 q₁.2) := by
      calc NNReal.add (NNReal.add p₂.2 q₂.2) (NNReal.add p₁.1 q₁.2)
          = NNReal.add (NNReal.add p₁.1 p₂.2) (NNReal.add q₂.2 q₁.2) := by
              rw [NNReal.add_comm p₂.2 q₂.2, NNReal.add_assoc, ← NNReal.add_assoc p₂.2 p₁.1,
                  NNReal.add_comm p₂.2 p₁.1, NNReal.add_comm q₂.2, NNReal.add_assoc (NNReal.add p₁.1 p₂.2),
                  NNReal.add_comm q₁.2 q₂.2]
        _ = NNReal.add (NNReal.add p₂.1 p₁.2) (NNReal.add q₂.2 q₁.2) := by rw [hp]
        _ = NNReal.add (NNReal.add p₂.1 q₂.2) (NNReal.add p₁.2 q₁.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc p₁.2 q₂.2, NNReal.add_comm p₁.2 q₂.2,
                  NNReal.add_assoc q₂.2, ← NNReal.add_assoc]
    have hr : NNReal.add (NNReal.add p₂.2 q₂.2) (NNReal.add q₁.1 p₁.2)
        = NNReal.add (NNReal.add q₂.1 p₂.2) (NNReal.add p₁.2 q₁.2) := by
      calc NNReal.add (NNReal.add p₂.2 q₂.2) (NNReal.add q₁.1 p₁.2)
          = NNReal.add (NNReal.add q₁.1 q₂.2) (NNReal.add p₂.2 p₁.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc q₂.2 q₁.1, NNReal.add_comm q₂.2 q₁.1,
                  NNReal.add_comm p₂.2, NNReal.add_assoc (NNReal.add q₁.1 q₂.2), NNReal.add_comm p₁.2 p₂.2]
        _ = NNReal.add (NNReal.add q₂.1 q₁.2) (NNReal.add p₂.2 p₁.2) := by rw [hq]
        _ = NNReal.add (NNReal.add q₂.1 p₂.2) (NNReal.add p₁.2 q₁.2) := by
              rw [NNReal.add_assoc, ← NNReal.add_assoc q₁.2 p₂.2, NNReal.add_comm q₁.2 p₂.2,
                  NNReal.add_assoc p₂.2, ← NNReal.add_assoc, NNReal.add_comm q₁.2 p₁.2]
    rw [hl, hr, NNReal.add_comm (NNReal.add p₂.1 q₂.2), NNReal.add_comm (NNReal.add q₂.1 p₂.2)]
    exact NNReal.add_le_add_left h _

def add : Real → Real → Real := Quotient.lift₂ (fun p q => Quotient.mk Real.setoid (addPair p q))
  (fun _ _ _ _ hp hq => Quotient.sound (add_wd _ _ _ _ hp hq))
def neg : Real → Real := Quotient.lift (fun p => Quotient.mk Real.setoid (negPair p))
  (fun _ _ hp => Quotient.sound (neg_wd _ _ hp))
def mul : Real → Real → Real := Quotient.lift₂ (fun p q => Quotient.mk Real.setoid (mulPair p q))
  (fun _ _ _ _ hp hq => Quotient.sound (mul_wd _ _ _ _ hp hq))
def le : Real → Real → Prop := Quotient.lift₂ lePair le_wd
def lt (x y : Real) : Prop := le x y ∧ ¬ le y x

/-- Every `x : Real` is either `mk d 0` (if `0 ≤ x`) or `mk 0 d` (if `x ≤ 0`). -/
theorem eq_pos_or_neg (x : Real) : (∃ d : NNReal, x = mk d NNReal.zero) ∨ (∃ d : NNReal, x = mk NNReal.zero d) := by
  refine Quotient.inductionOn x (fun p => ?_)
  rcases NNReal.le_total p.2 p.1 with h | h
  · obtain ⟨d, hd⟩ := NNReal.exists_add_of_le h
    left; refine ⟨d, Quotient.sound ?_⟩
    show NNReal.add p.1 NNReal.zero = NNReal.add d p.2
    rw [NNReal.add_zero, NNReal.add_comm d p.2, hd]
  · obtain ⟨d, hd⟩ := NNReal.exists_add_of_le h
    right; refine ⟨d, Quotient.sound ?_⟩
    show NNReal.add p.1 d = NNReal.add NNReal.zero p.2
    rw [NNReal.zero_add, hd]

theorem exists_nonneg_rep {x : Real} (hx : le zero x) : ∃ d : NNReal, x = mk d NNReal.zero := by
  refine Quotient.inductionOn x (fun p hp => ?_) hx
  have hle : NNReal.le p.2 p.1 := by
    have h1 : lePair (NNReal.zero, NNReal.zero) p := hp
    unfold lePair at h1; dsimp only at h1
    rw [NNReal.zero_add, NNReal.add_zero] at h1
    exact h1
  obtain ⟨d, hd⟩ := NNReal.exists_add_of_le hle
  refine ⟨d, Quotient.sound ?_⟩
  show NNReal.add p.1 NNReal.zero = NNReal.add d p.2
  rw [NNReal.add_zero, NNReal.add_comm d p.2, hd]

/-- Multiplicative inverse on `CSGM.Real`. -/
noncomputable def inv (x : Real) : Real :=
  open Classical in
  if h : ∃ d : NNReal, d ≠ NNReal.zero ∧ x = mk d NNReal.zero then
    mk (NNReal.inv (Classical.choose h)) NNReal.zero
  else if h2 : ∃ d : NNReal, d ≠ NNReal.zero ∧ x = mk NNReal.zero d then
    mk NNReal.zero (NNReal.inv (Classical.choose h2))
  else zero

/-- Square root on `CSGM.Real`. -/
noncomputable def sqrt (x : Real) : Real :=
  open Classical in
  if h : ∃ d : NNReal, x = mk d NNReal.zero then
    mk (NNReal.sqrt (Classical.choose h)) NNReal.zero
  else zero

theorem mk_zero_inj {a b : NNReal} (h : mk a NNReal.zero = mk b NNReal.zero) : a = b := by
  have heq : Real.equiv (a, NNReal.zero) (b, NNReal.zero) := Quotient.exact h
  unfold Real.equiv at heq; dsimp only at heq
  rw [NNReal.add_zero, NNReal.add_zero] at heq
  exact heq

theorem zero_mk_inj {a b : NNReal} (h : mk NNReal.zero a = mk NNReal.zero b) : a = b := by
  have heq : Real.equiv (NNReal.zero, a) (NNReal.zero, b) := Quotient.exact h
  unfold Real.equiv at heq; dsimp only at heq
  rw [NNReal.zero_add, NNReal.zero_add] at heq
  exact heq.symm

/-- `CSGM.Real` is a linearly ordered field with square roots (`SqrtField CSGM.Real`),
    constructed from scratch with zero external dependencies and zero custom axioms! -/
noncomputable instance : SqrtField Real where
  zero := zero
  one := one
  add := add
  neg := neg
  mul := mul
  inv := inv
  le := le
  lt := lt
  sqrt := sqrt
  add_assoc a b c := Quotient.inductionOn₃ a b c fun p q r => Quotient.sound (by
    show Real.equiv (addPair (addPair p q) r) (addPair p (addPair q r))
    unfold Real.equiv addPair; dsimp only
    ac_rfl)
  add_comm a b := Quotient.inductionOn₂ a b fun p q => Quotient.sound (by
    show Real.equiv (addPair p q) (addPair q p)
    unfold Real.equiv addPair; dsimp only
    ac_rfl)
  zero_add a := Quotient.inductionOn a fun p => Quotient.sound (by
    show Real.equiv (addPair (NNReal.zero, NNReal.zero) p) p
    unfold Real.equiv addPair; dsimp only
    rw [NNReal.zero_add, NNReal.zero_add])
  add_left_neg a := Quotient.inductionOn a fun p => Quotient.sound (by
    show Real.equiv (addPair (negPair p) p) (NNReal.zero, NNReal.zero)
    unfold Real.equiv addPair negPair; dsimp only
    rw [NNReal.add_zero, NNReal.zero_add, NNReal.add_comm])
  mul_assoc a b c := Quotient.inductionOn₃ a b c fun p q r => Quotient.sound (by
    show Real.equiv (mulPair (mulPair p q) r) (mulPair p (mulPair q r))
    unfold Real.equiv mulPair; dsimp only
    simp only [NNReal.left_distrib, NNReal.right_distrib, NNReal.mul_assoc]
    ac_rfl)
  mul_comm a b := Quotient.inductionOn₂ a b fun p q => Quotient.sound (by
    show Real.equiv (mulPair p q) (mulPair q p)
    unfold Real.equiv mulPair; dsimp only
    rw [NNReal.mul_comm p.1 q.1, NNReal.mul_comm p.2 q.2,
        NNReal.mul_comm p.1 q.2, NNReal.mul_comm p.2 q.1,
        NNReal.add_comm (NNReal.mul q.2 p.1) (NNReal.mul q.1 p.2)])
  one_mul a := Quotient.inductionOn a fun p => Quotient.sound (by
    show Real.equiv (mulPair (NNReal.one, NNReal.zero) p) p
    unfold Real.equiv mulPair; dsimp only
    rw [NNReal.one_mul, NNReal.one_mul, NNReal.zero_mul, NNReal.zero_mul,
        NNReal.add_zero, NNReal.add_zero])
  left_distrib a b c := Quotient.inductionOn₃ a b c fun p q r => Quotient.sound (by
    show Real.equiv (mulPair p (addPair q r)) (addPair (mulPair p q) (mulPair p r))
    unfold Real.equiv mulPair addPair; dsimp only
    simp only [NNReal.left_distrib]
    have h1 : ∀ u v w t : NNReal, NNReal.add (NNReal.add u v) (NNReal.add w t)
        = NNReal.add (NNReal.add u w) (NNReal.add v t) := by
      intro u v w t
      rw [NNReal.add_assoc, ← NNReal.add_assoc v w, NNReal.add_comm v w, NNReal.add_assoc w, ← NNReal.add_assoc]
    rw [h1 (NNReal.mul p.1 q.1) (NNReal.mul p.1 r.1), h1 (NNReal.mul p.1 q.2) (NNReal.mul p.1 r.2)])
  zero_ne_one := by
    intro h
    exact NNReal.zero_ne_one (mk_zero_inj h)
  mul_inv_cancel a ha := by
    rcases eq_pos_or_neg a with ⟨d, rfl⟩ | ⟨d, rfl⟩
    · have hd : d ≠ NNReal.zero := fun h0 => ha (by rw [h0]; rfl)
      have hex : ∃ d' : NNReal, d' ≠ NNReal.zero ∧ mk d NNReal.zero = mk d' NNReal.zero := ⟨d, hd, rfl⟩
      show mul (mk d NNReal.zero) (inv (mk d NNReal.zero)) = one
      unfold inv; rw [dif_pos hex]
      have hch : Classical.choose hex = d := (mk_zero_inj (Classical.choose_spec hex).2).symm
      rw [hch]
      apply Quotient.sound
      show Real.equiv (mulPair (d, NNReal.zero) (NNReal.inv d, NNReal.zero)) (NNReal.one, NNReal.zero)
      unfold Real.equiv mulPair; dsimp only
      simp only [NNReal.zero_mul, NNReal.mul_zero, NNReal.add_zero, NNReal.mul_inv_cancel d hd]
    · have hd : d ≠ NNReal.zero := fun h0 => ha (by rw [h0]; rfl)
      have hnot : ¬ ∃ d' : NNReal, d' ≠ NNReal.zero ∧ mk NNReal.zero d = mk d' NNReal.zero := by
        rintro ⟨d', hd', heq⟩
        have h1 : Real.equiv (NNReal.zero, d) (d', NNReal.zero) := Quotient.exact heq
        unfold Real.equiv at h1; dsimp only at h1
        rw [NNReal.zero_add] at h1
        have hle : NNReal.le d' NNReal.zero := by
          intro q hq
          have hmem : (NNReal.add d' d).cut q := by
            have h0 : NNReal.le d' (NNReal.add d' d) := by
              intro r hr
              have hle0 : NNReal.le NNReal.zero d := fun s hs => d.neg_mem s hs
              have h2 := NNReal.add_le_add_left hle0 d'
              rw [NNReal.add_zero] at h2
              exact h2 r hr
            exact h0 q hq
          rw [← h1] at hmem; exact hmem
        have hd0 : d' = NNReal.zero := NNReal.le_antisymm hle (fun s hs => d'.neg_mem s hs)
        exact hd' hd0
      have hex2 : ∃ d' : NNReal, d' ≠ NNReal.zero ∧ mk NNReal.zero d = mk NNReal.zero d' := ⟨d, hd, rfl⟩
      show mul (mk NNReal.zero d) (inv (mk NNReal.zero d)) = one
      unfold inv; rw [dif_neg hnot, dif_pos hex2]
      have hch : Classical.choose hex2 = d := (zero_mk_inj (Classical.choose_spec hex2).2).symm
      rw [hch]
      apply Quotient.sound
      show Real.equiv (mulPair (NNReal.zero, d) (NNReal.zero, NNReal.inv d)) (NNReal.one, NNReal.zero)
      unfold Real.equiv mulPair; dsimp only
      simp only [NNReal.zero_mul, NNReal.mul_zero, NNReal.add_zero, NNReal.zero_add, NNReal.mul_inv_cancel d hd]
  inv_zero := by
    show inv zero = zero
    unfold inv
    have h1 : ¬ ∃ d : NNReal, d ≠ NNReal.zero ∧ zero = mk d NNReal.zero := by
      rintro ⟨d, hd, heq⟩; exact hd (mk_zero_inj heq).symm
    have h2 : ¬ ∃ d : NNReal, d ≠ NNReal.zero ∧ zero = mk NNReal.zero d := by
      rintro ⟨d, hd, heq⟩; exact hd (zero_mk_inj heq).symm
    rw [dif_neg h1, dif_neg h2]
  le_refl a := Quotient.inductionOn a fun _ => NNReal.le_refl _
  le_trans {a b c} := Quotient.inductionOn₃ a b c fun p q r h1 h2 => by
    show lePair p r
    have h1' : lePair p q := h1
    have h2' : lePair q r := h2
    unfold lePair at h1' h2' ⊢
    apply NNReal.add_le_cancel_left (z := NNReal.add q.1 q.2)
    have hl : NNReal.add (NNReal.add q.1 q.2) (NNReal.add p.1 r.2)
        = NNReal.add (NNReal.add p.1 q.2) (NNReal.add q.1 r.2) := by ac_rfl
    have hr' : NNReal.add (NNReal.add q.1 p.2) (NNReal.add r.1 q.2)
        = NNReal.add (NNReal.add q.1 q.2) (NNReal.add r.1 p.2) := by ac_rfl
    rw [hl, ← hr']
    exact NNReal.le_trans (NNReal.add_le_add_left h2' _)
      (by rw [NNReal.add_comm (NNReal.add p.1 q.2), NNReal.add_comm (NNReal.add q.1 p.2)]
          exact NNReal.add_le_add_left h1' _)
  le_antisymm {a b} := Quotient.inductionOn₂ a b fun p q h1 h2 => Quotient.sound (by
    show Real.equiv p q
    exact NNReal.le_antisymm h1 h2)
  le_total a b := Quotient.inductionOn₂ a b fun p q => NNReal.le_total _ _
  lt_iff_le_not_le _ _ := Iff.rfl
  add_le_add_left {a b} h c := Quotient.inductionOn₃ a b c (fun p q r hpq => by
    show lePair (addPair r p) (addPair r q)
    have hpq' : lePair p q := hpq
    unfold lePair at hpq' ⊢; unfold addPair; dsimp only
    have hl : NNReal.add (NNReal.add r.1 p.1) (NNReal.add r.2 q.2)
        = NNReal.add (NNReal.add r.1 r.2) (NNReal.add p.1 q.2) := by ac_rfl
    have hr : NNReal.add (NNReal.add r.1 q.1) (NNReal.add r.2 p.2)
        = NNReal.add (NNReal.add r.1 r.2) (NNReal.add q.1 p.2) := by ac_rfl
    rw [hl, hr]
    exact NNReal.add_le_add_left hpq' _) h
  mul_nonneg {a b} ha hb := by
    obtain ⟨da, rfl⟩ := exists_nonneg_rep ha
    obtain ⟨db, rfl⟩ := exists_nonneg_rep hb
    show lePair (NNReal.zero, NNReal.zero) (mulPair (da, NNReal.zero) (db, NNReal.zero))
    unfold lePair mulPair; dsimp only
    simp only [NNReal.zero_mul, NNReal.mul_zero, NNReal.add_zero]
    intro q hq
    exact (NNReal.mul da db).neg_mem q hq
  sqrt_nonneg x hx := by
    obtain ⟨d, rfl⟩ := exists_nonneg_rep hx
    show le zero (sqrt (mk d NNReal.zero))
    unfold sqrt
    rw [dif_pos ⟨d, rfl⟩]
    show lePair (NNReal.zero, NNReal.zero) (NNReal.sqrt _, NNReal.zero)
    unfold lePair; dsimp only
    rw [NNReal.zero_add, NNReal.add_zero]
    intro q hq
    exact (NNReal.sqrt _).neg_mem q hq
  sq_sqrt x hx := by
    obtain ⟨d, rfl⟩ := exists_nonneg_rep hx
    show mul (sqrt (mk d NNReal.zero)) (sqrt (mk d NNReal.zero)) = mk d NNReal.zero
    unfold sqrt
    have hex : ∃ d' : NNReal, mk d NNReal.zero = mk d' NNReal.zero := ⟨d, rfl⟩
    rw [dif_pos hex]
    have hch : Classical.choose hex = d := (mk_zero_inj (Classical.choose_spec hex)).symm
    rw [hch]
    apply Quotient.sound
    show Real.equiv (mulPair (NNReal.sqrt d, NNReal.zero) (NNReal.sqrt d, NNReal.zero)) (d, NNReal.zero)
    unfold Real.equiv mulPair; dsimp only
    simp only [NNReal.zero_mul, NNReal.mul_zero, NNReal.add_zero, NNReal.sq_sqrt d]

end Real

end CSGM

