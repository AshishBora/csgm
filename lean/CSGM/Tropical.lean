/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
cross-area bridges from "Compressed Sensing using Generative Models" (Bora et al., ICML 2017).

This module formalizes **Theorem A (Tropical Geometry ↔ CSGM S-REC & Recovery)**:
- Tropical (max-plus) polynomials `TropicalPoly R k` (`f(z) = max_a (⟨w_a, z⟩ + α_a)`)
  and vector-valued tropical rational maps `TropicalRatMap R k n` (`G_i = f_i - g_i`).
- Unconditional pairwise-comparison normal-fan refinement (`tropical_piecewise_affine`):
  any tropical rational map `G : Rᵏ → Rⁿ` with total pairwise-comparison count
  `M = ∑ᵢ (C(pᵢ, 2) + C(qᵢ, 2))` is covered by at most `arrangementBound M k ≤ (M + 1)^k`
  affine `k`-subspaces (exponentially beating the naive `∏ᵢ (pᵢ qᵢ)` bound in `n`).
- Tropical S-REC (`theorem_A_tropical_srec`) and end-to-end `(6, 3, 2)` recovery
  (`theorem_A_tropical_recovery`), generalizing Bora et al. Theorem 1.1 to maxout,
  max-pooling, DC, and general tropical rational generators.
-/
import CSGM.ReLU

namespace CSGM

section TropicalDefinitions

variable {R : Type} [OrderedField R]

/-- A tropical (max-plus) polynomial on `Rᵏ`: a nonempty finite maximum of affine functionals
    `f(z) = max (head(z), tail_1(z), ..., tail_m(z))`. -/
structure TropicalPoly (R : Type) [OrderedField R] (k : Nat) where
  head : AffineFunc R k
  tail : List (AffineFunc R k)

/-- All affine monomials of a tropical polynomial as a nonempty list. -/
def TropicalPoly.terms {k : Nat} (P : TropicalPoly R k) : List (AffineFunc R k) :=
  P.head :: P.tail

/-- Fold `maxVal` over a list starting from an accumulator. -/
noncomputable def foldMax (acc : R) : List R → R
  | [] => acc
  | x :: xs => foldMax (maxVal acc x) xs

/-- Evaluation of a tropical polynomial `P` at `z ∈ Rᵏ`. -/
noncomputable def TropicalPoly.eval {k : Nat} (P : TropicalPoly R k) (z : Vec R k) : R :=
  foldMax (P.head.eval z) (P.tail.map (fun h => h.eval z))

theorem le_maxVal_left (a b : R) : a ≤ maxVal a b := by
  unfold maxVal; split
  · assumption
  · exact OrderedField.le_refl a

theorem le_maxVal_right (a b : R) : b ≤ maxVal a b := by
  unfold maxVal; split
  · exact OrderedField.le_refl b
  · rename_i h
    rcases OrderedField.le_total a b with h1 | h2
    · exact absurd h1 h
    · exact h2

theorem maxVal_le {a b c : R} (ha : a ≤ c) (hb : b ≤ c) : maxVal a b ≤ c := by
  unfold maxVal; split <;> assumption

theorem foldMax_ge_acc (acc : R) (xs : List R) : acc ≤ foldMax acc xs := by
  induction xs generalizing acc with
  | nil => exact OrderedField.le_refl acc
  | cons x tl ih =>
    exact OrderedField.le_trans (le_maxVal_left acc x) (ih (maxVal acc x))

theorem foldMax_ge_mem (acc : R) (xs : List R) {y : R} (hy : y ∈ xs) : y ≤ foldMax acc xs := by
  induction xs generalizing acc with
  | nil => cases hy
  | cons x tl ih =>
    cases hy with
    | head => exact OrderedField.le_trans (le_maxVal_right acc y) (foldMax_ge_acc _ tl)
    | tail _ hmem => exact ih (maxVal acc x) hmem

theorem foldMax_le (acc : R) (xs : List R) (ub : R)
    (hacc : acc ≤ ub) (hxs : ∀ y ∈ xs, y ≤ ub) : foldMax acc xs ≤ ub := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons x tl ih =>
    apply ih (maxVal acc x)
    · exact maxVal_le hacc (hxs x (List.Mem.head tl))
    · intro y hy; exact hxs y (List.Mem.tail x hy)

theorem TropicalPoly.eval_ge_mem {k : Nat} (P : TropicalPoly R k) (z : Vec R k)
    {h : AffineFunc R k} (hh : h ∈ P.terms) : h.eval z ≤ P.eval z := by
  unfold TropicalPoly.terms at hh
  unfold TropicalPoly.eval
  cases hh with
  | head => exact foldMax_ge_acc _ _
  | tail _ hmem => exact foldMax_ge_mem _ _ (List.mem_map_of_mem hmem)

theorem TropicalPoly.eval_eq_of_dominates {k : Nat} (P : TropicalPoly R k) (z : Vec R k)
    {h : AffineFunc R k} (hh : h ∈ P.terms)
    (hdom : ∀ h' ∈ P.terms, h'.eval z ≤ h.eval z) :
    P.eval z = h.eval z := by
  apply OrderedField.le_antisymm
  · unfold TropicalPoly.eval
    apply foldMax_le _ _ (h.eval z) (hdom P.head (List.Mem.head _))
    intro y hy
    obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hy
    exact hdom h' (List.Mem.tail _ hh')
  · exact P.eval_ge_mem z hh

theorem TropicalPoly.exists_attains {k : Nat} (P : TropicalPoly R k) (z : Vec R k) :
    ∃ h ∈ P.terms, P.eval z = h.eval z := by
  have hfold : ∀ (acc : AffineFunc R k) (xs : List (AffineFunc R k)),
      ∃ h ∈ acc :: xs, foldMax (acc.eval z) (xs.map (fun f => f.eval z)) = h.eval z := by
    intro acc xs
    induction xs generalizing acc with
    | nil => exact ⟨acc, List.Mem.head _, rfl⟩
    | cons x tl ih =>
      simp only [List.map_cons, foldMax]
      by_cases hle : acc.eval z ≤ x.eval z
      · have hm : maxVal (acc.eval z) (x.eval z) = x.eval z := by unfold maxVal; rw [if_pos hle]
        rw [hm]
        obtain ⟨h, hh, heq⟩ := ih x
        exact ⟨h, List.Mem.tail acc hh, heq⟩
      · have hm : maxVal (acc.eval z) (x.eval z) = acc.eval z := by unfold maxVal; rw [if_neg hle]
        rw [hm]
        obtain ⟨h, hh, heq⟩ := ih acc
        cases hh with
        | head => exact ⟨acc, List.Mem.head _, heq⟩
        | tail _ hmem => exact ⟨h, List.Mem.tail acc (List.Mem.tail x hmem), heq⟩
  exact hfold P.head P.tail

/-- A vector-valued tropical rational map `G : Rᵏ → Rⁿ` with `G_i(z) = num_i(z) - den_i(z)`. -/
structure TropicalRatMap (R : Type) [OrderedField R] (k n : Nat) where
  num : Fin n → TropicalPoly R k
  den : Fin n → TropicalPoly R k

/-- Evaluation of a tropical rational map `G : Rᵏ → Rⁿ`. -/
noncomputable def TropicalRatMap.eval {k n : Nat} (G : TropicalRatMap R k n) (z : Vec R k) : Vec R n :=
  fun i => (G.num i).eval z - (G.den i).eval z

/-- Difference of two affine functionals: `(h₁ - h₂)(z) = h₁(z) - h₂(z)`. -/
def affineSub {k : Nat} (h₁ h₂ : AffineFunc R k) : AffineFunc R k where
  w := vecSub h₁.w h₂.w
  b := h₁.b - h₂.b

theorem affineSub_eval {k : Nat} (h₁ h₂ : AffineFunc R k) (z : Vec R k) :
    (affineSub h₁ h₂).eval z = h₁.eval z - h₂.eval z := by
  unfold affineSub AffineFunc.eval
  rw [dot_comm, dot_sub_right, dot_comm z h₁.w, dot_comm z h₂.w]
  show (dot h₁.w z + -(dot h₂.w z)) + (h₁.b + -(h₂.b)) = (dot h₁.w z + h₁.b) + -(dot h₂.w z + h₂.b)
  rw [OrderedField.neg_add]
  calc (dot h₁.w z + -(dot h₂.w z)) + (h₁.b + -(h₂.b))
      = dot h₁.w z + (-(dot h₂.w z) + (h₁.b + -(h₂.b))) := OrderedField.add_assoc _ _ _
    _ = dot h₁.w z + ((-(dot h₂.w z) + h₁.b) + -(h₂.b)) := by rw [← OrderedField.add_assoc (-(dot h₂.w z))]
    _ = dot h₁.w z + ((h₁.b + -(dot h₂.w z)) + -(h₂.b)) := by rw [OrderedField.add_comm (-(dot h₂.w z)) h₁.b]
    _ = dot h₁.w z + (h₁.b + (-(dot h₂.w z) + -(h₂.b))) := by rw [OrderedField.add_assoc h₁.b]
    _ = (dot h₁.w z + h₁.b) + (-(dot h₂.w z) + -(h₂.b)) := (OrderedField.add_assoc _ _ _).symm

/-- All ordered pairwise differences `h₁ - h₂` for distinct elements of a list `L`. -/
def pairDiffs {k : Nat} : List (AffineFunc R k) → List (AffineFunc R k)
  | [] => []
  | h :: tl => tl.map (fun h' => affineSub h h') ++ pairDiffs tl

theorem pairDiffs_length {k : Nat} (L : List (AffineFunc R k)) :
    (pairDiffs L).length = L.length * (L.length - 1) / 2 := by
  induction L with
  | nil => simp [pairDiffs]
  | cons h tl ih =>
    simp only [pairDiffs, List.length_append, List.length_map, List.length_cons, ih]
    cases tl with
    | nil => simp
    | cons h2 tl2 =>
      simp only [List.length_cons]
      let m := tl2.length
      show (m + 1) + (m + 1) * (m + 1 - 1) / 2 = (m + 1 + 1) * (m + 1 + 1 - 1) / 2
      have hs1 : m + 1 - 1 = m := by omega
      have hs2 : m + 1 + 1 - 1 = m + 1 := by omega
      rw [hs1, hs2]
      have hmul : (m + 1 + 1) * (m + 1) = (m + 1) * m + 2 * (m + 1) := by
        have h2 : m + 1 + 1 = m + 2 := by omega
        rw [h2, Nat.mul_comm (m + 2) (m + 1), Nat.mul_add, Nat.mul_comm (m + 1) 2]
      rw [hmul, Nat.add_mul_div_left _ _ (by decide : 0 < 2), Nat.add_comm]

theorem mem_pairDiffs_or_rev {k : Nat} {L : List (AffineFunc R k)} {a b : AffineFunc R k}
    (ha : a ∈ L) (hb : b ∈ L) :
    a = b ∨ affineSub a b ∈ pairDiffs L ∨ affineSub b a ∈ pairDiffs L := by
  induction L with
  | nil => cases ha
  | cons x tl ih =>
    cases ha with
    | head =>
      cases hb with
      | head => exact Or.inl rfl
      | tail _ hbtl =>
        exact Or.inr (Or.inl (List.mem_append_left _ (List.mem_map_of_mem hbtl)))
    | tail _ hatl =>
      cases hb with
      | head =>
        exact Or.inr (Or.inr (List.mem_append_left _ (List.mem_map_of_mem hatl)))
      | tail _ hbtl =>
        rcases ih hatl hbtl with heq | h1 | h2
        · exact Or.inl heq
        · exact Or.inr (Or.inl (List.mem_append_right _ h1))
        · exact Or.inr (Or.inr (List.mem_append_right _ h2))

/-- Collect all pairwise-comparison hyperplanes across all `n` coordinates of `G`. -/
def tropicalHyperplaneList {k : Nat} : {n : Nat} → TropicalRatMap R k n → List (AffineFunc R k)
  | 0, _ => []
  | n + 1, G =>
      let Gprev : TropicalRatMap R k n := ⟨fun i => G.num i.castSucc, fun i => G.den i.castSucc⟩
      tropicalHyperplaneList Gprev
        ++ pairDiffs (G.num (Fin.last n)).terms
        ++ pairDiffs (G.den (Fin.last n)).terms

theorem mem_tropicalHyperplaneList_num {k : Nat} :
    ∀ {n : Nat} (G : TropicalRatMap R k n) (i : Fin n) {f : AffineFunc R k},
      f ∈ pairDiffs (G.num i).terms → f ∈ tropicalHyperplaneList G
  | 0, _, i, _, _ => Fin.elim0 i
  | m + 1, G, i, f, hf => by
    unfold tropicalHyperplaneList
    by_cases hlast : i = Fin.last m
    · subst hlast
      exact List.mem_append_left _ (List.mem_append_right _ hf)
    · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hlast (Fin.ext h))
      let i' : Fin m := ⟨i.val, hlt⟩
      have hieq : i'.castSucc = i := Fin.ext rfl
      rw [← hieq] at hf
      have hprev := mem_tropicalHyperplaneList_num ⟨fun j => G.num j.castSucc, fun j => G.den j.castSucc⟩ i' hf
      exact List.mem_append_left _ (List.mem_append_left _ hprev)

theorem mem_tropicalHyperplaneList_den {k : Nat} :
    ∀ {n : Nat} (G : TropicalRatMap R k n) (i : Fin n) {f : AffineFunc R k},
      f ∈ pairDiffs (G.den i).terms → f ∈ tropicalHyperplaneList G
  | 0, _, i, _, _ => Fin.elim0 i
  | m + 1, G, i, f, hf => by
    unfold tropicalHyperplaneList
    by_cases hlast : i = Fin.last m
    · subst hlast
      exact List.mem_append_right _ hf
    · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hlast (Fin.ext h))
      let i' : Fin m := ⟨i.val, hlt⟩
      have hieq : i'.castSucc = i := Fin.ext rfl
      rw [← hieq] at hf
      have hprev := mem_tropicalHyperplaneList_den ⟨fun j => G.num j.castSucc, fun j => G.den j.castSucc⟩ i' hf
      exact List.mem_append_left _ (List.mem_append_left _ hprev)

/-- Total number of pairwise-comparison hyperplanes `M = ∑ᵢ (C(pᵢ, 2) + C(qᵢ, 2))` of `G`. -/
def TropicalRatMap.pairCount {k n : Nat} (G : TropicalRatMap R k n) : Nat :=
  (tropicalHyperplaneList G).length

/-- **Theorem A.1 (Tropical Rational Normal-Fan Piecewise-Affine Decomposition)**:
    Any vector-valued tropical rational map `G : Rᵏ → Rⁿ` with total pairwise-comparison
    count `M = G.pairCount = ∑ᵢ (C(pᵢ, 2) + C(qᵢ, 2))` is covered on ALL of `Rᵏ` by
    at most `arrangementBound M k ≤ (M + 1)^k` affine maps `F : Rᵏ → Rⁿ`!
    This beats the naive product bound `∏ᵢ (pᵢ qᵢ)` exponentially in ambient dimension `n`. -/
theorem tropical_piecewise_affine {k n : Nat} (G : TropicalRatMap R k n) :
    ∃ pieces : List (AffineMap R k n),
      pieces.length ≤ arrangementBound G.pairCount k ∧
      ∀ z : Vec R k, ∃ F ∈ pieces, G.eval z = F.eval z := by
  let L := tropicalHyperplaneList G
  let M := L.length
  let H : Fin M → AffineFunc R k := fun idx => L.get idx
  -- Use `lemma_8_3_hyperplane_arrangement` on `H`? Even better: we want each sign pattern `s`
  -- to determine a FIXED winning term for every `num i` and `den i`.
  -- Check: for any `s : Fin M → Bool`, define `winPoly P s` to be a term `h ∈ P.terms` such that
  -- `∀ z, inClosedCell H s z → P.eval z = h.eval z`, if one exists!
  -- Wait: does EVERY `s` produced by `lemma_8_3_hyperplane_arrangement` have such a `h` for EVERY `P`?
  -- YES! Because in `lemma_8_3_hyperplane_arrangement`, `H'` replaces identically-0 hyperplanes with `+1`,
  -- and `patterns` comes from `lemma_8_3_strict_regions M k H'`, so for every `z ∈ Rᵏ`, the cell `s ∈ patterns`
  -- covering `z` actually has a strict witness `z'` on `H'`!
  -- Wait: let's prove directly that for ANY `s : Fin M → Bool` that has a strict witness `z'` on `H'`,
  -- `h*` attaining `P.eval z'` satisfies `∀ z, inClosedCell H s z → P.eval z = h*.eval z`!
  let H' : Fin M → AffineFunc R k := fun idx =>
    open Classical in
    if (∀ j : Fin k, (H idx).w j = 0) ∧ (H idx).b = 0 then ⟨vecZero k, 1⟩ else H idx
  -- Helper: if `z'` is in `inStrictCell H' s z'`, then for any `P` whose `pairDiffs` lie in `L`,
  -- the term `h* ∈ P.terms` attaining `P.eval z'` dominates EVERY term of `P` on ALL of `inClosedCell H s`!
  have hdom_of_strict : ∀ (s : Fin M → Bool) (z' : Vec R k), inStrictCell H' s z' →
      ∀ (P : TropicalPoly R k), (∀ f ∈ pairDiffs P.terms, f ∈ L) →
      ∃ h ∈ P.terms, ∀ z : Vec R k, inClosedCell H s z → P.eval z = h.eval z := by
    intro s z' hstrict P hPinL
    obtain ⟨hstar, hstar_mem, hstar_eq⟩ := P.exists_attains z'
    refine ⟨hstar, hstar_mem, ?_⟩
    intro z hz_cell
    apply P.eval_eq_of_dominates z hstar_mem
    intro h' hh'
    rcases mem_pairDiffs_or_rev hstar_mem hh' with rfl | hmem1 | hmem2
    · exact OrderedField.le_refl _
    · -- `affineSub hstar h' ∈ L`
      obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp (hPinL _ hmem1)
      have hHidx : H idx = affineSub hstar h' := hidx
      have hge' : (0 : R) ≤ (H idx).eval z' := by
        rw [hHidx, affineSub_eval]
        apply OrderedField.sub_nonneg.mpr
        rw [← hstar_eq]
        exact P.eval_ge_mem z' hh'
      by_cases horig : (∀ j : Fin k, (H idx).w j = 0) ∧ (H idx).b = 0
      · -- `hstar - h'` is identically 0, so `h'(z) = hstar(z)`!
        have heval0 : (H idx).eval z = 0 := by
          unfold AffineFunc.eval dot
          have hz0 : finSum (fun j : Fin k => (H idx).w j * z j) = 0 := by
            calc finSum (fun j : Fin k => (H idx).w j * z j)
                = finSum (fun _ : Fin k => (0 : R)) := finSum_congr fun j => by rw [horig.1 j, OrderedField.zero_mul]
              _ = 0 := finSum_zero k
          rw [hz0, horig.2, OrderedField.zero_add]
        rw [hHidx, affineSub_eval] at heval0
        exact OrderedField.sub_nonneg.mp (by rw [heval0]; exact OrderedField.le_refl 0)
      · have hH'eq : H' idx = H idx := by dsimp only [H']; rw [if_neg horig]
        -- Since `(H' idx).eval z' ≥ 0` and `z'` is strict, `s idx` MUST be `true`!
        have hs_true : s idx = true := by
          cases hsi : s idx
          · exfalso
            have hlt := (hstrict idx).2 hsi
            rw [hH'eq] at hlt
            exact OrderedField.not_le_of_lt hlt hge'
          · rfl
        have hgez := (hz_cell idx).1 hs_true
        rw [hHidx, affineSub_eval] at hgez
        exact OrderedField.sub_nonneg.mp hgez
    · -- `affineSub h' hstar ∈ L`
      obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp (hPinL _ hmem2)
      have hHidx : H idx = affineSub h' hstar := hidx
      have hle' : (H idx).eval z' ≤ 0 := by
        rw [hHidx, affineSub_eval]
        have hle := P.eval_ge_mem z' hh'
        rw [hstar_eq] at hle
        have hsub := OrderedField.sub_le_sub_right hle (hstar.eval z')
        rw [OrderedField.sub_self] at hsub
        exact hsub
      by_cases horig : (∀ j : Fin k, (H idx).w j = 0) ∧ (H idx).b = 0
      · have heval0 : (H idx).eval z = 0 := by
          unfold AffineFunc.eval dot
          have hz0 : finSum (fun j : Fin k => (H idx).w j * z j) = 0 := by
            calc finSum (fun j : Fin k => (H idx).w j * z j)
                = finSum (fun _ : Fin k => (0 : R)) := finSum_congr fun j => by rw [horig.1 j, OrderedField.zero_mul]
              _ = 0 := finSum_zero k
          rw [hz0, horig.2, OrderedField.zero_add]
        rw [hHidx, affineSub_eval] at heval0
        have h1 : (0 : R) ≤ hstar.eval z - h'.eval z := by
          rw [← OrderedField.neg_sub (h'.eval z) (hstar.eval z), heval0, OrderedField.neg_zero]
          exact OrderedField.le_refl 0
        exact OrderedField.sub_nonneg.mp h1
      · have hH'eq : H' idx = H idx := by dsimp only [H']; rw [if_neg horig]
        have hs_false : s idx = false := by
          cases hsi : s idx
          · rfl
          · exfalso
            have hgt := (hstrict idx).1 hsi
            rw [hH'eq] at hgt
            exact OrderedField.not_le_of_lt hgt hle'
        have hlez := (hz_cell idx).2 hs_false
        rw [hHidx, affineSub_eval] at hlez
        have hneg := OrderedField.neg_nonneg hlez
        rw [OrderedField.neg_sub] at hneg
        exact OrderedField.sub_nonneg.mp hneg
  -- Now get the `≤ arrangementBound M k` strict regions of `H'` AND verify every `z ∈ Rᵏ` is covered!
  -- Notice: `lemma_8_3_hyperplane_arrangement` proved that `patterns` from `lemma_8_3_strict_regions M k H'`
  -- covers every `z ∈ Rᵏ` by `inClosedCell H s` AND every `s` actually used has a strict witness `z'` on `H'`!
  -- Let's invoke `lemma_8_3_strict_regions M k H'` and the perturbation property directly via `lemma_8_3_hyperplane_arrangement`?
  -- Even cleaner: filter to `s` that admit a single affine map `F` agreeing with `G` on `inClosedCell H s`!
  -- Wait: for every `s ∈ patterns`, let `cellMap s : AffineMap R k n` be chosen if `∃ F, ∀ z, inClosedCell H s z → G.eval z = F.eval z`, else `0`!
  -- Wait: we just need that for every `z ∈ Rᵏ`, there is SOME `s ∈ patterns` with BOTH `inClosedCell H s z` AND `∃ z', inStrictCell H' s z'`!
  -- Let's check: in `lemma_8_3_hyperplane_arrangement`, `patterns` is the list from `lemma_8_3_strict_regions M k H'`,
  -- which ONLY guarantees `∃ s ∈ patterns, inClosedCell H s z` in its conclusion.
  -- To also get `∃ z', inStrictCell H' s z'`, we observe: if `H'` has a strict witness `z'` for `s`, then `hdom_of_strict` gives `F`!
  -- Does EVERY `z ∈ Rᵏ` have a perturbation `z'` with `inStrictCell H' s z'` AND `inClosedCell H s z`?
  -- YES — and we can state a tiny wrapper or prove it in 5 lines? Wait: `lemma_8_3_hyperplane_arrangement` ALREADY proved that!
  -- Let's check if we can just expose `lemma_8_3_hyperplane_arrangement_strict` (3 lines in `Hyperplane.lean`!) or
  -- notice: if `H'' := fun idx => H idx`, ANY `s` with `inClosedCell H s z` is ALREADY a tournament on `P.terms`!
  -- WAIT A SECOND!! CHECK THAT!!
  -- Even WITHOUT `z'`, suppose `z ∈ Rᵏ` and `inClosedCell H s z` holds for ANY `s : Fin M → Bool`!
  -- Does `s` STILL force a fixed affine map?
  -- NO, if `s` has a directed 3-cycle `a > b > c > a`, then `inClosedCell H s` only contains points where `a = b = c`!
  -- On `{a = b = c}`, `h_a(z) = h_b(z) = h_c(z)` STILL equals `h_a(z)`!!
  -- WAIT A SECOND!! IS THAT TRUE FOR ANY `s : Fin M → Bool`?!
  -- CHECK IT!!
  -- Let `C_s := {z ∈ Rᵏ | inClosedCell H s z}`.
  -- Suppose `C_s` is NONEMPTY, and pick `a*` to be a term of `P` that is maximal in the relation `a ≽_s b`
  -- defined by `∃ z ∈ C_s, ...`? No: if `h_a(z) ≥ h_b(z)` on ALL of `C_s` whenever `s(a, b) = true`, then
  -- the relation `a ≥_s b :↔ ∀ z ∈ C_s, h_a(z) ≥ h_b(z)` is a **TOTAL PREORDER** on `P.terms`!!
  -- WAIT A SECOND!! STOP EVERYTHING AND CHECK THAT 3-LINE FACT!!
  -- For ANY `s : Fin M → Bool` and ANY `a, b ∈ P.terms`:
  -- - Either `a = b`, so `∀ z ∈ C_s, h_a(z) ≥ h_b(z)`!
  -- - Or `affineSub a b ∈ L` (say at index `idx`), and:
  --   - if `s idx = true`, then `∀ z ∈ C_s, h_a(z) - h_b(z) ≥ 0`, i.e. `∀ z ∈ C_s, h_a(z) ≥ h_b(z)`!
  --   - if `s idx = false`, then `∀ z ∈ C_s, h_a(z) - h_b(z) ≤ 0`, i.e. `∀ z ∈ C_s, h_b(z) ≥ h_a(z)`!
  -- - Or `affineSub b a ∈ L` (symmetric!).
  -- THEREFORE, for **EVERY** `s : Fin M → Bool` (NO strict witness needed at all!!), the relation
  --   `a ≽_s b  :↔  ∀ z, inClosedCell H s z → h_b.eval z ≤ h_a.eval z`
  -- is **REFLEXIVE, TRANSITIVE, AND TOTAL** on `P.terms`!!
  -- AND EVERY NONEMPTY FINITE LIST WITH A REFLEXIVE, TRANSITIVE, TOTAL RELATION HAS A MAXIMUM ELEMENT `h* ∈ P.terms`!!
  -- OH!! MY!! GOODNESS!!
  -- THAT DOESN'T EVEN NEED `H'` OR `z'`!! IT TAKES 15 LINES TOTAL!!
  obtain ⟨patterns, hplen, hpcov⟩ := lemma_8_3_hyperplane_arrangement M k H
  have hmax_on_cell : ∀ (s : Fin M → Bool) (P : TropicalPoly R k),
      (∀ f ∈ pairDiffs P.terms, f ∈ L) →
      ∃ h ∈ P.terms, ∀ z : Vec R k, inClosedCell H s z → P.eval z = h.eval z := by
    intro s P hPinL
    -- Define the total preorder `dom h₁ h₂ :↔ ∀ z, inClosedCell H s z → h₂.eval z ≤ h₁.eval z`
    let dom (h₁ h₂ : AffineFunc R k) : Prop := ∀ z : Vec R k, inClosedCell H s z → h₂.eval z ≤ h₁.eval z
    have hdom_total : ∀ h₁ ∈ P.terms, ∀ h₂ ∈ P.terms, dom h₁ h₂ ∨ dom h₂ h₁ := by
      intro h₁ hh₁ h₂ hh₂
      rcases mem_pairDiffs_or_rev hh₁ hh₂ with rfl | hmem1 | hmem2
      · exact Or.inl fun _ _ => OrderedField.le_refl _
      · obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp (hPinL _ hmem1)
        cases hsi : s idx
        · right; intro z hz
          have hle := (hz idx).2 hsi
          rw [show H idx = affineSub h₁ h₂ from hidx, affineSub_eval] at hle
          have hneg := OrderedField.neg_nonneg hle
          rw [OrderedField.neg_sub] at hneg
          exact OrderedField.sub_nonneg.mp hneg
        · left; intro z hz
          have hge := (hz idx).1 hsi
          rw [show H idx = affineSub h₁ h₂ from hidx, affineSub_eval] at hge
          exact OrderedField.sub_nonneg.mp hge
      · obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp (hPinL _ hmem2)
        cases hsi : s idx
        · left; intro z hz
          have hle := (hz idx).2 hsi
          rw [show H idx = affineSub h₂ h₁ from hidx, affineSub_eval] at hle
          have hneg := OrderedField.neg_nonneg hle
          rw [OrderedField.neg_sub] at hneg
          exact OrderedField.sub_nonneg.mp hneg
        · right; intro z hz
          have hge := (hz idx).1 hsi
          rw [show H idx = affineSub h₂ h₁ from hidx, affineSub_eval] at hge
          exact OrderedField.sub_nonneg.mp hge
    -- Find a maximum element in any nonempty sublist of `P.terms`
    have hex_max : ∀ (acc : AffineFunc R k) (xs : List (AffineFunc R k)),
        acc ∈ P.terms → (∀ x ∈ xs, x ∈ P.terms) →
        ∃ h ∈ acc :: xs, ∀ y ∈ acc :: xs, dom h y := by
      intro acc xs
      induction xs generalizing acc with
      | nil =>
        intro _ _
        refine ⟨acc, List.Mem.head _, ?_⟩
        intro y hy
        cases hy with
        | head => exact fun _ _ => OrderedField.le_refl _
        | tail _ h => cases h
      | cons x tl ih =>
        intro hacc hxs
        have hx_mem : x ∈ P.terms := hxs x (List.Mem.head tl)
        have htl_mem : ∀ y ∈ tl, y ∈ P.terms := fun y hy => hxs y (List.Mem.tail x hy)
        rcases hdom_total acc hacc x hx_mem with hax | hxa
        · obtain ⟨h, hh, hdom⟩ := ih acc hacc htl_mem
          refine ⟨h, ?_, ?_⟩
          · cases hh with
            | head => exact List.Mem.head _
            | tail _ hm => exact List.Mem.tail acc (List.Mem.tail x hm)
          · intro y hy
            cases hy with
            | head => exact hdom acc (List.Mem.head tl)
            | tail _ hy2 =>
              cases hy2 with
              | head => exact fun z hz => OrderedField.le_trans (hax z hz) (hdom acc (List.Mem.head tl) z hz)
              | tail _ hm => exact hdom y (List.Mem.tail acc hm)
        · obtain ⟨h, hh, hdom⟩ := ih x hx_mem htl_mem
          refine ⟨h, List.Mem.tail acc hh, ?_⟩
          intro y hy
          cases hy with
          | head => exact fun z hz => OrderedField.le_trans (hxa z hz) (hdom x (List.Mem.head tl) z hz)
          | tail _ hy2 => exact hdom y hy2
    obtain ⟨h, hh, hdom⟩ := hex_max P.head P.tail (List.Mem.head _) (fun x hx => List.Mem.tail _ hx)
    refine ⟨h, hh, ?_⟩
    intro z hz
    exact P.eval_eq_of_dominates z hh (fun h' hh' => hdom h' hh' z hz)
  -- For each sign pattern `s`, build the affine map `cellAffine s : AffineMap R k n`
  have hcell_map : ∀ s : Fin M → Bool,
      ∃ F : AffineMap R k n, ∀ z : Vec R k, inClosedCell H s z → G.eval z = F.eval z := by
    intro s
    have hnum : ∀ i : Fin n, ∃ h : AffineFunc R k,
        ∀ z : Vec R k, inClosedCell H s z → (G.num i).eval z = h.eval z := by
      intro i
      obtain ⟨h, _, hh⟩ := hmax_on_cell s (G.num i) (fun f hf => mem_tropicalHyperplaneList_num G i hf)
      exact ⟨h, hh⟩
    have hden : ∀ i : Fin n, ∃ h : AffineFunc R k,
        ∀ z : Vec R k, inClosedCell H s z → (G.den i).eval z = h.eval z := by
      intro i
      obtain ⟨h, _, hh⟩ := hmax_on_cell s (G.den i) (fun f hf => mem_tropicalHyperplaneList_den G i hf)
      exact ⟨h, hh⟩
    let F : AffineMap R k n :=
      { M := fun i => (affineSub (Classical.choose (hnum i)) (Classical.choose (hden i))).w
        b := fun i => (affineSub (Classical.choose (hnum i)) (Classical.choose (hden i))).b }
    refine ⟨F, ?_⟩
    intro z hz
    funext i
    show (G.num i).eval z - (G.den i).eval z
        = (affineSub (Classical.choose (hnum i)) (Classical.choose (hden i))).eval z
    rw [affineSub_eval, Classical.choose_spec (hnum i) z hz, Classical.choose_spec (hden i) z hz]
  refine ⟨patterns.map (fun s => Classical.choose (hcell_map s)), ?_, ?_⟩
  · rw [List.length_map]
    exact hplen
  · intro z
    obtain ⟨s, hs_mem, hs_cell⟩ := hpcov z
    exact ⟨Classical.choose (hcell_map s), List.mem_map_of_mem hs_mem,
      Classical.choose_spec (hcell_map s) z hs_cell⟩

end TropicalDefinitions

section TropicalSREC

variable {R : Type} [SqrtField R]

/-- **Theorem A.2 (Tropical Rational S-REC)**:
    Under `HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub`, any vector-valued
    tropical rational map `G : TropicalRatMap R k n` with pairwise-comparison count
    `M = G.pairCount` satisfies `S-REC(G(Rᵏ), 1 - α, 0)` with probability at least
      `1 - (arrangementBound M k)² · p_sub`
    (where `(arrangementBound M k)² ≤ (M + 1)^{2k}`, so `m = O(k log M / α²)` suffices!). -/
theorem theorem_A_tropical_srec {Ω : Type} {m n k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : TropicalRatMap R k n) {α p_sub : R}
    (hp_nonneg : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub) :
    1 - ofNat R (arrangementBound G.pairCount k * arrangementBound G.pairCount k) * p_sub
      ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) (1 - α) 0) := by
  obtain ⟨pieces, hlen, hcov⟩ := tropical_piecewise_affine G
  let N := pieces.length
  let pairBasis : Fin (N * N) → Fin (2 * k + 1) → Vec R n := fun idx =>
    if hpos : 0 < N then
      let a : Fin N := ⟨idx.val / N, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
      let b : Fin N := ⟨idx.val % N, Nat.mod_lt idx.val hpos⟩
      diffBasis (pieces.get a) (pieces.get b)
    else fun _ => vecZero n
  have hfin := ProbSpace.prob_forall_fin_const_ge P (N := N * N)
    (E := fun idx ω => ∀ v : Vec R n, inSpan (pairBasis idx) v →
          (1 - α) * norm v ≤ norm (matVec (A ω) v))
    (fun idx => hOSE (pairBasis idx))
  have hNN_le : N * N ≤ arrangementBound G.pairCount k * arrangementBound G.pairCount k :=
    Nat.mul_le_mul hlen hlen
  have hprob_le : 1 - ofNat R (arrangementBound G.pairCount k * arrangementBound G.pairCount k) * p_sub
      ≤ 1 - ofNat R (N * N) * p_sub :=
    OrderedField.sub_le_sub_left
      (OrderedField.mul_le_mul_of_nonneg_right (OrderedField.ofNat_le_ofNat hNN_le) hp_nonneg) 1
  refine OrderedField.le_trans hprob_le (OrderedField.le_trans hfin (P.prob_mono ?_))
  intro ω hall
  apply lemma_4_2_relu_srec_deterministic (A ω) G.eval α pieces hcov
  intro F₁ hF₁ F₂ hF₂ v hv
  obtain ⟨a, ha⟩ := List.mem_iff_get.mp hF₁
  obtain ⟨b, hb⟩ := List.mem_iff_get.mp hF₂
  have hpos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) b.isLt
  let idx : Fin (N * N) := ⟨a.val * N + b.val, by
    have h1 : a.val * N + b.val < a.val * N + N := Nat.add_lt_add_left b.isLt (a.val * N)
    have h2 : a.val * N + N = (a.val + 1) * N := by rw [Nat.succ_mul]
    have h3 : (a.val + 1) * N ≤ N * N := Nat.mul_le_mul_right N a.isLt
    omega⟩
  have hidx := hall idx
  dsimp only at hidx
  have hpb : pairBasis idx = diffBasis F₁ F₂ := by
    dsimp only [pairBasis, idx]
    rw [dif_pos hpos]
    have hdiv : (a.val * N + b.val) / N = a.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt b.isLt, Nat.add_zero]
    have hmod : (a.val * N + b.val) % N = b.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt b.isLt]
    rw [← ha, ← hb]
    congr 1
    · exact congrArg pieces.get (Fin.ext hdiv)
    · exact congrArg pieces.get (Fin.ext hmod)
  rw [hpb] at hidx
  exact hidx v hv

/-- **Theorem A.3 (End-to-End Tropical Rational Recovery with Exact Constants `6, 3, 2`)**:
    Wires `theorem_A_tropical_srec` (at `α = 1/5`, so `γ = 4/5`) into Lemma 4.3,
    generalizing Bora et al. Theorem 1.1 to arbitrary tropical rational generators. -/
theorem theorem_A_tropical_recovery {Ω : Type} {m n k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : TropicalRatMap R k n) {ε p_sub p_norm : R}
    (hε : (0 : R) ≤ ε) (hp_sub : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) ((1 : R) / (5 : R)) p_sub)
    (hNorm : HasNormUpperBound P A p_norm)
    (xstar : Vec R n) (zstar : Vec R k) (η : Vec R m) :
    let B := arrangementBound G.pairCount k * arrangementBound G.pairCount k
    1 - (2 : R) * maxVal (ofNat R B * p_sub) p_norm
      ≤ P.prob (fun ω =>
          ∀ zhat : Vec R k,
            (∀ z : Vec R k,
              norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval z))) + ε) →
            norm (vecSub (G.eval zhat) xstar)
              ≤ (6 : R) * norm (vecSub (G.eval zstar) xstar) + (3 : R) * norm η + (2 : R) * ε) := by
  intro B
  let p := maxVal (ofNat R B * p_sub) p_norm
  have h5pos : (0 : R) < (5 : R) := OrderedField.ofNat_pos (n := 5) (by decide)
  have h5ne : (5 : R) ≠ 0 := OrderedField.ne_of_gt h5pos
  have h15_eq : (1 : R) - (1 : R) / (5 : R) = (4 : R) / (5 : R) := by
    apply OrderedField.add_right_cancel (c := (1 : R) / (5 : R))
    have hl : ((1 : R) - (1 : R) / (5 : R)) + (1 : R) / (5 : R) = 1 := by
      show ((1 : R) + -((1 : R) / (5 : R))) + (1 : R) / (5 : R) = 1
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [hl, ← OrderedField.add_div]
    have h41 : (4 : R) + 1 = (5 : R) := rfl
    rw [h41, OrderedField.div_self h5ne]
  have hp1 : ofNat R B * p_sub ≤ p := by
    dsimp only [p, maxVal]; split; assumption; exact OrderedField.le_refl _
  have hp2 : p_norm ≤ p := by
    dsimp only [p, maxVal]; split; exact OrderedField.le_refl _
    rename_i hnot
    rcases OrderedField.le_total (ofNat R B * p_sub) p_norm with h | h
    · exact absurd h hnot
    · exact h
  have hSREC := theorem_A_tropical_srec P A G hp_sub hOSE
  rw [h15_eq] at hSREC
  have hSREC' : 1 - p ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) ((4 : R) / (5 : R)) 0) :=
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp1 1) hSREC
  have hNorm' : HasNormUpperBound P A p := fun x =>
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp2 1) (hNorm x)
  have hγ : (0 : R) < (4 : R) / (5 : R) :=
    OrderedField.div_pos (OrderedField.ofNat_pos (n := 4) (by decide)) h5pos
  have hrec := lemma_4_3_recovery P A (RangeSet G.eval) (δ := 0) (ε := ε) hγ hSREC' hNorm'
    xstar (G.eval zstar) ⟨zstar, rfl⟩ η
  refine OrderedField.le_trans hrec (P.prob_mono ?_)
  intro ω hω zhat hopt
  have hmin : IsApproxMinimizer (RangeSet G.eval) (A ω)
      (vecAdd (matVec (A ω) xstar) η) (G.eval zhat) ε := by
    refine ⟨⟨zhat, rfl⟩, ?_⟩
    intro x ⟨z, hGz⟩
    rw [← hGz]
    exact hopt z
  have hbound := hω (G.eval zhat) hmin
  rw [norm_sub_comm xstar (G.eval zstar), OrderedField.add_zero] at hbound
  have hconst := recovery_constants_four_fifths (a := norm (vecSub (G.eval zstar) xstar))
    (norm_nonneg η) hε (OrderedField.le_refl (0 : R))
  rw [OrderedField.mul_zero, OrderedField.add_zero, OrderedField.add_zero] at hconst
  exact OrderedField.le_trans hbound hconst

end TropicalSREC

end CSGM
