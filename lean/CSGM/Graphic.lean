/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
cross-area bridges from "Compressed Sensing using Generative Models" (Bora et al., ICML 2017).

This module formalizes **Theorem C (Graphic Hyperplane Arrangements & Acyclic
Orientations ↔ Pairwise-Comparison ReLU Layers & CSGM S-REC)**:
- Finite graphs `EdgeGraph k c` and their graphic hyperplane arrangements `graphicHyperplanes Γ`
  (`h_e(z) = z_u - z_v`).
- Theorem C.1 (`graphic_strict_cell_acyclic`): Every strict sign pattern realized by
  `z ∈ Rᵏ` defines an acyclic orientation of `Γ` (no directed cycle of length ≥ 1),
  connecting directly to Stanley's (1973) acyclic-orientation theorem `r(A_Γ) = |χ_Γ(-1)|`.
- Theorem C.2 (`graphic_arrangement_factorial_cover`): For ANY graph `Γ` on `k` vertices
  (regardless of edge count `c ≤ C(k, 2)`), ALL of `Rᵏ` is covered by at most `k!`
  closed sign cells via coordinate-sorting permutations (strictly beating Bora et al.'s
  `arrangementBound c k` for dense graphs such as `K_k`).
- Theorem C.3 (`graphic_layer_srec` & `theorem_C_graphic_recovery`): S-REC and exact `(6, 3, 2)`
  recovery for graphic-difference / total-variation ReLU generative layers with failure
  probability `≤ (k!)² · p_sub`.
-/
import CSGM.ReLU

namespace CSGM

/-- A finite graph on `k` vertices (`Fin k`) with `c` edges `e ↦ (u_e, v_e)`. -/
structure EdgeGraph (k c : Nat) where
  src : Fin c → Fin k
  dst : Fin c → Fin k

/-- Edge orientation induced by a sign pattern `s : Fin c → Bool`:
    `s e = true` directs `src e → dst e`; `s e = false` directs `dst e → src e`. -/
def orientedEdge {k c : Nat} (Γ : EdgeGraph k c) (s : Fin c → Bool) (u v : Fin k) : Prop :=
  ∃ e : Fin c, (s e = true ∧ Γ.src e = u ∧ Γ.dst e = v) ∨
               (s e = false ∧ Γ.dst e = u ∧ Γ.src e = v)

/-- Directed path of length `L` from `u` to `v` in the orientation `s`. -/
inductive OrientedPath {k c : Nat} (Γ : EdgeGraph k c) (s : Fin c → Bool) :
    Nat → Fin k → Fin k → Prop where
  | nil (u : Fin k) : OrientedPath Γ s 0 u u
  | step {L : Nat} {u w v : Fin k} :
      orientedEdge Γ s u w → OrientedPath Γ s L w v → OrientedPath Γ s (L + 1) u v

/-- An orientation `s` of `Γ` is acyclic if it has no directed cycle of length `L + 1 ≥ 1`. -/
def IsAcyclicOrientation {k c : Nat} (Γ : EdgeGraph k c) (s : Fin c → Bool) : Prop :=
  ∀ (L : Nat) (u : Fin k), ¬ OrientedPath Γ s (L + 1) u u

section GraphicArrangement

variable {R : Type} [OrderedField R]

/-- The graphic hyperplane `h_e(z) = z_{src e} - z_{dst e}` in `Rᵏ`. -/
def edgeFunctional {k : Nat} (u v : Fin k) : AffineFunc R k where
  w := fun j => (if j = u then (1 : R) else 0) - (if j = v then (1 : R) else 0)
  b := 0

theorem edgeFunctional_eval {k : Nat} (u v : Fin k) (z : Vec R k) :
    (edgeFunctional (R := R) u v).eval z = z u - z v := by
  unfold edgeFunctional AffineFunc.eval dot
  rw [OrderedField.add_zero]
  have hbasis : ∀ {m : Nat} (w : Fin m) (x : Vec R m),
      finSum (fun j : Fin m => (if j = w then (1 : R) else 0) * x j) = x w := by
    intro m
    induction m with
    | zero => intro w; exact Fin.elim0 w
    | succ p ihp =>
      intro w x
      unfold finSum; dsimp only
      by_cases hlast : w = Fin.last p
      · subst hlast
        rw [if_pos rfl, OrderedField.one_mul]
        have hpre : finSum (fun j : Fin p => (if j.castSucc = Fin.last p then (1 : R) else 0) * x j.castSucc) = 0 := by
          calc finSum (fun j : Fin p => (if j.castSucc = Fin.last p then (1 : R) else 0) * x j.castSucc)
              = finSum (fun _ : Fin p => (0 : R)) := finSum_congr fun j => by
                  have hne : j.castSucc ≠ Fin.last p := fun h => by
                    have : j.val = p := congrArg Fin.val h; omega
                  rw [if_neg hne, OrderedField.zero_mul]
            _ = 0 := finSum_zero p
        rw [hpre, OrderedField.zero_add]
      · have hlt : w.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp w.isLt) (fun h => hlast (Fin.ext h))
        let w' : Fin p := ⟨w.val, hlt⟩
        have hweq : w'.castSucc = w := Fin.ext rfl
        have hne_last : Fin.last p ≠ w := fun h => hlast h.symm
        rw [if_neg hne_last, OrderedField.zero_mul, OrderedField.add_zero]
        have hpre : finSum (fun j : Fin p => (if j.castSucc = w then (1 : R) else 0) * x j.castSucc)
            = finSum (fun j : Fin p => (if j = w' then (1 : R) else 0) * x j.castSucc) :=
          finSum_congr fun j => by
            have hiff : j.castSucc = w ↔ j = w' := by
              constructor
              · intro h
                have hv : j.val = w.val := congrArg Fin.val h
                exact Fin.ext hv
              · intro h; rw [← hweq, h]
            by_cases hj : j = w'
            · rw [if_pos (hiff.mpr hj), if_pos hj]
            · rw [if_neg (fun h => hj (hiff.mp h)), if_neg hj]
        rw [hpre, ihp w' (fun j => x j.castSucc), hweq]
  have hsplit : finSum (fun j : Fin k => ((if j = u then (1 : R) else 0) - (if j = v then (1 : R) else 0)) * z j)
      = finSum (fun j : Fin k => (if j = u then (1 : R) else 0) * z j)
        + -(finSum (fun j : Fin k => (if j = v then (1 : R) else 0) * z j)) := by
    have h1 : finSum (fun j : Fin k => ((if j = u then (1 : R) else 0) - (if j = v then (1 : R) else 0)) * z j)
        = finSum (fun j : Fin k => (if j = u then (1 : R) else 0) * z j
                                   + -((if j = v then (1 : R) else 0) * z j)) :=
      finSum_congr fun j => OrderedField.sub_mul _ _ _
    rw [h1, finSum_add]
    congr 1
    calc finSum (fun j : Fin k => -((if j = v then (1 : R) else 0) * z j))
        = finSum (fun j : Fin k => (-1 : R) * ((if j = v then (1 : R) else 0) * z j)) :=
            finSum_congr fun j => by rw [OrderedField.neg_mul, OrderedField.one_mul]
      _ = (-1 : R) * finSum (fun j : Fin k => (if j = v then (1 : R) else 0) * z j) := finSum_mul_left _ _
      _ = -(finSum (fun j : Fin k => (if j = v then (1 : R) else 0) * z j)) := by
            rw [OrderedField.neg_mul, OrderedField.one_mul]
  rw [hsplit, hbasis u z, hbasis v z]
  rfl

/-- The graphic hyperplane arrangement `A_Γ` of a graph `Γ` on `k` vertices. -/
def graphicHyperplanes {k c : Nat} (Γ : EdgeGraph k c) : Fin c → AffineFunc R k :=
  fun e => edgeFunctional (Γ.src e) (Γ.dst e)

/-- **Theorem C.1 (Acyclic-Orientation Bridge — Stanley 1973)**:
    Every strict sign pattern `s : Fin c → Bool` realized by some `z ∈ Rᵏ` in the graphic
    hyperplane arrangement `A_Γ` defines an **acyclic orientation** of `Γ`! -/
theorem graphic_strict_cell_acyclic {k c : Nat} (Γ : EdgeGraph k c)
    (s : Fin c → Bool) (z : Vec R k)
    (hstrict : inStrictCell (graphicHyperplanes (R := R) Γ) s z) :
    IsAcyclicOrientation Γ s := by
  have hedge_gt : ∀ u v : Fin k, orientedEdge Γ s u v → z v < z u := by
    intro u v ⟨e, hcase⟩
    rcases hcase with ⟨ht, hsrc, hdst⟩ | ⟨hf, hdst, hsrc⟩
    · have hpos := (hstrict e).1 ht
      unfold graphicHyperplanes at hpos
      rw [edgeFunctional_eval, hsrc, hdst] at hpos
      apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mp (OrderedField.le_of_lt hpos))
      intro heq
      rw [heq, OrderedField.sub_self] at hpos
      exact OrderedField.not_le_of_lt hpos (OrderedField.le_refl 0)
    · have hneg := (hstrict e).2 hf
      unfold graphicHyperplanes at hneg
      rw [edgeFunctional_eval, hsrc, hdst] at hneg
      have hpos : (0 : R) < z u - z v := by
        have hle := OrderedField.neg_nonneg (OrderedField.le_of_lt hneg)
        rw [OrderedField.neg_sub] at hle
        apply OrderedField.lt_of_le_of_ne hle
        intro heq
        have h0 : z v - z u = 0 := by
          rw [← OrderedField.neg_sub (z u) (z v), ← heq, OrderedField.neg_zero]
        rw [h0] at hneg
        exact OrderedField.not_le_of_lt hneg (OrderedField.le_refl 0)
      apply OrderedField.lt_of_le_of_ne (OrderedField.sub_nonneg.mp (OrderedField.le_of_lt hpos))
      intro heq
      rw [heq, OrderedField.sub_self] at hpos
      exact OrderedField.not_le_of_lt hpos (OrderedField.le_refl 0)
  have hpath_gt : ∀ {L : Nat} {u v : Fin k}, OrientedPath Γ s (L + 1) u v → z v < z u := by
    intro L
    induction L with
    | zero =>
      intro u v hp
      cases hp with
      | step he hnil =>
        cases hnil
        exact hedge_gt _ _ he
    | succ L' ih =>
      intro u v hp
      cases hp with
      | step he hrest =>
        exact OrderedField.lt_trans (ih hrest) (hedge_gt _ _ he)
  intro L u hcyc
  exact OrderedField.not_le_of_lt (hpath_gt hcyc) (OrderedField.le_refl (z u))

/-- Insert an element `a` at every position `0 .. xs.length` in a list `xs`. -/
def insertEverywhere {α : Type} (a : α) : List α → List (List α)
  | [] => [[a]]
  | x :: xs => (a :: x :: xs) :: (insertEverywhere a xs).map (x :: ·)

theorem insertEverywhere_length {α : Type} (a : α) (xs : List α) :
    (insertEverywhere a xs).length = xs.length + 1 := by
  induction xs with
  | nil => rfl
  | cons x tl ih =>
    simp only [insertEverywhere, List.length_cons, List.length_map, ih]

/-- Standard factorial `n!`. -/
def factorial : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * factorial n

/-- All permutations of a list `L`, of exact length `factorial L.length`. -/
def allPerms {α : Type} : List α → List (List α)
  | [] => [[]]
  | x :: xs => (allPerms xs).flatMap (insertEverywhere x)

theorem allPerms_length {α : Type} (L : List α) :
    (allPerms L).length = factorial L.length := by
  induction L with
  | nil => rfl
  | cons x tl ih =>
    unfold allPerms
    have hlen : ∀ p ∈ allPerms tl, (insertEverywhere x p).length = tl.length + 1 := by
      intro p hp
      rw [insertEverywhere_length]
      -- Prove every permutation in `allPerms tl` has length `tl.length`
      have hp_len : ∀ {β : Type} (l : List β) (q : List β), q ∈ allPerms l → q.length = l.length := by
        intro β l
        induction l with
        | nil =>
          intro q hq
          cases hq with
          | head => rfl
          | tail _ h => cases h
        | cons y ys ihy =>
          intro q hq
          obtain ⟨r, hr, hqr⟩ := List.mem_flatMap.mp hq
          have hins : ∀ (a : β) (s t : List β), t ∈ insertEverywhere a s → t.length = s.length + 1 := by
            intro a s
            induction s with
            | nil =>
              intro t ht
              cases ht with
              | head => rfl
              | tail _ h => cases h
            | cons z zs ihz =>
              intro t ht
              cases ht with
              | head => rfl
              | tail _ hmem =>
                obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hmem
                simp only [List.length_cons, ihz u hu]
          rw [hins y r q hqr, ihy r hr]
          rfl
      rw [hp_len tl p hp]
    -- `flatMap` of constant length `tl.length + 1` has length `(allPerms tl).length * (tl.length + 1)`
    have hflat : ∀ {β γ : Type} (l : List β) (f : β → List γ) (m : Nat),
        (∀ a ∈ l, (f a).length = m) → (l.flatMap f).length = l.length * m := by
      intro β γ l f m hf
      induction l with
      | nil => simp
      | cons a rest ihr =>
        simp only [List.flatMap_cons, List.length_append, List.length_cons]
        rw [hf a (List.Mem.head rest), ihr (fun b hb => hf b (List.Mem.tail a hb)), Nat.succ_mul]
        omega
    rw [hflat (allPerms tl) (insertEverywhere x) (tl.length + 1) hlen, ih, List.length_cons,
        Nat.mul_comm]
    rfl

/-- Insertion of `a` into a list `xs` sorted by key `key : α → R`. -/
noncomputable def insertSorted {α : Type} (key : α → R) (a : α) : List α → List α
  | [] => [a]
  | x :: xs => open Classical in if key a ≤ key x then a :: x :: xs else x :: insertSorted key a xs

theorem insertSorted_mem_insertEverywhere {α : Type} (key : α → R) (a : α) (xs : List α) :
    insertSorted key a xs ∈ insertEverywhere a xs := by
  induction xs with
  | nil => exact List.Mem.head _
  | cons x tl ih =>
    unfold insertSorted insertEverywhere
    split
    · exact List.Mem.head _
    · exact List.Mem.tail _ (List.mem_map_of_mem ih)

/-- Insertion sort of a list `L` by key `key : α → R`. -/
noncomputable def sortByKey {α : Type} (key : α → R) : List α → List α
  | [] => []
  | x :: xs => insertSorted key x (sortByKey key xs)

theorem sortByKey_mem_allPerms {α : Type} (key : α → R) (L : List α) :
    sortByKey key L ∈ allPerms L := by
  induction L with
  | nil => exact List.Mem.head _
  | cons x tl ih =>
    exact List.mem_flatMap.mpr ⟨sortByKey key tl, ih, insertSorted_mem_insertEverywhere key x _⟩

/-- `xs` is sorted in non-decreasing order of `key`. -/
def IsSortedBy {α : Type} (key : α → R) : List α → Prop
  | [] => True
  | x :: xs => (∀ y ∈ xs, key x ≤ key y) ∧ IsSortedBy key xs

theorem insertSorted_mem_iff {α : Type} (key : α → R) (a y : α) (xs : List α) :
    y ∈ insertSorted key a xs ↔ y = a ∨ y ∈ xs := by
  induction xs with
  | nil =>
    simp only [insertSorted, List.mem_singleton, List.not_mem_nil, or_false]
  | cons x tl ih =>
    unfold insertSorted
    split
    · simp only [List.mem_cons]
    · simp only [List.mem_cons, ih]
      constructor
      · rintro (rfl | rfl | h)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inl rfl
        · exact Or.inr (Or.inr h)
      · rintro (rfl | rfl | h)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inl rfl
        · exact Or.inr (Or.inr h)

theorem insertSorted_sorted {α : Type} (key : α → R) (a : α) (xs : List α)
    (hs : IsSortedBy key xs) : IsSortedBy key (insertSorted key a xs) := by
  induction xs with
  | nil => exact ⟨(fun _ h => by cases h), trivial⟩
  | cons x tl ih =>
    unfold insertSorted
    split
    · rename_i hle
      refine ⟨?_, hs⟩
      intro y hy
      cases hy with
      | head => exact hle
      | tail _ hm => exact OrderedField.le_trans hle (hs.1 y hm)
    · rename_i hnot
      have hxle : key x ≤ key a := by
        rcases OrderedField.le_total (key a) (key x) with h1 | h2
        · exact absurd h1 hnot
        · exact h2
      refine ⟨?_, ih hs.2⟩
      intro y hy
      rcases (insertSorted_mem_iff key a y tl).mp hy with rfl | hm
      · exact hxle
      · exact hs.1 y hm

theorem sortByKey_sorted {α : Type} (key : α → R) (L : List α) :
    IsSortedBy key (sortByKey key L) := by
  induction L with
  | nil => trivial
  | cons x tl ih => exact insertSorted_sorted key x (sortByKey key tl) ih

theorem sortByKey_mem_iff {α : Type} (key : α → R) (L : List α) (y : α) :
    y ∈ sortByKey key L ↔ y ∈ L := by
  induction L with
  | nil => simp [sortByKey]
  | cons x tl ih =>
    simp only [sortByKey, insertSorted_mem_iff, List.mem_cons, ih]

/-- Position (index) of element `a` in a list `L` (for `Fin k`). -/
def posInList {k : Nat} (a : Fin k) : List (Fin k) → Nat
  | [] => 0
  | x :: xs => if x = a then 0 else posInList a xs + 1

theorem key_le_of_pos_le {k : Nat} (key : Fin k → R) (L : List (Fin k))
    (hs : IsSortedBy key L) {u v : Fin k} (hu : u ∈ L) (hv : v ∈ L)
    (hpos : posInList u L ≤ posInList v L) : key u ≤ key v := by
  induction L with
  | nil => cases hu
  | cons x tl ih =>
    unfold posInList at hpos
    by_cases hxu : x = u
    · subst hxu
      cases hv with
      | head => exact OrderedField.le_refl _
      | tail _ hm => exact hs.1 v hm
    · rw [if_neg hxu] at hpos
      by_cases hxv : x = v
      · subst hxv; rw [if_pos rfl] at hpos; omega
      · rw [if_neg hxv] at hpos
        have hu' : u ∈ tl := by cases hu with | head => exact absurd rfl hxu | tail _ hm => exact hm
        have hv' : v ∈ tl := by cases hv with | head => exact absurd rfl hxv | tail _ hm => exact hm
        exact ih hs.2 hu' hv' (by omega)

/-- The canonical list `[0, 1, ..., k-1]` of all elements of `Fin k`. -/
def finList : (k : Nat) → List (Fin k)
  | 0 => []
  | n + 1 => (finList n).map Fin.castSucc ++ [Fin.last n]

theorem finList_length (k : Nat) : (finList k).length = k := by
  induction k with
  | zero => rfl
  | succ n ih => simp [finList, ih]

theorem mem_finList : ∀ {k : Nat} (i : Fin k), i ∈ finList k
  | 0, i => Fin.elim0 i
  | n + 1, i => by
    unfold finList
    by_cases hlast : i = Fin.last n
    · subst hlast; exact List.mem_append_right _ (List.Mem.head _)
    · have hlt : i.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hlast (Fin.ext h))
      have hieq : (⟨i.val, hlt⟩ : Fin n).castSucc = i := Fin.ext rfl
      rw [← hieq]
      exact List.mem_append_left _ (List.mem_map_of_mem (mem_finList ⟨i.val, hlt⟩))

/-- Sign pattern induced by an ordering `π : List (Fin k)` on `Γ`:
    `true` if `pos(dst e) ≤ pos(src e)` (meaning `z_{src e} ≥ z_{dst e}`), else `false`. -/
def orderSign {k c : Nat} (Γ : EdgeGraph k c) (π : List (Fin k)) : Fin c → Bool :=
  fun e => decide (posInList (Γ.dst e) π ≤ posInList (Γ.src e) π)

/-- **Theorem C.2 (Unconditional Factorial Cover for Graphic Arrangements)**:
    For ANY graph `Γ` on `k` vertices with ANY number `c` of edges (e.g., `K_k` with `c = C(k, 2)`),
    ALL of `Rᵏ` is covered by at most `k!` closed sign cells of `graphicHyperplanes Γ`! -/
theorem graphic_arrangement_factorial_cover {k c : Nat} (Γ : EdgeGraph k c) :
    ∃ patterns : List (Fin c → Bool),
      patterns.length ≤ factorial k ∧
      ∀ z : Vec R k, ∃ s ∈ patterns, inClosedCell (graphicHyperplanes (R := R) Γ) s z := by
  let allP := allPerms (finList k)
  refine ⟨allP.map (orderSign Γ), ?_, ?_⟩
  · rw [List.length_map, allPerms_length, finList_length]
    exact Nat.le_refl _
  · intro z
    let π := sortByKey z (finList k)
    have hmem : π ∈ allP := sortByKey_mem_allPerms z (finList k)
    have hsort : IsSortedBy z π := sortByKey_sorted z (finList k)
    refine ⟨orderSign Γ π, List.mem_map_of_mem hmem, ?_⟩
    intro e
    unfold graphicHyperplanes
    rw [edgeFunctional_eval]
    have hsrc : Γ.src e ∈ π := (sortByKey_mem_iff z (finList k) (Γ.src e)).mpr (mem_finList _)
    have hdst : Γ.dst e ∈ π := (sortByKey_mem_iff z (finList k) (Γ.dst e)).mpr (mem_finList _)
    unfold orderSign
    constructor
    · intro ht
      have hpos : posInList (Γ.dst e) π ≤ posInList (Γ.src e) π := of_decide_eq_true ht
      exact OrderedField.sub_nonneg.mpr (key_le_of_pos_le z π hsort hdst hsrc hpos)
    · intro hf
      have hnot : ¬ (posInList (Γ.dst e) π ≤ posInList (Γ.src e) π) := of_decide_eq_false hf
      have hpos : posInList (Γ.src e) π ≤ posInList (Γ.dst e) π := by omega
      have hle := key_le_of_pos_le z π hsort hsrc hdst hpos
      have hsub := OrderedField.sub_le_sub_right hle (z (Γ.dst e))
      rw [OrderedField.sub_self] at hsub
      exact hsub

/-- A graphic-difference / total-variation piecewise-linear generative layer:
    computes pairwise differences `z_{src e} - z_{dst e}` along graph `Γ`, applies
    2-piece piecewise-linear activations `σ_e` (e.g., ReLU / LeakyReLU), and projects
    linearly via `W_out : Mat R n c` + bias `b_out`. -/
structure GraphicLayer (R : Type) [OrderedField R] (k c n : Nat) where
  graph : EdgeGraph k c
  act : Fin c → PiecewiseLinear2 R
  kink_zero : ∀ e : Fin c, (act e).kink = 0
  W_out : Mat R n c
  b_out : Vec R n

noncomputable def GraphicLayer.eval {k c n : Nat} (G : GraphicLayer R k c n) (z : Vec R k) : Vec R n :=
  vecAdd (matVec G.W_out (fun e => (G.act e).eval (z (G.graph.src e) - z (G.graph.dst e)))) G.b_out

/-- **Theorem C.3 (Graphic-Layer Union of `≤ k!` Affine Subspaces)**:
    Any graphic-difference piecewise-linear generator `G : GraphicLayer R k c n`
    (with ANY number of edges `c`, e.g., complete graph `K_k`) is covered on ALL of `Rᵏ`
    by at most `k!` affine `k`-subspaces! -/
theorem graphic_layer_piecewise_affine {k c n : Nat} (G : GraphicLayer R k c n) :
    ∃ pieces : List (AffineMap R k n),
      pieces.length ≤ factorial k ∧
      ∀ z : Vec R k, ∃ F ∈ pieces, G.eval z = F.eval z := by
  obtain ⟨patterns, hplen, hpcov⟩ := graphic_arrangement_factorial_cover (R := R) G.graph
  let U : AffineMap R k c :=
    { M := fun e => (edgeFunctional (G.graph.src e) (G.graph.dst e)).w
      b := vecZero c }
  let pieceOf : (Fin c → Bool) → AffineMap R k n := fun s =>
    composeAffine G.W_out G.b_out (branchAffineMap U G.act s)
  refine ⟨patterns.map pieceOf, ?_, ?_⟩
  · rw [List.length_map]; exact hplen
  · intro z
    obtain ⟨s, hs_mem, hs_cell⟩ := hpcov z
    refine ⟨pieceOf s, List.mem_map_of_mem hs_mem, ?_⟩
    dsimp only [pieceOf]
    rw [composeAffine_eval]
    unfold GraphicLayer.eval
    congr 1
    congr 1
    have hU : ∀ e : Fin c, U.eval z e = z (G.graph.src e) - z (G.graph.dst e) := by
      intro e
      have he := edgeFunctional_eval (R := R) (G.graph.src e) (G.graph.dst e) z
      exact he
    have hcell' : inClosedCell (fun e : Fin c => ⟨U.M e, U.b e - (G.act e).kink⟩) s z := by
      intro e
      have heq : (⟨U.M e, U.b e - (G.act e).kink⟩ : AffineFunc R k).eval z
          = (graphicHyperplanes (R := R) G.graph e).eval z := by
        unfold AffineFunc.eval graphicHyperplanes U vecZero
        dsimp only
        rw [G.kink_zero e, OrderedField.sub_zero]
        rfl
      rw [heq]
      exact hs_cell e
    have hbr := branchAffineMap_eval U G.act s z hcell'
    rw [← hbr]
    funext e
    rw [hU e]

end GraphicArrangement

section GraphicSREC

variable {R : Type} [SqrtField R]

/-- **Theorem C.4 (Graphic-Layer S-REC via Acyclic Orientations / Permutations)**:
    Under `HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub`, any graphic-difference
    piecewise-linear generator `G : GraphicLayer R k c n` satisfies `S-REC(G(Rᵏ), 1 - α, 0)`
    with probability at least `1 - (k!)² · p_sub` (independent of edge count `c`!). -/
theorem theorem_C_graphic_srec {Ω : Type} {m n k c : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : GraphicLayer R k c n) {α p_sub : R}
    (hp_nonneg : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub) :
    1 - ofNat R (factorial k * factorial k) * p_sub
      ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) (1 - α) 0) := by
  obtain ⟨pieces, hlen, hcov⟩ := graphic_layer_piecewise_affine G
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
  have hNN_le : N * N ≤ factorial k * factorial k := Nat.mul_le_mul hlen hlen
  have hprob_le : 1 - ofNat R (factorial k * factorial k) * p_sub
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

/-- **Theorem C.5 (End-to-End Graphic-Layer Recovery with Exact Constants `6, 3, 2`)**:
    Wires `theorem_C_graphic_srec` (at `α = 1/5`, so `γ = 4/5`) into Lemma 4.3. -/
theorem theorem_C_graphic_recovery {Ω : Type} {m n k c : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : GraphicLayer R k c n) {ε p_sub p_norm : R}
    (hε : (0 : R) ≤ ε) (hp_sub : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) ((1 : R) / (5 : R)) p_sub)
    (hNorm : HasNormUpperBound P A p_norm)
    (xstar : Vec R n) (zstar : Vec R k) (η : Vec R m) :
    let B := factorial k * factorial k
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
  have hSREC := theorem_C_graphic_srec P A G hp_sub hOSE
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

end GraphicSREC

end CSGM
