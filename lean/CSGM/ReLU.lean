/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module formalizes the entire piecewise-linear / ReLU neural network theory:
- 2-piece continuous piecewise-linear activations (`PiecewiseLinear2`, with `relu` & `leakyRelu`)
- `d`-layer piecewise-linear neural networks (`PLNet`) with at most `c` nodes per layer
- Union of Affine Subspaces Theorem (`plnet_piecewise_affine`):
  `G(Rᵏ)` is covered by at most `(arrangementBound c k)^d ≤ (c + 1)^{kd}` affine `k`-subspaces
- Pairwise Difference Subspace Covering (`affineMap_diff_inSpan`):
  every `F₁(z₁) - F₂(z₂)` lies in a linear subspace of dimension `≤ 2k + 1`
- Lemma 4.2 (deterministic & probabilistic): S-REC(G(Rᵏ), 1 - α, 0) via OSE + union bound
- Theorem 1.1: Main recovery guarantee for ReLU / piecewise-linear networks (exact constants 6, 3, 2)
-/
import CSGM.Hyperplane
import CSGM.Recovery

namespace CSGM

section PiecewiseLinearActivations

variable {R : Type} [OrderedField R]

/-- A continuous 2-piece piecewise-linear scalar activation with kink at `kink`.
    For `x ≥ kink`: `slopePos * (x - kink) + valAtKink`.
    For `x ≤ kink`: `slopeNeg * (x - kink) + valAtKink`.
    Both branches agree at `x = kink` (giving `valAtKink`). -/
structure PiecewiseLinear2 (R : Type) [OrderedField R] where
  slopePos : R
  slopeNeg : R
  kink : R
  valAtKink : R

/-- Evaluation of a 2-piece continuous piecewise-linear activation. -/
noncomputable def PiecewiseLinear2.eval (σ : PiecewiseLinear2 R) (x : R) : R :=
  open Classical in
  if σ.kink ≤ x then σ.slopePos * (x - σ.kink) + σ.valAtKink
  else σ.slopeNeg * (x - σ.kink) + σ.valAtKink

/-- Standard ReLU activation: `ReLU(x) = max(0, x)`. -/
def PiecewiseLinear2.relu : PiecewiseLinear2 R where
  slopePos := 1
  slopeNeg := 0
  kink := 0
  valAtKink := 0

/-- Standard LeakyReLU activation with negative slope `a`. -/
def PiecewiseLinear2.leakyRelu (a : R) : PiecewiseLinear2 R where
  slopePos := 1
  slopeNeg := a
  kink := 0
  valAtKink := 0

theorem PiecewiseLinear2.eval_of_ge (σ : PiecewiseLinear2 R) {x : R}
    (h : (0 : R) ≤ x - σ.kink) :
    σ.eval x = σ.slopePos * (x - σ.kink) + σ.valAtKink := by
  unfold PiecewiseLinear2.eval
  rw [if_pos (OrderedField.sub_nonneg.mp h)]

theorem PiecewiseLinear2.eval_of_le (σ : PiecewiseLinear2 R) {x : R}
    (h : x - σ.kink ≤ 0) :
    σ.eval x = σ.slopeNeg * (x - σ.kink) + σ.valAtKink := by
  unfold PiecewiseLinear2.eval
  by_cases hge : σ.kink ≤ x
  · rw [if_pos hge]
    have h0 : x - σ.kink = 0 := OrderedField.le_antisymm h (OrderedField.sub_nonneg.mpr hge)
    rw [h0, OrderedField.mul_zero, OrderedField.mul_zero]
  · rw [if_neg hge]

/-- Selected slope for sign `b : Bool`. -/
def PiecewiseLinear2.branchSlope (σ : PiecewiseLinear2 R) (b : Bool) : R :=
  if b then σ.slopePos else σ.slopeNeg

theorem PiecewiseLinear2.eval_branch (σ : PiecewiseLinear2 R) (b : Bool) {x : R}
    (h : (b = true → (0 : R) ≤ x - σ.kink) ∧ (b = false → x - σ.kink ≤ 0)) :
    σ.eval x = σ.branchSlope b * (x - σ.kink) + σ.valAtKink := by
  cases b with
  | true => exact σ.eval_of_ge (h.1 rfl)
  | false => exact σ.eval_of_le (h.2 rfl)

end PiecewiseLinearActivations

section AffineMapsAndPLNet

variable {R : Type} [OrderedField R]

/-- An affine map `F(z) = M z + b` from `Rᵏ` to `Rⁿ`. -/
structure AffineMap (R : Type) [OrderedField R] (k n : Nat) where
  M : Mat R n k
  b : Vec R n

def AffineMap.eval {k n : Nat} (F : AffineMap R k n) (z : Vec R k) : Vec R n :=
  vecAdd (matVec F.M z) F.b

/-- Identity affine map `z ↦ z` on `Rᵏ`. -/
def AffineMap.id (k : Nat) : AffineMap R k k where
  M := fun i j => if i = j then 1 else 0
  b := vecZero k

theorem AffineMap.eval_id {k : Nat} (z : Vec R k) :
    (AffineMap.id (R := R) k).eval z = z := by
  funext i
  unfold AffineMap.eval AffineMap.id vecAdd vecZero matVec dot
  rw [OrderedField.add_zero]
  -- Show `finSum (fun j => (if i = j then 1 else 0) * z j) = z i`
  have hsum : ∀ {m : Nat} (i : Fin m) (z : Vec R m),
      finSum (fun j : Fin m => (if i = j then (1 : R) else 0) * z j) = z i := by
    intro m
    induction m with
    | zero => intro i; exact Fin.elim0 i
    | succ p ihp =>
      intro i z
      unfold finSum
      dsimp only
      by_cases hlast : i = Fin.last p
      · subst hlast
        rw [if_pos rfl, OrderedField.one_mul]
        have hpre : finSum (fun j : Fin p => (if Fin.last p = j.castSucc then (1 : R) else 0) * z j.castSucc) = 0 := by
          calc finSum (fun j : Fin p => (if Fin.last p = j.castSucc then (1 : R) else 0) * z j.castSucc)
              = finSum (fun _ : Fin p => (0 : R)) := finSum_congr fun j => by
                  have hne : Fin.last p ≠ j.castSucc := fun heq => by
                    have hval : p = j.val := congrArg Fin.val heq
                    omega
                  rw [if_neg hne, OrderedField.zero_mul]
            _ = 0 := finSum_zero p
        rw [hpre, OrderedField.zero_add]
      · have hlt : i.val < p := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hlast (Fin.ext h))
        let i' : Fin p := ⟨i.val, hlt⟩
        have hieq : i'.castSucc = i := Fin.ext rfl
        rw [if_neg hlast, OrderedField.zero_mul, OrderedField.add_zero]
        have hpre : finSum (fun j : Fin p => (if i = j.castSucc then (1 : R) else 0) * z j.castSucc)
            = finSum (fun j : Fin p => (if i' = j then (1 : R) else 0) * z j.castSucc) :=
          finSum_congr fun j => by
            have hiff : i = j.castSucc ↔ i' = j := by
              constructor
              · intro h
                have hv : i.val = j.val := congrArg Fin.val h
                exact Fin.ext hv
              · intro h; rw [← hieq, h]
            by_cases hj : i' = j
            · rw [if_pos (hiff.mpr hj), if_pos hj]
            · rw [if_neg (fun h => hj (hiff.mp h)), if_neg hj]
        rw [hpre, ihp i' (fun j => z j.castSucc), hieq]
  exact hsum i z

/-- Matrix multiplication `(W * M)ᵢⱼ = ∑ᵣ Wᵢᵣ Mᵣⱼ`. -/
def matMul {m mid k : Nat} (W : Mat R m mid) (M : Mat R mid k) : Mat R m k :=
  fun i j => finSum (fun r : Fin mid => W i r * M r j)

/-- Associativity of matrix-matrix-vector multiplication: `W (M z) = (W M) z`. -/
theorem matVec_matMul {m mid k : Nat} (W : Mat R m mid) (M : Mat R mid k) (z : Vec R k) :
    matVec W (matVec M z) = matVec (matMul W M) z := by
  funext i
  unfold matVec matMul dot
  -- Show `∑_r W i r * (∑_j M r j * z j) = ∑_j (∑_r W i r * M r j) * z j`
  have hswap : ∀ {p q : Nat} (f : Fin p → Fin q → R),
      finSum (fun r : Fin p => finSum (fun j : Fin q => f r j))
        = finSum (fun j : Fin q => finSum (fun r : Fin p => f r j)) := by
    intro p
    induction p with
    | zero =>
      intro q f
      show (0 : R) = finSum (fun _ : Fin q => (0 : R))
      exact (finSum_zero q).symm
    | succ p' ihp =>
      intro q f
      show finSum (fun r : Fin p' => finSum (fun j : Fin q => f r.castSucc j))
           + finSum (fun j : Fin q => f (Fin.last p') j)
        = finSum (fun j : Fin q => finSum (fun r : Fin p' => f r.castSucc j) + f (Fin.last p') j)
      rw [finSum_add, ihp (fun r j => f r.castSucc j)]
  calc finSum (fun r : Fin mid => W i r * finSum (fun j : Fin k => M r j * z j))
      = finSum (fun r : Fin mid => finSum (fun j : Fin k => W i r * (M r j * z j))) :=
          finSum_congr fun r => (finSum_mul_left (W i r) _).symm
    _ = finSum (fun j : Fin k => finSum (fun r : Fin mid => W i r * (M r j * z j))) :=
          hswap (fun r j => W i r * (M r j * z j))
    _ = finSum (fun j : Fin k => finSum (fun r : Fin mid => (W i r * M r j) * z j)) :=
          finSum_congr fun j => finSum_congr fun r => (OrderedField.mul_assoc _ _ _).symm
    _ = finSum (fun j : Fin k => finSum (fun r : Fin mid => W i r * M r j) * z j) :=
          finSum_congr fun j => finSum_mul_right _ (z j)

/-- Composition of an affine layer `(W, b)` with an affine map `F`: `z ↦ W (F z) + b`. -/
def composeAffine {k mid out : Nat} (W : Mat R out mid) (b : Vec R out)
    (F : AffineMap R k mid) : AffineMap R k out where
  M := matMul W F.M
  b := vecAdd (matVec W F.b) b

theorem composeAffine_eval {k mid out : Nat} (W : Mat R out mid) (b : Vec R out)
    (F : AffineMap R k mid) (z : Vec R k) :
    (composeAffine W b F).eval z = vecAdd (matVec W (F.eval z)) b := by
  unfold composeAffine AffineMap.eval
  rw [matVec_add, matVec_matMul, vecAdd_assoc]

/-- Given a pre-activation affine map `U : AffineMap R k out`, activations `σ`, and sign pattern `s`,
    construct the affine map corresponding to branch `s`. -/
def branchAffineMap {k out : Nat} (U : AffineMap R k out)
    (σ : Fin out → PiecewiseLinear2 R) (s : Fin out → Bool) : AffineMap R k out where
  M := fun i j => (σ i).branchSlope (s i) * U.M i j
  b := fun i => (σ i).branchSlope (s i) * (U.b i - (σ i).kink) + (σ i).valAtKink

theorem branchAffineMap_eval {k out : Nat} (U : AffineMap R k out)
    (σ : Fin out → PiecewiseLinear2 R) (s : Fin out → Bool) (z : Vec R k)
    (hcell : inClosedCell (fun i : Fin out => ⟨U.M i, U.b i - (σ i).kink⟩) s z) :
    (fun i : Fin out => (σ i).eval (U.eval z i)) = (branchAffineMap U σ s).eval z := by
  funext i
  have hsub : U.eval z i - (σ i).kink = (⟨U.M i, U.b i - (σ i).kink⟩ : AffineFunc R k).eval z := by
    unfold AffineMap.eval AffineFunc.eval vecAdd matVec
    show (dot (U.M i) z + U.b i) + -((σ i).kink) = dot (U.M i) z + (U.b i + -((σ i).kink))
    exact OrderedField.add_assoc _ _ _
  have hhi := hcell i
  rw [← hsub] at hhi
  rw [(σ i).eval_branch (s i) hhi, hsub]
  unfold branchAffineMap AffineMap.eval AffineFunc.eval vecAdd matVec dot
  dsimp only
  rw [OrderedField.left_distrib, ← finSum_mul_left, OrderedField.add_assoc]
  congr 1
  congr 1
  funext j
  exact (OrderedField.mul_assoc _ _ _).symm

/-- Inductive representation of a `d`-layer neural network with at most `c` nodes per layer
    and 2-piece continuous piecewise-linear activations (e.g., ReLU, LeakyReLU).
    Notice: NO bound on weight magnitudes is assumed (matching Lemma 4.2). -/
inductive PLNet (R : Type) [OrderedField R] (c : Nat) : Nat → Nat → Nat → Type where
  | id (k : Nat) : PLNet R c 0 k k
  | layer {d k mid out : Nat}
      (prev : PLNet R c d k mid)
      (W : Mat R out mid) (b : Vec R out)
      (σ : Fin out → PiecewiseLinear2 R)
      (hout : out ≤ c) :
      PLNet R c (d + 1) k out

/-- Evaluation of a `d`-layer piecewise-linear neural network. -/
noncomputable def PLNet.eval {c d k n : Nat} : PLNet R c d k n → Vec R k → Vec R n
  | .id _ => fun z => z
  | .layer prev W b σ _ => fun z i => (σ i).eval (vecAdd (matVec W (prev.eval z)) b i)

/-- Length bound for `List.flatMap`. -/
theorem list_length_flatMap_le {α β : Type} (l : List α) (f : α → List β) (B : Nat)
    (hf : ∀ a ∈ l, (f a).length ≤ B) :
    (l.flatMap f).length ≤ l.length * B := by
  induction l with
  | nil => simp
  | cons a tl ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have ha := hf a (List.Mem.head tl)
    have htl := ih (fun x hx => hf x (List.Mem.tail a hx))
    have hmul : (tl.length + 1) * B = tl.length * B + B := Nat.succ_mul tl.length B
    omega

/-- **Piecewise-Affine Decomposition Theorem (Union of `k`-Subspaces)** (Lemma 4.2, p. 17):
    Any `d`-layer piecewise-linear neural network `G : Rᵏ → Rⁿ` with at most `c` nodes per layer
    and 2-piece continuous piecewise-linear activations (such as ReLU / LeakyReLU) is covered
    by at most `(arrangementBound c k)^d` affine maps `F : Rᵏ → Rⁿ` (hence at most `(c + 1)^{kd}`
    affine `k`-dimensional subspaces of `Rⁿ`). -/
theorem plnet_piecewise_affine {c d k n : Nat} (G : PLNet R c d k n) :
    ∃ pieces : List (AffineMap R k n),
      pieces.length ≤ (arrangementBound c k) ^ d ∧
      ∀ z : Vec R k, ∃ F ∈ pieces, G.eval z = F.eval z := by
  induction G with
  | id k =>
    refine ⟨[AffineMap.id k], Nat.le_refl 1, ?_⟩
    intro z
    exact ⟨AffineMap.id k, List.Mem.head _, (AffineMap.eval_id z).symm⟩
  | @layer d k mid out prev W b σ hout ih =>
    obtain ⟨prevPieces, hprevLen, hprevCov⟩ := ih
    -- For each `F ∈ prevPieces`, apply Lemma 8.3 to the `out` hyperplanes of layer `d + 1`
    have hbranch : ∀ F : AffineMap R k mid,
        ∃ nextList : List (AffineMap R k out),
          nextList.length ≤ arrangementBound c k ∧
          ∀ z : Vec R k, ∃ F' ∈ nextList,
            (fun i : Fin out => (σ i).eval (vecAdd (matVec W (F.eval z)) b i)) = F'.eval z := by
      intro F
      let U := composeAffine W b F
      let H : Fin out → AffineFunc R k := fun i => ⟨U.M i, U.b i - (σ i).kink⟩
      obtain ⟨patterns, hplen, hpcov⟩ := lemma_8_3_hyperplane_arrangement out k H
      refine ⟨patterns.map (branchAffineMap U σ), ?_, ?_⟩
      · rw [List.length_map]
        exact Nat.le_trans hplen (arrangementBound_mono_left hout k)
      · intro z
        obtain ⟨s, hs_mem, hs_cell⟩ := hpcov z
        refine ⟨branchAffineMap U σ s, List.mem_map_of_mem hs_mem, ?_⟩
        have hcomp : vecAdd (matVec W (F.eval z)) b = U.eval z := (composeAffine_eval W b F z).symm
        rw [hcomp]
        exact branchAffineMap_eval U σ s z hs_cell
    let expand : AffineMap R k mid → List (AffineMap R k out) :=
      fun F => Classical.choose (hbranch F)
    refine ⟨prevPieces.flatMap expand, ?_, ?_⟩
    · have hlen := list_length_flatMap_le prevPieces expand (arrangementBound c k)
        (fun F _ => (Classical.choose_spec (hbranch F)).1)
      have hpow : prevPieces.length * arrangementBound c k ≤ (arrangementBound c k) ^ (d + 1) := by
        rw [Nat.pow_succ]
        exact Nat.mul_le_mul_right (arrangementBound c k) hprevLen
      exact Nat.le_trans hlen hpow
    · intro z
      obtain ⟨F, hF_mem, hF_eq⟩ := hprevCov z
      obtain ⟨F', hF'_mem, hF'_eq⟩ := (Classical.choose_spec (hbranch F)).2 z
      refine ⟨F', List.mem_flatMap.mpr ⟨F, hF_mem, hF'_mem⟩, ?_⟩
      show (fun i : Fin out => (σ i).eval (vecAdd (matVec W (prev.eval z)) b i)) = F'.eval z
      rw [hF_eq]
      exact hF'_eq

/-- Corollary: the number of affine `k`-subspaces covering a `d`-layer network is `≤ (c + 1)^{kd}`. -/
theorem arrangementBound_pow_le (c k d : Nat) :
    (arrangementBound c k) ^ d ≤ (c + 1) ^ (k * d) := by
  rw [Nat.pow_mul]
  exact Nat.pow_le_pow_left (arrangementBound_le_pow c k) d

/-- The `(2k + 1)` spanning vectors for the difference subspace `F₁(Rᵏ) - F₂(Rᵏ)`. -/
def diffBasis {k n : Nat} (F₁ F₂ : AffineMap R k n) : Fin (2 * k + 1) → Vec R n :=
  fun r =>
    if h1 : r.val < k then fun j => F₁.M j ⟨r.val, h1⟩
    else if h2 : r.val < 2 * k then fun j => F₂.M j ⟨r.val - k, by omega⟩
    else vecSub F₁.b F₂.b

end AffineMapsAndPLNet

section Lemma42AndTheorem11

variable {R : Type} [SqrtField R]

/-- **Pairwise Difference Subspace Lemma**:
    For ANY two affine maps `F₁, F₂ : Rᵏ → Rⁿ` and ANY `z₁, z₂ ∈ Rᵏ`, the difference
    `F₁(z₁) - F₂(z₂)` lies in `inSpan (diffBasis F₁ F₂)` (a linear subspace of dim `≤ 2k + 1`). -/
theorem affineMap_diff_inSpan {k n : Nat} (F₁ F₂ : AffineMap R k n)
    (z₁ z₂ : Vec R k) :
    inSpan (diffBasis F₁ F₂) (vecSub (F₁.eval z₁) (F₂.eval z₂)) := by
  let coeffs : Fin (2 * k + 1) → R := fun r =>
    if h1 : r.val < k then z₁ ⟨r.val, h1⟩
    else if h2 : r.val < 2 * k then -(z₂ ⟨r.val - k, by omega⟩)
    else 1
  refine ⟨coeffs, ?_⟩
  intro j
  -- Helper: split `finSum` over `Fin (a + b)` into `Fin a` + `Fin b`
  have hsplit : ∀ {a b : Nat} (f : Fin (a + b) → R),
      finSum f = finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a b)⟩)
                 + finSum (fun i : Fin b => f ⟨a + i.val, Nat.add_lt_add_left i.isLt a⟩) := by
    intro a b
    induction b with
    | zero =>
      intro f
      show finSum f = finSum (fun i : Fin a => f ⟨i.val, i.isLt⟩) + (0 : R)
      rw [OrderedField.add_zero]
      exact finSum_congr fun i => rfl
    | succ b' ihb =>
      intro f
      show finSum (fun i : Fin (a + b') => f i.castSucc) + f (Fin.last (a + b'))
        = finSum (fun i : Fin a => f ⟨i.val, _⟩)
          + (finSum (fun i : Fin b' => f ⟨a + i.val, _⟩) + f ⟨a + b', _⟩)
      rw [ihb (fun i : Fin (a + b') => f i.castSucc), OrderedField.add_assoc]
      congr 1
  -- Split `Fin (2 * k + 1)` into `Fin (2 * k)` + last entry `2 * k`
  show (dot (F₁.M j) z₁ + F₁.b j) + -(dot (F₂.M j) z₂ + F₂.b j)
      = finSum (fun r : Fin (2 * k) => coeffs r.castSucc * diffBasis F₁ F₂ r.castSucc j)
        + coeffs (Fin.last (2 * k)) * diffBasis F₁ F₂ (Fin.last (2 * k)) j
  have hlast : coeffs (Fin.last (2 * k)) * diffBasis F₁ F₂ (Fin.last (2 * k)) j
      = F₁.b j - F₂.b j := by
    dsimp only [coeffs, diffBasis]
    have h1 : ¬ ((Fin.last (2 * k)).val < k) := by show ¬ (2 * k < k); omega
    have h2 : ¬ ((Fin.last (2 * k)).val < 2 * k) := by show ¬ (2 * k < 2 * k); omega
    rw [dif_neg h1, dif_neg h2, dif_neg h1, dif_neg h2, OrderedField.one_mul]
    rfl
  rw [hlast]
  -- Split `Fin (2 * k)` = `Fin (k + k)` into first `k` and second `k`
  have h2k : 2 * k = k + k := by omega
  have hcast_sum : ∀ {a b : Nat} (hab : a = b) (f : Fin a → R),
      finSum f = finSum (fun r : Fin b => f ⟨r.val, hab ▸ r.isLt⟩) := by
    intro a b hab f
    subst hab
    exact finSum_congr fun _ => rfl
  have hsum2k : finSum (fun r : Fin (2 * k) => coeffs r.castSucc * diffBasis F₁ F₂ r.castSucc j)
      = dot (F₁.M j) z₁ + -(dot (F₂.M j) z₂) := by
    have hcast : finSum (fun r : Fin (2 * k) => coeffs r.castSucc * diffBasis F₁ F₂ r.castSucc j)
        = finSum (fun r : Fin (k + k) =>
            let r' : Fin (2 * k + 1) := ⟨r.val, by omega⟩
            coeffs r' * diffBasis F₁ F₂ r' j) := by
      rw [hcast_sum h2k]
      exact finSum_congr fun r => rfl
    rw [hcast, hsplit]
    congr 1
    · unfold dot
      apply finSum_congr
      intro i
      dsimp only [coeffs, diffBasis]
      rw [dif_pos i.isLt, dif_pos i.isLt, OrderedField.mul_comm]
    · unfold dot
      have hneg : finSum (fun i : Fin k => -(F₂.M j i * z₂ i)) = -(finSum (fun i : Fin k => F₂.M j i * z₂ i)) := by
        calc finSum (fun i : Fin k => -(F₂.M j i * z₂ i))
            = finSum (fun i : Fin k => (-1 : R) * (F₂.M j i * z₂ i)) :=
                finSum_congr fun i => by rw [OrderedField.neg_mul, OrderedField.one_mul]
          _ = (-1 : R) * finSum (fun i : Fin k => F₂.M j i * z₂ i) := finSum_mul_left _ _
          _ = -(finSum (fun i : Fin k => F₂.M j i * z₂ i)) := by
                rw [OrderedField.neg_mul, OrderedField.one_mul]
      rw [← hneg]
      apply finSum_congr
      intro i
      dsimp only [coeffs, diffBasis]
      have hnot1 : ¬ (k + i.val < k) := by omega
      have hlt2 : k + i.val < 2 * k := by omega
      rw [dif_neg hnot1, dif_pos hlt2, dif_neg hnot1, dif_pos hlt2]
      have heq : (⟨k + i.val - k, by omega⟩ : Fin k) = i :=
        Fin.ext (show k + i.val - k = i.val by omega)
      rw [heq, OrderedField.neg_mul, OrderedField.mul_comm]
  rw [hsum2k]
  rw [OrderedField.neg_add]
  show (dot (F₁.M j) z₁ + F₁.b j) + (-(dot (F₂.M j) z₂) + -(F₂.b j))
      = (dot (F₁.M j) z₁ + -(dot (F₂.M j) z₂)) + (F₁.b j + -(F₂.b j))
  calc (dot (F₁.M j) z₁ + F₁.b j) + (-(dot (F₂.M j) z₂) + -(F₂.b j))
      = dot (F₁.M j) z₁ + (F₁.b j + (-(dot (F₂.M j) z₂) + -(F₂.b j))) := OrderedField.add_assoc _ _ _
    _ = dot (F₁.M j) z₁ + ((F₁.b j + -(dot (F₂.M j) z₂)) + -(F₂.b j)) := by
          rw [← OrderedField.add_assoc (F₁.b j)]
    _ = dot (F₁.M j) z₁ + ((-(dot (F₂.M j) z₂) + F₁.b j) + -(F₂.b j)) := by
          rw [OrderedField.add_comm (F₁.b j) (-(dot (F₂.M j) z₂))]
    _ = dot (F₁.M j) z₁ + (-(dot (F₂.M j) z₂) + (F₁.b j + -(F₂.b j))) := by
          rw [OrderedField.add_assoc (-(dot (F₂.M j) z₂))]
    _ = (dot (F₁.M j) z₁ + -(dot (F₂.M j) z₂)) + (F₁.b j + -(F₂.b j)) :=
          (OrderedField.add_assoc _ _ _).symm

/-- Full range `G(Rᵏ) = {x ∈ Rⁿ | ∃ z ∈ Rᵏ, G(z) = x}`. -/
def RangeSet {k n : Nat} (G : Vec R k → Vec R n) : Vec R n → Prop :=
  fun x => ∃ z : Vec R k, G z = x

/-- **Deterministic Lemma 4.2 (Union-of-Subspaces S-REC)**:
    If `G : Rᵏ → Rⁿ` is covered by a finite list `pieces` of affine maps `Rᵏ → Rⁿ`,
    and `A` embeds every pairwise difference subspace `diffBasis F₁ F₂` with distortion `1 - α`,
    then `A` satisfies `S-REC(G(Rᵏ), 1 - α, 0)` (zero additive slack!). -/
theorem lemma_4_2_relu_srec_deterministic {m n k : Nat}
    (A : Mat R m n) (G : Vec R k → Vec R n) (α : R)
    (pieces : List (AffineMap R k n))
    (hcov : ∀ z : Vec R k, ∃ F ∈ pieces, G z = F.eval z)
    (hOSE : ∀ F₁ ∈ pieces, ∀ F₂ ∈ pieces, ∀ v : Vec R n,
      inSpan (diffBasis F₁ F₂) v → (1 - α) * norm v ≤ norm (matVec A v)) :
    SatisfiesSREC A (RangeSet G) (1 - α) 0 := by
  intro x₁ x₂ ⟨z₁, hz₁⟩ ⟨z₂, hz₂⟩
  obtain ⟨F₁, hF₁, hG₁⟩ := hcov z₁
  obtain ⟨F₂, hF₂, hG₂⟩ := hcov z₂
  rw [← hz₁, ← hz₂, hG₁, hG₂, OrderedField.sub_zero]
  exact hOSE F₁ hF₁ F₂ hF₂ _ (affineMap_diff_inSpan F₁ F₂ z₁ z₂)

/-- **Probabilistic Lemma 4.2 (S-REC for `d`-Layer ReLU / Piecewise-Linear Networks)**
    (Section 4, p. 4 & Appendix A.2, p. 17):
    Let `G : Rᵏ → Rⁿ` be a `d`-layer neural network with at most `c` nodes per layer and
    2-piece continuous piecewise-linear activations (e.g., ReLU / LeakyReLU).
    Under an Oblivious Subspace Embedding (`HasObliviousSubspaceEmbedding P A (2k + 1) α p_sub`),
    `A` satisfies `S-REC(G(Rᵏ), 1 - α, 0)` with probability at least
      `1 - (arrangementBound c k)^{2d} · p_sub`
    (where `(arrangementBound c k)^{2d} ≤ (c + 1)^{2kd}`, so `m = Ω(kd log c / α²)` suffices!). -/
theorem lemma_4_2_relu_srec {Ω : Type} {m n c d k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : PLNet R c d k n) {α p_sub : R}
    (hp_nonneg : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub) :
    1 - ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub
      ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) (1 - α) 0) := by
  obtain ⟨pieces, hlen, hcov⟩ := plnet_piecewise_affine G
  let N := pieces.length
  -- Build a `Fin (N * N)`-indexed family of pairwise difference bases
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
  -- Compare `N * N ≤ (arrangementBound c k)^(2 * d)`
  have hNN_le : N * N ≤ (arrangementBound c k) ^ (2 * d) := by
    have h1 : N * N ≤ (arrangementBound c k) ^ d * (arrangementBound c k) ^ d :=
      Nat.mul_le_mul hlen hlen
    have h2 : (arrangementBound c k) ^ d * (arrangementBound c k) ^ d
        = (arrangementBound c k) ^ (2 * d) := by
      rw [← Nat.pow_add]
      have : d + d = 2 * d := by omega
      rw [this]
    rw [h2] at h1
    exact h1
  have hprob_le : 1 - ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub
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

/-- **Theorem 1.1 (Main Recovery Theorem for `d`-Layer ReLU / Piecewise-Linear Networks)**
    (Section 1, p. 2):
    Combining Lemma 4.2 (at `α = 1/5`, so `γ = 1 - α = 4/5`, `δ = 0`) and Lemma 4.3 yields
    the exact paper constants `6, 3, 2`:
      `‖G(zhat) - x*‖₂ ≤ 6 ‖G(z*) - x*‖₂ + 3 ‖η‖₂ + 2 ε`
    with probability at least `1 - 2p`, whenever `S-REC(G(Rᵏ), 4/5, 0)` holds with
    probability `≥ 1 - p` (established by Lemma 4.2) and fixed-vector norm upper-preservation
    holds with probability `≥ 1 - p`. -/
theorem theorem_1_1_relu_recovery {Ω : Type} {m n c d k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : PLNet R c d k n) {ε p : R}
    (hε : (0 : R) ≤ ε)
    (hSREC_prob : 1 - p ≤ P.prob (fun ω =>
      SatisfiesSREC (A ω) (RangeSet G.eval) ((4 : R) / (5 : R)) 0))
    (hNorm_prob : HasNormUpperBound P A p)
    (xstar : Vec R n) (zstar : Vec R k) (η : Vec R m) :
    1 - (2 : R) * p ≤ P.prob (fun ω =>
      ∀ zhat : Vec R k,
        (∀ z : Vec R k,
          norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval zhat)))
            ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval z))) + ε) →
        norm (vecSub (G.eval zhat) xstar)
          ≤ (6 : R) * norm (vecSub (G.eval zstar) xstar) + (3 : R) * norm η + (2 : R) * ε) := by
  have hγ : (0 : R) < (4 : R) / (5 : R) :=
    OrderedField.div_pos (OrderedField.ofNat_pos (n := 4) (by decide))
      (OrderedField.ofNat_pos (n := 5) (by decide))
  have hrec := lemma_4_3_recovery P A (RangeSet G.eval) (δ := 0) (ε := ε) hγ hSREC_prob hNorm_prob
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
  rw [norm_sub_comm xstar (G.eval zstar)] at hbound
  have hconst := recovery_constants_four_fifths (a := norm (vecSub (G.eval zstar) xstar))
    (norm_nonneg η) hε (OrderedField.le_refl (0 : R))
  rw [OrderedField.mul_zero, OrderedField.add_zero, OrderedField.add_zero] at hconst
  rw [OrderedField.add_zero] at hbound
  exact OrderedField.le_trans hbound hconst

/-- **End-to-End Theorem 1.1 (Direct OSE + Norm Preservation → ReLU Recovery)**:
    Directly wires Lemma 4.2 (at `α = 1/5`, so `1 - α = 4/5`) into Theorem 1.1
    without needing an intermediate S-REC hypothesis. -/
theorem theorem_1_1_end_to_end {Ω : Type} {m n c d k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : PLNet R c d k n) {ε p_sub p_norm : R}
    (hε : (0 : R) ≤ ε) (hp_sub : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) ((1 : R) / (5 : R)) p_sub)
    (hNorm : HasNormUpperBound P A p_norm)
    (xstar : Vec R n) (zstar : Vec R k) (η : Vec R m) :
    1 - (2 : R) * maxVal (ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub) p_norm
      ≤ P.prob (fun ω =>
          ∀ zhat : Vec R k,
            (∀ z : Vec R k,
              norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval z))) + ε) →
            norm (vecSub (G.eval zhat) xstar)
              ≤ (6 : R) * norm (vecSub (G.eval zstar) xstar) + (3 : R) * norm η + (2 : R) * ε) := by
  let p := maxVal (ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub) p_norm
  have h15_eq : (1 : R) - (1 : R) / (5 : R) = (4 : R) / (5 : R) := by
    have h5pos : (0 : R) < (5 : R) := OrderedField.ofNat_pos (n := 5) (by decide)
    have h5ne : (5 : R) ≠ 0 := OrderedField.ne_of_gt h5pos
    apply OrderedField.add_right_cancel (c := (1 : R) / (5 : R))
    have hl : ((1 : R) - (1 : R) / (5 : R)) + (1 : R) / (5 : R) = 1 := by
      show ((1 : R) + -((1 : R) / (5 : R))) + (1 : R) / (5 : R) = 1
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [hl, ← OrderedField.add_div]
    have h41 : (4 : R) + 1 = (5 : R) := rfl
    rw [h41, OrderedField.div_self h5ne]
  have hp1 : ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub ≤ p := by
    dsimp only [p, maxVal]
    split
    · assumption
    · exact OrderedField.le_refl _
  have hp2 : p_norm ≤ p := by
    dsimp only [p, maxVal]
    split
    · exact OrderedField.le_refl _
    · rename_i hnot
      rcases OrderedField.le_total (ofNat R ((arrangementBound c k) ^ (2 * d)) * p_sub) p_norm with h | h
      · exact absurd h hnot
      · exact h
  have hSREC := lemma_4_2_relu_srec P A G hp_sub hOSE
  rw [h15_eq] at hSREC
  have hSREC' : 1 - p ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) ((4 : R) / (5 : R)) 0) :=
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp1 1) hSREC
  have hNorm' : HasNormUpperBound P A p := fun x =>
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp2 1) (hNorm x)
  exact theorem_1_1_relu_recovery P A G hε hSREC' hNorm' xstar zstar η

end Lemma42AndTheorem11

end CSGM
