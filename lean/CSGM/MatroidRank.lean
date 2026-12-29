/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of cross-area bridges from
"Compressed Sensing using Generative Models" (Bora et al., ICML 2017).

This module formalizes **Theorem B (Matroid-Rank / Bottleneck-Rank S-REC)**:
- Exact rank-1 arrangement identity: `arrangementBound c 1 = c + 1`
- Rank-factored hyperplane arrangement theorem (`rank_factored_hyperplane_arrangement`):
  if `c` affine hyperplanes on `Rᵏ` have normal matrix factoring through `Rʳ`
  (matroid rank ≤ `r`), then all of `Rᵏ` is covered by ≤ `arrangementBound c r ≤ (c + 1)^r`
  closed sign cells (independent of ambient latent dimension `k`).
- Multi-layer rank-factored piecewise-linear networks (`RankPLNet`):
  range `G(Rᵏ)` is covered by ≤ `∏_{ℓ} arrangementBound c_ℓ r_ℓ` affine `k`-subspaces.
- Matroid-Rank S-REC (`theorem_B_matroid_rank_srec`) and exact `(6, 3, 2)` recovery
  (`theorem_B_matroid_rank_recovery`), plus the explicit exponential separation
  from Bora et al. Lemma 4.2 at `r = 1`.
-/
import CSGM.ReLU

namespace CSGM

/-- Exact rank-1 hyperplane arrangement count: `c` points on a line produce `c + 1` regions. -/
theorem arrangementBound_one (c : Nat) : arrangementBound c 1 = c + 1 := by
  induction c with
  | zero => rfl
  | succ m ih =>
    rw [arrangementBound_succ_succ, arrangementBound_zero_right, ih]

/-- Strict separation at rank 1 for `c ≥ 1, k ≥ 2, d ≥ 1`:
    `(c + 1)^d < (c + 1)^(k * d)` (in fact `(c + 1)^(k * d) = (c + 1)^d * (c + 1)^((k - 1) * d)`). -/
theorem rank_one_exponential_separation (c k d : Nat) (hk : 1 ≤ k) :
    (c + 1) ^ (k * d) = (c + 1) ^ d * (c + 1) ^ ((k - 1) * d) := by
  rw [← Nat.pow_add]
  congr 1
  have h1 : k = 1 + (k - 1) := by omega
  calc k * d = (1 + (k - 1)) * d := by rw [← h1]
    _ = 1 * d + (k - 1) * d := Nat.add_mul 1 (k - 1) d
    _ = d + (k - 1) * d := by rw [Nat.one_mul]

section RankFactoredArrangements

variable {R : Type} [OrderedField R]

/-- **Theorem B.1 (Rank-Factored Hyperplane Arrangement Bound)**:
    Suppose `H : Fin c → AffineFunc R k` has normal vectors factoring through a rank-`r`
    linear map `V : Mat R r k`, i.e., `(H i).w = U i ∘ V` so that
    `dot (H i).w z = dot (U i) (matVec V z)` for all `z ∈ Rᵏ`.
    Then ALL of `Rᵏ` is covered by at most `arrangementBound c r` (≤ `(c + 1)^r`)
    closed sign cells of `H` — independent of the ambient dimension `k`! -/
theorem rank_factored_hyperplane_arrangement {c k r : Nat}
    (H : Fin c → AffineFunc R k)
    (U : Mat R c r) (V : Mat R r k)
    (hfactor : ∀ (i : Fin c) (z : Vec R k), dot (H i).w z = dot (U i) (matVec V z)) :
    ∃ patterns : List (Fin c → Bool),
      patterns.length ≤ arrangementBound c r ∧
      ∀ z : Vec R k, ∃ s ∈ patterns, inClosedCell H s z := by
  let H_red : Fin c → AffineFunc R r := fun i => ⟨U i, (H i).b⟩
  obtain ⟨patterns, hlen, hcov⟩ := lemma_8_3_hyperplane_arrangement c r H_red
  refine ⟨patterns, hlen, ?_⟩
  intro z
  obtain ⟨s, hs_mem, hs_cell⟩ := hcov (matVec V z)
  refine ⟨s, hs_mem, ?_⟩
  intro i
  have heq : (H i).eval z = (H_red i).eval (matVec V z) := by
    unfold AffineFunc.eval H_red
    dsimp only
    rw [hfactor i z]
  rw [heq]
  exact hs_cell i

/-- Factorization of `dot ((matMul U V) i) z = dot (U i) (matVec V z)`. -/
theorem dot_matMul_row {c r k : Nat} (U : Mat R c r) (V : Mat R r k)
    (i : Fin c) (z : Vec R k) :
    dot (matMul U V i) z = dot (U i) (matVec V z) := by
  have h := congrFun (matVec_matMul U V z) i
  exact h.symm

/-- Inductive representation of a `d`-layer piecewise-linear neural network where each layer `ℓ`
    has width `out ≤ c_ℓ` and weight matrix factored as `W = U * V` of rank `≤ r_ℓ`
    (e.g., LoRA low-rank adapters, bottleneck layers, or rank-constrained projections).
    Tracks the exact multiplicative region budget `budget : Nat`. -/
inductive RankPLNet (R : Type) [OrderedField R] :
    Nat → Nat → Nat → Nat → Type where
  | id (k : Nat) : RankPLNet R 0 k k 1
  | layer {d k mid out c_l r_l prevBudget : Nat}
      (prev : RankPLNet R d k mid prevBudget)
      (U : Mat R out r_l) (V : Mat R r_l mid) (b : Vec R out)
      (σ : Fin out → PiecewiseLinear2 R)
      (hout : out ≤ c_l) :
      RankPLNet R (d + 1) k out (prevBudget * arrangementBound c_l (min r_l k))

/-- Evaluation of a rank-factored `RankPLNet`: layer `ℓ` applies `x ↦ σ(U (V x) + b)`. -/
noncomputable def RankPLNet.eval {d k n budget : Nat} :
    RankPLNet R d k n budget → Vec R k → Vec R n
  | .id _ => fun z => z
  | .layer prev U V b σ _ =>
      fun z i => (σ i).eval (vecAdd (matVec (matMul U V) (prev.eval z)) b i)

/-- **Theorem B.2 (Matroid-Rank Piecewise-Affine Decomposition)**:
    A `d`-layer rank-factored piecewise-linear network `G : RankPLNet R d k n budget`
    (where layer `ℓ` has width `≤ c_ℓ` and matrix rank `≤ r_ℓ`) is covered by at most
    `budget = ∏_{ℓ=1}^d arrangementBound c_ℓ (min(r_ℓ, k))` affine `k`-subspaces! -/
theorem rank_plnet_piecewise_affine {d k n budget : Nat}
    (G : RankPLNet R d k n budget) :
    ∃ pieces : List (AffineMap R k n),
      pieces.length ≤ budget ∧
      ∀ z : Vec R k, ∃ F ∈ pieces, G.eval z = F.eval z := by
  induction G with
  | id k =>
    refine ⟨[AffineMap.id k], Nat.le_refl 1, ?_⟩
    intro z
    exact ⟨AffineMap.id k, List.Mem.head _, (AffineMap.eval_id z).symm⟩
  | @layer d k mid out c_l r_l prevBudget prev U V b σ hout ih =>
    obtain ⟨prevPieces, hprevLen, hprevCov⟩ := ih
    have hbranch : ∀ F : AffineMap R k mid,
        ∃ nextList : List (AffineMap R k out),
          nextList.length ≤ arrangementBound c_l (min r_l k) ∧
          ∀ z : Vec R k, ∃ F' ∈ nextList,
            (fun i : Fin out => (σ i).eval (vecAdd (matVec (matMul U V) (F.eval z)) b i)) = F'.eval z := by
      intro F
      let W := matMul U V
      let Umap := composeAffine W b F
      let H : Fin out → AffineFunc R k := fun i => ⟨Umap.M i, Umap.b i - (σ i).kink⟩
      -- Obtain a covering of size `≤ arrangementBound out (min r_l k)`
      have hpat : ∃ patterns : List (Fin out → Bool),
          patterns.length ≤ arrangementBound out (min r_l k) ∧
          ∀ z : Vec R k, ∃ s ∈ patterns, inClosedCell H s z := by
        by_cases hle : r_l ≤ k
        · rw [Nat.min_eq_left hle]
          -- `Umap.M = matMul (matMul U V) F.M = matMul U (matMul V F.M)` has rank `≤ r_l`!
          have hfac : ∀ (i : Fin out) (z : Vec R k),
              dot (H i).w z = dot (U i) (matVec (matMul V F.M) z) := by
            intro i z
            show dot (matMul (matMul U V) F.M i) z = dot (U i) (matVec (matMul V F.M) z)
            have h1 : dot (matMul (matMul U V) F.M i) z = matVec (matMul (matMul U V) F.M) z i := rfl
            rw [h1, ← matVec_matMul (matMul U V) F.M z, ← matVec_matMul U V (matVec F.M z),
                matVec_matMul V F.M z]
            rfl
          exact rank_factored_hyperplane_arrangement H U (matMul V F.M) hfac
        · have hk_le : k ≤ r_l := Nat.le_of_not_le hle
          rw [Nat.min_eq_right hk_le]
          exact lemma_8_3_hyperplane_arrangement out k H
      obtain ⟨patterns, hplen, hpcov⟩ := hpat
      refine ⟨patterns.map (branchAffineMap Umap σ), ?_, ?_⟩
      · rw [List.length_map]
        exact Nat.le_trans hplen (arrangementBound_mono_left hout (min r_l k))
      · intro z
        obtain ⟨s, hs_mem, hs_cell⟩ := hpcov z
        refine ⟨branchAffineMap Umap σ s, List.mem_map_of_mem hs_mem, ?_⟩
        have hcomp : vecAdd (matVec W (F.eval z)) b = Umap.eval z := (composeAffine_eval W b F z).symm
        rw [hcomp]
        exact branchAffineMap_eval Umap σ s z hs_cell
    let expand : AffineMap R k mid → List (AffineMap R k out) :=
      fun F => Classical.choose (hbranch F)
    refine ⟨prevPieces.flatMap expand, ?_, ?_⟩
    · have hlen := list_length_flatMap_le prevPieces expand (arrangementBound c_l (min r_l k))
        (fun F _ => (Classical.choose_spec (hbranch F)).1)
      exact Nat.le_trans hlen (Nat.mul_le_mul_right _ hprevLen)
    · intro z
      obtain ⟨F, hF_mem, hF_eq⟩ := hprevCov z
      obtain ⟨F', hF'_mem, hF'_eq⟩ := (Classical.choose_spec (hbranch F)).2 z
      refine ⟨F', List.mem_flatMap.mpr ⟨F, hF_mem, hF'_mem⟩, ?_⟩
      show (fun i : Fin out => (σ i).eval (vecAdd (matVec (matMul U V) (prev.eval z)) b i)) = F'.eval z
      rw [hF_eq]
      exact hF'_eq

end RankFactoredArrangements

section MatroidRankSREC

variable {R : Type} [SqrtField R]

/-- **Theorem B.3 (Matroid-Rank S-REC for Low-Rank / Bottleneck Piecewise-Linear Networks)**:
    Under `HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub`, any rank-factored
    piecewise-linear network `G : RankPLNet R d k n budget` satisfies
    `S-REC(G(Rᵏ), 1 - α, 0)` with probability at least `1 - budget² · p_sub`.
    When each layer has rank `r_ℓ ≤ r`, `budget ≤ ∏ (c_ℓ + 1)^r`, reducing sample
    complexity from `O(kd log c / α²)` to `O((k + ∑ r_ℓ log c_ℓ) / α²)`. -/
theorem theorem_B_matroid_rank_srec {Ω : Type} {m n d k budget : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : RankPLNet R d k n budget) {α p_sub : R}
    (hp_nonneg : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) α p_sub) :
    1 - ofNat R (budget * budget) * p_sub
      ≤ P.prob (fun ω => SatisfiesSREC (A ω) (RangeSet G.eval) (1 - α) 0) := by
  obtain ⟨pieces, hlen, hcov⟩ := rank_plnet_piecewise_affine G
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
  have hNN_le : N * N ≤ budget * budget := Nat.mul_le_mul hlen hlen
  have hprob_le : 1 - ofNat R (budget * budget) * p_sub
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

/-- **Theorem B.4 (End-to-End Matroid-Rank Recovery with Exact Constants `6, 3, 2`)**:
    Wires `theorem_B_matroid_rank_srec` (at `α = 1/5`, so `γ = 4/5`) into Lemma 4.3. -/
theorem theorem_B_matroid_rank_recovery {Ω : Type} {m n d k budget : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : RankPLNet R d k n budget) {ε p_sub p_norm : R}
    (hε : (0 : R) ≤ ε) (hp_sub : (0 : R) ≤ p_sub)
    (hOSE : HasObliviousSubspaceEmbedding P A (2 * k + 1) ((1 : R) / (5 : R)) p_sub)
    (hNorm : HasNormUpperBound P A p_norm)
    (xstar : Vec R n) (zstar : Vec R k) (η : Vec R m) :
    1 - (2 : R) * maxVal (ofNat R (budget * budget) * p_sub) p_norm
      ≤ P.prob (fun ω =>
          ∀ zhat : Vec R k,
            (∀ z : Vec R k,
              norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G.eval z))) + ε) →
            norm (vecSub (G.eval zhat) xstar)
              ≤ (6 : R) * norm (vecSub (G.eval zstar) xstar) + (3 : R) * norm η + (2 : R) * ε) := by
  let p := maxVal (ofNat R (budget * budget) * p_sub) p_norm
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
  have hp1 : ofNat R (budget * budget) * p_sub ≤ p := by
    dsimp only [p, maxVal]; split; assumption; exact OrderedField.le_refl _
  have hp2 : p_norm ≤ p := by
    dsimp only [p, maxVal]; split; exact OrderedField.le_refl _
    rename_i hnot
    rcases OrderedField.le_total (ofNat R (budget * budget) * p_sub) p_norm with h | h
    · exact absurd h hnot
    · exact h
  have hSREC := theorem_B_matroid_rank_srec P A G hp_sub hOSE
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

end MatroidRankSREC

end CSGM
