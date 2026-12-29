/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models"
(Ashish Bora, Ajil Jalal, Eric Price, Alexandros G. Dimakis, ICML 2017 / arXiv:1703.03208)
and its cross-area extensions to tropical geometry, matroid-rank arrangements,
graphic arrangements / acyclic orientations, and coding-theoretic / dimension barriers.

This file checks every headline Definition, Lemma, and Theorem, provides mandatory
non-vacuity witness `example`s inhabiting all hypotheses over `CSGM.Real`, and audits
`#print axioms` on every headline declaration.
-/
import CSGM

open CSGM

/-! ## 1. Non-Vacuity Witnesses for Foundations (Zero Custom Axioms) -/

#check (inferInstance : OrderedField CSGM.Q)
#check (inferInstance : SqrtField CSGM.Real)
#check (@ProbSpace.pointMass Unit CSGM.Real _ ())

/-! ## 2. Core CSGM Definitions, Lemmas, and Theorems (Bora et al., ICML 2017) -/

#check @SatisfiesSREC
#check @IsSubgamma
#check @lemma_8_1_pairwise_bound
#check @lemma_4_3_deterministic
#check @lemma_4_3_recovery
#check @recovery_constants_four_fifths
#check @lemma_8_4_lipschitz_comp
#check @lemma_8_5_neural_net_lipschitz
#check @lemma_8_2_chaining_deterministic
#check @lemma_8_2_chaining_prob
#check @lemma_4_1_lipschitz_srec_deterministic
#check @lemma_4_1_lipschitz_srec
#check @arrangementBound
#check @arrangementBound_le_pow
#check @lemma_8_3_strict_regions
#check @lemma_8_3_hyperplane_arrangement
#check @plnet_piecewise_affine
#check @arrangementBound_pow_le
#check @affineMap_diff_inSpan
#check @lemma_4_2_relu_srec_deterministic
#check @lemma_4_2_relu_srec
#check @theorem_1_1_relu_recovery
#check @theorem_1_1_end_to_end
#check @theorem_1_2_lipschitz_recovery
#check @theorem_1_2_end_to_end

/-! ## 3. Cross-Area Bridges (Theorems A, B, C, D) -/

-- Theorem A (Tropical Geometry ↔ CSGM S-REC & Recovery)
#check @TropicalPoly
#check @TropicalRatMap
#check @tropical_piecewise_affine
#check @theorem_A_tropical_srec
#check @theorem_A_tropical_recovery

-- Theorem B (Matroid-Rank / Bottleneck-Rank Arrangements ↔ CSGM S-REC & Recovery)
#check @arrangementBound_one
#check @rank_one_exponential_separation
#check @rank_factored_hyperplane_arrangement
#check @RankPLNet
#check @rank_plnet_piecewise_affine
#check @theorem_B_matroid_rank_srec
#check @theorem_B_matroid_rank_recovery

-- Theorem C (Graphic Arrangements & Acyclic Orientations ↔ CSGM S-REC & Recovery)
#check @EdgeGraph
#check @IsAcyclicOrientation
#check @graphic_strict_cell_acyclic
#check @graphic_arrangement_factorial_cover
#check @graphic_layer_piecewise_affine
#check @theorem_C_graphic_srec
#check @theorem_C_graphic_recovery

-- Theorem D (Coding-Theoretic Packing Transfer, Zero-Slack Dimension Barrier, Stability)
#check @IsSeparatedCode
#check @srec_packing_transfer
#check @linIndep_le_dim
#check @theorem_D_srec_dim_lower_bound
#check @srec_perturbation_stability

/-! ## 4. Mandatory Non-Vacuity Witness Examples over `CSGM.Real` -/

section NonVacuityWitnesses

private noncomputable def idMat (n : Nat) : Mat CSGM.Real n n :=
  fun i j => if i = j then 1 else 0

private theorem matVec_idMat {n : Nat} (x : Vec CSGM.Real n) : matVec (idMat n) x = x := by
  have h := AffineMap.eval_id (R := CSGM.Real) x
  unfold AffineMap.eval AffineMap.id at h
  funext i
  have hi := congrFun h i
  show matVec (idMat n) x i = x i
  have hadd : vecAdd (matVec (idMat n) x) (vecZero n) i = matVec (idMat n) x i :=
    OrderedField.add_zero _
  rw [← hadd]
  exact hi

private theorem idMat_hasOSE {n d₀ : Nat} :
    HasObliviousSubspaceEmbedding (ProbSpace.pointMass (R := CSGM.Real) ())
      (fun _ => idMat n) d₀ ((1 : CSGM.Real) / (5 : CSGM.Real)) 0 := by
  intro B
  rw [OrderedField.sub_zero]
  show (1 : CSGM.Real) ≤ open Classical in if ∀ v : Vec CSGM.Real n, inSpan B v →
      (1 - (1 : CSGM.Real) / (5 : CSGM.Real)) * norm v ≤ norm (matVec (idMat n) v) then 1 else 0
  rw [if_pos]
  · exact OrderedField.le_refl 1
  · intro v _
    rw [matVec_idMat]
    have hle1 : 1 - (1 : CSGM.Real) / (5 : CSGM.Real) ≤ 1 := by
      have h5pos : (0 : CSGM.Real) < (5 : CSGM.Real) := OrderedField.ofNat_pos (n := 5) (by decide)
      have h15 : (0 : CSGM.Real) ≤ (1 : CSGM.Real) / (5 : CSGM.Real) :=
        OrderedField.div_nonneg OrderedField.zero_le_one (OrderedField.le_of_lt h5pos)
      have h := OrderedField.sub_le_sub_left h15 (1 : CSGM.Real)
      rw [OrderedField.sub_zero] at h
      exact h
    have hmul := OrderedField.mul_le_mul_of_nonneg_right hle1 (norm_nonneg v)
    rw [OrderedField.one_mul] at hmul
    exact hmul

private theorem idMat_hasNormUpper {n : Nat} :
    HasNormUpperBound (ProbSpace.pointMass (R := CSGM.Real) ()) (fun _ => idMat n) 0 := by
  intro x
  rw [OrderedField.sub_zero]
  show (1 : CSGM.Real) ≤ open Classical in if norm (matVec (idMat n) x) ≤ (2 : CSGM.Real) * norm x then 1 else 0
  rw [if_pos]
  · exact OrderedField.le_refl 1
  · rw [matVec_idMat]
    have h12 : (1 : CSGM.Real) ≤ (2 : CSGM.Real) := OrderedField.ofNat_le_ofNat (by decide)
    have hmul := OrderedField.mul_le_mul_of_nonneg_right h12 (norm_nonneg x)
    rw [OrderedField.one_mul] at hmul
    exact hmul

-- Non-vacuity witness for Theorem A (Tropical Rational Recovery over `CSGM.Real`)
example :
    let G : TropicalRatMap CSGM.Real 2 2 :=
      { num := fun _ => ⟨⟨fun _ => 1, 0⟩, [⟨fun _ => 0, 1⟩]⟩
        den := fun _ => ⟨⟨fun _ => 0, 0⟩, []⟩ }
    let B := arrangementBound G.pairCount 2 * arrangementBound G.pairCount 2
    1 - (2 : CSGM.Real) * maxVal (ofNat CSGM.Real B * (0 : CSGM.Real)) 0
      ≤ (ProbSpace.pointMass (R := CSGM.Real) ()).prob (fun _ =>
          ∀ zhat : Vec CSGM.Real 2,
            (∀ z : Vec CSGM.Real 2,
              norm (vecSub (vecAdd (matVec (idMat 2) (vecZero 2)) (vecZero 2)) (matVec (idMat 2) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (idMat 2) (vecZero 2)) (vecZero 2)) (matVec (idMat 2) (G.eval z))) + 0) →
            norm (vecSub (G.eval zhat) (vecZero 2))
              ≤ (6 : CSGM.Real) * norm (vecSub (G.eval (vecZero 2)) (vecZero 2))
                + (3 : CSGM.Real) * norm (vecZero (R := CSGM.Real) 2) + (2 : CSGM.Real) * 0) :=
  theorem_A_tropical_recovery (ProbSpace.pointMass ()) (fun _ => idMat 2)
    ⟨fun _ => ⟨⟨fun _ => 1, 0⟩, [⟨fun _ => 0, 1⟩]⟩, fun _ => ⟨⟨fun _ => 0, 0⟩, []⟩⟩
    (OrderedField.le_refl 0) (OrderedField.le_refl 0)
    idMat_hasOSE idMat_hasNormUpper (vecZero 2) (vecZero 2) (vecZero 2)

-- Non-vacuity witness for Theorem B (Rank-1 Bottleneck Matroid-Rank Recovery over `CSGM.Real`)
example :
    let G : RankPLNet CSGM.Real 1 2 2 (1 * arrangementBound 2 (min 1 2)) :=
      RankPLNet.layer (RankPLNet.id 2) (fun _ _ => 1) (fun _ _ => 1) (vecZero 2)
        (fun _ => PiecewiseLinear2.relu) (Nat.le_refl 2)
    let budget := 1 * arrangementBound 2 (min 1 2)
    1 - (2 : CSGM.Real) * maxVal (ofNat CSGM.Real (budget * budget) * (0 : CSGM.Real)) 0
      ≤ (ProbSpace.pointMass (R := CSGM.Real) ()).prob (fun _ =>
          ∀ zhat : Vec CSGM.Real 2,
            (∀ z : Vec CSGM.Real 2,
              norm (vecSub (vecAdd (matVec (idMat 2) (vecZero 2)) (vecZero 2)) (matVec (idMat 2) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (idMat 2) (vecZero 2)) (vecZero 2)) (matVec (idMat 2) (G.eval z))) + 0) →
            norm (vecSub (G.eval zhat) (vecZero 2))
              ≤ (6 : CSGM.Real) * norm (vecSub (G.eval (vecZero 2)) (vecZero 2))
                + (3 : CSGM.Real) * norm (vecZero (R := CSGM.Real) 2) + (2 : CSGM.Real) * 0) :=
  theorem_B_matroid_rank_recovery (ProbSpace.pointMass ()) (fun _ => idMat 2)
    (RankPLNet.layer (RankPLNet.id 2) (fun _ _ => 1) (fun _ _ => 1) (vecZero 2)
      (fun _ => PiecewiseLinear2.relu) (Nat.le_refl 2))
    (OrderedField.le_refl 0) (OrderedField.le_refl 0)
    idMat_hasOSE idMat_hasNormUpper (vecZero 2) (vecZero 2) (vecZero 2)

-- Non-vacuity witness for Theorem C (Graphic-Layer Recovery on K₃ over `CSGM.Real`)
example :
    let K3 : EdgeGraph 3 3 :=
      { src := fun e => match e.val with | 0 => ⟨0, by decide⟩ | 1 => ⟨1, by decide⟩ | _ => ⟨0, by decide⟩
        dst := fun e => match e.val with | 0 => ⟨1, by decide⟩ | 1 => ⟨2, by decide⟩ | _ => ⟨2, by decide⟩ }
    let G : GraphicLayer CSGM.Real 3 3 3 :=
      { graph := K3, act := fun _ => PiecewiseLinear2.relu, kink_zero := fun _ => rfl,
        W_out := idMat 3, b_out := vecZero 3 }
    let B := factorial 3 * factorial 3
    1 - (2 : CSGM.Real) * maxVal (ofNat CSGM.Real B * (0 : CSGM.Real)) 0
      ≤ (ProbSpace.pointMass (R := CSGM.Real) ()).prob (fun _ =>
          ∀ zhat : Vec CSGM.Real 3,
            (∀ z : Vec CSGM.Real 3,
              norm (vecSub (vecAdd (matVec (idMat 3) (vecZero 3)) (vecZero 3)) (matVec (idMat 3) (G.eval zhat)))
                ≤ norm (vecSub (vecAdd (matVec (idMat 3) (vecZero 3)) (vecZero 3)) (matVec (idMat 3) (G.eval z))) + 0) →
            norm (vecSub (G.eval zhat) (vecZero 3))
              ≤ (6 : CSGM.Real) * norm (vecSub (G.eval (vecZero 3)) (vecZero 3))
                + (3 : CSGM.Real) * norm (vecZero (R := CSGM.Real) 3) + (2 : CSGM.Real) * 0) :=
  theorem_C_graphic_recovery (ProbSpace.pointMass ()) (fun _ => idMat 3)
    { graph := { src := fun e => match e.val with | 0 => ⟨0, by decide⟩ | 1 => ⟨1, by decide⟩ | _ => ⟨0, by decide⟩
                 dst := fun e => match e.val with | 0 => ⟨1, by decide⟩ | 1 => ⟨2, by decide⟩ | _ => ⟨2, by decide⟩ }
      act := fun _ => PiecewiseLinear2.relu, kink_zero := fun _ => rfl,
      W_out := idMat 3, b_out := vecZero 3 }
    (OrderedField.le_refl 0) (OrderedField.le_refl 0)
    idMat_hasOSE idMat_hasNormUpper (vecZero 3) (vecZero 3) (vecZero 3)

-- Non-vacuity witness for Theorem D (Zero-Slack S-REC Dimension Barrier `m ≥ k` over `CSGM.Real`)
example :
    let B : Fin 2 → Vec CSGM.Real 2 := fun r j => if r = j then 1 else 0
    IsLinIndep (fun r => matVec (idMat 2) (B r)) ∧ (2 : Nat) ≤ 2 := by
  let B : Fin 2 → Vec CSGM.Real 2 := fun r j => if r = j then 1 else 0
  have hSREC : SatisfiesSREC (idMat 2) (fun _ => True) 1 0 := by
    intro x₁ x₂ _ _
    rw [matVec_idMat, OrderedField.one_mul, OrderedField.sub_zero]
    exact OrderedField.le_refl _
  have hIndep : IsLinIndep B := by
    intro c hc r
    have hcr := congrFun hc r
    have hsum : linComb B c r = c r := by
      have h := congrFun (matVec_idMat c) r
      unfold matVec idMat dot at h
      unfold linComb B
      have heq : finSum (fun i : Fin 2 => c i * (if i = r then (1 : CSGM.Real) else 0))
          = finSum (fun i : Fin 2 => (if r = i then (1 : CSGM.Real) else 0) * c i) :=
        finSum_congr fun i => by
          rw [OrderedField.mul_comm]
          by_cases hir : i = r
          · subst hir; rw [if_pos rfl]
          · rw [if_neg hir, if_neg (fun h => hir h.symm)]
      rw [heq]
      exact h
    rw [← hsum]
    exact hcr
  exact theorem_D_srec_dim_lower_bound OrderedField.zero_lt_one hSREC (vecZero 2) B hIndep (fun _ => trivial)

end NonVacuityWitnesses

/-! ## 5. Axiom Audit (Standard Axioms Only: `propext`, `Classical.choice`, `Quot.sound`) -/

-- Core CSGM (Bora et al., ICML 2017)
#print axioms lemma_8_1_pairwise_bound
#print axioms lemma_4_3_deterministic
#print axioms lemma_4_3_recovery
#print axioms recovery_constants_four_fifths
#print axioms lemma_8_4_lipschitz_comp
#print axioms lemma_8_5_neural_net_lipschitz
#print axioms lemma_8_2_chaining_deterministic
#print axioms lemma_8_2_chaining_prob
#print axioms lemma_4_1_lipschitz_srec_deterministic
#print axioms lemma_4_1_lipschitz_srec
#print axioms arrangementBound_le_pow
#print axioms lemma_8_3_strict_regions
#print axioms lemma_8_3_hyperplane_arrangement
#print axioms plnet_piecewise_affine
#print axioms affineMap_diff_inSpan
#print axioms lemma_4_2_relu_srec_deterministic
#print axioms lemma_4_2_relu_srec
#print axioms theorem_1_1_relu_recovery
#print axioms theorem_1_1_end_to_end
#print axioms theorem_1_2_lipschitz_recovery
#print axioms theorem_1_2_end_to_end

-- Cross-Area Bridges (Theorems A, B, C, D)
#print axioms tropical_piecewise_affine
#print axioms theorem_A_tropical_srec
#print axioms theorem_A_tropical_recovery
#print axioms arrangementBound_one
#print axioms rank_one_exponential_separation
#print axioms rank_factored_hyperplane_arrangement
#print axioms rank_plnet_piecewise_affine
#print axioms theorem_B_matroid_rank_srec
#print axioms theorem_B_matroid_rank_recovery
#print axioms graphic_strict_cell_acyclic
#print axioms graphic_arrangement_factorial_cover
#print axioms graphic_layer_piecewise_affine
#print axioms theorem_C_graphic_srec
#print axioms theorem_C_graphic_recovery
#print axioms srec_packing_transfer
#print axioms linIndep_le_dim
#print axioms theorem_D_srec_dim_lower_bound
#print axioms srec_perturbation_stability
