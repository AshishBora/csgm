/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module formalizes the entire Lipschitz generative model theory:
- Lemma 8.4: Composition of Lipschitz functions
- Lemma 8.5: Lipschitz constant `(M c w_max)^d` of a `d`-layer neural network
- Covering nets and Lipschitz image nets
- Lemma 8.2: Chaining nearest-neighbor projection bound (deterministic & probabilistic)
- Lemma 4.1: S-REC for L-Lipschitz generative models (deterministic & probabilistic)
- Theorem 1.2: Main recovery guarantee for L-Lipschitz generative models (exact constants 6, 3, 2, 2)
-/
import CSGM.Recovery

namespace CSGM

section LipschitzBasics

variable {R : Type} [SqrtField R]

/-- A function `G : Rᵏ → Rⁿ` is `L`-Lipschitz (w.r.t. Euclidean ℓ₂-norm). -/
def IsLipschitz {k n : Nat} (L : R) (G : Vec R k → Vec R n) : Prop :=
  ∀ z₁ z₂ : Vec R k, norm (vecSub (G z₁) (G z₂)) ≤ L * norm (vecSub z₁ z₂)

/-- The closed ℓ₂-ball `Bᵏ(r) = {z ∈ Rᵏ | ‖z‖₂ ≤ r}`. -/
def Ball (k : Nat) (r : R) : Vec R k → Prop :=
  fun z => norm z ≤ r

/-- Image of a domain `D ⊆ Rᵏ` under `G : Rᵏ → Rⁿ`. -/
def ImageSet {k n : Nat} (G : Vec R k → Vec R n) (D : Vec R k → Prop) : Vec R n → Prop :=
  fun x => ∃ z : Vec R k, D z ∧ G z = x

/-- **Lemma 8.4** (Appendix A.4, p. 18):
    If `f` is `L_f`-Lipschitz (`L_f ≥ 0`) and `g` is `L_g`-Lipschitz,
    then `f ∘ g` is `(L_f * L_g)`-Lipschitz. -/
theorem lemma_8_4_lipschitz_comp {k m n : Nat}
    {L_f L_g : R} (hLf : (0 : R) ≤ L_f)
    {f : Vec R m → Vec R n} {g : Vec R k → Vec R m}
    (hf : IsLipschitz L_f f) (hg : IsLipschitz L_g g) :
    IsLipschitz (L_f * L_g) (fun z => f (g z)) := by
  intro z₁ z₂
  have h1 := hf (g z₁) (g z₂)
  have h2 := OrderedField.mul_le_mul_of_nonneg_left (hg z₁ z₂) hLf
  rw [← OrderedField.mul_assoc] at h2
  exact OrderedField.le_trans h1 h2

/-- A scalar activation `σ : R → R` is `M`-Lipschitz if `|σ(a) - σ(b)| ≤ M |a - b|`. -/
def IsScalarLipschitz (M : R) (σ : R → R) : Prop :=
  ∀ a b : R, absVal (σ a - σ b) ≤ M * absVal (a - b)

/-- Pointwise application of a scalar activation to a vector. -/
def applyPointwise {n : Nat} (σ : R → R) (x : Vec R n) : Vec R n :=
  fun i => σ (x i)

/-- Pointwise application of an `M`-Lipschitz activation (`M ≥ 0`) is `M`-Lipschitz in ℓ₂. -/
theorem pointwise_isLipschitz {n : Nat} {M : R} (hM : (0 : R) ≤ M)
    {σ : R → R} (hσ : IsScalarLipschitz M σ) :
    IsLipschitz M (applyPointwise σ : Vec R n → Vec R n) := by
  intro u v
  apply SqrtField.sqrt_le_of_le_sq (normSq_nonneg _)
    (OrderedField.mul_nonneg hM (norm_nonneg _))
  have hrhs : (M * norm (vecSub u v)) * (M * norm (vecSub u v))
      = (M * M) * normSq (vecSub u v) := by
    rw [← norm_sq (vecSub u v)]
    calc (M * norm (vecSub u v)) * (M * norm (vecSub u v))
        = M * (norm (vecSub u v) * (M * norm (vecSub u v))) := OrderedField.mul_assoc _ _ _
      _ = M * ((norm (vecSub u v) * M) * norm (vecSub u v)) := by
            rw [← OrderedField.mul_assoc (norm (vecSub u v))]
      _ = M * ((M * norm (vecSub u v)) * norm (vecSub u v)) := by
            rw [OrderedField.mul_comm (norm (vecSub u v)) M]
      _ = M * (M * (norm (vecSub u v) * norm (vecSub u v))) := by
            rw [OrderedField.mul_assoc M]
      _ = (M * M) * (norm (vecSub u v) * norm (vecSub u v)) :=
            (OrderedField.mul_assoc M M _).symm
  rw [hrhs]
  unfold normSq dot
  rw [← finSum_mul_left]
  apply finSum_le_finSum
  intro i
  show (σ (u i) - σ (v i)) * (σ (u i) - σ (v i)) ≤ (M * M) * ((u i - v i) * (u i - v i))
  rw [← OrderedField.absVal_mul_absVal (σ (u i) - σ (v i)),
      ← OrderedField.absVal_mul_absVal (u i - v i)]
  have hi := hσ (u i) (v i)
  have hsq := OrderedField.mul_le_mul hi hi
    (OrderedField.absVal_nonneg _) (OrderedField.mul_nonneg hM (OrderedField.absVal_nonneg _))
  have hmul : (M * absVal (u i - v i)) * (M * absVal (u i - v i))
      = (M * M) * (absVal (u i - v i) * absVal (u i - v i)) := by
    calc (M * absVal (u i - v i)) * (M * absVal (u i - v i))
        = M * (absVal (u i - v i) * (M * absVal (u i - v i))) := OrderedField.mul_assoc _ _ _
      _ = M * ((absVal (u i - v i) * M) * absVal (u i - v i)) := by
            rw [← OrderedField.mul_assoc (absVal (u i - v i))]
      _ = M * ((M * absVal (u i - v i)) * absVal (u i - v i)) := by
            rw [OrderedField.mul_comm (absVal (u i - v i)) M]
      _ = M * (M * (absVal (u i - v i) * absVal (u i - v i))) := by
            rw [OrderedField.mul_assoc M]
      _ = (M * M) * (absVal (u i - v i) * absVal (u i - v i)) :=
            (OrderedField.mul_assoc M M _).symm
  rw [hmul] at hsq
  exact hsq

/-- A single affine+activation layer `x ↦ σ(W x + b)` with width ≤ `c`, weights ≤ `wmax`,
    and `M`-Lipschitz activation is `(M * c * wmax)`-Lipschitz. -/
theorem affine_layer_isLipschitz {m n c : Nat} {M wmax : R}
    (hM : (0 : R) ≤ M) (hw_nonneg : (0 : R) ≤ wmax)
    (hm : m ≤ c) (hn : n ≤ c)
    (W : Mat R m n) (b : Vec R m)
    (hw : ∀ (i : Fin m) (j : Fin n), absVal (W i j) ≤ wmax)
    (σ : R → R) (hσ : IsScalarLipschitz M σ) :
    IsLipschitz (M * (ofNat R c * wmax)) (fun x => applyPointwise σ (vecAdd (matVec W x) b)) := by
  have haff : IsLipschitz (ofNat R c * wmax) (fun x => vecAdd (matVec W x) b) := by
    intro x₁ x₂
    have hdiff : vecSub (vecAdd (matVec W x₁) b) (vecAdd (matVec W x₂) b)
        = matVec W (vecSub x₁ x₂) := by
      rw [matVec_sub]
      funext i
      show (matVec W x₁ i + b i) + -(matVec W x₂ i + b i) = matVec W x₁ i + -(matVec W x₂ i)
      rw [OrderedField.neg_add]
      calc (matVec W x₁ i + b i) + (-(matVec W x₂ i) + -(b i))
          = matVec W x₁ i + (b i + (-(matVec W x₂ i) + -(b i))) := OrderedField.add_assoc _ _ _
        _ = matVec W x₁ i + ((b i + -(matVec W x₂ i)) + -(b i)) := by
              rw [← OrderedField.add_assoc (b i)]
        _ = matVec W x₁ i + ((-(matVec W x₂ i) + b i) + -(b i)) := by
              rw [OrderedField.add_comm (b i) (-(matVec W x₂ i))]
        _ = matVec W x₁ i + (-(matVec W x₂ i) + (b i + -(b i))) := by
              rw [OrderedField.add_assoc (-(matVec W x₂ i))]
        _ = matVec W x₁ i + (-(matVec W x₂ i) + 0) := by rw [OrderedField.add_right_neg]
        _ = matVec W x₁ i + -(matVec W x₂ i) := by rw [OrderedField.add_zero]
    rw [hdiff]
    exact matVec_norm_le_width_bound W wmax hw_nonneg hm hn hw (vecSub x₁ x₂)
  exact lemma_8_4_lipschitz_comp hM (pointwise_isLipschitz hM hσ) haff

/-- Inductive representation of a `d`-layer neural network with layer width ≤ `c`,
    entrywise weight bound `wmax`, and `M`-Lipschitz pointwise activations. -/
inductive BoundedNeuralNet (R : Type) [SqrtField R] (c : Nat) (M wmax : R) :
    Nat → Nat → Nat → Type where
  | id (k : Nat) : BoundedNeuralNet R c M wmax 0 k k
  | layer {d k mid out : Nat}
      (prev : BoundedNeuralNet R c M wmax d k mid)
      (W : Mat R out mid) (b : Vec R out) (σ : R → R)
      (hout : out ≤ c) (hmid : mid ≤ c)
      (hw : ∀ (i : Fin out) (j : Fin mid), absVal (W i j) ≤ wmax)
      (hσ : IsScalarLipschitz M σ) :
      BoundedNeuralNet R c M wmax (d + 1) k out

/-- Evaluation of a `BoundedNeuralNet`. -/
def BoundedNeuralNet.eval {c d k n : Nat} {M wmax : R} :
    BoundedNeuralNet R c M wmax d k n → Vec R k → Vec R n
  | .id _ => fun z => z
  | .layer prev W b σ _ _ _ _ => fun z => applyPointwise σ (vecAdd (matVec W (prev.eval z)) b)

/-- **Lemma 8.5** (Appendix A.4, p. 18):
    If `G` is a `d`-layer neural network with at most `c` nodes per layer, all weights
    bounded by `wmax ≥ 0` in absolute value, and `M`-Lipschitz (`M ≥ 0`) pointwise
    non-linearities after each layer, then `G` is `L`-Lipschitz with
    `L = (M * c * wmax)^d`. -/
theorem lemma_8_5_neural_net_lipschitz {c d k n : Nat} {M wmax : R}
    (hM : (0 : R) ≤ M) (hw_nonneg : (0 : R) ≤ wmax)
    (G : BoundedNeuralNet R c M wmax d k n) :
    IsLipschitz (fpow (M * (ofNat R c * wmax)) d) G.eval := by
  induction G with
  | id k =>
    intro z₁ z₂
    show norm (vecSub z₁ z₂) ≤ (1 : R) * norm (vecSub z₁ z₂)
    rw [OrderedField.one_mul]
    exact OrderedField.le_refl _
  | @layer d k mid out prev W b σ hout hmid hw hσ ih =>
    have hlayer := affine_layer_isLipschitz hM hw_nonneg hout hmid W b hw σ hσ
    have hL_nonneg : (0 : R) ≤ M * (ofNat R c * wmax) :=
      OrderedField.mul_nonneg hM (OrderedField.mul_nonneg (OrderedField.ofNat_nonneg c) hw_nonneg)
    have hcomp := lemma_8_4_lipschitz_comp hL_nonneg hlayer ih
    intro z₁ z₂
    have hstep := hcomp z₁ z₂
    rw [OrderedField.mul_comm (M * (ofNat R c * wmax)) (fpow (M * (ofNat R c * wmax)) d)] at hstep
    exact hstep

end LipschitzBasics

section CoveringAndChaining

variable {R : Type} [SqrtField R]

/-- A finite `δ`-covering net of `D ⊆ Rᵏ` indexed by `Fin N`. -/
def IsFinNet {k N : Nat} (D : Vec R k → Prop) (M : Fin N → Vec R k) (δ : R) : Prop :=
  (∀ j : Fin N, D (M j)) ∧
  ∀ z : Vec R k, D z → ∃ j : Fin N, norm (vecSub z (M j)) ≤ δ

/-- Image of a `(δ / L)`-net under an `L`-Lipschitz map (`L > 0`) is a `δ`-net of `G(D)`. -/
theorem lipschitz_image_net {k n N : Nat} {L δ : R}
    (hL : (0 : R) < L) {G : Vec R k → Vec R n} (hLip : IsLipschitz L G)
    {D : Vec R k → Prop} {M : Fin N → Vec R k}
    (hnet : IsFinNet D M (δ / L)) :
    IsFinNet (ImageSet G D) (fun j => G (M j)) δ := by
  refine ⟨fun j => ⟨M j, hnet.1 j, rfl⟩, ?_⟩
  intro x ⟨z, hzD, hGz⟩
  obtain ⟨j, hj⟩ := hnet.2 z hzD
  refine ⟨j, ?_⟩
  rw [← hGz]
  have h1 := hLip z (M j)
  have h2 := OrderedField.mul_le_mul_of_nonneg_left hj (OrderedField.le_of_lt hL)
  rw [OrderedField.div_mul_cancel (OrderedField.ne_of_gt hL)] at h2
  exact OrderedField.le_trans h1 h2

/-- Telescoping sum inequality in Euclidean ℓ₂-norm:
    `‖A (x - x₀)‖ ≤ ∑_{i=0}^{l-1} ‖A (x_{i+1} - x_i)‖ + ‖A (x - x_l)‖`. -/
theorem telescoping_norm_bound {m n : Nat} (A : Mat R m n) (x : Vec R n)
    (seq : Nat → Vec R n) :
    ∀ l : Nat,
      norm (matVec A (vecSub x (seq 0)))
        ≤ natSum (fun i => norm (matVec A (vecSub (seq (i + 1)) (seq i)))) l
          + norm (matVec A (vecSub x (seq l)))
  | 0 => by
    show norm (matVec A (vecSub x (seq 0))) ≤ (0 : R) + norm (matVec A (vecSub x (seq 0)))
    rw [OrderedField.zero_add]
    exact OrderedField.le_refl _
  | k + 1 => by
    have ih := telescoping_norm_bound A x seq k
    have hsplit : norm (matVec A (vecSub x (seq k)))
        ≤ norm (matVec A (vecSub (seq (k + 1)) (seq k)))
          + norm (matVec A (vecSub x (seq (k + 1)))) := by
      have heq : vecSub x (seq k) = vecAdd (vecSub (seq (k + 1)) (seq k)) (vecSub x (seq (k + 1))) := by
        rw [vecAdd_comm, vecSub_add_sub]
      rw [heq, matVec_add]
      exact norm_add_le _ _
    have h1 := OrderedField.le_trans ih
      (OrderedField.add_le_add_left hsplit _)
    rw [← OrderedField.add_assoc] at h1
    exact h1

/-- **Deterministic Lemma 8.2 (Chaining Projection Bound)** (Appendix A.1, pp. 13–15):
    Given a chain of nets `N_i : Fin (sz i) → Vec R n` where `N_i` is a `(δ₀ / 2^i)`-net of `S`,
    suppose `A` satisfies:
    (1) for all `i < l`, `a : Fin (sz (i+1))`, `b : Fin (sz i)`,
        `‖A (N_{i+1}(a) - N_i(b))‖ ≤ (1 + C₀ + C₁ * i) ‖N_{i+1}(a) - N_i(b)‖`, and
    (2) operator norm bound `∀ v, ‖A v‖ ≤ M_A ‖v‖`.
    Then for EVERY `x ∈ S` and EVERY `j₀ : Fin (sz 0)` with `‖x - N_0(j₀)‖ ≤ δ₀`:
      `‖A (x - N_0(j₀))‖ ≤ (3 (1 + C₀) + 3 C₁ + M_A / 2^l) * δ₀`. -/
theorem lemma_8_2_chaining_deterministic {m n : Nat}
    (A : Mat R m n) (S : Vec R n → Prop)
    (sz : Nat → Nat) (N : (i : Nat) → Fin (sz i) → Vec R n)
    {δ₀ C₀ C₁ M_A : R} (l : Nat)
    (hδ₀ : (0 : R) ≤ δ₀) (hC₀ : (0 : R) ≤ 1 + C₀) (hC₁ : (0 : R) ≤ C₁) (hMA : (0 : R) ≤ M_A)
    (hnets : ∀ i : Nat, i ≤ l → IsFinNet S (N i) (δ₀ / fpow (2 : R) i))
    (hchain : ∀ i : Nat, i < l → ∀ (a : Fin (sz (i + 1))) (b : Fin (sz i)),
      norm (matVec A (vecSub (N (i + 1) a) (N i b)))
        ≤ (1 + C₀ + C₁ * ofNat R i) * norm (vecSub (N (i + 1) a) (N i b)))
    (hop : ∀ v : Vec R n, norm (matVec A v) ≤ M_A * norm v)
    (x : Vec R n) (hx : S x) (j₀ : Fin (sz 0))
    (hj₀ : norm (vecSub x (N 0 j₀)) ≤ δ₀) :
    norm (matVec A (vecSub x (N 0 j₀)))
      ≤ ((3 : R) * (1 + C₀) + (3 : R) * C₁ + M_A / fpow (2 : R) l) * δ₀ := by
  -- For each `i ≤ l`, choose `seq i` in `N i` with `‖x - seq i‖ ≤ δ₀ / 2^i`, and `seq 0 = N 0 j₀`.
  have hchoose : ∀ i : Nat, ∃ v : Vec R n,
      (i = 0 → v = N 0 j₀) ∧
      (i ≤ l → ∃ j : Fin (sz i), v = N i j ∧ norm (vecSub x v) ≤ δ₀ / fpow (2 : R) i) := by
    intro i
    cases i with
    | zero =>
      refine ⟨N 0 j₀, fun _ => rfl, fun _ => ⟨j₀, rfl, ?_⟩⟩
      show norm (vecSub x (N 0 j₀)) ≤ δ₀ / (1 : R)
      rw [OrderedField.div_one]
      exact hj₀
    | succ k =>
      by_cases hle : k + 1 ≤ l
      · obtain ⟨j, hj⟩ := (hnets (k + 1) hle).2 x hx
        exact ⟨N (k + 1) j, fun h => absurd h (Nat.succ_ne_zero k), fun _ => ⟨j, rfl, hj⟩⟩
      · exact ⟨vecZero n, fun h => absurd h (Nat.succ_ne_zero k), fun h => absurd h hle⟩
  let seq : Nat → Vec R n := fun i => Classical.choose (hchoose i)
  have hseq0 : seq 0 = N 0 j₀ := (Classical.choose_spec (hchoose 0)).1 rfl
  have hseq_prop : ∀ i, i ≤ l → ∃ j : Fin (sz i),
      seq i = N i j ∧ norm (vecSub x (seq i)) ≤ δ₀ / fpow (2 : R) i :=
    fun i hi => (Classical.choose_spec (hchoose i)).2 hi
  rw [← hseq0]
  have htele := telescoping_norm_bound A x seq l
  -- Bound each step `i < l`: `‖seq(i+1) - seq(i)‖ ≤ (3/2) * (δ₀ / 2^i)`
  have h2pos : (0 : R) < (2 : R) := OrderedField.two_pos
  have h2ne : (2 : R) ≠ 0 := OrderedField.ne_of_gt h2pos
  have hstep : ∀ i : Nat, i < l →
      norm (matVec A (vecSub (seq (i + 1)) (seq i)))
        ≤ ((3 : R) / (2 : R)) * (1 + C₀) * δ₀ * ((1 : R) / fpow (2 : R) i)
          + ((3 : R) / (2 : R)) * C₁ * δ₀ * (ofNat R i / fpow (2 : R) i) := by
    intro i hi
    obtain ⟨a, ha_eq, ha_dist⟩ := hseq_prop (i + 1) hi
    obtain ⟨b, hb_eq, hb_dist⟩ := hseq_prop i (Nat.le_of_lt hi)
    rw [ha_eq, hb_eq]
    have hch := hchain i hi a b
    have hcoeff_nonneg : (0 : R) ≤ 1 + C₀ + C₁ * ofNat R i :=
      OrderedField.add_nonneg hC₀ (OrderedField.mul_nonneg hC₁ (OrderedField.ofNat_nonneg i))
    have hdist : norm (vecSub (N (i + 1) a) (N i b))
        ≤ ((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
      have htri : norm (vecSub (N (i + 1) a) (N i b))
          ≤ norm (vecSub x (N (i + 1) a)) + norm (vecSub x (N i b)) := by
        rw [norm_sub_comm x (N (i + 1) a)]
        exact norm_triangle (N (i + 1) a) x (N i b)
      rw [ha_eq] at ha_dist
      rw [hb_eq] at hb_dist
      have hsum := OrderedField.add_le_add ha_dist hb_dist
      -- `δ₀ / (2^i * 2) + δ₀ / 2^i = (3/2) * (δ₀ / 2^i)`
      have halg : δ₀ / fpow (2 : R) (i + 1) + δ₀ / fpow (2 : R) i
          = ((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
        have hpow_pos : (0 : R) < fpow (2 : R) i := OrderedField.fpow_pos h2pos i
        have hpow_ne : fpow (2 : R) i ≠ 0 := OrderedField.ne_of_gt hpow_pos
        have hmul_ne : fpow (2 : R) i * (2 : R) ≠ 0 :=
          OrderedField.ne_of_gt (OrderedField.mul_pos hpow_pos h2pos)
        have hhalf : δ₀ / (fpow (2 : R) i * (2 : R))
            = ((1 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
          have hinv_mul : OrderedField.inv (fpow (2 : R) i * (2 : R))
              = OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i) := by
            have h1 : (OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i))
                * (fpow (2 : R) i * (2 : R)) = 1 := by
              calc (OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i)) * (fpow (2 : R) i * (2 : R))
                  = OrderedField.inv (2 : R) * ((OrderedField.inv (fpow (2 : R) i) * fpow (2 : R) i) * (2 : R)) := by
                      rw [OrderedField.mul_assoc (OrderedField.inv (2 : R)),
                          ← OrderedField.mul_assoc (OrderedField.inv (fpow (2 : R) i))]
                _ = OrderedField.inv (2 : R) * (2 : R) := by
                      rw [OrderedField.inv_mul_cancel hpow_ne, OrderedField.one_mul]
                _ = 1 := OrderedField.inv_mul_cancel h2ne
            calc OrderedField.inv (fpow (2 : R) i * (2 : R))
                = (1 : R) * OrderedField.inv (fpow (2 : R) i * (2 : R)) := (OrderedField.one_mul _).symm
              _ = ((OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i)) * (fpow (2 : R) i * (2 : R)))
                    * OrderedField.inv (fpow (2 : R) i * (2 : R)) := by rw [h1]
              _ = (OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i))
                    * ((fpow (2 : R) i * (2 : R)) * OrderedField.inv (fpow (2 : R) i * (2 : R))) :=
                    OrderedField.mul_assoc _ _ _
              _ = OrderedField.inv (2 : R) * OrderedField.inv (fpow (2 : R) i) := by
                    rw [OrderedField.mul_inv_cancel _ hmul_ne, OrderedField.mul_one]
          show δ₀ * OrderedField.inv (fpow (2 : R) i * (2 : R))
              = ((1 : R) * OrderedField.inv (2 : R)) * (δ₀ * OrderedField.inv (fpow (2 : R) i))
          rw [hinv_mul, OrderedField.one_mul, ← OrderedField.mul_assoc,
              OrderedField.mul_comm δ₀ (OrderedField.inv (2 : R)), OrderedField.mul_assoc]
        show δ₀ / (fpow (2 : R) i * (2 : R)) + δ₀ / fpow (2 : R) i
            = ((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i)
        rw [hhalf]
        have h1eq : δ₀ / fpow (2 : R) i = ((2 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
          rw [OrderedField.div_self h2ne, OrderedField.one_mul]
        calc ((1 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) + δ₀ / fpow (2 : R) i
            = ((1 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) + ((2 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
                rw [← h1eq]
          _ = ((1 : R) / (2 : R) + (2 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) :=
                (OrderedField.right_distrib _ _ _).symm
          _ = (((1 : R) + (2 : R)) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
                rw [← OrderedField.add_div]
          _ = ((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i) := by
                have h12 : (1 : R) + (2 : R) = (3 : R) := by rw [OrderedField.add_comm]; rfl
                rw [h12]
      rw [halg] at hsum
      exact OrderedField.le_trans htri hsum
    have hprod := OrderedField.le_trans hch
      (OrderedField.mul_le_mul_of_nonneg_left hdist hcoeff_nonneg)
    -- Rearrange `(1 + C₀ + C₁ * i) * ((3/2) * (δ₀ / 2^i))`
    have hrearr : (1 + C₀ + C₁ * ofNat R i) * (((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i))
        = ((3 : R) / (2 : R)) * (1 + C₀) * δ₀ * ((1 : R) / fpow (2 : R) i)
          + ((3 : R) / (2 : R)) * C₁ * δ₀ * (ofNat R i / fpow (2 : R) i) := by
      rw [OrderedField.right_distrib]
      have hterm1 : (1 + C₀) * (((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i))
          = ((3 : R) / (2 : R)) * (1 + C₀) * δ₀ * ((1 : R) / fpow (2 : R) i) := by
        show (1 + C₀) * (((3 : R) / (2 : R)) * (δ₀ * OrderedField.inv (fpow (2 : R) i)))
            = ((3 : R) / (2 : R)) * (1 + C₀) * δ₀ * ((1 : R) * OrderedField.inv (fpow (2 : R) i))
        rw [OrderedField.one_mul, ← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
            OrderedField.mul_comm (1 + C₀) ((3 : R) / (2 : R))]
      have hterm2 : (C₁ * ofNat R i) * (((3 : R) / (2 : R)) * (δ₀ / fpow (2 : R) i))
          = ((3 : R) / (2 : R)) * C₁ * δ₀ * (ofNat R i / fpow (2 : R) i) := by
        show (C₁ * ofNat R i) * (((3 : R) / (2 : R)) * (δ₀ * OrderedField.inv (fpow (2 : R) i)))
            = ((3 : R) / (2 : R)) * C₁ * δ₀ * (ofNat R i * OrderedField.inv (fpow (2 : R) i))
        calc (C₁ * ofNat R i) * (((3 : R) / (2 : R)) * (δ₀ * OrderedField.inv (fpow (2 : R) i)))
            = ((C₁ * ofNat R i) * ((3 : R) / (2 : R))) * (δ₀ * OrderedField.inv (fpow (2 : R) i)) :=
                (OrderedField.mul_assoc _ _ _).symm
          _ = (((3 : R) / (2 : R)) * (C₁ * ofNat R i)) * (δ₀ * OrderedField.inv (fpow (2 : R) i)) := by
                rw [OrderedField.mul_comm (C₁ * ofNat R i) ((3 : R) / (2 : R))]
          _ = ((((3 : R) / (2 : R)) * C₁) * ofNat R i) * (δ₀ * OrderedField.inv (fpow (2 : R) i)) := by
                rw [← OrderedField.mul_assoc ((3 : R) / (2 : R)) C₁ (ofNat R i)]
          _ = (((3 : R) / (2 : R)) * C₁) * (ofNat R i * (δ₀ * OrderedField.inv (fpow (2 : R) i))) :=
                OrderedField.mul_assoc _ _ _
          _ = (((3 : R) / (2 : R)) * C₁) * ((ofNat R i * δ₀) * OrderedField.inv (fpow (2 : R) i)) := by
                rw [← OrderedField.mul_assoc (ofNat R i)]
          _ = (((3 : R) / (2 : R)) * C₁) * ((δ₀ * ofNat R i) * OrderedField.inv (fpow (2 : R) i)) := by
                rw [OrderedField.mul_comm (ofNat R i) δ₀]
          _ = (((3 : R) / (2 : R)) * C₁) * (δ₀ * (ofNat R i * OrderedField.inv (fpow (2 : R) i))) := by
                rw [OrderedField.mul_assoc δ₀]
          _ = ((3 : R) / (2 : R)) * C₁ * δ₀ * (ofNat R i * OrderedField.inv (fpow (2 : R) i)) :=
                (OrderedField.mul_assoc _ _ _).symm
      rw [hterm1, hterm2]
    rw [hrearr] at hprod
    exact hprod
  -- Sum over `i = 0 .. l - 1`
  have hsum_le : natSum (fun i => norm (matVec A (vecSub (seq (i + 1)) (seq i)))) l
      ≤ ((3 : R) * (1 + C₀) + (3 : R) * C₁) * δ₀ := by
    have h1 := natSum_le_natSum l hstep
    rw [natSum_add, natSum_mul_left, natSum_mul_left] at h1
    have h32_nonneg : (0 : R) ≤ (3 : R) / (2 : R) :=
      OrderedField.div_nonneg (OrderedField.ofNat_nonneg 3) (OrderedField.le_of_lt h2pos)
    have hA_nonneg : (0 : R) ≤ ((3 : R) / (2 : R)) * (1 + C₀) * δ₀ :=
      OrderedField.mul_nonneg (OrderedField.mul_nonneg h32_nonneg hC₀) hδ₀
    have hB_nonneg : (0 : R) ≤ ((3 : R) / (2 : R)) * C₁ * δ₀ :=
      OrderedField.mul_nonneg (OrderedField.mul_nonneg h32_nonneg hC₁) hδ₀
    have hgeom := OrderedField.mul_le_mul_of_nonneg_left (geom_half_sum_le_two (R := R) l) hA_nonneg
    have harith := OrderedField.mul_le_mul_of_nonneg_left (arith_geom_half_sum_le_two (R := R) l) hB_nonneg
    have h2 := OrderedField.le_trans h1 (OrderedField.add_le_add hgeom harith)
    have h32_2 : ∀ u : R, ((3 : R) / (2 : R)) * u * δ₀ * (2 : R) = (3 : R) * u * δ₀ := by
      intro u
      calc ((3 : R) / (2 : R)) * u * δ₀ * (2 : R)
          = ((3 : R) / (2 : R)) * (2 : R) * (u * δ₀) := by
              rw [OrderedField.mul_assoc ((3 : R) / (2 : R)),
                  OrderedField.mul_assoc ((3 : R) / (2 : R)),
                  OrderedField.mul_comm (u * δ₀) (2 : R),
                  ← OrderedField.mul_assoc ((3 : R) / (2 : R))]
        _ = (3 : R) * (u * δ₀) := by rw [OrderedField.mul_div_cancel h2ne]
        _ = (3 : R) * u * δ₀ := (OrderedField.mul_assoc (3 : R) u δ₀).symm
    rw [h32_2 (1 + C₀), h32_2 C₁, ← OrderedField.right_distrib] at h2
    exact h2
  -- Bound the tail `‖A (x - seq l)‖ ≤ (M_A / 2^l) * δ₀`
  have htail : norm (matVec A (vecSub x (seq l))) ≤ (M_A / fpow (2 : R) l) * δ₀ := by
    obtain ⟨_, _, hl_dist⟩ := hseq_prop l (Nat.le_refl l)
    have h1 := OrderedField.le_trans (hop (vecSub x (seq l)))
      (OrderedField.mul_le_mul_of_nonneg_left hl_dist hMA)
    have h2 : M_A * (δ₀ / fpow (2 : R) l) = (M_A / fpow (2 : R) l) * δ₀ := by
      show M_A * (δ₀ * OrderedField.inv (fpow (2 : R) l))
          = (M_A * OrderedField.inv (fpow (2 : R) l)) * δ₀
      calc M_A * (δ₀ * OrderedField.inv (fpow (2 : R) l))
          = M_A * (OrderedField.inv (fpow (2 : R) l) * δ₀) := by
              rw [OrderedField.mul_comm δ₀ (OrderedField.inv (fpow (2 : R) l))]
        _ = (M_A * OrderedField.inv (fpow (2 : R) l)) * δ₀ :=
              (OrderedField.mul_assoc M_A _ δ₀).symm
    rw [h2] at h1
    exact h1
  -- Combine telescoping sum + tail
  have hcomb := OrderedField.le_trans htele (OrderedField.add_le_add hsum_le htail)
  rw [← OrderedField.right_distrib] at hcomb
  exact hcomb

/-- Product indexing helper: `Fin (a * b)` corresponds to pairs `(i : Fin a, j : Fin b)`. -/
def finPairToProd {a b : Nat} (i : Fin a) (j : Fin b) : Fin (a * b) :=
  ⟨i.val * b + j.val, by
    have hi : i.val + 1 ≤ a := i.isLt
    have h1 : i.val * b + j.val < i.val * b + b := Nat.add_lt_add_left j.isLt (i.val * b)
    have h2 : i.val * b + b = (i.val + 1) * b := by rw [Nat.succ_mul]
    have h3 : (i.val + 1) * b ≤ a * b := Nat.mul_le_mul_right b hi
    omega⟩

/-- **Probabilistic Lemma 8.2 (Chaining Projection Bound)** (Appendix A.1, pp. 13–15):
    Under the paper's distributional JL upper tail (`HasDistJLUpper`) at each level `i < l`
    with failure `f i` and the operator-norm tail bound (`HasOpNormBound P A M_A p_op`),
    with probability at least `1 - (∑_{i=0}^{l-1} |N_{i+1}| |N_i| f_i + p_op)`,
    for EVERY `x ∈ S` and EVERY `j₀ : Fin (sz 0)` with `‖x - N_0(j₀)‖ ≤ δ₀`,
      `‖A (x - N_0(j₀))‖ ≤ (3 (1 + C₀) + 3 C₁ + M_A / 2^l) * δ₀`. -/
theorem lemma_8_2_chaining_prob {Ω : Type} {m n : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n) (S : Vec R n → Prop)
    (sz : Nat → Nat) (N : (i : Nat) → Fin (sz i) → Vec R n)
    {δ₀ C₀ C₁ M_A p_op : R} (f : Nat → R) (l : Nat)
    (hδ₀ : (0 : R) ≤ δ₀) (hC₀ : (0 : R) ≤ 1 + C₀) (hC₁ : (0 : R) ≤ C₁) (hMA : (0 : R) ≤ M_A)
    (hnets : ∀ i : Nat, i ≤ l → IsFinNet S (N i) (δ₀ / fpow (2 : R) i))
    (hJL : ∀ i : Nat, i < l → HasDistJLUpper P A (C₀ + C₁ * ofNat R i) (f i))
    (hOp : HasOpNormBound P A M_A p_op) :
    1 - (natSum (fun i => ofNat R (sz (i + 1) * sz i) * f i) l + p_op)
      ≤ P.prob (fun ω => ∀ (x : Vec R n), S x → ∀ (j₀ : Fin (sz 0)),
          norm (vecSub x (N 0 j₀)) ≤ δ₀ →
          norm (matVec (A ω) (vecSub x (N 0 j₀)))
            ≤ ((3 : R) * (1 + C₀) + (3 : R) * C₁ + M_A / fpow (2 : R) l) * δ₀) := by
  -- For each level `i < l`, union bound over all `sz(i+1) * sz(i)` pairs `(a, b)`.
  have hlevel : ∀ i : Nat, i < l →
      1 - ofNat R (sz (i + 1) * sz i) * f i
        ≤ P.prob (fun ω => ∀ (a : Fin (sz (i + 1))) (b : Fin (sz i)),
            norm (matVec (A ω) (vecSub (N (i + 1) a) (N i b)))
              ≤ (1 + C₀ + C₁ * ofNat R i) * norm (vecSub (N (i + 1) a) (N i b))) := by
    intro i hi
    let pairVec : Fin (sz (i + 1) * sz i) → Vec R n := fun idx =>
      if hpos : 0 < sz i then
        let a : Fin (sz (i + 1)) := ⟨idx.val / sz i, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
        let b : Fin (sz i) := ⟨idx.val % sz i, Nat.mod_lt idx.val hpos⟩
        vecSub (N (i + 1) a) (N i b)
      else vecZero n
    have hfin := ProbSpace.prob_forall_fin_const_ge P (N := sz (i + 1) * sz i)
      (E := fun idx ω => norm (matVec (A ω) (pairVec idx))
            ≤ (1 + (C₀ + C₁ * ofNat R i)) * norm (pairVec idx))
      (fun idx => hJL i hi (pairVec idx))
    refine OrderedField.le_trans hfin (P.prob_mono ?_)
    intro ω hall a b
    have hpos : 0 < sz i := Nat.lt_of_le_of_lt (Nat.zero_le _) b.isLt
    let idx := finPairToProd a b
    have hidx := hall idx
    dsimp only at hidx
    have hpair : pairVec idx = vecSub (N (i + 1) a) (N i b) := by
      dsimp only [pairVec, idx, finPairToProd]
      rw [dif_pos hpos]
      have hdiv : (a.val * sz i + b.val) / sz i = a.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt b.isLt, Nat.add_zero]
      have hmod : (a.val * sz i + b.val) % sz i = b.val := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt b.isLt]
      congr 1
      · exact congrArg (N (i + 1)) (Fin.ext hdiv)
      · exact congrArg (N i) (Fin.ext hmod)
    rw [hpair, ← OrderedField.add_assoc] at hidx
    exact hidx
  have hall_levels := ProbSpace.prob_forall_nat_lt_ge P l hlevel
  have hinter := ProbSpace.prob_inter_ge P hall_levels hOp
  refine OrderedField.le_trans hinter (P.prob_mono ?_)
  intro ω ⟨hch, hop⟩ x hx j₀ hj₀
  exact lemma_8_2_chaining_deterministic (A ω) S sz N l hδ₀ hC₀ hC₁ hMA hnets hch hop x hx j₀ hj₀

end CoveringAndChaining

section Lemma41AndTheorem12

variable {R : Type} [SqrtField R]

/-- **Deterministic Lemma 4.1 (S-REC for L-Lipschitz Generators)** (Section 4 & Appendix A.1, pp. 15–16):
    Suppose `N₀ : Fin N → Vec R n` is a `δ₀`-net of `S`, `0 ≤ α ≤ 1`, and `A` satisfies:
    (1) Lower isometry on pairwise net differences:
        `∀ a b : Fin N, (1 - α) * ‖N₀ a - N₀ b‖₂² ≤ ‖A (N₀ a - N₀ b)‖₂²`, and
    (2) Nearest-neighbor projection bound:
        `∀ x ∈ S, ∀ j : Fin N, ‖x - N₀ j‖₂ ≤ δ₀ → ‖A (x - N₀ j)‖₂ ≤ C_ch * δ₀`.
    Then `A` satisfies `S-REC(S, 1 - α, (2 * (1 - α) + 2 * C_ch) * δ₀)`. -/
theorem lemma_4_1_lipschitz_srec_deterministic {m n N : Nat}
    (A : Mat R m n) (S : Vec R n → Prop) (N₀ : Fin N → Vec R n)
    {α δ₀ C_ch : R} (hα0 : (0 : R) ≤ α) (hα1 : α ≤ 1)
    (hnet : IsFinNet S N₀ δ₀)
    (hJL_net : ∀ a b : Fin N,
      (1 - α) * normSq (vecSub (N₀ a) (N₀ b)) ≤ normSq (matVec A (vecSub (N₀ a) (N₀ b))))
    (hchain : ∀ x : Vec R n, S x → ∀ j : Fin N,
      norm (vecSub x (N₀ j)) ≤ δ₀ → norm (matVec A (vecSub x (N₀ j))) ≤ C_ch * δ₀) :
    SatisfiesSREC A S (1 - α) (((2 : R) * (1 - α) + (2 : R) * C_ch) * δ₀) := by
  intro x x' hx hx'
  obtain ⟨j₁, hj₁⟩ := hnet.2 x hx
  obtain ⟨j₂, hj₂⟩ := hnet.2 x' hx'
  have h1α_nonneg : (0 : R) ≤ 1 - α := OrderedField.sub_nonneg.mpr hα1
  have h1α_le1 : 1 - α ≤ 1 := by
    have h := OrderedField.sub_le_sub_left hα0 1
    rw [OrderedField.sub_zero] at h
    exact h
  -- Step 1: `‖x - x'‖ ≤ ‖N₀ j₁ - N₀ j₂‖ + 2 δ₀`
  have htri_x : norm (vecSub x x') ≤ norm (vecSub (N₀ j₁) (N₀ j₂)) + (2 : R) * δ₀ := by
    have h1 := norm_triangle x (N₀ j₁) x'
    have h2 := norm_triangle (N₀ j₁) (N₀ j₂) x'
    rw [norm_sub_comm (N₀ j₂) x'] at h2
    have h3 := OrderedField.le_trans h1 (OrderedField.add_le_add_left h2 _)
    have h4 := OrderedField.add_le_add hj₁ (OrderedField.add_le_add_left hj₂ (norm (vecSub (N₀ j₁) (N₀ j₂))))
    have h5 := OrderedField.le_trans h3 h4
    have h2d : δ₀ + (norm (vecSub (N₀ j₁) (N₀ j₂)) + δ₀)
        = norm (vecSub (N₀ j₁) (N₀ j₂)) + (2 : R) * δ₀ := by
      have hdd : δ₀ + δ₀ = (2 : R) * δ₀ := by
        show δ₀ + δ₀ = ((1 : R) + 1) * δ₀
        rw [OrderedField.right_distrib, OrderedField.one_mul]
      calc δ₀ + (norm (vecSub (N₀ j₁) (N₀ j₂)) + δ₀)
          = (δ₀ + norm (vecSub (N₀ j₁) (N₀ j₂))) + δ₀ := (OrderedField.add_assoc _ _ _).symm
        _ = (norm (vecSub (N₀ j₁) (N₀ j₂)) + δ₀) + δ₀ := by rw [OrderedField.add_comm δ₀]
        _ = norm (vecSub (N₀ j₁) (N₀ j₂)) + (δ₀ + δ₀) := OrderedField.add_assoc _ _ _
        _ = norm (vecSub (N₀ j₁) (N₀ j₂)) + (2 : R) * δ₀ := by rw [hdd]
    rw [h2d] at h5
    exact h5
  -- Step 2: `(1 - α) * ‖N₀ j₁ - N₀ j₂‖ ≤ ‖A (N₀ j₁ - N₀ j₂)‖`
  have hiso : (1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂))
      ≤ norm (matVec A (vecSub (N₀ j₁) (N₀ j₂))) := by
    apply SqrtField.le_sqrt_of_sq_le (OrderedField.mul_nonneg h1α_nonneg (norm_nonneg _))
    have hsq_le : (1 - α) * (1 - α) ≤ 1 - α := by
      have h := OrderedField.mul_le_mul_of_nonneg_left h1α_le1 h1α_nonneg
      rw [OrderedField.mul_one] at h
      exact h
    have hsq_eq : ((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂))) * ((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂)))
        = ((1 - α) * (1 - α)) * normSq (vecSub (N₀ j₁) (N₀ j₂)) := by
      rw [← norm_sq (vecSub (N₀ j₁) (N₀ j₂))]
      calc ((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂))) * ((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂)))
          = (1 - α) * (norm (vecSub (N₀ j₁) (N₀ j₂)) * ((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂)))) :=
              OrderedField.mul_assoc _ _ _
        _ = (1 - α) * ((norm (vecSub (N₀ j₁) (N₀ j₂)) * (1 - α)) * norm (vecSub (N₀ j₁) (N₀ j₂))) := by
              rw [← OrderedField.mul_assoc (norm (vecSub (N₀ j₁) (N₀ j₂)))]
        _ = (1 - α) * (((1 - α) * norm (vecSub (N₀ j₁) (N₀ j₂))) * norm (vecSub (N₀ j₁) (N₀ j₂))) := by
              rw [OrderedField.mul_comm (norm (vecSub (N₀ j₁) (N₀ j₂))) (1 - α)]
        _ = (1 - α) * ((1 - α) * (norm (vecSub (N₀ j₁) (N₀ j₂)) * norm (vecSub (N₀ j₁) (N₀ j₂)))) := by
              rw [OrderedField.mul_assoc (1 - α)]
        _ = ((1 - α) * (1 - α)) * (norm (vecSub (N₀ j₁) (N₀ j₂)) * norm (vecSub (N₀ j₁) (N₀ j₂))) :=
              (OrderedField.mul_assoc (1 - α) (1 - α) _).symm
    rw [hsq_eq]
    exact OrderedField.le_trans
      (OrderedField.mul_le_mul_of_nonneg_right hsq_le (normSq_nonneg _))
      (hJL_net j₁ j₂)
  -- Step 3: `‖A (N₀ j₁ - N₀ j₂)‖ ≤ ‖A (x - x')‖ + 2 * C_ch * δ₀`
  have htri_A : norm (matVec A (vecSub (N₀ j₁) (N₀ j₂)))
      ≤ norm (matVec A (vecSub x x')) + (2 : R) * C_ch * δ₀ := by
    have h1 := norm_triangle (matVec A (N₀ j₁)) (matVec A x) (matVec A (N₀ j₂))
    have h2 := norm_triangle (matVec A x) (matVec A x') (matVec A (N₀ j₂))
    rw [← matVec_sub, ← matVec_sub, ← matVec_sub] at h1
    rw [← matVec_sub, ← matVec_sub, ← matVec_sub] at h2
    have h3 := OrderedField.le_trans h1 (OrderedField.add_le_add_left h2 _)
    have hc1 : norm (matVec A (vecSub (N₀ j₁) x)) ≤ C_ch * δ₀ := by
      rw [← vecNeg_sub x (N₀ j₁), matVec_neg, norm_neg]
      exact hchain x hx j₁ hj₁
    have hc2 : norm (matVec A (vecSub x' (N₀ j₂))) ≤ C_ch * δ₀ := hchain x' hx' j₂ hj₂
    have h4 := OrderedField.add_le_add hc1 (OrderedField.add_le_add_left hc2 (norm (matVec A (vecSub x x'))))
    have h5 := OrderedField.le_trans h3 h4
    have h2c : C_ch * δ₀ + (norm (matVec A (vecSub x x')) + C_ch * δ₀)
        = norm (matVec A (vecSub x x')) + (2 : R) * C_ch * δ₀ := by
      have hcc : C_ch * δ₀ + C_ch * δ₀ = (2 : R) * C_ch * δ₀ := by
        show C_ch * δ₀ + C_ch * δ₀ = ((1 : R) + 1) * C_ch * δ₀
        rw [OrderedField.right_distrib, OrderedField.one_mul, OrderedField.right_distrib]
      calc C_ch * δ₀ + (norm (matVec A (vecSub x x')) + C_ch * δ₀)
          = (C_ch * δ₀ + norm (matVec A (vecSub x x'))) + C_ch * δ₀ := (OrderedField.add_assoc _ _ _).symm
        _ = (norm (matVec A (vecSub x x')) + C_ch * δ₀) + C_ch * δ₀ := by rw [OrderedField.add_comm (C_ch * δ₀)]
        _ = norm (matVec A (vecSub x x')) + (C_ch * δ₀ + C_ch * δ₀) := OrderedField.add_assoc _ _ _
        _ = norm (matVec A (vecSub x x')) + (2 : R) * C_ch * δ₀ := by rw [hcc]
    rw [h2c] at h5
    exact h5
  -- Combine Steps 1–3
  have hmul_x := OrderedField.mul_le_mul_of_nonneg_left htri_x h1α_nonneg
  rw [OrderedField.left_distrib] at hmul_x
  have hcomb1 := OrderedField.le_trans hmul_x
    (OrderedField.add_le_add_right (OrderedField.le_trans hiso htri_A) _)
  -- Rearrange `‖A(x - x')‖ + 2 C_ch δ₀ + (1 - α) * (2 δ₀)`
  have hslack : (norm (matVec A (vecSub x x')) + (2 : R) * C_ch * δ₀) + (1 - α) * ((2 : R) * δ₀)
      = norm (matVec A (vecSub x x')) + ((2 : R) * (1 - α) + (2 : R) * C_ch) * δ₀ := by
    rw [OrderedField.add_assoc, OrderedField.right_distrib]
    have hswap : (1 - α) * ((2 : R) * δ₀) = (2 : R) * (1 - α) * δ₀ := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm (1 - α) (2 : R)]
    rw [hswap, OrderedField.add_comm ((2 : R) * C_ch * δ₀)]
  rw [hslack] at hcomb1
  have hsub := OrderedField.sub_le_sub_right hcomb1 (((2 : R) * (1 - α) + (2 : R) * C_ch) * δ₀)
  have hcancel : norm (matVec A (vecSub x x')) + ((2 : R) * (1 - α) + (2 : R) * C_ch) * δ₀
      - ((2 : R) * (1 - α) + (2 : R) * C_ch) * δ₀ = norm (matVec A (vecSub x x')) := by
    show norm (matVec A (vecSub x x')) + _ + -_ = _
    rw [OrderedField.add_assoc, OrderedField.add_right_neg, OrderedField.add_zero]
  rw [hcancel] at hsub
  exact hsub

/-- **Probabilistic Lemma 4.1 (S-REC for L-Lipschitz Generative Models)**
    (Section 4, p. 4 & Appendix A.1, pp. 15–16):
    Let `G : Rᵏ → Rⁿ` be `L`-Lipschitz (`L > 0`), `S = G(Bᵏ(r))`, and let `M_i : Fin (sz i) → Rᵏ`
    be a chain of `(δ₀ / (L · 2^i))`-nets of `Bᵏ(r)` for `i ≤ l`.
    Under the paper's distributional JL lower tail (`p_jl`), upper tails (`f i`), and
    operator-norm bound (`M_A, p_op`), `A` satisfies `S-REC(G(Bᵏ(r)), 1 - α, δ_eff)` with
    probability at least `1 - (sz(0)² · p_jl + ∑_{i=0}^{l-1} sz(i+1) sz(i) f_i + p_op)`,
    where `δ_eff = (2(1 - α) + 2 C_ch) δ₀` and `C_ch = 3(1 + C₀) + 3 C₁ + M_A / 2^l`. -/
theorem lemma_4_1_lipschitz_srec {Ω : Type} {m n k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : Vec R k → Vec R n) {L r α δ₀ C₀ C₁ M_A p_jl p_op : R}
    (hL : (0 : R) < L) (hLip : IsLipschitz L G)
    (hα0 : (0 : R) ≤ α) (hα1 : α ≤ 1)
    (hδ₀ : (0 : R) ≤ δ₀) (hC₀ : (0 : R) ≤ 1 + C₀) (hC₁ : (0 : R) ≤ C₁) (hMA : (0 : R) ≤ M_A)
    (sz : Nat → Nat) (M : (i : Nat) → Fin (sz i) → Vec R k) (f : Nat → R) (l : Nat)
    (hMnets : ∀ i : Nat, i ≤ l → IsFinNet (Ball k r) (M i) ((δ₀ / fpow (2 : R) i) / L))
    (hJLLower : HasDistJLLower P A α p_jl)
    (hJLUpper : ∀ i : Nat, i < l → HasDistJLUpper P A (C₀ + C₁ * ofNat R i) (f i))
    (hOp : HasOpNormBound P A M_A p_op) :
    1 - (ofNat R (sz 0 * sz 0) * p_jl
         + (natSum (fun i => ofNat R (sz (i + 1) * sz i) * f i) l + p_op))
      ≤ P.prob (fun ω =>
          SatisfiesSREC (A ω) (ImageSet G (Ball k r)) (1 - α)
            (((2 : R) * (1 - α)
              + (2 : R) * ((3 : R) * (1 + C₀) + (3 : R) * C₁ + M_A / fpow (2 : R) l)) * δ₀)) := by
  let S := ImageSet G (Ball k r)
  let N : (i : Nat) → Fin (sz i) → Vec R n := fun i j => G (M i j)
  have hNnets : ∀ i : Nat, i ≤ l → IsFinNet S (N i) (δ₀ / fpow (2 : R) i) :=
    fun i hi => lipschitz_image_net hL hLip (hMnets i hi)
  -- Event 1: JL lower bound on all `sz(0) * sz(0)` pairs of `N 0`
  have hE1 : 1 - ofNat R (sz 0 * sz 0) * p_jl
      ≤ P.prob (fun ω => ∀ a b : Fin (sz 0),
          (1 - α) * normSq (vecSub (N 0 a) (N 0 b)) ≤ normSq (matVec (A ω) (vecSub (N 0 a) (N 0 b)))) := by
    let pairVec : Fin (sz 0 * sz 0) → Vec R n := fun idx =>
      if hpos : 0 < sz 0 then
        let a : Fin (sz 0) := ⟨idx.val / sz 0, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
        let b : Fin (sz 0) := ⟨idx.val % sz 0, Nat.mod_lt idx.val hpos⟩
        vecSub (N 0 a) (N 0 b)
      else vecZero n
    have hfin := ProbSpace.prob_forall_fin_const_ge P (N := sz 0 * sz 0)
      (E := fun idx ω => (1 - α) * normSq (pairVec idx) ≤ normSq (matVec (A ω) (pairVec idx)))
      (fun idx => hJLLower (pairVec idx))
    refine OrderedField.le_trans hfin (P.prob_mono ?_)
    intro ω hall a b
    have hpos : 0 < sz 0 := Nat.lt_of_le_of_lt (Nat.zero_le _) b.isLt
    let idx := finPairToProd a b
    have hidx := hall idx
    dsimp only at hidx
    have hpair : pairVec idx = vecSub (N 0 a) (N 0 b) := by
      dsimp only [pairVec, idx, finPairToProd]
      rw [dif_pos hpos]
      have hdiv : (a.val * sz 0 + b.val) / sz 0 = a.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt b.isLt, Nat.add_zero]
      have hmod : (a.val * sz 0 + b.val) % sz 0 = b.val := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt b.isLt]
      congr 1
      · exact congrArg (N 0) (Fin.ext hdiv)
      · exact congrArg (N 0) (Fin.ext hmod)
    rw [hpair] at hidx
    exact hidx
  -- Event 2: Lemma 8.2 chaining bound
  have hE2 := lemma_8_2_chaining_prob P A S sz N f l hδ₀ hC₀ hC₁ hMA hNnets hJLUpper hOp
  -- Intersect Event 1 and Event 2
  have hinter := ProbSpace.prob_inter_ge P hE1 hE2
  refine OrderedField.le_trans hinter (P.prob_mono ?_)
  intro ω ⟨hjl, hch⟩
  have hN0 : IsFinNet S (N 0) δ₀ := by
    have h := hNnets 0 (Nat.zero_le l)
    have hdiv1 : δ₀ / fpow (2 : R) 0 = δ₀ := OrderedField.div_one δ₀
    rw [hdiv1] at h
    exact h
  exact lemma_4_1_lipschitz_srec_deterministic (A ω) S (N 0) hα0 hα1 hN0 hjl hch

/-- **Theorem 1.2 (Main Recovery Theorem for L-Lipschitz Generative Models)**
    (Section 1, p. 2):
    Combining Lemma 4.1 (at `α = 1/5`, so `γ = 1 - α = 4/5`) and Lemma 4.3 yields
    the exact paper constants `6, 3, 2, 2`:
      `‖G(zhat) - x*‖₂ ≤ 6 ‖G(z*) - x*‖₂ + 3 ‖η‖₂ + 2 ε + 2 δ`
    with probability at least `1 - 2p`, whenever `S-REC(G(Bᵏ(r)), 4/5, δ)` holds with
    probability `≥ 1 - p` (established by Lemma 4.1) and fixed-vector norm upper-preservation
    holds with probability `≥ 1 - p`. -/
theorem theorem_1_2_lipschitz_recovery {Ω : Type} {m n k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : Vec R k → Vec R n) {r δ ε p : R}
    (hδ : (0 : R) ≤ δ) (hε : (0 : R) ≤ ε)
    (hSREC_prob : 1 - p ≤ P.prob (fun ω =>
      SatisfiesSREC (A ω) (ImageSet G (Ball k r)) ((4 : R) / (5 : R)) δ))
    (hNorm_prob : HasNormUpperBound P A p)
    (xstar : Vec R n) (zstar : Vec R k) (hzstar : Ball k r zstar) (η : Vec R m) :
    1 - (2 : R) * p ≤ P.prob (fun ω =>
      ∀ zhat : Vec R k, Ball k r zhat →
        (∀ z : Vec R k, Ball k r z →
          norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G zhat)))
            ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G z))) + ε) →
        norm (vecSub (G zhat) xstar)
          ≤ (6 : R) * norm (vecSub (G zstar) xstar) + (3 : R) * norm η + (2 : R) * ε + (2 : R) * δ) := by
  have hγ : (0 : R) < (4 : R) / (5 : R) :=
    OrderedField.div_pos (OrderedField.ofNat_pos (n := 4) (by decide))
      (OrderedField.ofNat_pos (n := 5) (by decide))
  have hrec := lemma_4_3_recovery P A (ImageSet G (Ball k r)) (ε := ε) hγ hSREC_prob hNorm_prob
    xstar (G zstar) ⟨zstar, hzstar, rfl⟩ η
  refine OrderedField.le_trans hrec (P.prob_mono ?_)
  intro ω hω zhat hzhat hopt
  have hmin : IsApproxMinimizer (ImageSet G (Ball k r)) (A ω)
      (vecAdd (matVec (A ω) xstar) η) (G zhat) ε := by
    refine ⟨⟨zhat, hzhat, rfl⟩, ?_⟩
    intro x ⟨z, hz, hGz⟩
    rw [← hGz]
    exact hopt z hz
  have hbound := hω (G zhat) hmin
  rw [norm_sub_comm xstar (G zstar)] at hbound
  have hconst := recovery_constants_four_fifths (a := norm (vecSub (G zstar) xstar))
    (norm_nonneg η) hε hδ
  exact OrderedField.le_trans hbound hconst

/-- **End-to-End Theorem 1.2 (Direct JL + Chaining + Norm Preservation → Lipschitz Recovery)**:
    Directly wires Lemma 4.1 (at `α = 1/5`, so `1 - α = 4/5`) into Theorem 1.2. -/
theorem theorem_1_2_end_to_end {Ω : Type} {m n k : Nat}
    (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (G : Vec R k → Vec R n) {L r δ₀ ε C₀ C₁ M_A p_jl p_op p_norm : R}
    (hL : (0 : R) < L) (hLip : IsLipschitz L G)
    (hδ₀ : (0 : R) ≤ δ₀) (hε : (0 : R) ≤ ε)
    (hC₀ : (0 : R) ≤ 1 + C₀) (hC₁ : (0 : R) ≤ C₁) (hMA : (0 : R) ≤ M_A)
    (sz : Nat → Nat) (M : (i : Nat) → Fin (sz i) → Vec R k) (f : Nat → R) (l : Nat)
    (hMnets : ∀ i : Nat, i ≤ l → IsFinNet (Ball k r) (M i) ((δ₀ / fpow (2 : R) i) / L))
    (hJLLower : HasDistJLLower P A ((1 : R) / (5 : R)) p_jl)
    (hJLUpper : ∀ i : Nat, i < l → HasDistJLUpper P A (C₀ + C₁ * ofNat R i) (f i))
    (hOp : HasOpNormBound P A M_A p_op)
    (hNorm : HasNormUpperBound P A p_norm)
    (xstar : Vec R n) (zstar : Vec R k) (hzstar : Ball k r zstar) (η : Vec R m) :
    let δ_eff := ((2 : R) * ((4 : R) / (5 : R))
      + (2 : R) * ((3 : R) * (1 + C₀) + (3 : R) * C₁ + M_A / fpow (2 : R) l)) * δ₀
    let p_srec := ofNat R (sz 0 * sz 0) * p_jl
      + (natSum (fun i => ofNat R (sz (i + 1) * sz i) * f i) l + p_op)
    1 - (2 : R) * maxVal p_srec p_norm
      ≤ P.prob (fun ω =>
          ∀ zhat : Vec R k, Ball k r zhat →
            (∀ z : Vec R k, Ball k r z →
              norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G zhat)))
                ≤ norm (vecSub (vecAdd (matVec (A ω) xstar) η) (matVec (A ω) (G z))) + ε) →
            norm (vecSub (G zhat) xstar)
              ≤ (6 : R) * norm (vecSub (G zstar) xstar) + (3 : R) * norm η + (2 : R) * ε + (2 : R) * δ_eff) := by
  intro δ_eff p_srec
  have h5pos : (0 : R) < (5 : R) := OrderedField.ofNat_pos (n := 5) (by decide)
  have h5ne : (5 : R) ≠ 0 := OrderedField.ne_of_gt h5pos
  have hα0 : (0 : R) ≤ (1 : R) / (5 : R) :=
    OrderedField.div_nonneg OrderedField.zero_le_one (OrderedField.le_of_lt h5pos)
  have hα1 : (1 : R) / (5 : R) ≤ 1 := by
    rw [OrderedField.div_le_iff h5pos, OrderedField.one_mul]
    exact OrderedField.ofNat_le_ofNat (by decide)
  have h15_eq : (1 : R) - (1 : R) / (5 : R) = (4 : R) / (5 : R) := by
    apply OrderedField.add_right_cancel (c := (1 : R) / (5 : R))
    have hl : ((1 : R) - (1 : R) / (5 : R)) + (1 : R) / (5 : R) = 1 := by
      show ((1 : R) + -((1 : R) / (5 : R))) + (1 : R) / (5 : R) = 1
      rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]
    rw [hl, ← OrderedField.add_div]
    have h41 : (4 : R) + 1 = (5 : R) := rfl
    rw [h41, OrderedField.div_self h5ne]
  have hδ_eff_nn : (0 : R) ≤ δ_eff := by
    dsimp only [δ_eff]
    have h45 : (0 : R) ≤ (4 : R) / (5 : R) :=
      OrderedField.div_nonneg (OrderedField.ofNat_nonneg 4) (OrderedField.le_of_lt h5pos)
    have h2nn : (0 : R) ≤ (2 : R) := OrderedField.ofNat_nonneg 2
    have h3nn : (0 : R) ≤ (3 : R) := OrderedField.ofNat_nonneg 3
    have hCch : (0 : R) ≤ (3 : R) * (1 + C₀) + (3 : R) * C₁ + M_A / fpow (2 : R) l :=
      OrderedField.add_nonneg
        (OrderedField.add_nonneg (OrderedField.mul_nonneg h3nn hC₀) (OrderedField.mul_nonneg h3nn hC₁))
        (OrderedField.div_nonneg hMA (OrderedField.le_of_lt (OrderedField.fpow_pos OrderedField.two_pos l)))
    exact OrderedField.mul_nonneg
      (OrderedField.add_nonneg (OrderedField.mul_nonneg h2nn h45) (OrderedField.mul_nonneg h2nn hCch))
      hδ₀
  let p := maxVal p_srec p_norm
  have hp1 : p_srec ≤ p := by
    dsimp only [p, maxVal]; split; assumption; exact OrderedField.le_refl _
  have hp2 : p_norm ≤ p := by
    dsimp only [p, maxVal]; split; exact OrderedField.le_refl _
    rename_i hnot
    rcases OrderedField.le_total p_srec p_norm with h | h
    · exact absurd h hnot
    · exact h
  have hSREC := lemma_4_1_lipschitz_srec P A G hL hLip hα0 hα1 hδ₀ hC₀ hC₁ hMA sz M f l
    hMnets hJLLower hJLUpper hOp
  rw [h15_eq] at hSREC
  have hSREC' : 1 - p ≤ P.prob (fun ω =>
      SatisfiesSREC (A ω) (ImageSet G (Ball k r)) ((4 : R) / (5 : R)) δ_eff) :=
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp1 1) hSREC
  have hNorm' : HasNormUpperBound P A p := fun x =>
    OrderedField.le_trans (OrderedField.sub_le_sub_left hp2 1) (hNorm x)
  exact theorem_1_2_lipschitz_recovery P A G hδ_eff_nn hε hSREC' hNorm' xstar zstar hzstar η

end Lemma41AndTheorem12

end CSGM
