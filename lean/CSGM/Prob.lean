/-
Copyright (c) 2026 CSGM Formalization Project.
Zero-dependency Lean 4 (v4.23.0) formalization of
"Compressed Sensing using Generative Models" (Bora, Jalal, Price, Dimakis, ICML 2017).

This module provides a clean, zero-dependency finitely-additive probability space
calculus (monotonicity, complements, pairwise & finite union bounds) together with
explicit, non-vacuous definitions of the paper's probabilistic primitives:
- Definition 2 (Subgamma random variables)
- Distributional JL lower/upper tails
- Fixed-vector norm preservation (Lemma 4.3 hypothesis)
- Operator-norm tail bound (Vershynin Cor. 5.35, used in Lemma 8.2)
- Oblivious Subspace Embedding (used in Lemma 4.2)
-/
import CSGM.Euclidean

namespace CSGM

/-- A finitely-additive probability space over sample space `Ω` with probabilities in `R`. -/
structure ProbSpace (Ω R : Type) [OrderedField R] where
  prob : (Ω → Prop) → R
  prob_nonneg : ∀ E : Ω → Prop, (0 : R) ≤ prob E
  prob_true : prob (fun _ => True) = 1
  prob_mono : ∀ {E₁ E₂ : Ω → Prop}, (∀ ω, E₁ ω → E₂ ω) → prob E₁ ≤ prob E₂
  prob_compl : ∀ E : Ω → Prop, prob E + prob (fun ω => ¬ E ω) = 1
  prob_union_le : ∀ E₁ E₂ : Ω → Prop,
    prob (fun ω => E₁ ω ∨ E₂ ω) ≤ prob E₁ + prob E₂

namespace ProbSpace

variable {Ω R : Type} [OrderedField R]

/-- Concrete Dirac point-mass probability space (proving `ProbSpace` is non-vacuous). -/
noncomputable def pointMass (ω₀ : Ω) : ProbSpace Ω R where
  prob E := open Classical in if E ω₀ then 1 else 0
  prob_nonneg E := by
    split
    · exact OrderedField.zero_le_one
    · exact OrderedField.le_refl 0
  prob_true := by
    rw [if_pos trivial]
  prob_mono h := by
    split
    · rename_i h1
      rw [if_pos (h ω₀ h1)]
      exact OrderedField.le_refl 1
    · split
      · exact OrderedField.zero_le_one
      · exact OrderedField.le_refl 0
  prob_compl E := by
    dsimp only
    by_cases h : E ω₀
    · rw [if_pos h, if_neg (fun hn => hn h), OrderedField.add_zero]
    · rw [if_neg h, if_pos h, OrderedField.zero_add]
  prob_union_le E₁ E₂ := by
    dsimp only
    by_cases h1 : E₁ ω₀
    · rw [if_pos (Or.inl h1), if_pos h1]
      split
      · have h := OrderedField.add_le_add_left (OrderedField.zero_le_one (R := R)) (1 : R)
        rw [OrderedField.add_zero] at h
        exact h
      · rw [OrderedField.add_zero]; exact OrderedField.le_refl 1
    · rw [if_neg h1, OrderedField.zero_add]
      by_cases h2 : E₂ ω₀
      · rw [if_pos (Or.inr h2), if_pos h2]; exact OrderedField.le_refl 1
      · rw [if_neg (fun hor => hor.elim h1 h2), if_neg h2]; exact OrderedField.le_refl 0

theorem prob_le_one (P : ProbSpace Ω R) (E : Ω → Prop) : P.prob E ≤ 1 := by
  rw [← P.prob_true]
  exact P.prob_mono (fun _ _ => trivial)

theorem prob_compl_eq (P : ProbSpace Ω R) (E : Ω → Prop) :
    P.prob (fun ω => ¬ E ω) = 1 - P.prob E := by
  apply OrderedField.add_left_cancel (c := P.prob E)
  rw [P.prob_compl E]
  show (1 : R) = P.prob E + (1 + -(P.prob E))
  rw [OrderedField.add_comm (1 : R) (-(P.prob E)), ← OrderedField.add_assoc,
      OrderedField.add_right_neg, OrderedField.zero_add]

theorem prob_eq_one_sub_compl (P : ProbSpace Ω R) (E : Ω → Prop) :
    P.prob E = 1 - P.prob (fun ω => ¬ E ω) := by
  apply OrderedField.add_right_cancel (c := P.prob (fun ω => ¬ E ω))
  rw [P.prob_compl E]
  show (1 : R) = 1 + -(P.prob (fun ω => ¬ E ω)) + P.prob (fun ω => ¬ E ω)
  rw [OrderedField.add_assoc, OrderedField.add_left_neg, OrderedField.add_zero]

theorem prob_compl_le_of_ge (P : ProbSpace Ω R) {E : Ω → Prop} {p : R}
    (h : 1 - p ≤ P.prob E) : P.prob (fun ω => ¬ E ω) ≤ p := by
  rw [prob_compl_eq]
  have h1 := OrderedField.sub_le_sub_left h 1
  have h2 : (1 : R) - (1 - p) = p := by
    show (1 : R) + -(1 + -p) = p
    rw [OrderedField.neg_add, OrderedField.neg_neg, ← OrderedField.add_assoc,
        OrderedField.add_right_neg, OrderedField.zero_add]
  rw [h2] at h1
  exact h1

theorem prob_ge_of_compl_le (P : ProbSpace Ω R) {E : Ω → Prop} {p : R}
    (h : P.prob (fun ω => ¬ E ω) ≤ p) : 1 - p ≤ P.prob E := by
  rw [prob_eq_one_sub_compl]
  exact OrderedField.sub_le_sub_left h 1

/-- Pairwise intersection bound (union bound on complements):
    if `ℙ(E₁) ≥ 1 - p₁` and `ℙ(E₂) ≥ 1 - p₂`, then `ℙ(E₁ ∧ E₂) ≥ 1 - (p₁ + p₂)`. -/
theorem prob_inter_ge (P : ProbSpace Ω R) {E₁ E₂ : Ω → Prop} {p₁ p₂ : R}
    (h1 : 1 - p₁ ≤ P.prob E₁) (h2 : 1 - p₂ ≤ P.prob E₂) :
    1 - (p₁ + p₂) ≤ P.prob (fun ω => E₁ ω ∧ E₂ ω) := by
  apply prob_ge_of_compl_le
  have hmono : P.prob (fun ω => ¬ (E₁ ω ∧ E₂ ω)) ≤ P.prob (fun ω => ¬ E₁ ω ∨ ¬ E₂ ω) := by
    apply P.prob_mono
    intro ω hnot
    by_cases h : E₁ ω
    · exact Or.inr (fun h2' => hnot ⟨h, h2'⟩)
    · exact Or.inl h
  exact OrderedField.le_trans hmono
    (OrderedField.le_trans (P.prob_union_le _ _)
      (OrderedField.add_le_add (prob_compl_le_of_ge P h1) (prob_compl_le_of_ge P h2)))

/-- Finite union bound over `Fin N`: `ℙ(∃ i, B i) ≤ ∑ i, ℙ(B i)`. -/
theorem prob_exists_fin_le (P : ProbSpace Ω R) :
    ∀ {N : Nat} (B : Fin N → Ω → Prop),
      P.prob (fun ω => ∃ i : Fin N, B i ω) ≤ finSum (fun i => P.prob (B i))
  | 0, B => by
    have h0 : P.prob (fun _ => False) = 0 := by
      have h := P.prob_compl (fun _ => True)
      rw [P.prob_true] at h
      have hfalse : P.prob (fun _ => False) = P.prob (fun _ => ¬ True) := by
        apply OrderedField.le_antisymm
        · exact P.prob_mono (fun _ hf => hf.elim)
        · exact P.prob_mono (fun _ hnt => hnt trivial)
      rw [hfalse]
      apply OrderedField.add_left_cancel (c := (1 : R))
      rw [h, OrderedField.add_zero]
    have heq : P.prob (fun ω => ∃ i : Fin 0, B i ω) ≤ P.prob (fun _ => False) :=
      P.prob_mono (fun _ ⟨i, _⟩ => Fin.elim0 i)
    rw [h0] at heq
    exact heq
  | n + 1, B => by
    unfold finSum
    have hsplit : P.prob (fun ω => ∃ i : Fin (n + 1), B i ω)
        ≤ P.prob (fun ω => (∃ i : Fin n, B i.castSucc ω) ∨ B (Fin.last n) ω) := by
      apply P.prob_mono
      intro ω ⟨i, hi⟩
      by_cases hlast : i = Fin.last n
      · subst hlast; exact Or.inr hi
      · have hlt : i.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt)
          (fun heq => hlast (Fin.ext heq))
        exact Or.inl ⟨⟨i.val, hlt⟩, hi⟩
    exact OrderedField.le_trans hsplit
      (OrderedField.le_trans (P.prob_union_le _ _)
        (OrderedField.add_le_add_right (prob_exists_fin_le P (fun i => B i.castSucc)) _))

/-- Simultaneous-success bound over `Fin N`:
    if `∀ i, ℙ(E i) ≥ 1 - f i`, then `ℙ(∀ i, E i) ≥ 1 - ∑ i, f i`. -/
theorem prob_forall_fin_ge (P : ProbSpace Ω R) {N : Nat}
    {E : Fin N → Ω → Prop} {f : Fin N → R}
    (h : ∀ i : Fin N, 1 - f i ≤ P.prob (E i)) :
    1 - finSum f ≤ P.prob (fun ω => ∀ i : Fin N, E i ω) := by
  apply prob_ge_of_compl_le
  have h1 : P.prob (fun ω => ¬ ∀ i : Fin N, E i ω) ≤ P.prob (fun ω => ∃ i : Fin N, ¬ E i ω) := by
    apply P.prob_mono
    intro ω hnot
    exact Classical.not_forall.mp hnot
  have h2 := prob_exists_fin_le P (fun i ω => ¬ E i ω)
  have h3 : finSum (fun i => P.prob (fun ω => ¬ E i ω)) ≤ finSum f :=
    finSum_le_finSum fun i => prob_compl_le_of_ge P (h i)
  exact OrderedField.le_trans h1 (OrderedField.le_trans h2 h3)

/-- Uniform simultaneous-success bound over `Fin N`:
    if `∀ i, ℙ(E i) ≥ 1 - p`, then `ℙ(∀ i, E i) ≥ 1 - N · p`. -/
theorem prob_forall_fin_const_ge (P : ProbSpace Ω R) {N : Nat}
    {E : Fin N → Ω → Prop} {p : R}
    (h : ∀ i : Fin N, 1 - p ≤ P.prob (E i)) :
    1 - ofNat R N * p ≤ P.prob (fun ω => ∀ i : Fin N, E i ω) := by
  have h1 := prob_forall_fin_ge P (f := fun _ : Fin N => p) h
  rw [finSum_const] at h1
  exact h1

/-- Simultaneous-success bound over `i < l` using `natSum`. -/
theorem prob_forall_nat_lt_ge (P : ProbSpace Ω R) {E : Nat → Ω → Prop} {f : Nat → R} :
    ∀ l : Nat, (∀ i, i < l → 1 - f i ≤ P.prob (E i)) →
      1 - natSum f l ≤ P.prob (fun ω => ∀ i, i < l → E i ω)
  | 0, _ => by
    have htrue : P.prob (fun ω => ∀ i, i < 0 → E i ω) = 1 := by
      apply OrderedField.le_antisymm (prob_le_one P _)
      rw [← P.prob_true]
      exact P.prob_mono (fun _ _ _ hi => absurd hi (Nat.not_lt_zero _))
    rw [htrue]
    show 1 - (0 : R) ≤ 1
    rw [OrderedField.sub_zero]
    exact OrderedField.le_refl 1
  | k + 1, h => by
    have hprev := prob_forall_nat_lt_ge P k (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hlast := h k (Nat.lt_succ_self k)
    have hinter := prob_inter_ge P hprev hlast
    refine OrderedField.le_trans hinter (P.prob_mono ?_)
    intro ω ⟨h1, h2⟩ i hi
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hlt | heq
    · exact h1 i hlt
    · subst heq; exact h2

end ProbSpace

section PaperProbDefs

variable {Ω R : Type} [SqrtField R]

/-- **Definition 2** (Appendix A, p. 13, corrected to standard scale parameter `B > 0`):
    A random variable `X : Ω → R` with expectation `μ` is `subgamma(σ, B)` with
    respect to a tail bound `tail : R → R` if `∀ ε ≥ 0, ℙ(|X - μ| ≥ ε) ≤ 2 · tail ε`.
    (In the paper, `tail ε = max(exp(-ε²/(2σ²)), exp(-ε/(2B)))`.) -/
def IsSubgamma (P : ProbSpace Ω R) (X : Ω → R) (μ : R) (tail : R → R) : Prop :=
  ∀ ε : R, (0 : R) ≤ ε →
    P.prob (fun ω => ε ≤ absVal (X ω - μ)) ≤ (2 : R) * tail ε

/-- Fixed-vector norm upper-preservation property (Lemma 4.3, Hypothesis (2)):
    for every fixed `x ∈ Rⁿ`, `ℙ(‖A x‖₂ ≤ 2 ‖x‖₂) ≥ 1 - p`. -/
def HasNormUpperBound {m n : Nat} (P : ProbSpace Ω R) (A : Ω → Mat R m n) (p : R) : Prop :=
  ∀ x : Vec R n, 1 - p ≤ P.prob (fun ω => norm (matVec (A ω) x) ≤ (2 : R) * norm x)

/-- Distributional JL lower tail for a random matrix `A`:
    for every fixed `x ∈ Rⁿ`, `ℙ(‖A x‖₂² ≥ (1 - α) ‖x‖₂²) ≥ 1 - p_jl`. -/
def HasDistJLLower {m n : Nat} (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (α p_jl : R) : Prop :=
  ∀ x : Vec R n, 1 - p_jl ≤ P.prob (fun ω => (1 - α) * normSq x ≤ normSq (matVec (A ω) x))

/-- Distributional JL upper tail for a random matrix `A` at distortion `ε` and failure `f`:
    for every fixed `x ∈ Rⁿ`, `ℙ(‖A x‖₂ ≤ (1 + ε) ‖x‖₂) ≥ 1 - f`. -/
def HasDistJLUpper {m n : Nat} (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (ε f : R) : Prop :=
  ∀ x : Vec R n, 1 - f ≤ P.prob (fun ω => norm (matVec (A ω) x) ≤ (1 + ε) * norm x)

/-- Operator-norm upper tail bound (Vershynin Cor. 5.35, used in Lemma 8.2):
    `ℙ(∀ x, ‖A x‖₂ ≤ M_A ‖x‖₂) ≥ 1 - p_op`. -/
def HasOpNormBound {m n : Nat} (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (M_A p_op : R) : Prop :=
  1 - p_op ≤ P.prob (fun ω => ∀ x : Vec R n, norm (matVec (A ω) x) ≤ M_A * norm x)

/-- A linear subspace of `Rⁿ` of dimension at most `d₀`, represented concretely as the
    span of `d₀` basis vectors `B : Fin d₀ → Vec R n`. -/
def inSpan {n d₀ : Nat} (B : Fin d₀ → Vec R n) (v : Vec R n) : Prop :=
  ∃ coeffs : Fin d₀ → R, ∀ j : Fin n, v j = finSum (fun r : Fin d₀ => coeffs r * B r j)

/-- Oblivious Subspace Embedding (OSE) property (used in Lemma 4.2):
    for any subspace of dimension `≤ d₀` (spanned by `B : Fin d₀ → Vec R n`),
    `ℙ(∀ v ∈ span(B), ‖A v‖₂ ≥ (1 - α) ‖v‖₂) ≥ 1 - p_sub`. -/
def HasObliviousSubspaceEmbedding {m n : Nat} (P : ProbSpace Ω R) (A : Ω → Mat R m n)
    (d₀ : Nat) (α p_sub : R) : Prop :=
  ∀ B : Fin d₀ → Vec R n,
    1 - p_sub ≤ P.prob (fun ω => ∀ v : Vec R n, inSpan B v →
      (1 - α) * norm v ≤ norm (matVec (A ω) v))

end PaperProbDefs

end CSGM
