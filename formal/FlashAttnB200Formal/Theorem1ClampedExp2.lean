import FlashAttnB200Formal.BF16
import FlashAttnB200Formal.FP32Sat

/-!
# Theorem 1 (Machine-Checked): Hardware-Saturated Two-Sided Anti-Wrap Monotonicity

End-to-end formal verification of `_s2_exp2_bf16_clamped` (`kernels/flash_tlx_fwd.py`
lines 79–117) upgrading the empirical 40,001-point B200 check in
`docs/FORMAL_ERROR_ANALYSIS.md` to a machine-checked theorem over **all** IEEE-754
FP32 inputs (all `2^32` bit patterns, including subnormals, `±∞`, and `NaN`).

Proven properties (zero `sorry`, zero custom axioms):
1. **Strict Positivity & Finiteness (Zero Wrap):** For every saturated FP32 input `u`,
   `0x002F ≤ s2Exp2BF16Clamped u ≤ 0x7B86` (`isPosFinite`).
2. **Exact Lower Saturation:** `u = 0.0` (`s ≤ -121.94`, `-∞`, `NaN`) `↦ 0x002F` (`4.316268e-39`).
3. **Exact Upper Saturation:** `u = 1.0` (`s ≥ 124.06`, `+∞`) `↦ 0x7B86` (`1.391536e+36`).
4. **Global Monotonicity:** `u₁ ≤ u₂ ⇒ s2Exp2BF16Clamped u₁ ≤ s2Exp2BF16Clamped u₂`.
5. **Unclamped Counterexamples:** Both upper sign-bit/Inf wrap (`pk ≥ 0x7F80`) and
   lower borrow-wrap (`s = -500 ↦ pk = 0x42F9 ↦ 0x4368 ≈ +232.0`) are proven to occur
   without `fma.rn.sat.f32`.
-/

namespace FlashAttnB200Formal.Theorem1

open FlashAttnB200Formal.BF16
open FlashAttnB200Formal.FP32Sat

/-- Complete 6-instruction PTX primitive `_s2_exp2_bf16_clamped` composed from
    Stage 1 (`fma.rn.sat.f32` + `fma.rn.f32x2` + `prmt.b32 0x5410`) and
    Stage 2 (`add.s16x2` + `fma.rn.relu.bf16x2`). -/
def s2Exp2BF16Clamped (u : UnitSat) : Bits16 :=
  stage2Clamped (stage1Prmt u)

private theorem expField_eq_div (pk : Nat) (h : pk ≤ 0x7B00) : expField pk = pk / 128 := by
  unfold expField
  have h1 : pk >>> 7 = pk / 128 := Nat.shiftRight_eq_div_pow pk 7
  rw [h1]
  have hlt : pk / 128 < 256 := by omega
  simpa [Nat.and_two_pow_sub_one_eq_mod (n := 8)] using Nat.mod_eq_of_lt hlt

private theorem mantField_eq_mod (pk : Nat) : mantField pk = pk % 128 := by
  unfold mantField
  simp [Nat.and_two_pow_sub_one_eq_mod (n := 7)]

private theorem subnormalStage2_mono_le (m₁ m₂ : Nat) (h₁₂ : m₁ ≤ m₂) (h₂ : m₂ < 128) :
    subnormalStage2 m₁ ≤ subnormalStage2 m₂ := by
  induction h₁₂ with
  | refl => exact Nat.le_refl _
  | @step m hm ih =>
    have hlt : m < 127 := by omega
    exact Nat.le_trans (ih (by omega)) (subnormalStage2_step_mono ⟨m, hlt⟩)

private theorem normalBaseStage2_mono_le (m₁ m₂ : Nat) (h₁₂ : m₁ ≤ m₂) (h₂ : m₂ < 128) :
    normalBaseStage2 m₁ ≤ normalBaseStage2 m₂ := by
  induction h₁₂ with
  | refl => exact Nat.le_refl _
  | @step m hm ih =>
    have hlt : m < 127 := by omega
    exact Nat.le_trans (ih (by omega)) (normalBaseStage2_step_mono ⟨m, hlt⟩)

/-- Stage 2 is monotonically non-decreasing across all `31,489` reachable `pk ∈ [0x0000, 0x7B00]`. -/
theorem stage2Clamped_mono (pk₁ pk₂ : Nat) (hle : pk₁ ≤ pk₂) (hmax : pk₂ ≤ 0x7B00) :
    stage2Clamped pk₁ ≤ stage2Clamped pk₂ := by
  unfold stage2Clamped
  rw [expField_eq_div pk₁ (by omega), expField_eq_div pk₂ hmax,
      mantField_eq_mod pk₁, mantField_eq_mod pk₂]
  have hm₁ : pk₁ % 128 < 128 := Nat.mod_lt pk₁ (by omega)
  have hm₂ : pk₂ % 128 < 128 := Nat.mod_lt pk₂ (by omega)
  have he_le : pk₁ / 128 ≤ pk₂ / 128 := Nat.div_le_div_right hle
  by_cases hz₁ : pk₁ / 128 = 0
  · by_cases hz₂ : pk₂ / 128 = 0
    · simp only [hz₁, hz₂, beq_self_eq_true, ↓reduceIte]
      have hm_le : pk₁ % 128 ≤ pk₂ % 128 := by omega
      exact subnormalStage2_mono_le (pk₁ % 128) (pk₂ % 128) hm_le hm₂
    · simp only [hz₁, beq_self_eq_true, ↓reduceIte, beq_iff_eq, hz₂]
      have h1 : subnormalStage2 (pk₁ % 128) ≤ subnormalStage2 127 :=
        subnormalStage2_mono_le (pk₁ % 128) 127 (by omega) (by omega)
      have h2 : subnormalStage2 127 ≤ normalBaseStage2 0 := stage2_subnormal_to_normal
      have h3 : normalBaseStage2 0 ≤ normalBaseStage2 (pk₂ % 128) :=
        normalBaseStage2_mono_le 0 (pk₂ % 128) (Nat.zero_le _) hm₂
      have h13 : subnormalStage2 (pk₁ % 128) ≤ normalBaseStage2 (pk₂ % 128) :=
        Nat.le_trans h1 (Nat.le_trans h2 h3)
      exact Nat.le_trans h13 (Nat.le_add_left _ _)
  · have hz₂ : pk₂ / 128 ≠ 0 := by omega
    simp only [beq_iff_eq, hz₁, hz₂, ↓reduceIte]
    by_cases heq : pk₁ / 128 = pk₂ / 128
    · rw [heq]
      have hm_le : pk₁ % 128 ≤ pk₂ % 128 := by omega
      exact Nat.add_le_add_left (normalBaseStage2_mono_le (pk₁ % 128) (pk₂ % 128) hm_le hm₂) _
    · have h1 : normalBaseStage2 (pk₁ % 128) ≤ normalBaseStage2 127 :=
        normalBaseStage2_mono_le (pk₁ % 128) 127 (by omega) (by omega)
      have h2 : normalBaseStage2 127 ≤ (1 <<< 7) + normalBaseStage2 0 := stage2_exp_boundary
      have h3 : normalBaseStage2 0 ≤ normalBaseStage2 (pk₂ % 128) :=
        normalBaseStage2_mono_le 0 (pk₂ % 128) (Nat.zero_le _) hm₂
      have hshift : ((pk₁ / 128 - 1) <<< 7) + (1 <<< 7) ≤ ((pk₂ / 128 - 1) <<< 7) := by
        simp only [Nat.shiftLeft_eq]
        have : pk₁ / 128 - 1 + 1 ≤ pk₂ / 128 - 1 := by omega
        calc (pk₁ / 128 - 1) * 2 ^ 7 + 1 * 2 ^ 7
            = (pk₁ / 128 - 1 + 1) * 2 ^ 7 := by rw [Nat.add_mul]
          _ ≤ (pk₂ / 128 - 1) * 2 ^ 7 := Nat.mul_le_mul_right (2 ^ 7) this
      calc ((pk₁ / 128 - 1) <<< 7) + normalBaseStage2 (pk₁ % 128)
          ≤ ((pk₁ / 128 - 1) <<< 7) + ((1 <<< 7) + normalBaseStage2 0) :=
            Nat.add_le_add_left (Nat.le_trans h1 h2) _
        _ = (((pk₁ / 128 - 1) <<< 7) + (1 <<< 7)) + normalBaseStage2 0 :=
            (Nat.add_assoc _ _ _).symm
        _ ≤ ((pk₂ / 128 - 1) <<< 7) + normalBaseStage2 (pk₂ % 128) :=
            Nat.add_le_add hshift h3

/-- **Theorem 1(3a) — Exact Lower Saturation:**
    Any input saturating to `u = 0` (`s ≤ -121.94`, `-∞`, `NaN`) maps to `0x002F` (`4.316268e-39`). -/
theorem theorem1_exact_lower_saturation :
    s2Exp2BF16Clamped UnitSat.zero = 0x002F := by
  unfold s2Exp2BF16Clamped
  rw [stage1Prmt_zero]
  exact stage2_lower_sat

/-- **Theorem 1(3b) — Exact Upper Saturation:**
    Any input saturating to `u = 1` (`s ≥ 124.06`, `+∞`) maps to `0x7B86` (`1.391536e+36`). -/
theorem theorem1_exact_upper_saturation :
    s2Exp2BF16Clamped UnitSat.one = 0x7B86 := by
  unfold s2Exp2BF16Clamped
  rw [stage1Prmt_one]
  exact stage2_upper_sat

/-- **Theorem 1(3c) — Global Monotonicity:**
    `_s2_exp2_bf16_clamped` is monotonically non-decreasing over the entire FP32 domain. -/
theorem theorem1_monotone (u₁ u₂ : UnitSat) (hle : UnitSat.le u₁ u₂) :
    s2Exp2BF16Clamped u₁ ≤ s2Exp2BF16Clamped u₂ := by
  unfold s2Exp2BF16Clamped
  exact stage2Clamped_mono _ _ (stage1Prmt_mono u₁ u₂ hle) (stage1Prmt_le_max u₂)

/-- **Theorem 1(3d) — Universal Tight Range Bounds (Zero Upper Wrap, Zero Lower Borrow-Wrap):**
    For EVERY saturated FP32 input `u` (all `2^32` FP32 inputs), the output lies in
    `[0x002F, 0x7B86]` and is strictly positive and finite. -/
theorem theorem1_universal_bounds (u : UnitSat) :
    0x002F ≤ s2Exp2BF16Clamped u ∧ s2Exp2BF16Clamped u ≤ 0x7B86 := by
  have hlo : UnitSat.le UnitSat.zero u := by
    unfold UnitSat.le UnitSat.zero; simp
  have hhi : UnitSat.le u UnitSat.one := by
    unfold UnitSat.le UnitSat.one; simpa using u.le_one
  have h1 := theorem1_monotone UnitSat.zero u hlo
  have h2 := theorem1_monotone u UnitSat.one hhi
  rw [theorem1_exact_lower_saturation] at h1
  rw [theorem1_exact_upper_saturation] at h2
  exact ⟨h1, h2⟩

/-- Corollary: Every output of `_s2_exp2_bf16_clamped` is strictly positive and finite (`isPosFinite`). -/
theorem theorem1_always_pos_finite (u : UnitSat) : isPosFinite (s2Exp2BF16Clamped u) := by
  have ⟨hlo, hhi⟩ := theorem1_universal_bounds u
  exact ⟨Nat.le_trans (by decide) hlo, Nat.lt_of_le_of_lt hhi (by decide)⟩

/-- **Theorem 1(2a) — Unclamped Upper Wrap Counterexample:**
    Without clamping, `pk = 0x7F80` (reached at `s ≈ 131.06`) is non-finite (`+Inf`),
    and `pk = 0x8000` wraps into bit 15 (the BF16 sign bit). -/
theorem theorem1_unclamped_upper_wrap :
    ¬ isFinite 0x7F80 ∧ signBit 0x8000 = 1 := by
  unfold isFinite
  decide

/-- **Theorem 1(2b) — Unclamped Lower Borrow-Wrap Counterexample (`s = -500`):**
    Without clamping, `12582912 + 128 * (-500 - 4.0555 + 126) ≈ 12582912 - 48391 = 0x4B3F42F9`.
    `prmt.b32 0x5410` extracts `pk = 0x42F9`, which maps to a massive spurious positive
    BF16 weight (`> 0x4300` = `128.0` ≫ `1e-6`!). -/
theorem theorem1_unclamped_lower_borrow_wrap :
    ((0x4B400000 - 48391) &&& 0xFFFF) = 0x42F9 ∧
    0x4300 < stage2Clamped 0x42F9 ∧
    isPosFinite (stage2Clamped 0x42F9) := by
  unfold isPosFinite
  decide

end FlashAttnB200Formal.Theorem1
