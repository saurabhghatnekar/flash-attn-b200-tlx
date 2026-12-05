/-!
# Stage 1 PTX Semantics: `fma.rn.sat.f32` + `fma.rn.f32x2` + `prmt.b32 0x5410`

Models the hardware-saturated FP32 affine bit-packing stage of `_s2_exp2_bf16_clamped`
from `kernels/flash_tlx_fwd.py`:
```ptx
fma.rn.sat.f32 v0, $1, $3, $5;
mov.b64 rspan, 0x46f6000046f60000;   // 31488.0f
mov.b64 rmag,  0x4b4000004b400000;   // 12582912.0f = 1.5 * 2^23
fma.rn.f32x2 rd, rd, rspan, rmag;
prmt.b32 pk, v0, v1, 0x5410;
```

By PTX ISA §9.7.1.3, `fma.rn.sat.f32` saturates every IEEE-754 FP32 input
(including all finite floats, subnormals, `±∞`, and `NaN`) into `[0.0, 1.0]`:
- `NaN ↦ +0.0`
- `-∞` and any `a*x + b ≤ 0.0` `↦ +0.0`
- `+∞` and any `a*x + b ≥ 1.0` `↦ 1.0`

Because `rmag = 1.5 * 2^23` has FP32 ULP = `1.0` across `[1.5 * 2^23, 2^24)`
and `rspan = 31488 < 2^22`, `fma.rn.f32(u, 31488.0, 12582912.0)` rounds `31488 * u`
to the nearest integer `k ∈ [0, 31488]` (ties to even), yielding the exact IEEE-754
bit pattern `0x4B400000 + k`. `prmt.b32 ..., 0x5410` extracts the low 16 bits `k`.
-/

namespace FlashAttnB200Formal.FP32Sat

/-- PTX `rspan = 0x46F60000 = 31488.0f`. -/
def clampSpan : Nat := 31488

/-- PTX `rmag = 0x4B400000 = 12582912.0f = 1.5 * 2^23`. -/
def exp2MagicBits : Nat := 0x4B400000

/-- Exact rational value `num / den` guaranteed to lie in `[0, 1]` by `fma.rn.sat.f32`.
    Every finite FP32 number in `[0.0, 1.0]` is an exact dyadic rational `m / 2^e`
    satisfying `0 ≤ num ≤ den` and `0 < den`. -/
structure UnitSat where
  num : Nat
  den : Nat
  den_pos : 0 < den
  le_one : num ≤ den

/-- Saturated zero (`u = 0.0f`: produced by `s ≤ -121.94`, `-∞`, or `NaN`). -/
def UnitSat.zero : UnitSat where
  num := 0
  den := 1
  den_pos := by omega
  le_one := by omega

/-- Saturated one (`u = 1.0f`: produced by `s ≥ 124.06` or `+∞`). -/
def UnitSat.one : UnitSat where
  num := 1
  den := 1
  den_pos := by omega
  le_one := by omega

/-- Order relation `u₁ ≤ u₂` on `[0, 1]` via cross-multiplication (`n₁ * d₂ ≤ n₂ * d₁`). -/
def UnitSat.le (u₁ u₂ : UnitSat) : Prop :=
  u₁.num * u₂.den ≤ u₂.num * u₁.den

/-- Exact IEEE-754 round-to-nearest-even of `p / q` (for `q > 0`). -/
def rneDiv (p q : Nat) : Nat :=
  let k := p / q
  let r := p % q
  if 2 * r > q then k + 1
  else if 2 * r == q && (k &&& 1) == 1 then k + 1
  else k

/-- Exact integer offset `k = rne(31488 * u)` added to `0x4B400000` by `fma.rn.f32(u, rspan, rmag)`. -/
def stage1Offset (u : UnitSat) : Nat :=
  rneDiv (clampSpan * u.num) u.den

/-- Full 32-bit IEEE-754 FP32 bit pattern produced by `fma.rn.f32(u, 31488.0, 12582912.0)`. -/
def stage1FP32Bits (u : UnitSat) : Nat :=
  exp2MagicBits + stage1Offset u

/-- Low 16-bit lane extracted by `prmt.b32 pk, v0, v1, 0x5410`. -/
def stage1Prmt (u : UnitSat) : Nat :=
  stage1FP32Bits u &&& 0xFFFF

theorem rneDiv_le_bound (p q B : Nat) (hq : 0 < q) (hp : p ≤ B * q) :
    rneDiv p q ≤ B := by
  unfold rneDiv
  dsimp only
  have hdiv_le : p / q ≤ B := Nat.div_le_of_le_mul (by rw [Nat.mul_comm]; exact hp)
  by_cases hlt : p / q < B
  · split
    · omega
    · split <;> omega
  · have heq : p / q = B := by omega
    have hrem_zero : p % q = 0 := by
      have hdm := Nat.div_add_mod p q
      rw [heq] at hdm
      have hcomm : q * B = B * q := Nat.mul_comm q B
      omega
    rw [hrem_zero]
    split
    · omega
    · split
      · rename_i hcond
        simp only [Nat.mul_zero, Bool.and_eq_true, beq_iff_eq] at hcond
        omega
      · omega

/-- Every saturated FP32 value `u ∈ [0, 1]` maps to `k ≤ 31488 = 0x7B00`. -/
theorem stage1Offset_le_span (u : UnitSat) : stage1Offset u ≤ 0x7B00 := by
  unfold stage1Offset
  apply rneDiv_le_bound (clampSpan * u.num) u.den clampSpan u.den_pos
  exact Nat.mul_le_mul_left clampSpan u.le_one

/-- `prmt.b32 0x5410` extracts `stage1Offset u` verbatim because `exp2MagicBits = 0x4B400000`
    has zero low 16 bits and `stage1Offset u ≤ 0x7B00 < 0x10000`. -/
theorem stage1Prmt_eq_offset (u : UnitSat) : stage1Prmt u = stage1Offset u := by
  unfold stage1Prmt stage1FP32Bits exp2MagicBits
  have hle : stage1Offset u ≤ 0x7B00 := stage1Offset_le_span u
  have hmod : (0x4B400000 + stage1Offset u) % 65536 = stage1Offset u := by
    omega
  simpa [Nat.and_two_pow_sub_one_eq_mod (n := 16)] using hmod

/-- Main Stage 1 Range Invariant: `pk = prmt.b32 0x5410 ∈ [0x0000, 0x7B00]`. -/
theorem stage1Prmt_le_max (u : UnitSat) : stage1Prmt u ≤ 0x7B00 := by
  rw [stage1Prmt_eq_offset]
  exact stage1Offset_le_span u

/-- Exact lower endpoint: `u = 0.0 ⇒ pk = 0x0000`. -/
theorem stage1Prmt_zero : stage1Prmt UnitSat.zero = 0x0000 := by
  decide

/-- Exact upper endpoint: `u = 1.0 ⇒ pk = 0x7B00`. -/
theorem stage1Prmt_one : stage1Prmt UnitSat.one = 0x7B00 := by
  decide

/-- Round-to-nearest-even division is monotone in the rational value `p₁/q₁ ≤ p₂/q₂`. -/
theorem rneDiv_mono (p₁ q₁ p₂ q₂ : Nat) (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (hle : p₁ * q₂ ≤ p₂ * q₁) : rneDiv p₁ q₁ ≤ rneDiv p₂ q₂ := by
  unfold rneDiv
  dsimp only
  have hdm₁ := Nat.div_add_mod p₁ q₁
  have hdm₂ := Nat.div_add_mod p₂ q₂
  have hr₁ := Nat.mod_lt p₁ hq₁
  have hr₂ := Nat.mod_lt p₂ hq₂
  have hcross : (q₁ * (p₁ / q₁) + p₁ % q₁) * q₂ ≤ (q₂ * (p₂ / q₂) + p₂ % q₂) * q₁ := by
    rw [hdm₁, hdm₂]; exact hle
  have hk_le : p₁ / q₁ ≤ p₂ / q₂ := by
    apply Classical.byContradiction
    intro hgt
    have hk : p₂ / q₂ + 1 ≤ p₁ / q₁ := by omega
    have h1 : (q₂ * (p₂ / q₂ + 1)) * q₁ ≤ (q₁ * (p₁ / q₁)) * q₂ := by
      have ha : (q₂ * (p₂ / q₂ + 1)) * q₁ = (q₁ * q₂) * (p₂ / q₂ + 1) := by
        rw [Nat.mul_right_comm, Nat.mul_comm q₂ q₁]
      have hb : (q₁ * (p₁ / q₁)) * q₂ = (q₁ * q₂) * (p₁ / q₁) := by
        rw [Nat.mul_right_comm]
      rw [ha, hb]
      exact Nat.mul_le_mul_left (q₁ * q₂) hk
    have h2 : (q₂ * (p₂ / q₂) + p₂ % q₂) * q₁ < (q₂ * (p₂ / q₂ + 1)) * q₁ := by
      have : q₂ * (p₂ / q₂) + p₂ % q₂ < q₂ * (p₂ / q₂ + 1) := by
        rw [Nat.mul_add, Nat.mul_one]; omega
      exact Nat.mul_lt_mul_of_pos_right this hq₁
    have h3 : (q₁ * (p₁ / q₁)) * q₂ ≤ (q₁ * (p₁ / q₁) + p₁ % q₁) * q₂ := by
      rw [Nat.add_mul]; omega
    omega
  by_cases hlt : p₁ / q₁ < p₂ / q₂
  · split <;> (try split) <;> (try split) <;> (try split) <;> omega
  · have hkeq : p₁ / q₁ = p₂ / q₂ := by omega
    rw [hkeq] at hcross ⊢
    have hr_cross : (p₁ % q₁) * q₂ ≤ (p₂ % q₂) * q₁ := by
      have hcomm : q₁ * (p₂ / q₂) * q₂ = q₂ * (p₂ / q₂) * q₁ := by
        rw [Nat.mul_right_comm, Nat.mul_comm q₁ q₂, Nat.mul_right_comm]
      rw [Nat.add_mul, Nat.add_mul, hcomm] at hcross
      omega
    have hqcomm : q₁ * q₂ = q₂ * q₁ := Nat.mul_comm q₁ q₂
    have h2cross : (2 * (p₁ % q₁)) * q₂ ≤ (2 * (p₂ % q₂)) * q₁ := by
      rw [Nat.mul_assoc, Nat.mul_assoc]; exact Nat.mul_le_mul_left 2 hr_cross
    by_cases h1 : 2 * (p₁ % q₁) > q₁
    · simp only [h1, ↓reduceIte]
      by_cases h2 : 2 * (p₂ % q₂) > q₂
      · simp only [h2, ↓reduceIte]; omega
      · have hlt1 : q₁ * q₂ < (2 * (p₁ % q₁)) * q₂ := Nat.mul_lt_mul_of_pos_right h1 hq₂
        have hle2 : (2 * (p₂ % q₂)) * q₁ ≤ q₂ * q₁ := Nat.mul_le_mul_right q₁ (by omega)
        omega
    · simp only [h1, ↓reduceIte]
      by_cases h2 : (2 * (p₁ % q₁) == q₁ && (p₂ / q₂ &&& 1) == 1) = true
      · simp only [h2, ↓reduceIte]
        have h2eq : 2 * (p₁ % q₁) = q₁ := by
          simp only [Bool.and_eq_true, beq_iff_eq] at h2; exact h2.1
        have hkodd : (p₂ / q₂ &&& 1) = 1 := by
          simp only [Bool.and_eq_true, beq_iff_eq] at h2; exact h2.2
        by_cases h3 : 2 * (p₂ % q₂) > q₂
        · simp only [h3, ↓reduceIte]; omega
        · simp only [h3, ↓reduceIte]
          have h2r2_ge : q₂ ≤ 2 * (p₂ % q₂) := by
            apply Classical.byContradiction
            intro hlt2
            have : (2 * (p₂ % q₂)) * q₁ < q₂ * q₁ := Nat.mul_lt_mul_of_pos_right (by omega) hq₁
            rw [h2eq] at h2cross
            omega
          have h2r2_eq : 2 * (p₂ % q₂) = q₂ := by omega
          have h4 : (2 * (p₂ % q₂) == q₂ && (p₂ / q₂ &&& 1) == 1) = true := by
            simp [h2r2_eq, hkodd]
          simp only [h4, ↓reduceIte]; omega
      · rw [ite_eq_right h2]
        split
        · omega
        · split <;> omega

/-- Stage 1 is monotonically non-decreasing: `u₁ ≤ u₂ ⇒ pk(u₁) ≤ pk(u₂)`. -/
theorem stage1Prmt_mono (u₁ u₂ : UnitSat) (hle : UnitSat.le u₁ u₂) :
    stage1Prmt u₁ ≤ stage1Prmt u₂ := by
  rw [stage1Prmt_eq_offset, stage1Prmt_eq_offset]
  unfold stage1Offset
  apply rneDiv_mono _ _ _ _ u₁.den_pos u₂.den_pos
  unfold UnitSat.le at hle
  rw [Nat.mul_assoc, Nat.mul_assoc]
  exact Nat.mul_le_mul_left clampSpan hle

end FlashAttnB200Formal.FP32Sat
