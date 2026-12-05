/-!
# Exact IEEE-754 BF16 (`BitVec 16`) Semantics for `_s2_exp2_bf16_clamped`

Models the 16-bit BFloat16 bit-level representation and exact infinite-precision
round-to-nearest-even (RNE) semantics of NVIDIA Blackwell PTX `fma.rn.relu.bf16`
with zero floating-point axioms and zero external dependencies.

Target inline PTX from `kernels/flash_tlx_fwd.py`:
```ptx
prmt.b32 pk, v0, v1, 0x5410;
mov.b32 mk, 0x00400040;
add.s16x2 uu, pk, mk;
mov.b32 c0, 0x3f3b3f3b;
fma.rn.relu.bf16x2 pk, uu, c0, pk;
```
-/

namespace FlashAttnB200Formal.BF16

/-- Raw 16-bit BFloat16 pattern. -/
abbrev Bits16 := Nat

/-- Sign bit of a 16-bit BF16 pattern (0 = non-negative, 1 = negative). -/
def signBit (x : Bits16) : Nat := (x >>> 15) &&& 1

/-- 8-bit biased exponent field of a 16-bit BF16 pattern (`0..255`). -/
def expField (x : Bits16) : Nat := (x >>> 7) &&& 0xFF

/-- 7-bit trailing significand field of a 16-bit BF16 pattern (`0..127`). -/
def mantField (x : Bits16) : Nat := x &&& 0x7F

/-- A 16-bit BF16 pattern is finite iff its exponent field is strictly less than `0xFF`. -/
def isFinite (x : Bits16) : Prop := x < 0x10000 ∧ expField x < 0xFF

/-- A 16-bit BF16 pattern is strictly positive and finite iff `0x0001 ≤ x < 0x7F80`. -/
def isPosFinite (x : Bits16) : Prop := 0x0001 ≤ x ∧ x < 0x7F80

/-- PTX constant `c0 = 0x3f3b = bf16(0.73046875) = 187 / 256`. -/
def c0Bits : Bits16 := 0x3f3b

/-- Exact numerator of `c0 = 187 / 256` (`exp = 126`, `mant = 59`, `(128 + 59) * 2^-8 = 187 / 256`). -/
def c0Num : Nat := 187

/-- PTX `add.s16` half-bin offset `0x0040`. -/
def halfBinMask : Bits16 := 0x0040

/-- Exact IEEE-754 RNE rounding of a non-negative dyadic rational `num / 2^shift`
    with `num ≥ 0`, returning the rounded integer `q`. -/
def rneDivPow2 (num shift : Nat) : Nat :=
  let q := num >>> shift
  let mask := (1 <<< shift) - 1
  let rem := num &&& mask
  let half := 1 <<< (shift - 1)
  if shift == 0 then num
  else if rem > half then q + 1
  else if rem == half && (q &&& 1) == 1 then q + 1
  else q

/--
Exact IEEE-754 RNE evaluation of `fma.rn.relu.bf16(uu, 0x3f3b, pk)` for any
non-negative finite `pk ∈ [0x0000, 0x7B00]` where `uu = pk + 0x0040`.

Because `c0 = 187 / 256` and `pk`, `uu` are both non-negative finite BF16 numbers
with exponents in `[0, 246]`:
- For subnormal `pk` (`e = 0`, `m ∈ [0, 127]`):
  - `pk = m * 2^-133`
  - If `m < 64`: `uu = (m + 64) * 2^-133` (subnormal), so
    `uu * c0 + pk = (187 * (m + 64) + 256 * m) * 2^-141`.
    Here `187*64 = 11968` and `187*127 + 256*63 = 39877 < 65536 = 2^16`.
    - If `num < 32768` (`2^15`, i.e., `< 2^-126`), result is subnormal with ULP `2^-133` (`shift = 8`).
    - If `32768 ≤ num < 65536`, result is normal with `e = 1` (`2^-126`, ULP `2^-133`, `shift = 8`).
  - If `64 ≤ m ≤ 127`: `uu` has `e = 1`, `mant = m - 64`, so `uu = (64 + m) * 2^-133`!
    Wait: for `e = 1`, `bf16(1, m - 64) = (128 + m - 64) * 2^-133 = (64 + m) * 2^-133` —
    the EXACT SAME formula `(m + 64) * 2^-133`!
    For `64 ≤ m ≤ 127`, `num = 187*(m + 64) + 256*m ∈ [40320, 68229]`:
    - If `num < 65536` (`< 2^-125`): normal `e = 1`, ULP `2^-133` (`shift = 8`).
    - If `num ≥ 65536` (`∈ [2^-125, 2^-124)`): normal `e = 2`, ULP `2^-132` (`shift = 9`).
- For normal `pk` (`1 ≤ e ≤ 246`, `m ∈ [0, 127]`):
  - `pk = (128 + m) * 2^(e - 134)`
  - If `m < 64`: `uu = (128 + m + 64) * 2^(e - 134) = (192 + m) * 2^(e - 134)`.
  - If `m ≥ 64`: `uu` carries into exponent `e + 1` with mantissa `m - 64`, so
    `uu = (128 + m - 64) * 2^(e + 1 - 134) = (128 + 2*m) * 2^(e - 134)`.
  - Let `uuScaled = if m < 64 then 192 + m else 128 + 2 * m`.
    Then exact infinite-precision FMA is:
    `val = (187 * uuScaled + 256 * (128 + m)) * 2^(e - 142)`.
    Let `N(m) = 187 * uuScaled + 256 * (128 + m)`.
    Since `68672 ≤ N(m) ≤ 136709` for all `m ∈ [0, 127]`:
    - If `N(m) < 131072` (`2^17`): `val ∈ [2^(e-126), 2^(e-125))`, so unbiased exp is `e - 126`,
      biased exp is `e + 1`, and ULP is `2^(e - 133)` (`shift = 9`).
    - If `N(m) ≥ 131072`: `val ∈ [2^(e-125), 2^(e-124))`, so unbiased exp is `e - 125`,
      biased exp is `e + 2`, and ULP is `2^(e - 132)` (`shift = 10`).
    (With carry-out if rounded mantissa reaches 256.)
-/
def subnormalStage2 (m : Nat) : Bits16 :=
  let num := 187 * (m + 64) + 256 * m
  if num < 65536 then
    let q := rneDivPow2 num 8
    if q < 128 then q
    else if q < 256 then (1 <<< 7) ||| (q - 128)
    else (2 <<< 7)
  else
    let q := rneDivPow2 num 9
    if q < 256 then (2 <<< 7) ||| (q - 128)
    else (3 <<< 7)

/-- Base `e = 1` normal mantissa output (`128 ≤ pk ≤ 255`). -/
def normalBaseStage2 (m : Nat) : Bits16 :=
  let uuScaled := if m < 64 then 192 + m else 128 + 2 * m
  let num := 187 * uuScaled + 256 * (128 + m)
  if num < 131072 then
    let q := rneDivPow2 num 9
    if q < 256 then (2 <<< 7) ||| (q - 128)
    else (3 <<< 7)
  else
    let q := rneDivPow2 num 10
    if q < 256 then (3 <<< 7) ||| (q - 128)
    else (4 <<< 7)

/-- Full Stage 2 PTX primitive (`add.s16x2` + `fma.rn.relu.bf16x2`) on `pk ∈ [0x0000, 0x7B00]`. -/
def stage2Clamped (pk : Bits16) : Bits16 :=
  let e := expField pk
  let m := mantField pk
  if e == 0 then
    subnormalStage2 m
  else
    ((e - 1) <<< 7) + normalBaseStage2 m

/-- Exact lower-saturation bit pattern: `pk = 0x0000 ↦ 0x002F` (`4.316268e-39`). -/
theorem stage2_lower_sat : stage2Clamped 0x0000 = 0x002F := by
  decide

/-- Exact upper-saturation bit pattern: `pk = 0x7B00 ↦ 0x7B86` (`1.391536e+36`). -/
theorem stage2_upper_sat : stage2Clamped 0x7B00 = 0x7B86 := by
  decide

/-- All 128 subnormal inputs `m < 128` produce outputs in `[0x002F, 0x0105]`. -/
theorem subnormalStage2_bounds : ∀ m : Fin 128,
    0x002F ≤ subnormalStage2 m.val ∧ subnormalStage2 m.val ≤ 0x0105 := by
  decide

/-- Subnormal Stage 2 is monotonically non-decreasing on all `m < 127`. -/
theorem subnormalStage2_step_mono : ∀ m : Fin 127,
    subnormalStage2 m.val ≤ subnormalStage2 (m.val + 1) := by
  decide

/-- Base normal (`e = 1`) outputs for all 128 mantissas lie in `[0x0106, 0x0186]`. -/
theorem normalBaseStage2_bounds : ∀ m : Fin 128,
    0x0106 ≤ normalBaseStage2 m.val ∧ normalBaseStage2 m.val ≤ 0x0186 := by
  decide

/-- Base normal (`e = 1`) is monotonically non-decreasing on all `m < 127`. -/
theorem normalBaseStage2_step_mono : ∀ m : Fin 127,
    normalBaseStage2 m.val ≤ normalBaseStage2 (m.val + 1) := by
  decide

/-- Continuity across the subnormal → normal boundary (`0x007F → 0x0080`). -/
theorem stage2_subnormal_to_normal :
    subnormalStage2 127 ≤ normalBaseStage2 0 := by
  decide

/-- Continuity across every normal exponent boundary (`(e, 127) → (e + 1, 0)`). -/
theorem stage2_exp_boundary :
    normalBaseStage2 127 ≤ (1 <<< 7) + normalBaseStage2 0 := by
  decide

/-- Exact value of `normalBaseStage2 0` (used for the `pk = 0x7B00` upper endpoint). -/
theorem normalBaseStage2_zero : normalBaseStage2 0 = 0x0106 := by
  decide

end FlashAttnB200Formal.BF16
