import FlashAttnB200Formal.BF16
import FlashAttnB200Formal.FP32Sat
import FlashAttnB200Formal.Theorem1ClampedExp2

/-!
# Theorem 4 (Machine-Checked): Soundness of the Epilogue Gauge Overflow & Underflow Guards

Upgrades the overflow/underflow soundness claims of Theorem 4 in
`docs/FORMAL_ERROR_ANALYSIS.md` to machine-checked Lean 4 theorems over exact
dyadic values (`bf16ScaledNat x = val(x) * 2^133 ∈ Nat`).

Proven properties (zero `sorry`, zero custom axioms):
1. **Zero Silent Wrap Cancellation (Overflow Soundness):**
   For ANY attention row of ANY length `K`, if even ONE key saturates (`u_{j₀} = 1`,
   i.e. `s_{ij₀} ≥ 124.06` or `+∞`), then the row denominator `l_i = ∑_j w_j` satisfies
   `l_i > 10^6`, guaranteeing that the epilogue overflow guard (`l_i < 10^6`) trips
   and sets `KV_FAIL_MASK`.
2. **All-NaN / Total-Underflow Soundness:**
   For ANY attention row of length `K ≤ 32768` where every key flushes to `u = 0`
   (e.g., an all-`NaN` query row), `l_i < 10^-7`, guaranteeing that the epilogue
   underflow guard (`10^-7 < l_i`) trips and sets `KV_FAIL_MASK`.
-/

namespace FlashAttnB200Formal.Theorem4

open FlashAttnB200Formal.BF16
open FlashAttnB200Formal.FP32Sat
open FlashAttnB200Formal.Theorem1

/-- Exact integer value `val(x) * 2^133` for any non-negative finite BF16 pattern `x < 0x7F80`.
    - Subnormal (`e = 0`): `m * 2^-133 ↦ m`
    - Normal (`e ≥ 1`): `(128 + m) * 2^(e - 134) = (128 + m) * 2^(e - 1) * 2^-133 ↦ (128 + m) * 2^(e - 1)`
    This avoids any floating-point rounding axioms when summing attention weights. -/
def bf16ScaledNat (x : Bits16) : Nat :=
  let e := expField x
  let m := mantField x
  if e == 0 then m
  else (128 + m) * (2 ^ (e - 1))

/-- Exact row denominator `l_i * 2^133 = ∑_{u ∈ row} val(s2Exp2BF16Clamped u) * 2^133`. -/
def rowSumScaled (row : List UnitSat) : Nat :=
  row.foldl (fun acc u => acc + bf16ScaledNat (s2Exp2BF16Clamped u)) 0

private theorem foldl_add_shift (row : List UnitSat) (init : Nat) :
    row.foldl (fun acc u => acc + bf16ScaledNat (s2Exp2BF16Clamped u)) init =
    init + rowSumScaled row := by
  induction row generalizing init with
  | nil => simp [rowSumScaled]
  | cons u us ih =>
    simp only [List.foldl, rowSumScaled]
    rw [ih (init + bf16ScaledNat (s2Exp2BF16Clamped u)), ih (0 + bf16ScaledNat (s2Exp2BF16Clamped u))]
    omega

/-- Adding a single element `u ∈ row` contributes at least `bf16ScaledNat (s2Exp2BF16Clamped u)`
    to `rowSumScaled row` (because every clamped weight is non-negative — zero wrap cancellation!). -/
theorem rowSumScaled_ge_member (row : List UnitSat) (u : UnitSat) (hmem : u ∈ row) :
    bf16ScaledNat (s2Exp2BF16Clamped u) ≤ rowSumScaled row := by
  induction row with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [rowSumScaled, List.foldl]
    rw [foldl_add_shift]
    cases hmem with
    | head => omega
    | tail _ htail =>
      have hsub := ih htail
      omega

/-- Exact upper saturation weight `0x7B86` (`1.391536e+36`) strictly exceeds `10^6`
    (comparing `bf16ScaledNat 0x7B86 > 10^6 * 2^133`). -/
theorem upper_sat_gt_one_million :
    1000000 * (2 ^ 133) < bf16ScaledNat 0x7B86 := by
  decide

/-- **Theorem 4 (Overflow Guard Soundness):**
    If ANY single key `u ∈ row` saturates at the upper clamp (`u = UnitSat.one`, i.e.,
    `s_ij ≥ 124.06` or `+∞`), then the row denominator `l_i` strictly exceeds `10^6`
    (`10^6 * 2^133 < rowSumScaled row`), guaranteeing `KV_FAIL_MASK` trips with zero
    possibility of silent wrap cancellation regardless of all other logits in the row. -/
theorem theorem4_overflow_soundness (row : List UnitSat) (hmem : UnitSat.one ∈ row) :
    1000000 * (2 ^ 133) < rowSumScaled row := by
  have hge := rowSumScaled_ge_member row UnitSat.one hmem
  rw [theorem1_exact_upper_saturation] at hge
  exact Nat.lt_of_lt_of_le upper_sat_gt_one_million hge

/-- Exact lower saturation weight `0x002F` equals `47 * 2^-133`. -/
theorem lower_sat_scaled_eq : bf16ScaledNat 0x002F = 47 := by
  decide

/-- If every key in `row` flushes to `UnitSat.zero`, `rowSumScaled row = 47 * row.length`. -/
theorem rowSumScaled_all_zero (row : List UnitSat)
    (hall : ∀ u ∈ row, u = UnitSat.zero) :
    rowSumScaled row = 47 * row.length := by
  induction row with
  | nil => simp [rowSumScaled]
  | cons x xs ih =>
    have hx : x = UnitSat.zero := hall x (List.Mem.head xs)
    have hxs : ∀ u ∈ xs, u = UnitSat.zero := fun u hu => hall u (List.Mem.tail x hu)
    simp only [rowSumScaled, List.foldl]
    rw [foldl_add_shift, ih hxs, hx, theorem1_exact_lower_saturation, lower_sat_scaled_eq]
    simp only [List.length_cons]
    omega

/-- **Theorem 4 (All-NaN / Underflow Guard Soundness):**
    For any row of length `N ≤ 32768` where all keys flush to `u = 0` (e.g., an all-`NaN`
    query row), `l_i * 10^7 < 1` (i.e. `l_i < 10^-7`), guaranteeing the underflow guard
    `10^-7 < l_i` trips and sets `KV_FAIL_MASK`. -/
theorem theorem4_all_nan_underflow_soundness (row : List UnitSat)
    (hlen : row.length ≤ 32768)
    (hall : ∀ u ∈ row, u = UnitSat.zero) :
    rowSumScaled row * 10000000 < 2 ^ 133 := by
  rw [rowSumScaled_all_zero row hall]
  have hmax : 47 * 32768 * 10000000 < 2 ^ 133 := by decide
  have hle : 47 * row.length * 10000000 ≤ 47 * 32768 * 10000000 := by omega
  exact Nat.lt_of_le_of_lt hle hmax

end FlashAttnB200Formal.Theorem4
