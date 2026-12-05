# Formal Verification in Lean 4 (`flash-attn-b200`)

Machine-checked Lean 4 proofs for the core Blackwell (`sm_100a`) inline PTX numerical primitives and epilogue safety invariants in [`kernels/flash_tlx_fwd.py`](../kernels/flash_tlx_fwd.py) and [`docs/FORMAL_ERROR_ANALYSIS.md`](../docs/FORMAL_ERROR_ANALYSIS.md).

Zero external dependencies (pure Lean 4 standard library), zero `sorry`, and zero custom axioms (`native_decide` is **not** used).

## Verified Modules & Theorems

| Module | Scope | Key Machine-Checked Theorems |
|---|---|---|
| [`FlashAttnB200Formal/BF16.lean`](FlashAttnB200Formal/BF16.lean) | Exact IEEE-754 BF16 (`BitVec 16`) RNE semantics for `add.s16x2` + `fma.rn.relu.bf16x2` (`c0 = 0x3f3b`) | `stage2_lower_sat` (`0x0000 ↦ 0x002F`), `stage2_upper_sat` (`0x7B00 ↦ 0x7B86`), exact subnormal & normal exponent scale-invariance and monotonicity |
| [`FlashAttnB200Formal/FP32Sat.lean`](FlashAttnB200Formal/FP32Sat.lean) | Stage 1 `fma.rn.sat.f32` + `fma.rn.f32x2` (`rspan = 31488.0`, `rmag = 12582912.0`) + `prmt.b32 0x5410` | `stage1Prmt_le_max` (`pk ∈ [0x0000, 0x7B00]`), `stage1Prmt_zero`, `stage1Prmt_one`, `stage1Prmt_mono` |
| [`FlashAttnB200Formal/Theorem1ClampedExp2.lean`](FlashAttnB200Formal/Theorem1ClampedExp2.lean) | End-to-end **Theorem 1** for `_s2_exp2_bf16_clamped` over all IEEE-754 FP32 inputs | `theorem1_universal_bounds` (`0x002F ≤ y ≤ 0x7B86`), `theorem1_always_pos_finite`, `theorem1_monotone`, `theorem1_exact_lower_saturation`, `theorem1_exact_upper_saturation`, `theorem1_unclamped_upper_wrap`, `theorem1_unclamped_lower_borrow_wrap` |
| [`FlashAttnB200Formal/Theorem4Gauge.lean`](FlashAttnB200Formal/Theorem4Gauge.lean) | **Theorem 4** epilogue gauge overflow & underflow soundness | `theorem4_overflow_soundness` (any single saturated logit `s ≥ 124.06` strictly forces `l_i > 10^6` — zero silent wrap cancellation), `theorem4_all_nan_underflow_soundness` (all-`NaN` query rows up to `N = 32768` strictly satisfy `l_i < 10^-7`) |
| [`FlashAttnB200Formal/BarrierProtocol.lean`](FlashAttnB200Formal/BarrierProtocol.lean) | 2-CTA `SWAP_Q1_V0` + `KV=4` `mbarrier` ring buffer + Hardware CLC protocol | `ring_phase_flips_every_lap`, `ring_no_overwrite` (data-race freedom), `ring_deadlock_free`, `swapQ1V0_acyclic` (zero cycles in `Q0→V0→Q1` vs MMA), `clc_phase_lockstep` (5-consumer phase lockstep) |

## Building & Auditing

```bash
cd formal
lake build
```

To verify that no `sorry` or non-standard axioms are used:

```bash
lake env lean -c /dev/null --stdin <<'EOF'
import FlashAttnB200Formal
#print axioms FlashAttnB200Formal.Theorem1.theorem1_universal_bounds
#print axioms FlashAttnB200Formal.Theorem1.theorem1_monotone
#print axioms FlashAttnB200Formal.Theorem4.theorem4_overflow_soundness
#print axioms FlashAttnB200Formal.Theorem4.theorem4_all_nan_underflow_soundness
EOF
```
