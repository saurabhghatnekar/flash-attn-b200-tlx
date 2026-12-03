"""CPU-runnable unit tests for API exports, validation, FakeTensor custom_op shapes,
Theorem 1 hardware-saturated PTX bit-math, and verified B200 artifact invariants.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def test_package_exports():
    import kernels
    from kernels import flash_tlx_attn

    assert callable(flash_tlx_attn)
    assert "flash_tlx_attn" in kernels.__all__
    assert hasattr(torch.ops.flash_tlx, "fwd")
    assert hasattr(torch.ops.flash_tlx, "bwd")


@pytest.mark.parametrize(
    "q_shape,k_shape,v_shape,dtype,err_substr",
    [
        ((2, 512, 16), (2, 512, 16, 128), (2, 512, 16, 128), torch.bfloat16, "4D"),
        ((2, 512, 16, 128), (2, 512, 16, 128), (2, 512, 16, 128), torch.float16, "bfloat16"),
        ((2, 512, 16, 64), (2, 512, 16, 64), (2, 512, 16, 64), torch.bfloat16, "head_dim=128"),
        ((2, 512, 16, 128), (2, 512, 5, 128), (2, 512, 5, 128), torch.bfloat16, "divisible"),
        ((2, 512, 16, 128), (2, 256, 16, 128), (2, 256, 16, 128), torch.bfloat16, "Incompatible"),
        ((0, 512, 16, 128), (0, 512, 16, 128), (0, 512, 16, 128), torch.bfloat16, "positive"),
        ((2, 512, 16, 128), (2, 512, 16, 128), (2, 512, 16, 128), torch.bfloat16, "CUDA"),
    ],
)
def test_input_validation_raises_value_error(q_shape, k_shape, v_shape, dtype, err_substr):
    from kernels import flash_tlx_attn

    q = torch.empty(q_shape, dtype=dtype)
    k = torch.empty(k_shape, dtype=dtype)
    v = torch.empty(v_shape, dtype=dtype)
    with pytest.raises(ValueError, match=err_substr):
        flash_tlx_attn(q, k, v, causal=True)


@pytest.mark.parametrize(
    "B,N,Hq,Hkv,causal,safe",
    [
        (2, 1024, 16, 16, False, True),
        (2, 1500, 16, 4, True, True),
        (1, 300, 16, 1, True, False),
    ],
)
def test_custom_op_meta_fake_tensor_fwd_and_bwd(B, N, Hq, Hkv, causal, safe):
    """Verify FakeTensor registration supports torch.compile tracing for fwd + bwd."""
    from kernels import flash_tlx_attn

    q = torch.empty((B, N, Hq, 128), device="meta", dtype=torch.bfloat16, requires_grad=True)
    k = torch.empty((B, N, Hkv, 128), device="meta", dtype=torch.bfloat16, requires_grad=True)
    v = torch.empty((B, N, Hkv, 128), device="meta", dtype=torch.bfloat16, requires_grad=True)
    tc = torch.empty((), device="meta", dtype=torch.int64) if safe else None

    out = flash_tlx_attn(q, k, v, causal=causal, safe_fallback=safe, trip_counter=tc)
    assert out.shape == q.shape
    assert out.dtype == torch.bfloat16

    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.empty_like(out))
    assert dq.shape == q.shape and dq.dtype == torch.bfloat16
    assert dk.shape == k.shape and dk.dtype == torch.bfloat16
    assert dv.shape == v.shape and dv.dtype == torch.bfloat16


def test_theorem1_ptx_saturated_clamp_bit_exactness():
    """Bit-accurate simulation of `_s2_exp2_bf16` vs hardware-saturated `_s2_exp2_bf16_clamped`."""
    gauge = 4.055517269
    magic = np.float32(12582912.0)  # 0x4B400000
    span = np.float32(31488.0)  # 0x46F60000 -> [0x4B400000, 0x4B407B00]
    b2m_raw = np.float32(12582912.0 + 128.0 * (126.0 - gauge))
    assert float(b2m_raw) - 12582912.0 == 15609.0  # FP32 rounding of B2M offset

    def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
        u = x.view(np.uint32)
        lsb = (u >> 16) & 1
        return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)

    def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
        return (np.asarray(u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)

    def ptx_tail(v_f32: np.ndarray) -> np.ndarray:
        pk = (v_f32.view(np.uint32) & np.uint32(0xFFFF)).astype(np.uint16)
        uu = ((pk.astype(np.int32) + 0x0040) & 0xFFFF).astype(np.uint16)
        c0 = bf16_bits_to_f32(np.array(0x3F3B, dtype=np.uint16))
        with np.errstate(invalid="ignore", over="ignore"):
            y = np.maximum(bf16_bits_to_f32(uu) * c0 + bf16_bits_to_f32(pk), np.float32(0.0))
        return bf16_bits_to_f32(f32_to_bf16_bits(y)).astype(np.float64)

    xs = np.linspace(-1000.0, 1000.0, 40001, dtype=np.float32)
    v_raw = (xs * np.float32(128.0) + b2m_raw).astype(np.float32)
    # Hardware fma.rn.sat.f32 flushes NaN -> 0.0 and saturates to [0.0, 1.0]
    u_sat = xs * np.float32(128.0 / 31488.0) + np.float32(15609.0 / 31488.0)
    u_sat = np.where(np.isnan(u_sat), np.float32(0.0), np.clip(u_sat, np.float32(0.0), np.float32(1.0)))
    v_sat = (u_sat * span + magic).astype(np.float32)

    y_raw = ptx_tail(v_raw)
    y_sat = ptx_tail(v_sat)

    in_win = (xs >= -30.0) & (xs <= 119.0)
    assert np.array_equal(y_raw[in_win], y_sat[in_win]), "Clamped and raw must match bit-for-bit on [-30, 119]"

    over = xs >= 125.0
    assert np.all(np.isfinite(y_sat[over]))
    assert np.allclose(y_sat[over], 1.3915355580873338e36, rtol=1e-6)

    under = xs <= -122.0
    assert np.all(np.isfinite(y_sat[under]))
    assert np.max(y_sat[under]) < 1e-37  # Zero lower borrow-wrap!


def test_verified_b200_json_artifacts_integrity():
    """Guard against accidental corruption or regression in committed B200 JSON artifacts."""
    if not (ROOT / "results_error_analysis.json").exists():
        pytest.skip("Repo JSON artifacts not mounted in minimal container")
    ea = json.loads((ROOT / "results_error_analysis.json").read_text())
    assert ea["theorem1_s2_exp2_profile"]["sweep_points"] == 40001
    assert ea["theorem1_s2_exp2_profile"]["clamped_overflow_all_finite"] is True
    assert ea["theorem1_s2_exp2_profile"]["clamped_underflow_all_finite"] is True
    assert ea["theorem4_gauge_2d_map"]["total_points"] == 34
    assert ea["theorem4_gauge_2d_map"]["missed_failures"] == 0
    assert ea["theorem4_gauge_2d_map"]["all_safe_passed"] is True

    pv = json.loads((ROOT / "results_production_verify.json").read_text())
    assert pv["all_passed"] is True
    assert len(pv["cuda_graph_recovery"]) == 14

    s24 = json.loads((ROOT / "results_safe_24case.json").read_text())
    assert s24["summary"]["all_24"]["our_tlx_safe_prep_vs_fa4_pct"] > 9.0

    hw = json.loads((ROOT / "results_hw_attribution.json").read_text())
    assert hw["gpu_specs"]["peak_bf16_boost_tflops"] == 2382.4
    assert all(v["our_tlx"]["interleaved"] for v in hw["power_and_roofline"].values())
    sass_safe_fwd = hw["sass_ptx_attribution"]["our_1cta_clc_causal_fwd_safe"]["sass_mix"]
    assert sass_safe_fwd["FMNMX"] == 0 and sass_safe_fwd["FFMA_SAT"] == 512
    sass_safe_bwd = hw["sass_ptx_attribution"]["our_2cta_causal_bwd_safe"]["sass_mix"]
    assert sass_safe_bwd["FMNMX"] == 0 and sass_safe_bwd["FFMA_SAT"] == 128
