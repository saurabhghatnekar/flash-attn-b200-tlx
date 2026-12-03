"""Exact 24-case B200 benchmark & verification harness matching arXiv:2610.02229 Section 6.1."""

from __future__ import annotations

import itertools
import json
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
from bench.targets_2610 import (
    HEADS,
    HEADDIM,
    TABLE5_BY_KEY,
    TABLE5_CASES,
    TABLE6_SUMMARY,
    attention_flops,
    geomean,
)

SEQLENS_AND_BATCHES: list[tuple[int, int]] = [
    (1024, 32),
    (2048, 16),
    (4096, 8),
    (8192, 4),
    (16384, 2),
    (32768, 1),
]


def query_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.sm,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["nvidia_smi"] = out
    except Exception as e:
        info["nvidia_smi_error"] = str(e)
    return info


def time_fn_cuda_events(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    l2_flush_buf: torch.Tensor | None = None,
) -> float:
    """Measure mean latency in ms using CUDA events with L2 cache flush (FA4 timer style)."""
    if l2_flush_buf is None:
        # 256 MB L2 flush buffer (B200 L2 cache is ~126 MB)
        l2_flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    # Warmup
    for _ in range(warmup):
        l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]

    for i in range(rep):
        l2_flush_buf.zero_()
        start_events[i].record()
        fn()
        end_events[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return float(sum(times_ms) / len(times_ms))


def make_fa4_provider():
    """Return a provider dict with prepare_fwd and prepare_bwd callables for FlashAttention-4."""
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    def prepare_fwd(q, k, v, causal: bool):
        # Training mode: return_lse=True saves LSE for backward (matches Section 6.1)
        return lambda: _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)

    def prepare_bwd(q, k, v, do, causal: bool):
        out, lse = _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)[:2]
        return lambda: _flash_attn_bwd(q, k, v, out, do, lse, causal=causal)

    return {
        "name": "fa4",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_tlx2610_provider():
    """Exact arXiv:2610.02229 TLX implementation from facebookexperimental/triton."""
    import sys
    import triton.language.extra.tlx as tlx  # noqa: F401

    ref_dir = "/opt/fbtriton/third_party/tlx/tutorials"
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import blackwell_fa_ws_pipelined_persistent as tlx2610

    class _DummyCtx:
        def save_for_backward(self, *tensors):
            self.saved_tensors = tensors

    def prepare_fwd(q, k, v, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5

        def _run():
            ctx = _DummyCtx()
            return tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)

        return _run

    def prepare_bwd(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        dot = do.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        ctx = _DummyCtx()
        tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)
        return lambda: tlx2610._attention.backward(ctx, dot)

    def run_fwd_bwd_tensors(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        dot = do.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        ctx = _DummyCtx()
        out_t = tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)
        dq_t, dk_t, dv_t = tlx2610._attention.backward(ctx, dot)[:3]
        return out_t.transpose(1, 2), dq_t.transpose(1, 2), dk_t.transpose(1, 2), dv_t.transpose(1, 2)

    return {
        "name": "tlx_2610",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
        "run_fwd_bwd_tensors": run_fwd_bwd_tensors,
    }


def make_our_tlx_provider(
    name: str = "our_tlx",
    mode: str = "auto",
    bwd_sched: str = "auto",
):
    """Our upgraded 2-CTA + 1-CTA dense & causal TLX forward + backward provider."""
    from kernels.flash_tlx_bwd import flash_tlx_bwd
    from kernels.flash_tlx_fwd import flash_tlx_fwd

    def prepare_fwd(q, k, v, causal: bool):
        return lambda: flash_tlx_fwd(q, k, v, causal=causal, mode=mode)

    def prepare_bwd(q, k, v, do, causal: bool):
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=mode)
        return lambda: flash_tlx_bwd(
            q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
        )

    def run_fwd_bwd_tensors(q, k, v, do, causal: bool):
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=mode)
        dq, dk, dv = flash_tlx_bwd(
            q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
        )
        return o, dq, dk, dv

    return {
        "name": name,
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
        "run_fwd_bwd_tensors": run_fwd_bwd_tensors,
    }


def make_fa4_prepared_provider():
    """FA4 provider passing pre-allocated outputs if supported by installed flash-attn-4."""
    import inspect
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    fwd_params = set(inspect.signature(_flash_attn_fwd).parameters.keys())
    bwd_params = set(inspect.signature(_flash_attn_bwd).parameters.keys())

    def prepare_fwd(q, k, v, causal: bool):
        kw: dict[str, Any] = {"causal": causal, "return_lse": True}
        if "out" in fwd_params:
            kw["out"] = torch.empty_like(q)
        if "lse" in fwd_params:
            B, N, H, _ = q.shape
            kw["lse"] = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
        return lambda: _flash_attn_fwd(q, k, v, **kw)

    def prepare_bwd(q, k, v, do, causal: bool):
        out, lse = _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)[:2]
        kw: dict[str, Any] = {"causal": causal}
        if "dq" in bwd_params:
            kw["dq"] = torch.empty_like(q)
        if "dk" in bwd_params:
            kw["dk"] = torch.empty_like(k)
        if "dv" in bwd_params:
            kw["dv"] = torch.empty_like(v)
        return lambda: _flash_attn_bwd(q, k, v, out, do, lse, **kw)

    return {
        "name": "fa4_prep",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_our_tlx_prepared_provider(
    name: str = "our_tlx_prep",
    mode: str = "auto",
    bwd_sched: str = "auto",
    safe_fallback: bool = False,
    strict_gauge: bool = False,
):
    """Prepared-launch our_tlx provider (pre-allocated outputs & TMA descriptors, Section 6.1)."""
    from kernels.flash_tlx_bwd import prepare_flash_tlx_bwd
    from kernels.flash_tlx_fwd import flash_tlx_fwd, prepare_flash_tlx_fwd

    def prepare_fwd(q, k, v, causal: bool):
        launch, _, _, _ = prepare_flash_tlx_fwd(
            q, k, v, causal=causal, mode=mode, check_gauge=safe_fallback, strict_gauge=strict_gauge
        )
        return launch

    def prepare_bwd(q, k, v, do, causal: bool):
        o, inv_l = flash_tlx_fwd(
            q, k, v, causal=causal, mode=mode, safe_fallback=safe_fallback, strict_gauge=strict_gauge
        )
        launch, _, _, _ = prepare_flash_tlx_bwd(
            q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched, safe_fallback=safe_fallback
        )
        return launch

    return {
        "name": name,
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_our_tlx_safe_prepared_provider(
    name: str = "our_tlx_safe_prep",
    mode: str = "auto",
    bwd_sched: str = "auto",
    strict_gauge: bool = False,
):
    """Prepared-launch guarded our_tlx provider (`safe_fallback=True`, zero-sync CUDA-Graph safe)."""
    return make_our_tlx_prepared_provider(
        name=name,
        mode=mode,
        bwd_sched=bwd_sched,
        safe_fallback=True,
        strict_gauge=strict_gauge,
    )


def make_tlx2610_prepared_provider():
    """Prepared-launch arXiv:2610.02229 provider (hoists output/scratch allocs & TMA descriptors, Section 6.1)."""
    import sys
    import triton
    import triton.language.extra.tlx as tlx  # noqa: F401
    from triton.tools.tensor_descriptor import TensorDescriptor

    ref_dir = "/opt/fbtriton/third_party/tlx/tutorials"
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import blackwell_fa_ws_pipelined_persistent as tlx2610

    def _alloc_fn(size: int, align: int, _):
        return torch.empty(size, dtype=torch.int8, device="cuda")

    def prepare_fwd(q, k, v, causal: bool):
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        b, h, n, d = qt.shape
        layout_bshd = True
        triton.set_allocator(_alloc_fn)

        if causal and n != 1024:
            # Mirrors _certified_forward with buffers & descriptors hoisted
            safe = torch.zeros((b * h * (n // 256), 2), device=qt.device, dtype=torch.int32)
            o = torch.empty_like(qt)
            m = torch.empty((b, h, n), device=qt.device, dtype=torch.float32)
            desc_q = tlx2610._forward_descriptor(qt, [128, d], layout_bshd)
            desc_k = tlx2610._forward_descriptor(kt, [128, d], layout_bshd)
            desc_v = tlx2610._forward_descriptor(vt, [128, d], layout_bshd)
            desc_o = tlx2610._forward_descriptor(o, [128, d], layout_bshd)
            capacity = max(1, 50 * 1024 * 1024 // (4 * n * d))
            group = (1 << (h - 1).bit_length()) if capacity >= h else (1 << (capacity.bit_length() - 1))
            group = max(4, min(64, group))
            if group == 4 and h > 4:
                group = 8
            grid = tlx2610._compact_clc_grid(h, group, n // 256, b) if group > 4 else (n // 256 * b * h,)
            fb_grid = (b * h * (n // 256),)
            common = dict(
                LAYOUT_BSHD=layout_bshd, N_CTX=n, N_CTX_STATIC=n, HEAD_DIM=d, BLOCK_M=256, BLOCK_N=128,
                STAGE=3, NUM_BUFFERS_Q=1, NUM_BUFFERS_KV=3, NUM_BUFFERS_QK=1, NUM_MMA_GROUPS=2,
                NUM_MMA_SLICES=2, GROUP_SIZE_N=group, USE_WHERE=False, USE_WARP_BARRIER=True, NUM_CTAS=1,
                PIPELINED=False, DENSE_REGS=168, NUM_PID_M_STATIC=n // 256, GRID_X_STATIC=h,
                COMPACT_CLC=group > 4, GLOBAL_LPT=False, POLICY=0, num_warps=4, num_stages=1,
                num_ctas=1, multicast=False,
            )
            fallback = dict(common, GROUP_SIZE_N=1, COMPACT_CLC=False, GLOBAL_LPT=False, N_CTX_STATIC=0)

            def _launch():
                tlx2610._attn_fwd_ws_kernel[grid](
                    sm_scale, m, b, h, desc_q, desc_k, desc_v, desc_o,
                    RESCALE_OPT=False, FAST_FIXED=True, Failure=safe, **common,
                )
                tlx2610._attn_fwd_ws_kernel[fb_grid](
                    sm_scale, m, b, h, desc_q, desc_k, desc_v, desc_o,
                    RESCALE_OPT=True, FAST_FIXED=False, SPARSE_FALLBACK=True, Recovery=safe, **fallback,
                )

            return _launch

        plan = tlx2610._select_forward_plan(qt, kt, vt, causal)
        o = torch.empty_like(qt)
        m = torch.empty((b, h, n), device=qt.device, dtype=torch.float32)
        use_2cta = plan.num_ctas == 2
        dummy_block = [128, d] if plan.pipelined else [1, 1]
        desc_q = tlx2610._forward_descriptor(qt, dummy_block, layout_bshd)
        desc_v = tlx2610._forward_descriptor(vt, [128, 64] if use_2cta else dummy_block, layout_bshd)
        desc_k = tlx2610._forward_descriptor(kt, [64, 128] if use_2cta else dummy_block, layout_bshd)
        desc_o = tlx2610._forward_descriptor(o, dummy_block, layout_bshd)

        if plan.pipelined:
            work_ctas = triton.cdiv(n, tlx2610.FWD_BLOCK_M.value * plan.num_ctas) * b * h * plan.num_ctas
            if use_2cta:
                sm_cnt = torch.cuda.get_device_properties(qt.device).multi_processor_count
                full_clusters = min(sm_cnt, work_ctas) // 2
                work_clusters = work_ctas // 2
                waves = triton.cdiv(work_clusters, full_clusters)
                grid = (triton.cdiv(work_clusters, waves) * 2,)
            else:
                grid = (work_ctas,)
            kw = dict(
                LAYOUT_BSHD=layout_bshd, N_CTX=n, N_CTX_STATIC=n, HEAD_DIM=d, BLOCK_M=256, BLOCK_N=128,
                STAGE=plan.stage, NUM_BUFFERS_Q=1, NUM_BUFFERS_KV=3, NUM_BUFFERS_QK=1, NUM_MMA_GROUPS=2,
                NUM_MMA_SLICES=2, GROUP_SIZE_N=4 if plan.policy == 1 else 1, RESCALE_OPT=False,
                USE_WHERE=False, USE_WARP_BARRIER=True, NUM_CTAS=plan.num_ctas, PIPELINED=True,
                POLICY=plan.policy, DENSE_REGS=176 if use_2cta else 168, FAST_FIXED=True,
                NUM_PID_M_STATIC=triton.cdiv(n, 256 * plan.num_ctas), GRID_X_STATIC=h,
                COMPACT_CLC=False, num_stages=1, num_warps=4,
            )
            if use_2cta:
                kw["ctas_per_cga"] = (2, 1, 1)

            def _launch():
                tlx2610._attn_fwd_ws.fn[grid](sm_scale, m, b, h, desc_q, desc_k, desc_v, desc_o, **kw)

            return _launch
        else:
            # Causal N=1024 autotuned non-pipelined forward
            def _grid(META):
                num_ctas = META.get("NUM_CTAS") or 1
                num_pid_m = triton.cdiv(n, META["BLOCK_M"] * num_ctas)
                group = META["GROUP_SIZE_N"]
                if causal and group > 4 and META.get("COMPACT_CLC", False) and num_ctas == 1:
                    return tlx2610._compact_clc_grid(h, group, num_pid_m, b)
                return (num_pid_m * b * h * num_ctas,)

            kw = dict(
                LAYOUT_BSHD=layout_bshd, N_CTX=n, HEAD_DIM=d, STAGE=plan.stage, PIPELINED=False,
                POLICY=plan.policy, DENSE_REGS=168, NUM_PID_M_STATIC=triton.cdiv(n, 256), GRID_X_STATIC=h,
            )

            def _launch():
                tlx2610._attn_fwd_ws[_grid](sm_scale, m, b, h, desc_q, desc_k, desc_v, desc_o, **kw)

            return _launch

    def prepare_bwd(q, k, v, do, causal: bool):
        class _DummyCtx:
            def save_for_backward(self, *tensors):
                self.saved_tensors = tensors

        qt, kt, vt, dot = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), do.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        ctx = _DummyCtx()
        tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)
        q_s, k_s, v_s, o_s, M_s = ctx.saved_tensors
        BATCH, N_HEAD, N_CTX = q_s.shape[:3]
        HEAD_DIM = 128
        _HALF_HD = 64
        prefix_correction = causal and not ctx.saved_inverse_normalizer
        direct_dq_output = True
        bf16_dq_output = not causal
        packed_dq_output = causal and N_CTX <= 16384 and BATCH * N_HEAD * N_CTX >= 131072
        range_failure = torch.empty((1,), device=q_s.device, dtype=torch.int32) if packed_dq_output else None
        range_budget = (
            torch.empty((BATCH, N_HEAD, 2, N_CTX), device=q_s.device, dtype=torch.int32)
            if packed_dq_output
            else None
        )
        if packed_dq_output or bf16_dq_output:
            dq = torch.empty_like(q_s)
        else:
            dq = torch.empty_like(q_s, dtype=torch.float32)
        dk = torch.empty_like(k_s)
        dv = torch.empty_like(v_s)
        if packed_dq_output:
            dq_accum = torch.empty((BATCH, N_CTX, N_HEAD, 64), device=q_s.device, dtype=torch.int32).transpose(1, 2)
        else:
            dq_accum = dq
        fallback_dq = torch.empty_like(q_s, dtype=torch.float64) if packed_dq_output else None

        PRE_BLOCK = 128
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M_s)
        dense_policy = tlx2610.BWD_DIRECT_DQ_CONFIG
        persistent_bwd = (not causal and dense_policy[0]) or (packed_dq_output and N_CTX % 512 == 0)
        scale_do_by_inv_l = ctx.saved_inverse_normalizer
        do_scaled = torch.empty_like(dot) if scale_do_by_inv_l else dot
        preprocess_zeroes_dq = (scale_do_by_inv_l and not persistent_bwd) or packed_dq_output

        dummy_block = [1, 1, 1, 1]
        desc_shape = [BATCH, N_HEAD, N_CTX, HEAD_DIM]
        desc_k = TensorDescriptor(k_s, shape=desc_shape, strides=k_s.stride(), block_shape=dummy_block)
        desc_v = TensorDescriptor(v_s, shape=desc_shape, strides=v_s.stride(), block_shape=dummy_block)
        desc_q = TensorDescriptor(q_s, shape=desc_shape, strides=q_s.stride(), block_shape=dummy_block)
        desc_do = TensorDescriptor(do_scaled, shape=desc_shape, strides=do_scaled.stride(), block_shape=dummy_block)
        dq_half_hd = 32 if packed_dq_output else 64
        desc_dq = TensorDescriptor(
            dq_accum,
            shape=[BATCH, N_HEAD, 2, N_CTX, dq_half_hd],
            strides=[dq_accum.stride(0), dq_accum.stride(1), dq_half_hd, dq_accum.stride(2), 1],
            block_shape=[1, 1, 1, 1, 1],
        )
        desc_dk = TensorDescriptor(dk, shape=desc_shape, strides=dk.stride(), block_shape=dummy_block)
        desc_dv = TensorDescriptor(dv, shape=desc_shape, strides=dv.stride(), block_shape=dummy_block)
        desc_m = TensorDescriptor(M_s, shape=[BATCH * N_HEAD * N_CTX], strides=[1], block_shape=[1])
        desc_delta = TensorDescriptor(delta, shape=[BATCH * N_HEAD * N_CTX], strides=[1], block_shape=[1])
        desc_kt = TensorDescriptor(k_s, shape=desc_shape, strides=k_s.stride(), block_shape=dummy_block)
        desc_qt = TensorDescriptor(q_s, shape=desc_shape, strides=q_s.stride(), block_shape=dummy_block)
        desc_dot = TensorDescriptor(do_scaled, shape=desc_shape, strides=do_scaled.stride(), block_shape=dummy_block)

        triton.set_allocator(_alloc_fn)
        sm_count = torch.cuda.get_device_properties(q_s.device).multi_processor_count
        persistent_cta_cap = max(2, int(sm_count * tlx2610.PERSISTENT_CTA_FRACTION) // 2 * 2)

        def grid_bwd(meta):
            n_tiles = triton.cdiv(N_CTX, meta["BLOCK_N1"])
            num_ctas = meta.get("NUM_CTAS", 1)
            n_tiles = triton.cdiv(n_tiles, num_ctas) * num_ctas
            if persistent_bwd and packed_dq_output:
                pair_units = BATCH * N_HEAD * (n_tiles // (2 * num_ctas))
                return (num_ctas * min(pair_units, max(1, sm_count // num_ctas)),)
            if persistent_bwd and num_ctas == 2:
                return (min(n_tiles * N_HEAD * BATCH, persistent_cta_cap),)
            return (n_tiles, N_HEAD, BATCH)

        stage = 3 if causal else 1
        bwd_args = (
            desc_q, desc_k, desc_v, sm_scale, desc_do, desc_dq, desc_dk, desc_dv,
            desc_m, desc_delta, M_s, delta, N_HEAD, BATCH, N_CTX, desc_kt, desc_qt, desc_dot,
        )
        bwd_kwargs = dict(
            BLK_SLICE_FACTOR=2, HEAD_DIM=HEAD_DIM, STAGE=stage, SCALE_QK_IN_KERNEL=True,
            PERSISTENT_BWD=persistent_bwd, PRENORMALIZED_DO=scale_do_by_inv_l,
            PREPROCESS_ZEROES_DQ=preprocess_zeroes_dq, PACKED_DQ=packed_dq_output,
            RangeFailure=range_failure, PACKED_N_CTX=N_CTX if packed_dq_output else 0,
            RangeBudget=range_budget, BSHD_CONFIG=True,
        )
        cold_kwargs = (
            dict(
                bwd_kwargs, PERSISTENT_BWD=True, PREPROCESS_ZEROES_DQ=True, PACKED_DQ=False,
                RangeFailure=None, PACKED_N_CTX=0, RangeBudget=None, Failure=range_failure,
                DQ64=fallback_dq, DQ64_STRIDES=fallback_dq.stride(), DQ_OUT=dq,
            )
            if packed_dq_output
            else None
        )
        cold_grid = (2 * min(BATCH * N_HEAD, max(1, sm_count // 2)), 1, 1)
        prefix_block = 64 if N_CTX == 1024 else 16
        unpack_block = 1024 if prefix_correction and N_CTX in (8192, 16384) else 512
        unpack_grid = (triton.cdiv(dq_accum.numel(), unpack_block),)
        run_dv_res = prefix_correction and N_CTX == 1024

        def _launch():
            tlx2610._attn_bwd_preprocess[pre_grid](
                o_s, dot, M_s, do_scaled, delta, dq_accum, N_CTX,
                SCALE_DO_BY_INV_L=scale_do_by_inv_l, ZERO_DQ=preprocess_zeroes_dq,
                PACKED_DQ=packed_dq_output, RangeFailure=range_failure, RangeBudget=range_budget,
                BLOCK_M=PRE_BLOCK, HEAD_DIM=HEAD_DIM, N_HEAD=N_HEAD,
                O_STRIDES=o_s.stride()[:3], DO_STRIDES=dot.stride()[:3],
                SCALED_DO_STRIDES=do_scaled.stride()[:3], DQ_STRIDES=dq_accum.stride()[:3],
            )
            if prefix_correction:
                tlx2610._bwd_prefix_delta[(128 // prefix_block, BATCH * N_HEAD)](
                    q_s, k_s, v_s, dot, M_s, delta, sm_scale,
                    N_CTX=N_CTX, N_HEAD=N_HEAD, Q_STRIDES=q_s.stride(), K_STRIDES=k_s.stride(),
                    V_STRIDES=v_s.stride(), DO_STRIDES=dot.stride(), BLOCK_M=prefix_block,
                    BLOCK_N=128, HEAD_DIM=HEAD_DIM, num_warps=4,
                )
            tlx2610._attn_bwd_ws[grid_bwd](*bwd_args, **bwd_kwargs)
            if packed_dq_output:
                tlx2610._attn_bwd_unpack_fixed[unpack_grid](
                    dq_accum, dq, dq_accum.numel(), N_CTX, dq_accum.stride(2), range_failure,
                    BLOCK=unpack_block, RangeBudget=range_budget, N_HEAD=N_HEAD,
                )
                tlx2610._attn_bwd_ws[cold_grid](*bwd_args, **cold_kwargs)
            if run_dv_res:
                tlx2610._bwd_prefix_dv_residual[(4, BATCH * N_HEAD)](
                    q_s, k_s, dot, M_s, dv, sm_scale,
                    N_CTX=N_CTX, N_HEAD=N_HEAD, Q_STRIDES=q_s.stride(), K_STRIDES=k_s.stride(),
                    DO_STRIDES=dot.stride(), DV_STRIDES=dv.stride(), BLOCK_K=32, PREFIX_Q=128,
                    HEAD_DIM=HEAD_DIM, num_warps=4,
                )

        return _launch

    return {
        "name": "tlx_2610_prep",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_cudnn_provider():
    """NVIDIA cuDNN 9.x Blackwell FlashAttention via PyTorch SDPA (`SDPBackend.CUDNN_ATTENTION`)."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def prepare_fwd(q, k, v, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        gqa = q.shape[2] != k.shape[2]

        def _fwd():
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal, enable_gqa=gqa)

        return _fwd

    def prepare_bwd(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2).detach().requires_grad_(True)
        kt = k.transpose(1, 2).detach().requires_grad_(True)
        vt = v.transpose(1, 2).detach().requires_grad_(True)
        dot = do.transpose(1, 2)
        gqa = q.shape[2] != k.shape[2]
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal, enable_gqa=gqa)

        def _bwd():
            qt.grad = kt.grad = vt.grad = None
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out.backward(dot, retain_graph=True)

        return _bwd

    return {
        "name": "cudnn",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_sdpa_provider():
    """Fallback cuDNN / PyTorch SDPA provider (for sanity comparison)."""
    import torch.nn.functional as F

    def prepare_fwd(q, k, v, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        return lambda: F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)

    def prepare_bwd(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2).detach().requires_grad_(True)
        kt = k.transpose(1, 2).detach().requires_grad_(True)
        vt = v.transpose(1, 2).detach().requires_grad_(True)
        dot = do.transpose(1, 2)
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)

        def _bwd():
            qt.grad = kt.grad = vt.grad = None
            out.backward(dot, retain_graph=True)

        return _bwd

    return {
        "name": "sdpa",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def run_24case_benchmark(
    providers: dict[str, dict[str, Callable]],
    seqlens: list[int] | None = None,
    masks: list[bool] | None = None,
    directions: list[str] | None = None,
    warmup: int = 20,
    rep: int = 60,
    permutations_count: int = 6,
) -> dict[str, Any]:
    """Run the 24-case grid with provider-order permutations (median of means)."""
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    names = list(providers.keys())
    all_perms = list(itertools.permutations(names))
    if len(all_perms) < permutations_count:
        # Repeat permutations cyclically to get 6 interleaved rounds like Section 6.1
        perms = [all_perms[i % len(all_perms)] for i in range(permutations_count)]
    else:
        perms = all_perms[:permutations_count]

    selected_pairs = [
        (n, b) for (n, b) in SEQLENS_AND_BATCHES if seqlens is None or n in seqlens
    ]
    selected_masks = [False, True] if masks is None else masks
    selected_dirs = ["fwd", "bwd"] if directions is None else directions

    results: dict[str, dict[str, Any]] = {}

    for seqlen, batch in selected_pairs:
        q, k, v, do = make_inputs(batch, seqlen, HEADS, HEADDIM, seed=0, device="cuda")
        for causal in selected_masks:
            mask_name = "causal" if causal else "dense"
            for direction in selected_dirs:
                case_key = f"N{seqlen}_B{batch}_{mask_name}_{direction}"
                flops = attention_flops(batch, seqlen, HEADS, HEADDIM, causal, direction)

                # Prepare closures for each provider
                prepared: dict[str, Callable] = {}
                for pname in names:
                    if direction == "fwd":
                        prepared[pname] = providers[pname]["prepare_fwd"](q, k, v, causal)
                    else:
                        prepared[pname] = providers[pname]["prepare_bwd"](q, k, v, do, causal)

                per_perm_ms: dict[str, list[float]] = {pname: [] for pname in names}
                for perm in perms:
                    for pname in perm:
                        ms = time_fn_cuda_events(
                            prepared[pname], warmup=warmup, rep=rep, l2_flush_buf=l2_buf
                        )
                        per_perm_ms[pname].append(ms)

                case_entry: dict[str, Any] = {
                    "seqlen": seqlen,
                    "batch": batch,
                    "causal": causal,
                    "direction": direction,
                    "flops": flops,
                    "providers": {},
                }
                for pname in names:
                    med_ms = float(statistics.median(per_perm_ms[pname]))
                    tflops = (flops / (med_ms * 1e-3)) / 1e12
                    case_entry["providers"][pname] = {
                        "median_ms": round(med_ms, 5),
                        "tflops": round(tflops, 2),
                        "all_ms": [round(x, 5) for x in per_perm_ms[pname]],
                    }
                if case_key in TABLE5_BY_KEY:
                    spec = TABLE5_BY_KEY[case_key]
                    case_entry["paper_fa4_tflops"] = spec.fa4_paper_tflops
                    case_entry["paper_tlx_tflops"] = spec.tlx_paper_tflops
                results[case_key] = case_entry
        del q, k, v, do
        torch.cuda.empty_cache()

    return {
        "gpu": query_gpu_info(),
        "cases": results,
        "summary": summarize_results(results, names),
    }


def summarize_results(results: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    buckets = {
        "dense_fwd": lambda c: (not c["causal"]) and c["direction"] == "fwd",
        "dense_bwd": lambda c: (not c["causal"]) and c["direction"] == "bwd",
        "causal_fwd": lambda c: c["causal"] and c["direction"] == "fwd",
        "causal_bwd": lambda c: c["causal"] and c["direction"] == "bwd",
        "all_24": lambda c: True,
    }
    summary: dict[str, Any] = {}
    for bname, pred in buckets.items():
        matching = [c for c in results.values() if pred(c)]
        if not matching:
            continue
        b_out: dict[str, Any] = {"count": len(matching)}
        for pname in names:
            vals = [c["providers"][pname]["tflops"] for c in matching]
            b_out[f"{pname}_geomean_tflops"] = round(geomean(vals), 2)
        if "fa4" in names or "fa4_prep" in names:
            fa4_key = "fa4" if "fa4" in names else "fa4_prep"
            for pname in names:
                if pname == fa4_key:
                    continue
                ratios = [
                    c["providers"][fa4_key]["median_ms"] / c["providers"][pname]["median_ms"]
                    for c in matching
                ]
                b_out[f"{pname}_vs_fa4_pct"] = round((geomean(ratios) - 1.0) * 100.0, 2)
        t2610_key = "tlx_2610" if "tlx_2610" in names else ("tlx_2610_prep" if "tlx_2610_prep" in names else None)
        ours_key = "our_tlx" if "our_tlx" in names else ("our_tlx_prep" if "our_tlx_prep" in names else None)
        if t2610_key and ours_key:
            ratios_2610 = [
                c["providers"][t2610_key]["median_ms"] / c["providers"][ours_key]["median_ms"]
                for c in matching
            ]
            b_out["our_tlx_vs_tlx_2610_pct"] = round((geomean(ratios_2610) - 1.0) * 100.0, 2)
        if bname in TABLE6_SUMMARY:
            b_out["paper_2610_tlx_geomean"] = TABLE6_SUMMARY[bname]["tlx"]
            b_out["paper_2610_vs_fa4_pct"] = TABLE6_SUMMARY[bname]["gain_pct"]
        summary[bname] = b_out
    return summary


def format_report(report: dict[str, Any], names: list[str]) -> str:
    lines: list[str] = []
    gpu = report["gpu"]
    lines.append(
        f"GPU: {gpu['device_name']} (sm_{gpu['capability'][0]}{gpu['capability'][1]}, "
        f"{gpu['sm_count']} SMs, {gpu['total_mem_gb']} GB) | torch {gpu['torch_version']} | CUDA {gpu['cuda_version']}"
    )
    if "nvidia_smi" in gpu:
        lines.append(f"nvidia-smi: {gpu['nvidia_smi']}")
    lines.append("")

    fa4_key = "fa4" if "fa4" in names else ("fa4_prep" if "fa4_prep" in names else None)
    header = ["Case", "Paper FA4", "Paper TLX"] + [f"{n} (TFLOP/s)" for n in names]
    if fa4_key:
        for n in names:
            if n != fa4_key:
                header.append(f"{n}/FA4")
    lines.append(" | ".join(header))
    lines.append(" | ".join(["---"] * len(header)))

    for key, c in report["cases"].items():
        row = [
            key,
            f"{c.get('paper_fa4_tflops', 0):.1f}",
            f"{c.get('paper_tlx_tflops', 0):.1f}",
        ]
        for n in names:
            row.append(f"{c['providers'][n]['tflops']:.1f}")
        if fa4_key:
            for n in names:
                if n != fa4_key:
                    ratio = c["providers"][fa4_key]["median_ms"] / c["providers"][n]["median_ms"]
                    row.append(f"{(ratio - 1.0) * 100:+.2f}%")
        lines.append(" | ".join(row))

    lines.append("")
    lines.append("=== Geometric Mean Summary ===")
    for bname, b in report["summary"].items():
        parts = [f"{bname:10s} (n={b['count']:2d}):"]
        for n in names:
            parts.append(f"{n}={b[f'{n}_geomean_tflops']:7.1f}")
        if fa4_key:
            for n in names:
                if n != fa4_key:
                    parts.append(f"{n}/FA4={b[f'{n}_vs_fa4_pct']:+.2f}%")
        if "our_tlx_vs_tlx_2610_pct" in b:
            parts.append(f"our_tlx/tlx_2610={b['our_tlx_vs_tlx_2610_pct']:+.2f}%")
        if "paper_2610_vs_fa4_pct" in b:
            parts.append(
                f"[Paper2610: {b['paper_2610_tlx_geomean']:.1f} / {b['paper_2610_vs_fa4_pct']:+.1f}%]"
            )
        lines.append("  ".join(parts))
    return "\n".join(lines)
