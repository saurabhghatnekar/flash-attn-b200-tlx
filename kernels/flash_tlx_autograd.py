"""PyTorch autograd.Function wrapper for Blackwell B200 TLX FlashAttention.

Supports MHA & GQA/MQA (`H_q % H_kv == 0`), dense & causal masking, arbitrary sequence lengths,
zero-sync CUDA-Graph-safe per-KV-head device-side recovery (`safe_fallback=True`), and
non-blocking GPU telemetry (`trip_counter` tensor incremented asynchronously on-device).
"""

from __future__ import annotations

import torch

from kernels.flash_tlx_bwd import flash_tlx_bwd
from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd


class _FlashTLXAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        sm_scale: float | None,
        safe_fallback: bool,
        strict_gauge: bool,
        trip_counter: torch.Tensor | None,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        launch, o, inv_l, fail_mask = prepare_flash_tlx_fwd(
            q_c,
            k_c,
            v_c,
            causal=causal,
            sm_scale=sm_scale,
            check_gauge=safe_fallback,
            strict_gauge=strict_gauge,
        )
        launch()
        if safe_fallback and trip_counter is not None:
            # 100% asynchronous GPU reduction over per-KV-head slots (last slot is ANY_FAIL)
            trip_counter.add_((fail_mask[:-1] != 0).sum(dtype=trip_counter.dtype))
        ctx.causal = causal
        ctx.sm_scale = sm_scale
        ctx.safe_fallback = safe_fallback
        if safe_fallback:
            ctx.save_for_backward(q_c, k_c, v_c, o, inv_l, fail_mask)
        else:
            ctx.save_for_backward(q_c, k_c, v_c, o, inv_l)
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        do_c = do.contiguous()
        if ctx.safe_fallback:
            q, k, v, o, inv_l, fail_mask = ctx.saved_tensors
        else:
            q, k, v, o, inv_l = ctx.saved_tensors
            fail_mask = None
        dq, dk, dv = flash_tlx_bwd(
            q,
            k,
            v,
            o,
            do_c,
            inv_l,
            causal=ctx.causal,
            sm_scale=ctx.sm_scale,
            safe_fallback=ctx.safe_fallback,
            fail_mask=fail_mask,
        )
        return dq, dk, dv, None, None, None, None, None


def flash_tlx_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    safe_fallback: bool = True,
    strict_gauge: bool = False,
    trip_counter: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in differentiable FlashAttention for `[B, N, H_q/H_kv, 128]` BF16 tensors on B200."""
    return _FlashTLXAttnFunc.apply(q, k, v, causal, sm_scale, safe_fallback, strict_gauge, trip_counter)
