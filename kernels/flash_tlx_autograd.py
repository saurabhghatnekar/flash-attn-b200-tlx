"""PyTorch autograd & `torch.compile`-compatible wrapper for Blackwell B200 TLX FlashAttention.

Supports MHA & GQA/MQA (`H_q % H_kv == 0`), dense & causal masking, arbitrary sequence lengths,
zero-sync CUDA-Graph-safe per-KV-head device-side recovery (`safe_fallback=True`),
non-blocking GPU telemetry (`trip_counter`), and graph-break-free `torch.compile(fullgraph=True)`
via `torch.library.custom_op` + `register_fake` + `register_autograd`.
"""

from typing import Optional, Tuple

import torch


def _import_tlx_kernels():
    try:
        from kernels.flash_tlx_bwd import flash_tlx_bwd
        from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd
    except ImportError as exc:
        raise ImportError(
            "Blackwell TLX kernels require Meta's `fbtriton` fork with `triton.language.extra.tlx` "
            "(see modal_app.py or README.md for the exact build instructions)."
        ) from exc
    return prepare_flash_tlx_fwd, flash_tlx_bwd


def _validate_shapes_and_dtypes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, N, H, D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError(f"flash_tlx_attn supports torch.bfloat16 only, got q={q.dtype}, k={k.dtype}, v={v.dtype}")
    B, N, H_q, D = q.shape
    B_k, N_k, H_kv, D_k = k.shape
    if B <= 0 or N <= 0 or H_q <= 0 or H_kv <= 0:
        raise ValueError(f"Batch, seqlen, and head counts must be positive, got q={tuple(q.shape)}, k={tuple(k.shape)}")
    if B != B_k or N != N_k or k.shape != v.shape:
        raise ValueError(f"Incompatible shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if D != 128 or D_k != 128:
        raise ValueError(f"flash_tlx_attn currently specializes to head_dim=128, got D={D}, D_k={D_k}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    return B, N, H_q, H_kv, D


@torch.library.custom_op("flash_tlx::fwd", mutates_args=())
def _flash_tlx_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    sm_scale: Optional[float],
    safe_fallback: bool,
    strict_gauge: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prepare_flash_tlx_fwd, _ = _import_tlx_kernels()
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    with torch.cuda.device(q_c.device):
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
    if not safe_fallback:
        fail_mask = torch.empty((1,), device=q_c.device, dtype=torch.int32)
    return o, inv_l, fail_mask


@_flash_tlx_fwd_op.register_fake
def _flash_tlx_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    sm_scale: Optional[float],
    safe_fallback: bool,
    strict_gauge: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N, H_q, H_kv, _ = _validate_shapes_and_dtypes(q, k, v)
    o = torch.empty_like(q)
    inv_l = q.new_empty((B, H_q, N), dtype=torch.float32)
    fail_len = (B * H_kv + 1) if safe_fallback else 1
    fail_mask = q.new_empty((fail_len,), dtype=torch.int32)
    return o, inv_l, fail_mask


@torch.library.custom_op("flash_tlx::bwd", mutates_args=())
def _flash_tlx_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    inv_l: torch.Tensor,
    fail_mask: torch.Tensor,
    causal: bool,
    sm_scale: Optional[float],
    safe_fallback: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, flash_tlx_bwd = _import_tlx_kernels()
    dq, dk, dv = flash_tlx_bwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        o.contiguous(),
        do.contiguous(),
        inv_l.contiguous(),
        causal=causal,
        sm_scale=sm_scale,
        safe_fallback=safe_fallback,
        fail_mask=fail_mask if safe_fallback else None,
    )
    return dq, dk, dv


@_flash_tlx_bwd_op.register_fake
def _flash_tlx_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    inv_l: torch.Tensor,
    fail_mask: torch.Tensor,
    causal: bool,
    sm_scale: Optional[float],
    safe_fallback: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v, causal, sm_scale, safe_fallback, _strict_gauge = inputs
    o, inv_l, fail_mask = output
    ctx.causal = causal
    ctx.sm_scale = sm_scale
    ctx.safe_fallback = safe_fallback
    ctx.save_for_backward(q, k, v, o, inv_l, fail_mask)


def _backward(ctx, grad_o: torch.Tensor, _grad_inv_l: torch.Tensor, _grad_fail_mask: torch.Tensor):
    q, k, v, o, inv_l, fail_mask = ctx.saved_tensors
    dq, dk, dv = _flash_tlx_bwd_op(
        q,
        k,
        v,
        o,
        grad_o,
        inv_l,
        fail_mask,
        ctx.causal,
        ctx.sm_scale,
        ctx.safe_fallback,
    )
    return dq, dk, dv, None, None, None, None


_flash_tlx_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def flash_tlx_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: Optional[float] = None,
    safe_fallback: bool = True,
    strict_gauge: bool = False,
    trip_counter: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in differentiable FlashAttention for `[B, N, H_q/H_kv, 128]` BF16 tensors on B200.

    Compatible with PyTorch autograd, `torch.cuda.CUDAGraph`, and `torch.compile(fullgraph=True)`.
    """
    _validate_shapes_and_dtypes(q, k, v)
    if not (q.is_cuda and k.is_cuda and v.is_cuda) and q.device.type != "meta":
        raise ValueError("flash_tlx_attn requires CUDA tensors on an NVIDIA Blackwell (sm_100a) GPU")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q, k, v must reside on the same device, got {q.device}, {k.device}, {v.device}")
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    o, _inv_l, fail_mask = _flash_tlx_fwd_op(
        q_c,
        k_c,
        v_c,
        causal,
        sm_scale,
        safe_fallback,
        strict_gauge,
    )
    if safe_fallback and trip_counter is not None:
        # 100% asynchronous GPU reduction over per-KV-head slots (last slot is ANY_FAIL)
        with torch.no_grad():
            trip_counter.add_((fail_mask[:-1] != 0).sum(dtype=trip_counter.dtype))
    return o
