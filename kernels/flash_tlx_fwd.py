"""Upgraded Blackwell B200 (sm_100a) Triton TLX Forward Kernels (Dense + Causal).

Key improvements over arXiv:2610.02229 (tlx_2610):
1. 2-CTA Collective-MMA Causal Forward (N >= 4096, plus tested at 2048):
   - Halves K/V TMA and SMEM traffic per CTA via cta_group::2.
   - Branchless interior (unmasked) + 4-block diagonal epilog.
   - Skips Group H (cid=0) on d=2,3 and PING-PONGS QK^L(d=3) into freed qk_tiles[0]
     so QK^L(d=3) + Softmax L(d=3) overlap completely with PV^L(d=2) (zero tail bubble!).
   - Fixed-shift packed BF16 exp (_s2_exp2_bf16) with post-exp BF16 causal masking
     (exact exp2 only on the tiny start_m==0, cid==0, d==0 prefix).
   - Saves FP32 inverse denominator (1 / l_i) so causal backward ALSO gets PRENORMALIZED_DO=True!
   - Zigzag head-tail paired persistent scheduling: exact 50/50 load balance across
     all 74 B200 clusters (512 pairs = 7 waves, 98.8% wave efficiency).
2. 1-CTA Fixed-Shift Packed-BF16 Causal Forward (N = 1024, 2048):
   - BLOCK_M=256, BLOCK_N=128 cuts diagonal wasted work in half vs 2-CTA (512).
   - Zero MUFU.EX2 (packed BF16 exp everywhere except start_m==0, cid==0, d==0).
   - Skips Group H on d=1, uses 32/32/64 pipelined PV, zigzag paired persistent
     scheduling across all 148 SMs, single kernel launch, and saves 1 / l_i!
3. Upgraded 2-CTA Dense Forward:
   - Removes dead gauge_cnt==0 m_i max/ceil work.
   - Enables dual-packed BF16 row reduction at ALL lengths including N=32,768.
   - Half-width O staging SMEM (32 KB) unlocks NUM_BUFFERS_KV=4 for long sequences.
   - Zero global constexpr references inside JIT kernels (Triton C-cache fast path).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language import core
from triton.language.extra.cuda.inline_ptx_lib import _mul_f32x2
from triton.language.extra.subtile_ops import _join_n_2D, _split_n_2D
from triton.language.extra.tlx.warp_spec import get_bufidx_phase
from triton.tools.tensor_descriptor import TensorDescriptor

from kernels.flash_tlx_recovery import _fwd_sparse_recovery_bshd


# ---------------------------------------------------------------------------
# Low-level PTX primitives (packed BF16 exp2 + dual packed BF16 row sum)
# ---------------------------------------------------------------------------


@core.builtin
def _s2_exp2_bf16(x, a2, b2m, _semantic=None):
    """4-instruction packed BF16 Schraudolph+linear exp2 (zero MUFU.EX2)."""
    return core.inline_asm_elementwise(
        """
        {
            .reg .b64 ra, rb, rc, rd;
            .reg .b32 v0, v1, pk, uu, mk, c0;
            mov.b64 ra, { $1, $2 };
            mov.b64 rb, { $3, $4 };
            mov.b64 rc, { $5, $6 };
            fma.rn.f32x2 rd, ra, rb, rc;
            mov.b64 { v0, v1 }, rd;
            prmt.b32 pk, v0, v1, 0x5410;
            mov.b32 mk, 0x00400040;
            add.s16x2 uu, pk, mk;
            mov.b32 c0, 0x3f3b3f3b;
            fma.rn.relu.bf16x2 pk, uu, c0, pk;
            mov.b32 $0, pk;
        }
        """,
        "=r,r,r,r,r,r,r",
        [x, a2, b2m],
        dtype=core.bfloat16,
        is_pure=True,
        pack=2,
        _semantic=_semantic,
    )


@core.builtin
def _s2_exp2_bf16_clamped(x, a2_sat, b2m_sat, _semantic=None):
    """Hardware-saturated two-sided anti-wrap _s2_exp2_bf16 (ZERO FMNMX instructions!).

    Folds BOTH lower and upper range clamps into `fma.rn.sat.f32` ([0.0, 1.0] hardware
    saturation) followed by a single packed `fma.rn.f32x2` mapping [0, 1] -> [0x4B400000,
    0x4B407B00] (span = 31488.0 = 0x46F60000, magic = 12582912.0 = 0x4B400000):
      - s_2 >= 124.06 (incl. +inf) -> u=1.0 -> 0x4B407B00 -> bf16(1.3915e36) >> 1e6 (trips overflow)
      - s_2 <= -121.94 (incl. -inf, -500) -> u=0.0 -> 0x4B400000 -> ~4.316e-39 (zero borrow-wrap)
      - All-NaN query row -> u=0.0 -> l_i <= 1.4e-34 << 1e-7 (trips underflow)
    Callers pass pre-scaled `a2_sat = qk_scale * (128.0 / 31488.0)` and
    `b2m_sat = 15609.0 / 31488.0` (matching FP32 `_B2M - _EXP2_MAGIC = 15609.0` bit-for-bit).
    """
    return core.inline_asm_elementwise(
        """
        {
            .reg .b64 rd, rspan, rmag;
            .reg .b32 v0, v1, pk, uu, mk, c0;
            fma.rn.sat.f32 v0, $1, $3, $5;
            fma.rn.sat.f32 v1, $2, $4, $6;
            mov.b64 rd, { v0, v1 };
            mov.b64 rspan, 0x46f6000046f60000;
            mov.b64 rmag,  0x4b4000004b400000;
            fma.rn.f32x2 rd, rd, rspan, rmag;
            mov.b64 { v0, v1 }, rd;
            prmt.b32 pk, v0, v1, 0x5410;
            mov.b32 mk, 0x00400040;
            add.s16x2 uu, pk, mk;
            mov.b32 c0, 0x3f3b3f3b;
            fma.rn.relu.bf16x2 pk, uu, c0, pk;
            mov.b32 $0, pk;
        }
        """,
        "=r,r,r,r,r,r,r",
        [x, a2_sat, b2m_sat],
        dtype=core.bfloat16,
        is_pure=True,
        pack=2,
        _semantic=_semantic,
    )


@core.builtin
def _bf16_dual_start(a0, a1, a2, a3, b0, b1, b2, b3, _semantic=None):
    return core.inline_asm_elementwise(
        r"""{
    .reg .b32 s, t;
    prmt.b32 s, $1, $5, 0x5410;
    prmt.b32 t, $1, $5, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $2, $6, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $2, $6, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $3, $7, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $3, $7, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $4, $8, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $4, $8, 0x7632;
    add.rn.bf16x2 s, s, t;
    mov.b32 $0, s;
}""",
        "=r,r,r,r,r,r,r,r,r",
        [a0, a1, a2, a3, b0, b1, b2, b3],
        dtype=core.bfloat16,
        is_pure=True,
        pack=2,
        _semantic=_semantic,
    )


@core.builtin
def _bf16_dual_step(acc, a0, a1, a2, a3, b0, b1, b2, b3, _semantic=None):
    return core.inline_asm_elementwise(
        r"""{
    .reg .b32 s, t;
    mov.b32 s, $1;
    prmt.b32 t, $2, $6, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $2, $6, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $3, $7, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $3, $7, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $4, $8, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $4, $8, 0x7632;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $5, $9, 0x5410;
    add.rn.bf16x2 s, s, t;
    prmt.b32 t, $5, $9, 0x7632;
    add.rn.bf16x2 s, s, t;
    mov.b32 $0, s;
}""",
        "=r,r,r,r,r,r,r,r,r,r",
        [acc, a0, a1, a2, a3, b0, b1, b2, b3],
        dtype=core.bfloat16,
        is_pure=True,
        pack=2,
        _semantic=_semantic,
    )


@triton.jit
def _sum_bf16_row32_dual(p, q):
    tl.static_assert(p.shape[1] == 32 and q.shape[1] == 32)
    a = _split_n_2D(p, 16)
    b = _split_n_2D(q, 16)
    acc = _bf16_dual_start(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])
    for i in tl.static_range(1, 4):
        acc = _bf16_dual_step(
            acc,
            a[4 * i],
            a[4 * i + 1],
            a[4 * i + 2],
            a[4 * i + 3],
            b[4 * i],
            b[4 * i + 1],
            b[4 * i + 2],
            b[4 * i + 3],
        )
    return acc


@triton.jit
def _reduce_bf16(a, b):
    return (a + b).to(tl.bfloat16)


# ---------------------------------------------------------------------------
# Coordinate decoding
# ---------------------------------------------------------------------------


@triton.jit
def _decode_fwd_2cta_tile(
    tile_id,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    CAUSAL: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_RATIO: tl.constexpr = 1,
):
    if CAUSAL:
        pair_idx = tile_id // 2
        half_bit = tile_id & 1
        pairs_per_head: tl.constexpr = NUM_PID_M // 2
        off_hz = pair_idx // pairs_per_head
        p_in_head = pair_idx % pairs_per_head
        start_m = tl.where(half_bit == 0, NUM_PID_M - 1 - p_in_head, p_in_head)
        hi = (start_m + 1) * 512
    else:
        off_hz = tile_id // NUM_PID_M
        start_m = tile_id % NUM_PID_M
        hi = N_CTX

    off_z = off_hz // H
    off_h = off_hz % H
    if LAYOUT_BSHD:
        qo_offset_y = off_z * N_CTX + start_m * 512
        kv_offset_y = off_z * N_CTX
        q_offset_x = off_h * HEAD_DIM
        kv_offset_x = (off_h // GQA_RATIO) * HEAD_DIM
    else:
        base_y = off_hz * N_CTX
        qo_offset_y = base_y + start_m * 512
        kv_offset_y = (off_hz // GQA_RATIO) * N_CTX
        q_offset_x = 0
        kv_offset_x = 0
    return start_m, off_hz, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x


@triton.jit
def _decode_fwd_1cta_causal_tile(
    tile_id,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_RATIO: tl.constexpr = 1,
):
    pair_idx = tile_id // 2
    half_bit = tile_id & 1
    pairs_per_head: tl.constexpr = NUM_PID_M // 2
    off_hz = pair_idx // pairs_per_head
    p_in_head = pair_idx % pairs_per_head
    start_m = tl.where(half_bit == 0, NUM_PID_M - 1 - p_in_head, p_in_head)
    hi = (start_m + 1) * 256
    off_z = off_hz // H
    off_h = off_hz % H
    if LAYOUT_BSHD:
        qo_offset_y = off_z * N_CTX + start_m * 256
        kv_offset_y = off_z * N_CTX
        q_offset_x = off_h * HEAD_DIM
        kv_offset_x = (off_h // GQA_RATIO) * HEAD_DIM
    else:
        base_y = off_hz * N_CTX
        qo_offset_y = base_y + start_m * 256
        kv_offset_y = (off_hz // GQA_RATIO) * N_CTX
        q_offset_x = 0
        kv_offset_x = 0
    return start_m, off_hz, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x


# ---------------------------------------------------------------------------
# Softmax block primitives (shared between 2-CTA and 1-CTA!)
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_block_unmasked(
    qk_bar,
    qk_tile,
    p_bar0,
    p_bar1,
    p_bar2,
    p_tile0,
    p_tile1,
    qk_phase,
    qk_scale,
    l_i,
    USE_DUAL_SUM: tl.constexpr,
    USE_2CTA: tl.constexpr,
    CHECK_GAUGE: tl.constexpr = False,
):
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _EXP2_MAGIC: tl.constexpr = 12582912.0
    _EXP2_BF16_SCALE: tl.constexpr = 128.0
    _EXP2_BF16_BIAS: tl.constexpr = 126.0
    _EXP2_CLAMP_SPAN: tl.constexpr = 31488.0
    _A2 = qk_scale * _EXP2_BF16_SCALE
    _B2M: tl.constexpr = _EXP2_MAGIC + _EXP2_BF16_SCALE * (_EXP2_BF16_BIAS - _BF16_FIXED_GAUGE)
    _A2_SAT = qk_scale * (_EXP2_BF16_SCALE / _EXP2_CLAMP_SPAN)
    _B2M_SAT: tl.constexpr = 15609.0 / _EXP2_CLAMP_SPAN  # matches fp32(_B2M) - _EXP2_MAGIC

    tlx.barrier_wait(qk_bar, qk_phase)
    l_ij = tl.zeros([128], dtype=tl.float32)
    p_pending = tl.zeros([128, 32], dtype=tl.bfloat16)
    p_sum_pending = p_pending

    for fragment_id in tl.static_range(0, 4):
        qk_fragment = tlx.local_load(tlx.subslice(qk_tile, fragment_id * 32, 32))
        if CHECK_GAUGE:
            p_h = _s2_exp2_bf16_clamped(qk_fragment, _A2_SAT, _B2M_SAT)
        else:
            p_h = _s2_exp2_bf16(qk_fragment, _A2, _B2M)
        if fragment_id == 0:
            tlx.local_store(tlx.local_slice(p_tile0, [0, 0], [128, 32]), p_h)
            if USE_2CTA:
                tlx.barrier_arrive(p_bar0, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar0)
        elif fragment_id == 1:
            tlx.local_store(tlx.local_slice(p_tile0, [0, 32], [128, 32]), p_h)
            if USE_2CTA:
                tlx.barrier_arrive(p_bar1, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar1)
        elif fragment_id == 2:
            p_pending = p_h
        else:
            tlx.local_store(p_tile1, _join_n_2D([p_pending, p_h]))
            if USE_2CTA:
                tlx.barrier_arrive(p_bar2, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar2)
        if USE_DUAL_SUM:
            if fragment_id % 2 == 0:
                p_sum_pending = p_h
            else:
                sum_pair = _sum_bf16_row32_dual(p_sum_pending, p_h)
                sum_lo, sum_hi = sum_pair.split()
                l_ij += sum_lo.to(tl.float32)
                l_ij += sum_hi.to(tl.float32)
        else:
            l_ij += tl.reduce(p_h, axis=1, combine_fn=_reduce_bf16).to(tl.float32)

    return l_i + l_ij


@triton.jit
def _mask_neg_inf_right_fwd(qk, col_limit, s, i):
    cur = min(max(col_limit - s, 0), 16)
    bit = (-1 << cur) & (1 << i)
    return tl.where(bit == 0, qk, -float("inf"))


@triton.jit
def _mask_zero_bf16_right_fwd(p_h, col_limit, s, i):
    cur = min(max(col_limit - s, 0), 16)
    bit = (-1 << cur) & (1 << i)
    return tl.where(bit == 0, p_h, 0.0).to(tl.bfloat16)


@triton.jit
def _softmax_block_causal_diag(
    qk_bar,
    qk_tile,
    p_bar0,
    p_bar1,
    p_bar2,
    p_tile0,
    p_tile1,
    qk_phase,
    qk_scale,
    offs_m,
    start_n,
    l_i,
    USE_DUAL_SUM: tl.constexpr,
    USE_2CTA: tl.constexpr,
    EXACT_PREFIX_EXP: tl.constexpr = False,
    CHECK_GAUGE: tl.constexpr = False,
):
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _EXP2_MAGIC: tl.constexpr = 12582912.0
    _EXP2_BF16_SCALE: tl.constexpr = 128.0
    _EXP2_BF16_BIAS: tl.constexpr = 126.0
    _EXP2_CLAMP_SPAN: tl.constexpr = 31488.0
    _A2 = qk_scale * _EXP2_BF16_SCALE
    _B2M: tl.constexpr = _EXP2_MAGIC + _EXP2_BF16_SCALE * (_EXP2_BF16_BIAS - _BF16_FIXED_GAUGE)
    _A2_SAT = qk_scale * (_EXP2_BF16_SCALE / _EXP2_CLAMP_SPAN)
    _B2M_SAT: tl.constexpr = 15609.0 / _EXP2_CLAMP_SPAN  # matches fp32(_B2M) - _EXP2_MAGIC

    tlx.barrier_wait(qk_bar, qk_phase)
    l_ij = tl.zeros([128], dtype=tl.float32)
    p_pending = tl.zeros([128, 32], dtype=tl.bfloat16)
    p_sum_pending = p_pending
    offs32 = tl.arange(0, 32)[None, :]
    s32 = offs32 & ~0xF
    i32 = offs32 & 0xF

    for fragment_id in tl.static_range(0, 4):
        qk_fragment = tlx.local_load(tlx.subslice(qk_tile, fragment_id * 32, 32))
        # Keep cols < col_limit_right, i.e., start_n + fragment_id*32 + col <= offs_m
        # <=> col < (offs_m - start_n - fragment_id*32 + 1)
        col_limit_right = (offs_m - (start_n + fragment_id * 32) + 1)[:, None]
        if EXACT_PREFIX_EXP:
            s_masked = tl.map_elementwise(
                _mask_neg_inf_right_fwd, qk_fragment * qk_scale - _BF16_FIXED_GAUGE, col_limit_right, s32, i32
            )
            p_h = tl.math.exp2(s_masked).to(tl.bfloat16)
        else:
            if CHECK_GAUGE:
                p_h = _s2_exp2_bf16_clamped(qk_fragment, _A2_SAT, _B2M_SAT)
            else:
                p_h = _s2_exp2_bf16(qk_fragment, _A2, _B2M)
            p_h = tl.map_elementwise(_mask_zero_bf16_right_fwd, p_h, col_limit_right, s32, i32)

        if fragment_id == 0:
            tlx.local_store(tlx.local_slice(p_tile0, [0, 0], [128, 32]), p_h)
            if USE_2CTA:
                tlx.barrier_arrive(p_bar0, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar0)
        elif fragment_id == 1:
            tlx.local_store(tlx.local_slice(p_tile0, [0, 32], [128, 32]), p_h)
            if USE_2CTA:
                tlx.barrier_arrive(p_bar1, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar1)
        elif fragment_id == 2:
            p_pending = p_h
        else:
            tlx.local_store(p_tile1, _join_n_2D([p_pending, p_h]))
            if USE_2CTA:
                tlx.barrier_arrive(p_bar2, 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(p_bar2)

        if EXACT_PREFIX_EXP:
            # Sum the exact BF16 weights p_h that actually enter PV (fwd) and P^T@dO (bwd)!
            # Guarantees p_h[0,0]/l_0 == 1.0 identically (zero BF16 weight ratio error on row 0)
            # and cuts row 1..2 quantization error in half!
            l_ij += tl.sum(p_h.to(tl.float32), 1)
        elif USE_DUAL_SUM:
            if fragment_id % 2 == 0:
                p_sum_pending = p_h
            else:
                sum_pair = _sum_bf16_row32_dual(p_sum_pending, p_h)
                sum_lo, sum_hi = sum_pair.split()
                l_ij += sum_lo.to(tl.float32)
                l_ij += sum_hi.to(tl.float32)
        else:
            l_ij += tl.reduce(p_h, axis=1, combine_fn=_reduce_bf16).to(tl.float32)

    return l_i + l_ij


@triton.jit
def _softmax_block_causal_zero_skip(
    qk_bar,
    p_bar0,
    p_bar1,
    p_bar2,
    p_tile0,
    p_tile1,
    qk_phase,
):
    """CTA 0 fast-path for strictly masked blocks (d=1, d=3): zero TMEM load, zero exp2, zero sum."""
    tlx.barrier_wait(qk_bar, qk_phase)
    z32 = tl.full([128, 32], 0.0, dtype=tl.bfloat16)
    tlx.local_store(tlx.local_slice(p_tile0, [0, 0], [128, 32]), z32)
    tlx.barrier_arrive(p_bar0, 1, remote_cta_rank=0)
    tlx.local_store(tlx.local_slice(p_tile0, [0, 32], [128, 32]), z32)
    tlx.barrier_arrive(p_bar1, 1, remote_cta_rank=0)
    z64 = tl.full([128, 64], 0.0, dtype=tl.bfloat16)
    tlx.local_store(p_tile1, z64)
    tlx.barrier_arrive(p_bar2, 1, remote_cta_rank=0)


# ---------------------------------------------------------------------------
# PV 32/32/64 pipelined MMA helper (supports both 2-CTA and 1-CTA!)
# ---------------------------------------------------------------------------


@triton.jit
def _pv_32_32_64(p0, p1, b0, b1, b2, phase, v, acc, use_acc, done, V_COLS: tl.constexpr, USE_2CTA: tl.constexpr):
    tlx.barrier_wait(b0, phase)
    tlx.async_dot(
        tlx.local_slice(p0, [0, 0], [128, 32]),
        tlx.local_slice(v, [0, 0], [32, V_COLS]),
        acc,
        use_acc=use_acc,
        force_async=True,
        two_ctas=USE_2CTA,
    )
    tlx.barrier_wait(b1, phase)
    tlx.async_dot(
        tlx.local_slice(p0, [0, 32], [128, 32]),
        tlx.local_slice(v, [32, 0], [32, V_COLS]),
        acc,
        use_acc=True,
        force_async=True,
        two_ctas=USE_2CTA,
    )
    tlx.barrier_wait(b2, phase)
    tlx.async_dot(
        p1,
        tlx.local_slice(v, [64, 0], [64, V_COLS]),
        acc,
        use_acc=True,
        mBarriers=done,
        force_async=True,
        two_ctas=USE_2CTA,
    )


# ---------------------------------------------------------------------------
# Epilogue helper
# ---------------------------------------------------------------------------


@triton.jit
def _finalize_group_o(
    cid: tl.constexpr,
    tile_count,
    l_i,
    M,
    off_hz,
    offs_m,
    N_CTX: tl.constexpr,
    acc_empties,
    acc_tiles,
    qk_empties,
    o_empties,
    o_fulls,
    o_tiles,
    O_HALF_SMEM: tl.constexpr,
    USE_2CTA: tl.constexpr,
    ARRIVE_QK_EMPTY: tl.constexpr = True,
    GAUGE_FLAG=None,
    CHECK_GAUGE: tl.constexpr = False,
    OVERLAP_SO_SQ: tl.constexpr = False,
    GQA_RATIO: tl.constexpr = 1,
    HAS_TAIL_MASK: tl.constexpr = False,
    ACTUAL_N=0,
    NUM_KV_HEADS: tl.constexpr = 0,
    CAUSAL: tl.constexpr = False,
    STRICT_GAUGE: tl.constexpr = False,
):
    if ARRIVE_QK_EMPTY:
        if USE_2CTA:
            tlx.barrier_arrive(qk_empties[cid], 1, remote_cta_rank=0)
        else:
            tlx.barrier_arrive(qk_empties[cid])
    _, phase = get_bufidx_phase(tile_count, 1)
    tlx.barrier_wait(acc_empties[cid], phase)
    inv_l = 1.0 / l_i
    scale = inv_l[:, None]
    if CHECK_GAUGE:
        # Dynamic-range certificate (default for real LLM training): catches overflow, underflow,
        # spikes, and NaN/Inf while tolerating benign BOS attention sinks / induction heads (l_i << 1e6).
        bad_rows = ~((l_i > 1e-7) & (l_i < 1e6))
        if STRICT_GAUGE:
            # Strict Theorem 4 dimensionless mean-weight guard: additionally catches mild variance
            # inflation (sigma_qk >= 1.5x) and moderate negative shifts (mu <= -8) for 1e-2 allclose.
            if CAUSAL:
                n_keys = (offs_m + 1).to(tl.float32)
            else:
                n_keys = tl.full([128], ACTUAL_N if HAS_TAIL_MASK else N_CTX, dtype=tl.float32)
            avg_p = l_i / n_keys
            bad_rows |= (n_keys >= 128.0) & (~((avg_p > 0.005) & (avg_p < 0.65)))
        if HAS_TAIL_MASK:
            bad_rows = bad_rows & (offs_m < ACTUAL_N)
    if O_HALF_SMEM:
        for slice_id in tl.static_range(0, 2):
            slice_cnt = tile_count * 2 + slice_id
            _, o_phase = get_bufidx_phase(slice_cnt, 1)
            tlx.barrier_wait(o_empties[cid], o_phase ^ 1)
            subslice = tlx.subslice(acc_tiles[cid], 64 * slice_id, 64)
            acc = tlx.local_load(subslice)
            if CHECK_GAUGE:
                # Row sum propagates any NaN or Inf without materializing a 2D int32 tensor (zero register spills!)
                acc_bad = ~(tl.abs(tl.sum(acc, axis=1)) < 1e20)
                if HAS_TAIL_MASK:
                    acc_bad = acc_bad & (offs_m < ACTUAL_N)
                bad_rows |= acc_bad
            acc = _mul_f32x2(acc, scale).to(tl.bfloat16)
            tlx.local_store(o_tiles[cid], acc)
            tlx.fence("async_shared")
            tlx.barrier_arrive(o_fulls[cid])
    else:
        # When OVERLAP_SO_SQ=True, caller passes q_empties as o_empties and we wait on current phase (MMA done with Q)!
        tlx.barrier_wait(o_empties[cid], phase if OVERLAP_SO_SQ else (phase ^ 1))
        for slice_id in tl.static_range(0, 2):
            subslice = tlx.subslice(acc_tiles[cid], 64 * slice_id, 64)
            acc = tlx.local_load(subslice)
            if CHECK_GAUGE:
                acc_bad = ~(tl.abs(tl.sum(acc, axis=1)) < 1e20)
                if HAS_TAIL_MASK:
                    acc_bad = acc_bad & (offs_m < ACTUAL_N)
                bad_rows |= acc_bad
            acc = _mul_f32x2(acc, scale).to(tl.bfloat16)
            subslice_o = tlx.local_slice(o_tiles[cid], [0, 64 * slice_id], [128, 64])
            tlx.local_store(subslice_o, acc)
        tlx.fence("async_shared")
        tlx.barrier_arrive(o_fulls[cid])
    if CHECK_GAUGE:
        if tl.sum(bad_rows.to(tl.int32), axis=0) != 0:
            tl.store(GAUGE_FLAG + (off_hz // GQA_RATIO), 1)
            tl.store(GAUGE_FLAG + NUM_KV_HEADS, 1)
    tl.store(M + off_hz.to(tl.int64) * N_CTX + offs_m, inv_l)


# ---------------------------------------------------------------------------
# 2-CTA MMA issuer (dense + causal WITH d=2/d=3 ping-pong into freed qk_tiles[0]!)
# ---------------------------------------------------------------------------


@triton.jit
def _mma_tile_2cta(
    tile_count,
    accum_cnt_kv,
    accum_cnt_qk_h,
    accum_cnt_qk_l,
    hi,
    q_tiles,
    k_tiles,
    v_tiles,
    qk_tiles,
    p_tiles,
    acc_tiles,
    q_fulls,
    q_empties,
    k_fulls,
    k_empties,
    v_fulls,
    v_empties,
    qk_fulls,
    qk_empties,
    p_fulls,
    acc_empties,
    d3_qk_ready,
    d3_qk_empty,
    d3_p_fulls,
    NUM_BUFFERS_KV: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    _, q_phase = get_bufidx_phase(tile_count, 1)
    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
    v_bufIdx, v_phase = k_bufIdx, k_phase

    # --- Block 0 ---
    tlx.barrier_wait(k_fulls[k_bufIdx], k_phase)
    tlx.barrier_wait(q_fulls[0], q_phase)
    k_tile = tlx.local_trans(k_tiles[k_bufIdx])
    # In CAUSAL, previous tile's d=3 used qk_tiles[0], so wait d3_qk_empty[0]; in DENSE wait qk_empties[0]
    if CAUSAL:
        tlx.barrier_wait(d3_qk_empty[0], q_phase ^ 1)
    else:
        tlx.barrier_wait(qk_empties[0], q_phase ^ 1)
    tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]], two_ctas=True)

    tlx.barrier_wait(q_fulls[1], q_phase)
    tlx.barrier_wait(qk_empties[1], q_phase ^ 1)
    tlx.async_dot(
        q_tiles[1],
        k_tile,
        qk_tiles[1],
        use_acc=False,
        mBarriers=[qk_fulls[1], k_empties[k_bufIdx]],
        two_ctas=True,
    )

    _, qk_phase_h = get_bufidx_phase(accum_cnt_qk_h, 1)
    _, qk_phase_l = get_bufidx_phase(accum_cnt_qk_l, 1)

    tlx.barrier_wait(v_fulls[v_bufIdx], v_phase)
    _pv_32_32_64(
        p_tiles[0],
        p_tiles[1],
        p_fulls[0],
        p_fulls[1],
        p_fulls[2],
        qk_phase_h,
        v_tiles[v_bufIdx],
        acc_tiles[0],
        False,
        [],
        64,
        True,
    )
    acc1_init = False

    # --- Main interleaved H+L loop ---
    main_hi = hi - 256 if CAUSAL else hi
    for i in tl.range(128, main_hi, 128):
        v_bufIdx_prev = v_bufIdx
        qk_phase_l_prev = qk_phase_l

        accum_cnt_qk_h += 1
        accum_cnt_qk_l += 1
        accum_cnt_kv += 1
        k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
        v_bufIdx, v_phase = k_bufIdx, k_phase
        _, qk_phase_h = get_bufidx_phase(accum_cnt_qk_h, 1)
        _, qk_phase_l = get_bufidx_phase(accum_cnt_qk_l, 1)

        tlx.barrier_wait(k_fulls[k_bufIdx], k_phase)
        k_tile = tlx.local_trans(k_tiles[k_bufIdx])
        tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]], two_ctas=True)
        if i + 128 >= main_hi:
            tlx.tcgen05_commit(q_empties[0], two_ctas=True)

        _pv_32_32_64(
            p_tiles[2],
            p_tiles[3],
            p_fulls[3],
            p_fulls[4],
            p_fulls[5],
            qk_phase_l_prev,
            v_tiles[v_bufIdx_prev],
            acc_tiles[1],
            acc1_init,
            [v_empties[v_bufIdx_prev]],
            64,
            True,
        )
        acc1_init = True

        tlx.async_dot(
            q_tiles[1],
            k_tile,
            qk_tiles[1],
            use_acc=False,
            mBarriers=[qk_fulls[1], k_empties[k_bufIdx]],
            two_ctas=True,
        )
        if (not CAUSAL) and (i + 128 >= main_hi):
            tlx.tcgen05_commit(q_empties[1], two_ctas=True)

        tlx.barrier_wait(v_fulls[v_bufIdx], v_phase)
        _pv_32_32_64(
            p_tiles[0],
            p_tiles[1],
            p_fulls[0],
            p_fulls[1],
            p_fulls[2],
            qk_phase_h,
            v_tiles[v_bufIdx],
            acc_tiles[0],
            True,
            [],
            64,
            True,
        )

    tlx.tcgen05_commit(acc_empties[0], two_ctas=True)
    accum_cnt_qk_h += 1

    if not CAUSAL:
        _pv_32_32_64(
            p_tiles[2],
            p_tiles[3],
            p_fulls[3],
            p_fulls[4],
            p_fulls[5],
            qk_phase_l,
            v_tiles[v_bufIdx],
            acc_tiles[1],
            acc1_init,
            [acc_empties[1], v_empties[v_bufIdx]],
            64,
            True,
        )
        accum_cnt_qk_l += 1
        accum_cnt_kv += 1
    else:
        # Drain PV^L(d=1)
        _pv_32_32_64(
            p_tiles[2],
            p_tiles[3],
            p_fulls[3],
            p_fulls[4],
            p_fulls[5],
            qk_phase_l,
            v_tiles[v_bufIdx],
            acc_tiles[1],
            acc1_init,
            [v_empties[v_bufIdx]],
            64,
            True,
        )
        accum_cnt_qk_l += 1
        accum_cnt_kv += 1

        # --- Zero-bubble ping-pong for d=2 (qk_tiles[1]) and d=3 (freed qk_tiles[0]!) ---
        k2_buf, k2_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
        _, qk_phase_l2 = get_bufidx_phase(accum_cnt_qk_l, 1)
        tlx.barrier_wait(k_fulls[k2_buf], k2_phase)
        k2_tile = tlx.local_trans(k_tiles[k2_buf])
        tlx.async_dot(
            q_tiles[1],
            k2_tile,
            qk_tiles[1],
            use_acc=False,
            mBarriers=[qk_fulls[1], k_empties[k2_buf]],
            two_ctas=True,
        )

        # Immediately issue QK^L(d=3) into freed qk_tiles[0] (Group H already done reading d=1!)
        k3_buf, k3_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
        tlx.barrier_wait(qk_empties[0], q_phase)
        tlx.barrier_wait(k_fulls[k3_buf], k3_phase)
        k3_tile = tlx.local_trans(k_tiles[k3_buf])
        tlx.async_dot(
            q_tiles[1],
            k3_tile,
            qk_tiles[0],
            use_acc=False,
            mBarriers=[d3_qk_ready[0], k_empties[k3_buf], q_empties[1]],
            two_ctas=True,
        )

        # Now run PV^L(d=2) OVERLAPPED with Softmax L computing d=3 from qk_tiles[0]!
        tlx.barrier_wait(v_fulls[k2_buf], k2_phase)
        _pv_32_32_64(
            p_tiles[2],
            p_tiles[3],
            p_fulls[3],
            p_fulls[4],
            p_fulls[5],
            qk_phase_l2,
            v_tiles[k2_buf],
            acc_tiles[1],
            True,
            [v_empties[k2_buf]],
            64,
            True,
        )

        # Now run PV^L(d=3) from p_tiles[0..1] (d3_p_fulls)!
        tlx.barrier_wait(v_fulls[k3_buf], k3_phase)
        _pv_32_32_64(
            p_tiles[0],
            p_tiles[1],
            d3_p_fulls[0],
            d3_p_fulls[1],
            d3_p_fulls[2],
            q_phase,
            v_tiles[k3_buf],
            acc_tiles[1],
            True,
            [acc_empties[1], v_empties[k3_buf]],
            64,
            True,
        )
        accum_cnt_qk_l += 1  # Only d=2 incremented qk_fulls[1] / p_fulls[3..5]!
        accum_cnt_kv += 2

    return accum_cnt_kv, accum_cnt_qk_h, accum_cnt_qk_l


# ---------------------------------------------------------------------------
# Kernel 1: 2-CTA Persistent Warp-Specialized Forward (Dense + Causal)
# ---------------------------------------------------------------------------


@triton.jit
def _fwd_2cta_persistent_kernel(
    sm_scale,
    M,
    desc_q,
    desc_k,
    desc_v,
    desc_o,
    GAUGE_FLAG,
    Z: tl.constexpr,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    CAUSAL: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    DENSE_REGS: tl.constexpr,
    USE_DUAL_SUM: tl.constexpr,
    O_HALF_SMEM: tl.constexpr,
    CHECK_GAUGE: tl.constexpr = False,
    NO_PREFIX_EX2: tl.constexpr = False,
    AUX_REGS: tl.constexpr = 24,
    SWAP_Q1_V0: tl.constexpr = False,
    GQA_RATIO: tl.constexpr = 1,
    HAS_TAIL_MASK: tl.constexpr = False,
    ACTUAL_N=0,
    STRICT_GAUGE: tl.constexpr = False,
):
    tl.static_assert(HEAD_DIM == 128)
    tl.static_assert(N_CTX % 512 == 0)

    _RCP_LN2: tl.constexpr = 1.4426950408889634
    NUM_PID_M: tl.constexpr = N_CTX // 512
    NUM_TILES: tl.constexpr = Z * H * NUM_PID_M
    NUM_PAIRS: tl.constexpr = NUM_TILES // 2

    cluster_cta_rank = tlx.cluster_cta_rank()
    is_leader = (cluster_cta_rank % 2) == 0
    cluster_id = tl.program_id(0) // 2
    num_clusters = tl.num_programs(0) // 2

    q_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2)
    k_tiles = tlx.local_alloc((64, 128), tl.bfloat16, NUM_BUFFERS_KV)
    v_tiles = tlx.local_alloc((128, 64), tl.bfloat16, NUM_BUFFERS_KV)
    if O_HALF_SMEM:
        o_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 2)
    else:
        o_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2)

    q_fulls = tlx.alloc_barriers(num_barriers=2)
    q_empties = tlx.alloc_barriers(num_barriers=2)
    k_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    k_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    v_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    v_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    o_empties = tlx.alloc_barriers(num_barriers=2)
    o_fulls = tlx.alloc_barriers(num_barriers=2)

    qk_fulls = tlx.alloc_barriers(num_barriers=2)
    acc_empties = tlx.alloc_barriers(num_barriers=2)
    qk_empties = tlx.alloc_barriers(num_barriers=2, arrive_count=2)
    p_fulls = tlx.alloc_barriers(num_barriers=6, arrive_count=2)
    d3_qk_ready = tlx.alloc_barriers(num_barriers=1)
    d3_qk_empty = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    d3_p_fulls = tlx.alloc_barriers(num_barriers=3, arrive_count=2)
    ws_done = tlx.alloc_barriers(num_barriers=1, arrive_count=5)

    qk_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((128, 128), tl.float32, 2, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    p_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 4, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    qk_storage_alias.set_buffer_overlap(
        tlx.reuse_group(
            qk_tiles,
            tlx.reuse_group(p_tiles, group_size=2),
            group_type=tlx.reuse_group_type.shared,
        )
    )
    acc_tiles = tlx.local_alloc((128, 128), tl.float32, 2, tlx.storage_kind.tmem)

    tlx.fence_mbarrier_init_cluster()

    total_iters = (
        2 * tl.cdiv(NUM_PAIRS - cluster_id, num_clusters)
        if CAUSAL
        else tl.cdiv(NUM_TILES - cluster_id, num_clusters)
    )
    valid_cluster = cluster_id < (NUM_PAIRS if CAUSAL else NUM_TILES)
    num_outer = tl.where(valid_cluster, total_iters, 0)
    qk_scale = sm_scale * _RCP_LN2

    with tlx.async_tasks(exclusive=True):
        # TASK 0 (default, 4 warps): Softmax Group H (cid=0) + Epilogue H
        with tlx.async_task("default"):
            accum_cnt_qk = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                start_m, off_hz, _, _, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                offs_m = start_m * 512 + cluster_cta_rank * 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                if not CAUSAL:
                    if HAS_TAIL_MASK:
                        tail_start = (ACTUAL_N // 128) * 128
                        offs_tail = tl.full([128], ACTUAL_N - 1, dtype=tl.int32)
                        for _ in tl.range(0, tail_start, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_unmasked(
                                qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                                ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                        for k_start in tl.range(tail_start, N_CTX, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_causal_diag(
                                qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                                ph, qk_scale, offs_tail, k_start, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                    else:
                        for _ in tl.range(0, N_CTX, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_unmasked(
                                qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                                ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                else:
                    diag_start = start_m * 512
                    for _ in tl.range(0, diag_start, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                        )
                        accum_cnt_qk += 1
                    # d=0 (exact prefix exp ONLY on start_m==0, d=0!)
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    if (not NO_PREFIX_EX2) and (start_m == 0):
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=True, CHECK_GAUGE=CHECK_GAUGE,
                        )
                    else:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, diag_start, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                        )
                    accum_cnt_qk += 1
                    # d=1 (exact prefix exp on start_m==0 keeps rows 128..255 consistent with d=0 and bwd kv_pair==0!)
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    if (not NO_PREFIX_EX2) and (start_m == 0):
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, 128, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=True, CHECK_GAUGE=CHECK_GAUGE,
                        )
                    else:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, diag_start + 128, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                        )
                    accum_cnt_qk += 1

                _finalize_group_o(
                    0, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
                    GAUGE_FLAG=GAUGE_FLAG, CHECK_GAUGE=CHECK_GAUGE,
                    GQA_RATIO=GQA_RATIO, HAS_TAIL_MASK=HAS_TAIL_MASK, ACTUAL_N=ACTUAL_N,
                    NUM_KV_HEADS=(Z * H) // GQA_RATIO, CAUSAL=CAUSAL, STRICT_GAUGE=STRICT_GAUGE,
                )
            tlx.barrier_wait(ws_done[0], 0)

        # TASK 1 (4 warps): Softmax Group L (cid=1) + Epilogue L
        with tlx.async_task(num_warps=4, registers=DENSE_REGS):
            accum_cnt_qk = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                start_m, off_hz, _, _, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                offs_m = start_m * 512 + (2 + cluster_cta_rank) * 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                if not CAUSAL:
                    if HAS_TAIL_MASK:
                        tail_start = (ACTUAL_N // 128) * 128
                        offs_tail = tl.full([128], ACTUAL_N - 1, dtype=tl.int32)
                        for _ in tl.range(0, tail_start, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_unmasked(
                                qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                                ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                        for k_start in tl.range(tail_start, N_CTX, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_causal_diag(
                                qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                                ph, qk_scale, offs_tail, k_start, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                    else:
                        for _ in tl.range(0, N_CTX, 128):
                            _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                            l_i = _softmax_block_unmasked(
                                qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                                ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                            )
                            accum_cnt_qk += 1
                    _finalize_group_o(
                        1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                        acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
                        GAUGE_FLAG=GAUGE_FLAG, CHECK_GAUGE=CHECK_GAUGE,
                        GQA_RATIO=GQA_RATIO, HAS_TAIL_MASK=HAS_TAIL_MASK, ACTUAL_N=ACTUAL_N,
                        NUM_KV_HEADS=(Z * H) // GQA_RATIO, CAUSAL=False, STRICT_GAUGE=STRICT_GAUGE,
                    )
                else:
                    diag_start = start_m * 512
                    # Interior + d=0, d=1 are ALL unmasked for Group L!
                    for _ in tl.range(0, diag_start + 256, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True, CHECK_GAUGE,
                        )
                        accum_cnt_qk += 1
                    # d=2 in qk_tiles[1] -> p_tiles[2..3]
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                        ph, qk_scale, offs_m, diag_start + 256, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                    )
                    accum_cnt_qk += 1
                    tlx.barrier_arrive(qk_empties[1], 1, remote_cta_rank=0)

                    # d=3 ping-ponged in qk_tiles[0] -> p_tiles[0..1] (overlaps PV^L(d=2)!)
                    _, tile_ph = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        d3_qk_ready[0], qk_tiles[0], d3_p_fulls[0], d3_p_fulls[1], d3_p_fulls[2], p_tiles[0], p_tiles[1],
                        tile_ph, qk_scale, offs_m, diag_start + 384, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                    )
                    tlx.barrier_arrive(d3_qk_empty[0], 1, remote_cta_rank=0)
                    _finalize_group_o(
                        1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                        acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
                        ARRIVE_QK_EMPTY=False, GAUGE_FLAG=GAUGE_FLAG, CHECK_GAUGE=CHECK_GAUGE,
                        GQA_RATIO=GQA_RATIO, HAS_TAIL_MASK=HAS_TAIL_MASK, ACTUAL_N=ACTUAL_N,
                        NUM_KV_HEADS=(Z * H) // GQA_RATIO, CAUSAL=True, STRICT_GAUGE=STRICT_GAUGE,
                    )
            tlx.barrier_arrive(ws_done[0])

        # TASK 2 (1 warp): 2-CTA MMA Issuer
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            accum_cnt_kv = 0
            accum_cnt_qk_h = 0
            accum_cnt_qk_l = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, _, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                if is_leader:
                    accum_cnt_kv, accum_cnt_qk_h, accum_cnt_qk_l = _mma_tile_2cta(
                        tile_count,
                        accum_cnt_kv,
                        accum_cnt_qk_h,
                        accum_cnt_qk_l,
                        hi,
                        q_tiles,
                        k_tiles,
                        v_tiles,
                        qk_tiles,
                        p_tiles,
                        acc_tiles,
                        q_fulls,
                        q_empties,
                        k_fulls,
                        k_empties,
                        v_fulls,
                        v_empties,
                        qk_fulls,
                        qk_empties,
                        p_fulls,
                        acc_empties,
                        d3_qk_ready,
                        d3_qk_empty,
                        d3_p_fulls,
                        NUM_BUFFERS_KV,
                        CAUSAL,
                    )
            tlx.barrier_arrive(ws_done[0])

        # TASK 3 (1 warp): First-K preloader
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            accum_cnt_k = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, _, kv_offset_y, _, kv_offset_x = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                buf, phase = get_bufidx_phase(accum_cnt_k, NUM_BUFFERS_KV)
                tlx.barrier_wait(k_empties[buf], phase ^ 1)
                if cluster_cta_rank == 0:
                    tlx.barrier_expect_bytes(k_fulls[buf], 2 * 128 * 128)
                tlx.async_descriptor_load(
                    desc_k,
                    k_tiles[buf],
                    [kv_offset_y + cluster_cta_rank * 64, kv_offset_x],
                    k_fulls[buf],
                    two_ctas=True,
                )
                accum_cnt_k += hi // 128
                tlx.named_barrier_wait(15, 64)
            tlx.barrier_arrive(ws_done[0])

        # TASK 4 (1 warp): Q + V[0] + remaining K/V TMA loader
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            accum_cnt_kv = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                _, q_phase = get_bufidx_phase(tile_count, 1)
                if SWAP_Q1_V0:
                    # Load Q0 -> V[0] -> Q1 so V[0] overlaps while waiting on q_empties[1]!
                    tlx.barrier_wait(q_empties[0], q_phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(q_fulls[0], 2 * 128 * 128 * 2)
                    tlx.async_descriptor_load(
                        desc_q, q_tiles[0], [qo_offset_y + cluster_cta_rank * 128, q_offset_x], q_fulls[0], two_ctas=True
                    )
                    buf, phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(v_empties[buf], phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(v_fulls[buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(
                        desc_v, v_tiles[buf], [kv_offset_y, kv_offset_x + cluster_cta_rank * 64], v_fulls[buf], two_ctas=True
                    )
                    tlx.barrier_wait(q_empties[1], q_phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(q_fulls[1], 2 * 128 * 128 * 2)
                    tlx.async_descriptor_load(
                        desc_q, q_tiles[1], [qo_offset_y + (2 + cluster_cta_rank) * 128, q_offset_x], q_fulls[1], two_ctas=True
                    )
                else:
                    for group_id in tl.static_range(0, 2):
                        tlx.barrier_wait(q_empties[group_id], q_phase ^ 1)
                        if cluster_cta_rank == 0:
                            tlx.barrier_expect_bytes(q_fulls[group_id], 2 * 128 * 128 * 2)
                        tlx.async_descriptor_load(
                            desc_q,
                            q_tiles[group_id],
                            [qo_offset_y + (group_id * 2 + cluster_cta_rank) * 128, q_offset_x],
                            q_fulls[group_id],
                            two_ctas=True,
                        )

                    buf, phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(v_empties[buf], phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(v_fulls[buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(
                        desc_v,
                        v_tiles[buf],
                        [kv_offset_y, kv_offset_x + cluster_cta_rank * 64],
                        v_fulls[buf],
                        two_ctas=True,
                    )
                kv_offset_y += 128
                accum_cnt_kv += 1

                for _ in tl.range(128, hi, 128):
                    buf, phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(k_empties[buf], phase ^ 1)
                    tlx.barrier_wait(v_empties[buf], phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(k_fulls[buf], 2 * 128 * 128)
                        tlx.barrier_expect_bytes(v_fulls[buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(
                        desc_k,
                        k_tiles[buf],
                        [kv_offset_y + cluster_cta_rank * 64, kv_offset_x],
                        k_fulls[buf],
                        two_ctas=True,
                    )
                    tlx.async_descriptor_load(
                        desc_v,
                        v_tiles[buf],
                        [kv_offset_y, kv_offset_x + cluster_cta_rank * 64],
                        v_fulls[buf],
                        two_ctas=True,
                    )
                    kv_offset_y += 128
                    accum_cnt_kv += 1
                tlx.named_barrier_arrive(15, 64)
            tlx.barrier_arrive(ws_done[0])

        # TASK 5 (1 warp): Output TMA Store Epilogue
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, _, qo_offset_y, _, q_offset_x, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                )
                if O_HALF_SMEM:
                    for cid in tl.static_range(0, 2):
                        group_id = cid * 2 + cluster_cta_rank
                        qo_y_split = qo_offset_y + group_id * 128
                        for slice_id in tl.static_range(0, 2):
                            slice_cnt = tile_count * 2 + slice_id
                            _, o_phase = get_bufidx_phase(slice_cnt, 1)
                            tlx.barrier_wait(o_fulls[cid], o_phase)
                            tlx.async_descriptor_store(
                                desc_o,
                                o_tiles[cid],
                                [qo_y_split, q_offset_x + slice_id * 64],
                                eviction_policy="evict_first",
                            )
                            tlx.async_descriptor_store_wait(0)
                            tlx.barrier_arrive(o_empties[cid])
                else:
                    _, phase = get_bufidx_phase(tile_count, 1)
                    for cid in tl.static_range(0, 2):
                        group_id = cid * 2 + cluster_cta_rank
                        tlx.barrier_wait(o_fulls[cid], phase)
                        qo_y_split = qo_offset_y + group_id * 128
                        tlx.async_descriptor_store(
                            desc_o,
                            o_tiles[cid],
                            [qo_y_split, q_offset_x],
                            eviction_policy="evict_first",
                        )
                    tlx.async_descriptor_store_wait(1)
                    tlx.barrier_arrive(o_empties[0])
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[1])
            tlx.barrier_arrive(ws_done[0])


# ---------------------------------------------------------------------------
# Kernel 2: 1-CTA Fixed-Shift Packed-BF16 Causal Forward (Hardware CLC + LPT)
# (BLOCK_M=256, BLOCK_N=128 -> half the diagonal waste of 2-CTA at N=1K..16K!)
# ---------------------------------------------------------------------------


@triton.jit
def _decode_fwd_1cta_lpt_tile(
    tile_id,
    Z: tl.constexpr,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LPT_GROUP_H: tl.constexpr = 0,
    GQA_RATIO: tl.constexpr = 1,
):
    """Longest-Processing-Time-first (start_m descending) tile decode for Hardware CLC."""
    ZH: tl.constexpr = Z * H
    if LPT_GROUP_H > 0:
        tiles_per_grp: tl.constexpr = NUM_PID_M * LPT_GROUP_H
        grp = tile_id // tiles_per_grp
        rem = tile_id % tiles_per_grp
        rank = rem // LPT_GROUP_H
        start_m = NUM_PID_M - 1 - rank
        off_hz = grp * LPT_GROUP_H + (rem % LPT_GROUP_H)
    else:
        rank = tile_id // ZH
        start_m = NUM_PID_M - 1 - rank
        off_hz = tile_id % ZH
    hi = (start_m + 1) * 256
    off_z = off_hz // H
    off_h = off_hz % H
    if LAYOUT_BSHD:
        qo_offset_y = off_z * N_CTX + start_m * 256
        kv_offset_y = off_z * N_CTX
        q_offset_x = off_h * HEAD_DIM
        kv_offset_x = (off_h // GQA_RATIO) * HEAD_DIM
    else:
        base_y = off_hz * N_CTX
        qo_offset_y = base_y + start_m * 256
        kv_offset_y = (off_hz // GQA_RATIO) * N_CTX
        q_offset_x = 0
        kv_offset_x = 0
    return start_m, off_hz, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x


@triton.jit
def _fwd_1cta_causal_persistent_kernel(
    sm_scale,
    M,
    desc_q,
    desc_k,
    desc_v,
    desc_o,
    GAUGE_FLAG,
    Z: tl.constexpr,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    DENSE_REGS: tl.constexpr,
    USE_DUAL_SUM: tl.constexpr,
    O_HALF_SMEM: tl.constexpr,
    CHECK_GAUGE: tl.constexpr = False,
    OVERLAP_SO_SQ: tl.constexpr = False,
    NO_PREFIX_EX2: tl.constexpr = False,
    AUX_REGS: tl.constexpr = 48,
    USE_CLC_LPT: tl.constexpr = False,
    LPT_GROUP_H: tl.constexpr = 0,
    EXACT_H_ONLY: tl.constexpr = False,
    GQA_RATIO: tl.constexpr = 1,
    HAS_TAIL_MASK: tl.constexpr = False,
    ACTUAL_N=0,
    STRICT_GAUGE: tl.constexpr = False,
):
    """1-CTA BLOCK_M=256, BLOCK_N=128 fixed-shift packed BF16 causal forward."""
    tl.static_assert(HEAD_DIM == 128)
    tl.static_assert(N_CTX % 512 == 0)

    _RCP_LN2: tl.constexpr = 1.4426950408889634
    NUM_PID_M: tl.constexpr = N_CTX // 256
    NUM_TILES: tl.constexpr = Z * H * NUM_PID_M
    NUM_PAIRS: tl.constexpr = NUM_TILES // 2

    cta_id = tl.program_id(0)
    num_ctas = tl.num_programs(0)

    kv_tiles = tlx.local_alloc((128, 128), tl.bfloat16, NUM_BUFFERS_KV)
    if OVERLAP_SO_SQ:
        qo_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
        q_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2, reuse=qo_smem_alias)
        o_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2, reuse=qo_smem_alias)
        qo_smem_alias.set_buffer_overlap(
            tlx.reuse_group(q_tiles, o_tiles, group_type=tlx.reuse_group_type.shared)
        )
    else:
        q_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2)
        if O_HALF_SMEM:
            o_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 2)
        else:
            o_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2)

    q_fulls = tlx.alloc_barriers(num_barriers=2)
    q_empties = tlx.alloc_barriers(num_barriers=2)
    kv_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    kv_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    o_empties = tlx.alloc_barriers(num_barriers=2)
    o_fulls = tlx.alloc_warp_barrier(num_barriers=2, num_warps=4)

    qk_fulls = tlx.alloc_barriers(num_barriers=2)
    qk_d1_full = tlx.alloc_barriers(num_barriers=1)
    acc_empties = tlx.alloc_barriers(num_barriers=2)
    qk_empties = tlx.alloc_warp_barrier(num_barriers=2, num_warps=4)
    p_fulls = tlx.alloc_warp_barrier(num_barriers=6, num_warps=4)
    p_d1_fulls = tlx.alloc_warp_barrier(num_barriers=3, num_warps=4)
    ws_done = tlx.alloc_barriers(num_barriers=1, arrive_count=4)

    if USE_CLC_LPT:
        clc_context = tlx.clc_create_context(num_consumers=5)

    qk_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((128, 128), tl.float32, 2, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    p_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 4, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    qk_storage_alias.set_buffer_overlap(
        tlx.reuse_group(
            qk_tiles,
            tlx.reuse_group(p_tiles, group_size=2),
            group_type=tlx.reuse_group_type.shared,
        )
    )
    acc_tiles = tlx.local_alloc((128, 128), tl.float32, 2, tlx.storage_kind.tmem)

    total_iters = 2 * tl.cdiv(NUM_PAIRS - cta_id, num_ctas)
    num_outer = tl.where(cta_id < NUM_PAIRS, total_iters, 0)
    qk_scale = sm_scale * _RCP_LN2

    with tlx.async_tasks(exclusive=True):
        # TASK 0 (default, 4 warps): Softmax Group H (cid=0, rows a+[0,128)) + CLC Producer
        with tlx.async_task("default"):
            accum_cnt_qk = 0
            tile_count = 0
            tile_id = cta_id if USE_CLC_LPT else tl.where(num_outer > 0, 0, -1)
            clc_phase_producer = 1
            clc_phase_consumer = 0
            while tile_id != -1:
                if USE_CLC_LPT:
                    tlx.clc_producer(clc_context, clc_phase_producer)
                    clc_phase_producer ^= 1
                    start_m, off_hz, _, _, _, _, _ = _decode_fwd_1cta_lpt_tile(
                        tile_id, Z, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, LPT_GROUP_H, GQA_RATIO
                    )
                else:
                    pair_id = cta_id + (tile_count // 2) * num_ctas
                    cur_tid = pair_id * 2 + (tile_count & 1)
                    start_m, off_hz, _, _, _, _, _ = _decode_fwd_1cta_causal_tile(
                        cur_tid, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                    )
                offs_m = start_m * 256 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                diag_start = start_m * 256
                for _ in tl.range(0, diag_start, 128):
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_unmasked(
                        qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                        ph, qk_scale, l_i, USE_DUAL_SUM, False, CHECK_GAUGE,
                    )
                    accum_cnt_qk += 1
                _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                if NO_PREFIX_EX2:
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                        ph, qk_scale, offs_m, diag_start, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                    )
                else:
                    if start_m == 0:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True, CHECK_GAUGE=CHECK_GAUGE,
                        )
                    else:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, diag_start, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                        )
                accum_cnt_qk += 1
                _finalize_group_o(
                    0, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties,
                    q_empties if OVERLAP_SO_SQ else o_empties,
                    o_fulls, o_tiles, False if OVERLAP_SO_SQ else O_HALF_SMEM, False,
                    GAUGE_FLAG=GAUGE_FLAG, CHECK_GAUGE=CHECK_GAUGE, OVERLAP_SO_SQ=OVERLAP_SO_SQ,
                    GQA_RATIO=GQA_RATIO, HAS_TAIL_MASK=HAS_TAIL_MASK, ACTUAL_N=ACTUAL_N,
                    NUM_KV_HEADS=(Z * H) // GQA_RATIO, CAUSAL=True, STRICT_GAUGE=STRICT_GAUGE,
                )
                tile_count += 1
                if USE_CLC_LPT:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer)
                    clc_phase_consumer ^= 1
                else:
                    tile_id = tl.where(tile_count < num_outer, tile_count, -1)
            tlx.barrier_wait(ws_done[0], 0)

        # TASK 1 (4 warps): Softmax Group L (cid=1, rows a+[128,256))
        with tlx.async_task(num_warps=4, registers=DENSE_REGS):
            accum_cnt_qk = 0
            tile_count = 0
            tile_id = cta_id if USE_CLC_LPT else tl.where(num_outer > 0, 0, -1)
            clc_phase_consumer = 0
            while tile_id != -1:
                if USE_CLC_LPT:
                    start_m, off_hz, _, _, _, _, _ = _decode_fwd_1cta_lpt_tile(
                        tile_id, Z, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, LPT_GROUP_H, GQA_RATIO
                    )
                else:
                    pair_id = cta_id + (tile_count // 2) * num_ctas
                    cur_tid = pair_id * 2 + (tile_count & 1)
                    start_m, off_hz, _, _, _, _, _ = _decode_fwd_1cta_causal_tile(
                        cur_tid, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                    )
                offs_m = start_m * 256 + 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                diag_start = start_m * 256
                if (not NO_PREFIX_EX2) and (not EXACT_H_ONLY) and (start_m == 0):
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                        ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True, CHECK_GAUGE=CHECK_GAUGE,
                    )
                    accum_cnt_qk += 1
                    tlx.barrier_arrive(qk_empties[1])
                    _, ph_d1 = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_d1_full[0], qk_tiles[0], p_d1_fulls[0], p_d1_fulls[1], p_d1_fulls[2], p_tiles[0], p_tiles[1],
                        ph_d1, qk_scale, offs_m, 128, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True, CHECK_GAUGE=CHECK_GAUGE,
                    )
                else:
                    for _ in tl.range(0, diag_start + 128, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                            ph, qk_scale, l_i, USE_DUAL_SUM, False, CHECK_GAUGE,
                        )
                        accum_cnt_qk += 1
                    tlx.barrier_arrive(qk_empties[1])
                    _, ph_d1 = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_d1_full[0], qk_tiles[0], p_d1_fulls[0], p_d1_fulls[1], p_d1_fulls[2], p_tiles[0], p_tiles[1],
                        ph_d1, qk_scale, offs_m, diag_start + 128, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=False, CHECK_GAUGE=CHECK_GAUGE,
                    )
                _finalize_group_o(
                    1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties,
                    q_empties if OVERLAP_SO_SQ else o_empties,
                    o_fulls, o_tiles, False if OVERLAP_SO_SQ else O_HALF_SMEM, False,
                    ARRIVE_QK_EMPTY=False, GAUGE_FLAG=GAUGE_FLAG, CHECK_GAUGE=CHECK_GAUGE, OVERLAP_SO_SQ=OVERLAP_SO_SQ,
                    GQA_RATIO=GQA_RATIO, HAS_TAIL_MASK=HAS_TAIL_MASK, ACTUAL_N=ACTUAL_N,
                    NUM_KV_HEADS=(Z * H) // GQA_RATIO, CAUSAL=True, STRICT_GAUGE=STRICT_GAUGE,
                )
                tile_count += 1
                if USE_CLC_LPT:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer)
                    clc_phase_consumer ^= 1
                else:
                    tile_id = tl.where(tile_count < num_outer, tile_count, -1)
            tlx.barrier_arrive(ws_done[0])

        # TASK 2 (1 warp): 1-CTA MMA Issuer (skips Group H on final block d=1!)
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            accum_cnt_kv = 0
            accum_cnt_qk_h = 0
            accum_cnt_qk_l = 0
            tile_count = 0
            tile_id = cta_id if USE_CLC_LPT else tl.where(num_outer > 0, 0, -1)
            clc_phase_consumer = 0
            while tile_id != -1:
                if USE_CLC_LPT:
                    _, _, hi, _, _, _, _ = _decode_fwd_1cta_lpt_tile(
                        tile_id, Z, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, LPT_GROUP_H, GQA_RATIO
                    )
                else:
                    pair_id = cta_id + (tile_count // 2) * num_ctas
                    cur_tid = pair_id * 2 + (tile_count & 1)
                    _, _, hi, _, _, _, _ = _decode_fwd_1cta_causal_tile(
                        cur_tid, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                    )
                _, q_phase = get_bufidx_phase(tile_count, 1)
                k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)

                # Block 0
                tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
                tlx.barrier_wait(q_fulls[0], q_phase)
                k_tile = tlx.local_trans(kv_tiles[k_bufIdx])
                tlx.barrier_wait(qk_empties[0], q_phase ^ 1)
                tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])
                if hi == 256:
                    tlx.tcgen05_commit(q_empties[0])

                tlx.barrier_wait(q_fulls[1], q_phase)
                tlx.barrier_wait(qk_empties[1], q_phase ^ 1)
                tlx.async_dot(
                    q_tiles[1], k_tile, qk_tiles[1], use_acc=False, mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]]
                )

                _, qk_phase_h = get_bufidx_phase(accum_cnt_qk_h, 1)
                _, qk_phase_l = get_bufidx_phase(accum_cnt_qk_l, 1)
                tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
                _pv_32_32_64(
                    p_tiles[0], p_tiles[1], p_fulls[0], p_fulls[1], p_fulls[2],
                    qk_phase_h, kv_tiles[v_bufIdx], acc_tiles[0], False, [], 128, False,
                )
                acc1_init = False

                # Remaining interior + d=0 blocks: i in [128, hi - 128)
                main_hi = hi - 128
                for i in tl.range(128, main_hi, 128):
                    v_bufIdx_prev = v_bufIdx
                    qk_phase_l_prev = qk_phase_l
                    accum_cnt_qk_h += 1
                    accum_cnt_qk_l += 1
                    accum_cnt_kv += 2
                    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                    _, qk_phase_h = get_bufidx_phase(accum_cnt_qk_h, 1)
                    _, qk_phase_l = get_bufidx_phase(accum_cnt_qk_l, 1)

                    tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
                    k_tile = tlx.local_trans(kv_tiles[k_bufIdx])
                    tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])
                    if i + 128 >= main_hi:
                        tlx.tcgen05_commit(q_empties[0])

                    _pv_32_32_64(
                        p_tiles[2], p_tiles[3], p_fulls[3], p_fulls[4], p_fulls[5],
                        qk_phase_l_prev, kv_tiles[v_bufIdx_prev], acc_tiles[1], acc1_init, [kv_empties[v_bufIdx_prev]], 128, False,
                    )
                    acc1_init = True

                    tlx.async_dot(
                        q_tiles[1], k_tile, qk_tiles[1], use_acc=False, mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]]
                    )
                    tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
                    _pv_32_32_64(
                        p_tiles[0], p_tiles[1], p_fulls[0], p_fulls[1], p_fulls[2],
                        qk_phase_h, kv_tiles[v_bufIdx], acc_tiles[0], True, [], 128, False,
                    )

                # Group H finished! Release acc_empties[0] and IMMEDIATELY issue QK^L(d=1) into freed qk_tiles[0]!
                tlx.tcgen05_commit(acc_empties[0])
                accum_cnt_qk_h += 1

                k_bufIdx_d1, k_phase_d1 = get_bufidx_phase(accum_cnt_kv + 2, NUM_BUFFERS_KV)
                v_bufIdx_d1, v_phase_d1 = get_bufidx_phase(accum_cnt_kv + 3, NUM_BUFFERS_KV)
                _, ph_d1 = get_bufidx_phase(tile_count, 1)

                tlx.barrier_wait(kv_fulls[k_bufIdx_d1], k_phase_d1)
                k_tile_d1 = tlx.local_trans(kv_tiles[k_bufIdx_d1])
                tlx.async_dot(
                    q_tiles[1],
                    k_tile_d1,
                    qk_tiles[0],
                    use_acc=False,
                    mBarriers=[qk_d1_full[0], kv_empties[k_bufIdx_d1], q_empties[1]],
                )

                # Drain PV^L(d=0) concurrently while Group L computes softmax(d=1) from qk_tiles[0]!
                _pv_32_32_64(
                    p_tiles[2], p_tiles[3], p_fulls[3], p_fulls[4], p_fulls[5],
                    qk_phase_l, kv_tiles[v_bufIdx], acc_tiles[1], acc1_init, [kv_empties[v_bufIdx]], 128, False,
                )
                accum_cnt_qk_l += 1

                # Drain PV^L(d=1) from ping-ponged p_tiles[0, 1]!
                tlx.barrier_wait(kv_fulls[v_bufIdx_d1], v_phase_d1)
                _pv_32_32_64(
                    p_tiles[0], p_tiles[1], p_d1_fulls[0], p_d1_fulls[1], p_d1_fulls[2],
                    ph_d1, kv_tiles[v_bufIdx_d1], acc_tiles[1], True, [acc_empties[1], kv_empties[v_bufIdx_d1]], 128, False,
                )
                accum_cnt_kv += 4
                tile_count += 1
                if USE_CLC_LPT:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer)
                    clc_phase_consumer ^= 1
                else:
                    tile_id = tl.where(tile_count < num_outer, tile_count, -1)
            tlx.barrier_arrive(ws_done[0])

        # TASK 3 (1 warp): Q/K/V TMA loader
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            accum_cnt_kv = 0
            tile_count = 0
            tile_id = cta_id if USE_CLC_LPT else tl.where(num_outer > 0, 0, -1)
            clc_phase_consumer = 0
            while tile_id != -1:
                if USE_CLC_LPT:
                    _, _, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x = _decode_fwd_1cta_lpt_tile(
                        tile_id, Z, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, LPT_GROUP_H, GQA_RATIO
                    )
                else:
                    pair_id = cta_id + (tile_count // 2) * num_ctas
                    cur_tid = pair_id * 2 + (tile_count & 1)
                    _, _, hi, qo_offset_y, kv_offset_y, q_offset_x, kv_offset_x = _decode_fwd_1cta_causal_tile(
                        cur_tid, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                    )
                _, q_phase = get_bufidx_phase(tile_count, 1)
                if OVERLAP_SO_SQ:
                    # Load Q0 -> K0 -> V0 -> Q1 so K0 & V0 overlap while waiting on o_empties[1]!
                    tlx.barrier_wait(o_empties[0], q_phase ^ 1)
                    tlx.barrier_expect_bytes(q_fulls[0], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_q, q_tiles[0], [qo_offset_y, q_offset_x], q_fulls[0])

                    k_buf, k_ph = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[k_buf], k_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[k_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_k, kv_tiles[k_buf], [kv_offset_y, kv_offset_x], kv_fulls[k_buf])

                    v_buf, v_ph = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[v_buf], v_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[v_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_v, kv_tiles[v_buf], [kv_offset_y, kv_offset_x], kv_fulls[v_buf])

                    tlx.barrier_wait(o_empties[1], q_phase ^ 1)
                    tlx.barrier_expect_bytes(q_fulls[1], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_q, q_tiles[1], [qo_offset_y + 128, q_offset_x], q_fulls[1])
                else:
                    # Load Q0
                    tlx.barrier_wait(q_empties[0], q_phase ^ 1)
                    tlx.barrier_expect_bytes(q_fulls[0], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_q, q_tiles[0], [qo_offset_y, q_offset_x], q_fulls[0])
                    # Load K0
                    k_buf, k_ph = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[k_buf], k_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[k_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_k, kv_tiles[k_buf], [kv_offset_y, kv_offset_x], kv_fulls[k_buf])
                    # Load Q1
                    tlx.barrier_wait(q_empties[1], q_phase ^ 1)
                    tlx.barrier_expect_bytes(q_fulls[1], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_q, q_tiles[1], [qo_offset_y + 128, q_offset_x], q_fulls[1])
                    # Load V0
                    v_buf, v_ph = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[v_buf], v_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[v_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_v, kv_tiles[v_buf], [kv_offset_y, kv_offset_x], kv_fulls[v_buf])

                kv_offset_y += 128
                accum_cnt_kv += 2

                for _ in tl.range(128, hi, 128):
                    k_buf, k_ph = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[k_buf], k_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[k_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_k, kv_tiles[k_buf], [kv_offset_y, kv_offset_x], kv_fulls[k_buf])

                    v_buf, v_ph = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[v_buf], v_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[v_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_v, kv_tiles[v_buf], [kv_offset_y, kv_offset_x], kv_fulls[v_buf])
                    kv_offset_y += 128
                    accum_cnt_kv += 2
                tile_count += 1
                if USE_CLC_LPT:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer)
                    clc_phase_consumer ^= 1
                else:
                    tile_id = tl.where(tile_count < num_outer, tile_count, -1)
            tlx.barrier_arrive(ws_done[0])

        # TASK 4 (1 warp): Output TMA Store Epilogue
        with tlx.async_task(num_warps=1, registers=AUX_REGS):
            tile_count = 0
            tile_id = cta_id if USE_CLC_LPT else tl.where(num_outer > 0, 0, -1)
            clc_phase_consumer = 0
            while tile_id != -1:
                if USE_CLC_LPT:
                    _, _, _, qo_offset_y, _, q_offset_x, _ = _decode_fwd_1cta_lpt_tile(
                        tile_id, Z, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, LPT_GROUP_H, GQA_RATIO
                    )
                else:
                    pair_id = cta_id + (tile_count // 2) * num_ctas
                    cur_tid = pair_id * 2 + (tile_count & 1)
                    _, _, _, qo_offset_y, _, q_offset_x, _ = _decode_fwd_1cta_causal_tile(
                        cur_tid, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM, GQA_RATIO
                    )
                if (not OVERLAP_SO_SQ) and O_HALF_SMEM:
                    for cid in tl.static_range(0, 2):
                        qo_y_split = qo_offset_y + cid * 128
                        for slice_id in tl.static_range(0, 2):
                            slice_cnt = tile_count * 2 + slice_id
                            _, o_phase = get_bufidx_phase(slice_cnt, 1)
                            tlx.barrier_wait(o_fulls[cid], o_phase)
                            tlx.async_descriptor_store(
                                desc_o,
                                o_tiles[cid],
                                [qo_y_split, q_offset_x + slice_id * 64],
                                eviction_policy="evict_first",
                            )
                            tlx.async_descriptor_store_wait(0)
                            tlx.barrier_arrive(o_empties[cid])
                elif OVERLAP_SO_SQ:
                    _, phase = get_bufidx_phase(tile_count, 1)
                    # Release o_empties[0] immediately so Task 3 preloads Q0 of tile_count+1 during d=1!
                    tlx.barrier_wait(o_fulls[0], phase)
                    tlx.async_descriptor_store(
                        desc_o, o_tiles[0], [qo_offset_y, q_offset_x], eviction_policy="evict_first"
                    )
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[0])
                    tlx.barrier_wait(o_fulls[1], phase)
                    tlx.async_descriptor_store(
                        desc_o, o_tiles[1], [qo_offset_y + 128, q_offset_x], eviction_policy="evict_first"
                    )
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[1])
                else:
                    _, phase = get_bufidx_phase(tile_count, 1)
                    for cid in tl.static_range(0, 2):
                        tlx.barrier_wait(o_fulls[cid], phase)
                        tlx.async_descriptor_store(
                            desc_o,
                            o_tiles[cid],
                            [qo_offset_y + cid * 128, q_offset_x],
                            eviction_policy="evict_first",
                        )
                    tlx.async_descriptor_store_wait(1)
                    tlx.barrier_arrive(o_empties[0])
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[1])
                tile_count += 1
                if USE_CLC_LPT:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer)
                    clc_phase_consumer ^= 1
                else:
                    tile_id = tl.where(tile_count < num_outer, tile_count, -1)
            tlx.barrier_arrive(ws_done[0])


# ---------------------------------------------------------------------------
# Python host dispatch (cached SM count & allocator -> minimal host overhead!)
# ---------------------------------------------------------------------------

_SM_COUNT_CACHE: dict[int, int] = {}
_ALLOCATOR_SET = False


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def _alloc_fn(size: int, align: int, _):
    return torch.empty(size, dtype=torch.int8, device=torch.cuda.current_device())


def _ensure_allocator():
    global _ALLOCATOR_SET
    if not _ALLOCATOR_SET:
        triton.set_allocator(_alloc_fn)
        _ALLOCATOR_SET = True


def _make_bshd_desc(tensor: torch.Tensor, block_shape: list[int]) -> TensorDescriptor:
    B, N, H, D = tensor.shape
    return TensorDescriptor(tensor, shape=[B * N, H * D], strides=[H * D, 1], block_shape=block_shape)


def _pick_lpt_group_h(N: int, zh_q: int, gqa_ratio: int = 1) -> int:
    """Pick L2-cache-friendly query-head group size (~32 MB K+V working set) dividing Z*H_q cleanly."""
    if N <= 1024:
        target_kv = 64
    elif N <= 4096:
        target_kv = 16
    elif N <= 8192:
        target_kv = 8
    else:
        target_kv = 4
    target = target_kv * gqa_ratio
    grp = min(zh_q, target)
    if gqa_ratio > 1:
        while grp > gqa_ratio and ((zh_q % grp) != 0 or (grp % gqa_ratio) != 0):
            grp -= 1
    while grp > 1 and (zh_q % grp) != 0:
        grp -= 1
    return grp


def _select_fwd_config(N: int, causal: bool, override_mode: str = "auto"):
    """Select (kernel_kind, num_buffers_kv, o_half_smem, dense_regs, use_clc_lpt)."""
    if causal and N < 1024:
        return "1cta", 4, True, 176, True
    if override_mode == "1cta":
        return "1cta", 4, True, 176, False
    if override_mode == "1cta_clc":
        return "1cta", 4, True, 176, True
    if override_mode == "1cta_kv3_ofull":
        return "1cta", 3, False, 176, False
    if override_mode == "2cta_kv3":
        return "2cta_m512", 3, False, 176, False
    if override_mode == "2cta_kv4":
        return "2cta_m512", 4, True, 176, False
    # Auto dispatch based on empirical live B200 profiles
    if causal:
        if N <= 16384:
            # 1-CTA BLOCK_M=256 + Hardware CLC + L2-grouped LPT (+9.2% @ 1K, +8.8% @ 2K, +24.9% @ 4K vs FA4!)
            return "1cta", 4, True, 176, True
        return "2cta_m512", 4, True, 176, False  # 2-CTA KV=4 + d=2/3 ping-pong @ 32K
    else:
        if N >= 32768:
            return "2cta_m512", 4, True, 176, False
        return "2cta_m512", 3, False, 176, False


def _validate_fwd_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, N, H, D] tensors, got q={q.shape}, k={k.shape}, v={v.shape}")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_tlx_fwd requires CUDA tensors on an NVIDIA Blackwell (sm_100a) GPU")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q, k, v must be on the same CUDA device, got {q.device}, {k.device}, {v.device}")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError(f"flash_tlx_fwd currently supports torch.bfloat16 only, got {q.dtype}, {k.dtype}, {v.dtype}")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("prepare_flash_tlx_fwd requires contiguous BSHD tensors; call .contiguous() or use flash_tlx_attn()")
    B, N, H_q, D = q.shape
    B_k, N_k, H_kv, D_k = k.shape
    if B <= 0 or N <= 0 or H_q <= 0 or H_kv <= 0:
        raise ValueError(f"Batch, seqlen, and head counts must be positive, got q={q.shape}, k={k.shape}")
    if B != B_k or N != N_k or k.shape != v.shape:
        raise ValueError(f"Incompatible shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if D != 128 or D_k != 128:
        raise ValueError(f"flash_tlx_fwd currently specializes to head_dim=128, got q.shape[-1]={D}, k.shape[-1]={D_k}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    return B, N, H_q, H_kv, D


def prepare_flash_tlx_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    mode: str = "auto",
    check_gauge: bool = False,
    lpt_group_h_override: int | None = None,
    strict_gauge: bool = False,
):
    """Pre-allocate outputs, TMA TensorDescriptors, and CUDA-Graph-safe launch closure.

    Supports MHA & GQA/MQA (`H_q % H_kv == 0`), arbitrary sequence lengths `N`, and
    zero-sync per-KV-head device-side sparse IEEE FP32 recovery when `check_gauge=True`.
    """
    B, N, H_q, H_kv, D = _validate_fwd_inputs(q, k, v)
    gqa_ratio = H_q // H_kv
    needs_pad = (N % 512) != 0
    N_pad = triton.cdiv(N, 512) * 512 if needs_pad else N

    scale = (1.0 / math.sqrt(D)) if sm_scale is None else sm_scale
    kernel_kind, num_buffers_kv, o_half_smem, dense_regs, use_clc_lpt = _select_fwd_config(N_pad, causal, mode)

    o = torch.empty_like(q)
    inv_l = torch.empty((B, H_q, N), device=q.device, dtype=torch.float32)

    if needs_pad:
        q_buf = torch.zeros((B, N_pad, H_q, D), device=q.device, dtype=q.dtype)
        k_buf = torch.zeros((B, N_pad, H_kv, D), device=k.device, dtype=k.dtype)
        v_buf = torch.zeros((B, N_pad, H_kv, D), device=v.device, dtype=v.dtype)
        o_buf = torch.empty_like(q_buf)
        inv_l_buf = torch.empty((B, H_q, N_pad), device=q.device, dtype=torch.float32)
    else:
        q_buf, k_buf, v_buf, o_buf, inv_l_buf = q, k, v, o, inv_l

    fail_mask = torch.zeros((B * H_kv + 1,), device=q.device, dtype=torch.int32) if check_gauge else inv_l_buf
    if check_gauge:
        inv_l._tlx_fail_mask = fail_mask

    _ensure_allocator()
    sm_count = _get_sm_count(q.device)

    desc_q = _make_bshd_desc(q_buf, [128, 128])
    desc_o = _make_bshd_desc(o_buf, [128, 64] if o_half_smem else [128, 128])
    rec_grid = (min(sm_count, triton.cdiv(N, 64) * B * H_q),)

    if kernel_kind == "2cta_m512":
        desc_k = _make_bshd_desc(k_buf, [64, 128])
        desc_v = _make_bshd_desc(v_buf, [128, 64])
        max_clusters = sm_count // 2
        num_tiles = (N_pad // 512) * B * H_q
        work_units = (num_tiles // 2) if causal else num_tiles
        full_clusters = min(max_clusters, work_units)
        waves = triton.cdiv(work_units, full_clusters)
        packed_clusters = triton.cdiv(work_units, waves)
        grid = (packed_clusters * 2,)

        def _launch():
            if needs_pad:
                q_buf[:, :N].copy_(q)
                k_buf[:, :N].copy_(k)
                v_buf[:, :N].copy_(v)
            if check_gauge:
                fail_mask.zero_()
            _fwd_2cta_persistent_kernel[grid](
                scale,
                inv_l_buf,
                desc_q,
                desc_k,
                desc_v,
                desc_o,
                fail_mask,
                Z=B,
                H=H_q,
                N_CTX=N_pad,
                HEAD_DIM=128,
                NUM_BUFFERS_KV=num_buffers_kv,
                CAUSAL=causal,
                LAYOUT_BSHD=True,
                DENSE_REGS=dense_regs,
                USE_DUAL_SUM=True,
                O_HALF_SMEM=o_half_smem,
                CHECK_GAUGE=check_gauge,
                NO_PREFIX_EX2=False,
                AUX_REGS=24,
                SWAP_Q1_V0=True,
                GQA_RATIO=gqa_ratio,
                HAS_TAIL_MASK=needs_pad,
                ACTUAL_N=N,
                STRICT_GAUGE=strict_gauge,
                num_stages=1,
                num_warps=4,
                ctas_per_cga=(2, 1, 1),
            )
            if check_gauge:
                _fwd_sparse_recovery_bshd[rec_grid](
                    q_buf,
                    k_buf,
                    v_buf,
                    o_buf,
                    inv_l_buf,
                    fail_mask,
                    scale,
                    N,
                    N_pad,
                    B,
                    N_HEAD_Q=H_q,
                    N_HEAD_KV=H_kv,
                    HEAD_DIM=128,
                    CAUSAL=causal,
                    num_warps=4,
                )
            if needs_pad:
                o.copy_(o_buf[:, :N])
                inv_l.copy_(inv_l_buf[:, :, :N])

    else:
        assert causal
        desc_k = _make_bshd_desc(k_buf, [128, 128])
        desc_v = _make_bshd_desc(v_buf, [128, 128])
        if use_clc_lpt:
            num_tiles = (N_pad // 256) * B * H_q
            grid = (num_tiles,)
            if lpt_group_h_override is not None:
                lpt_group_h = lpt_group_h_override
            else:
                lpt_group_h = _pick_lpt_group_h(N_pad, B * H_q, gqa_ratio)
        else:
            num_pairs = (N_pad // 512) * B * H_q
            full_ctas = min(sm_count, num_pairs)
            waves = triton.cdiv(num_pairs, full_ctas)
            packed_ctas = triton.cdiv(num_pairs, waves)
            grid = (packed_ctas,)
            lpt_group_h = 0

        def _launch():
            if needs_pad:
                q_buf[:, :N].copy_(q)
                k_buf[:, :N].copy_(k)
                v_buf[:, :N].copy_(v)
            if check_gauge:
                fail_mask.zero_()
            _fwd_1cta_causal_persistent_kernel[grid](
                scale,
                inv_l_buf,
                desc_q,
                desc_k,
                desc_v,
                desc_o,
                fail_mask,
                Z=B,
                H=H_q,
                N_CTX=N_pad,
                HEAD_DIM=128,
                NUM_BUFFERS_KV=num_buffers_kv,
                LAYOUT_BSHD=True,
                DENSE_REGS=dense_regs,
                USE_DUAL_SUM=True,
                O_HALF_SMEM=o_half_smem,
                CHECK_GAUGE=check_gauge,
                OVERLAP_SO_SQ=False,
                NO_PREFIX_EX2=False,
                AUX_REGS=24,
                USE_CLC_LPT=use_clc_lpt,
                LPT_GROUP_H=lpt_group_h,
                EXACT_H_ONLY=False,
                GQA_RATIO=gqa_ratio,
                HAS_TAIL_MASK=needs_pad,
                ACTUAL_N=N,
                STRICT_GAUGE=strict_gauge,
                num_stages=1,
                num_warps=4,
            )
            if check_gauge:
                _fwd_sparse_recovery_bshd[rec_grid](
                    q_buf,
                    k_buf,
                    v_buf,
                    o_buf,
                    inv_l_buf,
                    fail_mask,
                    scale,
                    N,
                    N_pad,
                    B,
                    N_HEAD_Q=H_q,
                    N_HEAD_KV=H_kv,
                    HEAD_DIM=128,
                    CAUSAL=causal,
                    num_warps=4,
                )
            if needs_pad:
                o.copy_(o_buf[:, :N])
                inv_l.copy_(inv_l_buf[:, :, :N])

    return _launch, o, inv_l, fail_mask


def flash_tlx_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    mode: str = "auto",
    safe_fallback: bool = False,
    lpt_group_h_override: int | None = None,
    strict_gauge: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward attention with optional zero-sync, CUDA-Graph-safe per-KV-head sparse recovery."""
    _validate_fwd_inputs(q, k, v)
    with torch.cuda.device(q.device):
        launch, o, inv_l, _ = prepare_flash_tlx_fwd(
            q,
            k,
            v,
            causal=causal,
            sm_scale=sm_scale,
            mode=mode,
            check_gauge=safe_fallback,
            lpt_group_h_override=lpt_group_h_override,
            strict_gauge=strict_gauge,
        )
        launch()
    return o, inv_l
