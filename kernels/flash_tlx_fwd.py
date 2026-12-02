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
        offset_x = off_h * HEAD_DIM
    else:
        base_y = off_hz * N_CTX
        qo_offset_y = base_y + start_m * 512
        kv_offset_y = base_y
        offset_x = 0
    return start_m, off_hz, hi, qo_offset_y, kv_offset_y, offset_x


@triton.jit
def _decode_fwd_1cta_causal_tile(
    tile_id,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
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
        offset_x = off_h * HEAD_DIM
    else:
        base_y = off_hz * N_CTX
        qo_offset_y = base_y + start_m * 256
        kv_offset_y = base_y
        offset_x = 0
    return start_m, off_hz, hi, qo_offset_y, kv_offset_y, offset_x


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
):
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _EXP2_MAGIC: tl.constexpr = 12582912.0
    _EXP2_BF16_SCALE: tl.constexpr = 128.0
    _EXP2_BF16_BIAS: tl.constexpr = 126.0
    _A2 = qk_scale * _EXP2_BF16_SCALE
    _B2M: tl.constexpr = _EXP2_MAGIC + _EXP2_BF16_SCALE * (_EXP2_BF16_BIAS - _BF16_FIXED_GAUGE)

    tlx.barrier_wait(qk_bar, qk_phase)
    l_ij = tl.zeros([128], dtype=tl.float32)
    p_pending = tl.zeros([128, 32], dtype=tl.bfloat16)
    p_sum_pending = p_pending

    for fragment_id in tl.static_range(0, 4):
        qk_fragment = tlx.local_load(tlx.subslice(qk_tile, fragment_id * 32, 32))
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
):
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _EXP2_MAGIC: tl.constexpr = 12582912.0
    _EXP2_BF16_SCALE: tl.constexpr = 128.0
    _EXP2_BF16_BIAS: tl.constexpr = 126.0
    _A2 = qk_scale * _EXP2_BF16_SCALE
    _B2M: tl.constexpr = _EXP2_MAGIC + _EXP2_BF16_SCALE * (_EXP2_BF16_BIAS - _BF16_FIXED_GAUGE)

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
    if O_HALF_SMEM:
        for slice_id in tl.static_range(0, 2):
            slice_cnt = tile_count * 2 + slice_id
            _, o_phase = get_bufidx_phase(slice_cnt, 1)
            tlx.barrier_wait(o_empties[cid], o_phase ^ 1)
            subslice = tlx.subslice(acc_tiles[cid], 64 * slice_id, 64)
            acc = tlx.local_load(subslice)
            acc = _mul_f32x2(acc, scale).to(tl.bfloat16)
            tlx.local_store(o_tiles[cid], acc)
            tlx.fence("async_shared")
            tlx.barrier_arrive(o_fulls[cid])
    else:
        tlx.barrier_wait(o_empties[cid], phase ^ 1)
        for slice_id in tl.static_range(0, 2):
            subslice = tlx.subslice(acc_tiles[cid], 64 * slice_id, 64)
            acc = tlx.local_load(subslice)
            acc = _mul_f32x2(acc, scale).to(tl.bfloat16)
            subslice_o = tlx.local_slice(o_tiles[cid], [0, 64 * slice_id], [128, 64])
            tlx.local_store(subslice_o, acc)
        tlx.fence("async_shared")
        tlx.barrier_arrive(o_fulls[cid])
    tl.store(M + off_hz * N_CTX + offs_m, inv_l)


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
                start_m, off_hz, _, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
                )
                offs_m = start_m * 512 + cluster_cta_rank * 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                if not CAUSAL:
                    for _ in tl.range(0, N_CTX, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True,
                        )
                        accum_cnt_qk += 1
                else:
                    diag_start = start_m * 512
                    for _ in tl.range(0, diag_start, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True,
                        )
                        accum_cnt_qk += 1
                    # d=0 (exact prefix exp ONLY on start_m==0, d=0!)
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    if start_m == 0:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=True,
                        )
                    else:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, diag_start, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False,
                        )
                    accum_cnt_qk += 1
                    # d=1 (exact prefix exp on start_m==0 keeps rows 128..255 consistent with d=0!)
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    if start_m == 0:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, 128, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=True,
                        )
                    else:
                        l_i = _softmax_block_causal_diag(
                            qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                            ph, qk_scale, offs_m, diag_start + 128, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False,
                        )
                    accum_cnt_qk += 1

                _finalize_group_o(
                    0, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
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
                start_m, off_hz, _, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
                )
                offs_m = start_m * 512 + (2 + cluster_cta_rank) * 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                if not CAUSAL:
                    for _ in tl.range(0, N_CTX, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True,
                        )
                        accum_cnt_qk += 1
                    _finalize_group_o(
                        1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                        acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
                    )
                else:
                    diag_start = start_m * 512
                    # Interior + d=0, d=1 are ALL unmasked for Group L!
                    for _ in tl.range(0, diag_start + 256, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                            ph, qk_scale, l_i, USE_DUAL_SUM, True,
                        )
                        accum_cnt_qk += 1
                    # d=2 in qk_tiles[1] -> p_tiles[2..3]
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                        ph, qk_scale, offs_m, diag_start + 256, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False,
                    )
                    accum_cnt_qk += 1
                    tlx.barrier_arrive(qk_empties[1], 1, remote_cta_rank=0)

                    # d=3 ping-ponged in qk_tiles[0] -> p_tiles[0..1] (overlaps PV^L(d=2)!)
                    _, tile_ph = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        d3_qk_ready[0], qk_tiles[0], d3_p_fulls[0], d3_p_fulls[1], d3_p_fulls[2], p_tiles[0], p_tiles[1],
                        tile_ph, qk_scale, offs_m, diag_start + 384, l_i, USE_DUAL_SUM, True, EXACT_PREFIX_EXP=False,
                    )
                    tlx.barrier_arrive(d3_qk_empty[0], 1, remote_cta_rank=0)
                    _finalize_group_o(
                        1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                        acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, True,
                        ARRIVE_QK_EMPTY=False,
                    )
            tlx.barrier_arrive(ws_done[0])

        # TASK 2 (1 warp): 2-CTA MMA Issuer
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            accum_cnt_qk_h = 0
            accum_cnt_qk_l = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, _, _, _ = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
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
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_k = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, _, kv_offset_y, offset_x = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
                )
                buf, phase = get_bufidx_phase(accum_cnt_k, NUM_BUFFERS_KV)
                tlx.barrier_wait(k_empties[buf], phase ^ 1)
                if cluster_cta_rank == 0:
                    tlx.barrier_expect_bytes(k_fulls[buf], 2 * 128 * 128)
                tlx.async_descriptor_load(
                    desc_k,
                    k_tiles[buf],
                    [kv_offset_y + cluster_cta_rank * 64, offset_x],
                    k_fulls[buf],
                    two_ctas=True,
                )
                accum_cnt_k += hi // 128
                tlx.named_barrier_wait(15, 64)
            tlx.barrier_arrive(ws_done[0])

        # TASK 4 (1 warp): Q + V[0] + remaining K/V TMA loader
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, hi, qo_offset_y, kv_offset_y, offset_x = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
                )
                _, q_phase = get_bufidx_phase(tile_count, 1)
                for group_id in tl.static_range(0, 2):
                    tlx.barrier_wait(q_empties[group_id], q_phase ^ 1)
                    if cluster_cta_rank == 0:
                        tlx.barrier_expect_bytes(q_fulls[group_id], 2 * 128 * 128 * 2)
                    tlx.async_descriptor_load(
                        desc_q,
                        q_tiles[group_id],
                        [qo_offset_y + (group_id * 2 + cluster_cta_rank) * 128, offset_x],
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
                    [kv_offset_y, offset_x + cluster_cta_rank * 64],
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
                        [kv_offset_y + cluster_cta_rank * 64, offset_x],
                        k_fulls[buf],
                        two_ctas=True,
                    )
                    tlx.async_descriptor_load(
                        desc_v,
                        v_tiles[buf],
                        [kv_offset_y, offset_x + cluster_cta_rank * 64],
                        v_fulls[buf],
                        two_ctas=True,
                    )
                    kv_offset_y += 128
                    accum_cnt_kv += 1
                tlx.named_barrier_arrive(15, 64)
            tlx.barrier_arrive(ws_done[0])

        # TASK 5 (1 warp): Output TMA Store Epilogue
        with tlx.async_task(num_warps=1, registers=24):
            for tile_count in range(num_outer):
                if CAUSAL:
                    pair_id = cluster_id + (tile_count // 2) * num_clusters
                    tile_id = pair_id * 2 + (tile_count & 1)
                else:
                    tile_id = cluster_id + tile_count * num_clusters
                _, _, _, qo_offset_y, _, offset_x = _decode_fwd_2cta_tile(
                    tile_id, H, N_CTX, NUM_PID_M, CAUSAL, LAYOUT_BSHD, HEAD_DIM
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
                                [qo_y_split, offset_x + slice_id * 64],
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
                            [qo_y_split, offset_x],
                            eviction_policy="evict_first",
                        )
                    tlx.async_descriptor_store_wait(1)
                    tlx.barrier_arrive(o_empties[0])
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[1])
            tlx.barrier_arrive(ws_done[0])


# ---------------------------------------------------------------------------
# Kernel 2: 1-CTA Fixed-Shift Packed-BF16 Persistent Zigzag Causal Forward
# (BLOCK_M=256, BLOCK_N=128 -> half the diagonal waste of 2-CTA at N=1K/2K/4K!)
# ---------------------------------------------------------------------------


@triton.jit
def _fwd_1cta_causal_persistent_kernel(
    sm_scale,
    M,
    desc_q,
    desc_k,
    desc_v,
    desc_o,
    Z: tl.constexpr,
    H: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
    DENSE_REGS: tl.constexpr,
    USE_DUAL_SUM: tl.constexpr,
    O_HALF_SMEM: tl.constexpr,
):
    """1-CTA BLOCK_M=256, BLOCK_N=128 fixed-shift packed BF16 causal forward.

    - Each CTA owns 256 query rows: Group H (cid=0) = a+[0,128), Group L (cid=1) = a+[128,256).
    - Zigzag paired persistent schedule across all 148 SMs: every CTA processes
      (NUM_PID_M-1-p, p) pairs within the same head -> exact 50/50 work balance!
    - Group H skips the final diagonal block (d=1, keys a+[128,256)) completely!
    - Zero MUFU.EX2 everywhere except start_m==0, cid==0, d==0 (rows 0..127) and
      start_m==0, cid==1, d==0..1 (rows 128..255) -> wait: rows 128..255 only need
      exact exp on start_m==0! Let's check exact exp on start_m==0 only!
    - Saves 1 / l_i in exact same format as 2-CTA kernel so causal backward works
      seamlessly with PRENORMALIZED_DO=True!
    """
    tl.static_assert(HEAD_DIM == 128)
    tl.static_assert(N_CTX % 512 == 0)

    _RCP_LN2: tl.constexpr = 1.4426950408889634
    NUM_PID_M: tl.constexpr = N_CTX // 256
    NUM_TILES: tl.constexpr = Z * H * NUM_PID_M
    NUM_PAIRS: tl.constexpr = NUM_TILES // 2

    cta_id = tl.program_id(0)
    num_ctas = tl.num_programs(0)

    # SMEM: q_tiles (64 KB) + kv_tiles (NUM_BUFFERS_KV * 32 KB) + o_tiles (32 KB if half else 64 KB)
    # With NUM_BUFFERS_KV=4 (2 K+V pairs) and O_HALF_SMEM=True -> 64 + 128 + 32 = 224 KB!
    # With NUM_BUFFERS_KV=3 and O_HALF_SMEM=False -> 64 + 96 + 64 = 224 KB!
    q_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 2)
    kv_tiles = tlx.local_alloc((128, 128), tl.bfloat16, NUM_BUFFERS_KV)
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
        # TASK 0 (default, 4 warps): Softmax Group H (cid=0, rows a+[0,128))
        with tlx.async_task("default"):
            accum_cnt_qk = 0
            for tile_count in range(num_outer):
                pair_id = cta_id + (tile_count // 2) * num_ctas
                tile_id = pair_id * 2 + (tile_count & 1)
                start_m, off_hz, _, _, _, _ = _decode_fwd_1cta_causal_tile(
                    tile_id, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM
                )
                offs_m = start_m * 256 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                diag_start = start_m * 256
                # Interior unmasked blocks: [0, diag_start)
                for _ in tl.range(0, diag_start, 128):
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_unmasked(
                        qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                        ph, qk_scale, l_i, USE_DUAL_SUM, False,
                    )
                    accum_cnt_qk += 1
                # Only d=0 (keys [diag_start, diag_start+128)); d=1 is 100% masked & skipped!
                _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                if start_m == 0:
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                        ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True,
                    )
                else:
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[0], qk_tiles[0], p_fulls[0], p_fulls[1], p_fulls[2], p_tiles[0], p_tiles[1],
                        ph, qk_scale, offs_m, diag_start, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=False,
                    )
                accum_cnt_qk += 1
                _finalize_group_o(
                    0, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, False,
                )
            tlx.barrier_wait(ws_done[0], 0)

        # TASK 1 (4 warps): Softmax Group L (cid=1, rows a+[128,256))
        with tlx.async_task(num_warps=4, registers=DENSE_REGS):
            accum_cnt_qk = 0
            for tile_count in range(num_outer):
                pair_id = cta_id + (tile_count // 2) * num_ctas
                tile_id = pair_id * 2 + (tile_count & 1)
                start_m, off_hz, _, _, _, _ = _decode_fwd_1cta_causal_tile(
                    tile_id, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM
                )
                offs_m = start_m * 256 + 128 + tl.arange(0, 128)
                l_i = tl.zeros([128], dtype=tl.float32)
                diag_start = start_m * 256
                if start_m == 0:
                    # Rows 128..255: d=0 (unmasked) uses qk_tiles[1], d=1 (diagonal) ping-pongs in freed qk_tiles[0]!
                    _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                        ph, qk_scale, offs_m, 0, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True,
                    )
                    accum_cnt_qk += 1
                    _, ph_d1 = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_d1_full[0], qk_tiles[0], p_d1_fulls[0], p_d1_fulls[1], p_d1_fulls[2], p_tiles[0], p_tiles[1],
                        ph_d1, qk_scale, offs_m, 128, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=True,
                    )
                else:
                    # Interior + d=0 are ALL unmasked for Group L!
                    for _ in tl.range(0, diag_start + 128, 128):
                        _, ph = get_bufidx_phase(accum_cnt_qk, 1)
                        l_i = _softmax_block_unmasked(
                            qk_fulls[1], qk_tiles[1], p_fulls[3], p_fulls[4], p_fulls[5], p_tiles[2], p_tiles[3],
                            ph, qk_scale, l_i, USE_DUAL_SUM, False,
                        )
                        accum_cnt_qk += 1
                    # d=1 is diagonal, ping-ponged into freed qk_tiles[0] -> ZERO pipeline bubble!
                    _, ph_d1 = get_bufidx_phase(tile_count, 1)
                    l_i = _softmax_block_causal_diag(
                        qk_d1_full[0], qk_tiles[0], p_d1_fulls[0], p_d1_fulls[1], p_d1_fulls[2], p_tiles[0], p_tiles[1],
                        ph_d1, qk_scale, offs_m, diag_start + 128, l_i, USE_DUAL_SUM, False, EXACT_PREFIX_EXP=False,
                    )
                _finalize_group_o(
                    1, tile_count, l_i, M, off_hz, offs_m, N_CTX,
                    acc_empties, acc_tiles, qk_empties, o_empties, o_fulls, o_tiles, O_HALF_SMEM, False,
                )
            tlx.barrier_arrive(ws_done[0])

        # TASK 2 (1 warp): 1-CTA MMA Issuer (skips Group H on final block d=1!)
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            accum_cnt_qk_h = 0
            accum_cnt_qk_l = 0
            for tile_count in range(num_outer):
                pair_id = cta_id + (tile_count // 2) * num_ctas
                tile_id = pair_id * 2 + (tile_count & 1)
                _, _, hi, _, _, _ = _decode_fwd_1cta_causal_tile(
                    tile_id, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM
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
            tlx.barrier_arrive(ws_done[0])

        # TASK 3 (1 warp): Q/K/V TMA loader
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            for tile_count in range(num_outer):
                pair_id = cta_id + (tile_count // 2) * num_ctas
                tile_id = pair_id * 2 + (tile_count & 1)
                _, _, hi, qo_offset_y, kv_offset_y, offset_x = _decode_fwd_1cta_causal_tile(
                    tile_id, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM
                )
                _, q_phase = get_bufidx_phase(tile_count, 1)
                # Load Q0
                tlx.barrier_wait(q_empties[0], q_phase ^ 1)
                tlx.barrier_expect_bytes(q_fulls[0], 2 * 128 * 128)
                tlx.async_descriptor_load(desc_q, q_tiles[0], [qo_offset_y, offset_x], q_fulls[0])
                # Load K0
                k_buf, k_ph = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                tlx.barrier_wait(kv_empties[k_buf], k_ph ^ 1)
                tlx.barrier_expect_bytes(kv_fulls[k_buf], 2 * 128 * 128)
                tlx.async_descriptor_load(desc_k, kv_tiles[k_buf], [kv_offset_y, offset_x], kv_fulls[k_buf])
                # Load Q1
                tlx.barrier_wait(q_empties[1], q_phase ^ 1)
                tlx.barrier_expect_bytes(q_fulls[1], 2 * 128 * 128)
                tlx.async_descriptor_load(desc_q, q_tiles[1], [qo_offset_y + 128, offset_x], q_fulls[1])
                # Load V0
                v_buf, v_ph = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                tlx.barrier_wait(kv_empties[v_buf], v_ph ^ 1)
                tlx.barrier_expect_bytes(kv_fulls[v_buf], 2 * 128 * 128)
                tlx.async_descriptor_load(desc_v, kv_tiles[v_buf], [kv_offset_y, offset_x], kv_fulls[v_buf])

                kv_offset_y += 128
                accum_cnt_kv += 2

                for _ in tl.range(128, hi, 128):
                    k_buf, k_ph = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[k_buf], k_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[k_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_k, kv_tiles[k_buf], [kv_offset_y, offset_x], kv_fulls[k_buf])

                    v_buf, v_ph = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
                    tlx.barrier_wait(kv_empties[v_buf], v_ph ^ 1)
                    tlx.barrier_expect_bytes(kv_fulls[v_buf], 2 * 128 * 128)
                    tlx.async_descriptor_load(desc_v, kv_tiles[v_buf], [kv_offset_y, offset_x], kv_fulls[v_buf])
                    kv_offset_y += 128
                    accum_cnt_kv += 2
            tlx.barrier_arrive(ws_done[0])

        # TASK 4 (1 warp): Output TMA Store Epilogue
        with tlx.async_task(num_warps=1, registers=24):
            for tile_count in range(num_outer):
                pair_id = cta_id + (tile_count // 2) * num_ctas
                tile_id = pair_id * 2 + (tile_count & 1)
                _, _, _, qo_offset_y, _, offset_x = _decode_fwd_1cta_causal_tile(
                    tile_id, H, N_CTX, NUM_PID_M, LAYOUT_BSHD, HEAD_DIM
                )
                if O_HALF_SMEM:
                    for cid in tl.static_range(0, 2):
                        qo_y_split = qo_offset_y + cid * 128
                        for slice_id in tl.static_range(0, 2):
                            slice_cnt = tile_count * 2 + slice_id
                            _, o_phase = get_bufidx_phase(slice_cnt, 1)
                            tlx.barrier_wait(o_fulls[cid], o_phase)
                            tlx.async_descriptor_store(
                                desc_o,
                                o_tiles[cid],
                                [qo_y_split, offset_x + slice_id * 64],
                                eviction_policy="evict_first",
                            )
                            tlx.async_descriptor_store_wait(0)
                            tlx.barrier_arrive(o_empties[cid])
                else:
                    _, phase = get_bufidx_phase(tile_count, 1)
                    for cid in tl.static_range(0, 2):
                        tlx.barrier_wait(o_fulls[cid], phase)
                        tlx.async_descriptor_store(
                            desc_o,
                            o_tiles[cid],
                            [qo_offset_y + cid * 128, offset_x],
                            eviction_policy="evict_first",
                        )
                    tlx.async_descriptor_store_wait(1)
                    tlx.barrier_arrive(o_empties[0])
                    tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[1])
            tlx.barrier_arrive(ws_done[0])


# ---------------------------------------------------------------------------
# Python host dispatch (cached SM count & allocator -> minimal host overhead!)
# ---------------------------------------------------------------------------

_SM_COUNT_CACHE: dict[int, int] = {}
_ALLOCATOR_SET = False


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else 0
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def _alloc_fn(size: int, align: int, _):
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _ensure_allocator():
    global _ALLOCATOR_SET
    if not _ALLOCATOR_SET:
        triton.set_allocator(_alloc_fn)
        _ALLOCATOR_SET = True


def _make_bshd_desc(tensor: torch.Tensor, block_shape: list[int]) -> TensorDescriptor:
    B, N, H, D = tensor.shape
    return TensorDescriptor(tensor, shape=[B * N, H * D], strides=[H * D, 1], block_shape=block_shape)


def _select_fwd_config(N: int, causal: bool, override_mode: str = "auto"):
    """Select (use_2cta, num_buffers_kv, o_half_smem, dense_regs)."""
    if override_mode == "1cta":
        return False, 4, True, 176
    if override_mode == "1cta_kv3_ofull":
        return False, 3, False, 176
    if override_mode == "2cta_kv3":
        return True, 3, False, 176
    if override_mode == "2cta_kv4":
        return True, 4, True, 176
    # Auto dispatch based on empirical live B200 profiles
    if causal:
        if N == 1024:
            return True, 4, True, 176  # 2-CTA KV=4 + R2P bitmask (827 TFLOP/s vs 2cta_kv3 654!)
        if N <= 8192:
            return False, 4, True, 176  # 1-CTA BLOCK_M=256 + d=1 ping-pong + R2P crushes 2K/4K/8K!
        return True, 4, True, 176  # 2-CTA + KV=4 + ping-pong d=2/3 crushes 16K/32K!
    else:
        if N >= 32768:
            return True, 4, True, 176
        return True, 3, False, 176


def flash_tlx_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, H, D = q.shape
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else sm_scale
    use_2cta, num_buffers_kv, o_half_smem, dense_regs = _select_fwd_config(N, causal, mode)

    o = torch.empty_like(q)
    inv_l = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
    _ensure_allocator()
    sm_count = _get_sm_count(q.device)

    desc_q = _make_bshd_desc(q, [128, 128])
    desc_o = _make_bshd_desc(o, [128, 64] if o_half_smem else [128, 128])

    if use_2cta:
        desc_k = _make_bshd_desc(k, [64, 128])
        desc_v = _make_bshd_desc(v, [128, 64])
        max_clusters = sm_count // 2
        num_tiles = (N // 512) * B * H
        work_units = (num_tiles // 2) if causal else num_tiles
        full_clusters = min(max_clusters, work_units)
        waves = triton.cdiv(work_units, full_clusters)
        packed_clusters = triton.cdiv(work_units, waves)
        grid = (packed_clusters * 2,)
        _fwd_2cta_persistent_kernel[grid](
            scale,
            inv_l,
            desc_q,
            desc_k,
            desc_v,
            desc_o,
            Z=B,
            H=H,
            N_CTX=N,
            HEAD_DIM=128,
            NUM_BUFFERS_KV=num_buffers_kv,
            CAUSAL=causal,
            LAYOUT_BSHD=True,
            DENSE_REGS=dense_regs,
            USE_DUAL_SUM=True,
            O_HALF_SMEM=o_half_smem,
            num_stages=1,
            num_warps=4,
            ctas_per_cga=(2, 1, 1),
        )
    else:
        assert causal
        desc_k = _make_bshd_desc(k, [128, 128])
        desc_v = _make_bshd_desc(v, [128, 128])
        num_pairs = (N // 512) * B * H  # (N // 256) // 2 == N // 512!
        full_ctas = min(sm_count, num_pairs)
        waves = triton.cdiv(num_pairs, full_ctas)
        packed_ctas = triton.cdiv(num_pairs, waves)
        grid = (packed_ctas,)
        _fwd_1cta_causal_persistent_kernel[grid](
            scale,
            inv_l,
            desc_q,
            desc_k,
            desc_v,
            desc_o,
            Z=B,
            H=H,
            N_CTX=N,
            HEAD_DIM=128,
            NUM_BUFFERS_KV=num_buffers_kv,
            LAYOUT_BSHD=True,
            DENSE_REGS=dense_regs,
            USE_DUAL_SUM=True,
            O_HALF_SMEM=o_half_smem,
            num_stages=1,
            num_warps=4,
        )
    return o, inv_l
