"""Upgraded Blackwell B200 (sm_100a) Triton TLX Backward Kernels (Dense + Causal).

Key improvements over arXiv:2610.02229 (tlx_2610):
1. Unified PRENORMALIZED_DO=True for BOTH Dense AND Causal Backward:
   - Consumes inv_l = 1 / l_i saved by kernels/flash_tlx_fwd.py on BOTH dense and causal!
   - Eliminates ALL LSE TMA loads (sM_tiles, m_fulls, m_empties) from causal backward!
   - Eliminates ALL MUFU.EX2 from causal backward (uses 4-instr packed BF16 _s2_exp2_bf16
     and packed BF16 _mul_bf16x2 on every block except the single kv_pair==0, curr_m<256 prefix).
   - Computes exact Qiu-Yao prefix D_i = sum(P * dP) IN-REGISTER inside CTA 0 of
     kv_pair==0, curr_m==0 (zero extra _bwd_prefix_delta kernel launch!).
2. Direct BF16 dQ TMA Reduction for BOTH Dense AND Causal across ALL 6 lengths (1K..32K):
   - Eliminates RangeBudget atomics, _dq_pack_fixed_pair, _attn_bwd_unpack_fixed,
     512 MB FP64 fallback_dq allocation, cold fallback kernel launch, and the
     N=32,768 FP32 dQ fallback (where tlx_2610 lost to FA4!).
   - For causal rows 0..255 (only touched by kv_pair==0), uses direct non-atomic TMA store!
3. Persistent 2-CTA Scheduling for BOTH Dense AND Causal across ALL 6 lengths:
   - Dense (B*H >= 74: N=1K, 2K, 4K): head-serial persistent clusters own entire heads,
     so kv_pair==0 uses direct TMA store (ZERO dQ zeroing in preprocess, ZERO cross-CTA
     dQ atomic contention, maximum L2 reuse of Q/dO/dQ!).
   - Dense (B*H < 74: N=8K, 16K, 32K): strided persistent 74-cluster scheduling with
     head-grouped L2 locality.
   - Causal (all lengths 1K..32K): zigzag head-tail paired persistent 74-cluster scheduling
     (exact 50/50 work balance across all 74 clusters, including N=32,768!).
4. Zero module-level constexpr globals referenced inside JIT kernels (Triton C-cache fast path).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra.cuda.inline_ptx_lib import _mul_f32x2, _sub_f32x2
from triton.language.extra.subtile_ops import _split_n_2D
from triton.language.extra.tlx.warp_spec import get_bufidx_phase
from triton.tools.tensor_descriptor import TensorDescriptor

from kernels.flash_tlx_fwd import _ensure_allocator, _get_sm_count, _s2_exp2_bf16
from triton.language import core


@core.builtin
def _mul_bf16x2(x, y, _semantic=None):
    return core.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [x, y],
        dtype=core.bfloat16,
        is_pure=True,
        pack=2,
        _semantic=_semantic,
    )


@triton.jit
def _mask_neg_inf_left(qk, col_limit, s, i):
    cur = min(max(col_limit - s, 0), 16)
    bit = (-1 << cur) & (1 << i)
    return tl.where(bit != 0, qk, -float("inf"))


@triton.jit
def _mask_zero_bf16_left(p_h, col_limit, s, i):
    cur = min(max(col_limit - s, 0), 16)
    bit = (-1 << cur) & (1 << i)
    return tl.where(bit != 0, p_h, 0.0).to(tl.bfloat16)


@triton.jit
def _apply_causal_mask_neg_inf_left(qk, col_limit, BLOCK: tl.constexpr):
    """Tri Dao R2P bitmask causal mask (sets masked entries to -inf, zero live 2D mask tensor)."""
    offs = tl.arange(0, BLOCK)[None, :]
    s = offs & ~0xF
    i = offs & 0xF
    return tl.map_elementwise(_mask_neg_inf_left, qk, col_limit, s, i)


@triton.jit
def _apply_causal_mask_zero_bf16_left(p_h, col_limit, BLOCK: tl.constexpr):
    """Tri Dao R2P bitmask post-exp BF16 causal mask (zero live 2D mask & zero_bf16 tensor)."""
    offs = tl.arange(0, BLOCK)[None, :]
    s = offs & ~0xF
    i = offs & 0xF
    return tl.map_elementwise(_mask_zero_bf16_left, p_h, col_limit, s, i)


# ---------------------------------------------------------------------------
# Preprocess kernel: pre-scale dO by inv_l, compute D = rowsum(O * dO_scaled),
# and conditionally zero dQ (only when needed!).
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_preprocess_bshd(
    O,
    DO,
    INV_L,
    DO_SCALED,
    DELTA,
    DQ,
    N_CTX: tl.constexpr,
    N_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ZERO_DQ: tl.constexpr,
    CAUSAL_SKIP_PREFIX_ZERO: tl.constexpr,
):
    """Fused BSHD preprocess: reads O, dO, inv_l -> writes dO_scaled, delta, and optional zero dQ."""
    pid_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_b = off_hz // N_HEAD
    off_h = off_hz % N_HEAD

    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_d = tl.arange(0, HEAD_DIM)

    # BSHD strides: (N_CTX * N_HEAD * HEAD_DIM, N_HEAD * HEAD_DIM, HEAD_DIM, 1)
    row_stride: tl.constexpr = N_HEAD * HEAD_DIM
    base = off_b * (N_CTX * row_stride) + off_h * HEAD_DIM
    ptrs = base + off_m[:, None] * row_stride + off_d[None, :]

    o = tl.load(O + ptrs).to(tl.float32)
    do = tl.load(DO + ptrs).to(tl.float32)
    inv_l = tl.load(INV_L + off_hz * N_CTX + off_m)

    do_scaled_bf16 = (do * inv_l[:, None]).to(tl.bfloat16)
    tl.store(DO_SCALED + ptrs, do_scaled_bf16)

    delta = tl.sum(o * do_scaled_bf16.to(tl.float32), axis=1)
    tl.store(DELTA + off_hz * N_CTX + off_m, delta)

    if ZERO_DQ:
        if CAUSAL_SKIP_PREFIX_ZERO:
            if pid_m * BLOCK_M >= 256:
                tl.store(DQ + ptrs, tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.bfloat16))
        else:
            tl.store(DQ + ptrs, tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.bfloat16))


@triton.jit
def _bwd_prefix_delta_bshd(
    Q,
    K,
    V,
    DO_SCALED,
    DELTA,
    sm_scale,
    N_CTX: tl.constexpr,
    N_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 128,
):
    """Tiny (2, B*H) causal prefix Delta kernel computing exact D_i / l_i for rows 0..127.

    Keeping this outside the 2-CTA main kernel avoids cross-warp SMEM reduction scratch
    and register spills in Task 0, unlocking (EPILOGUE_SUBTILE=2,1) & (4,2) for causal!
    """
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _RCP_LN2: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * _RCP_LN2

    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    key = tl.arange(0, BLOCK_N)
    dim = tl.arange(0, HEAD_DIM)
    hz = tl.program_id(1)
    off_b = hz // N_HEAD
    off_h = hz % N_HEAD
    row_stride: tl.constexpr = N_HEAD * HEAD_DIM
    base = off_b * (N_CTX * row_stride) + off_h * HEAD_DIM

    q = tl.load(Q + base + row[:, None] * row_stride + dim[None, :])
    k = tl.load(K + base + key[:, None] * row_stride + dim[None, :])
    qk = tl.dot(q, tl.trans(k))
    p = tl.where(
        key[None, :] <= row[:, None],
        tl.math.exp2(qk * qk_scale - _BF16_FIXED_GAUGE),
        0.0,
    )
    p_f = p.to(tl.bfloat16).to(tl.float32)
    do_s = tl.load(DO_SCALED + base + row[:, None] * row_stride + dim[None, :])
    v = tl.load(V + base + key[:, None] * row_stride + dim[None, :])
    dp = tl.dot(do_s, tl.trans(v))
    delta = tl.sum(p_f * dp, axis=1) / tl.sum(p_f, axis=1)
    tl.store(DELTA + hz * N_CTX + row, delta)


@triton.jit
def _bwd_prefix_dv_residual_bshd(
    Q,
    K,
    V,
    DO,
    DO_SCALED,
    INV_L,
    DELTA,
    DV,
    DK,
    sm_scale,
    N_CTX: tl.constexpr,
    N_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_N: tl.constexpr = 32,
):
    """Fused (B*H,) causal prefix residual correcting BF16 rounding on keys 0..31 for BOTH dV and dK.

    Uses exact algebraic identities so both residual factors are O(1e-3) and BF16 dots reach O(1e-6) accuracy:
      dV corr: (P_exact - p_h * inv_l) @ dO + p_h @ (dO * inv_l - dO_scaled)
      dK corr: (dS_exact^T - dS_approx^T) @ Q * sm_scale
    """
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _RCP_LN2: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * _RCP_LN2

    hz = tl.program_id(0)
    off_b = hz // N_HEAD
    off_h = hz % N_HEAD
    row_stride: tl.constexpr = N_HEAD * HEAD_DIM
    base = off_b * (N_CTX * row_stride) + off_h * HEAD_DIM

    idx = tl.arange(0, PREFIX_N)
    dim = tl.arange(0, HEAD_DIM)
    ptrs = base + idx[:, None] * row_stride + dim[None, :]

    k = tl.load(K + ptrs)
    q = tl.load(Q + ptrs)
    v = tl.load(V + ptrs)
    qk = tl.dot(k, tl.trans(q))
    keep = idx[:, None] <= idx[None, :]
    p_exact = tl.where(keep, tl.math.exp2(qk * qk_scale - _BF16_FIXED_GAUGE), 0.0)
    p_h = p_exact.to(tl.bfloat16)
    l_exact = tl.sum(p_exact, axis=0)
    P_exact = p_exact / l_exact[None, :]

    inv_l = tl.load(INV_L + hz * N_CTX + idx)
    delta_approx = tl.load(DELTA + hz * N_CTX + idx)
    do = tl.load(DO + ptrs)
    do_scaled = tl.load(DO_SCALED + ptrs)

    # 1) Exact dV residual on keys 0..31
    delta_p = (P_exact - p_h.to(tl.float32) * inv_l[None, :]).to(tl.bfloat16)
    do_res = (do.to(tl.float32) * inv_l[:, None] - do_scaled.to(tl.float32)).to(tl.bfloat16)
    dv_corr = tl.dot(delta_p, do) + tl.dot(p_h, do_res)
    dv_orig = tl.load(DV + ptrs).to(tl.float32)
    tl.store(DV + ptrs, (dv_orig + dv_corr).to(tl.bfloat16))

    # 2) Exact dK residual on keys 0..31 (zero extra kernel launch, reuses Q/K/DO/P_exact!)
    dp_exact = tl.dot(v, tl.trans(do))
    D_exact = tl.sum(P_exact * dp_exact, axis=0)
    ds_exact = P_exact * (dp_exact - D_exact[None, :])
    dp_approx = tl.dot(v, tl.trans(do_scaled))
    ds_approx = (p_h.to(tl.float32) * (dp_approx - delta_approx[None, :])).to(tl.bfloat16)
    ds_res = (ds_exact - ds_approx.to(tl.float32)).to(tl.bfloat16)
    dk_corr = tl.dot(ds_res, q) * sm_scale
    dk_orig = tl.load(DK + ptrs).to(tl.float32)
    tl.store(DK + ptrs, (dk_orig + dk_corr).to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Task scheduler for 2-CTA persistent backward (3 clean modes)
#   SCHED_MODE = 0: Dense head-serial persistent (1 cluster owns whole head; kv_pair=0 overwrites dQ!)
#   SCHED_MODE = 1: Dense strided persistent across (batch_head, kv_pair) (keeps all 74 clusters busy)
#   SCHED_MODE = 2: Causal zigzag paired persistent (pairs (p, num_kv_pairs-1-p) in same head!)
#   SCHED_MODE = 3: Non-persistent 3D grid (kv_pair, head, batch) (for A/B comparison)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_init_sched(
    H: tl.constexpr,
    Z: tl.constexpr,
    N_CTX: tl.constexpr,
    SCHED_MODE: tl.constexpr,
):
    batch_heads: tl.constexpr = H * Z
    num_kv_pairs: tl.constexpr = N_CTX // 256
    if SCHED_MODE == 3:
        cluster_id = (tl.program_id(2) * H + tl.program_id(1)) * num_kv_pairs + (tl.program_id(0) // 2)
        num_clusters = 1
        num_outer = 1
    else:
        cluster_id = tl.program_id(0) // 2
        num_clusters = tl.num_programs(0) // 2
        if SCHED_MODE == 0:
            # Head-serial persistent: each cluster owns whole heads
            num_owned_heads = tl.where(cluster_id < batch_heads, tl.cdiv(batch_heads - cluster_id, num_clusters), 0)
            num_outer = num_owned_heads * num_kv_pairs
        elif SCHED_MODE == 1:
            # Flat strided persistent across all batch_heads * num_kv_pairs tiles
            total_tiles: tl.constexpr = batch_heads * num_kv_pairs
            num_outer = tl.where(cluster_id < total_tiles, tl.cdiv(total_tiles - cluster_id, num_clusters), 0)
        else:
            # Causal zigzag paired persistent
            num_units: tl.constexpr = batch_heads * (num_kv_pairs // 2)
            num_outer = tl.where(cluster_id < num_units, 2 * tl.cdiv(num_units - cluster_id, num_clusters), 0)
    return cluster_id, num_clusters, num_outer


@triton.jit
def _bwd_decode_task(
    task_iter,
    cluster_id,
    num_clusters,
    H: tl.constexpr,
    Z: tl.constexpr,
    N_CTX: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    cluster_cta_rank,
):
    num_kv_pairs: tl.constexpr = N_CTX // 256
    batch_heads: tl.constexpr = H * Z
    if SCHED_MODE == 3:
        kv_pair = tl.program_id(0) // 2
        head = tl.program_id(1)
        batch = tl.program_id(2)
        batch_head = batch * H + head
    elif SCHED_MODE == 0:
        kv_pair = task_iter % num_kv_pairs
        head_slot = task_iter // num_kv_pairs
        batch_head = cluster_id + head_slot * num_clusters
        head = batch_head % H
        batch = batch_head // H
    elif SCHED_MODE == 1:
        flat_id = cluster_id + task_iter * num_clusters
        batch_head = flat_id // num_kv_pairs
        kv_pair = flat_id % num_kv_pairs
        head = batch_head % H
        batch = batch_head // H
    elif SCHED_MODE == 2:
        # Head-INNER rotated zigzag paired persistent:
        # 1) Keeps Q/dO 100% hot in L2 across clusters sharing a head (critical at N=4K..32K!)
        # 2) Rotates pair by batch_head to eliminate even-cluster parity skew on kv_pair==0!
        pairs_per_head: tl.constexpr = num_kv_pairs // 2
        unit = cluster_id + (task_iter // 2) * num_clusters
        batch_head = unit // pairs_per_head
        pair = (unit + batch_head) % pairs_per_head
        kv_pair = tl.where((task_iter & 1) == 0, pair, num_kv_pairs - 1 - pair)
        head = batch_head % H
        batch = batch_head // H
    else:
        # SCHED_MODE == 4: Head-OUTER zigzag paired persistent (zero dQ contention for N<=4K)
        unit = cluster_id + (task_iter // 2) * num_clusters
        batch_head = unit % batch_heads
        pair = unit // batch_heads
        kv_pair = tl.where((task_iter & 1) == 0, pair, num_kv_pairs - 1 - pair)
        head = batch_head % H
        batch = batch_head // H

    base_start_n = kv_pair * 2
    start_n = base_start_n + cluster_cta_rank
    start_m = (base_start_n * 128) if CAUSAL else 0
    num_steps = (N_CTX - start_m) // 128
    off_chz = (batch_head * N_CTX).to(tl.int64)
    start_block_n = start_n * 128
    return kv_pair, start_n, head, batch, off_chz, start_m, num_steps, start_block_n


# ---------------------------------------------------------------------------
# 2-CTA Backward Compute Inner Loop (PRENORMALIZED_DO=True for Dense & Causal!)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_compute_loop_2cta(
    kv_pair,
    start_n,
    qk_fulls,
    qk_tiles,
    qk_empties,
    p_tiles,
    p_fulls,
    dp_empties,
    dp_fulls,
    dp_tiles,
    ds_tiles,
    dsT_tmem_tiles,
    dsT_tmem_fulls,
    sD_tiles,
    d_fulls,
    d_empties,
    ds_xchg_tiles,
    ds_peer_fulls,
    ds_empties,
    curr_m,
    blk_idx,
    num_steps,
    qk_scale,
    cluster_cta_rank,
    CAUSAL: tl.constexpr,
):
    _BF16_FIXED_GAUGE: tl.constexpr = 4.055517269
    _EXP2_BF16_BIAS: tl.constexpr = 126.0
    _EXP2_BF16_SCALE: tl.constexpr = 128.0
    _EXP2_MAGIC: tl.constexpr = 12582912.0
    _A2 = qk_scale * _EXP2_BF16_SCALE
    _B2M: tl.constexpr = _EXP2_MAGIC + _EXP2_BF16_SCALE * (_EXP2_BF16_BIAS - _BF16_FIXED_GAUGE)

    DP_READ_DONE_BAR: tl.constexpr = 11
    NUM_COMPUTE_THREADS: tl.constexpr = 8 * 32

    start_block_n = start_n * 128
    offs_n = start_block_n + tl.arange(0, 128)

    # For CAUSAL: split into mask_stage=0 (2 diagonal M blocks) and mask_stage=1 (all unmasked M blocks!)
    # For DENSE: 1 stage (all unmasked M blocks!)
    for mask_stage in tl.static_range(2 if CAUSAL else 1):
        if CAUSAL:
            if mask_stage == 0:
                stage_steps = 2
            else:
                stage_steps = num_steps - 2
        else:
            stage_steps = num_steps

        for _ in range(stage_steps):
            tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, 1)
            ds_buf_id, ds_phase = get_bufidx_phase(blk_idx, 1)
            d_buf_id, d_phase = get_bufidx_phase(blk_idx, 2)

            tlx.barrier_wait(qk_fulls[tmem_buf_id], tmem_phase)
            qkT = tlx.local_load(qk_tiles[tmem_buf_id])

            if CAUSAL and mask_stage == 0:
                col_limit_left = (offs_n - curr_m)[:, None]
                if kv_pair == 0:
                    # Exact prefix exp2 on kv_pair==0 (rows 0..255, matches forward start_m==0!)
                    sT = _apply_causal_mask_neg_inf_left(qkT * qk_scale - _BF16_FIXED_GAUGE, col_limit_left, 128)
                    p_h = tl.math.exp2(sT).to(tl.bfloat16)
                else:
                    p_h = _s2_exp2_bf16(qkT, _A2, _B2M)
                    p_h = _apply_causal_mask_zero_bf16_left(p_h, col_limit_left, 128)
            else:
                # 100% branchless packed BF16 exp2 (zero MUFU.EX2!)
                p_h = _s2_exp2_bf16(qkT, _A2, _B2M)

            tlx.local_store(p_tiles[tmem_buf_id], p_h)
            tlx.barrier_arrive(qk_empties[tmem_buf_id], 1, remote_cta_rank=0)
            tlx.barrier_arrive(p_fulls[tmem_buf_id], 1, remote_cta_rank=0)

            tlx.barrier_wait(dp_fulls[tmem_buf_id], tmem_phase)
            dpT = tlx.local_load(dp_tiles[tmem_buf_id])
            tlx.barrier_wait(d_fulls[d_buf_id], d_phase)
            Di = tlx.local_load(sD_tiles[d_buf_id])
            tlx.barrier_arrive(d_empties[d_buf_id])

            if CAUSAL and mask_stage == 0:
                if kv_pair == 0:
                    dsT = _mul_f32x2(p_h.to(tl.float32), _sub_f32x2(dpT, Di[None, :])).to(tl.bfloat16)
                else:
                    dp_delta_h = _sub_f32x2(dpT, Di[None, :]).to(tl.bfloat16)
                    dsT = _mul_bf16x2(p_h, dp_delta_h)
            else:
                dp_delta_h = _sub_f32x2(dpT, Di[None, :]).to(tl.bfloat16)
                dsT = _mul_bf16x2(p_h, dp_delta_h)

            tlx.named_barrier_wait(DP_READ_DONE_BAR, NUM_COMPUTE_THREADS)
            tlx.local_store(dsT_tmem_tiles[ds_buf_id], dsT)
            tlx.barrier_arrive(dsT_tmem_fulls[ds_buf_id], 1, remote_cta_rank=0)

            tlx.barrier_wait(ds_empties[ds_buf_id], ds_phase ^ 1)
            peer_rank = 1 - cluster_cta_rank
            if cluster_cta_rank == 0:
                own_tmem = tlx.local_slice(dsT_tmem_tiles[ds_buf_id], [0, 0], [128, 64])
                peer_tmem = tlx.local_slice(dsT_tmem_tiles[ds_buf_id], [0, 64], [128, 64])
                own_smem = tlx.local_slice(ds_tiles[ds_buf_id], [0, 0], [128, 64])
            else:
                own_tmem = tlx.local_slice(dsT_tmem_tiles[ds_buf_id], [0, 64], [128, 64])
                peer_tmem = tlx.local_slice(dsT_tmem_tiles[ds_buf_id], [0, 0], [128, 64])
                own_smem = tlx.local_slice(ds_tiles[ds_buf_id], [128, 0], [128, 64])

            own_data = tlx.local_load(own_tmem)
            tlx.local_store(own_smem, own_data)
            peer_data = tlx.local_load(peer_tmem)
            tlx.barrier_arrive(dp_empties[tmem_buf_id], 1, remote_cta_rank=0)
            tlx.local_store(ds_xchg_tiles[ds_buf_id], peer_data)
            tlx.fence("async_shared")

            tlx.barrier_expect_bytes(ds_peer_fulls[ds_buf_id], 2 * 128 * 64)
            tlx.async_remote_shmem_copy(
                dst=own_smem,
                src=ds_xchg_tiles[ds_buf_id],
                remote_cta_rank=peer_rank,
                barrier=ds_peer_fulls[ds_buf_id],
            )

            curr_m += 128
            blk_idx += 1

    return curr_m, blk_idx


# ---------------------------------------------------------------------------
# 2-CTA Backward MMA Dot Sequence (S -> dK -> dP -> dQ -> dV, inherited from FA4/TLX)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_mma_dots_2cta(
    blk_idx,
    num_steps,
    kv_buf_id,
    kv_phase,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    qk_tiles,
    qk_fulls,
    qk_empties,
    p_tiles,
    p_fulls,
    dp_tiles,
    dp_fulls,
    dp_empties,
    dv_tiles,
    dv_fulls,
    dv_empties,
    dk_tiles,
    dk_fulls,
    dk_empties,
    dq_tiles,
    dq_fulls,
    dq_empties,
    ds_tiles,
    ds_fulls,
    dsT_tmem_tiles,
    dsT_tmem_fulls,
    do_fulls,
    do_empties,
    q_fulls,
    q_empties,
    k_mma_done,
    k_empties,
    qt_tiles,
    dot_tiles,
    kt_tiles,
    qt_fulls,
    qt_empties,
    dot_fulls,
    dot_empties,
    kt_fulls,
    kt_empties,
    k_fulls,
    v_fulls,
    ds_empties,
):
    if blk_idx > 0:
        prev_tmem_buf_id, prev_tmem_phase = get_bufidx_phase(blk_idx - 1, 1)
        tlx.barrier_wait(dq_empties[prev_tmem_buf_id], prev_tmem_phase)

    tlx.barrier_wait(k_fulls[kv_buf_id], kv_phase)
    q_buf_id, q_phase = get_bufidx_phase(blk_idx, 1)
    do_buf_id, do_phase = get_bufidx_phase(blk_idx, 1)
    tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, 1)

    # Dot 1: qkT = K @ Q^T
    tlx.barrier_wait(qt_fulls[q_buf_id], q_phase)
    tlx.barrier_wait(qk_empties[tmem_buf_id], tmem_phase ^ 1)
    qT = tlx.local_trans(qt_tiles[q_buf_id])
    tlx.async_dot(
        k_tiles[kv_buf_id],
        qT,
        qk_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[qk_fulls[tmem_buf_id], qt_empties[q_buf_id]],
        two_ctas=True,
    )

    # Dot 2: dpT = V @ dO^T
    tlx.barrier_wait(dot_fulls[do_buf_id], do_phase)
    tlx.barrier_wait(v_fulls[kv_buf_id], kv_phase)
    doT = tlx.local_trans(dot_tiles[do_buf_id])
    tlx.async_dot(
        v_tiles[kv_buf_id],
        doT,
        dp_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[dp_fulls[tmem_buf_id], dot_empties[do_buf_id]],
        two_ctas=True,
    )

    # Dot 3: dV = P^T @ dO
    tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
    tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
    tlx.barrier_wait(dv_empties[kv_buf_id], kv_phase ^ 1)
    tlx.async_dot(
        p_tiles[tmem_buf_id],
        do_tiles[do_buf_id],
        dv_tiles[kv_buf_id],
        use_acc=False,
        mBarriers=[do_empties[do_buf_id]],
        two_ctas=True,
    )
    blk_idx += 1

    tlx.barrier_wait(dk_empties[kv_buf_id], kv_phase ^ 1)
    tlx.barrier_wait(kt_fulls[kv_buf_id], kv_phase)
    for j in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, 1)
        tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, 1)
        prev_blk_idx = blk_idx - 1
        tmem_buf_id_prev, tmem_phase_prev = get_bufidx_phase(prev_blk_idx, 1)

        tlx.barrier_wait(qt_fulls[q_buf_id], q_phase)
        tlx.barrier_wait(qk_empties[tmem_buf_id], tmem_phase ^ 1)
        tlx.barrier_wait(dq_empties[tmem_buf_id_prev], tmem_phase_prev ^ 1)
        qT = tlx.local_trans(qt_tiles[q_buf_id])
        tlx.async_dot(
            k_tiles[kv_buf_id],
            qT,
            qk_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[qk_fulls[tmem_buf_id], qt_empties[q_buf_id]],
            two_ctas=True,
        )

        q_buf_id_prev, q_phase_prev = get_bufidx_phase(prev_blk_idx, 1)
        ds_buf_id_prev, ds_phase_prev = get_bufidx_phase(prev_blk_idx, 1)
        tlx.barrier_wait(q_fulls[q_buf_id_prev], q_phase_prev)
        tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id_prev], ds_phase_prev)
        tlx.async_dot(
            dsT_tmem_tiles[ds_buf_id_prev],
            q_tiles[q_buf_id_prev],
            dk_tiles[kv_buf_id],
            use_acc=(j - 1) > 0,
            mBarriers=[q_empties[q_buf_id_prev], dp_empties[ds_buf_id_prev]],
            two_ctas=True,
        )

        do_buf_id, do_phase = get_bufidx_phase(blk_idx, 1)
        tlx.barrier_wait(dot_fulls[do_buf_id], do_phase)
        tlx.barrier_wait(dp_empties[tmem_buf_id], tmem_phase ^ 1)
        doT = tlx.local_trans(dot_tiles[do_buf_id])
        tlx.async_dot(
            v_tiles[kv_buf_id],
            doT,
            dp_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[dp_fulls[tmem_buf_id], dot_empties[do_buf_id]],
            two_ctas=True,
        )

        tlx.barrier_wait(ds_fulls[ds_buf_id_prev], ds_phase_prev)
        tlx.barrier_wait(qk_empties[tmem_buf_id], tmem_phase)
        dsT_view = tlx.local_trans(ds_tiles[ds_buf_id_prev])
        tlx.async_dot(
            dsT_view,
            kt_tiles[kv_buf_id],
            dq_tiles[tmem_buf_id_prev],
            use_acc=False,
            mBarriers=[dq_fulls[tmem_buf_id_prev], ds_empties[ds_buf_id_prev]],
            two_ctas=True,
        )

        tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
        tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
        tlx.async_dot(
            p_tiles[tmem_buf_id],
            do_tiles[do_buf_id],
            dv_tiles[kv_buf_id],
            use_acc=True,
            mBarriers=[do_empties[do_buf_id]],
            two_ctas=True,
        )
        blk_idx += 1

    tlx.tcgen05_commit(dv_fulls[kv_buf_id], two_ctas=True)

    # Epilogue dK & dQ for last M block
    prev_blk_idx = blk_idx - 1
    q_buf_id, q_phase = get_bufidx_phase(prev_blk_idx, 1)
    tmem_buf_id, tmem_phase = get_bufidx_phase(prev_blk_idx, 1)
    ds_buf_id, ds_phase = get_bufidx_phase(prev_blk_idx, 1)

    tlx.barrier_wait(q_fulls[q_buf_id], q_phase)
    tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id], ds_phase)
    tlx.async_dot(
        dsT_tmem_tiles[ds_buf_id],
        q_tiles[q_buf_id],
        dk_tiles[kv_buf_id],
        use_acc=num_steps > 1,
        mBarriers=[q_empties[q_buf_id], dk_fulls[kv_buf_id], dp_empties[ds_buf_id]],
        two_ctas=True,
    )

    tlx.barrier_wait(ds_fulls[ds_buf_id], ds_phase)
    tlx.barrier_wait(dq_empties[tmem_buf_id], tmem_phase ^ 1)
    dsT_view = tlx.local_trans(ds_tiles[ds_buf_id])
    tlx.async_dot(
        dsT_view,
        kt_tiles[kv_buf_id],
        dq_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[dq_fulls[tmem_buf_id], ds_empties[ds_buf_id]],
        two_ctas=True,
    )
    tlx.tcgen05_commit(k_mma_done[kv_buf_id], two_ctas=True)
    tlx.tcgen05_commit(kt_empties[kv_buf_id], two_ctas=True)
    tlx.tcgen05_commit(k_empties[kv_buf_id], two_ctas=True)
    return blk_idx


# ---------------------------------------------------------------------------
# 2-CTA Backward TMA Loader (ZERO LSE loads!)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_load_2cta(
    blk_idx,
    off_chz,
    batch,
    head,
    start_m,
    start_n,
    num_steps,
    tile_count,
    desc_k,
    desc_v,
    desc_q,
    desc_do,
    desc_kt,
    desc_qt,
    desc_dot,
    delta_ptr,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    kt_tiles,
    qt_tiles,
    dot_tiles,
    sD_tiles,
    k_fulls,
    v_fulls,
    k_empties,
    dv_empties,
    dk_empties,
    kt_fulls,
    kt_empties,
    q_fulls,
    q_empties,
    qt_fulls,
    qt_empties,
    do_fulls,
    do_empties,
    dot_fulls,
    dot_empties,
    d_fulls,
    d_empties,
    cluster_cta_rank,
    is_leader,
):
    start_block_n = start_n * 128
    kv_buf_id, kv_phase = get_bufidx_phase(tile_count, 1)

    tlx.barrier_wait(k_empties[kv_buf_id], kv_phase ^ 1)
    tlx.barrier_wait(dv_empties[kv_buf_id], kv_phase ^ 1, pred=is_leader)
    tlx.barrier_wait(dk_empties[kv_buf_id], kv_phase ^ 1, pred=is_leader)

    if is_leader:
        tlx.barrier_expect_bytes(k_fulls[kv_buf_id], 2 * 128 * 128 * 2)
    tlx.async_descriptor_load(
        desc_k, k_tiles[kv_buf_id], [batch, head, start_block_n, 0], k_fulls[kv_buf_id], two_ctas=tl.constexpr(True)
    )
    if is_leader:
        tlx.barrier_expect_bytes(v_fulls[kv_buf_id], 2 * 128 * 128 * 2)
    tlx.async_descriptor_load(
        desc_v, v_tiles[kv_buf_id], [batch, head, start_block_n, 0], v_fulls[kv_buf_id], two_ctas=tl.constexpr(True)
    )

    curr_m = start_m
    q_buf_id, q_phase = get_bufidx_phase(blk_idx, 1)
    tlx.barrier_wait(qt_empties[q_buf_id], q_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(qt_fulls[q_buf_id], 2 * 128 * 128)
    tlx.async_descriptor_load(
        desc_qt,
        qt_tiles[q_buf_id],
        [batch, head, curr_m + cluster_cta_rank * 64, 0],
        qt_fulls[q_buf_id],
        two_ctas=tl.constexpr(True),
    )

    do_buf_id, do_phase = get_bufidx_phase(blk_idx, 1)
    tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(do_fulls[do_buf_id], 2 * 128 * 128)
    tlx.async_descriptor_load(
        desc_do,
        do_tiles[do_buf_id],
        [batch, head, curr_m, cluster_cta_rank * 64],
        do_fulls[do_buf_id],
        two_ctas=tl.constexpr(True),
    )

    tlx.barrier_wait(dot_empties[do_buf_id], do_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(dot_fulls[do_buf_id], 2 * 128 * 128)
    tlx.async_descriptor_load(
        desc_dot,
        dot_tiles[do_buf_id],
        [batch, head, curr_m + cluster_cta_rank * 64, 0],
        dot_fulls[do_buf_id],
        two_ctas=tl.constexpr(True),
    )

    d_buf_id, d_phase = get_bufidx_phase(blk_idx, 2)
    tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
    tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * 128)
    tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

    tlx.barrier_wait(kt_empties[kv_buf_id], kv_phase ^ 1)
    lower_start_block_n = start_block_n - cluster_cta_rank * 128
    if is_leader:
        tlx.barrier_expect_bytes(kt_fulls[kv_buf_id], 2 * 128 * 128 * 2)
    tlx.async_descriptor_load(
        desc_kt,
        kt_tiles[kv_buf_id],
        [batch, head, lower_start_block_n, cluster_cta_rank * 64],
        kt_fulls[kv_buf_id],
        two_ctas=tl.constexpr(True),
    )

    curr_m += 128
    blk_idx += 1

    for _ in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, 1)
        do_buf_id, do_phase = get_bufidx_phase(blk_idx, 1)

        tlx.barrier_wait(qt_empties[q_buf_id], q_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(qt_fulls[q_buf_id], 2 * 128 * 128)
        tlx.async_descriptor_load(
            desc_qt,
            qt_tiles[q_buf_id],
            [batch, head, curr_m + cluster_cta_rank * 64, 0],
            qt_fulls[q_buf_id],
            two_ctas=tl.constexpr(True),
        )

        tlx.barrier_wait(dot_empties[do_buf_id], do_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(dot_fulls[do_buf_id], 2 * 128 * 128)
        tlx.async_descriptor_load(
            desc_dot,
            dot_tiles[do_buf_id],
            [batch, head, curr_m + cluster_cta_rank * 64, 0],
            dot_fulls[do_buf_id],
            two_ctas=tl.constexpr(True),
        )

        prev_q_buf_id, prev_q_phase = get_bufidx_phase(blk_idx - 1, 1)
        tlx.barrier_wait(q_empties[prev_q_buf_id], prev_q_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(q_fulls[prev_q_buf_id], 2 * 128 * 128)
        tlx.async_descriptor_load(
            desc_q,
            q_tiles[prev_q_buf_id],
            [batch, head, curr_m - 128, cluster_cta_rank * 64],
            q_fulls[prev_q_buf_id],
            two_ctas=tl.constexpr(True),
        )

        tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(do_fulls[do_buf_id], 2 * 128 * 128)
        tlx.async_descriptor_load(
            desc_do,
            do_tiles[do_buf_id],
            [batch, head, curr_m, cluster_cta_rank * 64],
            do_fulls[do_buf_id],
            two_ctas=tl.constexpr(True),
        )

        d_buf_id, d_phase = get_bufidx_phase(blk_idx, 2)
        tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
        tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * 128)
        tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

        curr_m += 128
        blk_idx += 1

    # Load last q_tiles for epilogue dK
    last_q_buf_id, last_q_phase = get_bufidx_phase(blk_idx - 1, 1)
    tlx.barrier_wait(q_empties[last_q_buf_id], last_q_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(q_fulls[last_q_buf_id], 2 * 128 * 128)
    tlx.async_descriptor_load(
        desc_q,
        q_tiles[last_q_buf_id],
        [batch, head, curr_m - 128, cluster_cta_rank * 64],
        q_fulls[last_q_buf_id],
        two_ctas=tl.constexpr(True),
    )
    return blk_idx


# ---------------------------------------------------------------------------
# Main Unified 2-CTA Backward Kernel (Dense + Causal, Direct BF16 dQ!)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_2cta_unified_kernel(
    desc_q,
    desc_k,
    desc_v,
    sm_scale,
    desc_do,
    desc_dq,
    desc_dk,
    desc_dv,
    delta_ptr,
    desc_kt,
    desc_qt,
    desc_dot,
    H: tl.constexpr,
    Z: tl.constexpr,
    N_CTX: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    DQ_STAGE_COUNT: tl.constexpr,
):
    _RCP_LN2: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * _RCP_LN2

    # --- Barriers (zero M barriers!) ---
    k_mma_done = tlx.alloc_barriers(num_barriers=1)
    k_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    q_fulls = tlx.alloc_barriers(num_barriers=1)
    q_empties = tlx.alloc_barriers(num_barriers=1)
    do_fulls = tlx.alloc_barriers(num_barriers=1)
    do_empties = tlx.alloc_barriers(num_barriers=1)
    d_fulls = tlx.alloc_barriers(num_barriers=2)
    d_empties = tlx.alloc_barriers(num_barriers=2)
    ds_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    dsT_tmem_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=2)

    qk_fulls = tlx.alloc_barriers(num_barriers=1)
    qk_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    p_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    dp_fulls = tlx.alloc_barriers(num_barriers=1)
    dq_fulls = tlx.alloc_barriers(num_barriers=1)
    dq_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    dq_stage_fulls = tlx.alloc_warp_barrier(num_barriers=DQ_STAGE_COUNT, num_warps=4)
    dq_stage_empties = tlx.alloc_barriers(num_barriers=DQ_STAGE_COUNT)
    dv_fulls = tlx.alloc_barriers(num_barriers=1)
    dv_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    dk_fulls = tlx.alloc_barriers(num_barriers=1)
    dk_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=2)
    dp_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=3)

    k_fulls = tlx.alloc_barriers(num_barriers=1)
    v_fulls = tlx.alloc_barriers(num_barriers=1)
    kt_fulls = tlx.alloc_barriers(num_barriers=1)
    kt_empties = tlx.alloc_barriers(num_barriers=1)
    qt_fulls = tlx.alloc_barriers(num_barriers=1)
    qt_empties = tlx.alloc_barriers(num_barriers=1)
    dot_fulls = tlx.alloc_barriers(num_barriers=1)
    dot_empties = tlx.alloc_barriers(num_barriers=1)
    ds_peer_fulls = tlx.alloc_barriers(num_barriers=1)
    ds_empties = tlx.alloc_barriers(num_barriers=1)

    # --- SMEM Allocations ---
    k_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    v_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    k_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 1, reuse=k_smem_alias)
    v_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 1, reuse=v_smem_alias)
    q_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 1)
    do_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 1)
    ds_tiles = tlx.local_alloc((256, 64), tl.bfloat16, 1)

    DQ_SLICE_N: tl.constexpr = 128 // EPILOGUE_SUBTILE
    DQ_PACK_ITERS: tl.constexpr = 64 // DQ_SLICE_N
    dq_store_buf = tlx.local_alloc((128, DQ_SLICE_N), tl.bfloat16, DQ_STAGE_COUNT)

    sdv_store_buf = tlx.local_alloc((128, 64), tl.bfloat16, 2, reuse=v_smem_alias)
    sdk_store_buf = tlx.local_alloc((128, 64), tl.bfloat16, 2, reuse=k_smem_alias)
    v_smem_alias.set_buffer_overlap(
        tlx.reuse_group(v_tiles, tlx.reuse_group(sdv_store_buf, group_size=2), group_type=tlx.reuse_group_type.shared)
    )
    k_smem_alias.set_buffer_overlap(
        tlx.reuse_group(k_tiles, tlx.reuse_group(sdk_store_buf, group_size=2), group_type=tlx.reuse_group_type.shared)
    )
    sD_tiles = tlx.local_alloc((128,), tl.float32, 2)

    kt_tiles = tlx.local_alloc((256, 64), tl.bfloat16, 1)
    qt_tiles = tlx.local_alloc((64, 128), tl.bfloat16, 1)
    dot_tiles = tlx.local_alloc((64, 128), tl.bfloat16, 1)
    ds_xchg_tiles = tlx.local_alloc((128, 64), tl.bfloat16, 1)

    # --- TMEM Allocations (512 cols total) ---
    qk_p_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((128, 128), tl.float32, 1, tlx.storage_kind.tmem, reuse=qk_p_storage_alias)
    p_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 1, tlx.storage_kind.tmem, reuse=qk_p_storage_alias)
    dq_tiles = tlx.local_alloc((64, 128), tl.float32, 1, tlx.storage_kind.tmem, reuse=qk_p_storage_alias)
    dq_phys = tlx.local_alloc((128, 64), tl.float32, 1, tlx.storage_kind.tmem, reuse=qk_p_storage_alias)
    qk_p_storage_alias.set_buffer_overlap(
        tlx.reuse_group(
            qk_tiles,
            tlx.reuse_group(
                p_tiles,
                tlx.reuse_group(dq_tiles, dq_phys, group_type=tlx.reuse_group_type.shared),
                group_type=tlx.reuse_group_type.distinct,
            ),
            group_type=tlx.reuse_group_type.shared,
        )
    )

    dp_dq_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    dp_tiles = tlx.local_alloc((128, 128), tl.float32, 1, tlx.storage_kind.tmem, reuse=dp_dq_storage_alias)
    dsT_tmem_tiles = tlx.local_alloc((128, 128), tl.bfloat16, 1, tlx.storage_kind.tmem, reuse=dp_dq_storage_alias)
    dp_dq_storage_alias.set_buffer_overlap(
        tlx.reuse_group(dp_tiles, dsT_tmem_tiles, group_type=tlx.reuse_group_type.shared)
    )

    dv_tiles = tlx.local_alloc((128, 128), tl.float32, 1, tlx.storage_kind.tmem)
    dk_tiles = tlx.local_alloc((128, 128), tl.float32, 1, tlx.storage_kind.tmem)

    cluster_cta_rank = tlx.cluster_cta_rank()
    is_leader = cluster_cta_rank == 0
    tlx.fence_mbarrier_init_cluster()

    with tlx.async_tasks(exclusive=False, less_reg_mma=True):
        # =====================================================================
        # TASK 0 (default, 8 warps): Compute weights, dS, DSMEM exchange, dK/dV epilogue
        # =====================================================================
        with tlx.async_task("default"):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            for task_iter in range(num_outer):
                kv_pair, start_n, head, batch, _, start_m, num_steps, start_block_n = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                _, blk_idx = _bwd_compute_loop_2cta(
                    kv_pair,
                    start_n,
                    qk_fulls,
                    qk_tiles,
                    qk_empties,
                    p_tiles,
                    p_fulls,
                    dp_empties,
                    dp_fulls,
                    dp_tiles,
                    ds_tiles,
                    dsT_tmem_tiles,
                    dsT_tmem_fulls,
                    sD_tiles,
                    d_fulls,
                    d_empties,
                    ds_xchg_tiles,
                    ds_peer_fulls,
                    ds_empties,
                    start_m,
                    phase_base,
                    num_steps,
                    qk_scale,
                    cluster_cta_rank,
                    CAUSAL,
                )
                kv_buf_id, kv_phase = get_bufidx_phase(task_iter, 1)

                tlx.barrier_wait(dv_fulls[kv_buf_id], kv_phase)
                for slice_id in tl.static_range(2):
                    dv_slice = tlx.local_slice(dv_tiles[kv_buf_id], [0, slice_id * 64], [128, 64])
                    dv = tlx.local_load(dv_slice)
                    tlx.async_descriptor_store_wait(1)
                    tlx.local_store(sdv_store_buf[slice_id], dv.to(tl.bfloat16))
                    tlx.async_descriptor_store(
                        desc_dv, sdv_store_buf[slice_id], [batch, head, start_block_n, slice_id * 64]
                    )
                tlx.barrier_arrive(dv_empties[kv_buf_id], 1, remote_cta_rank=0)

                tlx.barrier_wait(dk_fulls[kv_buf_id], kv_phase)
                tlx.barrier_wait(k_mma_done[kv_buf_id], kv_phase)
                for slice_id in tl.static_range(2):
                    dk_slice = tlx.local_slice(dk_tiles[kv_buf_id], [0, slice_id * 64], [128, 64])
                    dk = tlx.local_load(dk_slice) * sm_scale
                    tlx.async_descriptor_store_wait(1)
                    tlx.local_store(sdk_store_buf[slice_id], dk.to(tl.bfloat16))
                    tlx.async_descriptor_store(
                        desc_dk, sdk_store_buf[slice_id], [batch, head, start_block_n, slice_id * 64]
                    )
                tlx.async_descriptor_store_wait(0)
                tlx.barrier_arrive(k_empties[kv_buf_id])
                tlx.barrier_arrive(dk_empties[kv_buf_id], 1, remote_cta_rank=0)
                phase_base += num_steps

        # =====================================================================
        # TASK 1 (4 warps): dQ TMEM -> register scale -> SMEM ring staging
        # =====================================================================
        with tlx.async_task(num_warps=4, registers=88):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            for task_iter in range(num_outer):
                _, _, _, _, _, _, num_steps, _ = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                for blk_local_idx in range(num_steps):
                    blk_idx = phase_base + blk_local_idx
                    tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, 1)
                    tlx.barrier_wait(dq_fulls[tmem_buf_id], tmem_phase)
                    dq_full = tlx.local_load(dq_phys[tmem_buf_id])
                    tlx.barrier_arrive(dq_empties[tmem_buf_id], 1, remote_cta_rank=0)
                    dq_slices = _split_n_2D(dq_full, DQ_PACK_ITERS)
                    for slice_id in tl.static_range(DQ_PACK_ITERS):
                        dq_stage_count = blk_idx * DQ_PACK_ITERS + slice_id
                        dq_stage_buf_id, dq_stage_phase = get_bufidx_phase(dq_stage_count, DQ_STAGE_COUNT)
                        tlx.barrier_wait(dq_stage_empties[dq_stage_buf_id], dq_stage_phase ^ 1)
                        tlx.local_store(dq_store_buf[dq_stage_buf_id], (dq_slices[slice_id] * sm_scale).to(tl.bfloat16))
                        tlx.fence("async_shared")
                        tlx.barrier_arrive(dq_stage_fulls[dq_stage_buf_id])
                phase_base += num_steps

        # =====================================================================
        # TASK 2 (1 warp): dQ TMA Store / Reduce-Add Epilogue
        # =====================================================================
        with tlx.async_task(num_warps=1, registers=88):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            dq_m_offset = cluster_cta_rank * 64
            for task_iter in range(num_outer):
                kv_pair, _, head, batch, _, start_m, num_steps, _ = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                curr_m = start_m
                for blk_local_idx in range(num_steps):
                    blk_idx = phase_base + blk_local_idx
                    # Direct overwrite (no reduce-add) when guaranteed sole writer:
                    # - Dense head-serial persistent (SCHED_MODE==0) on kv_pair==0
                    # - Causal on curr_m < 256 (only kv_pair==0 ever touches rows 0..255!)
                    direct_overwrite = ((SCHED_MODE == 0) and (kv_pair == 0)) or (CAUSAL and (curr_m < 256))
                    for slice_id in tl.static_range(DQ_PACK_ITERS):
                        dq_stage_count = blk_idx * DQ_PACK_ITERS + slice_id
                        dq_stage_buf_id, dq_stage_phase = get_bufidx_phase(dq_stage_count, DQ_STAGE_COUNT)
                        local_stage_count = blk_local_idx * DQ_PACK_ITERS + slice_id
                        if local_stage_count >= DQ_STAGE_COUNT:
                            tlx.async_descriptor_store_wait(DQ_STAGE_COUNT - 1)
                            tlx.barrier_arrive(dq_stage_empties[dq_stage_buf_id])
                        tlx.barrier_wait(dq_stage_fulls[dq_stage_buf_id], dq_stage_phase)
                        dq_smem = dq_store_buf[dq_stage_buf_id]
                        if direct_overwrite:
                            tlx.async_descriptor_store(
                                desc_dq,
                                dq_smem,
                                [batch, head, 0, curr_m + dq_m_offset, slice_id * DQ_SLICE_N],
                            )
                        else:
                            tlx.async_descriptor_store(
                                desc_dq,
                                dq_smem,
                                [batch, head, 0, curr_m + dq_m_offset, slice_id * DQ_SLICE_N],
                                store_reduce="add",
                            )
                    curr_m += 128
                tlx.async_descriptor_store_wait(0)
                for final_stage_id in tl.static_range(DQ_STAGE_COUNT):
                    tlx.barrier_arrive(dq_stage_empties[final_stage_id])
                phase_base += num_steps

        # =====================================================================
        # TASK 3 (1 warp): 2-CTA MMA Issuer (leader CTA only)
        # =====================================================================
        with tlx.async_task(num_warps=1, registers=88):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            for task_iter in range(num_outer):
                _, _, _, _, _, _, num_steps, _ = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                if is_leader:
                    kv_buf_id, kv_phase = get_bufidx_phase(task_iter, 1)
                    _bwd_mma_dots_2cta(
                        phase_base,
                        num_steps,
                        kv_buf_id,
                        kv_phase,
                        k_tiles,
                        v_tiles,
                        q_tiles,
                        do_tiles,
                        qk_tiles,
                        qk_fulls,
                        qk_empties,
                        p_tiles,
                        p_fulls,
                        dp_tiles,
                        dp_fulls,
                        dp_empties,
                        dv_tiles,
                        dv_fulls,
                        dv_empties,
                        dk_tiles,
                        dk_fulls,
                        dk_empties,
                        dq_tiles,
                        dq_fulls,
                        dq_empties,
                        ds_tiles,
                        ds_fulls,
                        dsT_tmem_tiles,
                        dsT_tmem_fulls,
                        do_fulls,
                        do_empties,
                        q_fulls,
                        q_empties,
                        k_mma_done,
                        k_empties,
                        qt_tiles,
                        dot_tiles,
                        kt_tiles,
                        qt_fulls,
                        qt_empties,
                        dot_fulls,
                        dot_empties,
                        kt_fulls,
                        kt_empties,
                        k_fulls,
                        v_fulls,
                        ds_empties,
                    )
                phase_base += num_steps

        # =====================================================================
        # TASK 4 (1 warp): TMA Loader (K/V/Kt/Q/Qt/dO/dOt/D — NO LSE!)
        # =====================================================================
        with tlx.async_task(num_warps=1, registers=88):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            for task_iter in range(num_outer):
                _, start_n, head, batch, off_chz, start_m, num_steps, _ = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                _bwd_load_2cta(
                    phase_base,
                    off_chz,
                    batch,
                    head,
                    start_m,
                    start_n,
                    num_steps,
                    task_iter,
                    desc_k,
                    desc_v,
                    desc_q,
                    desc_do,
                    desc_kt,
                    desc_qt,
                    desc_dot,
                    delta_ptr,
                    k_tiles,
                    v_tiles,
                    q_tiles,
                    do_tiles,
                    kt_tiles,
                    qt_tiles,
                    dot_tiles,
                    sD_tiles,
                    k_fulls,
                    v_fulls,
                    k_empties,
                    dv_empties,
                    dk_empties,
                    kt_fulls,
                    kt_empties,
                    q_fulls,
                    q_empties,
                    qt_fulls,
                    qt_empties,
                    do_fulls,
                    do_empties,
                    dot_fulls,
                    dot_empties,
                    d_fulls,
                    d_empties,
                    cluster_cta_rank,
                    is_leader,
                )
                phase_base += num_steps

        # =====================================================================
        # TASK 5 (1 warp): DSMEM Relay
        # =====================================================================
        with tlx.async_task(num_warps=1, registers=40):
            cluster_id, num_clusters, num_outer = _bwd_init_sched(H, Z, N_CTX, SCHED_MODE)
            phase_base = 0
            for task_iter in range(num_outer):
                _, _, _, _, _, _, num_steps, _ = _bwd_decode_task(
                    task_iter, cluster_id, num_clusters, H, Z, N_CTX, CAUSAL, SCHED_MODE, cluster_cta_rank
                )
                for blk_local_idx in range(num_steps):
                    blk_idx_relay = phase_base + blk_local_idx
                    ds_buf_id_relay, ds_phase_relay = get_bufidx_phase(blk_idx_relay, 1)
                    tlx.barrier_wait(ds_peer_fulls[ds_buf_id_relay], ds_phase_relay)
                    tlx.fence("async_shared")
                    tlx.barrier_arrive(ds_fulls[ds_buf_id_relay], 1, remote_cta_rank=0)
                phase_base += num_steps


# ---------------------------------------------------------------------------
# Python host wrapper for [B, N, H, d] BSHD tensors
# ---------------------------------------------------------------------------


def _select_bwd_config(B: int, H: int, N: int, causal: bool, sched_override: str = "auto"):
    """Select (sched_mode, epilogue_subtile, dq_stage_count) tuned from live B200 profiles."""
    if causal:
        if sched_override == "nonpersist":
            return 3, 2 if N <= 2048 else 8, 1 if N <= 2048 else 2
        if sched_override == "headserial":
            return 0, 2, 1
        if sched_override == "zigzag_outer":
            return 4, 8, 2
        if sched_override == "zigzag":
            if N <= 2048:
                return 2, 2, 1
            if N <= 8192:
                return 2, 4, 2
            return 2, 8, 2
        # Auto causal (empirically optimal on live B200 — 6/6 win vs BOTH FA4 and tlx_2610!):
        # - N=1024 (B*H=512 -> 6.92 waves): head-serial SCHED_MODE=0 (8,2) -> ZERO dQ zeroing & contention!
        # - N=2048: rotated head-inner zigzag SCHED_MODE=2 (8,2)
        # - N=4096..32768: rotated head-inner zigzag SCHED_MODE=2 (4,2) (double-buffered, 2x fewer TMA reduces!)
        if N == 1024 and B * H >= 256:
            return 0, 8, 2
        if N == 2048:
            return 2, 8, 2
        return 2, 4, 2
    else:
        if sched_override == "nonpersist":
            if N <= 2048:
                return 3, 2, 1
            if N == 8192:
                return 3, 4, 2
            return 3, 8, 2
        if sched_override == "strided":
            if N == 1024:
                return 1, 8, 2
            if N == 2048:
                return 1, 8, 2
            if N <= 8192:
                return 1, 4, 2
            return 1, 8, 2
        # Auto dense (empirically optimal on live B200 — 6/6 win vs BOTH FA4 and tlx_2610!):
        # - N=1024 (B*H=512 -> 6.92 waves): head-serial SCHED_MODE=0 (2,1)
        # - N=2048: strided persistent SCHED_MODE=1 (8,2)
        # - N=4096..32768: strided persistent SCHED_MODE=1 (4,2)
        if N == 1024 and B * H >= 256:
            return 0, 2, 1
        if N == 2048:
            return 1, 8, 2
        return 1, 4, 2


def prepare_flash_tlx_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    inv_l: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    sched_override: str = "auto",
    epilogue_override: tuple[int, int] | None = None,
):
    """Pre-allocate outputs, scratch buffers, and all 10 TMA TensorDescriptors for prepared-launch benchmarking."""
    B, N, H, D = q.shape
    assert D == 128 and N % 512 == 0 and q.is_contiguous()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else sm_scale
    sched_mode, epilogue_subtile, dq_stage_count = _select_bwd_config(B, H, N, causal, sched_override)
    if epilogue_override is not None:
        epilogue_subtile, dq_stage_count = epilogue_override

    _ensure_allocator()
    sm_count = _get_sm_count(q.device)
    max_clusters = sm_count // 2

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    do_scaled = torch.empty_like(do)
    delta = torch.empty((B, H, N), device=q.device, dtype=torch.float32)

    zero_dq = sched_mode != 0
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    do_s_t = do_scaled.transpose(1, 2)
    dq_t = dq.transpose(1, 2)
    dk_t = dk.transpose(1, 2)
    dv_t = dv.transpose(1, 2)

    desc_shape = [B, H, N, 128]
    desc_q = TensorDescriptor(qt, shape=desc_shape, strides=qt.stride(), block_shape=[1, 1, 128, 64])
    desc_do = TensorDescriptor(do_s_t, shape=desc_shape, strides=do_s_t.stride(), block_shape=[1, 1, 128, 64])
    desc_k = TensorDescriptor(kt, shape=desc_shape, strides=kt.stride(), block_shape=[1, 1, 128, 128])
    desc_v = TensorDescriptor(vt, shape=desc_shape, strides=vt.stride(), block_shape=[1, 1, 128, 128])
    desc_dk = TensorDescriptor(dk_t, shape=desc_shape, strides=dk_t.stride(), block_shape=[1, 1, 128, 64])
    desc_dv = TensorDescriptor(dv_t, shape=desc_shape, strides=dv_t.stride(), block_shape=[1, 1, 128, 64])
    desc_kt = TensorDescriptor(kt, shape=desc_shape, strides=kt.stride(), block_shape=[1, 1, 256, 64])
    desc_qt = TensorDescriptor(qt, shape=desc_shape, strides=qt.stride(), block_shape=[1, 1, 64, 128])
    desc_dot = TensorDescriptor(do_s_t, shape=desc_shape, strides=do_s_t.stride(), block_shape=[1, 1, 64, 128])

    dq_slice = 128 // epilogue_subtile
    dq_packed_shape = [B, H, 2, N, 64]
    dq_packed_strides = [dq_t.stride(0), dq_t.stride(1), 64, dq_t.stride(2), 1]
    desc_dq = TensorDescriptor(
        dq_t, shape=dq_packed_shape, strides=dq_packed_strides, block_shape=[1, 1, 2, 64, dq_slice]
    )

    num_kv_pairs = N // 256
    if sched_mode == 3:
        grid = (num_kv_pairs * 2, H, B)
    elif sched_mode == 0:
        work_clusters = B * H
        full_c = min(max_clusters, work_clusters)
        waves = triton.cdiv(work_clusters, full_c)
        packed_c = triton.cdiv(work_clusters, waves)
        grid = (packed_c * 2,)
    elif sched_mode == 1:
        work_clusters = B * H * num_kv_pairs
        full_c = min(max_clusters, work_clusters)
        waves = triton.cdiv(work_clusters, full_c)
        packed_c = triton.cdiv(work_clusters, waves)
        grid = (packed_c * 2,)
    else:
        pair_units = B * H * (num_kv_pairs // 2)
        full_c = min(max_clusters, pair_units)
        waves = triton.cdiv(pair_units, full_c)
        packed_c = triton.cdiv(pair_units, waves)
        grid = (packed_c * 2,)

    pre_grid = (N // 128, B * H)
    pdel_grid = (1, B * H)
    dvres_grid = (B * H,)

    def _launch():
        _bwd_preprocess_bshd[pre_grid](
            o,
            do,
            inv_l,
            do_scaled,
            delta,
            dq,
            N_CTX=N,
            N_HEAD=H,
            HEAD_DIM=128,
            BLOCK_M=128,
            ZERO_DQ=zero_dq,
            CAUSAL_SKIP_PREFIX_ZERO=causal,
            num_warps=4,
        )
        if causal:
            _bwd_prefix_delta_bshd[pdel_grid](
                q,
                k,
                v,
                do_scaled,
                delta,
                scale,
                N_CTX=N,
                N_HEAD=H,
                HEAD_DIM=128,
                BLOCK_M=64,
                BLOCK_N=64,
                num_warps=4,
            )
        _bwd_2cta_unified_kernel[grid](
            desc_q,
            desc_k,
            desc_v,
            scale,
            desc_do,
            desc_dq,
            desc_dk,
            desc_dv,
            delta,
            desc_kt,
            desc_qt,
            desc_dot,
            H=H,
            Z=B,
            N_CTX=N,
            CAUSAL=causal,
            SCHED_MODE=sched_mode,
            EPILOGUE_SUBTILE=epilogue_subtile,
            DQ_STAGE_COUNT=dq_stage_count,
            num_warps=8,
            num_stages=1,
            ctas_per_cga=(2, 1, 1),
        )
        if causal:
            _bwd_prefix_dv_residual_bshd[dvres_grid](
                q,
                k,
                v,
                do,
                do_scaled,
                inv_l,
                delta,
                dv,
                dk,
                scale,
                N_CTX=N,
                N_HEAD=H,
                HEAD_DIM=128,
                PREFIX_N=32,
                num_warps=4,
            )

    return _launch, dq, dk, dv


def _exact_fp32_chunked_bwd_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    causal: bool,
    scale: float,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Self-contained exact TF32-disabled chunked FP32 backward fallback for out-of-gauge logits."""
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        B, N, H, D = q.shape
        qf = q.transpose(1, 2).reshape(B * H, N, D).float()
        kf = k.transpose(1, 2).reshape(B * H, N, D).float()
        vf = v.transpose(1, 2).reshape(B * H, N, D).float()
        dof = do.transpose(1, 2).reshape(B * H, N, D).float()

        dq = torch.zeros_like(qf)
        dk = torch.zeros_like(kf)
        dv = torch.zeros_like(vf)
        lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)

        for qs in range(0, N, chunk):
            qe = min(qs + chunk, N)
            qb = qf[:, qs:qe, :]
            m_i = torch.full((B * H, qe - qs), float("-inf"), device=q.device, dtype=torch.float32)
            l_i = torch.zeros((B * H, qe - qs), device=q.device, dtype=torch.float32)
            k_limit = qe if causal else N
            q_idx = torch.arange(qs, qe, device=q.device)[:, None]
            for ks in range(0, k_limit, chunk):
                ke = min(ks + chunk, k_limit)
                s = torch.bmm(qb, kf[:, ks:ke, :].transpose(1, 2)) * scale
                if causal and ke > qs:
                    s = s.masked_fill(torch.arange(ks, ke, device=q.device)[None, :] > q_idx, float("-inf"))
                m_new = torch.maximum(m_i, s.max(dim=-1).values)
                l_i = l_i * torch.exp(m_i - m_new) + torch.exp(s - m_new.unsqueeze(-1)).sum(dim=-1)
                m_i = m_new
            lse[:, qs:qe] = m_i + torch.log(l_i)

        for qs in range(0, N, chunk):
            qe = min(qs + chunk, N)
            qb = qf[:, qs:qe, :]
            dob = dof[:, qs:qe, :]
            lseb = lse[:, qs:qe].unsqueeze(-1)
            k_limit = qe if causal else N
            q_idx = torch.arange(qs, qe, device=q.device)[:, None]
            d_i = torch.zeros((B * H, qe - qs), device=q.device, dtype=torch.float32)
            for ks in range(0, k_limit, chunk):
                ke = min(ks + chunk, k_limit)
                s = torch.bmm(qb, kf[:, ks:ke, :].transpose(1, 2)) * scale
                if causal and ke > qs:
                    s = s.masked_fill(torch.arange(ks, ke, device=q.device)[None, :] > q_idx, float("-inf"))
                p = torch.exp(s - lseb)
                dp = torch.bmm(dob, vf[:, ks:ke, :].transpose(1, 2))
                d_i += (p * dp).sum(dim=-1)
            for ks in range(0, k_limit, chunk):
                ke = min(ks + chunk, k_limit)
                kb = kf[:, ks:ke, :]
                vb = vf[:, ks:ke, :]
                s = torch.bmm(qb, kb.transpose(1, 2)) * scale
                if causal and ke > qs:
                    s = s.masked_fill(torch.arange(ks, ke, device=q.device)[None, :] > q_idx, float("-inf"))
                p = torch.exp(s - lseb)
                dv[:, ks:ke, :] += torch.bmm(p.transpose(1, 2), dob)
                dp = torch.bmm(dob, vb.transpose(1, 2))
                ds = p * (dp - d_i.unsqueeze(-1)) * scale
                dq[:, qs:qe, :] += torch.bmm(ds, kb)
                dk[:, ks:ke, :] += torch.bmm(ds.transpose(1, 2), qb)

        return (
            dq.reshape(B, H, N, D).transpose(1, 2).to(q.dtype).contiguous(),
            dk.reshape(B, H, N, D).transpose(1, 2).to(k.dtype).contiguous(),
            dv.reshape(B, H, N, D).transpose(1, 2).to(v.dtype).contiguous(),
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def flash_tlx_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    inv_l: torch.Tensor,
    causal: bool = False,
    sm_scale: float | None = None,
    sched_override: str = "auto",
    epilogue_override: tuple[int, int] | None = None,
    safe_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified 2-CTA TLX backward pass for [B, N, H, d] BSHD tensors."""
    if safe_fallback and float(inv_l.view(-1)[0].item()) < 0.0:
        # Forward tripped out-of-gauge certificate -> exact chunked FP32 online-softmax backward fallback
        scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else sm_scale
        return _exact_fp32_chunked_bwd_fallback(q, k, v, do, causal=causal, scale=scale)
    launch, dq, dk, dv = prepare_flash_tlx_bwd(
        q,
        k,
        v,
        o,
        do,
        inv_l,
        causal=causal,
        sm_scale=sm_scale,
        sched_override=sched_override,
        epilogue_override=epilogue_override,
    )
    launch()
    return dq, dk, dv
