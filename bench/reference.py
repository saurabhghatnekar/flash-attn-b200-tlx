"""Independent FP32 (TF32-disabled) chunked attention reference & numerical qualification.

Matches Section 5.3 of arXiv:2610.02229:
- Computes chunked QK, softmax, PV, and analytical backward in FP32 with TF32 disabled.
- Forms D from P * dP, accumulates error metrics in FP64.
- Qualification threshold: |a - b| <= 0.01 + 0.01 * |b| (allclose atol=1e-2, rtol=1e-2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ErrorStats:
    max_abs: float
    rel_l2: float
    passed: bool
    num_fail: int


def make_inputs(
    batch: int,
    seqlen: int,
    heads: int = 16,
    headdim: int = 128,
    seed: int = 0,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    heads_kv: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate seeded Gaussian [B, N, H_q/H_kv, d] fixtures matching Section 6.1 (MHA & GQA)."""
    h_kv = heads if heads_kv is None else heads_kv
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randn((batch, seqlen, heads, headdim), generator=g, device=device, dtype=dtype)
    k = torch.randn((batch, seqlen, h_kv, headdim), generator=g, device=device, dtype=dtype)
    v = torch.randn((batch, seqlen, h_kv, headdim), generator=g, device=device, dtype=dtype)
    do = torch.randn((batch, seqlen, heads, headdim), generator=g, device=device, dtype=dtype)
    return q, k, v, do


@torch.no_grad()
def chunked_fp32_attention_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    causal: bool,
    softmax_scale: float | None = None,
    q_chunk: int = 512,
    k_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-efficient independent FP32 (TF32 off) reference supporting MHA, GQA, and N up to 32,768.

    Inputs/outputs are [B, N, H_q/H_kv, d]. Computes in pure FP32 (no TF32).
    """
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        B, N, H, D = q.shape
        H_kv = k.shape[2]
        assert H % H_kv == 0
        gqa = H // H_kv
        scale = (1.0 / math.sqrt(D)) if softmax_scale is None else softmax_scale

        # Transpose to [B*H, N, D] in FP32 for clean chunked GEMMs
        qf = q.transpose(1, 2).reshape(B * H, N, D).float()
        if gqa == 1:
            kf = k.transpose(1, 2).reshape(B * H, N, D).float()
            vf = v.transpose(1, 2).reshape(B * H, N, D).float()
        else:
            kf = k.transpose(1, 2).repeat_interleave(gqa, dim=1).reshape(B * H, N, D).float()
            vf = v.transpose(1, 2).repeat_interleave(gqa, dim=1).reshape(B * H, N, D).float()
        dof = do.transpose(1, 2).reshape(B * H, N, D).float()

        out = torch.empty_like(qf)
        dq = torch.zeros_like(qf)
        dk = torch.zeros_like(kf)
        dv = torch.zeros_like(vf)

        # Online-softmax exact FP32 forward + analytical backward in chunks over Q and K
        lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)

        # Pass 1: exact FP32 forward (saving LSE)
        for qs in range(0, N, q_chunk):
            qe = min(qs + q_chunk, N)
            qb = qf[:, qs:qe, :]  # [BH, Qm, D]
            m_i = torch.full((B * H, qe - qs), float("-inf"), device=q.device, dtype=torch.float32)
            l_i = torch.zeros((B * H, qe - qs), device=q.device, dtype=torch.float32)
            o_i = torch.zeros((B * H, qe - qs, D), device=q.device, dtype=torch.float32)

            k_limit = qe if causal else N
            q_idx = torch.arange(qs, qe, device=q.device)[:, None]
            for ks in range(0, k_limit, k_chunk):
                ke = min(ks + k_chunk, k_limit)
                kb = kf[:, ks:ke, :]
                vb = vf[:, ks:ke, :]
                s = torch.bmm(qb, kb.transpose(1, 2)) * scale  # [BH, Qm, Kn]
                if causal and ke > qs:
                    k_idx = torch.arange(ks, ke, device=q.device)[None, :]
                    s = s.masked_fill(k_idx > q_idx, float("-inf"))
                m_blk = s.max(dim=-1).values
                m_new = torch.maximum(m_i, m_blk)
                alpha = torch.exp(m_i - m_new)
                p = torch.exp(s - m_new.unsqueeze(-1))
                l_i = l_i * alpha + p.sum(dim=-1)
                o_i = o_i * alpha.unsqueeze(-1) + torch.bmm(p, vb)
                m_i = m_new

            out[:, qs:qe, :] = o_i / l_i.unsqueeze(-1)
            lse[:, qs:qe] = m_i + torch.log(l_i)

        # Pass 2: exact analytical FP32 backward (forming D from P * dP per Section 5.3)
        for qs in range(0, N, q_chunk):
            qe = min(qs + q_chunk, N)
            qb = qf[:, qs:qe, :]
            dob = dof[:, qs:qe, :]
            lseb = lse[:, qs:qe].unsqueeze(-1)  # [BH, Qm, 1]

            k_limit = qe if causal else N
            q_idx = torch.arange(qs, qe, device=q.device)[:, None]

            # First compute exact D_i = sum_j P_ij * dP_ij
            d_row = torch.zeros((B * H, qe - qs), device=q.device, dtype=torch.float32)
            for ks in range(0, k_limit, k_chunk):
                ke = min(ks + k_chunk, k_limit)
                kb = kf[:, ks:ke, :]
                vb = vf[:, ks:ke, :]
                s = torch.bmm(qb, kb.transpose(1, 2)) * scale
                if causal and ke > qs:
                    k_idx = torch.arange(ks, ke, device=q.device)[None, :]
                    s = s.masked_fill(k_idx > q_idx, float("-inf"))
                p = torch.exp(s - lseb)
                dp = torch.bmm(dob, vb.transpose(1, 2))
                d_row += (p * dp).sum(dim=-1)

            # Now accumulate dQ, dK, dV
            dq_acc = torch.zeros_like(qb)
            for ks in range(0, k_limit, k_chunk):
                ke = min(ks + k_chunk, k_limit)
                kb = kf[:, ks:ke, :]
                vb = vf[:, ks:ke, :]
                s = torch.bmm(qb, kb.transpose(1, 2)) * scale
                if causal and ke > qs:
                    k_idx = torch.arange(ks, ke, device=q.device)[None, :]
                    s = s.masked_fill(k_idx > q_idx, float("-inf"))
                p = torch.exp(s - lseb)
                dp = torch.bmm(dob, vb.transpose(1, 2))
                ds = p * (dp - d_row.unsqueeze(-1))
                dv[:, ks:ke, :] += torch.bmm(p.transpose(1, 2), dob)
                dq_acc += torch.bmm(ds, kb) * scale
                dk[:, ks:ke, :] += torch.bmm(ds.transpose(1, 2), qb) * scale
            dq[:, qs:qe, :] = dq_acc

        def _restore_q(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(B, H, N, D).transpose(1, 2).contiguous()

        def _restore_kv(x: torch.Tensor) -> torch.Tensor:
            if gqa == 1:
                return x.reshape(B, H, N, D).transpose(1, 2).contiguous()
            return x.reshape(B, H_kv, gqa, N, D).sum(dim=2).transpose(1, 2).contiguous()

        return _restore_q(out), _restore_q(dq), _restore_kv(dk), _restore_kv(dv)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


@torch.no_grad()
def compute_error_stats(
    actual: torch.Tensor,
    ref: torch.Tensor,
    atol: float = 0.01,
    rtol: float = 0.01,
) -> ErrorStats:
    """Compute max_abs, relative L2 (in FP64), and |a-b| <= atol + rtol*|b|."""
    a = actual.double()
    b = ref.double()
    diff = (a - b).abs()
    max_abs = float(diff.max().item())
    num_l2 = float(torch.linalg.vector_norm(diff).item())
    den_l2 = float(torch.linalg.vector_norm(b).item())
    rel_l2 = num_l2 / max(den_l2, 1e-30)
    bad = diff > (atol + rtol * b.abs())
    num_fail = int(bad.sum().item())
    return ErrorStats(
        max_abs=max_abs,
        rel_l2=rel_l2,
        passed=(num_fail == 0) and bool(torch.isfinite(a).all().item()),
        num_fail=num_fail,
    )
