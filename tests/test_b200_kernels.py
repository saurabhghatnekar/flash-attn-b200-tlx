"""Live NVIDIA Blackwell (sm_100) GPU test suite for FlashAttention-B200 TLX kernels.

Automatically skipped on CPU or non-Blackwell GPUs. Run on B200 via:
  pytest -v tests/
or via Modal:
  modal run modal_app.py --mode test
"""

from __future__ import annotations

import pytest
import torch


def _is_blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


pytestmark = pytest.mark.skipif(not _is_blackwell(), reason="Requires NVIDIA Blackwell (sm_100+) GPU")


@pytest.mark.parametrize(
    "B,N,Hq,Hkv,causal",
    [
        (2, 1024, 16, 16, False),
        (2, 1024, 16, 16, True),
        (2, 1500, 16, 4, True),
        (2, 300, 16, 4, False),
        (2, 300, 16, 4, True),
        (2, 2048, 16, 2, True),
        (2, 4096, 16, 1, True),
    ],
)
def test_flash_tlx_attn_parity_and_non_contiguous(B, N, Hq, Hkv, causal):
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from kernels import flash_tlx_attn

    q, k, v, do = make_inputs(B, N, Hq, 128, seed=7, device="cuda", heads_kv=Hkv)
    # Transpose to BHSD and back so inputs are genuinely non-contiguous views
    q_nc = q.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    k_nc = k.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    v_nc = v.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_(True)
    assert not q_nc.is_contiguous()

    tc = torch.zeros((), device="cuda", dtype=torch.int64)
    out = flash_tlx_attn(q_nc, k_nc, v_nc, causal=causal, safe_fallback=True, trip_counter=tc)
    out.backward(do.transpose(1, 2).contiguous().transpose(1, 2))
    torch.cuda.synchronize()

    ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=causal)
    assert int(tc.item()) == 0
    for name, got, ref in (("O", out, ref_o), ("dQ", q_nc.grad, ref_dq), ("dK", k_nc.grad, ref_dk), ("dV", v_nc.grad, ref_dv)):
        st = compute_error_stats(got, ref)
        assert st.passed, f"{name} failed: max_abs={st.max_abs}, rel_l2={st.rel_l2}, num_fail={st.num_fail}"


def test_partial_requires_grad_and_trip_counter_isolation():
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from kernels import flash_tlx_attn

    q, k, v, do = make_inputs(2, 1024, 16, 128, seed=42, device="cuda", heads_kv=4)
    # Inject extreme negative borrow-wrap outlier into KV head (b=0, h_kv=1) -> Q heads 4..7
    q[0, 300, 4, :] = 5.5
    k[0, 100, 1, :] = -100.0
    q_t = q.detach().requires_grad_(True)
    k_t = k.detach().requires_grad_(False)
    v_t = v.detach().requires_grad_(True)

    tc = torch.zeros((), device="cuda", dtype=torch.int64)
    out = flash_tlx_attn(q_t, k_t, v_t, causal=True, safe_fallback=True, trip_counter=tc)
    out.backward(do)
    torch.cuda.synchronize()

    assert int(tc.item()) == 1, f"Expected exact 1 KV-head trip, got {int(tc.item())}"
    assert k_t.grad is None
    ref_o, ref_dq, _, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=True)
    for name, got, ref in (("O", out, ref_o), ("dQ", q_t.grad, ref_dq), ("dV", v_t.grad, ref_dv)):
        st = compute_error_stats(got, ref)
        assert st.passed, f"{name} failed: max_abs={st.max_abs}, num_fail={st.num_fail}"


@pytest.mark.parametrize("causal,safe", [(False, False), (True, True)])
def test_torch_compile_fullgraph_fwd_and_bwd(causal, safe):
    from bench.reference import make_inputs
    from kernels import flash_tlx_attn

    q, k, v, do = make_inputs(2, 1024, 16, 128, seed=19, device="cuda", heads_kv=4)

    def fn(q_, k_, v_):
        return flash_tlx_attn(q_, k_, v_, causal=causal, safe_fallback=safe)

    compiled = torch.compile(fn, fullgraph=True)

    q_e = q.detach().clone().requires_grad_(True)
    k_e = k.detach().clone().requires_grad_(True)
    v_e = v.detach().clone().requires_grad_(True)
    o_e = fn(q_e, k_e, v_e)
    o_e.backward(do)

    q_c = q.detach().clone().requires_grad_(True)
    k_c = k.detach().clone().requires_grad_(True)
    v_c = v.detach().clone().requires_grad_(True)
    o_c = compiled(q_c, k_c, v_c)
    o_c.backward(do)
    torch.cuda.synchronize()

    assert torch.allclose(o_c, o_e, atol=1e-3, rtol=1e-3)
    assert torch.allclose(q_c.grad, q_e.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(k_c.grad, k_e.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(v_c.grad, v_e.grad, atol=1e-2, rtol=1e-2)


def test_cuda_graph_capture_via_flash_tlx_attn():
    from bench.reference import make_inputs
    from kernels import flash_tlx_attn

    q_s, k_s, v_s, do_s = make_inputs(2, 1024, 16, 128, seed=3, device="cuda", heads_kv=4)
    q_s.requires_grad_(True)
    k_s.requires_grad_(True)
    v_s.requires_grad_(True)
    tc = torch.zeros((), device="cuda", dtype=torch.int64)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            out = flash_tlx_attn(q_s, k_s, v_s, causal=True, safe_fallback=True, trip_counter=tc)
            out.backward(do_s)
            q_s.grad = k_s.grad = v_s.grad = None
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out_g = flash_tlx_attn(q_s, k_s, v_s, causal=True, safe_fallback=True, trip_counter=tc)
        out_g.backward(do_s)
    torch.cuda.synchronize()

    tc.zero_()
    q_s.grad.zero_()
    k_s.grad.zero_()
    v_s.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert int(tc.item()) == 0
    assert torch.isfinite(out_g).all() and torch.isfinite(q_s.grad).all()


def test_direct_prepare_cuda_validation():
    from kernels import prepare_flash_tlx_bwd, prepare_flash_tlx_fwd

    q = torch.randn(2, 512, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 512, 16, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 512, 16, 128, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="contiguous"):
        prepare_flash_tlx_fwd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    with pytest.raises(ValueError, match="bfloat16"):
        prepare_flash_tlx_fwd(q.half(), k.half(), v.half())

    launch, o, inv_l, _ = prepare_flash_tlx_fwd(q, k, v, causal=False, check_gauge=False)
    launch()
    with pytest.raises(ValueError, match="fail_mask"):
        prepare_flash_tlx_bwd(q, k, v, o, torch.randn_like(o), inv_l, causal=False, safe_fallback=True)
