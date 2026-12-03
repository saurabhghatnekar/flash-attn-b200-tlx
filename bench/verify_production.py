"""Comprehensive B200 verification for:
1. Zero-sync CUDA-Graph-safe per-KV-head device-side recovery (`safe_fallback=True`)
   - `torch.cuda.CUDAGraph` capture + replay on normal Gaussian, single-head spike, and 10 adversarial distributions
   - Exact fast-path overhead (`safe_fallback=True` vs `safe_fallback=False`) across N=1K..32K
2. GQA / MQA (`H_q=16, H_kv in {1, 2, 4, 8}`) dense & causal, fwd & bwd + GQA spike recovery + CUDA Graph
3. Arbitrary sequence lengths (`N in {300, 768, 1500, 3000, 5000}`), dense & causal, MHA & GQA + autograd check
"""

from __future__ import annotations

import torch

from bench.harness import SEQLENS_AND_BATCHES, time_fn_cuda_events
from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
from kernels.flash_tlx_autograd import flash_tlx_attn
from kernels.flash_tlx_bwd import flash_tlx_bwd, prepare_flash_tlx_bwd
from kernels.flash_tlx_fwd import flash_tlx_fwd, prepare_flash_tlx_fwd


def _check_tensors(o, dq, dk, dv, ref_o, ref_dq, ref_dk, ref_dv) -> dict:
    res = {}
    all_ok = True
    for name, got, ref in (("O", o, ref_o), ("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv)):
        st = compute_error_stats(got, ref)
        res[name] = {"passed": st.passed, "max_abs": st.max_abs, "rel_l2": st.rel_l2, "num_fail": st.num_fail}
        if not st.passed:
            all_ok = False
    res["passed"] = all_ok
    return res


def run_production_verification() -> dict:
    report: dict = {
        "cuda_graph_recovery": {},
        "safe_fallback_overhead": {},
        "gqa_mqa": {},
        "arbitrary_seqlen": {},
        "autograd_check": {},
    }

    # =========================================================================
    # 1. Zero-Sync CUDA-Graph Capture & Replay (Normal + Single-Head + Adversarial)
    # =========================================================================
    print("=== 1. ZERO-SYNC CUDA-GRAPH CAPTURE & REPLAY (safe_fallback=True) ===")
    B, N, H_q, H_kv, D = 2, 1024, 16, 16, 128
    for causal in (False, True):
        mask_name = "causal" if causal else "dense"
        q_s, k_s, v_s, do_s = make_inputs(B, N, H_q, D, seed=0, device="cuda")

        launch_fwd, o_s, inv_l_s, fail_mask_s = prepare_flash_tlx_fwd(
            q_s, k_s, v_s, causal=causal, check_gauge=True
        )
        launch_bwd, dq_s, dk_s, dv_s = prepare_flash_tlx_bwd(
            q_s, k_s, v_s, o_s, do_s, inv_l_s, causal=causal, safe_fallback=True, fail_mask=fail_mask_s
        )

        # Warmup on side stream before CUDA Graph capture (PyTorch requirement)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                launch_fwd()
                launch_bwd()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture BOTH forward + backward with safe_fallback=True into ONE CUDA Graph!
        # Any CPU-GPU sync (.item(), host branch, etc.) immediately raises RuntimeError here!
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            launch_fwd()
            launch_bwd()
        torch.cuda.synchronize()

        scenarios = []
        # (a) Normal Gaussian
        qn, kn, vn, don = make_inputs(B, N, H_q, D, seed=11, device="cuda")
        scenarios.append(("normal_gaussian", qn, kn, vn, don, 0))

        # (b) Single-head outlier spike: ONLY (b=0, h=3) trips! All other 31 heads stay 0!
        q1, k1, v1, do1 = make_inputs(B, N, H_q, D, seed=12, device="cuda")
        q1[0, 50, 3, :] = 30.0
        k1[0, 10, 3, :] = 30.0
        scenarios.append(("single_head_spike", q1, k1, v1, do1, 1))

        # (c) scale_10x (all heads trip)
        qs, ks, vs, dos = make_inputs(B, N, H_q, D, seed=13, device="cuda")
        scenarios.append(("scale_10x", qs * 10.0, ks * 10.0, vs, dos, B * H_kv))

        # (d) shift_plus8 (anti-wrap clamp + D=sum(P*dP) cancellation-safe recovery)
        qp, kp, vp, dop = make_inputs(B, N, H_q, D, seed=14, device="cuda")
        scenarios.append(("shift_plus8", qp + 8.0, kp + 8.0, vp, dop, B * H_kv))

        # (e) tiny_1e-3 (in-gauge tiny inputs)
        qt, kt, vt, dot = make_inputs(B, N, H_q, D, seed=15, device="cuda")
        scenarios.append(("tiny_1e-3", qt * 1e-3, kt * 1e-3, vt * 1e-3, dot, 0))

        # (f) shift_minus24 (underflow l_i <= 1e-7)
        qm, km, vm, dom = make_inputs(B, N, H_q, D, seed=16, device="cuda")
        qm = qm * 0.1 + 5.0
        km = km * 0.1 - 5.0
        scenarios.append(("shift_underflow", qm, km, vm, dom, B * H_kv))

        # (g) single-head negative outlier (s_2 ~ -494 on key 20 + std=5.5 spikes -> ONLY head (0,3) trips = 1/32!)
        qneg, kneg, vneg, doneg = make_inputs(B, N, H_q, D, seed=17, device="cuda")
        qneg[0, 300, 3, :] = 5.5
        kneg[0, 20, 3, :] = -5.5
        scenarios.append(("neg_outlier_m500", qneg, kneg, vneg, doneg, 1))

        for sc_name, q_in, k_in, v_in, do_in, expected_trips in scenarios:
            q_s.copy_(q_in)
            k_s.copy_(k_in)
            v_s.copy_(v_in)
            do_s.copy_(do_in)
            g.replay()
            torch.cuda.synchronize()

            trips = int((fail_mask_s[:-1] != 0).sum().item())
            ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(
                q_s, k_s, v_s, do_s, causal=causal
            )
            chk = _check_tensors(o_s, dq_s, dk_s, dv_s, ref_o, ref_dq, ref_dk, ref_dv)
            chk["trips"] = trips
            chk["expected_trips"] = expected_trips
            chk["trip_exact"] = (trips == expected_trips) if expected_trips in (0, 1) else (trips > 0)
            chk["passed"] = chk["passed"] and chk["trip_exact"]
            key = f"{mask_name}_{sc_name}"
            report["cuda_graph_recovery"][key] = chk
            print(
                f"  [CUDAGraph] {key:26s} | PASS={chk['passed']} | trips={trips:2d}/{B*H_kv} | "
                f"O:{chk['O']['num_fail']}/{chk['O']['max_abs']:.2e} "
                f"dQ:{chk['dQ']['num_fail']}/{chk['dQ']['max_abs']:.2e} "
                f"dK:{chk['dK']['num_fail']}/{chk['dK']['max_abs']:.2e} "
                f"dV:{chk['dV']['num_fail']}/{chk['dV']['max_abs']:.2e}"
            )
        del g, q_s, k_s, v_s, do_s, o_s, inv_l_s, fail_mask_s, dq_s, dk_s, dv_s
        torch.cuda.empty_cache()

    # =========================================================================
    # 2. Fast-Path Overhead of Zero-Sync `safe_fallback=True` vs `False` (Interleaved 3 Rounds)
    # =========================================================================
    print("\n=== 2. FAST-PATH OVERHEAD (safe_fallback=True vs False, Interleaved Prepared Launch) ===")
    import statistics

    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    for N_t, B_t in SEQLENS_AND_BATCHES:
        q, k, v, do = make_inputs(B_t, N_t, 16, 128, seed=0, device="cuda")
        for causal in (False, True):
            mask_name = "causal" if causal else "dense"
            lf_off, o_off, il_off, _ = prepare_flash_tlx_fwd(q, k, v, causal=causal, check_gauge=False)
            lf_on, o_on, il_on, fm_on = prepare_flash_tlx_fwd(q, k, v, causal=causal, check_gauge=True)
            lf_off()
            lf_on()
            lb_off, _, _, _ = prepare_flash_tlx_bwd(q, k, v, o_off, do, il_off, causal=causal, safe_fallback=False)
            lb_on, _, _, _ = prepare_flash_tlx_bwd(
                q, k, v, o_on, do, il_on, causal=causal, safe_fallback=True, fail_mask=fm_on
            )
            f_off_r, f_on_r, b_off_r, b_on_r = [], [], [], []
            for r_i in range(3):
                if r_i % 2 == 0:
                    f_off_r.append(time_fn_cuda_events(lf_off, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    f_on_r.append(time_fn_cuda_events(lf_on, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    b_off_r.append(time_fn_cuda_events(lb_off, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    b_on_r.append(time_fn_cuda_events(lb_on, warmup=15, rep=50, l2_flush_buf=l2_buf))
                else:
                    f_on_r.append(time_fn_cuda_events(lf_on, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    f_off_r.append(time_fn_cuda_events(lf_off, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    b_on_r.append(time_fn_cuda_events(lb_on, warmup=15, rep=50, l2_flush_buf=l2_buf))
                    b_off_r.append(time_fn_cuda_events(lb_off, warmup=15, rep=50, l2_flush_buf=l2_buf))
            ms_f_off = statistics.median(f_off_r)
            ms_f_on = statistics.median(f_on_r)
            ms_b_off = statistics.median(b_off_r)
            ms_b_on = statistics.median(b_on_r)
            f_pct = (ms_f_on - ms_f_off) / ms_f_off * 100.0
            b_pct = (ms_b_on - ms_b_off) / ms_b_off * 100.0
            key = f"N{N_t}_{mask_name}"
            report["safe_fallback_overhead"][key] = {
                "fwd_off_us": ms_f_off * 1e3,
                "fwd_on_us": ms_f_on * 1e3,
                "fwd_delta_us": (ms_f_on - ms_f_off) * 1e3,
                "fwd_overhead_pct": f_pct,
                "bwd_off_us": ms_b_off * 1e3,
                "bwd_on_us": ms_b_on * 1e3,
                "bwd_delta_us": (ms_b_on - ms_b_off) * 1e3,
                "bwd_overhead_pct": b_pct,
                "false_trips": int((fm_on[:-1] != 0).sum().item()),
            }
            print(
                f"  {key:14s} | fwd: {ms_f_off*1e3:6.1f} -> {ms_f_on*1e3:6.1f} us ({f_pct:+5.2f}%) | "
                f"bwd: {ms_b_off*1e3:7.1f} -> {ms_b_on*1e3:7.1f} us ({b_pct:+5.2f}%) | trips={int((fm_on[:-1] != 0).sum().item())}"
            )
        del q, k, v, do
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. GQA & MQA Verification (H_q=16, H_kv in {1, 2, 4, 8})
    # =========================================================================
    print("\n=== 3. GQA & MQA VERIFICATION (16:1, 8:1, 4:1, 2:1, Dense & Causal, + Spike Recovery) ===")
    gqa_cases = [
        (4, 1024, 16, 8, False, False),
        (4, 1024, 16, 8, True, False),
        (4, 1024, 16, 4, False, False),
        (4, 1024, 16, 4, True, False),
        (4, 2048, 16, 2, False, False),
        (4, 2048, 16, 2, True, False),
        (2, 4096, 16, 4, True, False),
        (2, 4096, 16, 1, False, False),  # 16:1 MQA
        (2, 4096, 16, 1, True, False),   # 16:1 MQA
        # Single-KV-head spike in 4:1 GQA with safe_fallback=True!
        (2, 1024, 16, 4, False, True),
        (2, 1024, 16, 4, True, True),
    ]
    for B_g, N_g, Hq_g, Hkv_g, causal, inject_spike in gqa_cases:
        q, k, v, do = make_inputs(B_g, N_g, Hq_g, 128, seed=7, device="cuda", heads_kv=Hkv_g)
        if inject_spike:
            # Inject spike in query head 5 (belongs to KV head 5 // 4 = 1 in batch 0!)
            q[0, 64, 5, :] = 30.0
            k[0, 12, 1, :] = 30.0
        ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=causal)
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, safe_fallback=inject_spike)
        dq, dk, dv = flash_tlx_bwd(q, k, v, o, do, inv_l, causal=causal, safe_fallback=inject_spike)
        torch.cuda.synchronize()
        chk = _check_tensors(o, dq, dk, dv, ref_o, ref_dq, ref_dk, ref_dv)
        if inject_spike:
            trips = int((inv_l._tlx_fail_mask[:-1] != 0).sum().item())
            chk["trips"] = trips
            chk["passed"] = chk["passed"] and (trips == 1)
        mask_name = "causal" if causal else "dense"
        tag = f"GQA_{Hq_g}x{Hkv_g}_N{N_g}_{mask_name}" + ("_spike" if inject_spike else "")
        report["gqa_mqa"][tag] = chk
        print(
            f"  {tag:32s} | PASS={chk['passed']} | "
            f"O:{chk['O']['num_fail']}/{chk['O']['max_abs']:.2e} "
            f"dQ:{chk['dQ']['num_fail']}/{chk['dQ']['max_abs']:.2e} "
            f"dK:{chk['dK']['num_fail']}/{chk['dK']['max_abs']:.2e} "
            f"dV:{chk['dV']['num_fail']}/{chk['dV']['max_abs']:.2e}"
            + (f" trips={chk['trips']}" if inject_spike else "")
        )
        del q, k, v, do
        torch.cuda.empty_cache()

    # =========================================================================
    # 4. Arbitrary Sequence Lengths (N % 512 != 0: 300, 768, 1500, 3000, 5000)
    # =========================================================================
    print("\n=== 4. ARBITRARY SEQUENCE LENGTHS (N % 512 != 0, Dense & Causal, MHA & GQA) ===")
    arb_cases = [
        (2, 300, 16, 16, False, False),
        (2, 300, 16, 16, True, False),
        (2, 768, 16, 16, False, False),
        (2, 768, 16, 16, True, False),
        (2, 1500, 16, 4, False, False),
        (2, 1500, 16, 4, True, False),
        (2, 3000, 16, 16, False, False),
        (2, 3000, 16, 16, True, False),
        (1, 5000, 16, 4, False, False),
        (1, 5000, 16, 4, True, False),
        # Arbitrary N + GQA + spike recovery!
        (2, 1500, 16, 4, True, True),
        (2, 1500, 16, 4, False, True),
    ]
    for B_a, N_a, Hq_a, Hkv_a, causal, inject_spike in arb_cases:
        q, k, v, do = make_inputs(B_a, N_a, Hq_a, 128, seed=21, device="cuda", heads_kv=Hkv_a)
        if inject_spike:
            q[0, 100, 2, :] = 30.0
            k[0, 20, 0, :] = 30.0
        ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=causal)
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, safe_fallback=True)
        dq, dk, dv = flash_tlx_bwd(q, k, v, o, do, inv_l, causal=causal, safe_fallback=True)
        torch.cuda.synchronize()
        chk = _check_tensors(o, dq, dk, dv, ref_o, ref_dq, ref_dk, ref_dv)
        trips = int((inv_l._tlx_fail_mask[:-1] != 0).sum().item())
        chk["trips"] = trips
        expected_trips = 1 if inject_spike else 0
        chk["passed"] = chk["passed"] and (trips == expected_trips)
        mask_name = "causal" if causal else "dense"
        tag = f"N{N_a}_{Hq_a}x{Hkv_a}_{mask_name}" + ("_spike" if inject_spike else "")
        report["arbitrary_seqlen"][tag] = chk
        print(
            f"  {tag:30s} | PASS={chk['passed']} | trips={trips} | "
            f"O:{chk['O']['num_fail']}/{chk['O']['max_abs']:.2e} "
            f"dQ:{chk['dQ']['num_fail']}/{chk['dQ']['max_abs']:.2e} "
            f"dK:{chk['dK']['num_fail']}/{chk['dK']['max_abs']:.2e} "
            f"dV:{chk['dV']['num_fail']}/{chk['dV']['max_abs']:.2e}"
        )
        del q, k, v, do
        torch.cuda.empty_cache()

    # =========================================================================
    # 5. Drop-in PyTorch Autograd Function Check (GQA + Arbitrary N + Trip Counter)
    # =========================================================================
    print("\n=== 5. PYTORCH AUTOGRAD FUNCTION CHECK (flash_tlx_attn) ===")
    q, k, v, do = make_inputs(2, 1500, 16, 128, seed=99, device="cuda", heads_kv=4)
    ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=True)
    q_p = q.clone().requires_grad_(True)
    k_p = k.clone().requires_grad_(True)
    v_p = v.clone().requires_grad_(True)
    trip_cnt = torch.zeros((1,), device="cuda", dtype=torch.int64)
    o_p = flash_tlx_attn(q_p, k_p, v_p, causal=True, safe_fallback=True, trip_counter=trip_cnt)
    o_p.backward(do)
    torch.cuda.synchronize()
    chk_ag = _check_tensors(o_p.detach(), q_p.grad, k_p.grad, v_p.grad, ref_o, ref_dq, ref_dk, ref_dv)
    chk_ag["trips"] = int(trip_cnt.item())
    report["autograd_check"]["gqa_1500_causal"] = chk_ag
    print(f"  autograd gqa_1500_causal | PASS={chk_ag['passed']} | trips={chk_ag['trips']}")

    all_passed = (
        all(v["passed"] for v in report["cuda_graph_recovery"].values())
        and all(v["passed"] for v in report["gqa_mqa"].values())
        and all(v["passed"] for v in report["arbitrary_seqlen"].values())
        and all(v["passed"] for v in report["autograd_check"].values())
        and all(v["false_trips"] == 0 for v in report["safe_fallback_overhead"].values())
    )
    report["all_passed"] = all_passed
    print(f"\n=== ALL PRODUCTION VERIFICATION CHECKS PASSED: {all_passed} ===")
    return report
