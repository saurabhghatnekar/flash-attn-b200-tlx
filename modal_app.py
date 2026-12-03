"""Isolated Modal B200 runner for FlashAttention-B200 TLX project.

Uses a dedicated Modal App ("flash-attn-b200-tlx") with zero impact on any other
apps, volumes, or resources in the user's Modal account.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "flash-attn-b200-tlx"
app = modal.App(APP_NAME)

LOCAL_ROOT = Path(__file__).parent

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git", "ninja-build", "build-essential")
    .pip_install(
        "torch",
        "triton-utlx",
        "packaging",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install(
        "flash-attn-4[cu13]==4.0.0b41",
        pre=True,
    )
    .run_commands(
        # Shallow sparse checkout of TLX Blackwell tutorials purely as API reference
        "git clone --depth 1 --filter=blob:none --sparse https://github.com/facebookexperimental/triton.git /opt/tlx-ref && "
        "cd /opt/tlx-ref && git sparse-checkout set third_party/tlx/tutorials third_party/tlx/language"
    )
    .apt_install("cmake", "clang", "lld", "ccache", "zlib1g-dev", "libxml2-dev", "libzstd-dev")
    .pip_install("pybind11", "wheel", "setuptools", "cmake", "ninja")
    .pip_install("nanobind", "lit")
    .apt_install("wget", "lsb-release", "software-properties-common", "gnupg")
    .run_commands(
        # Ubuntu 22.04's clang-14 lacks C++20 P1091R3 (structured binding capture in lambdas) needed by fbtriton
        "wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh && chmod +x /tmp/llvm.sh && /tmp/llvm.sh 18",
        "ln -sf /usr/bin/clang-18 /usr/local/bin/clang && "
        "ln -sf /usr/bin/clang++-18 /usr/local/bin/clang++ && "
        "ln -sf /usr/bin/lld-18 /usr/local/bin/lld && "
        "ln -sf /usr/bin/ld.lld-18 /usr/local/bin/ld.lld",
    )
    .run_commands(
        # Replace stock triton + uTLX (which has SUPPORTS_MULTI_CTA=False) with full Meta TLX fork
        "pip uninstall -y triton-utlx triton || true",
        "git clone --depth 1 https://github.com/facebookexperimental/triton.git /opt/fbtriton",
        "if [ -f /opt/fbtriton/python/requirements.txt ]; then pip install -r /opt/fbtriton/python/requirements.txt; fi",
        "cd /opt/fbtriton && TRITON_BUILD_WITH_CLANG_LLD=true MAX_JOBS=16 pip install --no-build-isolation --no-deps .",
    )
    .add_local_dir(str(LOCAL_ROOT / "bench"), remote_path="/root/project/bench")
    .add_local_dir(str(LOCAL_ROOT / "kernels"), remote_path="/root/project/kernels")
    .add_local_dir(str(LOCAL_ROOT / "tests"), remote_path="/root/project/tests")
)


@app.function(image=image, gpu="B200", timeout=1800)
def remote_probe() -> dict:
    sys.path.insert(0, "/root/project")
    from kernels.tlx_probe import run_probe

    return run_probe()


@app.function(image=image, timeout=300)
def remote_dump_refs() -> dict[str, str]:
    import utlx_plugin

    utlx_root = Path(utlx_plugin.__file__).parent
    files = {
        "blackwell_fa_ws_pipelined_persistent.py": Path(
            "/opt/tlx-ref/third_party/tlx/tutorials/blackwell_fa_ws_pipelined_persistent.py"
        ),
        "blackwell_gemm_2cta.py": Path(
            "/opt/tlx-ref/third_party/tlx/tutorials/blackwell_gemm_2cta.py"
        ),
        "test_self_attention_bwd.py": Path(
            "/opt/tlx-ref/third_party/tlx/tutorials/test_self_attention_bwd.py"
        ),
        "blackwell_fa_clc.py": Path(
            "/opt/tlx-ref/third_party/tlx/tutorials/blackwell_fa_clc.py"
        ),
        "utlx_inline_ptx_lib.py": utlx_root / "_triton_extra/inline_ptx_lib.py",
        "utlx_mma_ops.py": utlx_root / "mma_ops.py",
        "utlx_mem_ops.py": utlx_root / "mem_ops.py",
        "utlx_barrier.py": utlx_root / "barrier.py",
        "utlx_ctas_per_cga.py": utlx_root / "_ctas_per_cga.py",
        "utlx_init.py": utlx_root / "__init__.py",
        "utlx_compiler_dispatch.py": utlx_root / "compiler/dispatch.py",
        "utlx_compiler_codegen.py": utlx_root / "compiler/code_generator.py",
        "utlx_blackwell_flex_attention.py.jinja": utlx_root / "inductor/blackwell_flex_attention.py.jinja",
    }
    out = {}
    for k, p in files.items():
        out[k] = p.read_text() if p.exists() else f"NOT FOUND: {p}"
    return out


@app.function(image=image, gpu="B200", timeout=1800)
def remote_verify_fwd(
    seqlens: list[int] | None = None,
    mode: str = "auto",
) -> dict:
    sys.path.insert(0, "/root/project")
    import torch
    from bench.harness import SEQLENS_AND_BATCHES
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from bench.targets_2610 import HEADS, HEADDIM
    from kernels.flash_tlx_fwd import flash_tlx_fwd

    selected = [(n, b) for (n, b) in SEQLENS_AND_BATCHES if seqlens is None or n in seqlens]
    out_report = {}
    for seqlen, batch in selected:
        q, k, v, do = make_inputs(batch, seqlen, HEADS, HEADDIM, seed=0, device="cuda")
        for causal in (False, True):
            mask_name = "causal" if causal else "dense"
            key = f"N{seqlen}_B{batch}_{mask_name}_fwd"
            ref_o, _, _, _ = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=causal)
            o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=mode)
            torch.cuda.synchronize()
            stats = compute_error_stats(o, ref_o)
            bad_mask = (o.double() - ref_o.double()).abs() > (0.01 + 0.01 * ref_o.double().abs())
            max_bad_row = int(bad_mask.nonzero()[:, 1].max().item()) if stats.num_fail > 0 else -1
            out_report[key] = {
                "passed": stats.passed,
                "max_abs": stats.max_abs,
                "rel_l2": stats.rel_l2,
                "num_fail": stats.num_fail,
                "max_bad_row": max_bad_row,
                "inv_l_finite": bool(torch.isfinite(inv_l).all().item()),
                "inv_l_min": float(inv_l.min().item()),
                "inv_l_max": float(inv_l.max().item()),
            }
            print(
                f"{key:24s} | pass={stats.passed} | max_abs={stats.max_abs:.4e} | "
                f"rel_l2={stats.rel_l2:.4e} | fail={stats.num_fail} (max_row={max_bad_row}) | "
                f"inv_l=[{out_report[key]['inv_l_min']:.3e}, {out_report[key]['inv_l_max']:.3e}]"
            )
        del q, k, v, do
        torch.cuda.empty_cache()
    return out_report


@app.function(image=image, gpu="B200", timeout=1800)
def remote_verify_all(
    seqlens: list[int] | None = None,
    masks: list[bool] | None = None,
    fwd_mode: str = "auto",
    bwd_sched: str = "auto",
    replays: int = 10,
) -> dict:
    """Verify O, dQ, dK, dV against independent FP32 reference + 10x backward replay check."""
    sys.path.insert(0, "/root/project")
    import torch
    from bench.harness import SEQLENS_AND_BATCHES
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from bench.targets_2610 import HEADS, HEADDIM
    from kernels.flash_tlx_bwd import flash_tlx_bwd
    from kernels.flash_tlx_fwd import flash_tlx_fwd

    selected = [(n, b) for (n, b) in SEQLENS_AND_BATCHES if seqlens is None or n in seqlens]
    selected_masks = [False, True] if masks is None else masks
    out_report = {}
    for seqlen, batch in selected:
        q, k, v, do = make_inputs(batch, seqlen, HEADS, HEADDIM, seed=0, device="cuda")
        for causal in selected_masks:
            mask_name = "causal" if causal else "dense"
            key = f"N{seqlen}_B{batch}_{mask_name}"
            ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(
                q, k, v, do, causal=causal
            )
            o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=fwd_mode)
            dq, dk, dv = flash_tlx_bwd(
                q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
            )
            torch.cuda.synchronize()

            case_entry = {}
            all_pass = True
            for tname, got, ref in (
                ("O", o, ref_o),
                ("dQ", dq, ref_dq),
                ("dK", dk, ref_dk),
                ("dV", dv, ref_dv),
            ):
                stats = compute_error_stats(got, ref)
                bad_mask = (got.double() - ref.double()).abs() > (0.01 + 0.01 * ref.double().abs())
                if stats.num_fail > 0:
                    bad_rows = bad_mask.nonzero()[:, 1]
                    min_bad_row = int(bad_rows.min().item())
                    max_bad_row = int(bad_rows.max().item())
                else:
                    min_bad_row = -1
                    max_bad_row = -1
                case_entry[tname] = {
                    "passed": stats.passed,
                    "max_abs": stats.max_abs,
                    "rel_l2": stats.rel_l2,
                    "num_fail": stats.num_fail,
                    "bad_row_range": [min_bad_row, max_bad_row],
                }
                if not stats.passed:
                    all_pass = False

            # 10x replay check on saved forward state (Section 5.3)
            replay_pass = True
            replay_max_dq_fail = 0
            for r in range(max(0, replays - 1)):
                dq_r, dk_r, dv_r = flash_tlx_bwd(
                    q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
                )
                torch.cuda.synchronize()
                for got_r, ref_r in ((dq_r, ref_dq), (dk_r, ref_dk), (dv_r, ref_dv)):
                    st_r = compute_error_stats(got_r, ref_r)
                    if not st_r.passed:
                        replay_pass = False
                        replay_max_dq_fail = max(replay_max_dq_fail, st_r.num_fail)

            case_entry["passed"] = all_pass and replay_pass
            case_entry["replay_pass"] = replay_pass
            case_entry["replay_max_fail"] = replay_max_dq_fail
            out_report[key] = case_entry
            print(
                f"{key:20s} | PASS={case_entry['passed']} (replay={replay_pass}) | "
                f"O:{case_entry['O']['num_fail']}/{case_entry['O']['max_abs']:.2e} "
                f"dQ:{case_entry['dQ']['num_fail']}/{case_entry['dQ']['max_abs']:.2e}{case_entry['dQ']['bad_row_range']} "
                f"dK:{case_entry['dK']['num_fail']}/{case_entry['dK']['max_abs']:.2e}{case_entry['dK']['bad_row_range']} "
                f"dV:{case_entry['dV']['num_fail']}/{case_entry['dV']['max_abs']:.2e}{case_entry['dV']['bad_row_range']}"
            )
        del q, k, v, do
        torch.cuda.empty_cache()
    return out_report


@app.function(image=image, gpu="B200", timeout=1800)
def remote_profile() -> dict:
    """Micro-profile per-kernel timing, spills/SMEM, and A/B configs on Modal B200."""
    sys.path.insert(0, "/root/project")
    import math
    import torch
    import triton
    from triton.tools.tensor_descriptor import TensorDescriptor
    from bench.harness import make_fa4_provider, make_tlx2610_provider, time_fn_cuda_events
    from bench.reference import make_inputs
    from bench.targets_2610 import HEADS, HEADDIM, attention_flops
    from kernels.flash_tlx_fwd import flash_tlx_fwd
    from kernels.flash_tlx_bwd import (
        _bwd_2cta_unified_kernel,
        _bwd_prefix_delta_bshd,
        _bwd_prefix_dv_residual_bshd,
        _bwd_preprocess_bshd,
        flash_tlx_bwd,
    )

    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    fa4 = make_fa4_provider()
    tlx2610 = make_tlx2610_provider()

    def tflops(B, N, causal, direction, ms):
        return (attention_flops(B, N, HEADS, HEADDIM, causal, direction) / (ms * 1e-3)) / 1e12

    print("=== 1. CAUSAL FORWARD A/B (1K, 2K, 4K, 8K) ===")
    for N, B in [(1024, 32), (2048, 16), (4096, 8), (8192, 4)]:
        q, k, v, do = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        ms_fa4 = time_fn_cuda_events(fa4["prepare_fwd"](q, k, v, True), 15, 40, l2_buf)
        parts = [f"N={N:4d}: FA4={tflops(B, N, True, 'fwd', ms_fa4):.1f} ({ms_fa4*1e3:.0f}us)"]
        for m in ("1cta", "2cta_kv4"):
            ms = time_fn_cuda_events(lambda m=m: flash_tlx_fwd(q, k, v, causal=True, mode=m), 15, 40, l2_buf)
            parts.append(f"{m}={tflops(B, N, True, 'fwd', ms):.1f} ({ms*1e3:.0f}us)")
        print("  ".join(parts))
        del q, k, v, do
        torch.cuda.empty_cache()

    print("\n=== 2. CAUSAL BACKWARD SCHEDULE & EPILOGUE A/B (1K, 2K, 4K, 8K, 16K, 32K) ===")
    for N, B in [(1024, 32), (2048, 16), (4096, 8), (8192, 4), (16384, 2), (32768, 1)]:
        q, k, v, do = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        o, inv_l = flash_tlx_fwd(q, k, v, causal=True)
        ms_fa4 = time_fn_cuda_events(fa4["prepare_bwd"](q, k, v, do, True), 15, 40, l2_buf)
        ms_2610 = time_fn_cuda_events(tlx2610["prepare_bwd"](q, k, v, do, True), 15, 40, l2_buf)
        parts = [
            f"N={N:5d}: FA4={tflops(B, N, True, 'bwd', ms_fa4):.1f}  2610={tflops(B, N, True, 'bwd', ms_2610):.1f}"
        ]
        cand = [
            ("zigzag", (2, 1)),
            ("zigzag", (4, 2)),
            ("zigzag", (8, 2)),
            ("zigzag_outer", (8, 2)),
            ("nonpersist", (8, 2)),
        ]
        if N <= 2048:
            cand.insert(0, ("headserial", (2, 1)))
            cand.insert(1, ("headserial", (8, 2)))
        for sched, ep in cand:
            try:
                ms = time_fn_cuda_events(
                    lambda sched=sched, ep=ep: flash_tlx_bwd(
                        q, k, v, o, do, inv_l, causal=True, sched_override=sched, epilogue_override=ep
                    ),
                    15,
                    40,
                    l2_buf,
                )
                parts.append(f"{sched}{ep}={tflops(B, N, True, 'bwd', ms):.1f}")
            except Exception as e:
                parts.append(f"{sched}{ep}=ERR({type(e).__name__})")
        print("  ".join(parts))

        if N in (1024, 2048):
            scale = 1.0 / math.sqrt(HEADDIM)
            dq = torch.empty_like(q)
            dv = torch.empty_like(v)
            do_scaled = torch.empty_like(do)
            delta = torch.empty((B, HEADS, N), device=q.device, dtype=torch.float32)
            ms_pre = time_fn_cuda_events(
                lambda: _bwd_preprocess_bshd[(N // 128, B * HEADS)](
                    o, do, inv_l, do_scaled, delta, dq,
                    N_CTX=N, N_HEAD=HEADS, HEAD_DIM=128, BLOCK_M=128,
                    ZERO_DQ=False, CAUSAL_SKIP_PREFIX_ZERO=True, num_warps=4,
                ),
                15, 40, l2_buf,
            )
            ms_pdel = time_fn_cuda_events(
                lambda: _bwd_prefix_delta_bshd[(2, B * HEADS)](
                    q, k, v, do_scaled, delta, scale,
                    N_CTX=N, N_HEAD=HEADS, HEAD_DIM=128, BLOCK_M=64, BLOCK_N=128, num_warps=4,
                ),
                15, 40, l2_buf,
            )
            dk = torch.empty_like(k)
            ms_dvres = time_fn_cuda_events(
                lambda: _bwd_prefix_dv_residual_bshd[(B * HEADS,)](
                    q, k, v, do, do_scaled, inv_l, delta, dv, dk, scale,
                    N_CTX=N, N_HEAD=HEADS, HEAD_DIM=128, PREFIX_N=32, num_warps=4,
                ),
                15, 40, l2_buf,
            )
            print(
                f"   breakdown N={N}: pre(noZero)={ms_pre*1e3:.0f}us  pdel={ms_pdel*1e3:.0f}us  dv_res={ms_dvres*1e3:.0f}us"
            )
            del dq, dv, do_scaled, delta
        del q, k, v, do, o, inv_l
        torch.cuda.empty_cache()

    print("\n=== 3. COMPILER SPILLS / REGS / SMEM (N=1024 Dense vs Causal) ===")
    for causal_flag in (False, True):
        N, B = 1024, 32
        q, k, v, do = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        do_scaled = torch.empty_like(do)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty((B, HEADS, N), device=q.device, dtype=torch.float32)
        qt, kt, vt, dst, dqt, dkt, dvt = [t.transpose(1, 2) for t in (q, k, v, do_scaled, dq, dk, dv)]
        desc_shape = [B, HEADS, N, 128]
        compiled = _bwd_2cta_unified_kernel[(148,)](
            TensorDescriptor(qt, desc_shape, qt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(kt, desc_shape, kt.stride(), [1, 1, 128, 128]),
            TensorDescriptor(vt, desc_shape, vt.stride(), [1, 1, 128, 128]),
            1.0 / math.sqrt(128),
            TensorDescriptor(dst, desc_shape, dst.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dqt, [B, HEADS, 2, N, 64], [dqt.stride(0), dqt.stride(1), 64, dqt.stride(2), 1], [1, 1, 2, 64, 64]),
            TensorDescriptor(dkt, desc_shape, dkt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dvt, desc_shape, dvt.stride(), [1, 1, 128, 64]),
            delta,
            TensorDescriptor(kt, desc_shape, kt.stride(), [1, 1, 256, 64]),
            TensorDescriptor(qt, desc_shape, qt.stride(), [1, 1, 64, 128]),
            TensorDescriptor(dst, desc_shape, dst.stride(), [1, 1, 64, 128]),
            H=HEADS, Z=B, N_CTX=N, CAUSAL=causal_flag, SCHED_MODE=0, EPILOGUE_SUBTILE=2, DQ_STAGE_COUNT=1,
            num_warps=8, num_stages=1, ctas_per_cga=(2, 1, 1),
        )
        print(
            f"bwd_2cta CAUSAL={str(causal_flag):5s} (2,1): n_regs={compiled.n_regs} "
            f"n_spills={compiled.n_spills} shared={compiled.metadata.shared}"
        )
        del q, k, v, do, do_scaled, dq, dk, dv, delta
        torch.cuda.empty_cache()
    return {"ok": True}


@app.function(image=image, gpu="B200", timeout=1800)
def remote_verify_multiseed_and_fallback(
    seeds: list[int] | None = None,
) -> dict:
    """Verify multi-seed Gaussian accuracy across all 24 cases + adversarial gauge fallback + N=1024 causal_fwd diag."""
    sys.path.insert(0, "/root/project")
    import inspect
    import torch
    from bench.harness import (
        SEQLENS_AND_BATCHES,
        make_fa4_prepared_provider,
        make_fa4_provider,
        make_our_tlx_prepared_provider,
        make_our_tlx_provider,
        make_tlx2610_prepared_provider,
        make_tlx2610_provider,
        time_fn_cuda_events,
    )
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from bench.targets_2610 import HEADS, HEADDIM, attention_flops
    from kernels.flash_tlx_bwd import flash_tlx_bwd
    from kernels.flash_tlx_fwd import flash_tlx_fwd

    seeds = seeds or [0, 1, 2, 3, 4]
    report: dict = {"multiseed": {}, "adversarial": {}, "diag_1k": {}}

    print(f"=== 1. MULTI-SEED VERIFICATION ({len(seeds)} seeds x 12 fwd+bwd pairs = {len(seeds)*24} cases) ===")
    total_fail_cases = 0
    for seqlen, batch in SEQLENS_AND_BATCHES:
        for seed in seeds:
            q, k, v, do = make_inputs(batch, seqlen, HEADS, HEADDIM, seed=seed, device="cuda")
            for causal in (False, True):
                mask_name = "causal" if causal else "dense"
                key = f"N{seqlen}_B{batch}_{mask_name}_s{seed}"
                ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=causal)
                # Run with safe_fallback=True to confirm BOTH 0 false-positive gauge trips AND 0 element fails!
                o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, safe_fallback=True)
                tripped = float(inv_l.view(-1)[0].item()) < 0.0
                dq, dk, dv = flash_tlx_bwd(q, k, v, o, do, inv_l, causal=causal, safe_fallback=True)
                torch.cuda.synchronize()
                tstats = {}
                ok = not tripped
                for tname, got, ref in (("O", o, ref_o), ("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv)):
                    st = compute_error_stats(got, ref)
                    tstats[tname] = {"max_abs": st.max_abs, "rel_l2": st.rel_l2, "num_fail": st.num_fail}
                    if not st.passed:
                        ok = False
                if not ok:
                    total_fail_cases += 1
                    print(
                        f"FAIL {key:24s} tripped={tripped} | "
                        + " ".join(f"{t}:{tstats[t]['num_fail']}/{tstats[t]['max_abs']:.2e}" for t in ("O", "dQ", "dK", "dV"))
                    )
                report["multiseed"][key] = {"passed": ok, "tripped_fallback": tripped, **tstats}
            del q, k, v, do
            torch.cuda.empty_cache()
        print(f"  N={seqlen:5d} (seeds {seeds}): all_passed={all(v['passed'] for k, v in report['multiseed'].items() if k.startswith(f'N{seqlen}_'))}")
    print(f"MULTI-SEED TOTAL FAILURES: {total_fail_cases} / {len(seeds) * 12} fwd+bwd pairs")

    print("\n=== 2. ADVERSARIAL OUT-OF-GAUGE FALLBACK STRESS TESTS ===")
    N, B = 2048, 4
    q0, k0, v0, do0 = make_inputs(B, N, HEADS, HEADDIM, seed=42, device="cuda")
    adversarial_cases = {
        "scale_10x": (q0 * 10.0, k0 * 10.0, v0, do0),
        "shift_plus8": (q0 + 8.0, k0 + 8.0, v0, do0),
        "tiny_1e-3": (q0 * 1e-3, k0 * 1e-3, v0, do0),
        "outlier_spike": (q0.clone(), k0.clone(), v0, do0),
    }
    adversarial_cases["outlier_spike"][0][:, 500, 0, :] = 25.0
    adversarial_cases["outlier_spike"][1][:, 100, 0, :] = 25.0
    for cname, (qa, ka, va, doa) in adversarial_cases.items():
        for causal in (False, True):
            key = f"{cname}_{'causal' if causal else 'dense'}"
            ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(qa, ka, va, doa, causal=causal)
            o, inv_l = flash_tlx_fwd(qa, ka, va, causal=causal, safe_fallback=True)
            tripped = float(inv_l.view(-1)[0].item()) < 0.0
            dq, dk, dv = flash_tlx_bwd(qa, ka, va, o, doa, inv_l, causal=causal, safe_fallback=True)
            torch.cuda.synchronize()
            stats = {t: compute_error_stats(g, r) for t, g, r in (("O", o, ref_o), ("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv))}
            passed = all(s.passed for s in stats.values())
            print(
                f"  {key:24s} | tripped={str(tripped):5s} | PASS={passed} | "
                + " ".join(f"{t}:{stats[t].num_fail}/{stats[t].max_abs:.2e}" for t in ("O", "dQ", "dK", "dV"))
            )
            report["adversarial"][key] = {"tripped": tripped, "passed": passed}
    del q0, k0, v0, do0, adversarial_cases
    torch.cuda.empty_cache()
    report["summary"] = {
        "multiseed_total_pairs": len(seeds) * 12,
        "multiseed_failed_pairs": total_fail_cases,
        "multiseed_all_passed": total_fail_cases == 0,
        "adversarial_total": len(report["adversarial"]),
        "adversarial_passed": sum(1 for v in report["adversarial"].values() if v["passed"]),
        "adversarial_all_passed": all(v["passed"] for v in report["adversarial"].values()),
    }
    print("\nSUMMARY:", report["summary"])
    return report


@app.function(image=image, gpu="B200", timeout=1800)
def remote_diagnose_step2_3() -> dict:
    """Benchmark Blackwell Hardware CLC + LPT 1-CTA causal forward vs FA4 at N=1024, 2048, 4096!"""
    sys.path.insert(0, "/root/project")
    import math
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor
    from bench.harness import make_fa4_prepared_provider, time_fn_cuda_events
    from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
    from bench.targets_2610 import HEADS, HEADDIM, attention_flops
    from kernels.flash_tlx_bwd import flash_tlx_bwd
    from kernels.flash_tlx_fwd import _ensure_allocator, _fwd_1cta_causal_persistent_kernel

    _ensure_allocator()
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    print("=== 1. VERIFY 1CTA HARDWARE CLC + LPT ACCURACY (N=1024 seed=0 & seed=2) ===")
    for seed in (0, 2):
        B, N, H = 32, 1024, HEADS
        q, k, v, do = make_inputs(B, N, H, HEADDIM, seed=seed, device="cuda")
        ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=True)
        o = torch.empty_like(q)
        inv_l = torch.empty((B, H, N), device="cuda", dtype=torch.float32)
        scale = 1.0 / math.sqrt(128)
        _fwd_1cta_causal_persistent_kernel[(B * H * (N // 256),)](
            scale, inv_l,
            TensorDescriptor(q, [B * N, H * 128], [H * 128, 1], [128, 128]),
            TensorDescriptor(k, [B * N, H * 128], [H * 128, 1], [128, 128]),
            TensorDescriptor(v, [B * N, H * 128], [H * 128, 1], [128, 128]),
            TensorDescriptor(o, [B * N, H * 128], [H * 128, 1], [128, 64]),
            inv_l, Z=B, H=H, N_CTX=N, HEAD_DIM=128, NUM_BUFFERS_KV=4,
            LAYOUT_BSHD=True, DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=True, CHECK_GAUGE=False,
            OVERLAP_SO_SQ=False, NO_PREFIX_EX2=False, AUX_REGS=24, USE_CLC_LPT=True, LPT_GROUP_H=0, EXACT_H_ONLY=False,
            num_stages=1, num_warps=4,
        )
        dq, dk, dv = flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True)
        torch.cuda.synchronize()
        st = {t: compute_error_stats(g, r) for t, g, r in (("O", o, ref_o), ("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv))}
        print(
            f"  N=1024 s{seed} 1cta_clc_lpt | PASS={all(s.passed for s in st.values())} | "
            + " ".join(f"{t}:{st[t].num_fail}/{st[t].max_abs:.2e}" for t in ("O", "dQ", "dK", "dV"))
        )
        del q, k, v, do, o, inv_l, dq, dk, dv
        torch.cuda.empty_cache()

    print("\n=== 2. HARDWARE CLC + LPT 1-CTA BENCHMARK vs FA4 (N=1024, 2048, 4096 CAUSAL FWD) ===")
    for N, B in [(1024, 32), (2048, 16), (4096, 8)]:
        H = HEADS
        q, k, v, _ = make_inputs(B, N, H, HEADDIM, seed=0, device="cuda")
        o = torch.empty_like(q)
        inv_l = torch.empty((B, H, N), device="cuda", dtype=torch.float32)
        scale = 1.0 / math.sqrt(128)
        flops = attention_flops(B, N, H, HEADDIM, True, "fwd")

        fa4_fn = make_fa4_prepared_provider()["prepare_fwd"](q, k, v, True)
        ms_fa4 = time_fn_cuda_events(fa4_fn, warmup=25, rep=100, l2_flush_buf=l2_buf)
        print(f"\n  --- N={N}, B={B} (FA4_prep = {(flops/(ms_fa4*1e-3))/1e12:.1f} TFLOP/s, {ms_fa4*1e3:.1f} us) ---")

        desc_q = TensorDescriptor(q, [B * N, H * 128], [H * 128, 1], [128, 128])
        desc_k = TensorDescriptor(k, [B * N, H * 128], [H * 128, 1], [128, 128])
        desc_v = TensorDescriptor(v, [B * N, H * 128], [H * 128, 1], [128, 128])
        desc_o_half = TensorDescriptor(o, [B * N, H * 128], [H * 128, 1], [128, 64])
        desc_o_full = TensorDescriptor(o, [B * N, H * 128], [H * 128, 1], [128, 128])
        num_tiles = B * H * (N // 256)

        configs = [
            ("clc_kv4_fullEx2", 4, True, False, False, 0, 176, 24),
            ("clc_kv4_grp16_fullEx2", 4, True, False, False, 16, 176, 24),
            ("clc_kv4_grp64_fullEx2", 4, True, False, False, 64, 176, 24),
            ("clc_kv4_exactH", 4, True, False, True, 0, 176, 24),
            ("clc_kv4_noEx2", 4, True, True, False, 0, 176, 24),
            ("clc_kv4_grp64_noEx2", 4, True, True, False, 64, 176, 24),
            ("clc_kv3_ofull_fullEx2", 3, False, False, False, 0, 176, 24),
            ("clc_kv3_ofull_noEx2", 3, False, True, False, 0, 176, 24),
        ]
        if N > 1024:
            configs = configs[:4]
        for label, nb, oh, np_ex2, ex_h, grph, dregs, aregs in configs:
            do_desc = desc_o_half if oh else desc_o_full
            fn = lambda nb=nb, oh=oh, np_ex2=np_ex2, ex_h=ex_h, grph=grph, dregs=dregs, aregs=aregs, do_desc=do_desc: _fwd_1cta_causal_persistent_kernel[(num_tiles,)](
                scale, inv_l, desc_q, desc_k, desc_v, do_desc, inv_l,
                Z=B, H=H, N_CTX=N, HEAD_DIM=128, NUM_BUFFERS_KV=nb,
                LAYOUT_BSHD=True, DENSE_REGS=dregs, USE_DUAL_SUM=True, O_HALF_SMEM=oh, CHECK_GAUGE=False,
                OVERLAP_SO_SQ=False, NO_PREFIX_EX2=np_ex2, AUX_REGS=aregs, USE_CLC_LPT=True,
                LPT_GROUP_H=grph, EXACT_H_ONLY=ex_h,
                num_stages=1, num_warps=4,
            )
            ms = time_fn_cuda_events(fn, warmup=25, rep=100, l2_flush_buf=l2_buf)
            tf = (flops / (ms * 1e-3)) / 1e12
            delta = (tf / ((flops / (ms_fa4 * 1e-3)) / 1e12) - 1.0) * 100.0
            print(f"    {label:24s}: {tf:6.1f} TFLOP/s ({ms*1e3:6.1f} us)  [{delta:+5.2f}% vs FA4]")
        del q, k, v, o, inv_l
        torch.cuda.empty_cache()
    return {"ok": True}


@app.function(image=image, gpu="B200", timeout=1800)
def remote_bench(
    provider_names: list[str],
    seqlens: list[int] | None = None,
    masks: list[bool] | None = None,
    directions: list[str] | None = None,
    warmup: int = 20,
    rep: int = 60,
    permutations_count: int = 6,
) -> dict:
    sys.path.insert(0, "/root/project")
    from bench.harness import (
        format_report,
        make_fa4_prepared_provider,
        make_fa4_provider,
        make_our_tlx_prepared_provider,
        make_our_tlx_provider,
        make_our_tlx_safe_prepared_provider,
        make_sdpa_provider,
        make_tlx2610_prepared_provider,
        make_tlx2610_provider,
        run_24case_benchmark,
    )

    registry = {
        "fa4": make_fa4_provider,
        "fa4_prep": make_fa4_prepared_provider,
        "tlx_2610": make_tlx2610_provider,
        "tlx_2610_prep": make_tlx2610_prepared_provider,
        "our_tlx": lambda: make_our_tlx_provider("our_tlx", mode="auto", bwd_sched="auto"),
        "our_tlx_prep": lambda: make_our_tlx_prepared_provider("our_tlx_prep", mode="auto", bwd_sched="auto"),
        "our_tlx_safe_prep": lambda: make_our_tlx_safe_prepared_provider("our_tlx_safe_prep", mode="auto", bwd_sched="auto"),
        "our_bwd_strided": lambda: make_our_tlx_provider("our_bwd_strided", mode="auto", bwd_sched="strided"),
        "our_bwd_nonpersist": lambda: make_our_tlx_provider("our_bwd_nonpersist", mode="auto", bwd_sched="nonpersist"),
        "our_2cta_kv4": lambda: make_our_tlx_provider("our_2cta_kv4", mode="2cta_kv4"),
        "sdpa": make_sdpa_provider,
    }
    providers = {name: registry[name]() for name in provider_names}
    report = run_24case_benchmark(
        providers=providers,
        seqlens=seqlens,
        masks=masks,
        directions=directions,
        warmup=warmup,
        rep=rep,
        permutations_count=permutations_count,
    )
    report["formatted"] = format_report(report, provider_names)
    return report


@app.function(image=image, gpu="B200", timeout=1800)
def remote_verify_production() -> dict:
    """Run zero-sync CUDA-Graph recovery, GQA/MQA, arbitrary seqlen, and autograd verification on B200."""
    sys.path.insert(0, "/root/project")
    from bench.verify_production import run_production_verification

    return run_production_verification()


@app.function(image=image, gpu="B200", timeout=2400)
def remote_ablations(warmup: int = 15, rep: int = 50) -> dict:
    """Run waterfall ablations, 4-way SOTA (cuDNN/FA4/tlx_2610/our_tlx), and GQA benchmarks on B200."""
    sys.path.insert(0, "/root/project")
    from bench.ablations import run_ablations_and_gqa

    return run_ablations_and_gqa(warmup=warmup, rep=rep)


@app.function(image=image, gpu="B200", timeout=1800)
def remote_hw_attribution() -> dict:
    """Run SASS/PTX instruction-mix, L2 working-set sweep, ncu probe, and power/roofline profiling on B200."""
    sys.path.insert(0, "/root/project")
    from bench.hw_attribution import run_hw_attribution

    return run_hw_attribution()


@app.function(image=image, gpu="B200", timeout=1800)
def remote_ncu_capture() -> dict:
    """Run real Nsight Compute (`ncu --clock-control none`) PMU hardware counter capture + tlx_2610 SASS."""
    sys.path.insert(0, "/root/project")
    from bench.ncu_capture import run_ncu_capture

    return run_ncu_capture()


@app.function(image=image, gpu="B200", timeout=1800)
def remote_error_analysis() -> dict:
    """Run live B200 empirical sweeps backing Theorems 1-4 of formal error analysis."""
    sys.path.insert(0, "/root/project")
    from bench.error_analysis import run_error_analysis

    return run_error_analysis()


@app.function(image=image, gpu="B200", timeout=1800)
def remote_train_validation(num_steps: int = 200) -> dict:
    """Train 6-layer Llama/Qwen Transformer (GQA+QK-Norm & MHA+No-QK-Norm) comparing our_tlx vs FA4 vs FP32."""
    sys.path.insert(0, "/root/project")
    from bench.train_validation import run_train_validation

    return run_train_validation(num_steps=num_steps)


@app.function(image=image, gpu="B200", timeout=1800)
def remote_longctx_train() -> dict:
    """Benchmark full 6-layer long-context LLM (16K/32K causal) & Video DiT (16K/32K dense) training steps on B200."""
    sys.path.insert(0, "/root/project")
    from bench.bench_longctx_train import run_longctx_train_bench

    return run_longctx_train_bench()


@app.function(image=image, gpu="B200", timeout=1800)
def remote_gqa_fix(warmup: int = 15, rep: int = 45) -> dict:
    """Verify all 36 production checks (incl. 11/11 GQA/MQA) AND re-benchmark 24-case GQA 4:1 & 8:1 grid."""
    sys.path.insert(0, "/root/project")
    import torch
    from bench.harness import (
        make_cudnn_provider,
        make_fa4_prepared_provider,
        make_our_tlx_prepared_provider,
        time_fn_cuda_events,
    )
    from bench.reference import make_inputs
    from bench.targets_2610 import HEADDIM, attention_flops
    from bench.verify_production import run_production_verification

    print("=== 1. FULL PRODUCTION VERIFICATION SUITE (36 CHECKS incl. 11/11 GQA/MQA) ===")
    verify_res = run_production_verification()
    print("Production verify summary:", verify_res.get("summary"))

    print("\n=== 2. GQA 4:1 & 8:1 HEAD-TO-HEAD BENCHMARK (cuDNN 9.x vs FA4 vs our_tlx) ===")
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    cudnn = make_cudnn_provider()
    fa4 = make_fa4_prepared_provider()
    our_prep = make_our_tlx_prepared_provider()
    gqa_grid = [
        (32, 1024, 16, 4),
        (8, 4096, 16, 4),
        (2, 16384, 16, 4),
        (32, 1024, 16, 2),
        (8, 4096, 16, 2),
        (2, 16384, 16, 2),
    ]
    gqa_bench: dict = {}
    for B_g, N_g, Hq_g, Hkv_g in gqa_grid:
        q, k, v, do = make_inputs(B_g, N_g, Hq_g, HEADDIM, seed=0, device="cuda", heads_kv=Hkv_g)
        for causal in (True, False):
            mask_name = "causal" if causal else "dense"
            for direction in ("fwd", "bwd"):
                key = f"GQA_{Hq_g}x{Hkv_g}_N{N_g}_{mask_name}_{direction}"
                case_res = {}
                parts = [f"{key:30s}"]
                for pname, prov in [("cudnn", cudnn), ("fa4", fa4), ("our_tlx", our_prep)]:
                    fn = (
                        prov["prepare_fwd"](q, k, v, causal)
                        if direction == "fwd"
                        else prov["prepare_bwd"](q, k, v, do, causal)
                    )
                    ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                    tf = (attention_flops(B_g, N_g, Hq_g, HEADDIM, causal, direction) / (ms * 1e-3)) / 1e12
                    case_res[pname] = {"ms": ms, "tflops": tf}
                    parts.append(f"{pname}={tf:6.1f}")
                pct_fa = (case_res["our_tlx"]["tflops"] / case_res["fa4"]["tflops"] - 1.0) * 100.0
                pct_cu = (case_res["our_tlx"]["tflops"] / case_res["cudnn"]["tflops"] - 1.0) * 100.0
                parts.append(f"vs_FA4={pct_fa:+5.1f}% vs_cuDNN={pct_cu:+5.1f}%")
                gqa_bench[key] = case_res
                print("  " + " | ".join(parts))
        del q, k, v, do
        torch.cuda.empty_cache()

    return {"verify_production": verify_res, "gqa_benchmarks": gqa_bench}


@app.function(image=image, gpu="B200", timeout=2400)
def remote_train_fineweb(num_steps: int = 1500, batch_size: int = 8, seqlen: int = 2048) -> dict:
    """Train 369M/407M 6-layer Llama/Qwen Causal LM on real FineWeb-10B (24.58M tokens) with val perplexity."""
    sys.path.insert(0, "/root/project")
    from bench.train_fineweb import run_train_fineweb

    return run_train_fineweb(num_steps=num_steps, batch_size=batch_size, seqlen=seqlen)


@app.function(image=image, gpu="B200", timeout=2400)
def remote_audit_verify(warmup: int = 20, rep: int = 60, perms: int = 3) -> dict:
    """Single-job B200 forensic verification:
      1. Two-sided PTX clamp + 34-point Theorem 4 soundness (`error_analysis`)
      2. Interleaved safe_fallback overhead + 38-check CUDA-Graph/GQA/arb-N (`verify_production`)
      3. Apples-to-apples guarded 24-case 3-perm bench (`fa4_prep`, `tlx_2610_prep`, `our_tlx_safe_prep`, `our_tlx_prep`)
      4. Interleaved 3-round sustained power & roofline (`power_and_roofline` + corrected `gpu_specs`)
    """
    sys.path.insert(0, "/root/project")
    import subprocess
    import torch
    from bench.error_analysis import run_error_analysis
    from bench.harness import (
        format_report,
        make_fa4_prepared_provider,
        make_our_tlx_prepared_provider,
        make_our_tlx_safe_prepared_provider,
        make_tlx2610_prepared_provider,
        run_24case_benchmark,
    )
    from bench.hw_attribution import run_interleaved_power_and_roofline
    from bench.verify_production import run_production_verification

    print("=== [1/4] TWO-SIDED CLAMP ERROR ANALYSIS ([-1000, +1000] & 34-POINT SOUNDNESS) ===")
    err_res = run_error_analysis()

    print("\n=== [2/4] PRODUCTION VERIFY (38 CHECKS + INTERLEAVED SAFE OVERHEAD) ===")
    prod_res = run_production_verification()

    print("\n=== [3/4] APPLES-TO-APPLES 24-CASE BENCH (INCLUDING our_tlx_safe_prep) ===")
    provs = {
        "fa4_prep": make_fa4_prepared_provider(),
        "tlx_2610_prep": make_tlx2610_prepared_provider(),
        "our_tlx_safe_prep": make_our_tlx_safe_prepared_provider(),
        "our_tlx_prep": make_our_tlx_prepared_provider(),
    }
    safe24_res = run_24case_benchmark(
        providers=provs, warmup=warmup, rep=rep, permutations_count=perms
    )
    safe24_res["formatted"] = format_report(safe24_res, list(provs.keys()))
    print(safe24_res["formatted"])

    print("\n=== [4/4] INTERLEAVED 3-ROUND POWER & SUSTAINED ROOFLINE ===")
    props = torch.cuda.get_device_properties(0)
    smi_specs = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    sp = [x.strip() for x in smi_specs.splitlines()[0].split(",")]
    max_sm_mhz = float(sp[4])
    gpu_specs = {
        "name": sp[0],
        "driver": sp[1],
        "sm_count": props.multi_processor_count,
        "l2_cache_mb": round(props.L2_cache_size / (1024 ** 2), 2),
        "power_limit_w": float(sp[2]),
        "power_max_w": float(sp[3]),
        "max_sm_clock_mhz": max_sm_mhz,
        "max_mem_clock_mhz": float(sp[5]),
        "peak_bf16_boost_tflops": round(props.multi_processor_count * 8192 * (max_sm_mhz * 1e6) / 1e12, 1),
    }
    power_res = run_interleaved_power_and_roofline(props, rounds=3, duration_s=1.5)

    return {
        "error_analysis": err_res,
        "verify_production": prod_res,
        "safe_24case": safe24_res,
        "gpu_specs": gpu_specs,
        "power_and_roofline": power_res,
    }


@app.function(image=image, gpu="B200", timeout=1200)
def remote_test_and_sass(warmup: int = 15, rep: int = 45) -> dict:
    """Run live B200 GPU test suite (incl. torch.compile(fullgraph=True)), refresh SASS/PTX, and refresh causal_fwd waterfall."""
    sys.path.insert(0, "/root/project")
    import importlib
    import inspect
    import statistics
    import subprocess
    import torch
    from bench.harness import (
        make_cudnn_provider,
        make_fa4_prepared_provider,
        make_tlx2610_prepared_provider,
        time_fn_cuda_events,
    )
    from bench.hw_attribution import capture_our_sass_stats
    from bench.reference import make_inputs
    from bench.targets_2610 import HEADS, HEADDIM, attention_flops
    from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd

    print("=== [1/3] RUNNING LIVE B200 TEST SUITE (tests/) ===")
    has_pytest = subprocess.run(["python3", "-c", "import pytest"], capture_output=True).returncode == 0
    if has_pytest:
        proc = subprocess.run(
            ["python3", "-m", "pytest", "-v", "/root/project/tests"],
            cwd="/root/project",
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pytest failed with exit code {proc.returncode}")
        test_summary = {"runner": "pytest", "passed": True}
    else:
        # Zero-dependency fallback runner executing all test_* cases directly
        import contextlib
        import re
        import types

        fake_pytest = types.ModuleType("pytest")

        class _Skip(Exception):
            pass

        def _skip(reason=""):
            raise _Skip(reason)

        @contextlib.contextmanager
        def _raises(exc_type, match=None):
            try:
                yield
            except exc_type as exc:
                if match and not re.search(match, str(exc)):
                    raise AssertionError(f"Expected match {match!r} in {str(exc)!r}")
            else:
                raise AssertionError(f"Did not raise {exc_type}")

        class _Mark:
            def skipif(self, cond, reason=""):
                def dec(fn):
                    return fn

                return dec

            def parametrize(self, names, argvalues):
                keys = [s.strip() for s in names.split(",")]

                def dec(fn):
                    fn._param_cases = (keys, argvalues)
                    return fn

                return dec

        fake_pytest.skip = _skip
        fake_pytest.raises = _raises
        fake_pytest.mark = _Mark()
        sys.modules["pytest"] = fake_pytest

        passed, skipped, failed = 0, 0, []
        for mod_name in ("tests.test_api_and_math", "tests.test_b200_kernels"):
            mod = importlib.import_module(mod_name)
            for fn_name, fn in inspect.getmembers(mod, inspect.isfunction):
                if not fn_name.startswith("test_"):
                    continue
                cases = getattr(fn, "_param_cases", None)
                invocations = cases[1] if cases else [()]
                for args in invocations:
                    if not isinstance(args, tuple):
                        args = (args,)
                    try:
                        fn(*args)
                        print(f"  PASS {mod_name}::{fn_name}{args if args else ''}")
                        passed += 1
                    except _Skip as sk:
                        print(f"  SKIP {mod_name}::{fn_name}: {sk}")
                        skipped += 1
                    except Exception as exc:
                        print(f"  FAIL {mod_name}::{fn_name}{args if args else ''}: {type(exc).__name__}: {exc}")
                        failed.append(f"{mod_name}::{fn_name}{args}: {type(exc).__name__}: {exc}")
        if failed:
            raise RuntimeError(f"{len(failed)} test(s) failed:\n" + "\n".join(failed))
        print(f"All {passed} tests PASSED ({skipped} skipped)!")
        test_summary = {"runner": "builtin", "passed": True, "num_passed": passed, "num_skipped": skipped}

    print("\n=== [2/3] CAPTURING LIVE B200 SASS/PTX (fma.rn.sat.f32 = 0 FMNMX) ===")
    sass_stats = capture_our_sass_stats()
    for k, v in sass_stats.items():
        sm = v.get("sass_mix", {})
        pm = v.get("ptx_mix", {})
        print(
            f"  {k:32s} | regs={v.get('n_regs')} spills={v.get('n_spills')} smem={v.get('shared_bytes')} "
            f"| sass={sm.get('total_sass_insns')} EX2={sm.get('MUFU_EX2')} FMNMX={sm.get('FMNMX')} "
            f"FFMA_SAT={sm.get('FFMA_SAT')} ptx_sat={pm.get('fma_sat_f32')} spills_ldst={sm.get('LDL_STL_SPILLS')}"
        )

    print("\n=== [3/3] INTERLEAVED 3-ROUND CAUSAL FORWARD WATERFALL (N=1K,4K,16K,32K) ===")
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    fa4 = make_fa4_prepared_provider()
    tlx2610 = make_tlx2610_prepared_provider()
    cudnn = make_cudnn_provider()
    waterfall = {}
    for N, B in [(1024, 32), (4096, 8), (16384, 2), (32768, 1)]:
        q, k, v, _ = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        variants = [
            ("cudnn", cudnn["prepare_fwd"](q, k, v, True)),
            ("fa4", fa4["prepare_fwd"](q, k, v, True)),
            ("tlx_2610", tlx2610["prepare_fwd"](q, k, v, True)),
            ("step1_2cta_fixed", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="2cta_kv4")[0]),
            ("step2_1cta_zigzag", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta")[0]),
            ("step3_1cta_clc_global", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta_clc", lpt_group_h_override=0)[0]),
            ("step4_1cta_clc_l2grp", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta_clc", lpt_group_h_override=None)[0]),
            ("step5_auto_final", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="auto")[0]),
            ("step6_auto_safe_cg", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="auto", check_gauge=True)[0]),
        ]
        per_round: dict[str, list[float]] = {name: [] for name, _ in variants}
        for r in range(3):
            order = variants[r:] + variants[:r]
            for name, fn in order:
                ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                per_round[name].append(ms)
        flops = attention_flops(B, N, HEADS, HEADDIM, True, "fwd")
        row = {}
        parts = [f"N={N:5d}:"]
        for name, _ in variants:
            med_ms = statistics.median(per_round[name])
            tf = (flops / (med_ms * 1e-3)) / 1e12
            row[name] = {"ms": med_ms, "tflops": tf, "rounds_ms": per_round[name]}
            parts.append(f"{name}={tf:.1f}")
        waterfall[f"N{N}"] = row
        print("  " + " | ".join(parts))
        del q, k, v
        torch.cuda.empty_cache()

    return {
        "tests": test_summary,
        "sass_ptx_attribution": sass_stats,
        "waterfall_causal_fwd": waterfall,
    }


@app.local_entrypoint()
def main(
    mode: str = "probe",
    providers: str = "fa4",
    seqlens: str = "",
    masks: str = "",
    directions: str = "",
    warmup: int = 20,
    rep: int = 60,
    perms: int = 6,
    ref_path: str = "third_party/tlx/tutorials/blackwell_fa_ws_pipelined_persistent.py",
    start_line: int = 1,
    end_line: int = 300,
    out_json: str = "",
):
    if mode == "probe":
        res = remote_probe.remote()
        print(json.dumps(res, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "profile":
        remote_profile.remote()
    elif mode == "verify_multiseed":
        res = remote_verify_multiseed_and_fallback.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "verify_production":
        res = remote_verify_production.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "ablations":
        res = remote_ablations.remote(warmup=warmup, rep=rep)
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "hw_attribution":
        res = remote_hw_attribution.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "ncu_capture":
        res = remote_ncu_capture.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "error_analysis":
        res = remote_error_analysis.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "train_validation":
        res = remote_train_validation.remote(num_steps=200)
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "longctx_train":
        res = remote_longctx_train.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "gqa_fix":
        res = remote_gqa_fix.remote(warmup=warmup, rep=rep)
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "train_fineweb":
        res = remote_train_fineweb.remote(num_steps=1500, batch_size=8, seqlen=2048)
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
    elif mode == "audit_verify":
        res = remote_audit_verify.remote(warmup=warmup, rep=rep, perms=min(perms, 3))
        (LOCAL_ROOT / "results_error_analysis.json").write_text(json.dumps(res["error_analysis"], indent=2))
        (LOCAL_ROOT / "results_production_verify.json").write_text(json.dumps(res["verify_production"], indent=2))
        (LOCAL_ROOT / "results_safe_24case.json").write_text(json.dumps(res["safe_24case"], indent=2))
        hw_path = LOCAL_ROOT / "results_hw_attribution.json"
        if hw_path.exists():
            hw_prev = json.loads(hw_path.read_text())
            hw_prev["gpu_specs"] = res["gpu_specs"]
            hw_prev["power_and_roofline"] = res["power_and_roofline"]
            hw_path.write_text(json.dumps(hw_prev, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
        print("Saved results_error_analysis.json, results_production_verify.json, results_safe_24case.json, and updated results_hw_attribution.json")
    elif mode == "test":
        res = remote_test_and_sass.remote(warmup=warmup, rep=rep)
        hw_path = LOCAL_ROOT / "results_hw_attribution.json"
        if hw_path.exists():
            hw_prev = json.loads(hw_path.read_text())
            hw_prev.setdefault("sass_ptx_attribution", {}).update(res["sass_ptx_attribution"])
            hw_path.write_text(json.dumps(hw_prev, indent=2))
        ab_path = LOCAL_ROOT / "results_ablations_and_gqa.json"
        if ab_path.exists():
            ab_prev = json.loads(ab_path.read_text())
            ab_prev["waterfall_causal_fwd"] = res["waterfall_causal_fwd"]
            ab_path.write_text(json.dumps(ab_prev, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
        print("All live B200 tests passed; updated SASS in results_hw_attribution.json and waterfall in results_ablations_and_gqa.json")
    elif mode == "diag_23":
        remote_diagnose_step2_3.remote()
    elif mode == "dump_refs":
        refs = remote_dump_refs.remote()
        ref_out_dir = LOCAL_ROOT / "tlx_refs"
        ref_out_dir.mkdir(exist_ok=True)
        for name, content in refs.items():
            (ref_out_dir / name).write_text(content)
            print(f"Saved {name} ({len(content)} bytes)")
    elif mode == "verify_fwd":
        s_list = [int(x.strip()) for x in seqlens.split(",") if x.strip()] or None
        rep_v = remote_verify_fwd.remote(seqlens=s_list)
        if out_json:
            Path(out_json).write_text(json.dumps(rep_v, indent=2))
    elif mode == "verify_and_bench_fwd":
        s_list = [int(x.strip()) for x in seqlens.split(",") if x.strip()] or None
        rep_v = remote_verify_fwd.remote(seqlens=s_list)
        all_ok = all(v["passed"] for v in rep_v.values())
        print(f"\nALL 12 FORWARD CASES PASSED: {all_ok}\n")
        if all_ok:
            p_list = [x.strip() for x in providers.split(",") if x.strip()]
            report = remote_bench.remote(
                provider_names=p_list,
                seqlens=s_list,
                masks=None,
                directions=["fwd"],
                warmup=warmup,
                rep=rep,
                permutations_count=perms,
            )
            print(report["formatted"])
            if out_json:
                Path(out_json).write_text(json.dumps({"verify": rep_v, "bench": report}, indent=2))
    elif mode == "verify_all":
        s_list = [int(x.strip()) for x in seqlens.split(",") if x.strip()] or None
        m_list = (
            [x.strip().lower() in ("1", "true", "causal") for x in masks.split(",") if x.strip()]
            or None
        )
        rep_v = remote_verify_all.remote(seqlens=s_list, masks=m_list)
        all_ok = all(v["passed"] for v in rep_v.values())
        print(f"\nALL VERIFY CASES PASSED: {all_ok}\n")
        if out_json:
            Path(out_json).write_text(json.dumps(rep_v, indent=2))
    elif mode == "verify_and_bench_all":
        s_list = [int(x.strip()) for x in seqlens.split(",") if x.strip()] or None
        m_list = (
            [x.strip().lower() in ("1", "true", "causal") for x in masks.split(",") if x.strip()]
            or None
        )
        d_list = [x.strip() for x in directions.split(",") if x.strip()] or None
        rep_v = remote_verify_all.remote(seqlens=s_list, masks=m_list)
        all_ok = all(v["passed"] for v in rep_v.values())
        print(f"\nALL VERIFY CASES PASSED: {all_ok}\n")
        if all_ok:
            p_list = [x.strip() for x in providers.split(",") if x.strip()]
            report = remote_bench.remote(
                provider_names=p_list,
                seqlens=s_list,
                masks=m_list,
                directions=d_list,
                warmup=warmup,
                rep=rep,
                permutations_count=perms,
            )
            print(report["formatted"])
            if out_json:
                Path(out_json).write_text(json.dumps({"verify": rep_v, "bench": report}, indent=2))
    elif mode == "bench":
        p_list = [x.strip() for x in providers.split(",") if x.strip()]
        s_list = [int(x.strip()) for x in seqlens.split(",") if x.strip()] or None
        m_list = (
            [x.strip().lower() in ("1", "true", "causal") for x in masks.split(",") if x.strip()]
            or None
        )
        d_list = [x.strip() for x in directions.split(",") if x.strip()] or None
        report = remote_bench.remote(
            provider_names=p_list,
            seqlens=s_list,
            masks=m_list,
            directions=d_list,
            warmup=warmup,
            rep=rep,
            permutations_count=perms,
        )
        print(report["formatted"])
        if out_json:
            Path(out_json).write_text(json.dumps(report, indent=2))
    else:
        raise ValueError(f"Unknown mode: {mode}")
