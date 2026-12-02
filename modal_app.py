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
            ms_dvres = time_fn_cuda_events(
                lambda: _bwd_prefix_dv_residual_bshd[(B * HEADS,)](
                    q, k, do, do_scaled, inv_l, dv, scale,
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
        make_fa4_provider,
        make_our_tlx_provider,
        make_sdpa_provider,
        make_tlx2610_provider,
        run_24case_benchmark,
    )

    registry = {
        "fa4": make_fa4_provider,
        "tlx_2610": make_tlx2610_provider,
        "our_tlx": lambda: make_our_tlx_provider("our_tlx", mode="auto", bwd_sched="auto"),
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
