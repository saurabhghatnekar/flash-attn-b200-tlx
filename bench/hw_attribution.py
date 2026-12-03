"""Hardware-Counter Attribution, SASS/PTX Instruction-Mix, Roofline & Power Efficiency on B200.

Captures:
1. Compiler metadata (n_regs, n_spills, shared_bytes, stack_frame) + exact SASS & PTX instruction-mix
   (`cuobjdump --dump-sass` on compiled cubins) comparing:
   - our_tlx 1-CTA CLC causal fwd
   - our_tlx 2-CTA dense/causal fwd
   - our_tlx 2-CTA causal/dense bwd (PRENORMALIZED_DO=True, direct BF16 dQ)
   - tlx_2610 causal fwd & causal bwd (live compiled cubins)
2. Nsight Compute (`ncu`) PMU hardware counter probe (runs real `ncu` if container permits PMU access,
   explicitly reports exact `ncu` status/error if virtualized container restricts hardware PMU counters).
3. Live `nvidia-smi` power/SM-clock/temperature telemetry during sustained execution of
   `our_tlx`, `fa4`, `tlx_2610`, and `cudnn` -> computes sustained BF16 roofline % and `TFLOP/s per Watt`.
4. Exact L2 working-set footprint model for L2-grouped CLC vs Global LPT at N=1K..16K.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from bench.harness import (
    make_cudnn_provider,
    make_fa4_prepared_provider,
    make_our_tlx_prepared_provider,
    make_tlx2610_prepared_provider,
    time_fn_cuda_events,
)
from bench.reference import make_inputs
from bench.targets_2610 import HEADS, HEADDIM, attention_flops
from kernels.flash_tlx_bwd import _bwd_2cta_unified_kernel
from kernels.flash_tlx_fwd import (
    _ensure_allocator,
    _fwd_1cta_causal_persistent_kernel,
    _fwd_2cta_persistent_kernel,
    _make_bshd_desc,
    flash_tlx_fwd,
)


def _analyze_sass(sass_text: str) -> dict:
    """Count key Blackwell (sm_100a) SASS instruction families from cuobjdump output."""
    opcodes = Counter()
    total_insns = 0
    for line in sass_text.splitlines():
        # Match SASS lines like:  /*00a0*/   MUFU.EX2 R4, R4 ;  or  /*00a0*/  @P0 HFMA2 ...
        m = re.match(r"\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)", line)
        if not m:
            continue
        op = m.group(1)
        opcodes[op] += 1
        total_insns += 1

    def _sum_prefix(prefixes: tuple[str, ...]) -> int:
        return sum(cnt for op, cnt in opcodes.items() if any(op.startswith(p) for p in prefixes))

    return {
        "total_sass_insns": total_insns,
        "MUFU_EX2": sum(cnt for op, cnt in opcodes.items() if "MUFU.EX2" in op),
        "MUFU_ALL": _sum_prefix(("MUFU.",)),
        "UTCQMMA_tcgen05": _sum_prefix(("UTCHMMA", "UTCQMMA", "UMMA", "UTCOMMA")),
        "UTMALDG_TMA_LOAD": _sum_prefix(("UTMALDG",)),
        "UTMASTG_TMA_STORE": _sum_prefix(("UTMASTG",)),
        "UTMAREDG_TMA_REDUCE": _sum_prefix(("UTMAREDG",)),
        "HFMA2_HADD2_HMUL2_BF16": _sum_prefix(("HFMA2", "HADD2", "HMUL2", "HSET2", "HMN2", "HMX2")),
        "FFMA_FADD_FMUL_FP32": _sum_prefix(("FFMA", "FADD", "FMUL", "FMNMX")),
        "FMNMX": _sum_prefix(("FMNMX",)),
        "FFMA_SAT": sum(cnt for op, cnt in opcodes.items() if "FFMA" in op and ".SAT" in op),
        "LDL_STL_SPILLS": _sum_prefix(("LDL", "STL")),
        "UTCMMA_LD_ST_TMEM": _sum_prefix(("UTLD", "UTST", "TTLD", "TTST", "TCGEN05")),
        "BAR_SYNC_MBAR": _sum_prefix(("BAR", "MBAR", "ARRIVE", "ELECT", "SYNCS")),
        "top20_opcodes": opcodes.most_common(20),
    }


def _analyze_ptx(ptx_text: str) -> dict:
    """Count key PTX instruction families in compiled Triton TLX kernels."""
    patterns = {
        "ex2_approx": r"\bex2\.approx\b",
        "fma_bf16x2": r"\bfma\.rn(?:\.relu)?\.bf16x2\b",
        "add_bf16x2": r"\badd\.rn\.bf16x2\b",
        "mul_bf16x2": r"\bmul\.rn\.bf16x2\b",
        "fma_f32x2": r"\bfma\.rn\.f32x2\b",
        "fma_sat_f32": r"\bfma\.rn\.sat\.f32\b",
        "tcgen05_mma": r"\btcgen05\.mma\b",
        "tcgen05_ld": r"\btcgen05\.ld\b",
        "tcgen05_st": r"\btcgen05\.st\b",
        "cp_async_bulk_tensor": r"\bcp\.async\.bulk\.tensor\b",
        "cp_reduce_async_bulk_tensor": r"\bcp\.reduce\.async\.bulk\.tensor\b",
        "clusterlaunchcontrol": r"\bclusterlaunchcontrol\b",
        "ld_local_st_local": r"\b(?:ld|st)\.local\b",
    }
    return {k: len(re.findall(pat, ptx_text)) for k, pat in patterns.items()}


def _dump_compiled_kernel_stats(name: str, compiled) -> dict:
    entry: dict = {
        "name": name,
        "n_regs": getattr(compiled, "n_regs", None),
        "n_spills": getattr(compiled, "n_spills", None),
        "shared_bytes": getattr(compiled.metadata, "shared", None) if hasattr(compiled, "metadata") else None,
        "num_warps": getattr(compiled.metadata, "num_warps", None) if hasattr(compiled, "metadata") else None,
    }
    asm = getattr(compiled, "asm", {}) or {}
    if "ptx" in asm:
        entry["ptx_mix"] = _analyze_ptx(asm["ptx"])
    if "cubin" in asm and shutil.which("cuobjdump"):
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(asm["cubin"])
            cubin_path = f.name
        try:
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", cubin_path], text=True, stderr=subprocess.STDOUT)
            entry["sass_mix"] = _analyze_sass(sass)
        except Exception as e:
            entry["sass_error"] = str(e)
        finally:
            Path(cubin_path).unlink(missing_ok=True)
    return entry


def _sample_power_and_perf(fn, flops: float, duration_s: float = 2.0) -> dict:
    """Run `fn` continuously for `duration_s` seconds while sampling nvidia-smi power & clocks at 20 Hz."""
    for _ in range(15):
        fn()
    torch.cuda.synchronize()

    samples_w: list[float] = []
    samples_clk: list[float] = []
    samples_temp: list[float] = []
    stop_evt = threading.Event()

    def _poller():
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=power.draw,clocks.current.sm,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                samples_w.append(float(parts[0]))
                samples_clk.append(float(parts[1]))
                samples_temp.append(float(parts[2]))
            except Exception:
                pass
            time.sleep(0.05)

    t = threading.Thread(target=_poller, daemon=True)
    t.start()
    iters = 0
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    while time.perf_counter() - t0 < duration_s:
        for _ in range(10):
            fn()
            iters += 1
        torch.cuda.synchronize()
    ev1.record()
    torch.cuda.synchronize()
    stop_evt.set()
    t.join(timeout=1.0)

    total_ms = ev0.elapsed_time(ev1)
    ms_per_iter = total_ms / max(iters, 1)
    tflops = (flops / (ms_per_iter * 1e-3)) / 1e12
    mean_w = sum(samples_w) / max(len(samples_w), 1) if samples_w else 0.0
    mean_clk = sum(samples_clk) / max(len(samples_clk), 1) if samples_clk else 0.0
    mean_temp = sum(samples_temp) / max(len(samples_temp), 1) if samples_temp else 0.0
    return {
        "iters": iters,
        "ms_per_iter": ms_per_iter,
        "sustained_tflops": tflops,
        "mean_power_w": mean_w,
        "max_power_w": max(samples_w) if samples_w else 0.0,
        "tflops_per_watt": (tflops / mean_w) if mean_w > 0 else 0.0,
        "mean_sm_clock_mhz": mean_clk,
        "mean_temp_c": mean_temp,
        "num_power_samples": len(samples_w),
    }


def _probe_ncu() -> dict:
    """Check whether Nsight Compute (`ncu`) is installed and has PMU hardware counter permissions."""
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        return {"available": False, "reason": "ncu binary not installed in container"}
    probe_script = (
        "import torch; x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16); "
        "y = x @ x; torch.cuda.synchronize()"
    )
    try:
        proc = subprocess.run(
            [
                ncu_bin,
                "--metrics",
                "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct",
                "--csv",
                "python3",
                "-c",
                probe_script,
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        ok = proc.returncode == 0 and "ERR_NVGPUCTRPERM" not in (proc.stdout + proc.stderr)
        return {
            "available": ok,
            "ncu_bin": ncu_bin,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-1200:],
            "stderr_tail": proc.stderr[-1200:],
        }
    except Exception as e:
        return {"available": False, "ncu_bin": ncu_bin, "error": str(e)}


def _run_ncu_comparison() -> dict:
    """Run real `ncu` PMU counter capture on our_tlx (L2-grp vs global LPT) vs tlx_2610 vs FA4 if permitted."""
    metrics = ",".join(
        [
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
            "lts__t_sector_hit_rate.pct",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
        ]
    )
    results = {}
    targets = [
        (
            "our_tlx_N1024_causal_fwd_l2grp",
            "import sys; sys.path.insert(0, '/root/project'); import torch; "
            "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd; "
            "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
            "fn,_,_,_ = prepare_flash_tlx_fwd(q,k,v,causal=True,mode='1cta_clc',lpt_group_h_override=64); "
            "fn(); torch.cuda.synchronize(); fn(); torch.cuda.synchronize()",
        ),
        (
            "our_tlx_N1024_causal_fwd_global_lpt",
            "import sys; sys.path.insert(0, '/root/project'); import torch; "
            "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd; "
            "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
            "fn,_,_,_ = prepare_flash_tlx_fwd(q,k,v,causal=True,mode='1cta_clc',lpt_group_h_override=0); "
            "fn(); torch.cuda.synchronize(); fn(); torch.cuda.synchronize()",
        ),
        (
            "fa4_N1024_causal_fwd",
            "import sys; sys.path.insert(0, '/root/project'); import torch; "
            "from bench.reference import make_inputs; from bench.harness import make_fa4_prepared_provider; "
            "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
            "fn = make_fa4_prepared_provider()['prepare_fwd'](q,k,v,True); "
            "fn(); torch.cuda.synchronize(); fn(); torch.cuda.synchronize()",
        ),
        (
            "our_tlx_N4096_causal_bwd",
            "import sys; sys.path.insert(0, '/root/project'); import torch; "
            "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import flash_tlx_fwd; "
            "from kernels.flash_tlx_bwd import prepare_flash_tlx_bwd; "
            "q,k,v,do = make_inputs(8,4096,16,128,seed=0,device='cuda'); o,inv_l = flash_tlx_fwd(q,k,v,causal=True); "
            "fn,_,_,_ = prepare_flash_tlx_bwd(q,k,v,o,do,inv_l,causal=True); "
            "fn(); torch.cuda.synchronize(); fn(); torch.cuda.synchronize()",
        ),
    ]
    for name, code in targets:
        try:
            proc = subprocess.run(
                ["ncu", "--launch-skip", "1", "--launch-count", "4", "--metrics", metrics, "--csv", "python3", "-c", code],
                capture_output=True,
                text=True,
                timeout=180,
            )
            results[name] = {"returncode": proc.returncode, "csv": proc.stdout[-4000:], "stderr": proc.stderr[-800:]}
        except Exception as e:
            results[name] = {"error": str(e)}
    return results


def capture_our_sass_stats() -> dict:
    """Compile our 6 Blackwell TLX kernels at N=4096 and capture exact SASS/PTX instruction mixes."""
    _ensure_allocator()
    out: dict = {}
    scale = 1.0 / math.sqrt(128)
    q, k, v, do = make_inputs(8, 4096, 16, 128, seed=0, device="cuda")
    o = torch.empty_like(q)
    inv_l = torch.empty((8, 16, 4096), device="cuda", dtype=torch.float32)
    fm = torch.zeros((8 * 16 + 1,), device="cuda", dtype=torch.int32)

    for cname, chk in (("our_1cta_clc_causal_fwd", False), ("our_1cta_clc_causal_fwd_safe", True)):
        c_k = _fwd_1cta_causal_persistent_kernel[(2048,)](
            scale, inv_l,
            _make_bshd_desc(q, [128, 128]), _make_bshd_desc(k, [128, 128]),
            _make_bshd_desc(v, [128, 128]), _make_bshd_desc(o, [128, 64]),
            fm if chk else inv_l, Z=8, H=16, N_CTX=4096, HEAD_DIM=128, NUM_BUFFERS_KV=4, LAYOUT_BSHD=True,
            DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=True, CHECK_GAUGE=chk,
            OVERLAP_SO_SQ=False, NO_PREFIX_EX2=False, AUX_REGS=24, USE_CLC_LPT=True,
            LPT_GROUP_H=16, EXACT_H_ONLY=False, GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096,
            STRICT_GAUGE=False, num_stages=1, num_warps=4,
        )
        out[cname] = _dump_compiled_kernel_stats(cname, c_k)

    c_2cta_dense = _fwd_2cta_persistent_kernel[(148,)](
        scale, inv_l,
        _make_bshd_desc(q, [128, 128]), _make_bshd_desc(k, [64, 128]),
        _make_bshd_desc(v, [128, 64]), _make_bshd_desc(o, [128, 128]),
        inv_l, Z=8, H=16, N_CTX=4096, HEAD_DIM=128, NUM_BUFFERS_KV=3, CAUSAL=False,
        LAYOUT_BSHD=True, DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=False,
        CHECK_GAUGE=False, NO_PREFIX_EX2=False, AUX_REGS=24, SWAP_Q1_V0=True,
        GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096, STRICT_GAUGE=False,
        num_stages=1, num_warps=4, ctas_per_cga=(2, 1, 1),
    )
    out["our_2cta_dense_fwd"] = _dump_compiled_kernel_stats("our_2cta_dense_fwd", c_2cta_dense)

    do_s = torch.empty_like(do)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    delta = torch.empty((8, 16, 4096), device="cuda", dtype=torch.float32)
    qt, kt, vt, dst, dqt, dkt, dvt = [t.transpose(1, 2) for t in (q, k, v, do_s, dq, dk, dv)]
    sh = [8, 16, 4096, 128]
    for c_flag, clp, bname, smode in (
        (False, False, "our_2cta_dense_bwd", 1),
        (True, False, "our_2cta_causal_bwd", 2),
        (True, True, "our_2cta_causal_bwd_safe", 2),
    ):
        cb = _bwd_2cta_unified_kernel[(148,)](
            TensorDescriptor(qt, sh, qt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(kt, sh, kt.stride(), [1, 1, 128, 128]),
            TensorDescriptor(vt, sh, vt.stride(), [1, 1, 128, 128]),
            scale,
            TensorDescriptor(dst, sh, dst.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dqt, [8, 16, 2, 4096, 64], [dqt.stride(0), dqt.stride(1), 64, dqt.stride(2), 1], [1, 1, 2, 64, 32]),
            TensorDescriptor(dkt, sh, dkt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dvt, sh, dvt.stride(), [1, 1, 128, 64]),
            delta,
            TensorDescriptor(kt, sh, kt.stride(), [1, 1, 256, 64]),
            TensorDescriptor(qt, sh, qt.stride(), [1, 1, 64, 128]),
            TensorDescriptor(dst, sh, dst.stride(), [1, 1, 64, 128]),
            H=16, Z=8, N_CTX=4096, CAUSAL=c_flag, SCHED_MODE=smode, EPILOGUE_SUBTILE=4, DQ_STAGE_COUNT=2,
            GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096, CLAMP_EXP=clp,
            num_warps=8, num_stages=1, ctas_per_cga=(2, 1, 1),
        )
        out[bname] = _dump_compiled_kernel_stats(bname, cb)
    torch.cuda.synchronize()
    return out


def run_hw_attribution() -> dict:
    _ensure_allocator()
    report: dict = {
        "gpu_specs": {},
        "sass_ptx_attribution": {},
        "l2_working_set_model": {},
        "ncu_probe": {},
        "power_and_roofline": {},
    }

    # 1. GPU specs & peak BF16 Tensor Core roofline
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
    # NVIDIA B200 sm_100a: 148 SMs, 5th-gen Tensor Core tcgen05 dense BF16 = 4096 FMA/cycle/SM = 8192 FLOP/cycle/SM
    # Peak dense BF16 TFLOP/s = SM_count * 8192 * max_sm_clock_Hz / 1e12 (~2,382 TFLOP/s boost @ 1.965 GHz; ~1,700 sustained @ ~1.40 GHz)
    peak_bf16_at_boost_tflops = props.multi_processor_count * 8192 * (max_sm_mhz * 1e6) / 1e12
    report["gpu_specs"] = {
        "name": sp[0],
        "driver": sp[1],
        "sm_count": props.multi_processor_count,
        "l2_cache_mb": round(props.L2_cache_size / (1024 ** 2), 2),
        "power_limit_w": float(sp[2]),
        "power_max_w": float(sp[3]),
        "max_sm_clock_mhz": max_sm_mhz,
        "max_mem_clock_mhz": float(sp[5]),
        "peak_bf16_boost_tflops": round(peak_bf16_at_boost_tflops, 1),
    }
    print("=== 1. GPU SPECS ===", report["gpu_specs"])

    # 2. SASS & PTX Instruction-Mix Attribution (our_tlx vs tlx_2610)
    print("\n=== 2. COMPILER METADATA & SASS/PTX INSTRUCTION-MIX ATTRIBUTION ===")
    scale = 1.0 / math.sqrt(128)

    # (a) our_tlx 1-CTA CLC causal fwd (N=4096, B=8, H=16)
    q, k, v, do = make_inputs(8, 4096, 16, 128, seed=0, device="cuda")
    o = torch.empty_like(q)
    inv_l = torch.empty((8, 16, 4096), device="cuda", dtype=torch.float32)
    c_1cta_clc = _fwd_1cta_causal_persistent_kernel[(2048,)](
        scale, inv_l,
        _make_bshd_desc(q, [128, 128]), _make_bshd_desc(k, [128, 128]),
        _make_bshd_desc(v, [128, 128]), _make_bshd_desc(o, [128, 64]),
        inv_l, Z=8, H=16, N_CTX=4096, HEAD_DIM=128, NUM_BUFFERS_KV=4, LAYOUT_BSHD=True,
        DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=True, CHECK_GAUGE=False,
        OVERLAP_SO_SQ=False, NO_PREFIX_EX2=False, AUX_REGS=24, USE_CLC_LPT=True,
        LPT_GROUP_H=16, EXACT_H_ONLY=False, GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096,
        num_stages=1, num_warps=4,
    )
    report["sass_ptx_attribution"]["our_1cta_clc_causal_fwd"] = _dump_compiled_kernel_stats(
        "our_1cta_clc_causal_fwd", c_1cta_clc
    )

    # (b) our_tlx 1-CTA CLC causal fwd WITH CHECK_GAUGE=True
    fm = torch.zeros((8 * 16 + 1,), device="cuda", dtype=torch.int32)
    c_1cta_clc_safe = _fwd_1cta_causal_persistent_kernel[(2048,)](
        scale, inv_l,
        _make_bshd_desc(q, [128, 128]), _make_bshd_desc(k, [128, 128]),
        _make_bshd_desc(v, [128, 128]), _make_bshd_desc(o, [128, 64]),
        fm, Z=8, H=16, N_CTX=4096, HEAD_DIM=128, NUM_BUFFERS_KV=4, LAYOUT_BSHD=True,
        DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=True, CHECK_GAUGE=True,
        OVERLAP_SO_SQ=False, NO_PREFIX_EX2=False, AUX_REGS=24, USE_CLC_LPT=True,
        LPT_GROUP_H=16, EXACT_H_ONLY=False, GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096,
        num_stages=1, num_warps=4,
    )
    report["sass_ptx_attribution"]["our_1cta_clc_causal_fwd_safe"] = _dump_compiled_kernel_stats(
        "our_1cta_clc_causal_fwd_safe", c_1cta_clc_safe
    )

    # (c) our_tlx 2-CTA dense fwd (N=4096) & 2-CTA causal fwd (N=32768)
    c_2cta_dense = _fwd_2cta_persistent_kernel[(148,)](
        scale, inv_l,
        _make_bshd_desc(q, [128, 128]), _make_bshd_desc(k, [64, 128]),
        _make_bshd_desc(v, [128, 64]), _make_bshd_desc(o, [128, 128]),
        inv_l, Z=8, H=16, N_CTX=4096, HEAD_DIM=128, NUM_BUFFERS_KV=3, CAUSAL=False,
        LAYOUT_BSHD=True, DENSE_REGS=176, USE_DUAL_SUM=True, O_HALF_SMEM=False,
        CHECK_GAUGE=False, NO_PREFIX_EX2=False, AUX_REGS=24, SWAP_Q1_V0=True,
        GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096,
        num_stages=1, num_warps=4, ctas_per_cga=(2, 1, 1),
    )
    report["sass_ptx_attribution"]["our_2cta_dense_fwd"] = _dump_compiled_kernel_stats(
        "our_2cta_dense_fwd", c_2cta_dense
    )

    # (d) our_tlx 2-CTA causal bwd & dense bwd (N=4096)
    do_s = torch.empty_like(do)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    delta = torch.empty((8, 16, 4096), device="cuda", dtype=torch.float32)
    qt, kt, vt, dst, dqt, dkt, dvt = [t.transpose(1, 2) for t in (q, k, v, do_s, dq, dk, dv)]
    sh = [8, 16, 4096, 128]
    for c_flag, bname, smode in ((True, "our_2cta_causal_bwd", 2), (False, "our_2cta_dense_bwd", 1)):
        cb = _bwd_2cta_unified_kernel[(148,)](
            TensorDescriptor(qt, sh, qt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(kt, sh, kt.stride(), [1, 1, 128, 128]),
            TensorDescriptor(vt, sh, vt.stride(), [1, 1, 128, 128]),
            scale,
            TensorDescriptor(dst, sh, dst.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dqt, [8, 16, 2, 4096, 64], [dqt.stride(0), dqt.stride(1), 64, dqt.stride(2), 1], [1, 1, 2, 64, 32]),
            TensorDescriptor(dkt, sh, dkt.stride(), [1, 1, 128, 64]),
            TensorDescriptor(dvt, sh, dvt.stride(), [1, 1, 128, 64]),
            delta,
            TensorDescriptor(kt, sh, kt.stride(), [1, 1, 256, 64]),
            TensorDescriptor(qt, sh, qt.stride(), [1, 1, 64, 128]),
            TensorDescriptor(dst, sh, dst.stride(), [1, 1, 64, 128]),
            H=16, Z=8, N_CTX=4096, CAUSAL=c_flag, SCHED_MODE=smode, EPILOGUE_SUBTILE=4, DQ_STAGE_COUNT=2,
            GQA_RATIO=1, HAS_TAIL_MASK=False, ACTUAL_N=4096,
            num_warps=8, num_stages=1, ctas_per_cga=(2, 1, 1),
        )
        report["sass_ptx_attribution"][bname] = _dump_compiled_kernel_stats(bname, cb)

    # (e) tlx_2610 causal fwd & causal bwd compiled kernels for side-by-side SASS comparison!
    try:
        import sys
        ref_dir = "/opt/fbtriton/third_party/tlx/tutorials"
        if ref_dir not in sys.path:
            sys.path.insert(0, ref_dir)
        import blackwell_fa_ws_pipelined_persistent as tlx2610

        # Compile tlx_2610 causal fwd & bwd at N=4096 and pull from cache
        tlx_p = make_tlx2610_prepared_provider()
        tlx_p["prepare_fwd"](q, k, v, True)()
        tlx_p["prepare_bwd"](q, k, v, do, True)()
        torch.cuda.synchronize()
        for cname, kfn in (
            ("tlx2610_fwd_cached", tlx2610._attn_fwd_ws_kernel),
            ("tlx2610_bwd_cached", getattr(tlx2610._attn_bwd_ws, "fn", tlx2610._attn_bwd_ws)),
        ):
            cache = getattr(kfn, "cache", {})
            # Flatten device cache dict
            found = None
            for _, sub in cache.items():
                if isinstance(sub, dict) and sub:
                    found = next(iter(sub.values()))
                    break
            if found is not None:
                report["sass_ptx_attribution"][cname] = _dump_compiled_kernel_stats(cname, found)
    except Exception as e:
        report["sass_ptx_attribution"]["tlx2610_error"] = str(e)

    for kname, v in report["sass_ptx_attribution"].items():
        if not isinstance(v, dict) or "sass_mix" not in v:
            print(f"  {kname}: {v}")
            continue
        sm = v["sass_mix"]
        print(
            f"  {kname:30s} | regs={v['n_regs']:3} spills={v['n_spills']:2} smem={v['shared_bytes']:6} | "
            f"SASS={sm['total_sass_insns']:4} MUFU.EX2={sm['MUFU_EX2']:3} BF16x2={sm['HFMA2_HADD2_HMUL2_BF16']:3} "
            f"UMMA={sm['UTCQMMA_tcgen05']:2} TMA_LD/ST/RED={sm['UTMALDG_TMA_LOAD']}/{sm['UTMASTG_TMA_STORE']}/{sm['UTMAREDG_TMA_REDUCE']} "
            f"LDL/STL={sm['LDL_STL_SPILLS']}"
        )
    del q, k, v, do, o, inv_l, do_s, dq, dk, dv, delta
    torch.cuda.empty_cache()

    # 3. L2 Working-Set Analytical Model + Controlled L2 Hit-Rate Sweep at N=1024
    print("\n=== 3. L2 WORKING-SET ANALYSIS (B200 L2 = %.1f MB) ===" % report["gpu_specs"]["l2_cache_mb"])
    l2_mb = report["gpu_specs"]["l2_cache_mb"]
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    q1k, k1k, v1k, _ = make_inputs(32, 1024, 16, 128, seed=0, device="cuda")
    from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd

    l2_sweep = {}
    for grp in (0, 512, 256, 128, 64, 32, 16, 8):
        eff_heads = 512 if grp == 0 else grp
        kv_ws_mb = eff_heads * 2 * 1024 * 128 * 2 / (1024 ** 2)  # K+V BF16 working set
        fn, _, _, _ = prepare_flash_tlx_fwd(q1k, k1k, v1k, causal=True, mode="1cta_clc", lpt_group_h_override=grp)
        ms = time_fn_cuda_events(fn, warmup=15, rep=60, l2_flush_buf=l2_buf)
        tf = (attention_flops(32, 1024, 16, 128, True, "fwd") / (ms * 1e-3)) / 1e12
        l2_sweep[f"grp_{grp}"] = {
            "lpt_group_h": grp,
            "active_heads": eff_heads,
            "kv_working_set_mb": round(kv_ws_mb, 1),
            "fits_in_l2": kv_ws_mb <= l2_mb * 0.75,
            "ms": ms,
            "tflops": tf,
        }
        print(
            f"  N=1024 LPT_GROUP_H={grp:3d} (active={eff_heads:3d} heads, K+V={kv_ws_mb:5.1f} MB, "
            f"fits_L2={str(kv_ws_mb <= l2_mb * 0.75):5s}): {tf:6.1f} TFLOP/s ({ms*1e3:5.1f} us)"
        )
    report["l2_working_set_model"]["N1024_sweep"] = l2_sweep
    del q1k, k1k, v1k
    torch.cuda.empty_cache()

    # 4. Nsight Compute (ncu) PMU Probe
    print("\n=== 4. NSIGHT COMPUTE (ncu) PMU COUNTER PROBE ===")
    ncu_probe = _probe_ncu()
    report["ncu_probe"] = ncu_probe
    print(f"  ncu available: {ncu_probe.get('available')} (reason/rc: {ncu_probe.get('reason', ncu_probe.get('returncode'))})")
    if ncu_probe.get("available"):
        print("  Running full ncu PMU counter attribution...")
        report["ncu_counters"] = _run_ncu_comparison()

    # 5. Live Power Efficiency (TFLOP/s/W) & Sustained Roofline % (Interleaved 3 Rounds)
    print("\n=== 5. SUSTAINED ROOFLINE & LIVE POWER EFFICIENCY (INTERLEAVED 3 ROUNDS) ===")
    report["power_and_roofline"] = run_interleaved_power_and_roofline(props)

    return report


def run_interleaved_power_and_roofline(props=None, rounds: int = 3, duration_s: float = 1.5) -> dict:
    """Measure sustained roofline & live 20 Hz power interleaved across providers to eliminate thermal drift."""
    import statistics

    if props is None:
        props = torch.cuda.get_device_properties(0)
    fa4 = make_fa4_prepared_provider()
    tlx2610 = make_tlx2610_prepared_provider()
    cudnn = make_cudnn_provider()
    our_p = make_our_tlx_prepared_provider()
    prov_map = {"our_tlx": our_p, "fa4": fa4, "tlx_2610": tlx2610, "cudnn": cudnn}
    orders = [
        ["our_tlx", "fa4", "tlx_2610", "cudnn"],
        ["cudnn", "tlx_2610", "fa4", "our_tlx"],
        ["fa4", "our_tlx", "cudnn", "tlx_2610"],
    ]

    out: dict = {}
    for N_p, B_p, causal, direction in [
        (4096, 8, True, "fwd"),
        (4096, 8, True, "bwd"),
        (16384, 2, False, "fwd"),
        (16384, 2, True, "bwd"),
    ]:
        q, k, v, do = make_inputs(B_p, N_p, HEADS, HEADDIM, seed=0, device="cuda")
        fl = attention_flops(B_p, N_p, HEADS, HEADDIM, causal, direction)
        mask_name = "causal" if causal else "dense"
        case_key = f"N{N_p}_{mask_name}_{direction}"

        fns = {}
        for pname, prov in prov_map.items():
            try:
                fns[pname] = (
                    prov["prepare_fwd"](q, k, v, causal)
                    if direction == "fwd"
                    else prov["prepare_bwd"](q, k, v, do, causal)
                )
            except Exception as e:
                fns[pname] = e

        per_p: dict[str, list[dict]] = {pname: [] for pname in prov_map}
        for r_i in range(rounds):
            for pname in orders[r_i % len(orders)]:
                fn = fns[pname]
                if isinstance(fn, Exception):
                    continue
                try:
                    per_p[pname].append(_sample_power_and_perf(fn, fl, duration_s=duration_s))
                except Exception as e:
                    fns[pname] = e

        row = {}
        for pname in ("our_tlx", "fa4", "tlx_2610", "cudnn"):
            runs = per_p[pname]
            if not runs:
                err = fns[pname]
                row[pname] = {"error": f"{type(err).__name__}: {err}"}
                continue
            med_ms = statistics.median(r["ms_per_iter"] for r in runs)
            med_tf = (fl / (med_ms * 1e-3)) / 1e12
            med_w = statistics.median(r["mean_power_w"] for r in runs)
            med_clk = statistics.median(r["mean_sm_clock_mhz"] for r in runs)
            med_temp = statistics.median(r["mean_temp_c"] for r in runs)
            peak_at_clk = props.multi_processor_count * 8192 * (med_clk * 1e6) / 1e12
            stat = {
                "rounds": len(runs),
                "iters": sum(r["iters"] for r in runs),
                "ms_per_iter": med_ms,
                "sustained_tflops": med_tf,
                "mean_power_w": med_w,
                "round_power_w": [round(r["mean_power_w"], 1) for r in runs],
                "max_power_w": max(r["max_power_w"] for r in runs),
                "tflops_per_watt": (med_tf / med_w) if med_w > 0 else 0.0,
                "mean_sm_clock_mhz": med_clk,
                "mean_temp_c": med_temp,
                "num_power_samples": sum(r["num_power_samples"] for r in runs),
                "peak_bf16_at_obs_clk_tflops": round(peak_at_clk, 1),
                "pct_peak_at_obs_clk": round(100.0 * med_tf / max(peak_at_clk, 1.0), 1),
                "interleaved": True,
            }
            row[pname] = stat
            print(
                f"  {case_key:18s} | {pname:8s}: {stat['sustained_tflops']:6.1f} TFLOP/s "
                f"({stat['pct_peak_at_obs_clk']:4.1f}% of {peak_at_clk:.0f} TF @ {stat['mean_sm_clock_mhz']:.0f} MHz) | "
                f"{stat['mean_power_w']:5.1f} W (rounds={stat['round_power_w']}) -> {stat['tflops_per_watt']:.3f} TF/W"
            )
        out[case_key] = row
        del q, k, v, do
        torch.cuda.empty_cache()

    return out
