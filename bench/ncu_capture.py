"""Real NVIDIA Nsight Compute (`ncu --clock-control none`) PMU Hardware-Counter Capture on B200.

Also fixes `tlx_2610` cubin SASS extraction (`UTCHMMA` / `MUFU.EX2` / `HFMA2` / `LDL`/`STL`) so we
have an exact side-by-side SASS + live PMU hardware-counter comparison of:
  - our_tlx N=1024 causal_fwd (LPT_GROUP_H=64 L2-grouped vs LPT_GROUP_H=0 global LPT)
  - our_tlx vs FA4 vs tlx_2610 vs cuDNN at N=4096 causal_fwd & N=4096 causal_bwd
"""

from __future__ import annotations

import csv
import io
import math
import subprocess
import sys

import torch

from bench.hw_attribution import _dump_compiled_kernel_stats
from bench.reference import make_inputs
from kernels.flash_tlx_fwd import _ensure_allocator


def _parse_ncu_csv(csv_text: str) -> list[dict]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return []
    # Find header line starting with "ID"
    hdr_idx = -1
    for i, ln in enumerate(lines):
        if ln.startswith('"ID"') or ln.startswith("ID,"):
            hdr_idx = i
            break
    if hdr_idx < 0:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[hdr_idx:])))
    by_kernel: dict[tuple[str, str], dict] = {}
    for row in reader:
        kid = row.get("ID", "")
        kname = row.get("Kernel Name", "")
        key = (kid, kname)
        if key not in by_kernel:
            by_kernel[key] = {"id": kid, "kernel_name": kname[:120], "metrics": {}}
        mname = row.get("Metric Name", "")
        mval = row.get("Metric Value", "")
        munit = row.get("Metric Unit", "")
        if mname:
            by_kernel[key]["metrics"][mname] = {"value": mval, "unit": munit}
    return list(by_kernel.values())


def _run_ncu_target(code: str, launch_skip: int = 1, launch_count: int = 6) -> dict:
    # Request core Blackwell SM / Tensor / SFU / L2 / DRAM / Occupancy metrics
    metrics = ",".join(
        [
            "gpu__time_duration.sum",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
            "lts__t_sector_hit_rate.pct",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
            "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
        ]
    )
    cmd = [
        "ncu",
        "--clock-control",
        "none",
        "--launch-skip",
        str(launch_skip),
        "--launch-count",
        str(launch_count),
        "--metrics",
        metrics,
        "--csv",
        "python3",
        "-c",
        code,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    parsed = _parse_ncu_csv(proc.stdout)
    return {
        "returncode": proc.returncode,
        "kernels": parsed,
        "stdout_tail": proc.stdout[-1500:] if not parsed else "",
        "stderr_tail": proc.stderr[-800:] if proc.returncode != 0 else "",
    }


def _extract_tlx2610_sass() -> dict:
    """Compile tlx_2610 causal fwd & causal bwd at N=4096 and dump SASS/PTX from Triton cache."""
    _ensure_allocator()
    ref_dir = "/opt/fbtriton/third_party/tlx/tutorials"
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import blackwell_fa_ws_pipelined_persistent as tlx2610
    from bench.harness import make_tlx2610_prepared_provider

    q, k, v, do = make_inputs(8, 4096, 16, 128, seed=0, device="cuda")
    p = make_tlx2610_prepared_provider()
    p["prepare_fwd"](q, k, v, True)()
    p["prepare_bwd"](q, k, v, do, True)()
    torch.cuda.synchronize()

    out = {}
    for label, fn in (
        ("tlx2610_causal_fwd", tlx2610._attn_fwd_ws_kernel),
        ("tlx2610_causal_bwd", getattr(tlx2610._attn_bwd_ws, "fn", tlx2610._attn_bwd_ws)),
    ):
        # Inspect Triton cache dictionary across all possible structures
        c_obj = getattr(fn, "cache", None)
        compiled_list = []
        if isinstance(c_obj, dict):
            for val in c_obj.values():
                if hasattr(val, "asm"):
                    compiled_list.append(val)
                elif isinstance(val, dict):
                    for v2 in val.values():
                        if hasattr(v2, "asm"):
                            compiled_list.append(v2)
                        elif isinstance(v2, dict):
                            for v3 in v2.values():
                                if hasattr(v3, "asm"):
                                    compiled_list.append(v3)
        out[label] = [_dump_compiled_kernel_stats(f"{label}_{i}", c) for i, c in enumerate(compiled_list[:3])]
    return out


def run_ncu_capture() -> dict:
    report: dict = {"ncu_probe": {}, "ncu_profiles": {}, "tlx2610_sass": {}}

    print("=== 1. PROBING NCU WITH --clock-control none ===")
    probe = _run_ncu_target(
        "import torch; x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16); "
        "y = x @ x; torch.cuda.synchronize()",
        launch_skip=0,
        launch_count=2,
    )
    report["ncu_probe"] = probe
    ok = probe["returncode"] == 0 and len(probe["kernels"]) > 0
    print(f"  ncu --clock-control none working: {ok} (rc={probe['returncode']}, kernels={len(probe['kernels'])})")
    if not ok:
        print("  stdout:", probe.get("stdout_tail", "")[:600])
        print("  stderr:", probe.get("stderr_tail", "")[:600])

    if ok:
        print("\n=== 2. CAPTURING REAL BLACKWELL B200 HARDWARE PMU COUNTERS ===")
        # Note: in each subprocess we warm up ONCE, then flush L2 and call target ONCE (using --nvtx or exact launch skip)
        # Simpler & rock-solid: profile with `--target-processes all` and `--kernel-name-base demangled`, skip warmup!
        # Better: print exact kernel filter or run a small helper with cudaProfilerStart/Stop (`--profile-from-start off`)!
        targets = [
            (
                "N1024_causal_fwd_our_l2grp64",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd; "
                "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn,_,_,_ = prepare_flash_tlx_fwd(q,k,v,causal=True,mode='1cta_clc',lpt_group_h_override=64); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N1024_causal_fwd_our_global_lpt",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd; "
                "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn,_,_,_ = prepare_flash_tlx_fwd(q,k,v,causal=True,mode='1cta_clc',lpt_group_h_override=0); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N1024_causal_fwd_fa4",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from bench.harness import make_fa4_prepared_provider; "
                "q,k,v,_ = make_inputs(32,1024,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn = make_fa4_prepared_provider()['prepare_fwd'](q,k,v,True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_fwd_our",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import prepare_flash_tlx_fwd; "
                "q,k,v,_ = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn,_,_,_ = prepare_flash_tlx_fwd(q,k,v,causal=True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_fwd_fa4",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from bench.harness import make_fa4_prepared_provider; "
                "q,k,v,_ = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn = make_fa4_prepared_provider()['prepare_fwd'](q,k,v,True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_fwd_cudnn",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from bench.harness import make_cudnn_provider; "
                "q,k,v,_ = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn = make_cudnn_provider()['prepare_fwd'](q,k,v,True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_bwd_our",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from kernels.flash_tlx_fwd import flash_tlx_fwd; "
                "from kernels.flash_tlx_bwd import prepare_flash_tlx_bwd; "
                "q,k,v,do = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "o,inv_l = flash_tlx_fwd(q,k,v,causal=True); "
                "fn,_,_,_ = prepare_flash_tlx_bwd(q,k,v,o,do,inv_l,causal=True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_bwd_fa4",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from bench.harness import make_fa4_prepared_provider; "
                "q,k,v,do = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn = make_fa4_prepared_provider()['prepare_bwd'](q,k,v,do,True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
            (
                "N4096_causal_bwd_tlx2610",
                "import sys, torch; sys.path.insert(0, '/root/project'); "
                "from bench.reference import make_inputs; from bench.harness import make_tlx2610_prepared_provider; "
                "q,k,v,do = make_inputs(8,4096,16,128,seed=0,device='cuda'); "
                "l2 = torch.empty(64*1024*1024, dtype=torch.int32, device='cuda'); "
                "fn = make_tlx2610_prepared_provider()['prepare_bwd'](q,k,v,do,True); "
                "fn(); torch.cuda.synchronize(); l2.zero_(); torch.cuda.synchronize(); "
                "torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()",
            ),
        ]

        metrics = ",".join(
            [
                "gpu__time_duration.sum",
                "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
                "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
                "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
                "lts__t_sector_hit_rate.pct",
                "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                "sm__warps_active.avg.pct_of_peak_sustained_active",
            ]
        )
        for name, code in targets:
            cmd = [
                "ncu",
                "--clock-control",
                "none",
                "--profile-from-start",
                "off",
                "--metrics",
                metrics,
                "--csv",
                "python3",
                "-c",
                code,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            parsed = _parse_ncu_csv(proc.stdout)
            report["ncu_profiles"][name] = {
                "returncode": proc.returncode,
                "kernels": parsed,
                "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else "",
            }
            print(f"  [{name}] rc={proc.returncode}, kernels={len(parsed)}")
            for kinfo in parsed:
                m = {k.split(".")[0]: v["value"] for k, v in kinfo["metrics"].items()}
                print(f"    {kinfo['kernel_name'][:55]:55s} | {m}")

    print("\n=== 3. EXTRACTING tlx_2610 SASS & PTX ===")
    report["tlx2610_sass"] = _extract_tlx2610_sass()
    for lbl, entries in report["tlx2610_sass"].items():
        for e in entries:
            sm = e.get("sass_mix", {})
            print(
                f"  {e['name']:24s} | regs={e.get('n_regs')} spills={e.get('n_spills')} "
                f"smem={e.get('shared_bytes')} | SASS={sm.get('total_sass_insns')} "
                f"MUFU.EX2={sm.get('MUFU_EX2')} BF16x2={sm.get('HFMA2_HADD2_HMUL2_BF16')} "
                f"LDL/STL={sm.get('LDL_STL_SPILLS')}"
            )
    return report
