"""Waterfall Ablation Study, 4-Way SOTA (cuDNN / FA4 / tlx_2610 / our_tlx), and GQA Benchmarks on B200."""

from __future__ import annotations

import statistics
import torch

from bench.harness import (
    SEQLENS_AND_BATCHES,
    make_cudnn_provider,
    make_fa4_prepared_provider,
    make_our_tlx_prepared_provider,
    make_tlx2610_prepared_provider,
    time_fn_cuda_events,
)
from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
from bench.targets_2610 import HEADS, HEADDIM, attention_flops, geomean
from kernels.flash_tlx_bwd import flash_tlx_bwd, prepare_flash_tlx_bwd
from kernels.flash_tlx_fwd import flash_tlx_fwd, prepare_flash_tlx_fwd


def _tflops(B: int, N: int, H_q: int, D: int, causal: bool, direction: str, ms: float) -> float:
    return (attention_flops(B, N, H_q, D, causal, direction) / (ms * 1e-3)) / 1e12


def run_ablations_and_gqa(warmup: int = 15, rep: int = 50) -> dict:
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    fa4 = make_fa4_prepared_provider()
    tlx2610 = make_tlx2610_prepared_provider()
    cudnn = make_cudnn_provider()
    our_prep = make_our_tlx_prepared_provider()

    report: dict = {
        "cudnn_version": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "gqa_8x_16x_verify": {},
        "waterfall_causal_fwd": {},
        "waterfall_dense_fwd": {},
        "waterfall_causal_bwd": {},
        "waterfall_dense_bwd": {},
        "sota_4way_24case": {},
        "gqa_benchmarks": {},
    }

    # Quick confirmation of 8:1 GQA and 16:1 MQA causal accuracy with PREFIX_N=128
    print("=== 0. GQA 8:1 & MQA 16:1 CAUSAL ACCURACY CONFIRMATION ===")
    for B_g, N_g, Hq_g, Hkv_g in [(4, 2048, 16, 2), (2, 4096, 16, 1)]:
        q, k, v, do = make_inputs(B_g, N_g, Hq_g, HEADDIM, seed=7, device="cuda", heads_kv=Hkv_g)
        ref_o, ref_dq, ref_dk, ref_dv = chunked_fp32_attention_fwd_bwd(q, k, v, do, causal=True)
        o, inv_l = flash_tlx_fwd(q, k, v, causal=True)
        dq, dk, dv = flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True)
        torch.cuda.synchronize()
        entry = {}
        ok = True
        for nm, got, ref in (("O", o, ref_o), ("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv)):
            st = compute_error_stats(got, ref)
            entry[nm] = {"passed": st.passed, "max_abs": st.max_abs, "num_fail": st.num_fail}
            ok = ok and st.passed
        entry["passed"] = ok
        tag = f"GQA_{Hq_g}x{Hkv_g}_N{N_g}_causal"
        report["gqa_8x_16x_verify"][tag] = entry
        print(
            f"  {tag:24s} | PASS={ok} | O:{entry['O']['num_fail']}/{entry['O']['max_abs']:.2e} "
            f"dQ:{entry['dQ']['num_fail']}/{entry['dQ']['max_abs']:.2e} "
            f"dK:{entry['dK']['num_fail']}/{entry['dK']['max_abs']:.2e} "
            f"dV:{entry['dV']['num_fail']}/{entry['dV']['max_abs']:.2e}"
        )
        del q, k, v, do
        torch.cuda.empty_cache()

    # =========================================================================
    # 1. Waterfall Ablation: Causal Forward (N = 1K, 4K, 16K, 32K)
    # =========================================================================
    print("=== 1. WATERFALL ABLATION: CAUSAL FORWARD ===")
    for N, B in [(1024, 32), (4096, 8), (16384, 2), (32768, 1)]:
        q, k, v, _ = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        variants = [
            ("cudnn", cudnn["prepare_fwd"](q, k, v, True)),
            ("fa4", fa4["prepare_fwd"](q, k, v, True)),
            ("tlx_2610", tlx2610["prepare_fwd"](q, k, v, True)),
            ("step1_2cta_fixed", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="2cta_kv4")[0]),
            ("step2_1cta_zigzag", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta")[0]),
            (
                "step3_1cta_clc_global",
                prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta_clc", lpt_group_h_override=0)[0],
            ),
            (
                "step4_1cta_clc_l2grp",
                prepare_flash_tlx_fwd(q, k, v, causal=True, mode="1cta_clc", lpt_group_h_override=None)[0],
            ),
            ("step5_auto_final", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="auto")[0]),
            ("step6_auto_safe_cg", prepare_flash_tlx_fwd(q, k, v, causal=True, mode="auto", check_gauge=True)[0]),
        ]
        row = {}
        parts = [f"N={N:5d}:"]
        for name, fn in variants:
            try:
                ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                tf = _tflops(B, N, HEADS, HEADDIM, True, "fwd", ms)
                row[name] = {"ms": ms, "tflops": tf}
                parts.append(f"{name}={tf:.1f}")
            except Exception as e:
                row[name] = {"error": f"{type(e).__name__}: {e}"}
                parts.append(f"{name}=ERR")
        report["waterfall_causal_fwd"][f"N{N}"] = row
        print("  " + " | ".join(parts))
        del q, k, v
        torch.cuda.empty_cache()

    # =========================================================================
    # 2. Waterfall Ablation: Dense Forward (N = 1K, 4K, 32K)
    # =========================================================================
    print("\n=== 2. WATERFALL ABLATION: DENSE FORWARD ===")
    for N, B in [(1024, 32), (4096, 8), (32768, 1)]:
        q, k, v, _ = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        variants = [
            ("cudnn", cudnn["prepare_fwd"](q, k, v, False)),
            ("fa4", fa4["prepare_fwd"](q, k, v, False)),
            ("tlx_2610", tlx2610["prepare_fwd"](q, k, v, False)),
            ("step1_2cta_kv3", prepare_flash_tlx_fwd(q, k, v, causal=False, mode="2cta_kv3")[0]),
            ("step2_2cta_kv4_ohalf", prepare_flash_tlx_fwd(q, k, v, causal=False, mode="2cta_kv4")[0]),
            ("step3_auto_final", prepare_flash_tlx_fwd(q, k, v, causal=False, mode="auto")[0]),
            ("step4_auto_safe_cg", prepare_flash_tlx_fwd(q, k, v, causal=False, mode="auto", check_gauge=True)[0]),
        ]
        row = {}
        parts = [f"N={N:5d}:"]
        for name, fn in variants:
            try:
                ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                tf = _tflops(B, N, HEADS, HEADDIM, False, "fwd", ms)
                row[name] = {"ms": ms, "tflops": tf}
                parts.append(f"{name}={tf:.1f}")
            except Exception as e:
                row[name] = {"error": f"{type(e).__name__}: {e}"}
                parts.append(f"{name}=ERR")
        report["waterfall_dense_fwd"][f"N{N}"] = row
        print("  " + " | ".join(parts))
        del q, k, v
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. Waterfall Ablation: Causal & Dense Backward (N = 1K, 4K, 32K)
    # =========================================================================
    print("\n=== 3. WATERFALL ABLATION: CAUSAL & DENSE BACKWARD ===")
    for causal in (True, False):
        mask_name = "causal" if causal else "dense"
        bucket = "waterfall_causal_bwd" if causal else "waterfall_dense_bwd"
        for N, B in [(1024, 32), (4096, 8), (32768, 1)]:
            q, k, v, do = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
            o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, safe_fallback=True)
            if causal:
                variants = [
                    ("cudnn", cudnn["prepare_bwd"](q, k, v, do, True)),
                    ("fa4", fa4["prepare_bwd"](q, k, v, do, True)),
                    ("tlx_2610", tlx2610["prepare_bwd"](q, k, v, do, True)),
                    ("step1_nonpersist_bf16dq", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True, sched_override="nonpersist")[0]),
                    ("step2_zigzag_persist", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True, sched_override="zigzag")[0]),
                    ("step3_auto_final", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True, sched_override="auto")[0]),
                    ("step4_auto_safe_cg", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=True, sched_override="auto", safe_fallback=True)[0]),
                ]
            else:
                variants = [
                    ("cudnn", cudnn["prepare_bwd"](q, k, v, do, False)),
                    ("fa4", fa4["prepare_bwd"](q, k, v, do, False)),
                    ("tlx_2610", tlx2610["prepare_bwd"](q, k, v, do, False)),
                    ("step1_nonpersist_bf16dq", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=False, sched_override="nonpersist")[0]),
                    ("step2_strided_persist", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=False, sched_override="strided")[0]),
                    ("step3_auto_final", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=False, sched_override="auto")[0]),
                    ("step4_auto_safe_cg", prepare_flash_tlx_bwd(q, k, v, o, do, inv_l, causal=False, sched_override="auto", safe_fallback=True)[0]),
                ]
            row = {}
            parts = [f"{mask_name} N={N:5d}:"]
            for name, fn in variants:
                try:
                    ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                    tf = _tflops(B, N, HEADS, HEADDIM, causal, "bwd", ms)
                    row[name] = {"ms": ms, "tflops": tf}
                    parts.append(f"{name}={tf:.1f}")
                except Exception as e:
                    row[name] = {"error": f"{type(e).__name__}: {e}"}
                    parts.append(f"{name}=ERR")
            report[bucket][f"N{N}"] = row
            print("  " + " | ".join(parts))
            del q, k, v, do, o, inv_l
            torch.cuda.empty_cache()

    # =========================================================================
    # 4. 4-Way Full 24-Case SOTA Comparison (cuDNN 9.x vs FA4 vs tlx_2610 vs our_tlx)
    # =========================================================================
    print("\n=== 4. 4-WAY SOTA 24-CASE COMPARISON (cuDNN 9.x vs FA4 vs tlx_2610 vs our_tlx) ===")
    provs = [("cudnn", cudnn), ("fa4", fa4), ("tlx_2610", tlx2610), ("our_tlx", our_prep)]
    order_rounds = [
        ["cudnn", "fa4", "tlx_2610", "our_tlx"],
        ["our_tlx", "tlx_2610", "fa4", "cudnn"],
        ["fa4", "our_tlx", "cudnn", "tlx_2610"],
    ]
    prov_map = dict(provs)
    for N, B in SEQLENS_AND_BATCHES:
        q, k, v, do = make_inputs(B, N, HEADS, HEADDIM, seed=0, device="cuda")
        for causal in (False, True):
            mask_name = "causal" if causal else "dense"
            for direction in ("fwd", "bwd"):
                key = f"N{N}_B{B}_{mask_name}_{direction}"
                prepared = {}
                for pname, prov in provs:
                    try:
                        prepared[pname] = (
                            prov["prepare_fwd"](q, k, v, causal)
                            if direction == "fwd"
                            else prov["prepare_bwd"](q, k, v, do, causal)
                        )
                    except Exception as e:
                        prepared[pname] = None
                per_p = {pname: [] for pname, _ in provs}
                for order in order_rounds:
                    for pname in order:
                        if prepared[pname] is None:
                            continue
                        try:
                            ms = time_fn_cuda_events(prepared[pname], warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                            per_p[pname].append(ms)
                        except Exception:
                            prepared[pname] = None
                case_res = {}
                parts = [f"{key:22s}"]
                for pname, _ in provs:
                    if per_p[pname]:
                        med_ms = statistics.median(per_p[pname])
                        tf = _tflops(B, N, HEADS, HEADDIM, causal, direction, med_ms)
                        case_res[pname] = {"ms": med_ms, "tflops": tf}
                        parts.append(f"{pname}={tf:6.1f}")
                    else:
                        case_res[pname] = {"error": "unsupported"}
                        parts.append(f"{pname}=   ERR")
                if "our_tlx" in case_res and "cudnn" in case_res and "tflops" in case_res["cudnn"]:
                    pct_cu = (case_res["our_tlx"]["tflops"] / case_res["cudnn"]["tflops"] - 1.0) * 100.0
                    pct_fa = (case_res["our_tlx"]["tflops"] / case_res["fa4"]["tflops"] - 1.0) * 100.0
                    parts.append(f"vs_cuDNN={pct_cu:+5.1f}% vs_FA4={pct_fa:+5.1f}%")
                report["sota_4way_24case"][key] = case_res
                print("  " + " | ".join(parts))
        del q, k, v, do
        torch.cuda.empty_cache()

    # Geomean summary of 4-way
    summary_4way = {}
    for pname, _ in provs:
        vals = [
            v[pname]["tflops"]
            for v in report["sota_4way_24case"].values()
            if isinstance(v.get(pname), dict) and "tflops" in v[pname]
        ]
        summary_4way[pname] = {"geomean_tflops": geomean(vals) if vals else 0.0, "count": len(vals)}
    report["sota_4way_summary"] = summary_4way
    print("  4-Way Geomean:", {k: round(v["geomean_tflops"], 1) for k, v in summary_4way.items()})

    # =========================================================================
    # 5. GQA Benchmarks (8:1 & 4:1, N in {1024, 4096, 16384}, Causal & Dense, Fwd & Bwd)
    # =========================================================================
    print("\n=== 5. GQA HEAD-TO-HEAD BENCHMARKS (our_tlx vs FA4 vs cuDNN) ===")
    gqa_grid = [
        (32, 1024, 16, 4),   # 4:1 GQA
        (8, 4096, 16, 4),    # 4:1 GQA
        (2, 16384, 16, 4),   # 4:1 GQA
        (32, 1024, 16, 2),   # 8:1 GQA (Llama-3 / Qwen-2.5 style)
        (8, 4096, 16, 2),    # 8:1 GQA
        (2, 16384, 16, 2),   # 8:1 GQA
    ]
    for B_g, N_g, Hq_g, Hkv_g in gqa_grid:
        q, k, v, do = make_inputs(B_g, N_g, Hq_g, HEADDIM, seed=0, device="cuda", heads_kv=Hkv_g)
        for causal in (True, False):
            mask_name = "causal" if causal else "dense"
            for direction in ("fwd", "bwd"):
                key = f"GQA_{Hq_g}x{Hkv_g}_N{N_g}_{mask_name}_{direction}"
                case_res = {}
                parts = [f"{key:30s}"]
                for pname, prov in [("cudnn", cudnn), ("fa4", fa4), ("our_tlx", our_prep)]:
                    try:
                        fn = (
                            prov["prepare_fwd"](q, k, v, causal)
                            if direction == "fwd"
                            else prov["prepare_bwd"](q, k, v, do, causal)
                        )
                        ms = time_fn_cuda_events(fn, warmup=warmup, rep=rep, l2_flush_buf=l2_buf)
                        tf = _tflops(B_g, N_g, Hq_g, HEADDIM, causal, direction, ms)
                        case_res[pname] = {"ms": ms, "tflops": tf}
                        parts.append(f"{pname}={tf:6.1f}")
                    except Exception as e:
                        case_res[pname] = {"error": f"{type(e).__name__}: {e}"}
                        parts.append(f"{pname}=   ERR")
                if "tflops" in case_res.get("our_tlx", {}) and "tflops" in case_res.get("fa4", {}):
                    pct = (case_res["our_tlx"]["tflops"] / case_res["fa4"]["tflops"] - 1.0) * 100.0
                    parts.append(f"vs_FA4={pct:+5.1f}%")
                if "tflops" in case_res.get("our_tlx", {}) and "tflops" in case_res.get("cudnn", {}):
                    pct_c = (case_res["our_tlx"]["tflops"] / case_res["cudnn"]["tflops"] - 1.0) * 100.0
                    parts.append(f"vs_cuDNN={pct_c:+5.1f}%")
                report["gqa_benchmarks"][key] = case_res
                print("  " + " | ".join(parts))
        del q, k, v, do
        torch.cuda.empty_cache()

    return report
