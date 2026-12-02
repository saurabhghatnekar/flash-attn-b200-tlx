"""Exact 24-case B200 benchmark & verification harness matching arXiv:2610.02229 Section 6.1."""

from __future__ import annotations

import itertools
import json
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from bench.reference import chunked_fp32_attention_fwd_bwd, compute_error_stats, make_inputs
from bench.targets_2610 import (
    HEADS,
    HEADDIM,
    TABLE5_BY_KEY,
    TABLE5_CASES,
    TABLE6_SUMMARY,
    attention_flops,
    geomean,
)

SEQLENS_AND_BATCHES: list[tuple[int, int]] = [
    (1024, 32),
    (2048, 16),
    (4096, 8),
    (8192, 4),
    (16384, 2),
    (32768, 1),
]


def query_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.sm,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["nvidia_smi"] = out
    except Exception as e:
        info["nvidia_smi_error"] = str(e)
    return info


def time_fn_cuda_events(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    l2_flush_buf: torch.Tensor | None = None,
) -> float:
    """Measure mean latency in ms using CUDA events with L2 cache flush (FA4 timer style)."""
    if l2_flush_buf is None:
        # 256 MB L2 flush buffer (B200 L2 cache is ~126 MB)
        l2_flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    # Warmup
    for _ in range(warmup):
        l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]

    for i in range(rep):
        l2_flush_buf.zero_()
        start_events[i].record()
        fn()
        end_events[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return float(sum(times_ms) / len(times_ms))


def make_fa4_provider():
    """Return a provider dict with prepare_fwd and prepare_bwd callables for FlashAttention-4."""
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    def prepare_fwd(q, k, v, causal: bool):
        # Training mode: return_lse=True saves LSE for backward (matches Section 6.1)
        return lambda: _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)

    def prepare_bwd(q, k, v, do, causal: bool):
        out, lse = _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)[:2]
        return lambda: _flash_attn_bwd(q, k, v, out, do, lse, causal=causal)

    return {
        "name": "fa4",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def make_tlx2610_provider():
    """Exact arXiv:2610.02229 TLX implementation from facebookexperimental/triton."""
    import sys
    import triton.language.extra.tlx as tlx  # noqa: F401

    ref_dir = "/opt/fbtriton/third_party/tlx/tutorials"
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import blackwell_fa_ws_pipelined_persistent as tlx2610

    class _DummyCtx:
        def save_for_backward(self, *tensors):
            self.saved_tensors = tensors

    def prepare_fwd(q, k, v, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5

        def _run():
            ctx = _DummyCtx()
            return tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)

        return _run

    def prepare_bwd(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        dot = do.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        ctx = _DummyCtx()
        tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)
        return lambda: tlx2610._attention.backward(ctx, dot)

    def run_fwd_bwd_tensors(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        dot = do.transpose(1, 2)
        sm_scale = q.shape[-1] ** -0.5
        ctx = _DummyCtx()
        out_t = tlx2610._attention.forward(ctx, qt, kt, vt, sm_scale, causal)
        dq_t, dk_t, dv_t = tlx2610._attention.backward(ctx, dot)[:3]
        return out_t.transpose(1, 2), dq_t.transpose(1, 2), dk_t.transpose(1, 2), dv_t.transpose(1, 2)

    return {
        "name": "tlx_2610",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
        "run_fwd_bwd_tensors": run_fwd_bwd_tensors,
    }


def make_our_tlx_provider(
    name: str = "our_tlx",
    mode: str = "auto",
    bwd_sched: str = "auto",
):
    """Our upgraded 2-CTA + 1-CTA dense & causal TLX forward + backward provider."""
    from kernels.flash_tlx_bwd import flash_tlx_bwd
    from kernels.flash_tlx_fwd import flash_tlx_fwd

    def prepare_fwd(q, k, v, causal: bool):
        return lambda: flash_tlx_fwd(q, k, v, causal=causal, mode=mode)

    def prepare_bwd(q, k, v, do, causal: bool):
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=mode)
        return lambda: flash_tlx_bwd(
            q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
        )

    def run_fwd_bwd_tensors(q, k, v, do, causal: bool):
        o, inv_l = flash_tlx_fwd(q, k, v, causal=causal, mode=mode)
        dq, dk, dv = flash_tlx_bwd(
            q, k, v, o, do, inv_l, causal=causal, sched_override=bwd_sched
        )
        return o, dq, dk, dv

    return {
        "name": name,
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
        "run_fwd_bwd_tensors": run_fwd_bwd_tensors,
    }


def make_sdpa_provider():
    """Fallback cuDNN / PyTorch SDPA provider (for sanity comparison)."""
    import torch.nn.functional as F

    def prepare_fwd(q, k, v, causal: bool):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        return lambda: F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)

    def prepare_bwd(q, k, v, do, causal: bool):
        qt = q.transpose(1, 2).detach().requires_grad_(True)
        kt = k.transpose(1, 2).detach().requires_grad_(True)
        vt = v.transpose(1, 2).detach().requires_grad_(True)
        dot = do.transpose(1, 2)
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)

        def _bwd():
            qt.grad = kt.grad = vt.grad = None
            out.backward(dot, retain_graph=True)

        return _bwd

    return {
        "name": "sdpa",
        "prepare_fwd": prepare_fwd,
        "prepare_bwd": prepare_bwd,
    }


def run_24case_benchmark(
    providers: dict[str, dict[str, Callable]],
    seqlens: list[int] | None = None,
    masks: list[bool] | None = None,
    directions: list[str] | None = None,
    warmup: int = 20,
    rep: int = 60,
    permutations_count: int = 6,
) -> dict[str, Any]:
    """Run the 24-case grid with provider-order permutations (median of means)."""
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    names = list(providers.keys())
    all_perms = list(itertools.permutations(names))
    if len(all_perms) < permutations_count:
        # Repeat permutations cyclically to get 6 interleaved rounds like Section 6.1
        perms = [all_perms[i % len(all_perms)] for i in range(permutations_count)]
    else:
        perms = all_perms[:permutations_count]

    selected_pairs = [
        (n, b) for (n, b) in SEQLENS_AND_BATCHES if seqlens is None or n in seqlens
    ]
    selected_masks = [False, True] if masks is None else masks
    selected_dirs = ["fwd", "bwd"] if directions is None else directions

    results: dict[str, dict[str, Any]] = {}

    for seqlen, batch in selected_pairs:
        q, k, v, do = make_inputs(batch, seqlen, HEADS, HEADDIM, seed=0, device="cuda")
        for causal in selected_masks:
            mask_name = "causal" if causal else "dense"
            for direction in selected_dirs:
                case_key = f"N{seqlen}_B{batch}_{mask_name}_{direction}"
                flops = attention_flops(batch, seqlen, HEADS, HEADDIM, causal, direction)

                # Prepare closures for each provider
                prepared: dict[str, Callable] = {}
                for pname in names:
                    if direction == "fwd":
                        prepared[pname] = providers[pname]["prepare_fwd"](q, k, v, causal)
                    else:
                        prepared[pname] = providers[pname]["prepare_bwd"](q, k, v, do, causal)

                per_perm_ms: dict[str, list[float]] = {pname: [] for pname in names}
                for perm in perms:
                    for pname in perm:
                        ms = time_fn_cuda_events(
                            prepared[pname], warmup=warmup, rep=rep, l2_flush_buf=l2_buf
                        )
                        per_perm_ms[pname].append(ms)

                case_entry: dict[str, Any] = {
                    "seqlen": seqlen,
                    "batch": batch,
                    "causal": causal,
                    "direction": direction,
                    "flops": flops,
                    "providers": {},
                }
                for pname in names:
                    med_ms = float(statistics.median(per_perm_ms[pname]))
                    tflops = (flops / (med_ms * 1e-3)) / 1e12
                    case_entry["providers"][pname] = {
                        "median_ms": round(med_ms, 5),
                        "tflops": round(tflops, 2),
                        "all_ms": [round(x, 5) for x in per_perm_ms[pname]],
                    }
                if case_key in TABLE5_BY_KEY:
                    spec = TABLE5_BY_KEY[case_key]
                    case_entry["paper_fa4_tflops"] = spec.fa4_paper_tflops
                    case_entry["paper_tlx_tflops"] = spec.tlx_paper_tflops
                results[case_key] = case_entry
        del q, k, v, do
        torch.cuda.empty_cache()

    return {
        "gpu": query_gpu_info(),
        "cases": results,
        "summary": summarize_results(results, names),
    }


def summarize_results(results: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    buckets = {
        "dense_fwd": lambda c: (not c["causal"]) and c["direction"] == "fwd",
        "dense_bwd": lambda c: (not c["causal"]) and c["direction"] == "bwd",
        "causal_fwd": lambda c: c["causal"] and c["direction"] == "fwd",
        "causal_bwd": lambda c: c["causal"] and c["direction"] == "bwd",
        "all_24": lambda c: True,
    }
    summary: dict[str, Any] = {}
    for bname, pred in buckets.items():
        matching = [c for c in results.values() if pred(c)]
        if not matching:
            continue
        b_out: dict[str, Any] = {"count": len(matching)}
        for pname in names:
            vals = [c["providers"][pname]["tflops"] for c in matching]
            b_out[f"{pname}_geomean_tflops"] = round(geomean(vals), 2)
        if "fa4" in names:
            for pname in names:
                if pname == "fa4":
                    continue
                ratios = [
                    c["providers"]["fa4"]["median_ms"] / c["providers"][pname]["median_ms"]
                    for c in matching
                ]
                b_out[f"{pname}_vs_fa4_pct"] = round((geomean(ratios) - 1.0) * 100.0, 2)
        if "tlx_2610" in names and "our_tlx" in names:
            ratios_2610 = [
                c["providers"]["tlx_2610"]["median_ms"] / c["providers"]["our_tlx"]["median_ms"]
                for c in matching
            ]
            b_out["our_tlx_vs_tlx_2610_pct"] = round((geomean(ratios_2610) - 1.0) * 100.0, 2)
        if bname in TABLE6_SUMMARY:
            b_out["paper_2610_tlx_geomean"] = TABLE6_SUMMARY[bname]["tlx"]
            b_out["paper_2610_vs_fa4_pct"] = TABLE6_SUMMARY[bname]["gain_pct"]
        summary[bname] = b_out
    return summary


def format_report(report: dict[str, Any], names: list[str]) -> str:
    lines: list[str] = []
    gpu = report["gpu"]
    lines.append(
        f"GPU: {gpu['device_name']} (sm_{gpu['capability'][0]}{gpu['capability'][1]}, "
        f"{gpu['sm_count']} SMs, {gpu['total_mem_gb']} GB) | torch {gpu['torch_version']} | CUDA {gpu['cuda_version']}"
    )
    if "nvidia_smi" in gpu:
        lines.append(f"nvidia-smi: {gpu['nvidia_smi']}")
    lines.append("")

    header = ["Case", "Paper FA4", "Paper TLX"] + [f"{n} (TFLOP/s)" for n in names]
    if "fa4" in names:
        for n in names:
            if n != "fa4":
                header.append(f"{n}/FA4")
    lines.append(" | ".join(header))
    lines.append(" | ".join(["---"] * len(header)))

    for key, c in report["cases"].items():
        row = [
            key,
            f"{c.get('paper_fa4_tflops', 0):.1f}",
            f"{c.get('paper_tlx_tflops', 0):.1f}",
        ]
        for n in names:
            row.append(f"{c['providers'][n]['tflops']:.1f}")
        if "fa4" in names:
            for n in names:
                if n != "fa4":
                    ratio = c["providers"]["fa4"]["median_ms"] / c["providers"][n]["median_ms"]
                    row.append(f"{(ratio - 1.0) * 100:+.2f}%")
        lines.append(" | ".join(row))

    lines.append("")
    lines.append("=== Geometric Mean Summary ===")
    for bname, b in report["summary"].items():
        parts = [f"{bname:10s} (n={b['count']:2d}):"]
        for n in names:
            parts.append(f"{n}={b[f'{n}_geomean_tflops']:7.1f}")
        if "fa4" in names:
            for n in names:
                if n != "fa4":
                    parts.append(f"{n}/FA4={b[f'{n}_vs_fa4_pct']:+.2f}%")
        if "our_tlx_vs_tlx_2610_pct" in b:
            parts.append(f"our_tlx/tlx_2610={b['our_tlx_vs_tlx_2610_pct']:+.2f}%")
        if "paper_2610_vs_fa4_pct" in b:
            parts.append(
                f"[Paper2610: {b['paper_2610_tlx_geomean']:.1f} / {b['paper_2610_vs_fa4_pct']:+.1f}%]"
            )
        lines.append("  ".join(parts))
    return "\n".join(lines)
