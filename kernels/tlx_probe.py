"""Probe the Modal B200 container: GPU specs, Triton + uTLX API, FA4 API, and TLX reference files."""

from __future__ import annotations

import inspect
import os
import subprocess
from pathlib import Path

import torch


def run_probe() -> dict:
    info: dict = {}

    # 1. GPU & CUDA
    info["gpu_name"] = torch.cuda.get_device_name(0)
    info["capability"] = torch.cuda.get_device_capability(0)
    info["sm_count"] = torch.cuda.get_device_properties(0).multi_processor_count
    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda
    try:
        info["nvidia_smi"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.sm",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    except Exception as e:
        info["nvidia_smi"] = f"ERR: {e}"

    # 2. Triton + uTLX
    import triton

    info["triton_version"] = triton.__version__
    info["triton_file"] = triton.__file__

    utlx_info = {}
    for mod_name in [
        "utlx_plugin",
        "utlx",
        "utlx.language",
        "triton.language.extra.tlx",
        "triton.experimental.tlx",
    ]:
        try:
            mod = __import__(mod_name, fromlist=["*"])
            attrs = [a for a in dir(mod) if not a.startswith("__")]
            utlx_info[mod_name] = {
                "file": getattr(mod, "__file__", None),
                "attrs_count": len(attrs),
                "attrs": attrs[:120],
            }
        except Exception as e:
            utlx_info[mod_name] = {"error": repr(e)}
    info["utlx_modules"] = utlx_info

    # Check if utlx_plugin installed examples/tutorials or package files
    try:
        import utlx_plugin

        pkg_root = Path(utlx_plugin.__file__).parent
        info["utlx_pkg_files"] = sorted(
            str(p.relative_to(pkg_root)) for p in pkg_root.rglob("*") if p.is_file()
        )[:80]
    except Exception as e:
        info["utlx_pkg_files"] = [repr(e)]

    # 3. FlashAttention-4 (flash_attn.cute)
    fa4_info = {}
    for mod_name in ["flash_attn", "flash_attn.cute", "flash_attn.cute.interface"]:
        try:
            mod = __import__(mod_name, fromlist=["*"])
            fa4_info[mod_name] = {
                "file": getattr(mod, "__file__", None),
                "version": getattr(mod, "__version__", None),
                "attrs": [a for a in dir(mod) if not a.startswith("__")][:80],
            }
        except Exception as e:
            fa4_info[mod_name] = {"error": repr(e)}
    try:
        from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd, flash_attn_func

        fa4_info["flash_attn_func_sig"] = str(inspect.signature(flash_attn_func))
        fa4_info["_flash_attn_fwd_sig"] = str(inspect.signature(_flash_attn_fwd))
        fa4_info["_flash_attn_bwd_sig"] = str(inspect.signature(_flash_attn_bwd))

        # Smoke test FA4 fwd+bwd on small B200 tensor
        q = torch.randn((2, 1024, 16, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((2, 1024, 16, 128), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((2, 1024, 16, 128), device="cuda", dtype=torch.bfloat16)
        do = torch.randn((2, 1024, 16, 128), device="cuda", dtype=torch.bfloat16)
        fwd_res = flash_attn_func(q, k, v, causal=False)
        fa4_info["fa4_fwd_return_type"] = (
            f"tuple(len={len(fwd_res)}, shapes={[tuple(x.shape) if hasattr(x, 'shape') else type(x).__name__ for x in fwd_res]})"
            if isinstance(fwd_res, tuple)
            else f"{type(fwd_res).__name__}(shape={tuple(fwd_res.shape)})"
        )
        # Also test _flash_attn_fwd + _flash_attn_bwd directly
        raw_fwd = _flash_attn_fwd(q, k, v, causal=False)
        fa4_info["fa4_raw_fwd_return"] = (
            f"tuple(len={len(raw_fwd)}, types={[f'{type(x).__name__}{tuple(x.shape)}' if hasattr(x, 'shape') else type(x).__name__ for x in raw_fwd]})"
            if isinstance(raw_fwd, tuple)
            else repr(type(raw_fwd))
        )
        out, lse = raw_fwd[0], raw_fwd[1]
        raw_bwd = _flash_attn_bwd(q, k, v, out, do, lse, causal=False)
        fa4_info["fa4_raw_bwd_return"] = (
            f"tuple(len={len(raw_bwd)}, types={[f'{type(x).__name__}{tuple(x.shape)}' if hasattr(x, 'shape') else type(x).__name__ for x in raw_bwd]})"
            if isinstance(raw_bwd, tuple)
            else repr(type(raw_bwd))
        )
    except Exception as e:
        import traceback

        fa4_info["fa4_smoke_error"] = traceback.format_exc()
    info["fa4"] = fa4_info

    # 4. Reference TLX tutorials cloned to /opt/tlx-ref (if present)
    ref_dir = Path("/opt/tlx-ref/third_party/tlx/tutorials")
    if ref_dir.exists():
        info["tlx_ref_tutorials"] = sorted(p.name for p in ref_dir.glob("*.py"))
    else:
        info["tlx_ref_tutorials"] = []

    return info
