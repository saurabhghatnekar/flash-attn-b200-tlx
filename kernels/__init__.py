"""Blackwell B200 (sm_100a) BF16 FlashAttention kernels in Triton TLX."""

from kernels.flash_tlx_autograd import flash_tlx_attn

__all__ = [
    "flash_tlx_attn",
    "flash_tlx_fwd",
    "flash_tlx_bwd",
    "prepare_flash_tlx_fwd",
    "prepare_flash_tlx_bwd",
]


def __getattr__(name: str):
    if name in ("flash_tlx_fwd", "prepare_flash_tlx_fwd"):
        from kernels import flash_tlx_fwd as _fwd

        return getattr(_fwd, name)
    if name in ("flash_tlx_bwd", "prepare_flash_tlx_bwd"):
        from kernels import flash_tlx_bwd as _bwd

        return getattr(_bwd, name)
    raise AttributeError(f"module 'kernels' has no attribute {name!r}")
