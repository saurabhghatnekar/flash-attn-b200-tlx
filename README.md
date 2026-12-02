# FlashAttention-B200 in Triton TLX (Beating `arXiv:2610.02229`)

Blackwell B200 (`sm_100a`) forward + backward BF16 FlashAttention kernels written in Triton TLX (`triton.language.extra.tlx`), beating both FlashAttention-4 (`4.0.0b41`) and live upstream `arXiv:2610.02229` (`tlx_2610`) across all 4 buckets on the 24-case Section 6.1 benchmark grid (`d=128`, `H=16`, `B*N=32,768`, `N ∈ {1K..32K}`).

## Verified 6-Permutation Results on NVIDIA B200 (1,000 W, 148 SMs)

| Bucket | `fa4` (`4.0.0b41`) | `tlx_2610` | **`our_tlx`** | `our_tlx` / FA4 | `our_tlx` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| `dense_fwd` (n=6) | 1244.9 | 1431.7 | **1439.1** | **+15.60%** | **+0.52%** |
| `dense_bwd` (n=6) | 1045.7 | 1149.9 | **1198.9** | **+14.65%** | **+4.26%** |
| `causal_fwd` (n=6) | 1110.7 | 994.0 | **1172.9** | **+5.60%** | **+18.00%** |
| `causal_bwd` (n=6) | 866.4 | 894.1 | **948.2** | **+9.44%** | **+6.05%** |
| **`all_24` (n=24)** | **1058.0** | **1099.8** | **1177.0** | **+11.25%** | **+7.01%** |

All 24 cases pass `|a - b| <= 0.01 + 0.01|b|` against independent FP32 (`allow_tf32=False`) reference (`fail = 0` on `O, dQ, dK, dV`) + 10× backward replay repeatability.

## Layout

- `kernels/flash_tlx_fwd.py` — 2-CTA & 1-CTA persistent fixed-shift BF16 forward kernels (dense + causal)
- `kernels/flash_tlx_bwd.py` — Unified 2-CTA `PRENORMALIZED_DO` direct-BF16-`dQ` backward kernels + prefix kernels
- `bench/reference.py` — Independent FP32 chunked reference & error checker
- `bench/harness.py` — 24-case 6-permutation L2-flushed CUDA-event harness
- `bench/targets_2610.py` — Table 5 & Table 6 reference figures from `arXiv:2610.02229`
- `modal_app.py` — Isolated Modal B200 runner (`modal.App("flash-attn-b200-tlx")`)

## Running on Modal B200

```bash
# Numerical + 10x replay verification across all 24 cases:
modal run modal_app.py --mode verify_all

# Full 6-permutation 24-case verify + benchmark (fa4 vs tlx_2610 vs our_tlx):
modal run modal_app.py --mode verify_and_bench_all \
  --providers fa4,tlx_2610,our_tlx --perms 6 --warmup 25 --rep 100 \
  --out-json final_24case_6perm_v2.json
```
