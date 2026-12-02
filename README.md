# FlashAttention-B200 in Triton TLX (Beating `arXiv:2610.02229`)

Blackwell B200 (`sm_100a`) forward + backward BF16 FlashAttention kernels written in Triton TLX (`triton.language.extra.tlx`), achieving a **clean 24 / 24 sweep over FlashAttention-4 (`4.0.0b41`)** on both end-to-end and Section 6.1 prepared-launch protocols, and **24 / 24 end-to-end (22 / 24 prepared-launch) over live upstream `arXiv:2610.02229` (`tlx_2610`)** across the full 24-case Section 6.1 benchmark grid (`d=128`, `H=16`, `B*N=32,768`, `N ∈ {1K..32K}`).

## Verified 6-Permutation Results on NVIDIA B200 (1,000 W, 148 SMs)

### End-to-End (`fa4` vs `tlx_2610` vs `our_tlx`, [`final_24case_6perm_v3.json`](final_24case_6perm_v3.json))

| Bucket | `fa4` (`4.0.0b41`) | `tlx_2610` | **`our_tlx`** | `our_tlx` / FA4 | `our_tlx` / `tlx_2610` | Paper `2610` Table 6 / FA4 |
|---|---:|---:|---:|---:|---:|---:|
| `dense_fwd` (n=6) | 1242.8 | 1443.4 (+16.14%) | **1464.3** | **+17.82%** (6/6) | **+1.45%** (6/6) | +13.0% |
| `dense_bwd` (n=6) | 1044.5 | 1150.3 (+10.13%) | **1199.9** | **+14.88%** (6/6) | **+4.31%** (6/6) | +10.4% |
| `causal_fwd` (n=6) | 1099.9 | 981.9 (-10.73%) | **1221.2** | **+11.03%** (6/6) | **+24.37%** (6/6) | -1.5% |
| `causal_bwd` (n=6) | 864.5 | 892.5 (+3.24%) | **944.8** | **+9.29%** (6/6) | **+5.86%** (6/6) | +8.0% |
| **`all_24` (n=24)** | **1054.0** | **1098.3 (+4.20%)** | **1193.2** | **+13.20% (24/24)** | **+8.64% (24/24)** | **+7.3%** |

### Section 6.1 Prepared-Launch (`fa4_prep` vs `tlx_2610_prep` vs `our_tlx_prep`, [`final_24case_6perm_prepared.json`](final_24case_6perm_prepared.json))

| Bucket | `fa4_prep` | `tlx_2610_prep` | **`our_tlx_prep`** | `our_tlx_prep` / FA4 | `our_tlx_prep` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| `dense_fwd` (n=6) | 1240.3 | 1424.6 (+14.85%) | **1457.5** | **+17.51%** (6/6) | **+2.31%** (5/6) |
| `dense_bwd` (n=6) | 1051.1 | 1151.7 (+9.57%) | **1198.9** | **+14.06%** (6/6) | **+4.10%** (5/6) |
| `causal_fwd` (n=6) | 1111.3 | 993.1 (-10.63%) | **1223.9** | **+10.13%** (6/6) | **+23.24%** (6/6) |
| `causal_bwd` (n=6) | 870.9 | 898.5 (+3.17%) | **944.6** | **+8.46%** (6/6) | **+5.13%** (6/6) |
| **`all_24` (n=24)** | **1059.8** | **1100.0 (+3.79%)** | **1192.2** | **+12.49% (24/24)** | **+8.38% (22/24)** |

## Numerical & Safety Verification

- **Multi-seed Gaussian (`seed ∈ {0, 1, 2, 3, 4}` × 24 cases = 120 checks):** **120 / 120 PASSED** (`fail = 0` on `O, dQ, dK, dV` under `|a - b| <= 0.01 + 0.01|b|` against independent FP32 `allow_tf32=False` chunked reference) with **0 false-positive gauge trips** ([`multiseed_and_fallback.json`](multiseed_and_fallback.json)).
- **10× backward replay:** **24 / 24 PASSED** (`0` race/non-determinism failures).
- **Adversarial out-of-gauge fallback (`safe_fallback=True`):** **8 / 8 PASSED** (`scale_10x`, `shift_plus8`, `tiny_1e-3`, `outlier_spike` × dense & causal) via anti-wrap clamped `_s2_exp2_bf16_clamped`, zero-overhead epilogue `l_i`/accumulator gauge certificate, and self-contained chunked FP32 fallback.

## Layout

- `kernels/flash_tlx_fwd.py` — 2-CTA (`BLOCK_M=512`, `SWAP_Q1_V0`) + 1-CTA (`BLOCK_M=256`, **Blackwell Hardware CLC + L2-grouped LPT**) fixed-shift BF16 forward kernels + runtime gauge certificate & chunked FP32 fallback
- `kernels/flash_tlx_bwd.py` — Unified 2-CTA `PRENORMALIZED_DO` direct-BF16-`dQ` backward kernel + fused `dV`/`dK` prefix residual + chunked FP32 fallback
- `bench/reference.py` — Independent FP32 (`allow_tf32=False`) chunked reference & error checker
- `bench/harness.py` — 24-case 6-permutation L2-flushed CUDA-event harness (both end-to-end and Section 6.1 prepared-launch providers)
- `bench/targets_2610.py` — Table 5 & Table 6 reference figures from `arXiv:2610.02229`
- `modal_app.py` — Isolated Modal B200 runner (`modal.App("flash-attn-b200-tlx")`)
- `REPORT.md` — Full per-case tables, architectural breakdown, and verification report

## Running on Modal B200

```bash
# 5-seed (120-case) + 8-case adversarial out-of-gauge fallback verification:
modal run modal_app.py --mode verify_multiseed --out-json multiseed_and_fallback.json

# Section 6.1 prepared-launch 6-permutation 24-case benchmark:
modal run modal_app.py --mode bench \
  --providers fa4_prep,tlx_2610_prep,our_tlx_prep --perms 6 --warmup 25 --rep 100 \
  --out-json final_24case_6perm_prepared.json

# End-to-end 10x replay verify + 6-permutation 24-case benchmark:
modal run modal_app.py --mode verify_and_bench_all \
  --providers fa4,tlx_2610,our_tlx --perms 6 --warmup 25 --rep 100 \
  --out-json final_24case_6perm_v3.json
```
