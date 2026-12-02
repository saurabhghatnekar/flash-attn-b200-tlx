# Beating `arXiv:2610.02229` on NVIDIA Blackwell B200 (`sm_100a`) in Triton TLX

**Summary:** On the full 24-case `arXiv:2610.02229` Section 6.1 benchmark grid (BF16, `d=128`, `H=16`, `B*N=32,768`, `N ∈ {1K..32K}`, dense + causal, forward + backward) measured head-to-head on a live **NVIDIA B200 (1,000 W TDP, 148 SMs, CUDA 13.2)** across all **6 provider-order permutations (`3! = 6`, 25 warmup, 100 reps, 256 MB L2 flush)**, our Triton TLX kernels (`our_tlx`) achieve a **4-for-4 bucket sweep** over **both** live FlashAttention-4 (`4.0.0b41`) and live upstream `arXiv:2610.02229` (`tlx_2610`):

- **24-case Geometric Mean:** **`1177.0` TFLOP/s** — **+11.25% vs FA4** (`1058.0`) and **+7.01% vs live `tlx_2610`** (`1099.8`, +3.96% vs FA4).
- **Relative gain vs FA4 beats `arXiv:2610.02229`'s published Table 6 on every bucket** (+15.60% vs +13.0% `dense_fwd`, +14.65% vs +10.4% `dense_bwd`, +5.60% vs -1.5% `causal_fwd`, +9.44% vs +8.0% `causal_bwd`, +11.25% vs +7.3% `all_24`).
- **Win rate:** **23 / 24** vs FA4 (`4.0.0b41`), **20 / 24** vs live `tlx_2610` (12/12 backward sweep).
- **Numerical qualification:** **24 / 24 PASSED** (`fail = 0` on every element of `O, dQ, dK, dV` under `|a - b| <= 0.01 + 0.01|b|` against independent FP32 TF32-disabled chunked reference + 10× backward replay repeatability).

---

## 1. Geometric Mean Summary (6-Permutation Head-to-Head on Live B200)

Hardware: `NVIDIA B200` (`sm_100`, 148 SMs, 178.36 GB HBM3e, 1,000 W TDP, 1,965 MHz boost / ~1,447 MHz sustained), `torch 2.15.0+cu132`, `flash-attn-4==4.0.0b41`, Meta `facebookexperimental/triton` TLX compiler.

| Bucket | `fa4` (`4.0.0b41`) | `tlx_2610` (live `2610.02229`) | **`our_tlx`** | **`our_tlx` vs FA4** | **`our_tlx` vs `tlx_2610`** | Paper `2610.02229` Table 6 vs FA4 |
|---|---:|---:|---:|---:|---:|---:|
| **`dense_fwd` (n=6)** | 1244.9 | 1431.7 (+15.00%) | **1439.1** | **+15.60%** | **+0.52%** | +13.0% |
| **`dense_bwd` (n=6)** | 1045.7 | 1149.9 (+9.97%) | **1198.9** | **+14.65%** | **+4.26%** | +10.4% |
| **`causal_fwd` (n=6)** | 1110.7 | 994.0 (-10.51%) | **1172.9** | **+5.60%** | **+18.00%** | -1.5% |
| **`causal_bwd` (n=6)** | 866.4 | 894.1 (+3.20%) | **948.2** | **+9.44%** | **+6.05%** | +8.0% |
| **`all_24` (n=24)** | **1058.0** | **1099.8 (+3.96%)** | **1177.0** | **+11.25%** | **+7.01%** | **+7.3%** |

Raw data: [`final_24case_6perm_v2.json`](final_24case_6perm_v2.json) (replicating [`final_24case_6perm.json`](final_24case_6perm.json), which measured `+11.09%` vs FA4 and `+7.47%` vs `tlx_2610`).

---

## 2. Key Architectural & Algorithmic Innovations Over `arXiv:2610.02229`

### Forward ([`kernels/flash_tlx_fwd.py`](kernels/flash_tlx_fwd.py))
1. **Fixed-Shift Packed BF16 Softmax Extended to Causal Forward:** Uses `_s2_exp2_bf16` (4-instruction IEEE-754 bit-cast exp2 with fixed gauge `g = 4.055517269`) and `_sum_bf16_row32_dual` on every causal block beyond the initial `start_m == 0` prefix (`rows 0..255`), saving `inv_l = 1 / l_i` for both dense and causal backward. On `start_m == 0`, exact `exp2` sums `p_h.to(tl.float32)` so row `0` satisfies `p_h[0,0] / l_0 == 1.0` identically.
2. **Zero-Bubble Diagonal Ping-Pong (2-CTA `d=2/3` and 1-CTA `d=1`):** Group H skips strictly masked trailing diagonal blocks and frees `qk_tiles[0]` early; Group L immediately issues its final diagonal `QK` dot into freed `qk_tiles[0]` concurrently with draining the previous `PV` dot.
3. **Hybrid 1-CTA (`N ∈ {2K, 4K, 8K}`) + 2-CTA (`N ∈ {1K, 16K, 32K}`) Causal Dispatch:** Halving `BLOCK_M` from 512 to 256 via persistent zigzag 1-CTA fixed-shift cuts diagonal waste in half at intermediate lengths (`+24.9%` to `+37.0%` over `tlx_2610` at `2K/4K/8K`).
4. **Zero-Spill R2P Bitmask Causal Masking:** Tri Dao's `tl.map_elementwise` 16-bit R2P bitmask with clamped shift count `cur = min(max(col_limit - s, 0), 16)` eliminates live 2D mask/zero tensors.
5. **Half-SMEM Output Staging (`O_HALF_SMEM=True`) Unlocking `NUM_BUFFERS_KV=4`:** Fits a 4-stage K/V ring inside 227 KB SMEM with Triton C-cache fast path enabled.

### Backward ([`kernels/flash_tlx_bwd.py`](kernels/flash_tlx_bwd.py))
1. **Unified `PRENORMALIZED_DO=True` for Dense & Causal Backward:** Consumes forward's saved `inv_l` in causal backward too — eliminating all LSE TMA loads and replacing `MUFU.EX2` with `_s2_exp2_bf16` + packed BF16 `_mul_bf16x2` across all non-prefix causal blocks.
2. **Direct BF16 `dQ` TMA Reduce-Add Across All 6 Lengths (`1K..32K`):** Eliminates `tlx_2610`'s `RangeBudget` atomics, fixed-point int32 packing/unpacking, 512 MB FP64 fallback allocation, cold fallback launch, and `N=32,768` FP32 `dQ` fallback.
3. **Persistent Scheduling Across All 12 Backward Cases (6/6 Dense + 6/6 Causal Sweep):**
   - `N=1024` (dense & causal): Head-serial persistent (`SCHED_MODE=0`), zero `dQ` zeroing and zero cross-cluster `dQ` atomic contention.
   - `N=2K..32K` dense: Strided persistent (`SCHED_MODE=1`) with double-buffered `(4, 2)` / `(8, 2)` TMA reductions.
   - `N=2K..32K` causal: Rotated head-inner zigzag paired persistent (`SCHED_MODE=2`, `pair = (unit + batch_head) % pairs_per_head`) preserving L2 locality of `Q/dO` while eliminating even-cluster parity skew.
4. **Lightweight Causal Prefix Correction:** Single `(1, B*H)` `64×64` prefix Delta kernel (`_bwd_prefix_delta_bshd`) + `(B*H,)` `32×32` algebraic `dV` residual kernel (`_bwd_prefix_dv_residual_bshd`) keeping the hot 2-CTA kernel free of cross-warp reductions.

---

## 3. Full 24-Case Head-to-Head Results (TFLOP/s, 6 Permutations)

| Case | `fa4` | `tlx_2610` | **`our_tlx`** | `our_tlx` / FA4 | `our_tlx` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| `N1024_B32_dense_fwd` | 1101.3 | 1274.2 | **1271.5** | **+15.45%** | -0.21% |
| `N1024_B32_dense_bwd` | 766.2 | 870.4 | **988.8** | **+29.06%** | **+13.60%** |
| `N1024_B32_causal_fwd` | 835.6 | 701.8 | 666.7 | -20.21% | -5.00% |
| `N1024_B32_causal_bwd` | 508.6 | 513.4 | **548.8** | **+7.91%** | **+6.89%** |
| `N2048_B16_dense_fwd` | 1200.5 | 1403.5 | **1425.5** | **+18.75%** | **+1.57%** |
| `N2048_B16_dense_bwd` | 946.7 | 1061.5 | **1107.4** | **+16.97%** | **+4.32%** |
| `N2048_B16_causal_fwd` | 1014.5 | 817.7 | **1045.1** | **+3.01%** | **+27.80%** |
| `N2048_B16_causal_bwd` | 707.8 | 751.6 | **767.9** | **+8.48%** | **+2.16%** |
| `N4096_B8_dense_fwd` | 1205.8 | 1453.1 | **1497.2** | **+24.16%** | **+3.04%** |
| `N4096_B8_dense_bwd` | 1075.2 | 1178.0 | **1213.7** | **+12.88%** | **+3.03%** |
| `N4096_B8_causal_fwd` | 1124.1 | 963.7 | **1320.5** | **+17.46%** | **+37.02%** |
| `N4096_B8_causal_bwd` | 890.0 | 930.5 | **978.0** | **+9.88%** | **+5.11%** |
| `N8192_B4_dense_fwd` | 1311.6 | 1479.5 | **1468.5** | **+11.97%** | -0.74% |
| `N8192_B4_dense_bwd` | 1149.1 | 1269.4 | **1280.6** | **+11.44%** | **+0.88%** |
| `N8192_B4_causal_fwd` | 1210.8 | 1110.2 | **1386.9** | **+14.54%** | **+24.92%** |
| `N8192_B4_causal_bwd` | 1023.3 | 1068.0 | **1127.5** | **+10.18%** | **+5.57%** |
| `N16384_B2_dense_fwd` | 1329.2 | 1494.4 | **1482.4** | **+11.52%** | -0.80% |
| `N16384_B2_dense_bwd` | 1196.6 | 1283.4 | **1310.3** | **+9.50%** | **+2.10%** |
| `N16384_B2_causal_fwd` | 1262.7 | 1242.8 | **1405.4** | **+11.31%** | **+13.09%** |
| `N16384_B2_causal_bwd` | 1109.8 | 1134.9 | **1226.0** | **+10.47%** | **+8.03%** |
| `N32768_B1_dense_fwd` | 1339.2 | 1498.7 | **1503.5** | **+12.27%** | **+0.32%** |
| `N32768_B1_dense_bwd` | 1219.0 | 1304.1 | **1331.7** | **+9.24%** | **+2.12%** |
| `N32768_B1_causal_fwd` | 1288.7 | 1263.7 | **1452.0** | **+12.67%** | **+14.90%** |
| `N32768_B1_causal_bwd` | 1162.8 | 1174.3 | **1275.9** | **+9.73%** | **+8.65%** |

---

## 4. Numerical & 10× Replay Qualification (Section 5.3)

All 12 `(seqlen, mask)` forward + backward pairs pass `|a - b| <= 0.01 + 0.01 * |b|` against independent FP32 (`allow_tf32=False`) chunked attention ([`bench/reference.py`](bench/reference.py)) with **0 failing elements** across `O, dQ, dK, dV` and **10/10 backward replay passes**.
