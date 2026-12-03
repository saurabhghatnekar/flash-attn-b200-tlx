# Beating `arXiv:2610.02229` on NVIDIA Blackwell B200 (`sm_100a`) in Triton TLX

**Summary:** On the full 24-case `arXiv:2610.02229` Section 6.1 benchmark grid (BF16, `d=128`, `H=16`, `B*N=32,768`, `N ∈ {1K..32K}`, dense + causal, forward + backward) measured head-to-head on a live **NVIDIA B200 (1,000 W TDP, 148 SMs, CUDA 13.2)** across all **6 provider-order permutations (`3! = 6`, 25 warmup, 100 reps, 256 MB L2 flush)**, our Triton TLX kernels (`our_tlx`) sweep **all 4 buckets** and beat **both** live FlashAttention-4 (`4.0.0b41`) and live upstream `arXiv:2610.02229` (`tlx_2610`) under both **end-to-end** and **Section 6.1 prepared-launch** protocols:

- **End-to-End 24-case Geomean ([`final_24case_6perm_v3.json`](final_24case_6perm_v3.json)):** **`1193.2` TFLOP/s** — **+13.20% vs FA4** (`1054.0`, **24 / 24 wins**) and **+8.64% vs live `tlx_2610`** (`1098.3`, **24 / 24 wins**).
- **Prepared-Launch 24-case Geomean ([`final_24case_6perm_prepared.json`](final_24case_6perm_prepared.json)):** **`1192.2` TFLOP/s** — **+12.49% vs FA4** (`1059.8`, **24 / 24 wins**) and **+8.38% vs live `tlx_2610`** (`1100.0`, **22 / 24 wins**, 4/4 buckets).
- **Apples-to-Apples Guarded 24-case Geomean (`safe_fallback=True`, [`results_safe_24case.json`](results_safe_24case.json)):** **`1168.8` TFLOP/s** — **+9.09% vs FA4** (`1071.4`, **22 / 24 wins**) and **+5.04% vs live `tlx_2610`** (`1112.7`, **18 / 24 wins**), with hardware-saturated two-sided clamping (`fma.rn.sat.f32`) and persistent zero-sync CUDA-Graph recovery enabled on every case.
- **Relative gain vs FA4 beats `arXiv:2610.02229` Table 6 on every bucket** under both protocols (`+17.51%–17.82%` vs `+13.0%` `dense_fwd`, `+14.06%–14.88%` vs `+10.4%` `dense_bwd`, `+10.13%–11.03%` vs `-1.5%` `causal_fwd`, `+8.46%–9.29%` vs `+8.0%` `causal_bwd`, `+12.49%–13.20%` vs `+7.3%` `all_24`).
- **Numerical & safety qualification ([`multiseed_and_fallback.json`](multiseed_and_fallback.json)):**
  - **120 / 120 multi-seed checks** (`seed ∈ {0, 1, 2, 3, 4}` × 24 cases): **0 failing elements** on `O, dQ, dK, dV` under `|a - b| <= 0.01 + 0.01|b|` vs independent FP32 (`allow_tf32=False`) reference, **0 false-positive gauge trips**.
  - **24 / 24 × 10× replay:** **100% deterministic pass**.
  - **8 / 8 adversarial out-of-gauge fallback tests** (`scale_10x`, `shift_plus8`, `tiny_1e-3`, `outlier_spike` × dense & causal): **100% pass** with `safe_fallback=True`.

---

## 1. Geometric Mean Summary (6-Permutation Head-to-Head on Live B200)

Hardware: `NVIDIA B200` (`sm_100`, 148 SMs, 178.36 GB HBM3e, 1,000 W TDP, 1,965 MHz boost / ~1,440–1,455 MHz sustained), `torch 2.15.0+cu132`, `flash-attn-4==4.0.0b41`, Meta `facebookexperimental/triton` (`triton-3.9.0`) TLX compiler.

### 1A. End-to-End Protocol (`final_24case_6perm_v3.json`)

| Bucket | `fa4` (`4.0.0b41`) | `tlx_2610` (live `2610.02229`) | **`our_tlx`** | **`our_tlx` vs FA4** | **`our_tlx` vs `tlx_2610`** | Paper `2610` Table 6 vs FA4 |
|---|---:|---:|---:|---:|---:|---:|
| **`dense_fwd` (n=6)** | 1242.8 | 1443.4 (+16.14%) | **1464.3** | **+17.82%** (6/6) | **+1.45%** (6/6) | +13.0% |
| **`dense_bwd` (n=6)** | 1044.5 | 1150.3 (+10.13%) | **1199.9** | **+14.88%** (6/6) | **+4.31%** (6/6) | +10.4% |
| **`causal_fwd` (n=6)** | 1099.9 | 981.9 (-10.73%) | **1221.2** | **+11.03%** (6/6) | **+24.37%** (6/6) | -1.5% |
| **`causal_bwd` (n=6)** | 864.5 | 892.5 (+3.24%) | **944.8** | **+9.29%** (6/6) | **+5.86%** (6/6) | +8.0% |
| **`all_24` (n=24)** | **1054.0** | **1098.3 (+4.20%)** | **1193.2** | **+13.20% (24/24)** | **+8.64% (24/24)** | **+7.3%** |

### 1B. Section 6.1 Prepared-Launch Protocol (`final_24case_6perm_prepared.json`)

Descriptor creation, output/workspace buffer allocation, and FA4 scheduler metadata are hoisted outside the timed CUDA-event loop for all three providers (`fa4_prep`, `tlx_2610_prep`, `our_tlx_prep`).

| Bucket | `fa4_prep` | `tlx_2610_prep` | **`our_tlx_prep`** | **`our_tlx_prep` vs FA4** | **`our_tlx_prep` vs `tlx_2610`** | Paper `2610` Table 6 vs FA4 |
|---|---:|---:|---:|---:|---:|---:|
| **`dense_fwd` (n=6)** | 1240.3 | 1424.6 (+14.85%) | **1457.5** | **+17.51%** (6/6) | **+2.31%** (5/6) | +13.0% |
| **`dense_bwd` (n=6)** | 1051.1 | 1151.7 (+9.57%) | **1198.9** | **+14.06%** (6/6) | **+4.10%** (5/6) | +10.4% |
| **`causal_fwd` (n=6)** | 1111.3 | 993.1 (-10.63%) | **1223.9** | **+10.13%** (6/6) | **+23.24%** (6/6) | -1.5% |
| **`causal_bwd` (n=6)** | 870.9 | 898.5 (+3.17%) | **944.6** | **+8.46%** (6/6) | **+5.13%** (6/6) | +8.0% |
| **`all_24` (n=24)** | **1059.8** | **1100.0 (+3.79%)** | **1192.2** | **+12.49% (24/24)** | **+8.38% (22/24)** | **+7.3%** |

---

## 2. Key Architectural & Algorithmic Innovations Over `arXiv:2610.02229`

### Forward ([`kernels/flash_tlx_fwd.py`](kernels/flash_tlx_fwd.py))
1. **Blackwell Hardware CLC + L2-Grouped LPT Scheduling (`1-CTA`, `N ∈ {1K..16K}` causal):** Replaces static zigzag scheduling with native `tlx.clc_create_context` / `clc_producer` / `clc_consumer` dynamic work-stealing across all 148 SMs in Longest-Processing-Time-first (`start_m` descending) order, grouped into ~32 MB L2 head cohorts (`LPT_GROUP_H = 64` @ 1K, `16` @ 2K/4K, `8` @ 8K, `4` @ 16K). This combines dynamic tail balancing (<2.5 µs tail vs ~15 µs static zigzag) with near-100% L2 K/V reuse across M-tiles, turning `N=1024 causal_fwd` from a loss into a **+6.4% to +6.6% win over FA4** (**+24% over `tlx_2610`**) and lifting `causal_fwd` geomean to **+10.1%–11.0% over FA4** (**+23.2%–24.4% over `tlx_2610`**).
2. **Fixed-Shift Packed BF16 Softmax Extended to Causal Forward:** Uses `_s2_exp2_bf16` (4-instruction IEEE-754 bit-cast exp2 with fixed gauge `g = 4.055517269`) and `_sum_bf16_row32_dual` across all causal tiles beyond `start_m == 0` (`rows 0..255`), saving `inv_l = 1 / l_i` so causal backward also runs `PRENORMALIZED_DO=True`.
3. **Zero-Bubble Diagonal Ping-Pong & Early `qk_empties[1]` Release:** Group H skips strictly masked trailing diagonal blocks (`d=1` in 1-CTA, `d=2,3` in 2-CTA) and frees `qk_tiles[0]` early; Group L immediately releases `qk_empties[1]` before ping-ponging its final diagonal `QK` dot into freed `qk_tiles[0]` concurrently with draining the prior `PV` dot.
4. **Zero-Spill R2P Bitmask Causal Masking:** 16-bit R2P bitmask via `tl.map_elementwise` with clamped shift count `cur = min(max(col_limit - s, 0), 16)` eliminates live 2D mask/zero tensors.
5. **2-CTA `SWAP_Q1_V0` Preload Overlap & Half-SMEM Output Staging (`O_HALF_SMEM=True`):** Loads `Q0 → V[0] → Q1` in Task 4 so `V[0]` overlaps waiting on `q_empties[1]`, and packs `NUM_BUFFERS_KV=4` inside 227 KB SMEM for long sequences (`N=32K` dense & causal) with Triton C-cache fast path enabled.
6. **Runtime Out-of-Gauge Certificate & Zero-Sync CUDA-Graph Recovery (`safe_fallback=True`):** Uses hardware-saturated two-sided `_s2_exp2_bf16_clamped` (`fma.rn.sat.f32` × 2 + `fma.rn.f32x2`, 0 `FMNMX` instructions, mapping `[0, 1] -> [0x4B400000, 0x4B407B00]`, also enabled in guarded backward) so extreme positive and negative logits saturate monotonically without upper or lower borrow-wrap, checked once in the epilogue (`1e-7 < l_i < 1e6` and `|sum(acc)| < 1e20`) and repaired on-device via persistent 1-wave `tf32x3` Tensor-Core sparse recovery with zero CPU sync.

### Backward ([`kernels/flash_tlx_bwd.py`](kernels/flash_tlx_bwd.py))
1. **Unified `PRENORMALIZED_DO=True` for Dense & Causal Backward:** Consumes forward's saved `inv_l` in causal backward — eliminating LSE TMA loads and replacing `MUFU.EX2` with `_s2_exp2_bf16` + packed BF16 `_mul_bf16x2` across all non-prefix blocks.
2. **Direct BF16 `dQ` TMA Reduce-Add Across All 6 Lengths (`1K..32K`):** Eliminates `tlx_2610`'s `RangeBudget` atomics, fixed-point int32 packing/unpacking, 512 MB FP64 fallback allocation, cold fallback launch, and `N=32,768` FP32 `dQ` fallback.
3. **Persistent Scheduling Across All 12 Backward Cases (6/6 Dense + 6/6 Causal Sweep):**
   - `N=1024` (dense & causal): Head-serial persistent (`SCHED_MODE=0`), zero `dQ` zeroing and zero cross-cluster `dQ` atomic contention (**+29.8%–31.6% vs FA4** on `N=1024 dense_bwd`).
   - `N=2K..32K` dense: Strided persistent (`SCHED_MODE=1`) with double-buffered `(4, 2)` / `(8, 2)` TMA reductions.
   - `N=2K..32K` causal: Rotated head-inner zigzag paired persistent (`SCHED_MODE=2`, `pair = (unit + batch_head) % pairs_per_head`) preserving L2 locality of `Q/dO` while eliminating even-cluster parity skew.
4. **Fused Causal Prefix `dV` + `dK` Algebraic Residual:** Single `(1, B*H)` `64×64` prefix Delta kernel (`_bwd_prefix_delta_bshd`) + single fused `(B*H,)` `32×32` `dV`/`dK` residual kernel (`_bwd_prefix_dv_residual_bshd`), achieving 0 failures across all 120 multi-seed checks with zero extra kernel launches.

---

## 3. Full 24-Case Head-to-Head Results (TFLOP/s, 6 Permutations)

### 3A. End-to-End (`final_24case_6perm_v3.json`) — **24/24 vs FA4, 24/24 vs `tlx_2610`**

| Case | `fa4` | `tlx_2610` | **`our_tlx`** | `our_tlx` / FA4 | `our_tlx` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| `N1024_B32_dense_fwd` | 1073.4 | 1313.1 | **1342.7** | **+25.09%** | **+2.25%** |
| `N1024_B32_dense_bwd` | 763.4 | 872.6 | **1004.6** | **+31.60%** | **+15.13%** |
| `N1024_B32_causal_fwd` | 789.5 | 680.6 | **839.9** | **+6.38%** | **+23.41%** |
| `N1024_B32_causal_bwd` | 510.3 | 519.0 | **540.0** | **+5.82%** | **+4.05%** |
| `N2048_B16_dense_fwd` | 1181.3 | 1409.1 | **1454.1** | **+23.09%** | **+3.19%** |
| `N2048_B16_dense_bwd` | 945.2 | 1063.8 | **1103.7** | **+16.77%** | **+3.75%** |
| `N2048_B16_causal_fwd` | 1001.9 | 780.0 | **1104.6** | **+10.25%** | **+41.62%** |
| `N2048_B16_causal_bwd` | 708.4 | 743.8 | **766.4** | **+8.19%** | **+3.04%** |
| `N4096_B8_dense_fwd` | 1241.2 | 1473.2 | **1514.0** | **+21.98%** | **+2.77%** |
| `N4096_B8_dense_bwd` | 1075.0 | 1177.1 | **1210.6** | **+12.61%** | **+2.85%** |
| `N4096_B8_causal_fwd` | 1137.6 | 959.0 | **1306.6** | **+14.86%** | **+36.25%** |
| `N4096_B8_causal_bwd` | 880.4 | 920.0 | **974.3** | **+10.66%** | **+5.90%** |
| `N8192_B4_dense_fwd` | 1317.0 | 1478.7 | **1480.5** | **+12.41%** | **+0.12%** |
| `N8192_B4_dense_bwd` | 1148.0 | 1267.2 | **1276.7** | **+11.21%** | **+0.75%** |
| `N8192_B4_causal_fwd` | 1209.5 | 1124.0 | **1376.0** | **+13.76%** | **+22.42%** |
| `N8192_B4_causal_bwd` | 1021.2 | 1064.9 | **1128.4** | **+10.50%** | **+5.96%** |
| `N16384_B2_dense_fwd` | 1329.5 | 1498.5 | **1498.7** | **+12.73%** | **+0.01%** |
| `N16384_B2_dense_bwd` | 1197.6 | 1285.1 | **1312.7** | **+9.61%** | **+2.15%** |
| `N16384_B2_causal_fwd` | 1258.6 | 1244.6 | **1361.2** | **+8.15%** | **+9.37%** |
| `N16384_B2_causal_bwd` | 1105.3 | 1135.3 | **1225.0** | **+10.83%** | **+7.90%** |
| `N32768_B1_dense_fwd` | 1337.6 | 1497.3 | **1502.9** | **+12.36%** | **+0.37%** |
| `N32768_B1_dense_bwd` | 1217.3 | 1301.7 | **1326.4** | **+8.96%** | **+1.90%** |
| `N32768_B1_causal_fwd` | 1292.6 | 1258.4 | **1461.1** | **+13.04%** | **+16.11%** |
| `N32768_B1_causal_bwd` | 1161.8 | 1177.0 | **1275.9** | **+9.82%** | **+8.40%** |

### 3B. Prepared-Launch (`final_24case_6perm_prepared.json`) — **24/24 vs FA4, 22/24 vs `tlx_2610`**

| Case | `fa4_prep` | `tlx_2610_prep` | **`our_tlx_prep`** | `our_tlx_prep` / FA4 | `our_tlx_prep` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| `N1024_B32_dense_fwd` | 1061.9 | 1244.1 | **1327.6** | **+25.02%** | **+6.71%** |
| `N1024_B32_dense_bwd` | 773.6 | 878.2 | **1004.1** | **+29.79%** | **+14.34%** |
| `N1024_B32_causal_fwd` | 799.5 | 686.4 | **852.6** | **+6.64%** | **+24.21%** |
| `N1024_B32_causal_bwd` | 513.4 | 521.9 | **541.6** | **+5.50%** | **+3.77%** |
| `N2048_B16_dense_fwd` | 1159.6 | 1416.1 | **1452.6** | **+25.27%** | **+2.58%** |
| `N2048_B16_dense_bwd` | 956.7 | 1057.3 | **1109.3** | **+15.95%** | **+4.92%** |
| `N2048_B16_causal_fwd` | 1037.8 | 822.7 | **1090.1** | **+5.04%** | **+32.50%** |
| `N2048_B16_causal_bwd` | 713.0 | 753.4 | **771.4** | **+8.20%** | **+2.39%** |
| `N4096_B8_dense_fwd` | 1246.9 | 1420.1 | **1474.8** | **+18.28%** | **+3.85%** |
| `N4096_B8_dense_bwd` | 1078.3 | 1172.6 | **1202.5** | **+11.52%** | **+2.55%** |
| `N4096_B8_causal_fwd` | 1130.3 | 967.9 | **1297.6** | **+14.79%** | **+34.06%** |
| `N4096_B8_causal_bwd` | 894.8 | 934.1 | **977.4** | **+9.24%** | **+4.64%** |
| `N8192_B4_dense_fwd` | 1309.1 | 1478.1 | **1484.1** | **+13.37%** | **+0.41%** |
| `N8192_B4_dense_bwd` | 1146.7 | 1264.6 | **1262.1** | **+10.07%** | -0.20% |
| `N8192_B4_causal_fwd` | 1226.6 | 1124.9 | **1387.3** | **+13.11%** | **+23.33%** |
| `N8192_B4_causal_bwd` | 1027.2 | 1066.4 | **1118.3** | **+8.87%** | **+4.87%** |
| `N16384_B2_dense_fwd` | 1335.1 | 1492.8 | **1488.1** | **+11.46%** | -0.31% |
| `N16384_B2_dense_bwd` | 1203.4 | 1293.9 | **1315.5** | **+9.31%** | **+1.67%** |
| `N16384_B2_causal_fwd` | 1260.9 | 1231.7 | **1368.1** | **+8.50%** | **+11.07%** |
| `N16384_B2_causal_bwd` | 1108.4 | 1137.8 | **1211.4** | **+9.29%** | **+6.47%** |
| `N32768_B1_dense_fwd` | 1356.8 | 1513.9 | **1526.2** | **+12.49%** | **+0.81%** |
| `N32768_B1_dense_bwd` | 1224.2 | 1309.5 | **1335.2** | **+9.07%** | **+1.96%** |
| `N32768_B1_causal_fwd` | 1298.8 | 1267.2 | **1468.6** | **+13.07%** | **+15.89%** |
| `N32768_B1_causal_bwd` | 1170.1 | 1180.8 | **1284.1** | **+9.74%** | **+8.75%** |

---

## 4. Numerical Qualification, Multi-Seed & Adversarial Stress Tests (Section 5.3)

All checks compare against an independent TF32-disabled FP32 chunked reference ([`bench/reference.py`](bench/reference.py)) under `|a - b| <= 0.01 + 0.01 * |b|`:

1. **5-Seed Multi-Seed Sweep ([`multiseed_and_fallback.json`](multiseed_and_fallback.json)):** `seed ∈ {0, 1, 2, 3, 4}` × all 12 `(seqlen, mask)` fwd+bwd pairs = **120 / 120 cases PASSED** with **0 element failures** on `O, dQ, dK, dV` and **0 false-positive gauge trips** (`safe_fallback=True`).
2. **10× Replay Repeatability ([`final_24case_6perm_v3.json`](final_24case_6perm_v3.json)):** **24 / 24 PASSED** (`replay=True`, 0 non-determinism failures across 10 consecutive backward executions).
3. **Adversarial Out-of-Gauge Fallback Stress Tests (`N=2048, B=4, H=16, d=128`, `safe_fallback=True`):**

| Distribution | Mask | Gauge Tripped? | Status | `O` fail / max_abs | `dQ` fail / max_abs | `dK` fail / max_abs | `dV` fail / max_abs |
|---|---|---:|---:|---:|---:|---:|---:|
| `scale_10x` (`10× Q, K`) | Dense | Yes | **PASS** | `0 / 1.56e-2` | `0 / 1.25e-1` | `0 / 1.23e-1` | `0 / 3.12e-2` |
| `scale_10x` (`10× Q, K`) | Causal | Yes | **PASS** | `0 / 1.54e-2` | `0 / 1.25e-1` | `0 / 1.19e-1` | `0 / 4.21e-2` |
| `shift_plus8` (`Q+8, K+8`) | Dense | Yes | **PASS** | `0 / 1.56e-2` | `0 / 1.48e-2` | `0 / 5.00e-1` | `0 / 3.87e-1` |
| `shift_plus8` (`Q+8, K+8`) | Causal | Yes | **PASS** | `0 / 1.50e-2` | `0 / 1.56e-2` | `0 / 4.98e-1` | `0 / 2.49e-1` |
| `tiny_1e-3` (`1e-3× Q, K`) | Dense | No (in-gauge) | **PASS** | `0 / 8.12e-4` | `0 / 1.70e-6` | `0 / 1.20e-6` | `0 / 9.87e-4` |
| `tiny_1e-3` (`1e-3× Q, K`) | Causal | No (in-gauge) | **PASS** | `0 / 7.81e-3` | `0 / 1.72e-5` | `0 / 2.08e-5` | `0 / 1.73e-2` |
| `outlier_spike` (`25.0` token) | Dense | Yes | **PASS** | `0 / 7.81e-3` | `0 / 3.13e-2` | `0 / 1.53e-2` | `0 / 2.31e-1` |
| `outlier_spike` (`25.0` token) | Causal | Yes | **PASS** | `0 / 7.81e-3` | `0 / 6.25e-2` | `0 / 1.51e-2` | `0 / 2.30e-1` |

---

## 5. Zero-Sync CUDA-Graph Recovery, GQA/MQA & Arbitrary Sequence Lengths

Verified on live B200 ([`bench/verify_production.py`](bench/verify_production.py), [`results_production_verify.json`](results_production_verify.json) + [`results_ablations_and_gqa.json`](results_ablations_and_gqa.json)):

- **Zero-Sync CUDA-Graph Capture & Replay (14 / 14 PASS; 38 / 38 Total Suite PASS):** Forward + backward (`safe_fallback=True`) are captured inside a single `torch.cuda.CUDAGraph()` (strictly forbidding any `.item()` CPU sync) and replayed across `normal_gaussian`, `single_head_spike` (exact `1/32` head isolation!), `scale_10x`, `shift_plus8`, `tiny_1e-3`, `shift_underflow`, and `neg_outlier_m500` (exact `1/32` head isolation against `-500` lower borrow-wrap!) across dense & causal with **0 failing elements** via persistent 1-wave ($\le 148$-CTA) mantissa-preserving `(m_i, inv_l)` recovery ([`kernels/flash_tlx_recovery.py`](kernels/flash_tlx_recovery.py)). Interleaved fast-path overhead across `1K–32K` (`0` false trips): **`+0.39%` median backward** (`-1.98%` to `+4.55%`), **`+3.68%` median dense forward**, and **`+0.86%–2.16%`** on `16K–32K` causal forward.
- **GQA / MQA Generality (11 / 11 PASS):** Supports arbitrary `H_q % H_kv == 0` (`2:1, 4:1, 8:1, 16:1 MQA`) across dense & causal forward/backward + single-KV-head spike isolation. Uses FP32 TMA `store_reduce="add"` for `dK/dV` (reusing the exact 32 KB SMEM footprint via `2×(128,32)` FP32 staging) plus `PREFIX_N=128` for `GQA_RATIO >= 8` to neutralize $\sqrt{G}$ causal early-key variance amplification.
- **Arbitrary Sequence Lengths (12 / 12 PASS) & Autograd (1 / 1 PASS):** Supports any `N` (`N % 512 != 0`, verified on `N ∈ {300, 768, 1500, 3000, 5000}` dense & causal, MHA & GQA, plus spike recovery) via 512-aligned padded buffers with R2P tail masking (`HAS_TAIL_MASK=True`), exposed via drop-in [`flash_tlx_attn`](kernels/flash_tlx_autograd.py).

---

## 6. Waterfall Ablations, 4-Way SOTA (cuDNN 9.x / FA4 / `tlx_2610`) & GQA Benchmarks

Measured on live B200 ([`bench/ablations.py`](bench/ablations.py), [`results_ablations_and_gqa.json`](results_ablations_and_gqa.json)):

### 6A. 4-Way SOTA 24-Case Geomean (`cuDNN 9.x` vs `FA4` vs `tlx_2610` vs `our_tlx`)

| Provider | 24-Case Geomean (`TFLOP/s`) | `our_tlx` Speedup | `our_tlx` Wins |
|---|---:|---:|---:|
| **FlashAttention-4 (`4.0.0b41`)** | `1060.3` | **+14.56%** | **24 / 24** |
| **NVIDIA cuDNN 9.x (`fort_native_sdpa_sm100`)** | `1066.0` | **+13.95%** | **22 / 24** |
| **Live `arXiv:2610.02229` (`tlx_2610`)** | `1111.5` | **+9.28%** | **22 / 24** |
| **`our_tlx`** | **`1214.7`** | — | **#1 overall** |

### 6B. Causal Forward Waterfall Ablation (`TFLOP/s`, 3-Round Interleaved Median)

| Stage (`causal_fwd`) | `N=1024` | `N=4096` | `N=16384` | `N=32768` |
|---|---:|---:|---:|---:|
| `cuDNN 9.x` (baseline) | `828.3` | `1120.0` | `1237.8` | `1255.5` |
| `FA4 4.0.0b41` (baseline) | `894.4` | `1157.6` | `1299.2` | `1322.0` |
| `tlx_2610` (baseline) | `695.2` | `981.2` | `1285.4` | `1267.4` |
| `+ 2-CTA fixed-shift BF16 + d=2/3 ping-pong` | `726.3` | `1215.4` | **`1554.4`** | `1483.0` |
| `+ 1-CTA static zigzag` | `679.8` | **`1388.3`** | `1468.1` | `1485.9` |
| `+ 1-CTA CLC global LPT (LPT_GROUP_H=0)` | `850.9` | `1256.4` | `1351.5` | `1404.0` |
| **`+ 1-CTA CLC L2-grouped LPT`** | `909.2` | `1214.0` | `1289.7` | `1435.5` |
| **`+ auto dispatch (fast)`** | **`919.4`** | `1190.1` | `1415.4` | **`1490.1`** |
| `+ zero-sync CUDA-Graph recovery (safe_fallback=True)` | `709.2` | `1059.1` | `1425.4` | `1462.5` |

### 6C. GQA Head-to-Head (`4:1` & `8:1`, `our_tlx` vs `FA4` vs `cuDNN 9.x`, `TFLOP/s`)

Unified post-fix run with query-parallel `_bwd_prefix_dv_residual_bshd` ([`results_gqa_fix.json`](results_gqa_fix.json)): **19 / 24 wins vs FA4 (`+9.0%` geomean)** and **22 / 24 wins vs cuDNN 9.x (`+12.4%` geomean)** across all `N ∈ {1024, 4096, 16384}` (sweeping 16/16 cases at `4K` & `16K`, while `N=1024` causal backward trails FA4 due to the fixed `P=32/128` prefix residual):

| Workload | `cuDNN 9.x` | `FA4` | **`our_tlx`** | vs FA4 | vs cuDNN |
|---|---:|---:|---:|---:|---:|
| `GQA 4:1 (16×4) N=1024 causal_bwd` | `584.8` | **`645.1`** | `493.9` | `-23.4%` | `-15.5%` |
| `GQA 4:1 (16×4) N=4096 dense_fwd` | `1506.8` | `1252.6` | **`1708.0`** | **+36.4%** | **+13.4%** |
| `GQA 4:1 (16×4) N=4096 causal_fwd` | `1293.3` | `1296.9` | **`1512.4`** | **+16.6%** | **+16.9%** |
| `GQA 4:1 (16×4) N=4096 causal_bwd` | `975.3` | `913.2` | **`996.3`** | **+9.1%** | **+2.1%** |
| `GQA 4:1 (16×4) N=16384 causal_fwd` | `1332.9` | `1316.0` | **`1636.3`** | **+24.3%** | **+22.8%** |
| `GQA 4:1 (16×4) N=16384 causal_bwd` | `1096.2` | `1118.9` | **`1212.3`** | **+8.3%** | **+10.6%** |
| `GQA 8:1 (16×2) N=1024 causal_bwd` | `585.4` | **`599.0`** | `394.8` | `-34.1%` | `-32.6%` |
| `GQA 8:1 (16×2) N=4096 dense_fwd` | `1518.3` | `1186.4` | **`1719.9`** | **+45.0%** | **+13.3%** |
| `GQA 8:1 (16×2) N=4096 causal_bwd` | `968.5` | `871.3` | **`1017.7`** | **+16.8%** | **+5.1%** |
| `GQA 8:1 (16×2) N=16384 causal_fwd` | `1276.8` | `1323.1` | **`1571.9`** | **+18.8%** | **+23.1%** |
| `GQA 8:1 (16×2) N=16384 dense_bwd` | `1116.4` | `1128.4` | **`1289.0`** | **+14.2%** | **+15.5%** |
| `GQA 8:1 (16×2) N=16384 causal_bwd` | `1093.8` | `1117.7` | **`1202.6`** | **+7.6%** | **+9.9%** |

---

## 7. Hardware-Counter Attribution & Formal Error Analysis

- **Live `ncu` PMU Counters, SASS/PTX Mix & Sustained Roofline:** Full silicon-level attribution in [`docs/HARDWARE_ATTRIBUTION.md`](docs/HARDWARE_ATTRIBUTION.md) ([`results_ncu_counters.json`](results_ncu_counters.json), [`results_hw_attribution.json`](results_hw_attribution.json)):
  - `N=1024 causal_fwd` L2-grouped CLC vs Global LPT: **`lts__t_sector_hit_rate` jumps 102× (`0.30% → 30.69%`)**, DRAM bandwidth drops `-29.2 pp` (`73.97% → 44.81%`).
  - `N=4096 causal_fwd`: **`83.50%` active Tensor Core cycles** (`+8.0 pp` vs FA4 `75.54%`, `+8.6 pp` vs cuDNN `74.92%`).
  - `N=4096 causal_bwd`: eliminates `tlx_2610`'s `82.4 us` RangeBudget unpack + cold launch and FA4's `60.3 us` DRAM-bound (`79.0%` BW) FP32 `dQ` postprocess pass.
  - Sustained roofline & 3-round interleaved power efficiency: **`87.5%` of sustained dense BF16 peak** at `N=16384 dense_fwd` (`1,501.7 TFLOP/s` at `1,416 MHz`, `980.9 W` -> `1.531 TF/W`), delivering **`+8.1%` to `+12.0%` higher interleaved `TFLOP/W`** than FA4 (`+5.4%` to `+13.9%` vs cuDNN 9.x) at matched `967–988 W` TDP; consistent with interleaved full-step training telemetry (`+2.0%` to `+7.4%` `tok/s/W`, Section 8B).
- **Formal Error Analysis (Theorems 1–4):** Full mathematical derivations and live B200 empirical proofs in [`docs/FORMAL_ERROR_ANALYSIS.md`](docs/FORMAL_ERROR_ANALYSIS.md) ([`results_error_analysis.json`](results_error_analysis.json)) — including the `40,001`-point `[-1000, +1000]` two-sided `fma.rn.sat.f32` proof (`0` lower/upper wraps) and **34 / 34** soundness across the 2D `(scale × shift)` logit plane.

---

## 8. Real Multi-Layer Transformer Training Validation (200 Steps on B200)

Trained a 6-layer Llama/Qwen-style Causal LM (`d_model=2048, H_q=16, d_head=128, d_ff=5504, N=2048, B=4`, RoPE, SwiGLU, RMSNorm, AdamW + cosine LR, repeating induction motifs) from identical weights & batches ([`bench/train_validation.py`](bench/train_validation.py), [`results_train_validation.json`](results_train_validation.json)):

| Architecture | Backend | Loss (`step 0 → 200`) | `max \|Δloss vs FA4\|` | `mean \|Δloss vs FA4\|` | `50-step max \|Δ vs FP32\|` | Fallback Trip Rate | Throughput (`tok/s`) |
|---|---|---|---:|---:|---:|---:|---:|
| **4:1 GQA + QK-Norm** | **`our_tlx (safe)`** | `9.1755 → 6.2386` | **`5.41e-4`** | **`9.63e-5`** | `4.018e-2` | **`0 / 19,200 (0.000%)`** | `257,651` |
| | `our_tlx (fast)` | `9.1755 → 6.2386` | `5.01e-4` | — | — | — | `260,164` |
| | `FA4 (4.0.0b41)` | `9.1755 → 6.2387` | `0` | `0` | `4.015e-2` | — | `261,405` |
| **MHA + No QK-Norm** | **`our_tlx (safe)`** | `9.1762 → 6.2386` | **`1.79e-3`** | **`9.71e-5`** | **`3.981e-2`** | **`701 / 76,800 (0.913%)`** | `272,188` |
| | `our_tlx (fast)` | `9.1762 → 6.2387` | `1.84e-3` | — | — | — | **`277,490`** |
| | `FA4 (4.0.0b41)` | `9.1762 → 6.2386` | `0` | `0` | `3.983e-2` | — | `277,239` |

On `MHA + No QK-Norm`, unconstrained Layers 2 and 4 tripped the dynamic-range guard on `0.913%` of head evaluations (`per_layer = [0, 0, 382, 0, 319, 0]`); zero-sync Tensor-Core sparse recovery repaired those heads on-device with `< 1.8%` step overhead (`30.10 ms` vs `29.52 ms`), matching FA4 to `0.0000` final loss and tracking FP32 SDPA slightly closer than FA4 (`3.981e-2` vs `3.983e-2`).

### 8B. End-to-End Long-Context Training Throughput & Energy Efficiency (`N=16K–32K` on B200)

At `N=2048`, attention is only `~5%` of total Transformer step time (dominated by linear projections, SwiGLU MLP, cross-entropy, and AdamW), so end-to-end throughput is Amdahl-limited to parity with FA4. To measure real end-to-end training gains where attention becomes a major cost (`25%–54%` of step time), [`bench/bench_longctx_train.py`](bench/bench_longctx_train.py) benchmarks 5 full 6-layer training workloads (`d=2048, H_q=16, d_head=128, d_ff=5504, B·N=32,768 tok/step`, full forward + loss + backward + grad clip + AdamW, median of 3 interleaved rounds × 12 steps, 20 Hz `nvidia-smi` power sampling, [`results_longctx_train.json`](results_longctx_train.json)):

| Workload (`6L, B·N=32,768`) | `cuDNN 9.x` (`ms/step`) | `FA4` (`ms/step`) | **`our_tlx (safe)`** | **`our_tlx (fast)`** | Safe vs FA4 / cuDNN | Fast vs FA4 / cuDNN | Safe `tok/s/W` vs FA4 | `trips` / `Δloss₀` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LLM Causal `16K` GQA 4:1** (`B=2`) | `145.38` | `143.41` | **`140.55`** (`233.1K`) | **`140.07`** (`233.9K`) | **+2.03% / +3.44%** | **+2.38% / +3.79%** | **+3.69%** (`244.8`) | `0` / `2.1e-5` |
| **LLM Causal `32K` GQA 4:1** (`B=1`) | `182.67` | `179.25` | **`174.39`** (`187.9K`) | **`174.57`** (`187.7K`) | **+2.79% / +4.75%** | **+2.68% / +4.64%** | **+2.01%** (`193.0`) | `0` / `9.5e-6` |
| **LLM Causal `32K` MHA** (`B=1`) | `202.58` | `200.69` | **`193.60`** (`169.3K`) | **`192.39`** (`170.3K`) | **+3.66% / +4.64%** | **+4.32% / +5.30%** | **+2.34%** (`173.9`) | `0` / `9.5e-7` |
| **DiT Dense `16K` MHA** (`B=2`) | `198.63` | `194.25` | **`186.81`** (`175.4K`) | **`185.54`** (`176.6K`) | **+3.99% / +6.33%** | **+4.70% / +7.06%** | **+2.66%** (`178.7`) | `0` / `1.2e-7` |
| **DiT Dense `32K` MHA** (`B=1`) | `273.77` | `265.83` | **`252.84`** (`129.6K`) | **`251.52`** (`130.3K`) | **+5.14% / +8.28%** | **+5.69% / +8.85%** | **+5.23%** (`132.7`) | `0` / `9.5e-7` |

- **5 / 5 end-to-end training sweep** across every single interleaved round (zero round overlap with FA4 or cuDNN 9.x), with `0` recovery trips and `≤ 2.1e-5` initial loss parity.
- **Exact Amdahl's Law match:** On `DiT Dense 32K MHA`, non-attention cost is `~122.7 ms` (`46%`) and attention is `~143.1 ms` (`54%` of step); `our_tlx` trims `13.0–14.3 ms/step` off FA4 (`20.9–22.3 ms/step` off cuDNN), delivering **`+5.14%` to `+5.69%` full-step wall-clock speedup over FA4** (**`+8.28%` to `+8.85%` over cuDNN 9.x**) and **`+5.23%` to `+7.38%` higher `tok/s/W`** (`132.7–135.4` vs `126.1 tok/s/W`).
- **Near-zero production safety tax:** At `32K`, `safe_fallback=True` adds `≤ 0.65%` step time over `safe_fallback=False` (`0.0%` within noise on `llm_causal_32k_gqa4`, `0.52%` on `dit_dense_32k_mha`).

### 8C. Real-Corpus FineWeb-10B Pretraining (`1,500` Steps, `24.58M` GPT-2 Tokens on B200)

Trained a 6-layer Llama-3/Qwen-3 Causal LM (`vocab=50,304` tied, `d=2048, H_q=16, d_head=128, d_ff=5504`, RoPE $\theta=500\text{k}$, SwiGLU, RMSNorm; 369M GQA / 407M MHA) on real GPT-2 tokenized FineWeb-10B (`kjj0/fineweb10B-gpt2`, `B=8, N=2048`, `16,384 tok/step`, `1,500` steps = `24.58M` train tokens, `524,288` held-out validation tokens evaluated every 100 steps, `lr=6e-4`; [`bench/train_fineweb.py`](bench/train_fineweb.py), [`results_train_fineweb.json`](results_train_fineweb.json)):

| Architecture | Backend | Final Val Loss | Final Val PPL | `ΔVal Loss vs FA4` | Step Time (`ms`) | Peak Causal Logit | Recovery Trip Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **GQA 4:1 + QK-Norm** (369M) | **`our_tlx (safe)`** | **`5.2047`** | **`182.13`** | `+5.13e-3` (`+0.098%` loss / `+0.51%` PPL) | `69.57` (`-0.6%`) | `10.9` | **`0 / 288,000 (0.0000%)`** |
| | `FA4 (4.0.0b41)` | `5.1996` | `181.20` | `0` | `69.14` | `11.0` | — |
| **MHA + No QK-Norm** (407M) | **`our_tlx (safe)`** | **`5.5179`** | **`249.12`** | **`-3.46e-3`** | `98.63` (`1.49×` slower) | `645.8` (5× wrap!) | **`95.33%` (100% after step 200)** |
| | `FA4 (4.0.0b41)` | `5.5214` | `249.98` | `0` | `66.15` | `569.0` | — |

**Key Practical Finding:** With QK-Norm, real FineWeb-10B logits stay strictly bounded at `5.5 → 10.9` across `24.58M` tokens (`0.0000%` trips, full speed, and `67 PPL` better quality than No-QK-Norm). Without QK-Norm at `lr=6e-4`, logits in *both* FA4 and `our_tlx` explode past `569–646` (nearly 5× Theorem 1's `s=131.1` BF16 wrap cliff): our zero-sync guard prevents NaN divergence and matches FA4 quality (`PPL 249.12` vs `249.98`), but stays permanently in exact recovery from step 201 onward (`1.49×` slower than FA4), proving that bounded logits (e.g., QK-Norm) are required to stay on the fixed-shift fast path.

---

## 9. Figures & Verification Plots

- High-resolution B200 benchmark, `ncu` PMU, formal error analysis, GQA/energy, and FineWeb/32K training figures are archived in [`docs/figures/`](docs/figures/).


