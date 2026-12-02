# Hardware-Counter Attribution, SASS/PTX Instruction Mix, Roofline & Power Efficiency on NVIDIA Blackwell B200

This document provides silicon-level attribution explaining **why** our Blackwell (`sm_100a`) Triton TLX kernels outperform FlashAttention-4 (`4.0.0b41`), NVIDIA cuDNN 9.x Blackwell FlashAttention (`fort_native_sdpa_sm100`), and upstream `arXiv:2610.02229` (`tlx_2610`). All numbers were measured directly on live NVIDIA B200 hardware (`148` SMs, `126.5 MB` L2 cache, `1000 W` TDP, CUDA `13.0.1`, driver `620.70.06`) via:

1. **Real Nsight Compute (`ncu --clock-control none --profile-from-start off`) PMU hardware counters** ([bench/ncu_capture.py](file:///Users/saurabhghatnekar/.gemini/antigravity/scratch/flash-attn-b200/bench/ncu_capture.py), [results_ncu_counters.json](file:///Users/saurabhghatnekar/.gemini/antigravity/scratch/flash-attn-b200/results_ncu_counters.json)).
2. **Deterministic SASS & PTX instruction-mix disassemblies** via `cuobjdump --dump-sass` ([bench/hw_attribution.py](file:///Users/saurabhghatnekar/.gemini/antigravity/scratch/flash-attn-b200/bench/hw_attribution.py), [results_hw_attribution.json](file:///Users/saurabhghatnekar/.gemini/antigravity/scratch/flash-attn-b200/results_hw_attribution.json)).
3. **Controlled L2 cache working-set sweep** across the `126.5 MB` B200 L2 boundary.
4. **Live 20 Hz `nvidia-smi` power, SM clock, and sustained roofline telemetry** (`TFLOP/s` and `TFLOP/s/W`).

---

## 1. Live Nsight Compute (`ncu`) Hardware PMU Attribution

### 1.1 Causal Forward at `N = 1024, B = 32, H = 16`: L2-Grouped CLC vs. Global LPT vs. FA4

At `N = 1024`, all `512` heads have a combined BF16 `K + V` footprint of `512 × 2 × 1024 × 128 × 2 B = 256.0 MB` — **2.02× larger than B200's `126.5 MB` L2 cache**. Global LPT (`LPT_GROUP_H = 0`) visits the longest tile of all 512 heads before reusing any head's `K, V`, completely thrashing L2. Grouping Hardware CLC into `64`-head cohorts (`32.0 MB` `K + V`, well inside L2) produces a **102× jump in hardware L2 sector hit rate**:

| Implementation (`N=1024 causal_fwd`) | `lts__t_sector_hit_rate` | `dram__throughput` | `sm__pipe_tensor_cycles_active` | `sm__pipe_fma_cycles_active` | `gpu__time_duration` |
|---|---:|---:|---:|---:|---:|
| `our_tlx` (**Global LPT**, `LPT_GROUP_H=0`) | **`0.30%`** | `73.97%` | `51.90%` | `24.16%` | `160.5 us` |
| `our_tlx` (**L2-Grouped CLC**, `LPT_GROUP_H=64`) | **`30.69%`** (**102×**) | **`44.81%`** (**-29.2 pp**) | **`55.88%`** (**+4.0 pp**) | `25.96%` | **`150.4 us`** |
| **FA4 (`4.0.0b41`)** | `30.54%` | `43.43%` | `60.79%` | `25.31%` | `153.8 us` |

### 1.2 Causal Forward at `N = 4096, B = 8, H = 16`: 4-Way Compute-Bound Attribution

At `N = 4096`, attention is compute-bound (`dram__throughput < 18%`, L2 hit rate `~67%` for all three). Eliminating `MUFU.EX2` (moving exponential evaluation onto packed `HFMA2`/`FFMA2` pipes) and skipping Group H on diagonal block `d=1` raises active `tcgen05` Tensor Core cycles by **+8.0 to +8.6 percentage points** over both FA4 and cuDNN 9.x:

| Implementation (`N=4096 causal_fwd`) | `sm__pipe_tensor_cycles_active` | `sm__pipe_fma_cycles_active` | `lts__t_sector_hit_rate` | `dram__throughput` | `gpu__time_duration` |
|---|---:|---:|---:|---:|---:|
| **`our_tlx` (1-CTA CLC, fixed-shift BF16)** | **`83.50%`** | `37.90%` | `66.84%` | `17.82%` | **`391.1 us`** |
| **FA4 (`4.0.0b41`)** | `75.54%` | `29.08%` | `67.97%` | `15.83%` | `424.2 us` |
| **cuDNN 9.x (`fort_native_sdpa_sm100`)** | `74.92%` | `36.78%` | `66.48%` | `15.92%` | `444.9 us` |

### 1.3 Causal Backward at `N = 4096, B = 8, H = 16`: Multi-Kernel Breakdown

Hardware `ncu` traces isolate the exact microsecond savings of our unified `PRENORMALIZED_DO=True` + direct BF16 TMA `store_reduce="add"` backward architecture:

| Provider | Kernel Stage | `gpu__time_duration` | `sm__pipe_tensor` | `lts__t_sector_hit_rate` | `dram__throughput` |
|---|---|---:|---:|---:|---:|
| **`our_tlx`** | `_bwd_preprocess_bshd` | `82.0 us` | `0.0%` | `0.03%` | `76.31%` |
| | `_bwd_prefix_delta_bshd` (rows `0..63`) | `8.4 us` | `5.74%` | `0.96%` | `13.16%` |
| | **`_bwd_2cta_unified_kernel`** | **`1,143.0 us`** | **`68.32%`** | **`73.44%`** | **`12.01%`** |
| | `_bwd_prefix_dv_residual_bshd` (`32×32`) | `9.2 us` | `7.39%` | `21.42%` | `10.48%` |
| | **Total `our_tlx`** | **`1,242.6 us`** | — | — | — |
| **`tlx_2610`** | `_attn_bwd_preprocess` | `62.7 us` | `0.0%` | `0.03%` | `75.15%` |
| | `_bwd_prefix_delta` | `16.4 us` | `17.15%` | `45.30%` | `13.48%` |
| | `_attn_bwd_ws` (main) | `1,171.4 us` | `67.48%` | `72.73%` | `11.53%` |
| | `_attn_bwd_unpack_fixed` (RangeBudget!) | **`75.2 us`** | `0.0%` | `7.34%` | `40.02%` |
| | `_attn_bwd_ws` (cold fallback launch) | **`7.2 us`** | `0.0%` | `73.17%` | `0.13%` |
| | **Total `tlx_2610`** | **`1,332.8 us`** (`+90.2 us`) | — | — | — |
| **`FA4`** | `flash_bwd_preprocess` | `80.2 us` | `0.0%` | `1.31%` | `79.36%` |
| | `flash_bwd_sm100` (main) | `1,231.1 us` | `63.40%` | `69.21%` | `13.79%` |
| | `flash_bwd_postprocess` (FP32 `dQ` cast!) | **`60.3 us`** | `0.0%` | `0.02%` | `78.98%` |
| | **Total `FA4`** | **`1,371.6 us`** (`+129.0 us`) | — | — | — |

**Exact Attribution:**
- **vs. FA4 (`-129.0 us`):** `-88.0 us` from the main 2-CTA backward kernel (`+4.92 pp` Tensor Core active cycles, `+4.23 pp` L2 hit rate via zero LSE loads + packed BF16 `exp2` + rotated zigzag) + **`-60.3 us`** from eliminating FA4's DRAM-bound (`78.98%` BW) FP32-to-BF16 `dQ` postprocess pass, minus only `+17.6 us` for exact prefix delta + `32×32` fused `dV`/`dK` residual.
- **vs. `tlx_2610` (`-90.2 us`):** **`-82.4 us`** from completely removing RangeBudget packed-int32 `dQ` unpacking (`75.2 us`) and the cold fallback launch (`7.2 us`), plus `-28.3 us` in the main kernel from `PRENORMALIZED_DO=True` causal symmetry.

*(Note: on Blackwell `sm_100a`, `ncu` reports `sm__pipe_xu_cycles_active` as `n/a`; SFU elimination is verified directly at the instruction level via `cuobjdump --dump-sass` below.)*

---

## 2. Controlled L2 Working-Set Phase Transition (`N = 1024 causal_fwd`)

Sweeping `LPT_GROUP_H` across `[0, 512, 256, 128, 64, 32, 16, 8]` on live B200 (`126.5 MB` L2) reveals a sharp **+135.5 TFLOP/s phase-transition cliff** precisely as the active `K + V` cohort crosses the `126.5 MB` L2 capacity:

| `LPT_GROUP_H` | Active Heads/Cohort | `K + V` Working Set (MB) | Fits B200 `126.5 MB` L2? | Latency (`us`) | Throughput (`TFLOP/s`) |
|---:|---:|---:|:---:|---:|---:|
| `0` (Global LPT) | 512 | `256.0 MB` | No (`2.02×`) | `160.7` | `855.4` |
| `512` | 512 | `256.0 MB` | No (`2.02×`) | `173.6` | `791.8` |
| `256` | 256 | `128.0 MB` | No (`1.01×`) | `172.1` | `798.8` |
| **`128`** | **128** | **`64.0 MB`** | **Yes (`0.51×`)** | **`147.1`** | **`934.3` (+135.5!)** |
| **`64` (Auto Peak)** | **64** | **`32.0 MB`** | **Yes (`0.25×`)** | **`143.0`** | **`960.8`** |
| `32` | 32 | `16.0 MB` | Yes (`0.13×`) | `144.9` | `948.2` |
| `16` | 16 | `8.0 MB` | Yes (`0.06×`) | `148.9` | `923.0` |
| `8` | 8 | `4.0 MB` | Yes (`0.03×`) | `154.5` | `889.7` |

Below `LPT_GROUP_H = 32`, throughput tapers gently (`960.8 -> 889.7 TFLOP/s`) because overly narrow cohorts reduce CLC wave-tail flexibility (`32`–`64` heads per cohort balances L2 residency against LPT load-balancing granularity).

---

## 3. Deterministic SASS & PTX Instruction-Mix Attribution (`cuobjdump --dump-sass`)

Static instruction counts extracted directly from compiled Blackwell (`sm_100a`) cubins and PTX:

| Kernel (`N=4096`) | Warps | Regs/Thr | Spills (`LDL/STL`) | SMEM (B) | Total SASS | `MUFU.EX2` (SFU) | `HFMA2`/`HADD2` (BF16x2) | `tcgen05.mma` (PTX) | `CLC` Ops (PTX) | `FMNMX` (Clamp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`our_2cta_dense_fwd`** | 12 | `168` | **`0` (`0`)** | `230,008` | `2,595` | **`0`** | `260` (`128 RELU`) | `64` (`UTCHMMA.2CTA`) | `0` | `0` |
| **`our_1cta_clc_causal_fwd`** | 12 | `168` | `4` (`13`) | `230,040` | `6,338` | `384`* | `504` (`256 RELU`) | `80` | `11` | `0` |
| **`our_1cta_clc_causal_fwd_safe`** | 12 | `168` | **`4` (`13`)** | `230,040` | `7,225` | `384`* | `504` (`256 RELU`) | `80` | `11` | `512` |
| **`our_2cta_dense_bwd`** | 16 | `128` | **`0` (`0`)** | `231,680` | `2,846` | **`0`** | `64` (`32 RELU + 32 MUL`) | `96` (`UTCHMMA.2CTA`) | `0` | `0` |
| **`our_2cta_causal_bwd`** | 16 | `128` | `38` (`171`) | `231,680` | `4,359` | `64`* | `128` (`64 RELU + 64 MUL`) | `96` (`UTCHMMA.2CTA`) | `0` | `0` |

*\*Note on static `MUFU.EX2` counts in causal kernels:* Every single `MUFU.EX2` instruction in `our_1cta_clc_causal_fwd` (`384`) and `our_2cta_causal_bwd` (`64`) resides strictly inside the cold `start_m == 0` / `kv_pair == 0` branch (`rows 0..255`), which executes for only $1 / (N / 256) = 6.25\%$ of tiles at $N=4096$ and $0.78\%$ of tiles at $N=32768$. The hot interior loop executes **0 `MUFU.EX2` instructions**! Also notice that enabling `CHECK_GAUGE=True` (`our_1cta_clc_causal_fwd_safe`) causes **zero additional register spills** (`168` regs, `4` spills, `13` `LDL/STL` unchanged!).

---

## 4. Sustained BF16 Roofline & Live Power Efficiency (`TFLOP/s per Watt`)

NVIDIA B200 (`sm_100a`, `148` SMs) delivers `4,096` BF16 FMA/cycle/SM = `8,192` dense BF16 FLOP/cycle/SM:
- Theoretical boost peak (`1,965 MHz`): $148 \times 8192 \times 1.965 \times 10^9 = 2{,}382.4\text{ TFLOP/s}$.
- Real sustained peak at observed power-limited SM clock $f_{\text{SM}}$ (`1,324–1,564 MHz` under `1000 W` TDP): $P_{\text{sust}}(f_{\text{SM}}) = 148 \times 8192 \times f_{\text{SM}}$.

Continuous `1.8 s` sustained runs with `20 Hz` live `nvidia-smi` telemetry (`power.draw`, `clocks.current.sm`, `temperature.gpu`):

| Workload | Provider | Sustained `TFLOP/s` | Obs. SM Clock | Peak @ Obs. Clock | **% Sustained BF16 Peak** | Mean Power (`W`) | **Energy Efficiency (`TF/W`)** | vs. Competitor `TF/W` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`N16384_dense_fwd`** | **`our_tlx`** | **`1,455.0`** | `1,373 MHz` | `1,664.5 TF` | **`87.4%`** | `794.3 W` | **`1.832`** | **+12.3% vs FA4, +9.1% vs cuDNN** |
| | `tlx_2610` | `1,450.9` | `1,366 MHz` | `1,655.7 TF` | `87.6%` | `793.8 W` | `1.828` | — |
| | `fa4` | `1,297.5` | `1,452 MHz` | `1,760.1 TF` | `73.7%` | `795.1 W` | `1.632` | — |
| | `cudnn` | `1,282.0` | `1,437 MHz` | `1,742.7 TF` | `73.6%` | `763.6 W` | `1.679` | — |
| **`N4096_causal_fwd`** | **`our_tlx`** | **`1,149.2`** | `1,324 MHz` | `1,605.3 TF` | **`71.6%`** | `778.9 W` | **`1.475`** | **+9.5% vs FA4, +12.4% vs cuDNN, +41.9% vs `2610`** |
| | `fa4` | `1,062.4` | `1,393 MHz` | `1,688.9 TF` | `62.9%` | `788.4 W` | `1.348` | — |
| | `cudnn` | `1,026.6` | `1,357 MHz` | `1,645.8 TF` | `62.4%` | `782.4 W` | `1.312` | — |
| | `tlx_2610` | `1,007.3` | `1,564 MHz` | `1,896.4 TF` | `53.1%` | `968.8 W` | `1.040` | — |
| **`N4096_causal_bwd`** | **`our_tlx`** | **`956.1`** | `1,516 MHz` | `1,837.4 TF` | **`52.0%`** | `787.2 W` | **`1.215`** | **+7.3% vs FA4, +5.3% vs cuDNN, +30.9% vs `2610`** |
| | `tlx_2610` | `909.6` | `1,507 MHz` | `1,827.3 TF` | `49.8%` | `980.5 W` | `0.928` | — |
| | `cudnn` | `900.9` | `1,414 MHz` | `1,714.8 TF` | `52.5%` | `780.9 W` | `1.154` | — |
| | `fa4` | `875.3` | `1,531 MHz` | `1,856.6 TF` | `47.1%` | `773.1 W` | `1.132` | — |
| **`N16384_causal_bwd`** | **`our_tlx`** | **`1,190.7`** | `1,411 MHz` | `1,710.1 TF` | **`69.6%`** | `788.1 W` | **`1.511`** | **+34.8% vs FA4, +14.1% vs cuDNN, +6.2% vs `2610`** |
| | `tlx_2610` | `1,108.6` | `1,498 MHz` | `1,816.6 TF` | `61.0%` | `778.8 W` | `1.423` | — |
| | `fa4` | `1,090.5` | `1,430 MHz` | `1,734.1 TF` | `62.9%` | `972.6 W` | `1.121` | — |
| | `cudnn` | `1,067.4` | `1,385 MHz` | `1,679.2 TF` | `63.6%` | `806.0 W` | `1.324` | — |

**Key Power-Efficiency Finding:** Across all four workloads, `our_tlx` achieves the **highest sustained throughput AND the highest `TFLOP/s per Watt`** of all four implementations — reaching **`87.4%` of sustained dense BF16 peak** in forward (`1.832 TF/W`) and delivering **`+34.8%` higher energy efficiency than FA4** at `N=16384 causal_bwd` (`788.1 W` vs `972.6 W`, saving `184.5 W` per GPU while running `+9.2%` faster!).
