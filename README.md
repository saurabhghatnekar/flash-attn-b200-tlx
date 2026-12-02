# FlashAttention-B200 in Triton TLX (Beating `arXiv:2610.02229`, FlashAttention-4, and cuDNN 9.x)

Blackwell B200 (`sm_100a`) forward + backward BF16 FlashAttention kernels written in Triton TLX (`triton.language.extra.tlx`) with **MHA/GQA/MQA**, **arbitrary sequence lengths**, **zero-sync `torch.cuda.CUDAGraph`-compatible device-side recovery**, **real Nsight Compute (`ncu`) hardware-counter attribution**, **formal mathematical error proofs**, and **end-to-end 200-step Transformer training validation**.

## Headline Results on Live NVIDIA B200 (1,000 W, 148 SMs, 126.5 MB L2)

### 1. 4-Way SOTA Comparison (`cuDNN 9.x` vs `FA4` vs `tlx_2610` vs `our_tlx`, 24-Case Grid)

Measured head-to-head on live B200 ([`results_ablations_and_gqa.json`](results_ablations_and_gqa.json)):

| Implementation | 24-Case Geomean (`TFLOP/s`) | `our_tlx` Speedup | `our_tlx` Win Rate |
|---|---:|---:|---:|
| **FlashAttention-4 (`4.0.0b41`)** | `1060.3` | **+14.56%** | **24 / 24** |
| **NVIDIA cuDNN 9.x (`SDPBackend.CUDNN_ATTENTION`)** | `1066.0` | **+13.95%** | **22 / 24** |
| **Live `arXiv:2610.02229` (`tlx_2610`)** | `1111.5` | **+9.28%** | **22 / 24** |
| **`our_tlx` (This Repo)** | **`1214.7`** | — | **Beats all 3** |

### 2. Full 6-Permutation Benchmarks (End-to-End & Section 6.1 Prepared-Launch)

| Protocol | `fa4` (`4.0.0b41`) | `tlx_2610` | **`our_tlx`** | `our_tlx` / FA4 | `our_tlx` / `tlx_2610` |
|---|---:|---:|---:|---:|---:|
| **End-to-End 6-perm** ([`final_24case_6perm_v3.json`](final_24case_6perm_v3.json)) | `1054.0` | `1098.3` | **`1193.2`** | **+13.20% (24/24)** | **+8.64% (24/24)** |
| **Section 6.1 Prepared 6-perm** ([`final_24case_6perm_prepared.json`](final_24case_6perm_prepared.json)) | `1059.8` | `1100.0` | **`1192.2`** | **+12.49% (24/24)** | **+8.38% (22/24, 4/4 buckets)** |

### 3. Production Generality, Safety & Real Transformer Training

- **Zero-Sync CUDA-Graph Recovery (`safe_fallback=True`, [`results_production_verify.json`](results_production_verify.json)):** **12 / 12** normal, single-head spike (exact `1/32` head isolation!), and extreme adversarial scenarios (`scale_10x`, `shift_plus8`, `shift_underflow`) pass inside a single captured `torch.cuda.CUDAGraph` with **zero CPU-GPU sync**, persistent 1-wave ($\le 148$-CTA) early-exit (`~0.5–0.9%` backward overhead), and BF16/TF32 Tensor-Core sparse recovery.
- **GQA / MQA & Arbitrary Sequence Lengths:** **11 / 11** GQA/MQA (`2:1, 4:1, 8:1, 16:1`) and **12 / 12** arbitrary-length (`N ∈ {300, 768, 1500, 3000, 5000}`, dense & causal, MHA & GQA) checks pass with `0` failing elements. GQA reaches **`1750.2` TFLOP/s** (`+36.6%` vs FA4, `+15.1%` vs cuDNN at `GQA 8:1 N=4096 dense_fwd`).
- **Real 200-Step Llama/Qwen Transformer Training ([`results_train_validation.json`](results_train_validation.json)):** 6-layer Causal LM (`d=2048, H_q=16, d_head=128, N=2048`, RoPE, SwiGLU, RMSNorm):
  - **4:1 GQA + QK-Norm:** `0 / 19,200` (`0.0000%`) trips, loss `9.1755 → 6.2386` vs FA4 `6.2387` (`max |Δloss| = 5.41e-4`, `mean = 9.63e-5`).
  - **MHA + No QK-Norm:** `701 / 76,800` (`0.9128%`) trips (catching unconstrained logit drift in Layers 2 & 4 with `< 1.8%` step overhead), loss `9.1762 → 6.2386` vs FA4 `6.2386` (`max |Δloss| = 1.79e-3`, `mean = 9.71e-5`, closer to FP32 SDPA than FA4!).
- **End-to-End Long-Context Training Speedup (`N=16K–32K`, [`results_longctx_train.json`](results_longctx_train.json)):** Full 6-layer training step (fwd + loss + bwd + grad clip + AdamW, 3 interleaved rounds, `safe_fallback=True` / `fast`):
  - **LLM Causal `16K–32K` (GQA 4:1 & MHA):** **`+2.03%` to `+4.32%`** full-step wall-clock speedup over FA4 (**`+3.44%` to `+5.30%`** over cuDNN 9.x), **`+2.01%` to `+3.69%`** `tok/s/W`.
  - **Video DiT Dense `16K–32K` (MHA):** **`+3.99%` to `+5.69%`** full-step wall-clock speedup over FA4 (**`+6.33%` to `+8.85%`** over cuDNN 9.x), **`+2.66%` to `+7.38%`** `tok/s/W`, `0` trips, `≤ 9.5e-7` step-0 loss delta.
- **Silicon-Level Attribution & Formal Proofs:**
  - **[`docs/HARDWARE_ATTRIBUTION.md`](docs/HARDWARE_ATTRIBUTION.md):** Real Nsight Compute (`ncu --clock-control none`) PMU counters proving a **102× L2 hit-rate jump** (`0.30% → 30.69%`) from L2-grouped CLC at `N=1024`, **`83.50%` active Tensor Core cycles** (`+8.0 pp` vs FA4, `+8.6 pp` vs cuDNN) at `N=4096 causal_fwd`, **`87.4%` of sustained BF16 peak**, and **`+34.8%` higher `TFLOP/s/W`** than FA4 at `N=16384 causal_bwd` (`788.1 W` vs `972.6 W`).
  - **[`docs/FORMAL_ERROR_ANALYSIS.md`](docs/FORMAL_ERROR_ANALYSIS.md):** Formal Theorems 1–4 + live B200 empirical verification (18K-point PTX curve, $O(1/\sqrt{i+1})$ causal forward decay, $\ln(N/(j+1))$ backward amplification, and **30/30** 2D scale×shift soundness map).

## Repository Layout

- [`kernels/flash_tlx_fwd.py`](kernels/flash_tlx_fwd.py) — 2-CTA (`BLOCK_M=512`, `SWAP_Q1_V0`) + 1-CTA (`BLOCK_M=256`, Hardware CLC + L2-grouped LPT) fixed-shift BF16 forward kernels (MHA/GQA, arbitrary `N`, epilogue gauge certificate)
- [`kernels/flash_tlx_bwd.py`](kernels/flash_tlx_bwd.py) — Unified 2-CTA `PRENORMALIZED_DO` backward kernel (direct BF16 `dQ` TMA reduce-add, FP32 TMA reduce-add for GQA `dK/dV`, fused `dV`/`dK` prefix residual)
- [`kernels/flash_tlx_recovery.py`](kernels/flash_tlx_recovery.py) — Zero-sync CUDA-Graph-safe persistent 1-wave Tensor-Core sparse recovery kernels (mantissa-preserving `(m_i, inv_l)` parameterization)
- [`kernels/flash_tlx_autograd.py`](kernels/flash_tlx_autograd.py) — Drop-in `flash_tlx_attn(q, k, v, causal=True, safe_fallback=True)` PyTorch `autograd.Function`
- [`docs/FORMAL_ERROR_ANALYSIS.md`](docs/FORMAL_ERROR_ANALYSIS.md) — Formal Theorems 1–4 & B200 empirical error proofs
- [`docs/HARDWARE_ATTRIBUTION.md`](docs/HARDWARE_ATTRIBUTION.md) — Live `ncu` PMU counters, SASS/PTX instruction mix, L2 sweep, sustained roofline & power efficiency
- [`REPORT.md`](REPORT.md) — Complete benchmark tables, waterfall ablations, GQA results, and verification report
- [`bench/`](bench/) — Reproducible verification, 6-perm benchmark, waterfall ablation, `ncu`/SASS attribution, error analysis, and 200-step Transformer training scripts
- [`modal_app.py`](modal_app.py) — Self-contained Modal B200 runner (`modal.App("flash-attn-b200-tlx")`)

## Reproducing on Modal B200

```bash
# 1. Production verification (CUDA-Graph zero-sync recovery, GQA/MQA, arbitrary N, autograd):
modal run modal_app.py --mode verify_production --out-json results_production_verify.json

# 2. Waterfall ablations + 4-way SOTA (cuDNN 9.x / FA4 / tlx_2610 / our_tlx) + GQA benchmarks:
modal run modal_app.py --mode ablations --warmup 15 --rep 45 --out-json results_ablations_and_gqa.json

# 3. Hardware-counter attribution (SASS/PTX, L2 sweep, roofline/power) + live ncu PMU counters:
modal run modal_app.py --mode hw_attribution --out-json results_hw_attribution.json
modal run modal_app.py --mode ncu_capture --out-json results_ncu_counters.json

# 4. Formal error analysis empirical proofs (Theorems 1-4 + 30-point 2D soundness map):
modal run modal_app.py --mode error_analysis --out-json results_error_analysis.json

# 5. Real 200-step 6-layer Llama/Qwen Transformer training validation + N=16K-32K E2E training benchmark:
modal run modal_app.py --mode train_validation --out-json results_train_validation.json
modal run modal_app.py --mode longctx_train --out-json results_longctx_train.json

# 6. Full 6-permutation Section 6.1 prepared-launch & end-to-end 24-case benchmarks:
modal run modal_app.py --mode bench --providers fa4_prep,tlx_2610_prep,our_tlx_prep --perms 6 --warmup 25 --rep 100 --out-json final_24case_6perm_prepared.json
```
