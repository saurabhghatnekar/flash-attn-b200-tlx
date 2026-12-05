# FlashAttention-B200 in Triton TLX

**Fixed-Shift BF16 FlashAttention on NVIDIA Blackwell (`sm_100a`) — Beating FlashAttention-4 (`4.0.0b41`), NVIDIA cuDNN 9.x, and `arXiv:2610.02229` across Dense, Causal, GQA/MQA, and End-to-End `16K–32K` Training.**

[![GPU](https://img.shields.io/badge/NVIDIA-B200%20sm__100a-76B900?logo=nvidia)](docs/HARDWARE_ATTRIBUTION.md)
[![CUDA](https://img.shields.io/badge/CUDA-13.2-blue)](modal_app.py)
[![Tests](https://img.shields.io/badge/B200%20Tests-38%2F38%20Prod%20%7C%2024%2F24%20Pytest-brightgreen)](tests/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

> **TL;DR:** Complete forward + backward BF16 FlashAttention kernel family in Meta's Triton TLX (`triton.language.extra.tlx`) with **L2-grouped Hardware Cluster Launch Control (CLC)**, **unified 2-CTA `PRENORMALIZED_DO` direct-BF16 backward**, **zero-extra-SMEM GQA/MQA FP32 TMA reduction**, **hardware-saturated `fma.rn.sat.f32` two-sided clamping (`0 FMNMX`) + zero-sync CUDA-Graph recovery**, **`torch.compile(fullgraph=True)` custom-op integration**, **4 formal numerical theorems**, **live `ncu` PMU & `cuobjdump` SASS attribution**, and **real-corpus FineWeb-10B (`24.58M` tokens) + `16K–32K` end-to-end training validation**.

<p align="center">
  <img src="docs/figures/fig1_sota_4way.png" alt="4-Way SOTA Comparison on Live NVIDIA B200" width="95%" />
</p>

---

## Headline Results on Live NVIDIA B200

Measured on a live **NVIDIA B200** (`sm_100a`, `148` SMs, `126.5 MB` L2, `178.36 GiB` HBM3e, `1,000 W` TDP, `torch 2.15.0+cu132`, CUDA `13.2`, driver `620.70.06`, `flash-attn-4==4.0.0b41`, `cuDNN 9.x`, Meta `fbtriton` TLX `triton-3.9.0`) across the standard 24-case grid (`d=128, H=16, B·N=32,768, N ∈ {1K..32K}`, dense/causal × fwd/bwd, 256 MB L2 flush):

### 1. 4-Way SOTA & 6-Permutation Benchmarks (24-Case Geomean, `TFLOP/s`)

| Protocol / Baseline | `FA4 (4.0.0b41)` | `cuDNN 9.x` | `tlx_2610` (live) | **`our_tlx`** | **`our_tlx` vs FA4** | **`our_tlx` vs `tlx_2610`** |
|---|---:|---:|---:|---:|---:|---:|
| **4-Way SOTA** ([`results_ablations_and_gqa.json`](results_ablations_and_gqa.json)) | `1060.3` | `1066.0` | `1111.5` | **`1214.7`** | **+14.56% (24/24)** | **+9.28% (22/24)** |
| **End-to-End 6-Perm** ([`final_24case_6perm_v3.json`](final_24case_6perm_v3.json)) | `1054.0` | — | `1098.3` | **`1193.2`** | **+13.20% (24/24)** | **+8.64% (24/24)** |
| **Sec. 6.1 Prepared 6-Perm** ([`final_24case_6perm_prepared.json`](final_24case_6perm_prepared.json)) | `1059.8` | — | `1100.0` | **`1192.2`** | **+12.49% (24/24)** | **+8.38% (22/24, 4/4)** |
| **Apples-to-Apples Guarded (`safe_fallback=True`, 3-Perm)** ([`results_safe_24case.json`](results_safe_24case.json)) | `1071.4` | — | `1112.7` | **`1168.8`** | **+9.09% (22/24)** | **+5.04% (18/24)** |

- **Bucket Breakdown (Sec. 6.1 Prepared 6-Perm, fast / 3-Perm guarded `safe_fallback=True`):**
  - `dense_fwd`: **`1457.5`** (`+17.51%` vs FA4) / **`1440.1`** guarded (`+12.62%` vs FA4)
  - `dense_bwd`: **`1198.9`** (`+14.06%` vs FA4) / **`1208.4`** guarded (`+14.90%` vs FA4)
  - `causal_fwd`: **`1223.9`** (`+10.13%` vs FA4, `+23.24%` vs `tlx_2610`) / **`1121.7`** guarded (`+0.34%` vs FA4, `+13.80%` vs `tlx_2610`; beats FA4 on all `N ≥ 4K`)
  - `causal_bwd`: **`944.6`** (`+8.46%` vs FA4) / **`956.0`** guarded (`+9.08%` vs FA4)
- **Vs cuDNN 9.x (4-Way SOTA):** **`+13.95%` geomean** (**22 / 24** wins).

---

### 2. Silicon-Level Hardware Attribution (`ncu` PMU, SASS & Interleaved Power)

<p align="center">
  <img src="docs/figures/fig2_waterfall_and_ncu.png" alt="L2 Phase Transition, Live ncu PMU Counters, and Causal Backward Breakdown" width="100%" />
</p>

Full live `ncu` traces, `cuobjdump --dump-sass` counts, and 3-round interleaved power telemetry are documented in [`docs/HARDWARE_ATTRIBUTION.md`](docs/HARDWARE_ATTRIBUTION.md) ([`results_ncu_counters.json`](results_ncu_counters.json), [`results_hw_attribution.json`](results_hw_attribution.json)):

- **102× L2 Sector Hit-Rate Jump (`N=1024 causal_fwd`):** Grouping Hardware CLC into `64`-head L2 cohorts (`32 MB` active `K+V` vs B200's `126.5 MB` L2) triggers a `+135.5 TFLOP/s` phase-transition cliff, lifting `lts__t_sector_hit_rate` from **`0.30% → 30.69%`** and cutting DRAM bandwidth by **`-29.2 pp`** (`73.97% → 44.81%`).
- **+8.0 pp Active Tensor Core Cycles (`N=4096 causal_fwd`):** Replacing interior `MUFU.EX2` with packed BF16 exponentials lifts `sm__pipe_tensor_cycles_active` to **`83.50%`** vs FA4 `75.54%` and cuDNN `74.92%` (`391.1 us` vs `424.2 us` / `444.9 us`).
- **Causal Backward Attribution (`N=4096`):** Direct BF16 TMA `dQ` reduce-add eliminates FA4's `60.3 us` DRAM-bound (`79.0%` BW) FP32 `dQ` cast and `tlx_2610`'s `82.4 us` RangeBudget int32 unpack + cold fallback launch (`1,242.6 us` vs `1,332.8 us` `tlx_2610` / `1,371.6 us` FA4).
- **Zero-`FMNMX` Guarded SASS (`cuobjdump`):** Our hardware-saturated two-sided clamp (`fma.rn.sat.f32` × 2 + `fma.rn.f32x2`) emits **`0 FMNMX`** across all 6 kernels (`512` `FFMA.SAT` on guarded causal fwd, `128` `FFMA.SAT` on guarded causal bwd) with **zero extra register spills** (`168` regs / `4` spills fwd; `128` regs / `38` spills bwd).
- **Sustained Roofline & 3-Round Interleaved Power (`967–988 W` matched TDP):** Attains **`87.5%` of sustained dense BF16 peak** (`1,501.7 TFLOP/s @ 1,416 MHz`, `1.531 TF/W` on `16K dense_fwd`) and delivers **`+8.1%` to `+12.0%` higher interleaved `TFLOP/W` than FA4** (**`+5.4%` to `+13.9%`** vs cuDNN 9.x).

---

### 3. GQA/MQA Throughput & Interleaved Energy Efficiency

<p align="center">
  <img src="docs/figures/fig4_gqa_and_energy.png" alt="GQA 4:1 and 8:1 Throughput and Interleaved Energy Efficiency on B200" width="100%" />
</p>

- **Unified 24-Case GQA `4:1`/`8:1` Grid (`1K–16K`, [`results_gqa_fix.json`](results_gqa_fix.json)):** Wins **19 / 24 vs FA4 (`+9.0%` geomean)** and **22 / 24 vs cuDNN 9.x (`+12.4%` geomean)**, sweeping all `16/16` cases at `4K` and `16K` — peaking at **`1,719.9 TFLOP/s`** (`+45.0%` vs FA4, `+13.3%` vs cuDNN at `8:1, 4K dense_fwd`), **`1,636.3 TFLOP/s`** (`+24.3%` vs FA4 at `4:1, 16K causal_fwd`), and **`1,017.7 TFLOP/s`** (`+16.8%` vs FA4 at `8:1, 4K causal_bwd`). At `N=1024`, GQA causal backward trails FA4 (`-23.4%` on `4:1`, `-34.1%` on `8:1`) due to the fixed `P=32/128` prefix residual.

---

### 4. Real-Corpus FineWeb-10B Pretraining & `16K–32K` End-to-End Speedups

<p align="center">
  <img src="docs/figures/fig5_training_and_longctx.png" alt="FineWeb-10B Pretraining Parity and Long-Context End-to-End Training Speedups" width="100%" />
</p>

- **Real-Corpus FineWeb-10B Pretraining (`1,500` Steps, `24.58M` GPT-2 Tokens, [`results_train_fineweb.json`](results_train_fineweb.json)):** 6-layer Llama-3/Qwen-3 Causal LM (`vocab=50,304` tied, `d=2048, H_q=16, d_head=128, N=2048, B=8`, RoPE $\theta=500\text{k}$, `524,288` held-out validation tokens):
  - **4:1 GQA + QK-Norm (369M):** `max_logit` stays bounded at `5.5 → 10.9`, **`0 / 288,000` (`0.0000%`) trips**, `69.57` vs FA4 `69.14 ms/step` (`-0.60%` at `N=2048`), held-out val loss **`5.2047` (PPL `182.13`) vs FA4 `5.1996` (PPL `181.20`, `+0.098%` rel loss / `+0.51%` rel PPL)**.
  - **MHA + No QK-Norm (407M):** Without QK-Norm at `lr=6e-4`, `max_logit` explodes from `4.8 → 645.8` (FA4 `569.0`, nearly 5× past Theorem 1's `s=131.1` wrap cliff). Zero-sync recovery prevents NaN divergence and converges cleanly to **`5.5179` (PPL `249.12`) vs FA4 `5.5214` (PPL `249.98`)**, at **`98.63` vs `66.15 ms/step` (`1.49×` slower than FA4)** because sustained logit explosion keeps the model on the exact recovery path from step 201 onward.
- **End-to-End Long-Context Training Speedups (`N=16K–32K`, [`results_longctx_train.json`](results_longctx_train.json)):** Full 6-layer training step (RMSNorm + QKV + QK-Norm + RoPE + Attention + OutProj + SwiGLU + Loss + Backward + Grad Clip + AdamW, 3 interleaved rounds, `952–981 W` across all backends):

| Workload (`6L, B·N=32,768`) | `cuDNN 9.x` (ms) | `FA4` (ms) | **`our_tlx` Safe (ms)** | **`our_tlx` Fast (ms)** | **Safe vs FA4 / cuDNN** | **Safe `tok/s/W` vs FA4** |
|---|---:|---:|---:|---:|---:|---:|
| **LLM Causal `16K` GQA 4:1** | `145.38` | `143.41` | **`140.55`** | **`140.07`** | **+2.03% / +3.44%** | **+3.69%** |
| **LLM Causal `32K` GQA 4:1** | `182.67` | `179.25` | **`174.39`** | **`174.57`** | **+2.79% / +4.75%** | **+2.01%** |
| **LLM Causal `32K` MHA** | `202.58` | `200.69` | **`193.60`** | **`192.39`** | **+3.66% / +4.64%** | **+2.34%** |
| **DiT Dense `16K` MHA** | `198.63` | `194.25` | **`186.81`** | **`185.54`** | **+3.99% / +6.33%** | **+2.66%** |
| **DiT Dense `32K` MHA** | `273.77` | `265.83` | **`252.84`** | **`251.52`** | **+5.14% / +8.28%** | **+5.23%** (`+7.38%` fast) |

*(Sweeps **5/5** workloads in every interleaved round with `0` recovery trips, `≤ 2.1e-5` step-0 loss delta, and `≤ 0.65%` E2E safety tax at `32K`.)*

---

### 5. Formal Verification & Production Qualification

- **Lean 4 Machine-Checked Proofs ([`formal/`](formal/), zero `sorry`, zero custom axioms, CI-audited via [`.github/workflows/formal-lean.yml`](.github/workflows/formal-lean.yml)):**
  - **Theorem 1 (`_s2_exp2_bf16_clamped`, [`Theorem1ClampedExp2.lean`](formal/FlashAttnB200Formal/Theorem1ClampedExp2.lean)):** Bit-level IEEE-754 RNE formalization of the 6-instruction `fma.rn.sat.f32` + `fma.rn.f32x2` + `prmt.b32 0x5410` + `add.s16x2` + `fma.rn.relu.bf16x2` PTX primitive proving universal bounds `[0x002F, 0x7B86]`, strict positivity/finiteness, global monotonicity, exact endpoints (`4.316e-39` / `1.3915e36`), and explicit unclamped upper/lower wrap counterexamples.
  - **Theorem 4 ([`Theorem4Gauge.lean`](formal/FlashAttnB200Formal/Theorem4Gauge.lean)):** Proves that any single upper-saturated logit strictly forces $l_i > 10^6$ (zero silent wrap cancellation) and all-`NaN` query rows ($N \le 32768$) strictly satisfy $l_i < 10^{-7}$.
  - **Synchronization & CLC Protocols ([`BarrierProtocol.lean`](formal/FlashAttnB200Formal/BarrierProtocol.lean)):** Proves `mbarrier` ring-buffer phase-flip soundness, data-race freedom (`ring_no_overwrite`), deadlock-freedom (`ring_deadlock_free`), 2-CTA `SWAP_Q1_V0` cross-task acyclicity (`swapQ1V0_acyclic`, zero axioms), and 5-consumer Hardware CLC phase lockstep (`clc_phase_lockstep`).
  - *Scope note:* Mechanically verifies the modeled inline PTX numerical primitives, epilogue guards, and barrier/CLC protocols — not the full `fbtriton`-emitted PTX binary end-to-end.
- **Formal Error Analysis (Theorems 1–4, [`docs/FORMAL_ERROR_ANALYSIS.md`](docs/FORMAL_ERROR_ANALYSIS.md), [`results_error_analysis.json`](results_error_analysis.json)):**
  - **Theorem 1 (`40,001` live B200 PTX evaluations on `[-1000, +1000]` + `{±inf, NaN}`):** Clamped `_s2_exp2_bf16_clamped` matches raw `_s2_exp2_bf16` to 16 digits across `[-30, +119]` (`max=0.067279, rms=0.059108`), eliminates all `10,180` upper wraps (`→ 1.3915e36`), and eliminates all `5,118` lower borrow-wraps (`→ 4.316e-39`, `0` spurious positives).
  - **Theorems 2 & 3:** Proves $O(1/\sqrt{i+1})$ causal forward decay (hybrid exact prefix `i < 256`: `27 → 0` fails) and $\ln(N/(j+1))$ / $\sqrt{G}$ causal backward early-key amplification (query-parallel fused `32×32` / `128×128` residual: `0` fails).
  - **Theorem 4:** **34 / 34 PASS** (`0` missed, `0` false positives) across the 2D $(\sigma_{\text{qk}}, \mu_{\text{logit}})$ soundness plane, including `shift_m500_wrap` and `neg_outlier_m500`.
- **Production & Unit Test Suites:**
  - **120 / 120** multi-seed checks (`seed ∈ {0..4}` × 24 cases, `0` element fails under `|a-b| <= 0.01 + 0.01|b|` vs TF32-disabled FP32 reference) + **24 / 24 × 10× replay** ([`multiseed_and_fallback.json`](multiseed_and_fallback.json)).
  - **38 / 38 PASS** production verification ([`results_production_verify.json`](results_production_verify.json)): **14/14** single-graph zero-sync `torch.cuda.CUDAGraph` checks (incl. exact `1/32` head isolation on positive spikes & `neg_outlier_m500`), **11/11** GQA/MQA, **12/12** arbitrary `N ∈ {300..5000}`, **1/1** autograd. Interleaved fast-path overhead (`0` false trips): **`+0.39%`** median backward, **`+3.68%`** median dense forward, **`+0.86%–2.16%`** on `16K–32K` causal forward.
  - **24 / 24 PASS** live B200 GPU unit tests ([`tests/`](tests/)) covering **`torch.compile(fullgraph=True)`** fwd+bwd, non-contiguous `BHSD.transpose(1,2)` views, partial `requires_grad`, CUDA-Graph capture via `flash_tlx_attn`, and `ValueError` input validation (`13/13` CPU tests run locally in ~1.5 s).

---

## Architecture Overview

1. **1-CTA L2-Grouped Hardware CLC Causal Forward & 2-CTA `SWAP_Q1_V0` Forward ([`kernels/flash_tlx_fwd.py`](kernels/flash_tlx_fwd.py)):**
   - Dispatches `N ≤ 16K` causal to a 1-CTA `BLOCK_M=256` fixed-shift kernel driven by Blackwell Hardware CLC (`tlx.clc_create_context` / `clc_producer` / `clc_consumer`) with L2-cohort-grouped LPT ordering (`~32 MB` `K+V` working set) and exact `tl.math.exp2` solely on prefix rows `0..255`.
   - Dispatches dense & `32K` causal to a 2-CTA `BLOCK_M=512` collective `tcgen05.mma` kernel with `SWAP_Q1_V0` (`Q0 → V0 → Q1`), early `qk_empties[1]` release, and `KV=4` ping-pong (`224.6 KiB` SMEM, `0` spills on dense).
2. **Unified 2-CTA `PRENORMALIZED_DO` Backward with GQA & Arbitrary `N` ([`kernels/flash_tlx_bwd.py`](kernels/flash_tlx_bwd.py)):**
   - Unifies dense and causal backward via direct BF16 TMA `dQ` `store_reduce="add"` (zero unpack pass, zero FP32 `dQ` cast), rotated causal zigzag scheduling, query-parallel fused `dV/dK` prefix residual, and zero-extra-SMEM FP32 TMA `dK/dV` reduction for GQA/MQA (`2×(128, 32)` FP32 = exact same `32 KiB` SMEM as MHA BF16).
   - Uses `int64` base-pointer offsets across all kernels (safe for `B·N·H·D ≥ 2^31`) and `512`-aligned R2P tail-masked padding for arbitrary `N % 512 != 0`.
3. **Hardware-Saturated Clamping & Zero-Sync CUDA-Graph Recovery ([`kernels/flash_tlx_recovery.py`](kernels/flash_tlx_recovery.py)):**
   - Two-sided `_s2_exp2_bf16_clamped` (`fma.rn.sat.f32` × 2 + `fma.rn.f32x2`, `0 FMNMX`) enabled in both forward and guarded backward; epilogue certificate sets device bitmask `KV_FAIL_MASK` + `ANY_FAIL` sentinel with zero CPU sync.
   - Persistent 1-wave (`≤ 148`-CTA) early-exit recovery recomputes only flagged KV-head groups using mantissa-preserving `(m_i, inv_l)` and 23-bit `tf32x3` Tensor-Core dots.
4. **PyTorch `torch.compile` Custom Op ([`kernels/flash_tlx_autograd.py`](kernels/flash_tlx_autograd.py)):**
   - Registers `flash_tlx::fwd` and `flash_tlx::bwd` via `@torch.library.custom_op` + `@register_fake` + `@register_autograd`, supporting graph-break-free `torch.compile(fullgraph=True)` forward and backward execution.

---

## Quickstart

> **Prerequisites:** NVIDIA Blackwell (`sm_100a`, CUDA 13.0+), `PyTorch >= 2.6`, and Meta's **`fbtriton` TLX compiler fork** (`facebookexperimental/triton` providing `triton.language.extra.tlx`; stock PyPI Triton does not include TLX — see [`modal_app.py`](modal_app.py) for the exact build recipe).

```bash
pip install -e ".[dev]"
pytest -v tests/   # Runs CPU validation/math tests locally, plus all Blackwell GPU tests on B200
```

```python
import torch
from kernels import flash_tlx_attn

q = torch.randn(2, 4096, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(2, 4096, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # 4:1 GQA
v = torch.randn(2, 4096, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

# Eager, CUDA-Graph, or torch.compile(fullgraph=True) compatible:
attn_fn = torch.compile(flash_tlx_attn, fullgraph=True)
out = attn_fn(q, k, v, causal=True, safe_fallback=True)
out.sum().backward()
```

---

## Honest Limitations & Tradeoffs

- **Bounded logits (e.g., QK-Norm) required for the fast path:** As FineWeb-10B `MHA + No QK-Norm` shows, unconstrained logit growth past `s = 131.1` keeps `safe_fallback=True` permanently in exact recovery (`1.49×` slower than FA4). Modern QK-Norm architectures stay at `0.0000%` trips.
- **Guarded `safe_fallback=True` overhead & benchmark transparency:** The 6-permutation microbenchmarks (`final_24case_6perm_*.json`, `results_ablations_and_gqa.json`) evaluate `our_tlx` in its fast path (`safe_fallback=False`) while `tlx_2610` retains guarded launches on `causal_fwd` (`N != 1024`) and `causal_bwd` (`N <= 16K`), and `cuDNN` backward runs through PyTorch autograd. In our dedicated apples-to-apples guarded 24-case run (`results_safe_24case.json`), `our_tlx_safe_prep` (`safe_fallback=True`) still reaches **`1,168.8 TFLOP/s` (`+9.09%` vs FA4, winning `22/24`)**, trailing FA4 only on short causal forward (`N=1024` `-19.0%`, `N=2048` `-5.6%`) where the fixed `~33 us` persistent early-exit launch dominates; inside full 6-layer training steps at `N=32K`, the end-to-end safety tax drops to `≤ 0.65%`.
- **`strict_gauge=False` vs. Theorem 4 & `NaN` behavior:** Theorem 4's `34/34` worst-case $10^{-2}$ soundness map uses `strict_gauge=True` ($\bar{p}_i \in (0.005, 0.65)$). Production LLM training defaults to `strict_gauge=False` ($10^{-7} < \ell_i < 10^6$) so benign BOS attention sinks do not trigger recovery. Hardware `fma.rn.sat.f32` flushes `NaN` to `0.0`, catching all-`NaN` query rows and any `NaN` in `V` while flushing an isolated single-`NaN` key `K[j0]` to `0` (standard input hygiene applies).
- **BF16 `dQ` length-dependent drift:** Direct BF16 TMA `dQ` reduce-add passes `|a - b| <= 0.01 + 0.01|b|` on 120/120 multi-seed checks, but `dQ` relative L2 error grows from `0.65%` at `N=1024` to `1.48%` at `N=32768` dense (`0.45% → 0.71%` causal).
- **Scope & short-`N` GQA backward:** Specialized to BF16 `d=128`; non-multiple-of-512 lengths copy into padded buffers (no `varlen`/`cu_seqlens` yet); `N=1024` GQA causal backward trails FA4 by `23%–34%`.

---

## Future Scope & Production Roadmap

To bridge the gap from a specialized `d=128` Blackwell research suite to a universal drop-in production attention backend:

- **Zero-copy `varlen` / `cu_seqlens` document packing:** Reuse the existing flat 2D `[total_tokens, H*D]` TMA `TensorDescriptor` layout and 1-CTA Hardware CLC dynamic load balancing across packed variable-length documents—combining per-document `HAS_TAIL_MASK` boundary masking, predicated `tl.store` only on each document's trailing partial `O` tile, zero-masked out-of-document rows before TMA `store_reduce="add"` for `dQ/dK/dV`, and per-document `(doc_id, kv_head)` prefix exactness and `KV_FAIL_MASK` recovery.
- **Eliminating the custom `fbtriton` source build:** Migrate to the upstream PyPI plugin wheel (`triton` + `triton-utlx` from `triton-lang/triton-ext`) once multi-CTA (`SUPPORTS_MULTI_CTA`) and Hardware CLC parity lands (or ship prebuilt wheels / an optional CuTe DSL / CUTLASS backend for zero-Triton-fork deployment).
- **Hybrid dispatch & expanded feature matrix:** Add automatic dispatch routing short sequences (`N ≤ 2K`) or non-`128` head dimensions (`d ∈ {64, 256}`, sliding-window/custom masks) to FA4/cuDNN for zero regressions anywhere, plus FP8/NVFP4 operands and NVIDIA Vera Rubin (`sm_107a`) tuning.
- **Extreme-length (`N ≥ 64K–128K`) training stability:** Validate multi-billion-token pretraining convergence and add optional periodic FP32 `dQ` staging to bound direct BF16 `dQ` accumulation drift beyond `32K`.
- **Broader Lean 4 formal coverage:** Extend [`formal/`](formal/) to mechanize backward clamping, recovery `(m_i, inv_l)` invariants, and cross-kernel `KV_FAIL_MASK` dispatch protocols.

---

## Repository Layout

| Path | Description |
|---|---|
| [`kernels/flash_tlx_fwd.py`](kernels/flash_tlx_fwd.py) | 2-CTA (`BLOCK_M=512`, `SWAP_Q1_V0`) + 1-CTA (`BLOCK_M=256`, L2-grouped Hardware CLC) fixed-shift BF16 forward kernels (`fma.rn.sat.f32` clamp, MHA/GQA, arbitrary `N`, `int64` offsets) |
| [`kernels/flash_tlx_bwd.py`](kernels/flash_tlx_bwd.py) | Unified 2-CTA `PRENORMALIZED_DO` backward kernel (direct BF16 `dQ` TMA reduce-add, zero-extra-SMEM FP32 GQA `dK/dV`, query-parallel fused prefix residual) |
| [`kernels/flash_tlx_recovery.py`](kernels/flash_tlx_recovery.py) | Zero-sync CUDA-Graph-safe persistent 1-wave Tensor-Core sparse recovery kernels (`(m_i, inv_l)` + `tf32x3`) |
| [`kernels/flash_tlx_autograd.py`](kernels/flash_tlx_autograd.py) | `torch.library.custom_op` wrapper (`flash_tlx_attn`) with `register_fake` & `register_autograd` (`torch.compile(fullgraph=True)` + CUDA-Graph safe) |
| [`tests/`](tests/) | CPU unit tests (API validation, FakeTensor shapes, Theorem 1 PTX bit-math, JSON integrity) + live B200 GPU test suite (`torch.compile`, non-contiguous, CUDA-Graph) |
| [`docs/figures/`](docs/figures/) | High-resolution B200 benchmark, `ncu` PMU, formal error analysis, GQA/energy, and FineWeb/32K training plots |
| [`docs/FORMAL_ERROR_ANALYSIS.md`](docs/FORMAL_ERROR_ANALYSIS.md) | Formal Theorems 1–4 & live B200 empirical error proofs |
| [`docs/HARDWARE_ATTRIBUTION.md`](docs/HARDWARE_ATTRIBUTION.md) | Live `ncu` PMU counters, `cuobjdump` SASS/PTX mix, L2 sweep, sustained roofline & 3-round interleaved power |
| [`REPORT.md`](REPORT.md) | Complete 24-case tables, waterfall ablations, GQA results, and training validation report |
| [`bench/`](bench/) & [`modal_app.py`](modal_app.py) | Reproducible Modal B200 verification, 6-perm benchmark, ablation, `ncu`/SASS, error analysis, and FineWeb-10B / `16K–32K` training scripts |

---

## Reproducing on Modal B200

```bash
# 1. Unit tests (CPU locally, or full Blackwell GPU tests + torch.compile + live SASS & waterfall on B200):
pytest -v tests/
modal run modal_app.py --mode test --warmup 15 --rep 45

# 2. Single-job forensic audit (two-sided clamp [-1000,+1000], 34-pt Theorem 4, 38-check CUDA-Graph/GQA/arb-N,
#    guarded our_tlx_safe_prep 24-case grid, and 3-round interleaved power & roofline):
modal run modal_app.py --mode audit_verify --warmup 20 --rep 60 --perms 3

# 3. Full 6-permutation Section 6.1 prepared-launch & end-to-end 24-case benchmarks:
modal run modal_app.py --mode bench --providers fa4_prep,tlx_2610_prep,our_tlx_prep --perms 6 --warmup 25 --rep 100 --out-json final_24case_6perm_prepared.json

# 4. 4-Way SOTA (cuDNN 9.x / FA4 / tlx_2610 / our_tlx), GQA, live ncu PMU counters, and training benchmarks:
modal run modal_app.py --mode ablations --warmup 15 --rep 45 --out-json results_ablations_and_gqa.json
modal run modal_app.py --mode gqa_fix --warmup 15 --rep 45 --out-json results_gqa_fix.json
modal run modal_app.py --mode ncu_capture --out-json results_ncu_counters.json
modal run modal_app.py --mode train_fineweb --out-json results_train_fineweb.json
modal run modal_app.py --mode longctx_train --out-json results_longctx_train.json
```

---

## Citation

```bibtex
@misc{ghatnekar2026flashattnb200tlx,
  title  = {Fixed-Shift Attention Without Compromise: Hardware-Scheduled, Zero-Sync Guarded FlashAttention on NVIDIA Blackwell},
  author = {Saurabh Ghatnekar},
  year   = {2026},
  url    = {https://github.com/saurabhghatnekar/flash-attn-b200-tlx}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
