"""Live B200 End-to-End Long-Context Training Step Benchmark (LLM Causal + Video DiT Dense).

Measures REAL full training steps (RMSNorm + QKV + QK-Norm + RoPE + Attention + OutProj +
SwiGLU MLP + Loss + Full Backward + Grad Clip + AdamW Step) comparing:
  - `our_tlx_safe`: flash_tlx_attn(..., safe_fallback=True, strict_gauge=False) (zero-sync dynamic-range guard)
  - `our_tlx_fast`: flash_tlx_attn(..., safe_fallback=False)
  - `fa4`:          FlashAttention-4 (4.0.0b41)
  - `cudnn`:        NVIDIA cuDNN 9.x Blackwell FlashAttention (SDPBackend.CUDNN_ATTENTION)

Workloads (all 6 layers, d_model=2048, d_head=128, H_q=16, d_ff=5504, B*N=32,768 tokens/step):
  1. `llm_causal_16k_gqa4`:  N=16384, B=2, H_kv=4  (4:1 GQA Causal LLM, cross-entropy loss)
  2. `llm_causal_32k_mha`:   N=32768, B=1, H_kv=16 (MHA 32K Causal LLM, cross-entropy loss)
  3. `llm_causal_32k_gqa4`:  N=32768, B=1, H_kv=4  (4:1 GQA 32K Causal LLM, cross-entropy loss)
  4. `dit_dense_16k_mha`:    N=16384, B=2, H_kv=16 (Dense Bidirectional Video DiT, MSE flow loss)
  5. `dit_dense_32k_mha`:    N=32768, B=1, H_kv=16 (Dense Bidirectional 32K Video DiT, MSE flow loss)

Uses 3 interleaved provider rounds (to eliminate thermal/clock drift) + live 20 Hz `nvidia-smi`
power sampling to report exact ms/step, tok/s, speedup %, tokens/sec/Watt, and loss parity!
"""

from __future__ import annotations

import statistics
import subprocess
import threading
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.train_validation import RMSNorm, _apply_rope, _build_rope_cache
from kernels.flash_tlx_autograd import flash_tlx_attn


class LongCtxBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        causal: bool,
        backend: str,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.backend = backend

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        trip_counter: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.wq(h).view(B, N, self.n_heads, self.head_dim))
        k = self.k_norm(self.wk(h).view(B, N, self.n_kv_heads, self.head_dim))
        v = self.wv(h).view(B, N, self.n_kv_heads, self.head_dim)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.backend == "our_tlx_safe":
            attn_out = flash_tlx_attn(
                q, k, v, causal=self.causal, safe_fallback=True, strict_gauge=False, trip_counter=trip_counter
            )
        elif self.backend == "our_tlx_fast":
            attn_out = flash_tlx_attn(q, k, v, causal=self.causal, safe_fallback=False)
        elif self.backend == "fa4":
            from flash_attn.cute.interface import flash_attn_func

            attn_out = flash_attn_func(q, k, v, causal=self.causal)
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]
        elif self.backend == "cudnn":
            qt = q.transpose(1, 2)
            kt = k.transpose(1, 2)
            vt = v.transpose(1, 2)
            gqa = self.n_heads != self.n_kv_heads
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                attn_out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=self.causal, enable_gqa=gqa).transpose(1, 2)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        x = x + self.wo(attn_out.reshape(B, N, C))
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class LongCtxTransformer(nn.Module):
    def __init__(
        self,
        is_dit: bool,
        vocab_size: int = 8192,
        n_layers: int = 6,
        d_model: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 16,
        d_ff: int = 5504,
        backend: str = "our_tlx_safe",
    ):
        super().__init__()
        self.is_dit = is_dit
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.register_buffer("trip_counters", torch.zeros((n_layers,), dtype=torch.int64))
        if is_dit:
            self.in_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_head = nn.Linear(d_model, d_model, bias=False)
        else:
            self.embed = nn.Embedding(vocab_size, d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.layers = nn.ModuleList(
            [
                LongCtxBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff=d_ff,
                    causal=not is_dit,
                    backend=backend,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)

    def forward(self, x_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x_in) if self.is_dit else self.embed(x_in)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, trip_counter=self.trip_counters[i : i + 1])
        h = self.norm_f(x)
        return self.out_head(h) if self.is_dit else self.lm_head(h)


def _measure_steps_with_power(
    model: LongCtxTransformer,
    opt: torch.optim.Optimizer,
    x_in: torch.Tensor,
    y_tgt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_dit: bool,
    vocab_size: int,
    steps: int,
) -> tuple[float, float, float, float]:
    """Run `steps` full training steps (fwd + loss + bwd + clip + AdamW) while sampling GPU power."""
    samples_w: list[float] = []
    stop_evt = threading.Event()

    def _poller():
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                samples_w.append(float(out.splitlines()[0].strip()))
            except Exception:
                pass
            time.sleep(0.05)

    t = threading.Thread(target=_poller, daemon=True)
    t.start()

    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    last_loss = 0.0
    ev0.record()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(x_in, cos, sin)
        if is_dit:
            loss = F.mse_loss(out.float(), y_tgt.float())
        else:
            loss = F.cross_entropy(out.float().view(-1, vocab_size), y_tgt.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    ev1.record()
    torch.cuda.synchronize()
    last_loss = float(loss.item())
    stop_evt.set()
    t.join(timeout=1.0)

    ms_per_step = ev0.elapsed_time(ev1) / steps
    mean_w = sum(samples_w) / max(len(samples_w), 1) if samples_w else 0.0
    return ms_per_step, mean_w, last_loss, float(model.trip_counters.sum().item())


def run_longctx_train_bench(warmup_steps: int = 4, steps_per_round: int = 12, rounds: int = 3) -> dict:
    report: dict = {"workloads": {}}
    vocab_size = 8192
    n_layers = 6
    d_model = 2048
    n_heads = 16
    d_ff = 5504

    workloads = [
        ("llm_causal_16k_gqa4", False, 2, 16384, 4),
        ("llm_causal_32k_gqa4", False, 1, 32768, 4),
        ("llm_causal_32k_mha", False, 1, 32768, 16),
        ("dit_dense_16k_mha", True, 2, 16384, 16),
        ("dit_dense_32k_mha", True, 1, 32768, 16),
    ]
    backends = ["cudnn", "fa4", "our_tlx_safe", "our_tlx_fast"]
    round_orders = [
        ["cudnn", "fa4", "our_tlx_safe", "our_tlx_fast"],
        ["our_tlx_fast", "our_tlx_safe", "fa4", "cudnn"],
        ["fa4", "our_tlx_fast", "cudnn", "our_tlx_safe"],
    ]

    for wname, is_dit, B, N, H_kv in workloads:
        print(
            f"\n=== LONG-CONTEXT TRAINING BENCHMARK: {wname} "
            f"(6L, d={d_model}, Hq={n_heads}, Hkv={H_kv}, B={B}, N={N}, causal={not is_dit}) ==="
        )
        torch.manual_seed(123)
        g = torch.Generator(device="cuda")
        g.manual_seed(456)
        cos, sin = _build_rope_cache(N, d_model // n_heads, device=torch.device("cuda"))
        if is_dit:
            x_in = torch.randn((B, N, d_model), generator=g, device="cuda", dtype=torch.bfloat16)
            y_tgt = torch.randn((B, N, d_model), generator=g, device="cuda", dtype=torch.bfloat16)
        else:
            x_in = torch.randint(0, vocab_size, (B, N), generator=g, device="cuda")
            y_tgt = torch.randint(0, vocab_size, (B, N), generator=g, device="cuda")

        # Shared initial weights for step-0 loss parity verification
        ref_m = LongCtxTransformer(
            is_dit=is_dit, vocab_size=vocab_size, n_layers=n_layers, d_model=d_model,
            n_heads=n_heads, n_kv_heads=H_kv, d_ff=d_ff, backend="our_tlx_safe",
        ).to(device="cuda", dtype=torch.bfloat16)
        init_state = {k: v.detach().clone() for k, v in ref_m.state_dict().items()}
        del ref_m
        torch.cuda.empty_cache()

        # Build models & warm up once per backend + verify step-0 loss parity!
        models: dict[str, LongCtxTransformer] = {}
        opts: dict[str, torch.optim.Optimizer] = {}
        step0_loss: dict[str, float] = {}
        for bname in backends:
            m = LongCtxTransformer(
                is_dit=is_dit, vocab_size=vocab_size, n_layers=n_layers, d_model=d_model,
                n_heads=n_heads, n_kv_heads=H_kv, d_ff=d_ff, backend=bname,
            ).to(device="cuda", dtype=torch.bfloat16)
            m.load_state_dict(init_state, strict=True)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.95))
            # Check exact step-0 loss before mutating weights
            with torch.no_grad():
                out0 = m(x_in, cos, sin)
                l0 = (
                    F.mse_loss(out0.float(), y_tgt.float())
                    if is_dit
                    else F.cross_entropy(out0.float().view(-1, vocab_size), y_tgt.view(-1))
                )
                step0_loss[bname] = float(l0.item())
            # Warmup steps (compiles kernels + populates AdamW state)
            _measure_steps_with_power(m, opt, x_in, y_tgt, cos, sin, is_dit, vocab_size, warmup_steps)
            m.trip_counters.zero_()
            models[bname] = m
            opts[bname] = opt

        # Interleaved timed rounds
        per_b_ms: dict[str, list[float]] = {b: [] for b in backends}
        per_b_w: dict[str, list[float]] = {b: [] for b in backends}
        per_b_trips: dict[str, int] = {b: 0 for b in backends}
        for r_idx in range(rounds):
            for bname in round_orders[r_idx % len(round_orders)]:
                models[bname].trip_counters.zero_()
                ms, w, _, tr = _measure_steps_with_power(
                    models[bname], opts[bname], x_in, y_tgt, cos, sin, is_dit, vocab_size, steps_per_round
                )
                per_b_ms[bname].append(ms)
                per_b_w[bname].append(w)
                per_b_trips[bname] += int(tr)

        tokens_per_step = B * N
        w_res: dict = {"tokens_per_step": tokens_per_step, "backends": {}}
        for bname in backends:
            med_ms = statistics.median(per_b_ms[bname])
            med_w = statistics.median(per_b_w[bname])
            tok_s = tokens_per_step / (med_ms * 1e-3)
            tok_s_w = tok_s / max(med_w, 1.0)
            total_kv_evals = rounds * steps_per_round * n_layers * B * H_kv
            w_res["backends"][bname] = {
                "ms_per_step": med_ms,
                "round_ms": per_b_ms[bname],
                "tokens_per_sec": tok_s,
                "mean_power_w": med_w,
                "tok_per_sec_per_watt": tok_s_w,
                "step0_loss": step0_loss[bname],
                "step0_loss_diff_vs_fa4": abs(step0_loss[bname] - step0_loss["fa4"]),
                "trips": per_b_trips[bname],
                "trip_rate_pct": 100.0 * per_b_trips[bname] / max(total_kv_evals, 1),
            }

        fa4_ms = w_res["backends"]["fa4"]["ms_per_step"]
        cu_ms = w_res["backends"]["cudnn"]["ms_per_step"]
        for bname in ("our_tlx_safe", "our_tlx_fast"):
            b_ms = w_res["backends"][bname]["ms_per_step"]
            w_res["backends"][bname]["speedup_vs_fa4_pct"] = (fa4_ms / b_ms - 1.0) * 100.0
            w_res["backends"][bname]["speedup_vs_cudnn_pct"] = (cu_ms / b_ms - 1.0) * 100.0
            w_res["backends"][bname]["eff_gain_vs_fa4_pct"] = (
                w_res["backends"][bname]["tok_per_sec_per_watt"] / w_res["backends"]["fa4"]["tok_per_sec_per_watt"] - 1.0
            ) * 100.0

        report["workloads"][wname] = w_res
        for bname in backends:
            d = w_res["backends"][bname]
            extra = ""
            if bname.startswith("our_tlx"):
                extra = (
                    f" | vs_FA4={d['speedup_vs_fa4_pct']:+5.2f}% vs_cuDNN={d['speedup_vs_cudnn_pct']:+5.2f}% "
                    f"tok/s/W_vs_FA4={d['eff_gain_vs_fa4_pct']:+5.2f}% trips={d['trips']}"
                )
            print(
                f"  {bname:13s} | {d['ms_per_step']:6.2f} ms/step | {d['tokens_per_sec']:8.0f} tok/s | "
                f"{d['mean_power_w']:5.1f} W ({d['tok_per_sec_per_watt']:6.1f} tok/s/W) | "
                f"loss0_diff={d['step0_loss_diff_vs_fa4']:.2e}{extra}"
            )

        for bname in backends:
            del models[bname], opts[bname]
        del x_in, y_tgt, cos, sin, init_state
        torch.cuda.empty_cache()

    return report
