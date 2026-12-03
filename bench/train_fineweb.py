"""Real-Corpus Pretraining Validation on FineWeb-10B (GPT-2 tokens) on NVIDIA B200.

Trains a 6-layer Llama-3/Qwen-3 style Causal LM (`vocab=50304`, tied embeddings,
`d_model=2048`, `H_q=16`, `d_head=128`, `d_ff=5504`, RMSNorm, RoPE theta=500k, SwiGLU;
369M params for GQA 4:1, 407M params for MHA) for 1,500 optimizer steps (`B=8, N=2048` ->
16,384 tok/step -> 24.58M real tokens) on pre-tokenized FineWeb shards (`kjj0/finewebedu10B-gpt2`
with automatic fallback to `kjj0/fineweb10B-gpt2`), comparing:
  - `our_tlx` (`flash_tlx_attn(..., causal=True, safe_fallback=True, strict_gauge=False)`)
  - `fa4` (`flash_attn.cute.interface.flash_attn_func`)

across BOTH:
  1. `gqa4x_qknorm`:   4:1 GQA (`H_q=16, H_kv=4`) + QK-Norm (Qwen3/Gemma-2/OLMo-2 style)
  2. `mha_no_qknorm`:  MHA (`H_q=16, H_kv=16`) + No QK-Norm (Llama-2/3 unconstrained logits)

Tracks:
  - Training loss curve (every step, 25-step moving average, sampled every 50 steps)
  - Held-out FineWeb-Edu Validation Loss & Perplexity (`exp(val_loss)`) every 100 steps
    on 32 fixed held-out validation batches (524,288 real validation tokens)
  - Exact per-layer, per-100-step-window zero-sync fallback trip rate (capturing real
    attention-sink emergence over training)
  - Per-layer max attention logit magnitude (`max |QK^T / sqrt(d)|`) on a fixed probe batch
"""

from __future__ import annotations

import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.flash_tlx_autograd import flash_tlx_attn


SHARD_SOURCES = [
    (
        "FineWeb-Edu-10B (kjj0/finewebedu10B-gpt2)",
        "https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/resolve/main/fineweb_edu_train_000001.bin",
        "https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/resolve/main/fineweb_edu_val_000000.bin",
    ),
    (
        "FineWeb-10B (kjj0/fineweb10B-gpt2)",
        "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/fineweb_train_000001.bin",
        "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/fineweb_val_000000.bin",
    ),
]


def _download_token_prefix(url: str, dst: Path, max_tokens: int) -> np.ndarray:
    """Download the 1024-byte llm.c header + first `max_tokens` uint16 tokens via HTTP Range."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    need_bytes = 256 * 4 + max_tokens * 2
    if not dst.exists() or dst.stat().st_size < min(need_bytes, 256 * 4 + 1_000_000 * 2):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "flash-attn-b200-tlx/1.0",
                "Range": f"bytes=0-{need_bytes - 1}",
            },
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read(need_bytes)
        dst.write_bytes(data)
        dt = time.perf_counter() - t0
        print(f"  Downloaded {len(data) / 1e6:.1f} MB from {url.split('/')[-1]} in {dt:.2f}s")

    raw = dst.read_bytes()
    header = np.frombuffer(raw[: 256 * 4], dtype=np.int32)
    magic, version, total_ntok = int(header[0]), int(header[1]), int(header[2])
    if magic != 20240520 or version != 1:
        raise RuntimeError(f"Unexpected shard header from {url}: magic={magic}, version={version}")
    body = raw[256 * 4 :]
    n_avail = min(len(body) // 2, total_ntok, max_tokens)
    tokens = np.frombuffer(body[: n_avail * 2], dtype=np.uint16).copy()
    return tokens


def load_fineweb_tokens(train_tokens_needed: int, val_tokens_needed: int) -> tuple[str, np.ndarray, np.ndarray]:
    cache_dir = Path("/tmp/fineweb_shards")
    last_err = None
    for name, train_url, val_url in SHARD_SOURCES:
        try:
            print(f"Loading real corpus: {name}")
            tr = _download_token_prefix(train_url, cache_dir / "train.bin", train_tokens_needed)
            va = _download_token_prefix(val_url, cache_dir / "val.bin", val_tokens_needed)
            if len(tr) < train_tokens_needed or len(va) < val_tokens_needed:
                raise RuntimeError(f"Insufficient tokens: train={len(tr)}, val={len(va)}")
            print(
                f"  Loaded {len(tr):,} train tokens & {len(va):,} val tokens "
                f"(id range: [{int(tr.min())}, {int(tr.max())}])"
            )
            return name, tr, va
        except Exception as e:
            print(f"  Source {name} failed: {e}")
            last_err = e
    raise RuntimeError(f"Failed to download FineWeb shards: {last_err}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(seqlen: int, head_dim: int, device: torch.device, base: float = 500000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).to(torch.bfloat16)[None, :, None, :]
    sin = torch.sin(freqs).to(torch.bfloat16)[None, :, None, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class LlamaBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        qk_norm: bool,
        backend: str,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.qk_norm = qk_norm
        self.backend = backend

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        if qk_norm:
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
        record_max_logit: list[float] | None = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, N, self.n_heads, self.head_dim)
        k = self.wk(h).view(B, N, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(B, N, self.n_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if record_max_logit is not None:
            with torch.no_grad():
                # Exact causal max logit on first sample (B=1, N=2048) to track attention-sink growth
                q0 = q[0].transpose(0, 1).float()  # [Hq, N, D]
                k0 = k[0].transpose(0, 1).float()  # [Hkv, N, D]
                if self.n_heads != self.n_kv_heads:
                    k0 = k0.repeat_interleave(self.n_heads // self.n_kv_heads, dim=0)
                scores = torch.matmul(q0, k0.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                tri = torch.triu(torch.ones((N, N), device=scores.device, dtype=torch.bool), diagonal=1)
                scores.masked_fill_(tri[None, :, :], -1e9)
                record_max_logit.append(float(scores.max().item()))

        if self.backend == "our_tlx":
            attn_out = flash_tlx_attn(
                q, k, v, causal=True, safe_fallback=True, strict_gauge=False, trip_counter=trip_counter
            )
        elif self.backend == "fa4":
            from flash_attn.cute.interface import flash_attn_func

            attn_out = flash_attn_func(q, k, v, causal=True)
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        x = x + self.wo(attn_out.reshape(B, N, C))
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class FineWebLlamaLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        n_layers: int = 6,
        d_model: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        d_ff: int = 5504,
        qk_norm: bool = True,
        backend: str = "our_tlx",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        self.register_buffer("trip_counters", torch.zeros((n_layers,), dtype=torch.int64))
        self.layers = nn.ModuleList(
            [
                LlamaBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff=d_ff,
                    qk_norm=qk_norm,
                    backend=backend,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying (standard GPT/Llama-300M)

        # Standard GPT/Llama initialization with depth-scaled residual projections
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for layer in self.layers:
            for lin in (layer.wq, layer.wk, layer.wv, layer.w_gate, layer.w_up):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            for lin in (layer.wo, layer.w_down):
                nn.init.normal_(lin.weight, mean=0.0, std=res_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        count_trips: bool = True,
        record_max_logit: list[float] | None = None,
    ) -> torch.Tensor:
        x = self.embed(input_ids)
        for i, layer in enumerate(self.layers):
            tc = self.trip_counters[i : i + 1] if count_trips else None
            x = layer(x, cos, sin, trip_counter=tc, record_max_logit=record_max_logit)
        return self.lm_head(self.norm_f(x))


@torch.no_grad()
def _evaluate_val(
    model: FineWebLlamaLM,
    val_tokens: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_size: int,
    seqlen: int,
    num_val_batches: int,
    measure_logits: bool = False,
) -> tuple[float, float, list[float] | None]:
    model.eval()
    total_loss = 0.0
    stride = batch_size * seqlen
    max_logits: list[float] | None = None
    for bi in range(num_val_batches):
        base = bi * stride
        chunk = val_tokens[base : base + stride + 1]
        # Build [B, N] input and target with exact contiguous token slicing
        x_in = chunk[:-1].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)
        y_tgt = chunk[1:].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)
        rec = [] if (measure_logits and bi == 0) else None
        logits = model(x_in, cos, sin, count_trips=False, record_max_logit=rec)
        if rec is not None:
            max_logits = rec
        loss = F.cross_entropy(logits.float().view(-1, model.vocab_size), y_tgt.view(-1))
        total_loss += float(loss.item())
    model.train()
    mean_loss = total_loss / num_val_batches
    return mean_loss, math.exp(min(mean_loss, 20.0)), max_logits


def _run_fineweb_single(
    backend: str,
    init_state: dict,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    n_layers: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff: int,
    qk_norm: bool,
    vocab_size: int,
    num_steps: int,
    batch_size: int,
    seqlen: int,
    val_every: int,
    num_val_batches: int,
    lr: float = 6e-4,
) -> dict:
    model = FineWebLlamaLM(
        vocab_size=vocab_size,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=d_ff,
        qk_norm=qk_norm,
        backend=backend,
    ).to(device="cuda", dtype=torch.bfloat16)
    model.load_state_dict(init_state, strict=True)
    model.trip_counters.zero_()

    n_params = sum(p.numel() for p in model.parameters())
    # Weight decay on 2D+ matrices only (standard AdamW decoupled decay)
    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    cos, sin = _build_rope_cache(seqlen, d_model // n_heads, device=torch.device("cuda"))
    stride = batch_size * seqlen

    # Compile warmup without mutating weights
    warm_chunk = train_tokens[: stride + 1]
    wx = warm_chunk[:-1].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)
    wy = warm_chunk[1:].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)
    logits_w = model(wx, cos, sin, count_trips=False)
    loss_w = F.cross_entropy(logits_w.float().view(-1, vocab_size), wy.view(-1))
    loss_w.backward()
    opt.zero_grad(set_to_none=True)
    model.trip_counters.zero_()
    torch.cuda.synchronize()

    # Step 0 held-out validation
    val_curve: list[dict] = []
    vloss0, vppl0, mlog0 = _evaluate_val(
        model, val_tokens, cos, sin, batch_size, seqlen, num_val_batches, measure_logits=True
    )
    val_curve.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "val_loss": vloss0,
            "val_ppl": vppl0,
            "max_logit_per_layer": mlog0,
            "cum_trips_per_layer": [0] * n_layers,
            "window_trips": 0,
            "window_trip_rate_pct": 0.0,
        }
    )

    train_losses: list[float] = []
    grad_norms: list[float] = []
    prev_trips = [0] * n_layers
    warmup_steps = min(100, num_steps // 10)
    min_lr = lr * 0.1

    torch.cuda.synchronize()
    train_wall_s = 0.0
    t_seg = time.perf_counter()

    for step in range(1, num_steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, num_steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        base = (step - 1) * stride
        chunk = train_tokens[base : base + stride + 1]
        x_in = chunk[:-1].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)
        y_tgt = chunk[1:].view(batch_size, seqlen).to(device="cuda", dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        logits = model(x_in, cos, sin, count_trips=True)
        loss = F.cross_entropy(logits.float().view(-1, vocab_size), y_tgt.view(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        train_losses.append(float(loss.item()))
        grad_norms.append(gnorm)

        if step % val_every == 0 or step == num_steps:
            torch.cuda.synchronize()
            train_wall_s += time.perf_counter() - t_seg

            cur_trips = [int(v) for v in model.trip_counters.tolist()]
            win_trips_per_layer = [cur_trips[i] - prev_trips[i] for i in range(n_layers)]
            win_trips = sum(win_trips_per_layer)
            win_evals = val_every * n_layers * batch_size * n_kv_heads
            prev_trips = cur_trips

            measure_l = (step % (val_every * 3) == 0) or (step == num_steps)
            vl, vp, ml = _evaluate_val(
                model, val_tokens, cos, sin, batch_size, seqlen, num_val_batches, measure_logits=measure_l
            )
            entry = {
                "step": step,
                "tokens_seen": step * stride,
                "train_loss_avg25": float(np.mean(train_losses[-25:])),
                "val_loss": vl,
                "val_ppl": vp,
                "cum_trips_per_layer": cur_trips,
                "window_trips_per_layer": win_trips_per_layer,
                "window_trips": win_trips,
                "window_trip_rate_pct": 100.0 * win_trips / max(win_evals, 1),
            }
            if ml is not None:
                entry["max_logit_per_layer"] = ml
            val_curve.append(entry)
            if step % (val_every * 3) == 0 or step == num_steps:
                ml_str = f" max_logit={max(ml):.1f}" if ml else ""
                print(
                    f"    [{backend:8s}] step {step:4d}/{num_steps} ({step * stride / 1e6:5.2f}M tok): "
                    f"train25={entry['train_loss_avg25']:.4f} val_loss={vl:.4f} val_ppl={vp:6.2f} "
                    f"win_trips={win_trips} ({entry['window_trip_rate_pct']:.3f}%){ml_str}"
                )
            torch.cuda.synchronize()
            t_seg = time.perf_counter()

    final_trips = [int(v) for v in model.trip_counters.tolist()]
    total_trips = sum(final_trips)
    total_evals = num_steps * n_layers * batch_size * n_kv_heads
    ms_per_step = (train_wall_s / num_steps) * 1e3
    tok_per_sec = (num_steps * stride) / train_wall_s

    # Sample train loss curve every 25 steps (mean of 25-step bins) for clean plotting
    train_loss_bins = [
        {"step": (i + 1) * 25, "loss": float(np.mean(train_losses[i * 25 : (i + 1) * 25]))}
        for i in range(num_steps // 25)
    ]

    return {
        "backend": backend,
        "num_params": n_params,
        "num_steps": num_steps,
        "tokens_total": num_steps * stride,
        "init_val_loss": val_curve[0]["val_loss"],
        "final_val_loss": val_curve[-1]["val_loss"],
        "final_val_ppl": val_curve[-1]["val_ppl"],
        "final_train_loss_avg25": float(np.mean(train_losses[-25:])),
        "train_wall_s": train_wall_s,
        "ms_per_step": ms_per_step,
        "tokens_per_sec": tok_per_sec,
        "trips_per_layer": final_trips,
        "total_trips": total_trips,
        "total_kv_head_evals": total_evals,
        "trip_rate_pct": 100.0 * total_trips / max(total_evals, 1),
        "val_curve": val_curve,
        "train_loss_bins": train_loss_bins,
        "train_losses_all": train_losses,
    }


def run_train_fineweb(num_steps: int = 1500, batch_size: int = 8, seqlen: int = 2048) -> dict:
    vocab_size = 50304
    n_layers = 6
    d_model = 2048
    n_heads = 16
    d_ff = 5504
    val_every = 100
    num_val_batches = 32  # 524,288 held-out FineWeb-Edu validation tokens

    train_needed = num_steps * batch_size * seqlen + 4096
    val_needed = num_val_batches * batch_size * seqlen + 4096
    dataset_name, tr_np, va_np = load_fineweb_tokens(train_needed, val_needed)

    train_tokens = torch.from_numpy(tr_np.astype(np.int32))
    val_tokens = torch.from_numpy(va_np.astype(np.int32))

    report: dict = {
        "dataset": dataset_name,
        "model": {
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_head": d_model // n_heads,
            "d_ff": d_ff,
            "vocab_size": vocab_size,
            "tied_embeddings": True,
            "rope_base": 500000.0,
        },
        "training": {
            "num_steps": num_steps,
            "batch_size": batch_size,
            "seqlen": seqlen,
            "tokens_per_step": batch_size * seqlen,
            "total_tokens": num_steps * batch_size * seqlen,
            "val_tokens": num_val_batches * batch_size * seqlen,
            "val_every": val_every,
        },
        "configs": {},
    }

    configs = [
        ("gqa4x_qknorm", 4, True),
        ("mha_no_qknorm", 16, False),
    ]

    for cfg_name, n_kv_heads, qk_norm in configs:
        print(
            f"\n=== FINEWEB-EDU REAL PRETRAINING: {cfg_name} "
            f"(6L, d=2048, Hq={n_heads}, Hkv={n_kv_heads}, qk_norm={qk_norm}, "
            f"{num_steps} steps = {num_steps * batch_size * seqlen / 1e6:.2f}M tokens) ==="
        )
        torch.manual_seed(2026)
        ref = FineWebLlamaLM(
            vocab_size=vocab_size,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_ff=d_ff,
            qk_norm=qk_norm,
            backend="our_tlx",
        ).to(device="cuda", dtype=torch.bfloat16)
        init_state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        del ref
        torch.cuda.empty_cache()

        res_tlx = _run_fineweb_single(
            "our_tlx",
            init_state,
            train_tokens,
            val_tokens,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            d_ff,
            qk_norm,
            vocab_size,
            num_steps,
            batch_size,
            seqlen,
            val_every,
            num_val_batches,
        )
        res_fa4 = _run_fineweb_single(
            "fa4",
            init_state,
            train_tokens,
            val_tokens,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            d_ff,
            qk_norm,
            vocab_size,
            num_steps,
            batch_size,
            seqlen,
            val_every,
            num_val_batches,
        )

        tlx_tr = np.array(res_tlx.pop("train_losses_all"), dtype=np.float64)
        fa4_tr = np.array(res_fa4.pop("train_losses_all"), dtype=np.float64)
        tlx_vl = np.array([e["val_loss"] for e in res_tlx["val_curve"]], dtype=np.float64)
        fa4_vl = np.array([e["val_loss"] for e in res_fa4["val_curve"]], dtype=np.float64)
        tlx_vp = np.array([e["val_ppl"] for e in res_tlx["val_curve"]], dtype=np.float64)
        fa4_vp = np.array([e["val_ppl"] for e in res_fa4["val_curve"]], dtype=np.float64)

        parity = {
            "max_train_loss_diff": float(np.max(np.abs(tlx_tr - fa4_tr))),
            "mean_train_loss_diff": float(np.mean(np.abs(tlx_tr - fa4_tr))),
            "max_val_loss_diff": float(np.max(np.abs(tlx_vl - fa4_vl))),
            "mean_val_loss_diff": float(np.mean(np.abs(tlx_vl - fa4_vl))),
            "final_val_loss_diff": float(res_tlx["final_val_loss"] - res_fa4["final_val_loss"]),
            "final_val_ppl_diff": float(res_tlx["final_val_ppl"] - res_fa4["final_val_ppl"]),
            "final_val_ppl_rel_pct": float((res_tlx["final_val_ppl"] / res_fa4["final_val_ppl"] - 1.0) * 100.0),
            "step_speedup_pct": float((res_fa4["ms_per_step"] / res_tlx["ms_per_step"] - 1.0) * 100.0),
        }

        report["configs"][cfg_name] = {
            "our_tlx_safe": res_tlx,
            "fa4": res_fa4,
            "parity": parity,
        }
        print(
            f"  SUMMARY [{cfg_name}]: "
            f"val_loss tlx={res_tlx['final_val_loss']:.4f} (ppl {res_tlx['final_val_ppl']:.2f}) vs "
            f"fa4={res_fa4['final_val_loss']:.4f} (ppl {res_fa4['final_val_ppl']:.2f}) | "
            f"Δval_loss={parity['final_val_loss_diff']:+.4e} (max={parity['max_val_loss_diff']:.4e}) | "
            f"trips={res_tlx['total_trips']}/{res_tlx['total_kv_head_evals']} ({res_tlx['trip_rate_pct']:.4f}%) | "
            f"per_layer={res_tlx['trips_per_layer']}"
        )
        torch.cuda.empty_cache()

    return report
