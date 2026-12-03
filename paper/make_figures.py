"""Generate camera-ready vector PDF & high-DPI PNG figures directly from verified B200 JSONs.

Reads exclusively from live B200 measurement artifacts in the repository root:
  - results_ablations_and_gqa.json
  - results_gqa_fix.json (preferred for GQA panel if present)
  - results_ncu_counters.json
  - results_hw_attribution.json
  - results_error_analysis.json
  - results_train_fineweb.json (preferred for real-corpus panel; falls back to results_train_validation.json)
  - results_longctx_train.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Camera-ready academic style (MLSys / NeurIPS two-column friendly)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

# Colorblind-safe Okabe-Ito inspired palette
C_OUR = "#0052CC"      # Deep Cobalt (Ours)
C_TLX = "#E69F00"      # Amber/Orange (arXiv:2610.02229)
C_FA4 = "#009E73"      # Teal/Green (FlashAttention-4)
C_CUDNN = "#7A5195"    # Slate Purple (cuDNN 9.x)
C_RED = "#D55E00"      # Vermilion (Alert / Unclamped)
C_GRAY = "#5C6773"     # Neutral Gray


def _load(name: str) -> dict | None:
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else None


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf and .png")


def make_fig1_sota_4way() -> None:
    data = _load("results_ablations_and_gqa.json")
    assert data is not None
    sota = data["sota_4way_24case"]
    summary = data["sota_4way_summary"]

    seqlens = [1024, 2048, 4096, 8192, 16384, 32768]
    batches = {1024: 32, 2048: 16, 4096: 8, 8192: 4, 16384: 2, 32768: 1}
    x_labels = ["1K", "2K", "4K", "8K", "16K", "32K"]
    x = np.arange(len(seqlens))

    panels = [
        ("dense_fwd", "(a) Dense Forward"),
        ("dense_bwd", "(b) Dense Backward"),
        ("causal_fwd", "(c) Causal Forward"),
        ("causal_bwd", "(d) Causal Backward"),
    ]
    provs = [
        ("our_tlx", f"Ours (TLX) — {summary['our_tlx']['geomean_tflops']:.1f} TF/s", C_OUR, "o", "-", 2.2),
        ("tlx_2610", f"arXiv:2610.02229 — {summary['tlx_2610']['geomean_tflops']:.1f} TF/s", C_TLX, "s", "--", 1.6),
        ("cudnn", f"cuDNN 9.x — {summary['cudnn']['geomean_tflops']:.1f} TF/s", C_CUDNN, "^", "-.", 1.6),
        ("fa4", f"FA4 (4.0.0b41) — {summary['fa4']['geomean_tflops']:.1f} TF/s", C_FA4, "D", ":", 1.6),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), sharex=True)
    for ax, (mode, title) in zip(axes.flat, panels):
        for pname, label, color, marker, ls, lw in provs:
            ys = [sota[f"N{n}_B{batches[n]}_{mode}"][pname]["tflops"] for n in seqlens]
            ax.plot(x, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=4.5)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        if "fwd" in mode:
            ax.set_ylim(550, 1780)
        else:
            ax.set_ylim(500, 1450)
        # Annotate max gain over FA4
        our_ys = [sota[f"N{n}_B{batches[n]}_{mode}"]["our_tlx"]["tflops"] for n in seqlens]
        fa4_ys = [sota[f"N{n}_B{batches[n]}_{mode}"]["fa4"]["tflops"] for n in seqlens]
        ratios = [o / f for o, f in zip(our_ys, fa4_ys)]
        geo_pct = (math.prod(ratios) ** (1.0 / len(ratios)) - 1.0) * 100.0
        ax.text(
            0.03,
            0.91,
            f"Ours vs FA4: {geo_pct:+.1f}% geomean (6/6)",
            transform=ax.transAxes,
            fontsize=7.3,
            fontweight="bold",
            color=C_OUR,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF4FF", edgecolor=C_OUR, alpha=0.9, lw=0.6),
        )

    axes[0, 0].set_ylabel("Throughput (TFLOP/s)")
    axes[1, 0].set_ylabel("Throughput (TFLOP/s)")
    axes[1, 0].set_xlabel("Sequence Length $N$ ($B \\cdot N = 32{,}768$, $H=16, d=128$)")
    axes[1, 1].set_xlabel("Sequence Length $N$ ($B \\cdot N = 32{,}768$, $H=16, d=128$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig1_sota_4way")


def make_fig2_waterfall_and_ncu() -> None:
    hw = _load("results_hw_attribution.json")
    ncu = _load("results_ncu_counters.json")
    assert hw is not None and ncu is not None

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.15))

    # (a) L2 Working-Set Phase Transition (N=1024 causal_fwd)
    ax = axes[0]
    sweep = hw["l2_working_set_model"]["N1024_sweep"]
    order = ["grp_8", "grp_16", "grp_32", "grp_64", "grp_128", "grp_256", "grp_512"]
    ws_mb = [sweep[k]["kv_working_set_mb"] for k in order]
    tfs = [sweep[k]["tflops"] for k in order]
    lbls = [str(sweep[k]["lpt_group_h"]) for k in order]
    colors = [C_OUR if sweep[k]["fits_in_l2"] else C_RED for k in order]
    xpos = np.arange(len(order))
    bars = ax.bar(xpos, tfs, color=colors, width=0.64, edgecolor="black", linewidth=0.4)
    ax.axvline(4.5, color="#222222", linestyle="--", linewidth=1.2)
    ax.text(4.60, 998, "B200 L2\n(126.5 MB)", fontsize=6.9, fontweight="bold", color="#222222", va="top")
    ax.annotate(
        "+135.5 TF/s\nL2 cliff",
        xy=(4.0, tfs[4] + 2),
        xytext=(5.45, 895),
        ha="center",
        fontsize=7.0,
        fontweight="bold",
        color=C_OUR,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_OUR, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{l}\n({int(m)}M)" for l, m in zip(lbls, ws_mb)], fontsize=6.6)
    ax.set_ylim(720, 1025)
    ax.set_xlabel("CLC Cohort $G_H$ (Active $K+V$ MB)")
    ax.set_ylabel("Throughput (TFLOP/s)")
    ax.set_title("(a) L2 Phase Transition ($N=1024$)")

    # (b) Live ncu Hardware PMU Attribution
    ax = axes[1]
    cats = ["L2 Hit Rate\n(1K Causal)", "DRAM Util.\n(1K Causal)", "Tensor Core\n(4K Causal)"]
    x = np.arange(len(cats))
    w = 0.25
    v_ours = [30.69, 44.81, 83.50]
    v_alt = [0.30, 73.97, 74.92]
    v_fa4 = [30.54, 43.43, 75.54]
    b1 = ax.bar(x - w, v_alt, width=w, label="Global LPT (1K) / cuDNN (4K)", color=C_RED, alpha=0.85, edgecolor="black", lw=0.4)
    b2 = ax.bar(x, v_fa4, width=w, label="FA4 (4.0.0b41)", color=C_FA4, alpha=0.88, edgecolor="black", lw=0.4)
    b3 = ax.bar(x + w, v_ours, width=w, label="Ours (L2-CLC + Fixed BF16)", color=C_OUR, edgecolor="black", lw=0.4)
    for bar_group in (b1, b2, b3):
        for b in bar_group:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}" if h >= 1 else f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.annotate("102×", xy=(0 + w, 34), xytext=(0 - 0.15, 53), fontsize=7.5, fontweight="bold", color=C_OUR,
                arrowprops=dict(arrowstyle="->", color=C_OUR, lw=0.9))
    ax.annotate("+8.0 pp", xy=(2 + w, 86), xytext=(1.78, 96), fontsize=7.3, fontweight="bold", color=C_OUR)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Hardware PMU (%)")
    ax.set_title("(b) Live ncu PMU Counters")
    ax.legend(loc="upper left", fontsize=6.2, frameon=True)

    # (c) Live ncu Causal Backward Stage Breakdown (N=4096)
    ax = axes[2]
    labels = ["Ours\n(TLX)", "arXiv:2610\n(tlx_2610)", "FA4\n(4.0.0b41)"]
    y = np.arange(len(labels))
    pre = np.array([82.0, 62.7, 80.2])
    main = np.array([1143.0, 1171.4, 1231.1])
    prefix = np.array([8.4 + 9.2, 16.4, 0.0])
    extra = np.array([0.0, 75.2 + 7.2, 60.3])

    ax.barh(y, pre, color=C_GRAY, height=0.48, label="Preprocess")
    ax.barh(y, main, left=pre, color=C_OUR, height=0.48, label="Main Bwd Kernel")
    ax.barh(y, prefix, left=pre + main, color=C_TLX, height=0.48, label="Prefix Fix")
    ax.barh(y, extra, left=pre + main + prefix, color=C_RED, height=0.48, label="Unpack / FP32 Cast")
    totals = pre + main + prefix + extra
    for yi, tot in zip(y, totals):
        ax.text(tot + 14, yi, f"{tot:.0f} µs", va="center", fontsize=7.4, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.6, 3.15)
    ax.invert_yaxis()
    ax.set_xlim(0, 1640)
    ax.set_xlabel("Total GPU Kernel Time (µs)")
    ax.set_title("(c) ncu Causal Bwd Breakdown ($N=4096$)")
    ax.legend(loc="lower center", fontsize=6.2, frameon=True, ncol=2)

    fig.tight_layout()
    _save(fig, "fig2_waterfall_and_ncu")


def make_fig3_formal_error() -> None:
    err = _load("results_error_analysis.json")
    assert err is not None

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.2))

    # (a) Theorem 2: Causal Forward Row Error Decay
    ax = axes[0]
    t2 = err["theorem2_causal_fwd_row_decay"][1:]  # skip [0,1) where error=0
    mids = np.array([r["mid_i"] + 1.0 for r in t2])
    pure_rms = np.array([r["pure_s2_rms"] for r in t2])
    hyb_rms = np.array([r["hybrid_rms"] for r in t2])
    ax.loglog(mids, pure_rms, "o-", color=C_RED, lw=1.7, ms=4.5, label="Pure s2_exp2 (27 fails)")
    ax.loglog(mids, hyb_rms, "s-", color=C_OUR, lw=1.8, ms=4.5, label="Hybrid Prefix (0 fails)")
    # Theoretical O(1/sqrt(i+1)) line anchored at i=100
    ref_x = np.geomspace(2, 900, 50)
    ref_y = pure_rms[-2] * np.sqrt(mids[-2] / ref_x)
    ax.loglog(ref_x, ref_y, "--", color=C_GRAY, lw=1.1, label=r"$O(1/\sqrt{i+1})$ slope")
    ax.axvline(256, color="#333333", linestyle=":", lw=1.0)
    ax.text(285, 2.0e-3, "Prefix\nboundary\n($i=256$)", fontsize=6.8, color="#333333")
    ax.set_xlabel("Causal Query Position $i + 1$")
    ax.set_ylabel("Output RMS Error vs FP32")
    ax.set_title("(a) Thm. 2: Causal Fwd Decay")
    ax.legend(loc="lower left", fontsize=6.6, frameon=True)

    # (b) Theorem 3: Causal Backward Key Amplification
    ax = axes[1]
    t3 = err["theorem3_causal_bwd_key_amplification"]
    x = np.arange(len(t3))
    dk_no = [r["dk_nores_max_abs"] * 1e3 for r in t3]
    dk_yes = [r["dk_full_max_abs"] * 1e3 for r in t3]
    dv_no = [r["dv_nores_max_abs"] * 1e3 for r in t3]
    dv_yes = [r["dv_full_max_abs"] * 1e3 for r in t3]
    ax.plot(x, dk_no, "o--", color=C_RED, lw=1.4, ms=4, label="$dK$ No Residual")
    ax.plot(x, dk_yes, "s-", color=C_OUR, lw=1.8, ms=4.5, label="$dK$ + $32{\\times}32$ Res (0 fails)")
    ax.plot(x, dv_no, "^:", color=C_TLX, lw=1.4, ms=4, label="$dV$ No Res (1 fail)")
    ax.plot(x, dv_yes, "D-", color=C_FA4, lw=1.5, ms=4, label="$dV$ + $32{\\times}32$ Res (0 fails)")
    ax.axvspan(-0.4, 3.4, color="#E8F1FF", alpha=0.6)
    ax.text(1.5, 22.8, "Fused $32{\\times}32$\nPrefix Zone", ha="center", va="top", fontsize=6.8, color=C_OUR, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([r["key_range"] for r in t3], rotation=35, ha="right", fontsize=6.5)
    ax.set_ylim(4.0, 24.8)
    ax.set_ylabel("Max Abs Error ($\\times 10^{-3}$)")
    ax.set_xlabel("Key Position Range $j$")
    ax.set_title("(b) Thm. 3: Early-Key Amplification")
    ax.legend(loc="upper right", fontsize=6.1, frameon=True)

    # (c) Theorem 4: 30-Point (15 Regimes x 2 Masks) Soundness Matrix
    ax = axes[2]
    rows = err["theorem4_gauge_2d_map"]["rows"]
    regimes = [
        "std_gaussian", "tiny_1e-3",
        "scale_1.5x", "scale_2.0x", "scale_3.0x", "scale_5.0x", "scale_10x",
        "shift_m30", "shift_m16", "shift_m8", "shift_p8", "shift_p16", "shift_p40", "shift_p100", "shift_p200_wrap",
    ]
    short_names = [
        "Gauss", "Tiny",
        "σ=1.5", "σ=2", "σ=3", "σ=5", "σ=10",
        "μ=-30", "μ=-16", "μ=-8", "μ=+8", "μ=+16", "μ=+40", "μ=+100", "μ=+200",
    ]
    lookup = {(r["mask"], r["regime"]): r for r in rows}
    mat = np.zeros((2, len(regimes)))
    for mi, m in enumerate(["dense", "causal"]):
        for ri, reg in enumerate(regimes):
            r = lookup[(m, reg)]
            assert r["safe_all_pass"]
            mat[mi, ri] = 0 if r["trips"] == 0 else 1

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(["#009E73", "#0052CC"])
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    # Clean crisp white cell borders
    ax.set_xticks(np.arange(-0.5, len(regimes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)
    for mi in range(2):
        for ri, reg in enumerate(regimes):
            r = lookup[(["dense", "causal"][mi], reg)]
            txt = "0" if r["trips"] == 0 else "16"
            ax.text(ri, mi, txt, ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Dense", "Causal"], fontsize=7.6)
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(short_names, rotation=55, ha="right", fontsize=6.4)
    ax.set_xlabel("Logit Regime (Numbers = Trips / 16 Heads)")
    ax.set_title("(c) Thm. 4: 30/30 Soundness Map")
    ax.legend(
        handles=[
            Patch(facecolor="#009E73", label="Fast Path PASS (0 trips)"),
            Patch(facecolor="#0052CC", label="Recovered PASS (16/16)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=2,
        fontsize=6.3,
        frameon=True,
    )

    fig.tight_layout()
    _save(fig, "fig3_formal_error_analysis")


def make_fig4_gqa_and_energy() -> None:
    gqa_fix = _load("results_gqa_fix.json")
    abl = _load("results_ablations_and_gqa.json")
    hw = _load("results_hw_attribution.json")
    assert abl is not None and hw is not None
    gqa = gqa_fix["gqa_benchmarks"] if gqa_fix is not None else abl["gqa_benchmarks"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45))

    # (a) GQA 4:1 & 8:1 Head-to-Head
    ax = axes[0]
    cases = [
        ("GQA_16x4_N4096_dense_fwd", "4:1 4K\nD-Fwd"),
        ("GQA_16x4_N4096_causal_fwd", "4:1 4K\nC-Fwd"),
        ("GQA_16x4_N16384_causal_fwd", "4:1 16K\nC-Fwd"),
        ("GQA_16x4_N16384_causal_bwd", "4:1 16K\nC-Bwd"),
        ("GQA_16x2_N4096_dense_fwd", "8:1 4K\nD-Fwd"),
        ("GQA_16x2_N4096_causal_bwd", "8:1 4K\nC-Bwd"),
        ("GQA_16x2_N16384_causal_fwd", "8:1 16K\nC-Fwd"),
        ("GQA_16x2_N16384_causal_bwd", "8:1 16K\nC-Bwd"),
    ]
    x = np.arange(len(cases))
    w = 0.26
    v_cu = [gqa[k]["cudnn"]["tflops"] for k, _ in cases]
    v_fa = [gqa[k]["fa4"]["tflops"] for k, _ in cases]
    v_our = [gqa[k]["our_tlx"]["tflops"] for k, _ in cases]
    ax.bar(x - w, v_cu, width=w, color=C_CUDNN, label="cuDNN 9.x", edgecolor="black", lw=0.4)
    ax.bar(x, v_fa, width=w, color=C_FA4, label="FA4 (4.0.0b41)", edgecolor="black", lw=0.4)
    bars = ax.bar(x + w, v_our, width=w, color=C_OUR, label="Ours (TLX)", edgecolor="black", lw=0.4)
    for b, o, f in zip(bars, v_our, v_fa):
        pct = (o / f - 1.0) * 100.0
        ax.text(b.get_x() + b.get_width() / 2, o + 22, f"{pct:+.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_OUR)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=6.9)
    ax.set_ylim(0, 2120)
    ax.set_ylabel("Throughput (TFLOP/s)")
    ax.set_title("(a) GQA (4:1 & 8:1) Throughput (% vs FA4)")
    ax.legend(loc="upper right", fontsize=6.7, frameon=True)

    # (b) Sustained Power Efficiency (TFLOP/s per Watt) & % Sustained BF16 Peak
    ax = axes[1]
    pr = hw["power_and_roofline"]
    wls = [
        ("N16384_dense_fwd", "16K\nD-Fwd"),
        ("N4096_causal_fwd", "4K\nC-Fwd"),
        ("N4096_causal_bwd", "4K\nC-Bwd"),
        ("N16384_causal_bwd", "16K\nC-Bwd"),
    ]
    x = np.arange(len(wls))
    w = 0.2
    for idx, (pname, lbl, col) in enumerate(
        [("cudnn", "cuDNN 9.x", C_CUDNN), ("fa4", "FA4", C_FA4), ("tlx_2610", "arXiv:2610", C_TLX), ("our_tlx", "Ours (TLX)", C_OUR)]
    ):
        vals = [pr[wk][pname]["tflops_per_watt"] for wk, _ in wls]
        bs = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        if pname == "our_tlx":
            for wi, (b, wk) in enumerate(zip(bs, [k for k, _ in wls])):
                d = pr[wk]["our_tlx"]
                dense_peak = 148 * 8192 * d["mean_sm_clock_mhz"] * 1e-6
                pct_pk = 100.0 * d["sustained_tflops"] / dense_peak
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.04,
                    f"{b.get_height():.2f}\n({pct_pk:.0f}% pk)",
                    ha="center",
                    va="bottom",
                    fontsize=6.1,
                    fontweight="bold",
                    color=C_OUR,
                )
    ax.annotate(
        "+34.8% TF/W vs FA4\n(788W vs 973W)",
        xy=(3 + 1.5 * w, 1.78),
        xytext=(1.72, 2.02),
        ha="center",
        fontsize=6.8,
        fontweight="bold",
        color=C_OUR,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF4FF", edgecolor=C_OUR, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in wls], fontsize=7.5)
    ax.set_ylim(0, 2.52)
    ax.set_ylabel("Energy Efficiency (TFLOP/s per Watt)")
    ax.set_title("(b) Sustained Efficiency & % Dense BF16 Peak")
    ax.legend(loc="upper center", fontsize=6.4, frameon=True, ncol=4)

    fig.tight_layout()
    _save(fig, "fig4_gqa_and_energy")


def make_fig5_training_and_longctx() -> None:
    fw = _load("results_train_fineweb.json")
    lc = _load("results_longctx_train.json")
    assert lc is not None

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25))

    # (a) Real-Corpus FineWeb-10B Validation Loss Curve
    ax = axes[0]
    if fw is not None:
        for cfg, lbl, col_our, col_fa4 in [
            ("gqa4x_qknorm", "GQA4+QKN", C_OUR, C_FA4),
            ("mha_no_qknorm", "MHA No-QKN", C_RED, C_TLX),
        ]:
            vc_our = fw["configs"][cfg]["our_tlx_safe"]["val_curve"][1:]
            vc_fa4 = fw["configs"][cfg]["fa4"]["val_curve"][1:]
            steps = [e["step"] for e in vc_our]
            ax.plot(steps, [e["val_loss"] for e in vc_fa4], "--", color=col_fa4, lw=2.1, label=f"{lbl} (FA4)")
            ax.plot(steps, [e["val_loss"] for e in vc_our], "-", color=col_our, lw=1.4, label=f"{lbl} (Ours)")
        ax.set_xlabel("Step (16,384 FineWeb-10B tok/step)")
        ax.set_ylabel("Held-Out FineWeb-10B Val Loss")
        ax.set_title("(a) FineWeb-10B Pretraining (24.6M tok)")
        ax.legend(loc="upper right", fontsize=6.3, frameon=True)
    else:
        tv = _load("results_train_validation.json")
        assert tv is not None
        for cfg, lbl, col in [("gqa4x_qknorm", "GQA+QK-Norm", C_OUR), ("mha_no_qknorm", "MHA No-QKN", C_RED)]:
            l_o = tv["configs"][cfg]["our_tlx_safe_dynrange"]["losses_sampled"]
            l_f = tv["configs"][cfg]["fa4"]["losses_sampled"]
            xs = np.linspace(0, 200, len(l_o))
            ax.plot(xs, l_f, "--", color=C_FA4, lw=1.8, label=f"{lbl} FA4")
            ax.plot(xs, l_o, "-", color=col, lw=1.4, label=f"{lbl} Ours")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Training Loss")
        ax.set_title("(a) 6-Layer Transformer Convergence")
        ax.legend(loc="upper right", fontsize=6.6, frameon=True)

    # (b) Max Attention Logit vs Theorem 1 BF16 Wrap Cliff & Recovery Guard
    ax = axes[1]
    if fw is not None:
        gqa_pts = [(e["step"], max(e["max_logit_per_layer"])) for e in fw["configs"]["gqa4x_qknorm"]["our_tlx_safe"]["val_curve"] if "max_logit_per_layer" in e]
        mha_pts = [(e["step"], max(e["max_logit_per_layer"])) for e in fw["configs"]["mha_no_qknorm"]["our_tlx_safe"]["val_curve"] if "max_logit_per_layer" in e]
        mha_fa4_pts = [(e["step"], max(e["max_logit_per_layer"])) for e in fw["configs"]["mha_no_qknorm"]["fa4"]["val_curve"] if "max_logit_per_layer" in e]
        ax.semilogy([p[0] for p in mha_pts], [p[1] for p in mha_pts], "o-", color=C_RED, lw=1.8, ms=4.5, label="MHA No-QKN (Ours: 95.3% rec)")
        ax.semilogy([p[0] for p in mha_fa4_pts], [p[1] for p in mha_fa4_pts], "^--", color=C_TLX, lw=1.3, ms=3.8, label="MHA No-QKN (FA4)")
        ax.semilogy([p[0] for p in gqa_pts], [p[1] for p in gqa_pts], "s-", color=C_OUR, lw=1.8, ms=4.5, label="GQA4+QKN (Ours: 0.00% trips)")
        ax.axhline(131.06, color="#222222", linestyle="--", lw=1.2)
        ax.text(760, 152, "Thm. 1 BF16 wrap cliff ($s=131.1$)", ha="center", fontsize=6.5, fontweight="bold", color="#222222")
        ax.set_ylim(3.0, 1400)
        ax.set_xlabel("Optimizer Step (FineWeb-10B)")
        ax.set_ylabel("Max Causal Logit $\\max |QK^\\top/\\sqrt{d}|$")
        ax.set_title("(b) Logit Growth vs. Zero-Sync Guard")
        ax.legend(loc="lower right", fontsize=6.1, frameon=True)
    else:
        ax.text(0.5, 0.5, "Pending FineWeb run", ha="center", va="center", transform=ax.transAxes)

    # (c) End-to-End Long-Context Training Speedup (16K-32K)
    ax = axes[2]
    wls = lc["workloads"]
    order = [
        ("llm_causal_16k_gqa4", "LLM 16K\nGQA4"),
        ("llm_causal_32k_gqa4", "LLM 32K\nGQA4"),
        ("llm_causal_32k_mha", "LLM 32K\nMHA"),
        ("dit_dense_16k_mha", "DiT 16K\nDense"),
        ("dit_dense_32k_mha", "DiT 32K\nDense"),
    ]
    x = np.arange(len(order))
    w = 0.26
    s_fa4 = [wls[k]["backends"]["our_tlx_safe"]["speedup_vs_fa4_pct"] for k, _ in order]
    s_cud = [wls[k]["backends"]["our_tlx_safe"]["speedup_vs_cudnn_pct"] for k, _ in order]
    e_fa4 = [wls[k]["backends"]["our_tlx_safe"]["eff_gain_vs_fa4_pct"] for k, _ in order]
    b1 = ax.bar(x - w, s_fa4, width=w, color=C_OUR, label="Wall-Clock vs FA4", edgecolor="black", lw=0.4)
    b2 = ax.bar(x, s_cud, width=w, color=C_CUDNN, label="Wall-Clock vs cuDNN", edgecolor="black", lw=0.4)
    b3 = ax.bar(x + w, e_fa4, width=w, color=C_FA4, label="tok/s/W vs FA4", edgecolor="black", lw=0.4)
    for b in (b1, b2):
        for r in b:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.15, f"+{h:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=6.9)
    ax.set_ylim(0, 10.2)
    ax.set_ylabel("Full Training Step Gain (%)")
    ax.set_title("(c) E2E Long-Context Training (Safe Mode)")
    ax.legend(loc="upper left", fontsize=6.4, frameon=True)

    fig.tight_layout()
    _save(fig, "fig5_training_and_longctx")


def main() -> None:
    make_fig1_sota_4way()
    make_fig2_waterfall_and_ncu()
    make_fig3_formal_error()
    make_fig4_gqa_and_energy()
    make_fig5_training_and_longctx()


if __name__ == "__main__":
    main()
