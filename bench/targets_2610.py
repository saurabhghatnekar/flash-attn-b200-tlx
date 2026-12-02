"""Exact Table 5 & Table 6 B200 (1,000 W) targets from arXiv:2610.02229v1."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CaseSpec:
    seqlen: int
    batch: int
    causal: bool
    direction: str  # "fwd" or "bwd"
    fa4_paper_tflops: float
    tlx_paper_tflops: float

    @property
    def mask_name(self) -> str:
        return "causal" if self.causal else "dense"

    @property
    def key(self) -> str:
        return f"N{self.seqlen}_B{self.batch}_{self.mask_name}_{self.direction}"


HEADS = 16
HEADDIM = 128
TOTAL_TOKENS = 32_768  # B * N

# Table 5 (page 13 of arXiv:2610.02229v1): B200 @ 1,000 W, BF16, d=128, H=16, BN=32,768
TABLE5_CASES: list[CaseSpec] = [
    # N=1024, B=32
    CaseSpec(1024, 32, False, "fwd", 1373.7, 1558.2),
    CaseSpec(1024, 32, False, "bwd", 822.9, 982.2),
    CaseSpec(1024, 32, True, "fwd", 719.6, 692.4),
    CaseSpec(1024, 32, True, "bwd", 485.3, 555.3),
    # N=2048, B=16
    CaseSpec(2048, 16, False, "fwd", 1467.0, 1659.0),
    CaseSpec(2048, 16, False, "bwd", 1061.1, 1223.1),
    CaseSpec(2048, 16, True, "fwd", 1019.7, 995.9),
    CaseSpec(2048, 16, True, "bwd", 750.8, 850.3),
    # N=4096, B=8
    CaseSpec(4096, 8, False, "fwd", 1520.5, 1715.0),
    CaseSpec(4096, 8, False, "bwd", 1227.8, 1363.1),
    CaseSpec(4096, 8, True, "fwd", 1244.0, 1230.6),
    CaseSpec(4096, 8, True, "bwd", 985.3, 1081.5),
    # N=8192, B=4
    CaseSpec(8192, 4, False, "fwd", 1548.9, 1748.4),
    CaseSpec(8192, 4, False, "bwd", 1330.1, 1453.7),
    CaseSpec(8192, 4, True, "fwd", 1381.9, 1387.4),
    CaseSpec(8192, 4, True, "bwd", 1161.1, 1261.6),
    # N=16384, B=2
    CaseSpec(16384, 2, False, "fwd", 1566.2, 1770.6),
    CaseSpec(16384, 2, False, "bwd", 1391.9, 1425.7),
    CaseSpec(16384, 2, True, "fwd", 1466.6, 1452.8),
    CaseSpec(16384, 2, True, "bwd", 1282.4, 1355.6),
    # N=32768, B=1
    CaseSpec(32768, 1, False, "fwd", 1582.5, 1786.8),
    CaseSpec(32768, 1, False, "bwd", 1249.7, 1326.7),
    CaseSpec(32768, 1, True, "fwd", 1510.2, 1488.9),
    CaseSpec(32768, 1, True, "bwd", 1355.7, 1317.8),
]

TABLE5_BY_KEY: dict[str, CaseSpec] = {c.key: c for c in TABLE5_CASES}

# Table 6 geometric means (TFLOP/s) and FA4-relative gains
TABLE6_SUMMARY = {
    "dense_fwd": {"fa4": 1508.1, "tlx": 1704.5, "gain_pct": 13.0},
    "dense_bwd": {"fa4": 1163.5, "tlx": 1285.1, "gain_pct": 10.4},
    "causal_fwd": {"fa4": 1186.8, "tlx": 1168.6, "gain_pct": -1.5},
    "causal_bwd": {"fa4": 947.7, "tlx": 1023.7, "gain_pct": 8.0},
    "all_24": {"fa4": 1185.3, "tlx": 1272.3, "gain_pct": 7.3},
}


def attention_flops(
    batch: int,
    seqlen: int,
    heads: int,
    headdim: int,
    causal: bool,
    direction: str,
) -> float:
    """Exact FLOP convention from Section 6.1 of arXiv:2610.02229."""
    base = 4.0 if direction == "fwd" else 10.0
    flops = base * batch * heads * (seqlen ** 2) * headdim
    if causal:
        flops *= 0.5
    return flops


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))
