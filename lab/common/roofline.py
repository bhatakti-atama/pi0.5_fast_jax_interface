"""Roofline math: how fast a kernel *could* run, and how close we got.

Every kernel does some math (FLOPs) and moves some bytes between HBM and the
chip. Whichever takes longer sets the best possible time (primer §2.2):

    ideal time = max(FLOPs / peak FLOP/s,  bytes / peak bandwidth)

A kernel is judged by measured ÷ ideal, never by its raw time alone.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Peak:
    """Published peak numbers for one chip (primer §2.4). Real code reaches less."""

    flops: float  # bf16 FLOP/s
    bytes_per_s: float  # HBM bandwidth, bytes/s


# Keyed by jax.devices()[0].device_kind, exactly as JAX reports it.
PEAKS: dict[str, Peak] = {
    "NVIDIA GeForce RTX 3080": Peak(59e12, 760e9),
    "TPU v5 lite": Peak(197e12, 819e9),  # v5e
    "TPU v6 lite": Peak(918e12, 1640e9),  # v6e (Trillium)
}


def peak_for(device_kind: str) -> Peak | None:
    """None for a chip we have no numbers for: results still save, without percentages."""
    return PEAKS.get(device_kind)


@dataclass(frozen=True)
class Cost:
    """Work one call of a kernel must do: FLOPs and bytes moved to/from HBM."""

    flops: float
    bytes: float

    @property
    def intensity(self) -> float:
        """FLOPs per byte. Above the chip's ridge point → compute-bound; below → memory-bound."""
        return self.flops / self.bytes

    def ideal_ms(self, peak: Peak) -> float:
        return max(self.flops / peak.flops, self.bytes / peak.bytes_per_s) * 1e3


def elementwise_cost(n: int, in_bytes: int, out_bytes: int, flops_per_elem: float) -> Cost:
    """n elements, each read once (in_bytes) and written once (out_bytes)."""
    return Cost(flops=n * flops_per_elem, bytes=n * (in_bytes + out_bytes))


def matmul_cost(
    m: int, k: int, n: int, *, x_bytes: int = 2, w_bits: int = 16, out_bytes: int = 2, scale_bytes: int = 0
) -> Cost:
    """(m×k) @ (k×n): 2 FLOPs (multiply + add) per m·k·n, and every operand read/written once.

    Reading each operand exactly once is the ideal; a kernel that re-reads tiles
    moves more bytes than this, which is exactly what the roofline gap exposes.
    """
    return Cost(
        flops=2 * m * k * n,
        bytes=m * k * x_bytes + k * n * w_bits / 8 + m * n * out_bytes + scale_bytes,
    )


def achieved(cost: Cost, ms: float, peak: Peak | None) -> dict:
    """What a measured time means: throughput, and fraction of the chip's peak."""
    seconds = ms / 1e3
    out = {
        "gb_per_s": cost.bytes / seconds / 1e9,
        "tflop_per_s": cost.flops / seconds / 1e12,
        "intensity": cost.intensity,
        "ideal_ms": None,
        "measured_over_ideal": None,
        "pct_peak_bw": None,
        "pct_peak_flops": None,
    }
    if peak is not None:
        ideal = cost.ideal_ms(peak)
        out.update(
            ideal_ms=ideal,
            measured_over_ideal=ms / ideal,
            pct_peak_bw=100 * cost.bytes / seconds / peak.bytes_per_s,
            pct_peak_flops=100 * cost.flops / seconds / peak.flops,
        )
    return out
