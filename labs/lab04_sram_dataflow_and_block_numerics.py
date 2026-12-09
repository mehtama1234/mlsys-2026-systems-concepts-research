#!/usr/bin/env python3
"""Zero-GPU Lab 04: SRAM Dataflow vs HBM Decode & ScaleSearch Block Floating Point.

Verifies two Plane-1 MLSys 2026 mechanisms:
1. ScaleSearch vs max-magnitude scaling on a 4-bit signed Block Floating Point (BFP) block
   containing a single outlier (quantifying exact MSE reduction).
2. Decode token latency under HBM (21% effective GPU bandwidth per Dataflow paper) vs
   FP4 microscaling + casting-free FP8 vs on-chip SRAM dataflow (SHIP).
"""
from __future__ import annotations


def quantize_dequantize_block(values: list[float], scale: float, qmax: int = 7) -> list[float]:
    """Symmetric 4-bit integer-like block quantization with shared scale."""
    out = []
    for v in values:
        q = round(v / scale)
        q = max(-qmax, min(qmax, q))
        out.append(q * scale)
    return out


def mse(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)


def simulate() -> dict:
    # 1. Outlier-skewed 16-element microscaled block (typical transformer activation/weight block)
    block = [
        0.12, -0.18, 0.25, -0.09, 0.31, -0.22, 0.15, -0.27,
        0.19, -0.14, 0.28, -0.11, 0.21, -0.16, 0.24, 3.80,
    ]
    max_abs = max(abs(x) for x in block)
    naive_scale = max_abs / 7.0
    naive_mse = mse(block, quantize_dequantize_block(block, naive_scale))

    # ScaleSearch: grid search over candidate scales in [0.15 * naive_scale, 1.0 * naive_scale]
    best_scale = naive_scale
    best_mse = naive_mse
    for step in range(15, 101):
        cand = naive_scale * (step / 100.0)
        err = mse(block, quantize_dequantize_block(block, cand))
        if err < best_mse:
            best_mse = err
            best_scale = cand

    # 2. Decode memory-transfer latency model for 70B model weights per generated token
    # BF16 = 140 GB, FP8 w/ Q/DQ overhead = 85 GB eff, MXFP4 = 35 GB
    gpu_peak_bw_gbs = 8000.0  # B200 HBM3e peak
    gpu_eff_bw_21pct = gpu_peak_bw_gbs * 0.21  # Dataflow paper GPU decode utilization floor
    sram_pipeline_bw_gbs = 80000.0  # Multi-chip on-chip SRAM aggregate bandwidth (SHIP)

    bf16_gpu_ms = (140.0 / gpu_eff_bw_21pct) * 1000.0
    mxfp4_gpu_ms = (35.0 / (gpu_peak_bw_gbs * 0.55)) * 1000.0
    sram_ms = (70.0 / sram_pipeline_bw_gbs) * 1000.0

    return {
        "lab_id": "lab04_sram_dataflow_and_block_numerics",
        "topic": "SRAM Dataflow Inference Pipelines & Casting-Free Block-Scaled Numerics",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "naive_max_scale": round(naive_scale, 4),
            "scalesearch_opt_scale": round(best_scale, 4),
            "naive_block_mse": round(naive_mse, 6),
            "scalesearch_block_mse": round(best_mse, 6),
            "mse_reduction_pct": round((1.0 - best_mse / naive_mse) * 100.0, 1),
            "bf16_gpu_21pct_bw_tbt_ms": round(bf16_gpu_ms, 2),
            "mxfp4_gpu_tbt_ms": round(mxfp4_gpu_ms, 2),
            "sram_ship_tbt_ms": round(sram_ms, 2),
        },
        "takeaway": (
            f"ScaleSearch cuts 4-bit block MSE by {(1.0 - best_mse / naive_mse) * 100.0:.1f}% on an outlier block "
            f"by trading slight outlier clipping for finer bulk resolution; moving from 21%-utilized HBM BF16 "
            f"({bf16_gpu_ms:.1f} ms/tok) to MXFP4 ({mxfp4_gpu_ms:.1f} ms) or SRAM SHIP ({sram_ms:.2f} ms) "
            "breaks the decode movement wall."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
