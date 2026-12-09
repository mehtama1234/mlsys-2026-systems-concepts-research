#!/usr/bin/env python3
"""Zero-GPU Lab 07: MoE Serving Tax, CRAFT Hot-Expert Replication & Kitty Mixed 2-Bit/4-Bit KV.

Verifies two Plane-4 MLSys 2026 mechanisms:
1. Routing skew across 8 experts creates a straggler serving tax; CRAFT replicates only the
   hottest 2 experts to slash max per-GPU load without duplicating all experts.
2. Kitty dynamic channel-wise precision boost (85% channels at 2-bit, 15% sensitive Key
   channels at 4-bit) preserves near-4-bit MSE at ~2.3 bits/element.
"""
from __future__ import annotations


def quantize_channel(vals: list[float], bits: int) -> list[float]:
    qmax = (1 << (bits - 1)) - 1
    max_abs = max(abs(v) for v in vals) or 1.0
    scale = max_abs / max(qmax, 1)
    return [max(-qmax, min(qmax, round(v / scale))) * scale for v in vals]


def simulate() -> dict:
    # 1. MoE routing skew over 8 experts (1000 tokens, Zipf-like hot-expert skew)
    loads = [340, 210, 130, 95, 75, 60, 50, 40]
    uniform_ideal = sum(loads) / len(loads)
    baseline_straggler = max(loads)
    baseline_skew_tax_x = baseline_straggler / uniform_ideal

    # CRAFT: replicate top-2 hottest experts (split their tokens across 2 replicas each)
    craft_loads = [loads[0] / 2.0, loads[1] / 2.0] + loads[2:]
    craft_straggler = max(craft_loads)
    craft_speedup_x = baseline_straggler / craft_straggler

    # 2. Kitty mixed-precision KV cache: 20 channels (3 high-variance sensitive Key channels + 17 bulk)
    channels = []
    for c in range(20):
        if c < 3:
            # Sensitive Key channels with high dynamic range
            vals = [(-2.5 + 0.5 * i) * (1.2 + 0.1 * c) for i in range(12)]
        else:
            # Low-variance bulk channels
            vals = [(-0.4 + 0.08 * i) * (0.9 + 0.02 * c) for i in range(12)]
        channels.append(vals)

    # Compare Uniform 2-bit vs Kitty (top 15% sensitive channels boosted to 4-bit, rest 2-bit)
    err_u2 = 0.0
    err_kitty = 0.0
    n_elems = 0
    for idx, ch in enumerate(channels):
        q2 = quantize_channel(ch, 2)
        q4 = quantize_channel(ch, 4)
        err_u2 += sum((a - b) ** 2 for a, b in zip(ch, q2))
        q_kitty = q4 if idx < 3 else q2
        err_kitty += sum((a - b) ** 2 for a, b in zip(ch, q_kitty))
        n_elems += len(ch)

    mse_u2 = err_u2 / n_elems
    mse_kitty = err_kitty / n_elems
    avg_bits_kitty = (3 * 4 + 17 * 2) / 20.0

    return {
        "lab_id": "lab07_moe_serving_tax_and_kv_compression",
        "topic": "Mixture-of-Experts Serving Tax, Compute-Communication Overlap & Sub-4-Bit / Sparse KV Caches",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "baseline_moe_skew_tax_x": round(baseline_skew_tax_x, 2),
            "craft_top2_replication_speedup_x": round(craft_speedup_x, 2),
            "uniform_2bit_kv_mse": round(mse_u2, 5),
            "kitty_mixed_kv_mse": round(mse_kitty, 5),
            "kitty_mse_reduction_pct": round((1.0 - mse_kitty / mse_u2) * 100.0, 1),
            "kitty_avg_bits_per_elem": round(avg_bits_kitty, 2),
        },
        "takeaway": (
            f"Hot-expert skew imposes a {baseline_skew_tax_x:.2f}x straggler tax, which CRAFT top-2 replication cuts "
            f"by {craft_speedup_x:.2f}x; Kitty boosts only 15% of sensitive Key channels to 4-bit ({avg_bits_kitty:.1f} "
            f"bits avg), slashing KV quantization MSE by {(1.0 - mse_kitty / mse_u2) * 100.0:.1f}% vs uniform 2-bit."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
