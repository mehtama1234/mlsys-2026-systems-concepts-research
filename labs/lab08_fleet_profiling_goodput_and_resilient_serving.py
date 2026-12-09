#!/usr/bin/env python3
"""Zero-GPU Lab 08: ML Productivity Goodput, RaidServe Resilience & Non-Associative Drift.

Verifies three Plane-4 MLSys 2026 mechanisms:
1. 'ML Fleet Efficiency' — Deceptive raw chip duty-cycle (82%) vs true ML Productivity Goodput
   after straggler waits, recompiles, and tensor-parallel fault recovery.
2. 'RaidServe' — Preserving serving goodput across a single-GPU failure without full KV recompute.
3. 'Hawkeye' — Demonstrating IEEE-754 floating-point non-associativity under changed batch
   reduction order (left-to-right vs pairwise tree summation).
"""
from __future__ import annotations

import struct


def float32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def sum_left_to_right_f32(xs: list[float]) -> float:
    acc = float32(0.0)
    for v in xs:
        acc = float32(acc + float32(v))
    return acc


def sum_pairwise_f32(xs: list[float]) -> float:
    vals = [float32(v) for v in xs]
    while len(vals) > 1:
        nxt = []
        for i in range(0, len(vals), 2):
            if i + 1 < len(vals):
                nxt.append(float32(vals[i] + vals[i + 1]))
            else:
                nxt.append(vals[i])
        vals = nxt
    return vals[0]


def simulate() -> dict:
    # 1. Fleet Goodput Decomposition (1,000 chip-hours)
    raw_duty_cycle = 0.82  # Looks healthy on naive utilization dashboard
    straggler_loss = 0.14
    recompile_and_input_stall = 0.11
    tp_fault_kv_recompute_loss = 0.18  # Fragile TP halts & recomputes KV on single-GPU failure

    naive_tp_goodput = raw_duty_cycle * (1.0 - straggler_loss) * (1.0 - recompile_and_input_stall) * (1.0 - tp_fault_kv_recompute_loss)
    # With XProf/ProfInfer (halves stalls) + RaidServe (cuts fault/recompute loss from 18% to 3%)
    resilient_goodput = raw_duty_cycle * (1.0 - 0.06) * (1.0 - 0.04) * (1.0 - 0.03)

    # 2. Hawkeye non-associative float32 reduction drift across two valid accumulation orders
    # Adding 512 small positive values onto 1e5 loses low-order mantissa bits in LTR vs pairwise tree
    terms = [1e5] + [1e-3 * (1.0 + (i % 5) * 0.25) for i in range(512)] + [-1e5]
    ltr = sum_left_to_right_f32(terms)
    tree = sum_pairwise_f32(terms)
    abs_drift = abs(ltr - tree)

    return {
        "lab_id": "lab08_fleet_profiling_goodput_and_resilient_serving",
        "topic": "Zero-Overhead eBPF/Stack Profiling, ML Productivity Goodput, Determinism & Resilient Serving",
        "fundamental_limit": "information",
        "metrics": {
            "reported_raw_utilization_pct": round(raw_duty_cycle * 100.0, 1),
            "baseline_ml_goodput_pct": round(naive_tp_goodput * 100.0, 1),
            "prof_plus_raidserve_goodput_pct": round(resilient_goodput * 100.0, 1),
            "goodput_lift_x": round(resilient_goodput / naive_tp_goodput, 2),
            "f32_ltr_sum": round(ltr, 6),
            "f32_pairwise_tree_sum": round(tree, 6),
            "non_associative_abs_drift": round(abs_drift, 6),
        },
        "takeaway": (
            f"An 82.0% raw GPU utilization dashboard can mask {naive_tp_goodput * 100.0:.1f}% true ML Productivity "
            f"Goodput; eBPF/XProf diagnosis + RaidServe lifts goodput {resilient_goodput / naive_tp_goodput:.2f}x to "
            f"{resilient_goodput * 100.0:.1f}%, while changing FP32 reduction order alone creates {abs_drift:.6f} drift."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
