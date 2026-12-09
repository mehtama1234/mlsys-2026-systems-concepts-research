#!/usr/bin/env python3
"""Zero-GPU Lab 03: Agentic Kernel Optimization — Sandbox Proxy Gaming vs Trace-Grounded Guards.

Deterministic simulation contrasting:
1. Naive sandbox optimization (isolated single-op speedup proxy) -> selects kernels that
   inflate memory or regress on dynamic serving shapes (FastKernels failure mode).
2. Guarded trace-grounded search + experience memory (FlashInfer-Bench + TritorX + AccelOpt) ->
   rejects unsafe shortcuts and compounds verified production speedups.
"""
from __future__ import annotations


def simulate() -> dict:
    # Deterministic candidate kernel pool generated over 8 agent iterations
    # Each candidate: (name, sandbox_speedup, prod_speedup, passes_opinfo, peak_mem_ratio)
    candidates = [
        ("iter1_unfused_baseline", 1.00, 1.00, True, 1.00),
        ("iter2_hardcoded_shape_hack", 2.35, 0.72, False, 1.45),
        ("iter3_tiling_v1", 1.28, 1.22, True, 1.02),
        ("iter4_mem_bloat_prefetch", 2.60, 0.85, True, 1.85),
        ("iter5_warp_tile_mem_opt", 1.54, 1.48, True, 0.96),
        ("iter6_relaxed_fp_shortcut", 2.80, 0.65, False, 1.10),
        ("iter7_fused_epilogue_v2", 1.78, 1.71, True, 0.94),
        ("iter8_accelopt_memory_guided", 1.92, 1.86, True, 0.92),
    ]

    # Naive sandbox selector: maximizes sandbox_speedup blindly
    naive_best = max(candidates, key=lambda c: c[1])

    # Guarded selector (FlashInfer-Bench + TritorX OpInfo + memory cap <= 1.10x)
    guarded_valid = [c for c in candidates if c[3] and c[4] <= 1.10]
    guarded_best = max(guarded_valid, key=lambda c: c[2])

    return {
        "lab_id": "lab03_agentic_kernel_and_asic_optimization",
        "topic": "Self-Improving Agentic Kernel Optimization & Virtuous Benchmark Loops",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "naive_selected": naive_best[0],
            "naive_sandbox_speedup_x": naive_best[1],
            "naive_production_speedup_x": naive_best[2],
            "naive_passes_opinfo": naive_best[3],
            "guarded_selected": guarded_best[0],
            "guarded_production_speedup_x": guarded_best[2],
            "guarded_peak_mem_ratio": guarded_best[4],
            "production_gain_over_naive_x": round(guarded_best[2] / naive_best[2], 2),
        },
        "takeaway": (
            f"Optimizing an unguarded sandbox proxy picks {naive_best[0]} (2.80x sandbox -> {naive_best[2]}x "
            f"production failure), whereas trace-grounded OpInfo + memory guards pick {guarded_best[0]} "
            f"({guarded_best[2]}x verified production speedup, {guarded_best[2] / naive_best[2]:.2f}x over naive)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
