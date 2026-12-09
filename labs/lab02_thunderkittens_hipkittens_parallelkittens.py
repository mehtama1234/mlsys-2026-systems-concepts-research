#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 02: ParallelKittens Intra-SM vs Inter-SM Overlap Regime."""
from __future__ import annotations


def simulate(seed: int = 42) -> dict:
    # Verified 8xH100 BF16 GEMM (N=32,768) measurements from ParallelKittens
    rs = {"no_overlap": 510.1, "intra_sm": 743.7, "inter_sm": 618.1}
    ar = {"no_overlap": 450.9, "intra_sm": 172.3, "inter_sm": 623.9}

    rs_best_mode = max(rs, key=lambda k: rs[k])
    ar_best_mode = max(ar, key=lambda k: ar[k])
    rs_gain_vs_none = rs[rs_best_mode] / rs["no_overlap"]
    ar_gain_vs_none = ar[ar_best_mode] / ar["no_overlap"]
    ar_intra_regression = ar["intra_sm"] / ar["no_overlap"]

    return {
        "lab_id": "lab02_thunderkittens_hipkittens_parallelkittens",
        "title": "Intra-SM vs Inter-SM Overlap Regime Across Collective Primitives",
        "passed": rs_best_mode == "intra_sm" and ar_best_mode == "inter_sm",
        "metrics": {
            "reduce_scatter_best_mode": rs_best_mode,
            "reduce_scatter_speedup_vs_none": round(rs_gain_vs_none, 3),
            "all_reduce_best_mode": ar_best_mode,
            "all_reduce_speedup_vs_none": round(ar_gain_vs_none, 3),
            "all_reduce_intra_sm_regression_ratio": round(ar_intra_regression, 3),
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
