#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 03: Agentic Kernel Sandbox Speedup vs Production Memory Cap."""
from __future__ import annotations


def simulate(seed: int = 42) -> dict:
    # Production GPU available activation+KV memory budget (GB)
    available_mem_gb = 40.0

    # Baseline production kernel: 1.0 ms per batch item, 0.5 GB workspace per concurrent request
    base_lat_ms = 1.0
    base_mem_per_req_gb = 0.5
    base_max_batch = int(available_mem_gb / base_mem_per_req_gb)  # 80
    base_prod_rps = base_max_batch / (base_lat_ms / 1000.0)

    # Sandbox-tuned agentic kernel: 1.8x faster in isolation (0.556 ms), but inflates workspace memory 3.2x (1.6 GB/req)
    agent_lat_ms = base_lat_ms / 1.8
    agent_mem_per_req_gb = base_mem_per_req_gb * 3.2
    agent_max_batch = int(available_mem_gb / agent_mem_per_req_gb)  # 25
    agent_prod_rps = agent_max_batch / (agent_lat_ms / 1000.0)

    sandbox_speedup = base_lat_ms / agent_lat_ms
    production_throughput_ratio = agent_prod_rps / base_prod_rps

    return {
        "lab_id": "lab03_agentic_kernel_generation_gap",
        "title": "Benchmark-to-Production Gap: Sandbox Speedup vs. Peak Memory Inflation",
        "passed": sandbox_speedup > 1.0 and production_throughput_ratio < 1.0,
        "metrics": {
            "sandbox_speedup": round(sandbox_speedup, 2),
            "base_max_concurrent_batch": base_max_batch,
            "agent_max_concurrent_batch": agent_max_batch,
            "base_prod_req_per_sec": round(base_prod_rps, 1),
            "agent_prod_req_per_sec": round(agent_prod_rps, 1),
            "production_throughput_ratio": round(production_throughput_ratio, 3),
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
