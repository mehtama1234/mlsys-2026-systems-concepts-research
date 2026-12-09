#!/usr/bin/env python3
"""Zero-GPU Lab 05: Pragmatic Prefill-Decode Disaggregation vs Elastic Role Switching.

Models an 8-GPU serving cluster under two contrasting traffic regimes:
1. RAG Burst (long prompts: 4096 in / 128 out) -> prefill-heavy.
2. Reasoning Burst (short prompts: 512 in / 2048 out) -> decode-heavy.
Compares Static 4P:4D Disaggregation vs Elastic Role-Switching Disaggregation
and measures KV-transfer overhead and stranded GPU capacity.
"""
from __future__ import annotations


def cluster_goodput_rps(
    p_gpus: int,
    d_gpus: int,
    prefill_tokens_per_req: int,
    decode_tokens_per_req: int,
    p_cap_tok_s: float = 24000.0,
    d_cap_tok_s: float = 3200.0,
    kv_transfer_tax_s: float = 0.015,
) -> dict:
    p_rps = (p_gpus * p_cap_tok_s) / prefill_tokens_per_req
    d_rps = (d_gpus * d_cap_tok_s) / decode_tokens_per_req
    # Account for KV-transfer pipeline tax on effective throughput
    eff_rps = min(p_rps, d_rps) * (1.0 - min(0.25, kv_transfer_tax_s * (prefill_tokens_per_req / 4096.0)))
    # Stranded fraction of the over-provisioned pool
    p_util = min(1.0, eff_rps / max(p_rps, 1e-9))
    d_util = min(1.0, eff_rps / max(d_rps, 1e-9))
    avg_util = (p_gpus * p_util + d_gpus * d_util) / (p_gpus + d_gpus)
    return {"rps": round(eff_rps, 2), "avg_gpu_util": round(avg_util, 3)}


def simulate() -> dict:
    # Regime A: RAG Burst (4096 in, 128 out)
    static_rag = cluster_goodput_rps(4, 4, 4096, 128)
    elastic_rag = max(
        (cluster_goodput_rps(p, 8 - p, 4096, 128) for p in range(1, 8)),
        key=lambda x: x["rps"],
    )

    # Regime B: Reasoning Burst (512 in, 2048 out)
    static_reason = cluster_goodput_rps(4, 4, 512, 2048)
    elastic_reason = max(
        (cluster_goodput_rps(p, 8 - p, 512, 2048) for p in range(1, 8)),
        key=lambda x: x["rps"],
    )

    return {
        "lab_id": "lab05_pragmatic_inference_disaggregation",
        "topic": "Pragmatic Prefill-Decode Disaggregation, Superchip Rotary Scheduling & Cold Starts",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "static_4p4d_rag_rps": static_rag["rps"],
            "elastic_rag_rps": elastic_rag["rps"],
            "rag_elastic_gain_x": round(elastic_rag["rps"] / static_rag["rps"], 2),
            "static_4p4d_reasoning_rps": static_reason["rps"],
            "elastic_reasoning_rps": elastic_reason["rps"],
            "reasoning_elastic_gain_x": round(elastic_reason["rps"] / static_reason["rps"], 2),
            "static_reasoning_gpu_util": static_reason["avg_gpu_util"],
            "elastic_reasoning_gpu_util": elastic_reason["avg_gpu_util"],
        },
        "takeaway": (
            f"A static 4P:4D cluster strands half its GPUs under traffic drift (util={static_reason['avg_gpu_util']} on "
            f"reasoning bursts); elastic role switching lifts throughput {elastic_rag['rps'] / static_rag['rps']:.2f}x "
            f"on RAG bursts and {elastic_reason['rps'] / static_reason['rps']:.2f}x on reasoning bursts."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
