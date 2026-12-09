#!/usr/bin/env python3
"""Zero-GPU Lab 06: Speculative Decoding Batch-Size Crossover & Parallel Diffusion Drafting.

Verifies two Plane-4 MLSys 2026 findings:
1. 'Speculative Decoding: Performance or Illusion?' — Roofline batch-size crossover where
   target verification shifts from memory-bound to compute-bound and SD speedup collapses < 1.0x.
2. 'SpecDiff-2 / TiDAR' — Parallel diffusion drafting eliminates sequential draft steps.
"""
from __future__ import annotations


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """Expected tokens emitted per verification step (1 guaranteed + geometric draft accepts)."""
    return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)


def target_step_ms(batch_size: int, tokens_per_seq: int, ridge_tokens: int = 96) -> float:
    """Roofline step time: flat (10 ms) below ridge_tokens (mem-bound), linear above (compute-bound)."""
    total_tokens = batch_size * tokens_per_seq
    return 10.0 * max(1.0, total_tokens / ridge_tokens)


def sd_speedup(batch_size: int, k: int = 5, alpha: float = 0.78, parallel_draft: bool = False) -> float:
    """Throughput speedup of speculative decoding vs baseline autoregressive decoding."""
    base_ms_per_tok = target_step_ms(batch_size, 1)
    # Serial draft runs k sequential small steps; parallel diffusion draft runs 1 parallel pass
    draft_ms = 1.6 if parallel_draft else (0.9 * k)
    verify_ms = target_step_ms(batch_size, k + 1)
    exp_toks = expected_accepted_tokens(alpha, k)
    sd_ms_per_tok = (draft_ms + verify_ms) / exp_toks
    return base_ms_per_tok / sd_ms_per_tok


def simulate() -> dict:
    b1_serial = sd_speedup(1, k=5, alpha=0.78, parallel_draft=False)
    b1_diff = sd_speedup(1, k=5, alpha=0.78, parallel_draft=True)
    b16_serial = sd_speedup(16, k=5, alpha=0.78, parallel_draft=False)
    b32_serial = sd_speedup(32, k=5, alpha=0.78, parallel_draft=False)
    b64_serial = sd_speedup(64, k=5, alpha=0.78, parallel_draft=False)
    b64_diff = sd_speedup(64, k=5, alpha=0.78, parallel_draft=True)

    return {
        "lab_id": "lab06_speculative_decoding_reality_and_diffusion",
        "topic": "Speculative Decoding Reality Check, Sparse Self-Speculation & Diffusion Drafters",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "expected_tokens_per_step_k5_a078": round(expected_accepted_tokens(0.78, 5), 2),
            "b1_serial_sd_speedup_x": round(b1_serial, 2),
            "b1_parallel_diffusion_sd_speedup_x": round(b1_diff, 2),
            "b16_serial_sd_speedup_x": round(b16_serial, 2),
            "b32_serial_sd_speedup_x": round(b32_serial, 2),
            "b64_serial_sd_speedup_x": round(b64_serial, 2),
            "b64_parallel_diffusion_sd_speedup_x": round(b64_diff, 2),
        },
        "takeaway": (
            f"At B=1, speculative decoding delivers {b1_serial:.2f}x (serial) and {b1_diff:.2f}x (parallel diffusion "
            f"drafter); by B=64, compute saturation collapses serial SD to {b64_serial:.2f}x (a net slowdown), "
            "proving batch-aware gating is mandatory in production."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
