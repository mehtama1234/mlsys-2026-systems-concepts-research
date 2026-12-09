#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 04: IEEE-754 Non-Associativity & Batch-Neighborhood Token Drift."""
from __future__ import annotations

import random


def sum_left_to_right(xs: list[float]) -> float:
    acc = 0.0
    for x in xs:
        acc += x
    return acc


def sum_pairwise(xs: list[float]) -> float:
    if len(xs) == 1:
        return xs[0]
    mid = len(xs) // 2
    return sum_pairwise(xs[:mid]) + sum_pairwise(xs[mid:])


def simulate(seed: int = 42) -> dict:
    rng = random.Random(seed)
    # Construct near-tie dot product values where rounding order flips which of two tokens wins
    flips = 0
    trials = 200
    max_abs_diff = 0.0
    for _ in range(trials):
        vec_a = [rng.uniform(-1e4, 1e4) for _ in range(64)]
        # Make sum_a ~ 0.0 by balancing last term
        s_partial = sum_left_to_right(vec_a[:-1])
        vec_a[-1] = -s_partial + 1e-12

        s_seq = sum_left_to_right(vec_a)
        s_tree = sum_pairwise(vec_a)
        diff = abs(s_seq - s_tree)
        if diff > max_abs_diff:
            max_abs_diff = diff
        # Token A beats Token B (score 0.0) if sum > 0.0
        if (s_seq > 0.0) != (s_tree > 0.0):
            flips += 1

    return {
        "lab_id": "lab04_gpu_non_determinism_batch_invariance",
        "title": "IEEE-754 Non-Associativity & Greedy Token Flips Across Reduction Trees",
        "passed": max_abs_diff > 0.0 and flips > 0,
        "metrics": {
            "trials": trials,
            "greedy_token_flips": flips,
            "flip_rate_pct": round(100.0 * flips / trials, 2),
            "max_float64_sum_diff": f"{max_abs_diff:.3e}",
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
