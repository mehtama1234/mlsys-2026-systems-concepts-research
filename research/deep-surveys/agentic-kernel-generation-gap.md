# Peak-Memory Inflation Turns Isolated 1.8x Speedups Into 0.56x Production Throughput Drops

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` (`SHA-256: c270022d8990d194cf7f5129a06eb87f04d9f3b2bad04af53bc13da97714837e`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - KernelBench (Ouyang et al., 2025): https://github.com/ScalingIntelligence/KernelBench
  - FastKernels (2026): https://arxiv.org/html/2605.23215
  - KernelBench-Verified (June 2026): https://arxiv.org/html/2607.16241v1
  - KernelBench Hard (Dec 2026): https://llm-stats.com/benchmarks/kernelbench-hard

## Why Do Faster Single-Operator GPU Routines Shrink Concurrent Serving Capacity?

An agent-generated GPU routine can run `1.8x` faster in isolation on a fixed input shape, yet shrink live serving throughput to `0.562x` of the baseline. Why does a faster operator make a production server slower? Because trading extra scratchpad memory for speed shrinks the maximum concurrent batch size from 80 down to 25 requests, starving the GPU of concurrency.

## 1. Problem Framing: Why Sandbox Speedups Fail in Production

Following KernelBench (250 PyTorch-to-GPU tasks across Levels 1–4), iterative agentic frameworks (AccelOpt, STARK, KernelEvolve, KernelSkill) autonomously compile, profile, and refine CUDA, Triton, and ASIC operators. However, `FastKernels` (2026) and `KernelBench-Verified` (June 2026) show that GPU routines scoring strongly in isolated sandboxes routinely regress when integrated into production serving stacks like `vLLM` and `SGLang`.

## 2. Root Causes of Benchmark-to-Production Misalignment

From the primary frontier source:
1. **Synthetic inputs:** Sandbox benchmarks test fixed, clean array shapes that do not match dynamic serving batches.
2. **Single-GPU isolated assumptions:** Sandbox harnesses ignore multi-GPU contention, stream scheduling, and concurrent serving traffic.
3. **Simplified call signatures and compilation-stack conflicts:** Production engines require strict ABI/call signatures and graph-capture compatibility.
4. **Peak GPU memory inflation (`KernelBench-Verified`):** Generated routines can trade away memory headroom to gain isolated speed, hurting batch capacity in production. In `lab03_agentic_kernel_generation_gap`, a `1.8x` sandbox speedup cuts max concurrent batch size from `80` to `25`, dropping production throughput from `80,000` to `45,000` req/s (`0.562x`).

## 3. Verified Frontier Measurements

- On **KernelBench Hard** (scored by operator TFLOPs relative to theoretical hardware peak), frontier models still average roughly **`0.30` (30% of hardware peak)**, confirming a wide gap between isolated synthetic wins and hand-tuned silicon-aware routines.

## 4. Fundamental Limit and Evidence Boundaries

- **Fundamental Limit:** `incentive_or_proxy_gap` — optimizing an isolated sandbox proxy (single-shape latency without memory, graph-capture, or multi-tenant constraints) rewards shortcuts that break under production serving constraints.
- **What the inspected source does not establish:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` is a selected-sections frontier note; it does not provide per-operator breakdowns across all 250 KernelBench tasks or exact `vLLM`/`SGLang` regression percentages for every agentic framework.
