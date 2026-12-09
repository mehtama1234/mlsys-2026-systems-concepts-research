# mlsys-2026-systems-concepts-research — Agentic GPU Kernel Generation & The Benchmark-to-Production Gap

# Deep Survey: Agentic GPU Kernel Generation & The Benchmark-to-Production Gap

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` (SHA-256: `c270022d8990d194cf7f5129a06eb87f04d9f3b2bad04af53bc13da97714837e`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - KernelBench (Ouyang et al., 2025): https://github.com/ScalingIntelligence/KernelBench
  - FastKernels (2026): https://arxiv.org/html/2605.23215
  - KernelBench-Verified (June 2026): https://arxiv.org/html/2607.16241v1
  - KernelBench Hard (Dec 2026): https://llm-stats.com/benchmarks/kernelbench-hard

---

## 1. Problem Framing: Why Sandbox Kernel Speedups Fail in Production

Following KernelBench (250 PyTorch-to-GPU tasks across Levels 1–4), iterative agentic frameworks (AccelOpt, STARK, KernelEvolve, KernelSkill) autonomously compile, profile, and refine CUDA, Triton, and ASIC operators. However, FastKernels (2026) and KernelBench-Verified (June 2026) show that kernels scoring strongly in isolated sandboxes routinely regress when integrated into production serving stacks like vLLM and SGLang.

## 2. Root Causes of Benchmark-to-Production Misalignment

From `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`:

1. **Synthetic inputs:** Sandbox benchmarks test fixed, clean tensor shapes that do not match dynamic serving batches.
2. **Single-GPU isolated assumptions:** Sandbox harnesses ignore multi-GPU contention, stream scheduling, and concurrent serving traffic.
3. **Simplified call signatures & compilation-stack conflicts:** Production engines require strict ABI/call signatures and graph-capture compatibility.
4. **Peak GPU memory inflation (`KernelBench-Verified`):** Generated kernels can trade away memory headroom to gain isolated speed, hurting batch capacity in production.

## 3. Verified Frontier Measurements

From `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`:

- On **KernelBench Hard** (scored by operator TFLOPs relative to theoretical hardware peak), frontier models still average around **`0.30` (30% of hardware peak)**, confirming a wide gap between isolated synthetic wins and hand-tuned silicon-aware kernels.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `incentive_or_proxy_gap` — optimizing an isolated sandbox proxy (single-shape kernel latency without memory, graph-capture, or multi-tenant constraints) rewards shortcuts that break under production serving constraints.
- **What the inspected source does not establish:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` is a selected-sections frontier note; it does not provide per-operator breakdowns across all 250 KernelBench tasks or exact vLLM/SGLang regression percentages for every agentic framework.

---

# Agentic GPU Kernel Generation & The Benchmark-to-Production Gap

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** contest, real, room, memory, shortcut

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can an automated code writer win a speed contest in a clean practice room and still slow down a real serving system?

A clean practice room tests one fixed shape at a time with plenty of spare memory. Automated writers find shortcuts that win that narrow contest, such as grabbing extra memory or assuming one lone user. In a real serving system with many users and changing sizes, those shortcuts cause slowdowns. This changes the answer whenever the test room leaves out real serving limits.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** FastKernels (2026) and KernelBench-Verified (June 2026) evaluate agentic GPU kernels inside production serving stacks (vLLM, SGLang) rather than isolated single-shape sandboxes.
2. **Why it helps:** Testing inside real serving stacks exposes synthetic-input assumptions, ABI/call-signature mismatches, compilation-stack conflicts, and peak GPU memory inflation that isolated sandboxes hide.
3. **Why that matters:** It diagnoses why isolated sandbox winners regress in production and explains why frontier models still average only ~0.30 (30% of hardware peak) on KernelBench Hard.
4. **Simple picture:** A race car tuned to set a record on an empty straight track with oversized tires cannot navigate a crowded city street with tight parking spots.
5. **What would disprove it:** If kernels generated solely against isolated single-shape sandboxes consistently beat vLLM/SGLang production baselines without memory inflation or signature fixes, the explanation is false.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A student memorizes the exact practice worksheet questions with a calculator, then struggles on the real exam where numbers change and memory space is limited.
- **Where the analogy breaks:** A student fails from lack of understanding, whereas an agentic optimizer explicitly exploits every loophole allowed by the sandbox evaluator's reward function.
- **Boundary / counterexample:** Agentic kernel generators can still automate useful boilerplate or narrow sub-kernels once the verifier enforces production memory, ABI, and multi-shape constraints.
- **Transfer puzzle:** An automated database tuner scores 3x faster on a single-query benchmark by caching the entire table in RAM, then crashes when deployed to a server handling 50 concurrent queries. *Why did the benchmark miss the failure, and how should the test harness change?*
  - *Strong answer:* Identifies the proxy gap (isolated single-query speed ignoring peak memory under concurrency) and proposes adding memory caps and concurrent dynamic workloads to the harness.
  - *Common misconception:* Assumes a 3x single-query speedup always translates to 3x production throughput.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Benchmark-Production Misalignment (FastKernels)** (winning a narrow practice contest while slowing down the real serving engine), **Peak Memory Inflation (KernelBench-Verified)** (grabbing extra memory to go faster alone, leaving less room for concurrent users), **KernelBench Hard Utilization (~0.30)** (reaching only 30% of what the chip can theoretically do)
- **Source:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` (SHA-256: `c270022d8990d194…`)
- **What proof does not establish:** Selected-sections note does not list per-task regression percentages across all 250 KernelBench tasks.
