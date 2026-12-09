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
