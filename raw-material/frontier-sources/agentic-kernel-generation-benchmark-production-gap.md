# Agentic GPU Kernel Optimization & The Benchmark-to-Production Gap (2025–2026)

- **Primary URLs:**
  - https://github.com/ScalingIntelligence/KernelBench (Ouyang et al., 2025)
  - https://arxiv.org/html/2605.23215 (FastKernels: Benchmarking GPU Kernel Generation in Production, 2026)
  - https://arxiv.org/html/2607.16241v1 (KernelBench-Verified, June 2026)
  - https://llm-stats.com/benchmarks/kernelbench-hard (KernelBench Hard, Dec 2026)
- **Lens:** Academia + Industry Production Reality (Plane 1)

## Verified Facts & Numbers
1. **Explosion of Agentic Kernel Optimizers:** Following KernelBench (250 PyTorch-to-GPU tasks across Levels 1–4), iterative agentic frameworks (AccelOpt, STARK, KernelEvolve, KernelSkill) autonomously compile, profile, and refine CUDA/Triton/ASIC operators.
2. **Benchmark-Production Misalignment (FastKernels, 2026):** Kernels that score strongly in isolated sandboxes routinely regress when integrated into production serving stacks like vLLM and SGLang. Root causes: synthetic inputs, single-GPU isolated assumptions, simplified call signatures, compilation-stack conflicts, and peak GPU memory inflation (`KernelBench-Verified`).
3. **Hard-Frontier Reality:** On `KernelBench Hard` (scored by operator TFLOPs relative to theoretical hardware peak), frontier models still average around `0.30` (30% of peak), confirming a wide gap between isolated synthetic wins and hand-tuned silicon-aware kernels.
