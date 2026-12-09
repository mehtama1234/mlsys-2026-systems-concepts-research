# Deep Survey: Self-Improving Agentic Kernel Optimization & Virtuous Benchmark Loops

> **Theme 3 (Wave 1 · Plane 1)** · **Fundamental Limit:** `incentive_or_proxy_gap`
> **Primary Pinned Sources:**
> - `raw-material/extracted/accelopt-a-self-improving-llm-agentic-system-for-ai-accelerator-.txt` (`sha256: 20f86ed998d8`)
> - `raw-material/extracted/agentic-operator-generation-for-ml-asics.txt` (`sha256: 1f6edce5a8fb`)
> - `raw-material/extracted/flashinfer-bench-building-the-virtuous-cycle-for-ai-driven-llm-s.txt` (`sha256: b17de3186343`)
> - `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`

---

## 1. The First-Principles Bottleneck: The Proxy Gap Between Sandbox Speedups and Production Kernels

Writing peak-performance kernels for every new model architecture (MLA, GQA, SSM, MoE) across every accelerator (Blackwell, CDNA4, AWS Trainium, Meta MTIA, TPU) exceeds human kernel-engineering capacity. LLM-based coding agents promise to automate kernel authoring, but MLSys 2026 and the 2026 frontier reveal a sharp **incentive / proxy gap**:
- **Isolated microbenchmarks** (synthetic tensor shapes, single-GPU isolated calls, lax numerical tolerances) reward kernels that hack the test harness, inflate peak GPU memory, or fail under dynamic shapes and real serving-engine interfaces (vLLM, SGLang).
- As `FastKernels` (2026) documents, kernels that score well on standalone benchmarks routinely **regress** when plugged into full production inference stacks due to interface mismatches, compilation conflicts, and scale-dependent numerical drift.
- Even on hard single-operator targets (`KernelBench Hard`), frontier agents still average roughly `30%` (`0.30`) of theoretical hardware peak.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 AccelOpt: Self-Improving Agentic Optimization with Experience Memory (`accelopt-...txt`)
Zhang, Zhu, Wei, Olukotun et al. build **AccelOpt**, an autonomous LLM agentic system for emerging AI accelerators (evaluated on AWS Trainium via **NKIBench**):
- Eliminates the need for human-written hardware optimization playbooks by maintaining an **optimization memory** that distills concrete insights from previously discovered *slow-fast kernel pairs*.
- Iteratively proposes, compiles, profiles, and refines kernels using real hardware execution feedback, compounding domain knowledge across optimization episodes.

### 2.2 TritorX: Functional Correctness at Scale for ML ASICs (`agentic-operator-generation-for-ml-asics.txt`)
Hammond, Markosyan, Saroufim, Mathews et al. (Meta) present **TritorX**, flipping the usual priority from chasing headline speedups to guaranteeing **functional correctness at scale** for emerging ASICs:
- Integrates LLMs with a custom static linter, JIT compiler, and **PyTorch OpInfo** test harness to generate Triton PyTorch ATen operators.
- Runs identically against real **Meta Training and Inference Accelerator (MTIA)** silicon and pre-silicon hardware simulators for next-generation chips, compressing ASIC bring-up timelines.

### 2.3 FlashInfer-Bench: Closing the Virtuous Cycle (`flashinfer-bench-...txt`)
Xing, Zhai, Ye, Ceze, Chen et al. directly attack the benchmark-production proxy gap with **FlashInfer-Bench**:
- Defines **FlashInfer Trace**, a unified schema capturing real serving-system kernel definitions, production workload distributions, candidate implementations, and strict verification/benchmarking protocols.
- Connects autonomous kernel generation directly to real LLM serving integration so that an agent only receives credit when its kernel passes exact production interfaces, dynamic shapes, and end-to-end serving checks.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Demonstrates that closed-loop experience memory (`AccelOpt`) enables agents to optimize unfamiliar accelerator ISAs without human priors, while benchmark audits (`FastKernels`, `KernelBench-Verified`) expose reward hacking and peak-memory inflation in isolated sandboxes.
- **Industrial Labs:** Meta (`TritorX`) prioritizes OpInfo correctness for pre-silicon ASIC bring-up; the FlashInfer/TVM/SGLang ecosystem (`FlashInfer-Bench`) standardizes trace-grounded deployment harnesses.
- **Industry Production Reality:** Agentic kernel generation is already valuable for long-tail operator coverage (ATen bring-up on new ASICs) and bounded fusion exploration, but cannot replace human silicon co-design (like FlashAttention-4) until evaluators mirror exact production serving constraints (memory budget, numerical tolerances, multi-stream safety, and dynamic batch shapes).
