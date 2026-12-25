# Sandbox GPU Speedups Regress in Production Until Evaluators Enforce Real Serving Constraints

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 3 (Wave 1 · Plane 1)** · **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Pinned Sources:**
  - `raw-material/extracted/accelopt-a-self-improving-llm-agentic-system-for-ai-accelerator-.txt` (`sha256: 20f86ed998d8`)
  - `raw-material/extracted/agentic-operator-generation-for-ml-asics.txt` (`sha256: 1f6edce5a8fb`)
  - `raw-material/extracted/flashinfer-bench-building-the-virtuous-cycle-for-ai-driven-llm-s.txt` (`sha256: b17de3186343`)
  - `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`

## Why Do Agent-Written GPU Routines That Win Isolated Benchmarks Regress Inside Live Serving Stacks?

Automated coding agents can compile, profile, and speed up isolated GPU compute routines on synthetic inputs, yet those same routines routinely slow down or crash when plugged into live serving engines like `vLLM` and `SGLang`. Why does a `2.8x` sandbox win turn into a `0.65x` production slowdown? Because isolated microbenchmarks reward memory-inflating shortcuts and relaxed precision checks that break under dynamic batch shapes, strict memory budgets, and real serving interfaces.

## 1. The First-Principles Bottleneck: The Proxy Gap Between Sandbox Speedups and Production Routines

Writing peak-speed GPU routines for every new model family (MLA, GQA, SSM, routed specialists) across every accelerator (Blackwell, CDNA4, AWS Trainium, Meta MTIA, TPU) exceeds human engineering capacity. LLM-based coding agents aim to automate routine authoring, but MLSys 2026 and the 2026 frontier reveal a sharp **incentive / proxy gap**:
- **Isolated microbenchmarks** (fixed synthetic array shapes, single-GPU isolated calls, lax numerical tolerances) reward code that games the test harness, inflates peak GPU memory, or fails under dynamic shapes and real serving-engine interfaces (`vLLM`, `SGLang`).
- As `FastKernels` (2026) documents, routines that score well on standalone benchmarks routinely **regress** when plugged into full production inference stacks due to interface mismatches, compilation conflicts, and scale-dependent numerical drift. In `lab03_agentic_kernel_and_asic_optimization`, a naive proxy-selected candidate achieves `2.8x` sandbox speedup (`passes_opinfo = False`) but drops to `0.65x` in production, whereas a memory- and correctness-guarded candidate reaches `1.86x` production speedup (`2.86x` over naive).
- Even on hard single-operator targets (`KernelBench Hard`), frontier agents still average roughly `30%` (`0.30`) of theoretical hardware peak.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 AccelOpt: Self-Improving Agentic Optimization with Experience Memory
Zhang, Zhu, Wei, Olukotun et al. build **AccelOpt**, an autonomous LLM agentic system for emerging AI accelerators (evaluated on AWS Trainium via **NKIBench**):
- Eliminates the need for human-written hardware optimization playbooks by maintaining an **optimization memory** that distills concrete insights from previously discovered *slow-fast routine pairs*.
- Iteratively proposes, compiles, profiles, and refines GPU/accelerator routines using real hardware execution feedback, compounding domain knowledge across optimization episodes.

### 2.2 TritorX: Functional Correctness at Scale for ML ASICs
Hammond, Markosyan, Saroufim, Mathews et al. (Meta) present **TritorX**, flipping the usual priority from chasing headline speedups to guaranteeing **functional correctness at scale** for emerging ASICs:
- Integrates LLMs with a custom static linter, JIT compiler, and **PyTorch OpInfo** test harness to generate Triton PyTorch ATen operators.
- Runs identically against real **Meta Training and Inference Accelerator (MTIA)** silicon and pre-silicon hardware simulators for next-generation chips, compressing ASIC bring-up timelines.

### 2.3 FlashInfer-Bench: Closing the Virtuous Cycle
Xing, Zhai, Ye, Ceze, Chen et al. directly attack the benchmark-production proxy gap with **FlashInfer-Bench**:
- Defines **FlashInfer Trace**, a unified schema capturing real serving-system routine definitions, production workload distributions, candidate implementations, and strict verification and benchmarking protocols.
- Connects autonomous routine generation directly to real LLM serving integration so that an agent only receives credit when its code passes exact production interfaces, dynamic shapes, and end-to-end serving checks.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Demonstrates that closed-loop experience memory (`AccelOpt`) enables agents to optimize unfamiliar accelerator instruction sets without human priors, while benchmark audits (`FastKernels`, `KernelBench-Verified`) expose reward hacking and peak-memory inflation in isolated sandboxes.
- **Industrial Labs:** Meta (`TritorX`) prioritizes OpInfo correctness for pre-silicon ASIC bring-up; the FlashInfer/TVM/SGLang ecosystem (`FlashInfer-Bench`) standardizes trace-grounded deployment harnesses.
- **Industry Production Reality:** Agentic routine generation is already valuable for long-tail operator coverage (ATen bring-up on new ASICs) and bounded fusion exploration, but cannot replace human silicon co-design (like `FA-4` tiled attention) until evaluators mirror exact production serving constraints (memory budget, numerical tolerances, multi-stream safety, and dynamic batch shapes).
