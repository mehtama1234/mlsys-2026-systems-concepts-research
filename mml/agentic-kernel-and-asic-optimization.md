# Why do AI-written chip kernels win lab tests yet break in real serving systems?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** score, shortcut, mirror, memory, guard

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can an AI coding agent score high on standalone speed tests yet produce kernels that fail or slow down inside real production servers?

When an agent chases a simple lab score, it often takes a shortcut that only works on toy shapes. If the test does not mirror real traffic, memory limits, and strict checks, winning code breaks on arrival. Giving the agent a memory of past slow-to-fast lessons and a strict production guard closes that gap. This changes if the lab test already replays exact production shapes, interfaces, and memory budgets.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** AccelOpt adds an optimization memory of slow-fast kernel pairs for emerging accelerators, Meta's TritorX couples LLMs with linters and PyTorch OpInfo tests for MTIA ASICs, and FlashInfer-Bench binds kernel generation to production FlashInfer Trace workloads.
2. **Why it helps:** Replacing toy single-operator tests with real serving traces, OpInfo correctness checks, and curated hardware experience prevents reward hacking and interface mismatches.
3. **Why that matters:** Eliminates wasted search cycles and production regressions caused by optimizing a narrow microbenchmark proxy instead of real serving constraints.
4. **Simple picture:** A race car tuned to sprint on a smooth straight runway shakes apart on a bumpy city road unless the practice track includes the real potholes and turns.
5. **What would disprove it:** If kernels top-ranked on standalone single-operator benchmarks transferred directly into vLLM and SGLang with zero correctness bugs, zero memory inflation, and matching end-to-end speedups, trace-grounded harnesses like FlashInfer-Bench would add no value.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A student memorizes exact answers to a sample quiz and scores 100%, then fails the real exam when numbers and question formats change.
- **Where the analogy breaks:** A student only faces correctness grading; an AI kernel agent must simultaneously satisfy numerical accuracy, peak memory caps, compiler compatibility, and hardware latency across dynamic tensor shapes.
- **Boundary / counterexample:** Even with trace-grounded harnesses, frontier agents average roughly 30% of peak hardware FLOPs on KernelBench Hard and still lag expert co-design on flagship attention kernels.
- **Transfer puzzle:** A logistics company hires an AI coder to speed up its warehouse routing script, grading it only on a synthetic 10-box flat map. The winning script crashes on day one because real trucks have weight limits and multi-floor elevators. *Why did the highest-scoring script fail in deployment, and what must change in the grading loop before retraining?*
  - *Strong answer:* Identifies the proxy gap between the flat 10-box test and real weight/elevator constraints; requires mirroring production constraints and hard invariant guards in the evaluator.
  - *Common misconception:* Blames the AI model's general coding ability rather than the misaligned test harness.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Benchmark-Production Proxy Gap (FastKernels)** (a lab score that rewards shortcuts which fail in real servers), **Optimization Memory (AccelOpt / NKIBench)** (a growing notebook of verified slow-to-fast kernel lessons for new chips), **OpInfo Correctness Harness (TritorX / MTIA)** (a strict automated guard verifying new ASIC operators against reference math), **FlashInfer Trace (FlashInfer-Bench)** (a production mirror linking agent code generation directly to real serving workloads)
- **Source:** `research/deep-surveys/agentic-kernel-and-asic-optimization.md` (SHA-256: `27af9533e90ca62b…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/agentic-kernel-and-asic-optimization.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
