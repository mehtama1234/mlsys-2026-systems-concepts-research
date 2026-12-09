# Deep Survey: GPU Non-Determinism, Floating-Point Non-Associativity & Batch Invariance

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` (SHA-256: `8d5bf46ce0ab11a634f44cf41556475c8325e3747ff463df3aed45a08fdcadcb`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - Catching Misreporting About ML Hardware (Dec 2025): https://nacicankaya.substack.com/p/catching-misreporting-about-ml-hardware
  - Deterministic Decoding in Transformer Models (Feb 2026): https://medium.com/@gwrx2005/deterministic-decoding-in-transformer-models-challenges-and-solutions-3ede45b3d039

---

## 1. Problem Framing: Why Temperature-0 Greedy Decoding Still Drifts

Even at temperature 0 (greedy decoding), LLM serving outputs vary across identical requests. As documented in `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`, this drift is not a random number generator bug—it arises from **IEEE-754 floating-point non-associativity** ($(a + b) + c \neq a + (b + c)$) interacting with **dynamic continuous batching**, which changes reduction/accumulation order and MoE token-capacity routing depending on which other requests happen to be in the same batch.

## 2. Same-Method Bitwise Determinism vs. Batch Invariance

From `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`:

- **Same-method bitwise determinism:** Modern GPU kernels often produce bitwise-identical outputs when the exact batch size and production kernel execution path are held fixed.
- **Batch-neighborhood drift:** Under dynamic continuous batching, a request's batch neighborhood changes from run to run, altering parallel reduction trees and top-$k$ logprobs enough to flip greedy token choices.

## 3. Throughput vs. Batch-Invariance Tradeoff

From `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`:

- Enforcing **batch-invariant kernels** (as pursued by Thinking Machines and vLLM batch-invariant modes on H100+) requires **fixed reduction topologies** and **deterministic MoE token sorting**.
- This trades away peak dynamic packing throughput in exchange for **reproducible auditing**, **RLVR training-inference alignment**, and **governance verification**.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `boundary_constraint` — IEEE-754 finite-precision arithmetic is inherently non-associative, so any system that varies parallel summation order across batch sizes cannot guarantee bitwise invariance without constraining the reduction topology.
- **What the inspected source does not establish:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` is a selected-sections frontier note; it does not report exact tokens/sec throughput penalties across every model size or batch-invariant kernel implementation.
