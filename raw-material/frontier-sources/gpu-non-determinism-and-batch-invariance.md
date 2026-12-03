# GPU Non-Determinism, Floating-Point Non-Associativity & Batch-Invariant Inference (2025–2026)

- **Primary URLs:**
  - https://nacicankaya.substack.com/p/catching-misreporting-about-ml-hardware (Dec 2025)
  - https://medium.com/@gwrx2005/deterministic-decoding-in-transformer-models-challenges-and-solutions-3ede45b3d039 (Feb 2026)
- **Lens:** Academia + Production Reliability & Governance (Plane 4)

## Verified Facts & Numbers
1. **Root Cause of Inference Drift:** Even at temperature 0 (greedy decoding), LLM serving outputs vary across requests due to IEEE-754 floating-point non-associativity combined with dynamic batching changing reduction/accumulation order and MoE token-capacity routing.
2. **Same-Method Bitwise Determinism vs Batch Invariance:** Modern kernels often match bitwise when the exact batch size and production kernel path are held fixed, but dynamic continuous batching changes the batch neighborhood, altering accumulation trees and top-k logprobs.
3. **Throughput vs Batch-Invariance Tradeoff:** Enforcing batch-invariant kernels (as pursued by Thinking Machines and vLLM batch-invariant modes on H100+) requires fixed reduction topologies and deterministic MoE token sorting, trading away peak dynamic packing throughput for reproducible auditing, RLVR training-inference alignment, and governance verification.
