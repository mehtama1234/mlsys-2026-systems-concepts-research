# Dynamic Batching Flips Greedy Outputs Because Floating-Point Addition Is Non-Associative

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Course:** MLSys 2026 · Frontier AI Systems
- **Primary Local Source:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` (`SHA-256: 8d5bf46ce0ab11a634f44cf41556475c8325e3747ff463df3aed45a08fdcadcb`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - Catching Misreporting About ML Hardware (Dec 2025): https://nacicankaya.substack.com/p/catching-misreporting-about-ml-hardware
  - Deterministic Decoding in Sequence Models (Feb 2026): https://medium.com/@gwrx2005/deterministic-decoding-in-attention model-models-challenges-and-solutions-3ede45b3d039

## Why Do Temperature-Zero Greedy Outputs Still Drift Across Identical Requests?

Setting temperature to zero removes random sampling, yet identical prompts sent to a live serving cluster still return different words on `42.5%` of near-tie trials (`85/200` flips in `lab04_gpu_non_determinism_batch_invariance`). Why does greedy decoding drift without any random number generator bug? Because IEEE-754 floating-point addition is non-associative—$(a + b) + c \neq a + (b + c)$—and dynamic continuous batching changes which neighbors share a batch, altering parallel reduction order just enough to flip top-choice probabilities.

## 1. Problem Framing: Why Temperature-0 Greedy Decoding Still Drifts

Even at temperature 0 (greedy decoding), LLM serving outputs vary across identical requests. This drift arises from **IEEE-754 floating-point non-associativity** interacting with **dynamic continuous batching**, which changes reduction/accumulation order and routed-specialist capacity routing depending on which other requests happen to be in the same batch.

## 2. Same-Method Bitwise Determinism vs. Batch Invariance

- **Same-method bitwise determinism:** Modern GPU routines often produce bitwise-identical outputs when the exact batch size and production execution path are held fixed.
- **Batch-neighborhood drift:** Under dynamic continuous batching, a request's batch neighborhood changes from run to run, altering parallel reduction trees (`7.276e-11` float64 sum diff in `lab04`) and top-$k$ logprobs enough to flip greedy word choices.

## 3. Throughput vs. Batch-Invariance Tradeoff

- Enforcing **batch-invariant GPU routines** (as pursued by Thinking Machines and `vLLM` batch-invariant modes on H100+) requires **fixed reduction topologies** and **deterministic routed-specialist sorting**.
- This trades away peak dynamic packing throughput in exchange for **reproducible auditing**, **verified-reward RL training-inference alignment**, and **governance verification**.

## 4. Fundamental Limit and Evidence Boundaries

- **Fundamental Limit:** `boundary_constraint` — IEEE-754 finite-precision arithmetic is inherently non-associative, so any system that varies parallel summation order across batch sizes cannot guarantee bitwise invariance without constraining the reduction topology.
- **What the inspected source does not establish:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` is a selected-sections frontier note; it does not report exact throughput penalties across every model size or batch-invariant implementation.
