# GPU Non-Determinism, Floating-Point Non-Associativity & Batch Invariance

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** order, round, group, same, flip

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can asking the exact same deterministic AI model the exact same question twice produce two different answers?

Computers round decimal numbers after every addition, so changing the order you add numbers slightly changes the final sum. When a busy server groups your request with different neighbors, it changes the adding order. That tiny rounding shift can flip which top word wins. This changes the answer whenever servers pack changing groups together, not when group size and order stay fixed.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Batch-invariant inference modes (Thinking Machines, vLLM batch-invariant modes on H100+) enforce fixed parallel reduction topologies and deterministic MoE token sorting instead of batch-dependent dynamic accumulation.
2. **Why it helps:** Fixing the summation tree order ensures IEEE-754 rounding errors occur in the exact same sequence regardless of which other requests share the continuous batch.
3. **Why that matters:** It eliminates batch-neighborhood drift at temperature 0, trading peak dynamic packing throughput for reproducible auditing, RLVR training-inference alignment, and governance verification.
4. **Simple picture:** If a cashier rounds every subtotal to the nearest penny, ringing up your groceries in two different orders can leave the final bill off by a cent.
5. **What would disprove it:** If dynamic continuous batching with varying batch sizes produces bitwise-identical logits to single-request execution on standard non-invariant kernels, the explanation is false.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Two accountants sum the same expense list, but one adds top-to-bottom while the other pairs items differently, and rounding at each step changes the final cent.
- **Where the analogy breaks:** Human rounding differences are tiny and harmless, whereas in a softmax over tens of thousands of tokens, a one-bit shift in logits can flip the winning next word and cascade through the entire reply.
- **Boundary / counterexample:** Enforcing batch-invariant reduction topologies reduces peak dynamic packing throughput compared to unconstrained continuous batching.
- **Transfer puzzle:** A financial risk engine runs on a GPU cluster with greedy selection. Overnight batch jobs match yesterday's results, but live daytime requests occasionally flip decisions depending on how many other users are online. *Why do daytime answers differ from overnight runs, and what architectural fix makes daytime runs match?*
  - *Strong answer:* Identifies floating-point non-associativity under varying daytime batch sizes and proposes locking reduction order (batch-invariant kernels) at the cost of some peak throughput.
  - *Common misconception:* Assumes temperature 0 or fixed random seeds guarantee identical GPU outputs across different batch sizes.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **IEEE-754 Non-Associativity** (changing the adding order slightly changes the rounded sum), **Batch-Neighborhood Drift** (outputs shifting because different concurrent requests changed the group), **Batch-Invariant Kernel** (locking the adding order so answers stay identical across group sizes)
- **Source:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` (SHA-256: `8d5bf46ce0ab11a6…`)
- **What proof does not establish:** Selected-sections note does not report exact tokens/sec throughput penalties across every model size.
