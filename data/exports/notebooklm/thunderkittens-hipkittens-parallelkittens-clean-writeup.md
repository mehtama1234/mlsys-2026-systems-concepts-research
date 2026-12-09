# ThunderKittens, HipKittens & ParallelKittens Overlap Regime — Clean Companion Writeup

> **Domain:** `mlsys-2026-systems-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can sharing workers between math and delivery make a job much faster for one delivery pattern and three times slower for another?

When delivery takes over half the total time, overlapping delivery with math hides waiting. Sharing the same workers works well for simple one-way drops, but heavy two-way exchanges cause workers to clash and stall. Dedicating separate workers to heavy deliveries prevents that clash. This changes the answer whenever the communication pattern shifts from one-way to two-way.

## 2. 5-Rung Why-Ladder
1. **What changed:** ParallelKittens systematically compares Intra-SM overlap (sharing SMs between compute and communication) against Inter-SM overlap (dedicating separate SMs to communication) across collective primitives, while ThunderKittens 2.0 and HipKittens provide tile-centric kernels across NVIDIA and AMD GPUs.
2. **Why it helps:** Matching the overlap regime to the collective's resource pressure avoids SM register/occupancy contention on heavy two-phase All-Reduce while maximizing SM utilization on lighter Reduce-Scatter.
3. **Why that matters:** On 8xH100 (N=32,768), Intra-SM wins GEMM+Reduce-Scatter (743.7 vs 618.1 TFLOP/s), whereas Intra-SM catastrophically regresses on GEMM+All-Reduce (172.3 vs 623.9 TFLOP/s for Inter-SM).
4. **Simple picture:** Having line cooks also hand out single takeout bags works smoothly, but if cooks also have to run a full two-way inventory swap with every other kitchen, they stop cooking and burn the pans.
5. **What would disprove it:** If Intra-SM overlap outperforms Inter-SM overlap on 8xH100 BF16 GEMM + All-Reduce at N=32,768, the explanation is false.

## 3. Analogy & Where It Breaks
- **Familiar example:** A warehouse crew either helps load one outgoing truck between packing boxes, or tries to run a full cross-dock exchange with eight trucks while still packing.
- **Where it breaks:** Human crews lose time walking between stations, whereas GPU SMs clash over hardware registers, shared memory, and warp scheduling slots.

## 4. Active-Recall Transfer Check
- **Scenario:** A multi-node simulation overlaps matrix math with network exchanges. Sharing cores speeds up a one-way scatter step by 40%, so the team applies the exact same sharing rule to a heavier two-way global sync and throughput drops by half.
- **Question:** *Why did the same sharing rule help one step and hurt the other, and what schedule fixes the global sync?*
- **Strong answer:** Explains that the heavier two-way sync creates resource contention on shared cores and proposes dedicating separate cores (Inter-SM style) to isolate communication from compute.
- **Common misconception:** Assumes any overlap strategy always beats sequential execution.
