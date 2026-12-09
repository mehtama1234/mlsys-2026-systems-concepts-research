# mlsys-2026-systems-concepts-research — ThunderKittens, HipKittens & ParallelKittens Overlap Regime

# Deep Survey: ThunderKittens, HipKittens & ParallelKittens Overlap Regime

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` (SHA-256: `fdba001e424b59856d328b0af1587ca22d77183306249dac75118893f9484c99`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - ThunderKittens: https://github.com/HazyResearch/ThunderKittens
  - HipKittens: https://github.com/HazyResearch/HipKittens
  - ParallelKittens (Nov 2025 / MLSys 2026): https://www.alphaxiv.org/abs/2511.13940

---

## 1. Problem Framing: Cross-Vendor Kernels & Compute-Communication Overlap

In large distributed LLM workloads, collective communication can consume over half of total execution time. Meanwhile, kernel authors face steep engineering costs across NVIDIA Blackwell (MXFP8, NVFP4) and AMD CDNA3/CDNA4 architectures.

## 2. Core Design Changes

From `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`:

1. **Tile-Centric Minimalism (ThunderKittens 2.0 & HipKittens):**
   - ThunderKittens 2.0 (Jan 2026) supports Blackwell GPUs with MXFP8 and NVFP4 precision and is used in production by teams including Together AI, Jump Trading, and Cursor.
   - HipKittens targets AMD CDNA3 and CDNA4 (and MI455 Helios by Sept 2026), expressing high-performance AMD attention forward kernels in ~**500 lines of code**, landing as official backends in AMD AITER (March 2026) and AMD Transformer Engine (June 2026).
2. **Regime-Aware Overlap (ParallelKittens):**
   - Evaluates **Intra-SM overlap** (sharing SMs between compute and communication) versus **Inter-SM overlap** (dedicating separate SMs to communication).

## 3. Verified Measurements (8×H100 BF16 GEMM, `N×N×N/8`, `N=32,768`)

From `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`:

- **GEMM + Reduce-Scatter (RS):**
  - No Overlap: **510.1 TFLOP/s**
  - Intra-SM Overlap: **743.7 TFLOP/s** (Intra-SM wins)
  - Inter-SM Overlap: **618.1 TFLOP/s**
- **GEMM + All-Reduce (AR):**
  - No Overlap: **450.9 TFLOP/s**
  - Intra-SM Overlap: **172.3 TFLOP/s** (catastrophic regression)
  - Inter-SM Overlap: **623.9 TFLOP/s** (Inter-SM wins)

Neither Intra-SM nor Inter-SM overlap wins universally; choosing the wrong overlap regime for All-Reduce drops throughput from 450.9 TFLOP/s down to 172.3 TFLOP/s.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `waiting_or_movement` — overlapping communication with compute hides network wait time, but sharing SMs on heavy two-phase collectives (All-Reduce) causes resource contention that stalls compute worse than no overlap at all.
- **What the inspected source does not establish:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` is a selected-sections frontier note; it reports `N=32,768` on 8×H100 and does not exhaustively sweep all message sizes, NVLink vs. RoCE topologies, or Blackwell B200 numbers for ParallelKittens.

---

# ThunderKittens, HipKittens & ParallelKittens Overlap Regime

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** worker, math, delivery, share, clash

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can sharing workers between math and delivery make a job much faster for one delivery pattern and three times slower for another?

When delivery takes over half the total time, overlapping delivery with math hides waiting. Sharing the same workers works well for simple one-way drops, but heavy two-way exchanges cause workers to clash and stall. Dedicating separate workers to heavy deliveries prevents that clash. This changes the answer whenever the communication pattern shifts from one-way to two-way.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** ParallelKittens systematically compares Intra-SM overlap (sharing SMs between compute and communication) against Inter-SM overlap (dedicating separate SMs to communication) across collective primitives, while ThunderKittens 2.0 and HipKittens provide tile-centric kernels across NVIDIA and AMD GPUs.
2. **Why it helps:** Matching the overlap regime to the collective's resource pressure avoids SM register/occupancy contention on heavy two-phase All-Reduce while maximizing SM utilization on lighter Reduce-Scatter.
3. **Why that matters:** On 8xH100 (N=32,768), Intra-SM wins GEMM+Reduce-Scatter (743.7 vs 618.1 TFLOP/s), whereas Intra-SM catastrophically regresses on GEMM+All-Reduce (172.3 vs 623.9 TFLOP/s for Inter-SM).
4. **Simple picture:** Having line cooks also hand out single takeout bags works smoothly, but if cooks also have to run a full two-way inventory swap with every other kitchen, they stop cooking and burn the pans.
5. **What would disprove it:** If Intra-SM overlap outperforms Inter-SM overlap on 8xH100 BF16 GEMM + All-Reduce at N=32,768, the explanation is false.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A warehouse crew either helps load one outgoing truck between packing boxes, or tries to run a full cross-dock exchange with eight trucks while still packing.
- **Where the analogy breaks:** Human crews lose time walking between stations, whereas GPU SMs clash over hardware registers, shared memory, and warp scheduling slots.
- **Boundary / counterexample:** Measured 8xH100 results are at N=32,768; optimal SM partitioning ratios depend on message size, collective algorithm, and interconnect topology.
- **Transfer puzzle:** A multi-node simulation overlaps matrix math with network exchanges. Sharing cores speeds up a one-way scatter step by 40%, so the team applies the exact same sharing rule to a heavier two-way global sync and throughput drops by half. *Why did the same sharing rule help one step and hurt the other, and what schedule fixes the global sync?*
  - *Strong answer:* Explains that the heavier two-way sync creates resource contention on shared cores and proposes dedicating separate cores (Inter-SM style) to isolate communication from compute.
  - *Common misconception:* Assumes any overlap strategy always beats sequential execution.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Intra-SM Overlap** (sharing the same workers for math and delivery), **Inter-SM Overlap** (dedicating separate workers for delivery so math never clashes), **Tile-Centric Kernel DSL (ThunderKittens / HipKittens)** (writing compact block-level programs across NVIDIA and AMD chips)
- **Source:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` (SHA-256: `fdba001e424b5985…`)
- **What proof does not establish:** Selected-sections note does not sweep all message sizes, RoCE vs NVLink topologies, or Blackwell B200 numbers for ParallelKittens.
