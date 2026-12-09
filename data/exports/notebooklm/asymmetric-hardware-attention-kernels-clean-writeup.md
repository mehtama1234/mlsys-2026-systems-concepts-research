# Why does doubling the fastest math engines on a chip sometimes leave real workloads waiting? — Clean Companion Writeup

> **Domain:** `mlsys-2026-systems-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does doubling a chip's main multiply engines leave an attention step waiting unless slower helper steps and chip-to-chip links are reshaped too?

A fast assembly line only moves as fast as its slowest station. When main multiply units double in speed, slower helper units and cable links become the new bottleneck. Workers on the main line sit in a wait unless you shift helper work onto idle lanes and overlap travel with math. This changes if the workload is small enough that the helper station and cable links never fall behind.

## 2. 5-Rung Why-Ladder
1. **What changed:** FlashAttention-4 offloads part of softmax exp2 from Blackwell MUFU units onto idle FMA units via Cody-Waite range reduction and Horner polynomials with TMEM pipelining, while HipKittens and ParallelKittens expose explicit tile and intra- vs inter-SM overlap primitives.
2. **Why it helps:** Splitting exponential math onto unused FMA lanes removes the MUFU stall between matrix multiplies, and choosing intra-SM vs inter-SM overlap per collective avoids both idle SMs and shared-SM contention.
3. **Why that matters:** Eliminates idle Tensor Core wait cycles caused by asymmetric scaling between matrix-multiply throughput, non-matmul functional units, and inter-GPU links, reaching 1,605 TFLOPs/s on B200 (71% utilization).
4. **Simple picture:** Two cashiers ring up groceries twice as fast as before, but one slow receipt printer blocks the line until a spare counter starts printing receipts in parallel.
5. **What would disprove it:** If an accelerator scaled MUFU exponential throughput, shared-memory bandwidth, and NVLink bandwidth linearly with Tensor Core FLOPs, software FMA exp2 emulation and inter-SM overlap partitioning would yield zero wall-clock speedup.

## 3. Analogy & Where It Breaks
- **Familiar example:** A bakery installs a double-speed oven, yet total loaves per hour barely budge because a single worker still slices and bags every loaf by hand.
- **Where it breaks:** In a bakery, slicing is exact and independent of rounding error; on a GPU, software-emulating exp2 on FMA units introduces tiny polynomial approximation errors and uses registers that can reduce thread occupancy.

## 4. Active-Recall Transfer Check
- **Scenario:** A warehouse upgrades its picking robots to work 3x faster, while the single barcode scanner at the packing belt stays the same speed. Management plans to buy even faster robots next quarter.
- **Question:** *Will faster robots raise hourly shipped boxes, and what single change would actually lift throughput?*
- **Strong answer:** Predicts hourly boxes will stay flat because the barcode scanner is the bottleneck; recommends offloading scanning to idle packing stations or overlapping scanning with picking.
- **Common misconception:** Assumes buying faster robots always raises total output proportionally.
