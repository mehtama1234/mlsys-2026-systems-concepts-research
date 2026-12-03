# Why can a data center show eighty percent busy chips while wasting half its useful work? — Clean Companion Writeup

> **Domain:** `mlsys-2026-systems-concepts-research` · **Fundamental Limit:** `information` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can fleet dashboards report high chip activity while real useful output lags, and how do low-overhead tracing, exact math checks, and fault-tolerant serving close the blind spot?

A busy chip is not the same as useful progress. Chips stay busy spinning on wait loops, redoing lost work after one bad card crashes, or stalling on slow data feeds. Without a lightweight trace that sees both host and chip, teams chase fake busyness while silent rounding drift breaks repeatability. This changes when you measure useful output end to end, keep spare fault paths ready, and verify exact math order.

## 2. 5-Rung Why-Ladder
1. **What changed:** ML Fleet Efficiency replaces hardware utilization with ML Productivity Goodput; ProfInfer (eBPF) and XProf give low-overhead full-stack host+device visibility; RaidServe keeps tensor-parallel serving alive across GPU failures; Hawkeye reproduces GPU Tensor Core arithmetic bit-for-bit on CPUs.
2. **Why it helps:** Direct eBPF and OpenXLA tracing exposes hidden host/compiler/straggler stalls without perturbing serving latency, RaidServe avoids full replica halts and KV recomputation on single-GPU loss, and Hawkeye pins exact rounding and accumulation order.
3. **Why that matters:** Closes the observability blind spot between deceptive hardware busyness and true useful fleet progress, while turning silent GPU non-determinism and TP fragility into measurable, controllable engineering properties.
4. **Simple picture:** A factory counts how many hours conveyor belts stay switched on rather than how many finished cars roll out the door — hiding that one broken paint sprayer forces half the cars to be repainted.
5. **What would disprove it:** If raw GPU duty cycle correlated 1-to-1 with useful tokens per dollar across stragglers, faults, and recompilations, and greedy decoding never drifted across batch sizes, ML Productivity Goodput, ProfInfer, and Hawkeye would reveal no hidden losses.

## 3. Analogy & Where It Breaks
- **Familiar example:** A delivery fleet tracks how many hours trucks have engines idling rather than packages delivered on time, missing traffic jams, broken vans, and misrouted loads.
- **Where it breaks:** Two identical delivery routes always yield the same package count; on GPUs, changing batch neighbors alters floating-point addition order, so even deterministic temperature-zero decoding can silently drift to different words.

## 4. Active-Recall Transfer Check
- **Scenario:** A hospital lab measures blood-analyzer uptime at 96%, yet patient reports are delayed by hours. Investigation shows 30% of runs are repeated after reagent tube jams, and the audit software cannot reproduce past test scores identically.
- **Question:** *Why did the 96% uptime metric mislead management, and what two measurements would expose the real loss?*
- **Strong answer:** Explains that uptime counts wasted reruns as busy time (information gap); recommends tracking end-to-end valid reports per hour (goodput) and lightweight stage-by-stage tracing plus exact calculation reproducibility checks.
- **Common misconception:** Recommends buying more blood analyzers to push uptime from 96% to 99%.
