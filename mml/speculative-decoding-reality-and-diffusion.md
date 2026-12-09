# Why does guessing several words ahead speed up one user yet slow down a crowd?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** guess, check, crowd, spare, waste

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does drafting multiple future words at once speed up single-user generation yet fail or slow down when a server serves a large crowd?

Drafting several words ahead lets a big model check them all in one pass using spare math capacity. For one user, checking five guesses takes nearly the same time as one word because reading memory sets the pace. In a large crowd, the server has no spare math capacity left, so wrong guesses waste real work and slow everyone down. This changes if the drafter predicts in parallel and matches the big model closely while batch size stays low.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** Speculative Decoding: Performance or Illusion? bounds production vLLM speedups across real batch sizes; SpecDiff-2 and TiDAR replace sequential drafting with aligned parallel diffusion drafting; Sparse Self-Speculation drafts reasoning chains using sparse KV reads.
2. **Why it helps:** Parallel diffusion drafting removes the serial dependency inside drafting, sparse self-speculation cuts KV-cache reads during long reasoning chains, and batch-aware bounds prevent enabling speculation past the compute-bound crossover.
3. **Why that matters:** Breaks the sequential one-token-at-a-time feedback delay in memory-bound regimes while preventing negative speedups when high production concurrency saturates compute.
4. **Simple picture:** An editor who sits idle waiting for a writer to hand over one page at a time speeds up when an assistant drafts five pages ahead — until fifty writers arrive and the editor is already buried in pages.
5. **What would disprove it:** If target-model verification cost stayed completely flat as batch size grew from 1 to 128, speculative decoding would maintain the same speedup factor in crowded production servers as at batch size 1.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A cashier with an empty lane lets a helper pre-scan five items at once to finish a customer faster, but during rush hour pre-scanning wrong items just clogs the single register.
- **Where the analogy breaks:** A grocery helper's mistakes are obvious by eye; in LLM serving, every drafted token must pass an exact probability check against the target model so the output distribution stays mathematically identical.
- **Boundary / counterexample:** When continuous batching saturates GPU compute (large batches) or acceptance rates drop on high-entropy tasks, speculative decoding lowers total throughput and raises tail latency.
- **Transfer puzzle:** A quality-control lab has one X-ray machine that takes 10 minutes to warm up whether it scans 1 part or 8 parts. When 1 part arrives, testing 4 speculative prototypes together is free. During peak factory production, 60 real parts wait in line. *Should the lab keep running speculative prototypes during peak production, and what physical change flips the answer?*
  - *Strong answer:* Says no: during peak production the X-ray machine is capacity-saturated (compute-bound), so speculative prototypes displace real parts; speculation only pays off when spare batch capacity exists.
  - *Common misconception:* Assumes testing prototypes together is always free regardless of queue depth.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Speculative Decoding Batch Crossover (Performance or Illusion?)** (the crowd size where spare math disappears and checking guesses slows the server), **Diffusion Drafter Alignment (SpecDiff-2 / TiDAR)** (proposing multiple candidate words in parallel while matching the main model closely), **Sparse Self-Speculative Decoding** (drafting with a light subset of memory notes and checking against the full notes), **Multi-Token Prediction (MTP)** (built-in extra prediction heads that guess several future tokens inside the main model)
- **Source:** `research/deep-surveys/speculative-decoding-reality-and-diffusion.md` (SHA-256: `e53a47ad1654665d…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/speculative-decoding-reality-and-diffusion.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
