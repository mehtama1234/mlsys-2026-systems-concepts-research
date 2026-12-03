# Why do tiny number formats and on-chip memory sometimes beat huge GPU memory?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** shelf, desk, shrink, scale, trip

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can streaming weights through fast on-chip memory and carefully scaled small numbers beat loading big numbers from off-chip GPU memory?

Generating one word at a time forces a chip to read huge weight tables for very little math. Every trip to a distant off-chip shelf leaves math units waiting, so keeping active weights on the fast desk cuts delay. When you shrink numbers to fewer bits, picking a smart shared scale avoids rounding damage without wasting trips converting back and forth. This breaks down if the model is too large for the desk or if shrinking hurts delicate task accuracy.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** SHIP and Dataflow keep weights streaming through on-chip SRAM without CPU launch barriers, ScaleSearch searches optimal block scales instead of max-magnitude defaults, and FP8-Flow-MoE removes BF16 Q/DQ casts without triggering double-rounding drift.
2. **Why it helps:** Keeping weights in on-chip SRAM bypasses the off-chip HBM bandwidth wall where GPUs extract as little as 21% bandwidth during decode, while searched block scales and casting-free FP8 cut bytes moved per token without outlier distortion.
3. **Why that matters:** Directly removes off-chip memory-bandwidth starvation and redundant format-conversion traffic that set per-token decode latency and energy.
4. **Simple picture:** Reading a recipe book open on your kitchen counter is vastly faster than walking to a basement archive for every single ingredient line.
5. **What would disprove it:** If decode batches were large enough to become purely compute-bound and off-chip HBM bandwidth were never saturated, SRAM-only pipelines and casting-free FP8 would not reduce per-token latency.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A tailor keeps pins and scissors on a wrist cushion rather than walking across the shop for each stitch, and packs patterns onto compact index cards instead of giant posters.
- **Where the analogy breaks:** Index cards never lose meaning from a single huge number on the page; in block floating point, one extreme outlier can blow up a block's shared exponent and crush small weights to zero unless scales are searched.
- **Boundary / counterexample:** SRAM-only systems hit strict chip-count and dollar-per-gigabyte walls for massive models or huge KV caches, and 4-bit microscaled formats can degrade accuracy on sensitive domain fine-tunes.
- **Transfer puzzle:** A busy coffee shop stores syrups in a locked back room and sends baristas back there for every single latte. They try writing orders in shorthand, but they translate every ticket back into full paragraphs twice. *Which two habits are throttling drink speed, and what limits putting every syrup bottle directly on the espresso bar?*
  - *Strong answer:* Identifies repeated back-room trips (memory wall) and double translation (Q/DQ casting) as the bottlenecks, and notes counter space limits (SRAM capacity wall) cap how many syrups fit on the bar.
  - *Common misconception:* Claims hiring faster espresso pullers will fix the delay without moving syrups closer.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **SRAM-Based Huge Inference Pipelines (SHIP / Groq)** (keeping the whole model on fast on-chip desks across linked chips), **Spatial Dataflow Architecture** (streaming weights straight through math stations without CPU launch pauses), **Block Floating Point Scale Search (ScaleSearch)** (choosing each small number group's shared scale to minimize rounding damage), **Casting-Free FP8 (FP8-Flow-MoE)** (avoiding wasted format-conversion trips between 8-bit and 16-bit numbers)
- **Source:** `research/deep-surveys/sram-dataflow-and-block-numerics.md` (SHA-256: `03177f0d8c983b98…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/sram-dataflow-and-block-numerics.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
