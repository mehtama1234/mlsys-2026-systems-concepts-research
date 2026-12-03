# mlsys-2026-systems-concepts-research — Why do tiny number formats and on-chip memory sometimes beat huge GPU memory?

# Deep Survey: SRAM Dataflow Inference Pipelines & Casting-Free Block-Scaled Numerics

> **Theme 4 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/ship-sram-based-huge-inference-pipelines-for-fast-llm-serving.txt` (`sha256: d597f7662176`)
> - `raw-material/extracted/dataflow-is-all-you-need.txt` (`sha256: 56a68775a946`)
> - `raw-material/extracted/search-your-block-floating-point-scales.txt` (`sha256: 768acd1e8a94`)
> - `raw-material/extracted/fp8-flow-moe-a-casting-free-fp8-recipe-without-double-quantizati.txt` (`sha256: 6b925458ca72`)
> - `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`

---

## 1. The First-Principles Bottleneck: The Decode Memory Wall & Casting Overhead

During autoregressive LLM decoding, each generated token touches every active model weight and the entire KV cache, performing very few arithmetic operations per byte loaded (low arithmetic intensity). This creates two compounding movement taxes:
1. **Off-Chip HBM Bandwidth Starvation:** `Dataflow Is All You Need` reports that popular GPU architectures extract as little as **21%** of available memory bandwidth when loading weights and KV caches during decode, due to CPU scheduling overheads, kernel synchronization barriers, and insufficient compute-communication overlap.
2. **Low-Precision Casting & Quantization Distortion:** Shrinking weights/activations to FP8 or microscaled FP4 (NVFP4/MXFP4 on Blackwell) cuts bytes moved by 2–4×. Yet existing FP8 MoE pipelines repeatedly cast back and forth to BF16 (quantize-dequantize, Q/DQ), burning bandwidth and eroding theoretical speedups. Conversely, naively keeping tensors in FP8 triggers **double quantization error**, and standard max-magnitude Block Floating Point (BFP) scaling wastes quantization resolution on outlier-skewed blocks.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 SHIP: SRAM-Based Huge Inference Pipelines (`ship-sram-based-...txt`)
Bitar, Ling et al. (Groq) document the first large-scale SRAM-based LLM inference cloud serving **hundreds of billions of tokens daily**:
- Eliminates off-chip HBM entirely by pinning model weights in ultra-high-bandwidth on-chip SRAM spread across a deterministic, compiler-scheduled multi-chip pipeline.
- Converts memory-bandwidth-bound decode into deterministic streaming execution with ultra-low time-between-tokens (TBT), trading chip count and SRAM capacity cost for predictable sub-millisecond per-token latency.

### 2.2 Dataflow Is All You Need (`dataflow-is-all-you-need.txt`)
Gandhi, Koeplinger, Prabhakar et al. (SambaNova) argue that spatial **dataflow architectures** bypass the GPU decode utilization wall (`~21%` effective bandwidth) by streaming weights and activations directly between on-chip compute units and tiered memory without CPU-mediated kernel launches or global barriers.

### 2.3 ScaleSearch: Searching Block Floating Point Scales (`search-your-block-floating-point-scales.txt`)
Gupta, Dao, Fu, De Sa et al. examine hardware-supported microscaling **Block Floating Point (BFP)** formats (such as MXFP4/NVFP4):
- Standard BFP sets each block's shared exponent strictly from the maximum element magnitude (`max(|x|)`). When a single outlier dominates a block, all remaining values suffer severe underflow/rounding distortion.
- **ScaleSearch** searches over candidate block scales directly to minimize block-level quantization error (trading controlled clipping of extreme values against much finer precision for the bulk of the block).

### 2.4 FP8-Flow-MoE: Casting-Free FP8 Without Double Quantization Error (`fp8-flow-moe-...txt`)
Wang, Su, Hu, Wang, Sun address low-precision MoE training/execution:
- Eliminates redundant BF16 Q/DQ conversions that throttle conventional FP8 MoE pipelines, while redesigning the numerical flow so keeping tensors in FP8 across MoE stages does **not** accumulate double quantization error.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Proves that max-magnitude block scaling is strictly suboptimal (`ScaleSearch`) and formalizes how to eliminate Q/DQ casting without double-quantization drift (`FP8-Flow-MoE`).
- **Industrial Labs:** Groq (`SHIP`) and SambaNova (`Dataflow`) demonstrate production SRAM/dataflow pipelines at massive token scale; NVIDIA Blackwell brings native hardware microscaled FP4 (fitting a 70B model in ~35 GB weights + ~50 GB 128K KV cache on a single 192 GB B200 at ~2× H100 FP8 throughput).
- **Industry Production Reality:** SRAM-only pipelines excel at ultra-low-latency interactive decode but face strict capacity-per-dollar ceilings for trillion-parameter weights and massive concurrent KV caches. On GPUs, microscaled FP4 is becoming the 2026 default for calibration-friendly chat serving, but domain-specific fine-tunes still require eval-gated FP8 fallback when perplexity degrades.

---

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
