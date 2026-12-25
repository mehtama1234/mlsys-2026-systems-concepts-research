# On-Chip on-chip scratchpad Pipelines and Casting-Free Block Scaling Bypass the 21% GPU Memory-Bandwidth Wall

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 4 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/ship-sram-based-huge-inference-pipelines-for-fast-llm-serving.txt` (`sha256: d597f7662176`)
  - `raw-material/extracted/dataflow-is-all-you-need.txt` (`sha256: 56a68775a946`)
  - `raw-material/extracted/search-your-block-floating-point-scales.txt` (`sha256: 768acd1e8a94`)
  - `raw-material/extracted/fp8-flow-moe-a-casting-free-fp8-recipe-without-double-quantizati.txt` (`sha256: 6b925458ca72`)
  - `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`

## Why Do GPUs Extract Only 21% of Memory Bandwidth During Step-by-Step Decode?

During step-by-step generation, each output item touches every active model weight and the entire history cache while doing very little math per byte loaded, yet GPUs extract as little as `21%` of advertised main-memory bandwidth (`83.33 ms` per item in `lab04_sram_dataflow_and_block_numerics` vs. `0.88 ms` on on-chip scratchpad pipelines). Why does so much bandwidth go unused? Because host launch overheads, synchronization barriers, and repeated `BF16` precision conversions stall the memory pipe.

## 1. The First-Principles Bottleneck: The Decode Memory Wall and Casting Overhead

Low arithmetic intensity during decode creates two compounding movement taxes:
1. **Off-Chip main chip memory Bandwidth Starvation:** `Dataflow Is All You Need` reports that popular GPU architectures extract as little as **21%** of available memory bandwidth when loading weights and saved history caches during decode, due to CPU scheduling overheads, launch synchronization barriers, and insufficient compute-communication overlap.
2. **Low-Precision Casting and Rounding Distortion:** Shrinking weights and activations to `FP8` or microscaled `FP4` (`NVFP4`/`MXFP4` on Blackwell) cuts bytes moved by `2–4x` (`7.95 ms` vs. `83.33 ms` in `lab04`). Yet existing `FP8` routed-specialist pipelines repeatedly cast back and forth to `BF16`, burning bandwidth and eroding theoretical speedups. Conversely, naively keeping arrays in `FP8` triggers **double-rounding error**, and standard max-magnitude Block Floating Point (`BFP`) scaling wastes resolution on outlier-skewed blocks.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 SHIP: on-chip scratchpad-Based Huge Inference Pipelines
Bitar, Ling et al. (Groq) document the first large-scale on-chip scratchpad-based LLM inference cloud serving **hundreds of billions of items daily**:
- Eliminates off-chip main chip memory entirely by pinning model weights in ultra-high-bandwidth on-chip scratchpad spread across a deterministic, compiler-scheduled multi-chip pipeline.
- Converts memory-bandwidth-bound decode into deterministic streaming execution with ultra-low time-between-items (`TBT`), trading chip count and on-chip scratchpad capacity cost for predictable sub-millisecond per-item latency.

### 2.2 Dataflow Is All You Need
Gandhi, Koeplinger, Prabhakar et al. (SambaNova) argue that spatial **dataflow architectures** bypass the GPU decode utilization wall (`~21%` effective bandwidth) by streaming weights and activations directly between on-chip compute units and tiered memory without CPU-mediated launches or global barriers.

### 2.3 ScaleSearch: Searching Block Floating Point Scales
Gupta, Dao, Fu, De Sa et al. examine hardware-supported microscaling **Block Floating Point (`BFP`)** formats (such as `MXFP4`/`NVFP4`):
- Standard `BFP` sets each block's shared exponent strictly from the maximum element magnitude (`max(|x|)`). When a single outlier dominates a block, all remaining values suffer severe underflow and rounding distortion.
- **`ScaleSearch`** searches over candidate block scales directly to minimize block-level rounding error—trading controlled clipping of extreme values against finer precision for the bulk of the block (`1.7%` block MSE reduction in `lab04`: `0.036226 -> 0.03562`).

### 2.4 FP8-Flow (Routed Specialists): Casting-Free FP8 Without Double-Rounding Error
Wang, Su, Hu, Wang, Sun address low-precision routed-specialist training and execution:
- Eliminates redundant `BF16` conversions that throttle conventional `FP8` pipelines, while redesigning the numerical flow so keeping arrays in `FP8` across stages does **not** accumulate double-rounding error.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Proves that max-magnitude block scaling is strictly suboptimal (`ScaleSearch`) and formalizes how to eliminate `BF16` casting without double-rounding drift (`FP8-Flow`).
- **Industrial Labs:** Groq (`SHIP`) and SambaNova (`Dataflow`) demonstrate production on-chip scratchpad/dataflow pipelines at massive scale; NVIDIA Blackwell brings native hardware microscaled `FP4` (fitting a 70B model in ~35 GB weights + ~50 GB 128K history cache on a single 192 GB `B200` at ~2x `H100` `FP8` throughput).
- **Industry Production Reality:** on-chip scratchpad-only pipelines excel at ultra-low-latency interactive decode but face strict capacity-per-dollar ceilings for trillion-parameter weights and massive concurrent saved history caches. On GPUs, microscaled `FP4` is becoming the 2026 default for calibration-friendly chat serving, but domain-adapted models still require eval-gated `FP8` fallback when perplexity degrades.
