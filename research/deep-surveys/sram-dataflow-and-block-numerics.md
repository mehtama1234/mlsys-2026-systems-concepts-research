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
