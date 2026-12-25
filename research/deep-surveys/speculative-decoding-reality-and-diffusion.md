# Draft-and-Verify Speedups Turn Negative Once High Batch Sizes Saturate GPU Compute

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 6 (Wave 2 · Plane 4)** · **Fundamental Limit:** `feedback_or_delay`
- **Primary Pinned Sources:**
  - `raw-material/extracted/speculative-decoding-performance-or-illusion.txt` (`sha256: 636b05f7ab74`)
  - `raw-material/extracted/specdiff-2-scaling-diffusion-drafter-alignment-for-faster-specul.txt` (`sha256: 041dad5ed219`)
  - `raw-material/extracted/tidar-think-in-diffusion-talk-in-autoregression.txt` (`sha256: 3c5ced22f3eb`)
  - `raw-material/extracted/accelerating-large-scale-reasoning-model-inference-with-sparse-s.txt` (`sha256: c84565acfc7e`)
  - `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`

## Why Does Draft-and-Verify Generation Speed Up Batch-1 Requests by 2.4x Yet Slow Down Batch-64 Serving?

Guessing $k$ future words with a cheap drafter and checking all $k$ in one target pass yields `2.43x` speedup at batch size `1` (or `3.04x` with a parallel diffusion drafter), yet at batch size `64` it drops to `0.79x`—actually slower than plain one-at-a-time generation (`lab06_speculative_decoding_reality_and_diffusion`). Why does the same algorithm flip from a big win to a slowdown? Because at batch `1` the GPU is starved for memory bandwidth, so extra math is nearly free; at batch `64` the GPU is compute-bound, so verifying rejected guesses wastes real arithmetic cycles.

## 1. The First-Principles Bottleneck: Sequential Feedback Delay and the Compute-Bound Crossover

Step-by-step LLM generation has a strict sequential feedback dependency: step $t+1$ cannot be generated until step $t$ is finalized. **Draft-and-verify generation** breaks this serial loop losslessly by drafting $k$ candidate items cheaply and verifying all $k$ in one parallel forward pass of the target model.

However, MLSys 2026 exposes **three hard limits** that govern whether speculation actually accelerates serving or becomes an illusion:
1. **Batch-Size Compute Crossover:** At batch size 1, verifying $k+1$ items costs almost the same wall-clock time as 1 item because the GPU is memory-bandwidth bound on loading weights. At high production batch sizes (continuous batching, $B \ge 32\text{–}128$), the target model is **compute-bound**, so verifying $k+1$ items linearly increases latency and wasted FLOPs on rejected guesses can make speculation *slower* than plain decoding (`0.79x` serial / `0.85x` parallel at `B=64` in `lab06`).
2. **Sequential Drafting Bottleneck:** Standard draft models still generate their $k$ draft items sequentially, limiting draft parallelism.
3. **Draft-Target Alignment and Reasoning saved history Pressure:** Misaligned drafters cause frequent early rejections, while long chain-of-thought reasoning models suffer severe saved history-cache memory-bandwidth pressure even during verification.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Draft-and-Verify: Performance or Illusion?
Liu, Yu, Park, Stoica, Cheung present the first systematic evaluation inside production **`vLLM`** across **n-gram, EAGLE/EAGLE-3, Draft-Model, and Multi-Item Prediction (MTP)** over diverse workloads, model scales, and real batch sizes:
- Derives a **theoretical upper bound on speedup** as a function of acceptance length, draft overhead, and batch-dependent verification cost.
- Proves that prior research prototypes evaluated at unrealistically small batch sizes overstate production gains: once serving batch size enters the compute-bound regime, speedup collapses or turns negative.

### 2.2 SpecDiff-2 and TiDAR: Parallel Diffusion Drafting + Sequential Verification
- **`SpecDiff-2`** (Sandler, Christopher, Hartvigsen, Fioretto): Attacks both bottlenecks simultaneously by using a **parallel diffusion drafter** (eliminating sequential drafting) and scaling draft-to-verify alignment training to cut rejections.
- **`TiDAR`** (Liu, Dong, Ye, Zhang, Molchanov): *"Think in Diffusion, Talk in Step-by-Step Verification"*—unifies parallel diffusion drafting and causal verification within a single architecture to raise GPU utilization while preserving exact generation quality.

### 2.3 Sparse Self-Speculation for Reasoning Models
Zhao, Tang, Zhu, Han, Stoica et al. target long chain-of-thought (CoT) reasoning models where linear saved history-cache growth makes every decode step memory-bandwidth bound:
- Eliminates external draft models by **self-speculating with sparse saved history attention** (reading only a small fraction of the history cache to draft quickly) and verifying losslessly against full saved history attention in parallel.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Establishes exact batch-size speedup bounds in production `vLLM` (`Performance or Illusion?`) and invents parallel diffusion drafters (`SpecDiff-2`, `TiDAR`) and sparse self-speculation for CoT reasoning.
- **Industrial Labs:** `SGLang`'s production MTP on DeepSeek-V3 achieves up to **+60% output throughput (~1.8x items/s)** at moderate concurrency, validating natively trained multi-step heads when memory bandwidth still has compute headroom.
- **Industry Production Reality:** Enabling draft-and-verify globally on a heavily loaded, high-batch serving cluster can *hurt* throughput and tail latency. Production routers must dynamically gate or shrink draft length $k$ as active batch size approaches the GPU's compute ridge point.
