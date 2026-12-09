# Deep Survey: Speculative Decoding Reality Check, Sparse Self-Speculation & Diffusion Drafters

> **Theme 6 (Wave 2 · Plane 4)** · **Fundamental Limit:** `feedback_or_delay`
> **Primary Pinned Sources:**
> - `raw-material/extracted/speculative-decoding-performance-or-illusion.txt` (`sha256: 636b05f7ab74`)
> - `raw-material/extracted/specdiff-2-scaling-diffusion-drafter-alignment-for-faster-specul.txt` (`sha256: 041dad5ed219`)
> - `raw-material/extracted/tidar-think-in-diffusion-talk-in-autoregression.txt` (`sha256: 3c5ced22f3eb`)
> - `raw-material/extracted/accelerating-large-scale-reasoning-model-inference-with-sparse-s.txt` (`sha256: c84565acfc7e`)
> - `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`

---

## 1. The First-Principles Bottleneck: Sequential Feedback Delay & The Compute-Bound Crossover

Autoregressive LLM decoding has a strict sequential feedback dependency: token $t+1$ cannot be generated until token $t$ is finalized. **Speculative Decoding (SD)** breaks this serial loop losslessly by drafting $k$ candidate tokens cheaply and verifying all $k$ in one parallel forward pass of the target model.

However, MLSys 2026 exposes **three hard limits** that govern whether speculation actually accelerates serving or becomes an illusion:
1. **Batch-Size Compute Crossover:** At batch size 1, verifying $k+1$ tokens costs almost the same wall-clock time as 1 token because the GPU is memory-bandwidth bound on loading weights. At high production batch sizes (continuous batching, $B \ge 32$–$128$), the target model is **compute-bound**, so verifying $k+1$ tokens linearly increases latency and wasted FLOPs on rejected tokens can make SD *slower* than plain decoding.
2. **Autoregressive Drafting Bottleneck:** Standard draft models still generate their $k$ draft tokens sequentially, limiting draft parallelism.
3. **Draft-Target Alignment & Reasoning KV Pressure:** Misaligned drafters cause frequent early rejections, while long chain-of-thought reasoning models suffer severe KV-cache memory-bandwidth pressure even during verification.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Speculative Decoding: Performance or Illusion? (`speculative-decoding-performance-or-illusion.txt`)
Liu, Yu, Park, Stoica, Cheung present the first systematic evaluation of SD inside production **vLLM** across **n-gram, EAGLE/EAGLE-3, Draft-Model, and Multi-Token Prediction (MTP)** over diverse workloads, model scales, and real batch sizes:
- Derives a **theoretical upper bound on SD speedup** as a function of acceptance length, draft overhead, and batch-dependent verification cost.
- Proves that prior research prototypes evaluated at unrealistically small batch sizes overstate production gains: once serving batch size enters the compute-bound regime, SD speedup collapses or turns negative.

### 2.2 SpecDiff-2 & TiDAR: Parallel Diffusion Drafting + Autoregressive Verification
- **`SpecDiff-2`** (`specdiff-2-...txt`, Sandler, Christopher, Hartvigsen, Fioretto): Attacks both bottlenecks simultaneously by using a **parallel diffusion drafter** (eliminating sequential drafting) and scaling draft-to-verify alignment training to cut token rejections.
- **`TiDAR`** (`tidar-...txt`, Liu, Dong, Ye, Zhang, Molchanov): *"Think in Diffusion, Talk in Autoregression"* — unifies parallel diffusion drafting and causal autoregressive verification within a single architecture to raise GPU utilization while preserving exact autoregressive generation quality.

### 2.3 Sparse Self-Speculative Decoding for Reasoning Models (`accelerating-large-scale-reasoning-...txt`)
Zhao, Tang, Zhu, Han, Stoica et al. target long chain-of-thought (CoT) reasoning models where linear KV-cache growth makes every decode step memory-bandwidth bound:
- Eliminates external draft models by **self-speculating with sparse KV attention** (reading only a small fraction of the KV cache to draft quickly) and verifying losslessly against full KV attention in parallel.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Establishes exact batch-size speedup bounds in production vLLM (`Performance or Illusion?`) and invents parallel diffusion drafters (`SpecDiff-2`, `TiDAR`) and sparse self-speculation for CoT reasoning.
- **Industrial Labs:** SGLang's production MTP on DeepSeek-V3 achieves up to **+60% output throughput (~1.8× tokens/s)** at moderate concurrency, validating natively trained multi-token heads when memory bandwidth still has compute headroom.
- **Industry Production Reality:** Enabling speculative decoding globally on a heavily loaded, high-batch serving cluster can *hurt* throughput and tail latency. Production routers must dynamically gate or shrink draft length $k$ as active batch size approaches the GPU's compute ridge point.
