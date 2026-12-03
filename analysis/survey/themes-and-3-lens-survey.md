# MLSys 2026 Proceedings — Unified 8-Theme & 3-Lens Survey

> **Source Corpus:** Proceedings of Machine Learning and Systems 8 (MLSys 2026, 135 papers, edited by A. Chowdhery & Z. Jia), SHA-256 pinned in `raw-material/auto-ingested/index.json` (1 proceedings index) and `raw-material/extracted/index.json` (32 full-text flagship PDFs, 554 pages, 2.37M chars + complete 135-paper catalog), triangulated with 6 external 2025–2026 frontier sources in `raw-material/frontier-sources/index.json`.
> **Fleet Role:** Closes the **Plane 1 (Silicon-Aware Kernels, Compilers & Hardware)** and **Plane 4 (Inference, Serving, Speculation, MoE & Fleet Observability)** coverage gap across the Signal-Desk OS fleet.

---

## Executive Map of the 8 Thematic Pillars

| Wave | # | Slug | Plane | Fundamental Limit | Core MLSys 2026 Anchors |
|---|---|---|---|---|---|
| Wave 1 | 1 | `asymmetric-hardware-attention-kernels` | Plane 1 | `waiting_or_movement` | `FlashAttention-4`, `HipKittens`, `ParallelKittens` |
| Wave 1 | 2 | `megakernel-dsl-and-compiler-autotuning` | Plane 1 | `waiting_or_movement` | `Event Tensor`, `Wave`, `CATWILD` |
| Wave 1 | 3 | `agentic-kernel-and-asic-optimization` | Plane 1 | `incentive_or_proxy_gap` | `AccelOpt`, `Agentic Operator Generation (TritorX)`, `FlashInfer-Bench` |
| Wave 1 | 4 | `sram-dataflow-and-block-numerics` | Plane 1 | `waiting_or_movement` | `SHIP (Groq)`, `Dataflow Is All You Need`, `ScaleSearch`, `FP8-Flow-MoE` |
| Wave 2 | 5 | `pragmatic-inference-disaggregation` | Plane 4 | `boundary_constraint` | `Beyond the Buzz`, `TriInfer`, `SuperInfer`, `Breaking the Ice (vLLM)` |
| Wave 2 | 6 | `speculative-decoding-reality-and-diffusion` | Plane 4 | `feedback_or_delay` | `Speculative Decoding: Performance or Illusion?`, `SpecDiff-2`, `TiDAR`, `Sparse Self-Speculation` |
| Wave 2 | 7 | `moe-serving-tax-and-kv-compression` | Plane 4 | `waiting_or_movement` | `Demystifying MoE Serving Tax`, `CRAFT`, `TokenWeave`, `Kitty`, `SkipKV`, `BLASST` |
| Wave 2 | 8 | `fleet-profiling-goodput-and-resilient-serving` | Plane 4 | `information` | `ProfInfer`, `XProf`, `ML Fleet Efficiency`, `RaidServe`, `Hawkeye` |

---

## Wave 1 — Plane 1: Silicon-Aware Kernels, Compilers, Agentic Generation & Hardware Dataflow

### Theme 1: Asymmetric Hardware Scaling, Kernel Pipelining & Cross-Vendor GPU Kernels (`asymmetric-hardware-attention-kernels`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-a.txt` (`sha256: 69fdfd2cff18`)
  - `raw-material/extracted/hipkittens-fast-and-furious-amd-kernels.txt` (`sha256: d1e95bfeaa85`)
  - `raw-material/extracted/parallelkittens-systematic-and-practical-simplification-of-multi.txt` (`sha256: 23623a1f540f`)
  - Frontier: `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`, `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`
- **Academia Signal:** Asymmetric scaling theorems and tile-primitive abstractions show that matrix-multiply throughput grows faster than non-matmul units (MUFU exponentials, shared memory) and inter-GPU interconnects. `ParallelKittens` proves that neither intra-SM nor inter-SM compute-communication overlap dominates universally: on 8×H100 BF16 GEMM (`N=32,768`), intra-SM wins GEMM+Reduce-Scatter (`743.7` vs `618.1` TFLOP/s), whereas inter-SM wins GEMM+All-Reduce (`623.9` vs `172.3` TFLOP/s).
- **Industrial Lab Signal:** `FlashAttention-4` co-designs attention for NVIDIA Blackwell (B200) Tensor Memory (TMEM) and software-emulates `exp2` via Cody-Waite range reduction + Sollya degree-3 Horner polynomials on underutilized FMA units, hitting up to `1,605 TFLOPs/s` (71% utilization; `1.3x` faster than cuDNN 9.13 and `2.7x` faster than Triton). `HipKittens` brings ~500-LoC tile-based kernels to AMD CDNA3/CDNA4 and lands in AMD AITER and Transformer Engine.
- **Industry Production Signal:** Teams migrating from Hopper to Blackwell or adding AMD MI300X/MI355 clusters discover that legacy Hopper-tuned or raw-Triton kernels stall on MUFU/shared-memory/interconnect bottlenecks, stranding 30–60% of paid Tensor Core FLOPs.
- **Gap Diagnosis:** Hardware vendors market peak Tensor Core PFLOPS, but end-to-end operator speed is now governed by the *slowest non-matmul unit* (exponential units, SRAM/TMEM bandwidth, or NVLink/xGMI overlap scheduling).
- **Fundamental Limit:** `waiting_or_movement`

### Theme 2: Dynamic Megakernel Compilation, Symbolic ML DSLs & Fleet Compiler Autotuning (`megakernel-dsl-and-compiler-autotuning`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/event-tensor-a-unified-abstraction-for-compiling-dynamic-megaker.txt` (`sha256: d1e92e08f26e`)
  - `raw-material/extracted/wave-a-symbolic-python-dsl-and-compiler-for-high-performance-mac.txt` (`sha256: da02fa37f730`)
  - `raw-material/extracted/catwild-compiler-autotuning-for-tpu-workloads-in-the-wild.txt` (`sha256: 6e01e7dcdd16`)
- **Academia Signal:** `Event Tensor` formalizes fine-grained producer-consumer dependencies across operators inside a single persistent megakernel, eliminating host-side kernel launch overhead and global grid-wide barriers. `Wave` separates symbolic tile math from hardware-specific matrix-core addressing so compilers can synthesize low-level schedules automatically.
- **Industrial Lab Signal:** Google's `CATWILD` demonstrates fleet-wide compiler autotuning on production TPU workloads where static analytical cost models and hand-written heuristics fail across diverse model shapes and hardware revisions.
- **Industry Production Signal:** In latency-critical small-batch decode, hundreds of tiny kernel launches per token create CPU dispatch bubbles and L2-cache cold misses between layers; meanwhile, manual tuning across every new model shape and chip generation does not scale with engineering headcount.
- **Gap Diagnosis:** Conventional operator-by-operator compilation treats global memory and host dispatch as free boundaries, whereas persistent megakernels and autotuned symbolic compilers expose massive hidden latency inside launch barriers and static cost-model errors.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 3: Self-Improving Agentic Kernel Optimization & Virtuous Benchmark Loops (`agentic-kernel-and-asic-optimization`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/accelopt-a-self-improving-llm-agentic-system-for-ai-accelerator-.txt` (`sha256: 20f86ed998d8`)
  - `raw-material/extracted/agentic-operator-generation-for-ml-asics.txt` (`sha256: 1f6edce5a8fb`)
  - `raw-material/extracted/flashinfer-bench-building-the-virtuous-cycle-for-ai-driven-llm-s.txt` (`sha256: b17de3186343`)
  - Frontier: `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`
- **Academia Signal:** `AccelOpt` shows that LLMs equipped with an iterative optimization memory curating slow-fast kernel pairs can autonomously discover accelerator-specific optimizations on AWS Trainium (`NKIBench`) without human hardware priors. Yet `FastKernels` (2026) and `KernelBench-Verified` prove that isolated sandbox benchmarks reward brittle kernels that regress in real serving engines or inflate peak memory.
- **Industrial Lab Signal:** Meta's `TritorX` pairs LLMs with custom linters, JIT compilation, and PyTorch OpInfo tests to generate functionally correct Triton ATen kernels for MTIA ASICs and pre-silicon simulators. `FlashInfer-Bench` introduces the `FlashInfer Trace` schema to close the loop between AI kernel generation, realistic serving workloads, and deployment.
- **Industry Production Signal:** Production inference teams (vLLM, SGLang, custom ASIC bring-up) cannot ship AI-generated kernels that only pass synthetic unit tests; interface mismatches, numerical edge cases, dynamic shapes, and compilation conflicts block adoption.
- **Gap Diagnosis:** Optimizing for an isolated microbenchmark proxy (`KernelBench` single-op speedup) diverges sharply from production serving utility — closing this proxy gap requires closed-loop trace-grounded verification (`FlashInfer-Bench`, `OpInfo`).
- **Fundamental Limit:** `incentive_or_proxy_gap`

### Theme 4: SRAM Dataflow Inference Pipelines & Casting-Free Block-Scaled Numerics (`sram-dataflow-and-block-numerics`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/ship-sram-based-huge-inference-pipelines-for-fast-llm-serving.txt` (`sha256: d597f7662176`)
  - `raw-material/extracted/dataflow-is-all-you-need.txt` (`sha256: 56a68775a946`)
  - `raw-material/extracted/search-your-block-floating-point-scales.txt` (`sha256: 768acd1e8a94`)
  - `raw-material/extracted/fp8-flow-moe-a-casting-free-fp8-recipe-without-double-quantizati.txt` (`sha256: 6b925458ca72`)
  - Frontier: `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`
- **Academia Signal:** `ScaleSearch` proves that standard max-magnitude Block Floating Point (BFP) scaling is suboptimal for quantization error; searching block scales directly reduces distortion under hardware microscaling constraints. `FP8-Flow-MoE` identifies the *double quantization error* that occurs when naively keeping MoE dataflows in FP8 without redundant BF16 quantize-dequantize (Q/DQ) casts.
- **Industrial Lab Signal:** Groq's `SHIP` documents serving hundreds of billions of tokens daily via SRAM-resident huge inference pipelines that bypass HBM entirely; SambaNova's `Dataflow Is All You Need` shows conventional GPUs extract as little as `21%` of available memory bandwidth during decode due to CPU scheduling and kernel sync overheads, which spatial dataflow eliminates. NVIDIA Blackwell adds native hardware NVFP4/MXFP4 microscaling.
- **Industry Production Signal:** HBM bandwidth governs autoregressive decode latency on GPUs, while SRAM-only systems face strict chip-count / capacity-per-dollar walls for massive weights and long-context KV caches; meanwhile, FP4/FP8 pipelines silently lose either throughput (to Q/DQ casts) or accuracy (on domain fine-tunes).
- **Gap Diagnosis:** Every byte moved across HBM or cast between BF16 and FP8/FP4 taxes decode speed and energy; architectural wins come from keeping working sets in on-chip SRAM/dataflow pipelines and eliminating redundant format conversions without triggering double-quantization drift.
- **Fundamental Limit:** `waiting_or_movement`

---

## Wave 2 — Plane 4: Inference Disaggregation, Speculation, MoE/KV Systems & Fleet Observability

### Theme 5: Pragmatic Prefill-Decode Disaggregation, Superchip Rotary Scheduling & Cold Starts (`pragmatic-inference-disaggregation`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/beyond-the-buzz-a-pragmatic-take-on-inference-disaggregation.txt` (`sha256: a2ac788f2597`)
  - `raw-material/extracted/triinfer-hybrid-epd-disaggregation-for-efficient-multimodal-larg.txt` (`sha256: 0028c8d4be80`)
  - `raw-material/extracted/superinfer-slo-aware-rotary-scheduling-and-memory-management-for.txt` (`sha256: 07fd64f9316f`)
  - `raw-material/extracted/breaking-the-ice-analyzing-cold-start-latency-in-vllm.txt` (`sha256: a945bcd6ef77`)
  - Frontier: `raw-material/frontier-sources/pd-disaggregation-vs-multiplexing-reality.md`
- **Academia Signal:** `Beyond the Buzz` systematically maps the throughput-interactivity Pareto frontier of prefill-decode disaggregation at scale, showing when disaggregation beats chunked-prefill colocation and when KV-transfer/coordination overhead erases gains. `TriInfer` extends this to Hybrid Encode-Prefill-Decode (EPD) for multimodal LLMs; `SuperInfer` solves KV-cache head-of-line blocking on coherent CPU-GPU superchips via SLO-aware rotary scheduling.
- **Industrial Lab Signal:** Production stacks (vLLM V1 with NIXL/UCX, SGLang v0.5.21+ on Mooncake/Mori) now support P/D and EPD disaggregation alongside dynamic role switching and SM-split PD-multiplexing.
- **Industry Production Signal:** Static P/D cluster splits strand GPUs whenever input-to-output token ratios shift; simultaneously, `Breaking the Ice` shows that vLLM V1's `torch.compile`, weight loading, and CUDA graph capture create severe cold-start latency that breaks serverless autoscaling during traffic bursts.
- **Gap Diagnosis:** Separating prefill, decode, and vision encoding relaxes conflicting TTFT/TBT SLO boundaries only when network KV transfer is faster than interference and pool ratios adapt faster than workload drift — otherwise static disaggregation trades compute interference for stranded capacity and cold-start stalls.
- **Fundamental Limit:** `boundary_constraint`

### Theme 6: Speculative Decoding Reality Check, Sparse Self-Speculation & Diffusion Drafters (`speculative-decoding-reality-and-diffusion`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/speculative-decoding-performance-or-illusion.txt` (`sha256: 636b05f7ab74`)
  - `raw-material/extracted/specdiff-2-scaling-diffusion-drafter-alignment-for-faster-specul.txt` (`sha256: 041dad5ed219`)
  - `raw-material/extracted/tidar-think-in-diffusion-talk-in-autoregression.txt` (`sha256: 3c5ced22f3eb`)
  - `raw-material/extracted/accelerating-large-scale-reasoning-model-inference-with-sparse-s.txt` (`sha256: c84565acfc7e`)
  - Frontier: `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`
- **Academia Signal:** `Speculative Decoding: Performance or Illusion?` derives a theoretical upper bound on speculative speedup and evaluates n-gram, EAGLE/EAGLE-3, Draft-Model, and MTP inside production vLLM across real batch sizes — proving that as batch size grows into the compute-bound regime, speculative verification overhead collapses or reverses the speedup. `SpecDiff-2` and `TiDAR` attack the *sequential drafting* bottleneck by using parallel diffusion drafting coupled with autoregressive verification.
- **Industrial Lab Signal:** DeepSeek-V3 + SGLang MTP delivers up to `+60%` output throughput (`~1.8x` tokens/s) at moderate batch sizes; `Sparse Self-Speculative Decoding` accelerates long chain-of-thought reasoning models by drafting with sparse KV attention and verifying against full KV attention without an external draft model.
- **Industry Production Signal:** Research papers report `2–3x` speedups at batch size 1, but production serving fleets running continuous batching at batch sizes 32–128 often see speculative decoding *slow down* total throughput or increase tail latency due to wasted compute on rejected tokens.
- **Gap Diagnosis:** Speculative decoding converts idle compute headroom (when decode is memory-bandwidth bound) into parallel verification; once high batch sizes saturate compute or draft-target alignment drops, the sequential feedback delay cannot be hidden.
- **Fundamental Limit:** `feedback_or_delay`

### Theme 7: Mixture-of-Experts Serving Tax, Compute-Communication Overlap & Sub-4-Bit / Sparse KV Caches (`moe-serving-tax-and-kv-compression`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/demystifying-the-mixture-of-experts-serving-tax.txt` (`sha256: bcc3cf1a36cb`)
  - `raw-material/extracted/craft-fine-grained-cost-aware-expert-replication-for-efficient-m.txt` (`sha256: 73f6a9d83d54`)
  - `raw-material/extracted/tokenweave-efficient-compute-communication-overlap-for-distribut.txt` (`sha256: 45356a3cd6d8`)
  - `raw-material/extracted/kitty-accurate-and-efficient-2-bit-kv-cache-quantization-with-dy.txt` (`sha256: 84e6e15d0874`)
  - `raw-material/extracted/skipkv-selective-skipping-of-kv-generation-and-storage-for-effic.txt` (`sha256: c78af8de1435`)
  - `raw-material/extracted/blasst-dynamic-blocked-attention-sparsity-via-softmax-thresholdi.txt` (`sha256: b1af664303df`)
  - Frontier: `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`
- **Academia Signal:** `Demystifying the MoE Serving Tax` establishes that MoE models perform `2–3×` worse than FLOP-equivalent dense models due to routing skew, small per-expert GEMMs, and all-to-all communication. `TokenWeave` notes tensor-parallel communication adds `~20%` overhead even over NVLink and shows why existing overlap schemes are disabled by default at low-latency batch sizes. On KV memory, `Kitty` achieves near-2-bit KV caching via Dynamic Channel-wise Precision Boost; `SkipKV` selectively skips KV generation/storage in reasoning CoTs; `BLASST` skips attention blocks dynamically via a single scalar softmax threshold.
- **Industrial Lab Signal:** DeepSeek-V3 / SGLang Wide-EP (96×H100) reaches `52.3K` input and `22.3K` output tok/s per node (`5×` naive TP) by combining DeepEP, DeepGEMM, expert load balancing, and Two-Batch Overlap; `CRAFT` adds fine-grained cost-aware expert replication to tame hot-expert skew.
- **Industry Production Signal:** Teams adopt MoEs expecting "free sparse parameters," then hit a wall: hot experts starve GPUs, all-to-all collectives stall decode, and long-context reasoning chains blow past HBM KV capacity unless KV caches are compressed or sparsely skipped.
- **Gap Diagnosis:** Sparse activation lowers nominal FLOPs, not data movement — unless expert placement, fine-grained compute-communication overlap, and channel-sensitive KV compression co-design the memory and interconnect paths, MoE serving pays a `2–3×` real-world tax.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 8: Zero-Overhead eBPF/Stack Profiling, ML Productivity Goodput, Determinism & Resilient Serving (`fleet-profiling-goodput-and-resilient-serving`)
- **Conference First-Principles Anchor:**
  - `raw-material/extracted/profinfer-an-ebpf-based-fine-grained-llm-inference-profiler.txt` (`sha256: 03dbc11a22e7` / local sha in index)
  - `raw-material/extracted/xprof-an-open-scalable-and-extensible-profiling-system-for-the-m.txt` (`sha256: b793ab86c219`)
  - `raw-material/extracted/machine-learning-fleet-efficiency-improving-tpu-systems-at-scale.txt` (`sha256: 7a60f46b29cd`)
  - `raw-material/extracted/raidserve-high-performance-resilient-serving.txt` (`sha256: 59727876d678`)
  - `raw-material/extracted/hawkeye-reproducing-gpu-level-non-determinism.txt` (`sha256: a9ebd0fe3164`)
  - Frontier: `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`
- **Academia Signal:** `Hawkeye` characterizes NVIDIA Tensor Core rounding, subnormal handling, and non-associative accumulation order to reproduce GPU matrix multiplications bit-for-bit on CPUs without precision loss. `ProfInfer` uses eBPF to trace LLM serving across host/kernel boundaries with fine granularity and negligible overhead. `RaidServe` breaks tensor-parallel fragility by sustaining serving under single-GPU failures without halting or full KV recomputation.
- **Industrial Lab Signal:** Google's `XProf` (OpenXLA profiler) and `ML Fleet Efficiency` across thousands of production TPUs replace naive hardware utilization with **ML Productivity Goodput**, capturing full-stack stalls across data pipelines, frameworks, compilers, and schedulers.
- **Industry Production Signal:** Fleet operators celebrate 80% GPU duty-cycle metrics while actual useful token/step goodput languishes due to stragglers, recompilations, checkpoint recovery, TP failure cascades, or silent numerical drift under dynamic batching.
- **Gap Diagnosis:** Without fine-grained, low-overhead cross-stack observability (`ProfInfer`, `XProf`), end-to-end goodput accounting, and bit-level reproducibility (`Hawkeye`), teams optimize local utilization proxies while losing fleet productivity and auditability.
- **Fundamental Limit:** `information`
