# mlsys-2026-systems-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 1

## Source: `analysis/survey/themes-and-3-lens-survey.md`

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

### Theme 2: Dynamic Megakernel Compilation, Symbolic ML DSLs & 
