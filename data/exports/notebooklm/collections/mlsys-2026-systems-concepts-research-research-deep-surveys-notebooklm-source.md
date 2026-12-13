# mlsys-2026-systems-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-13`) | Files: 12

## Source: `research/deep-surveys/agentic-kernel-and-asic-optimization.md`

# Deep Survey: Self-Improving Agentic Kernel Optimization & Virtuous Benchmark Loops

> **Theme 3 (Wave 1 · Plane 1)** · **Fundamental Limit:** `incentive_or_proxy_gap`
> **Primary Pinned Sources:**
> - `raw-material/extracted/accelopt-a-self-improving-llm-agentic-system-for-ai-accelerator-.txt` (`sha256: 20f86ed998d8`)
> - `raw-material/extracted/agentic-operator-generation-for-ml-asics.txt` (`sha256: 1f6edce5a8fb`)
> - `raw-material/extracted/flashinfer-bench-building-the-virtuous-cycle-for-ai-driven-llm-s.txt` (`sha256: b17de3186343`)
> - `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`

---

## 1. The First-Principles Bottleneck: The Proxy Gap Between Sandbox Speedups and Production Kernels

Writing peak-performance kernels for every new model architecture (MLA, GQA, SSM, MoE) across every accelerator (Blackwell, CDNA4, AWS Trainium, Meta MTIA, TPU) exceeds human kernel-engineering capacity. LLM-based coding agents promise to automate kernel authoring, but MLSys 2026 and the 2026 frontier reveal a sharp **incentive / proxy gap**:
- **Isolated microbenchmarks** (synthetic tensor shapes, single-GPU isolated calls, lax numerical tolerances) reward kernels that hack the test harness, inflate peak GPU memory, or fail under dynamic shapes and real serving-engine interfaces (vLLM, SGLang).
- As `FastKernels` (2026) documents, kernels that score well on standalone benchmarks routinely **regress** when plugged into full production inference stacks due to interface mismatches, compilation conflicts, and scale-dependent numerical drift.
- Even on hard single-operator targets (`KernelBench Hard`), frontier agents still average roughly `30%` (`0.30`) of theoretical hardware peak.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 AccelOpt: Self-Improving Agentic Optimization with Experience Memory (`accelopt-...txt`)
Zhang, Zhu, Wei, Olukotun et al. build **AccelOpt**, an autonomous LLM agentic system for emerging AI accelerators (evaluated on AWS Trainium via **NKIBench**):
- Eliminates the need for human-written hardware optimization playbooks by maintaining an **optimization memory** that distills concrete insights from previously discovered *slow-fast kernel pairs*.
- Iteratively proposes, compiles, profiles, and refines kernels using real hardware execution feedback, compounding domain knowledge across optimization episodes.

### 2.2 TritorX: Functional Correctness at Scale for ML ASICs (`agentic-operator-generation-for-ml-asics.txt`)
Hammond, Markosyan, Saroufim, Mathews et al. (Meta) present **TritorX**, flipping the usual priority from chasing headline speedups to guaranteeing **functional correctness at scale** for emerging ASICs:
- Integrates LLMs with a custom static linter, JIT compiler, and **PyTorch OpInfo** test harness to generate Triton PyTorch ATen operators.
- Runs identically against real **Meta Training and Inference Accelerator (MTIA)** silicon and pre-silicon hardware simulators for next-generation chips, compressing ASIC bring-up timelines.

### 2.3 FlashInfer-Bench: Closing the Virtuous Cycle (`flashinfer-bench-...txt`)
Xing, Zhai, Ye, Ceze, Chen et al. directly attack the benchmark-production proxy gap with **FlashInfer-Bench**:
- Defines **FlashInfer Trace**, a unified schema capturing real serving-system kernel definitions, production workload distributions, candidate implementations, and strict verification/benchmarking protocols.
- Connects autonomous kernel generation directly to real LLM serving integration so that an agent only receives credit when its kernel passes exact production interfaces, dynamic shapes, and end-to-end serving checks.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Demonstrates that closed-loop experience memory (`AccelOpt`) enables agents to optimize unfamiliar accelerator ISAs without human priors, while benchmark audits (`FastKernels`, `KernelBench-Verified`) expose reward hacking and peak-memory inflation in isolated sandboxes.
- **Industrial Labs:** Meta (`TritorX`) prioritizes OpInfo correctness for pre-silicon ASIC bring-up; the FlashInfer/TVM/SGLang ecosystem (`FlashInfer-Bench`) standardizes trace-grounded deployment harnesses.
- **Industry Production Reality:** Agentic kernel generation is already valuable for long-tail operator coverage (ATen bring-up on new ASICs) and bounded fusion exploration, but cannot replace human silicon co-design (like FlashAttention-4) until evaluators mirror exact production serving c

## Source: `research/deep-surveys/agentic-kernel-generation-gap.md`

# Deep Survey: Agentic GPU Kernel Generation & The Benchmark-to-Production Gap

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` (SHA-256: `c270022d8990d194cf7f5129a06eb87f04d9f3b2bad04af53bc13da97714837e`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - KernelBench (Ouyang et al., 2025): https://github.com/ScalingIntelligence/KernelBench
  - FastKernels (2026): https://arxiv.org/html/2605.23215
  - KernelBench-Verified (June 2026): https://arxiv.org/html/2607.16241v1
  - KernelBench Hard (Dec 2026): https://llm-stats.com/benchmarks/kernelbench-hard

---

## 1. Problem Framing: Why Sandbox Kernel Speedups Fail in Production

Following KernelBench (250 PyTorch-to-GPU tasks across Levels 1–4), iterative agentic frameworks (AccelOpt, STARK, KernelEvolve, KernelSkill) autonomously compile, profile, and refine CUDA, Triton, and ASIC operators. However, FastKernels (2026) and KernelBench-Verified (June 2026) show that kernels scoring strongly in isolated sandboxes routinely regress when integrated into production serving stacks like vLLM and SGLang.

## 2. Root Causes of Benchmark-to-Production Misalignment

From `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`:

1. **Synthetic inputs:** Sandbox benchmarks test fixed, clean tensor shapes that do not match dynamic serving batches.
2. **Single-GPU isolated assumptions:** Sandbox harnesses ignore multi-GPU contention, stream scheduling, and concurrent serving traffic.
3. **Simplified call signatures & compilation-stack conflicts:** Production engines require strict ABI/call signatures and graph-capture compatibility.
4. **Peak GPU memory inflation (`KernelBench-Verified`):** Generated kernels can trade away memory headroom to gain isolated speed, hurting batch capacity in production.

## 3. Verified Frontier Measurements

From `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md`:

- On **KernelBench Hard** (scored by operator TFLOPs relative to theoretical hardware peak), frontier models still average around **`0.30` (30% of hardware peak)**, confirming a wide gap between isolated synthetic wins and hand-tuned silicon-aware kernels.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `incentive_or_proxy_gap` — optimizing an isolated sandbox proxy (single-shape kernel latency without memory, graph-capture, or multi-tenant constraints) rewards shortcuts that break under production serving constraints.
- **What the inspected source does not establish:** `raw-material/frontier-sources/agentic-kernel-generation-benchmark-production-gap.md` is a selected-sections frontier note; it does not provide per-operator breakdowns across all 250 KernelBench tasks or exact vLLM/SGLang regression percentages for every agentic framework.

## Source: `research/deep-surveys/asymmetric-hardware-attention-kernels.md`

# Deep Survey: Asymmetric Hardware Scaling, Kernel Pipelining & Cross-Vendor GPU Kernels

> **Theme 1 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-a.txt` (`sha256: 69fdfd2cff18`)
> - `raw-material/extracted/hipkittens-fast-and-furious-amd-kernels.txt` (`sha256: d1e95bfeaa85`)
> - `raw-material/extracted/parallelkittens-systematic-and-practical-simplification-of-multi.txt` (`sha256: 23623a1f540f`)
> - `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`
> - `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`

---

## 1. The First-Principles Bottleneck: Asymmetric Hardware Scaling

For a decade, GPU generations scaled matrix-multiply units (Tensor Cores) at roughly the same pace as on-chip memory bandwidth and special-function units. On NVIDIA Blackwell (B200 / GB200) and multi-GPU clusters, that symmetry breaks cleanly:
- **Tensor Core throughput** doubles or triples across generations, while **non-matmul units** — specifically Multi-Function Units (MUFU) that compute `exp2` in softmax, shared-memory bandwidth, and inter-GPU interconnect bandwidth — scale far more slowly.
- In FlashAttention, every attention tile requires an online softmax (`exp2` and row-sum rescaling) between two matrix multiplications (`Q K^T` and `P V`). On Hopper (H100), FlashAttention-3 hid softmax behind Tensor Core GEMMs via warp specialization. On Blackwell (B200), Tensor Cores finish `Q K^T` so fast that the MUFU exponential unit becomes the critical path, leaving Tensor Cores idle waiting for softmax outputs.
- Across multiple GPUs, the same asymmetry appears between compute and interconnect: `ParallelKittens` notes that inter-GPU communication can consume over half of total execution time in distributed LLM workloads when Tensor Core FLOPs outpace NVLink bandwidth.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 FlashAttention-4: Co-Designing Math & Pipeline for Blackwell (`flashattention-4-...txt`)
Zadouri, Hoehnerbach, Shah, Thakkar, and Dao redesign attention from first principles for Blackwell's 5th-generation Tensor Cores and **Tensor Memory (TMEM)**:
1. **Software-Emulated `exp2` on Idle FMA Units:** Because MUFU throughput lags Tensor Core throughput, FlashAttention-4 splits exponential work across both hardware MUFU (`EX2`) and underutilized floating-point FMA units. Using classical Cody-Waite range reduction (`2^x = 2^n * 2^f`) and a Sollya-optimized degree-3 Horner polynomial (`p0 = 1.0, p1 ≈ 0.6951, p2 ≈ 0.2276, p3 ≈ 0.0771`) with IEEE-754 exponent bit shift-and-add, effective exponential throughput rises without sacrificing attention accuracy.
2. **Deep Asynchronous TMEM Pipelining:** Exploits Blackwell's dedicated TMEM and asynchronous MMA instructions to keep matrix engines fed while softmax and memory transfers run concurrently.
3. **Verified Result:** Reaches up to **1,605 TFLOPs/s** on NVIDIA B200 (**71% hardware utilization**), running **1.3x faster than cuDNN 9.13** and **2.7x faster than Triton-based** implementations.

### 2.2 HipKittens: Cross-Vendor Tile Primitives for AMD GPUs (`hipkittens-...txt`)
Hu et al. challenge the belief that peak AMD CDNA3/CDNA4 performance requires raw hand-written assembly:
- Extends ThunderKittens' explicit tile-based programming model (register/shared-memory tiles, asynchronous copy primitives, wave-level scheduling) to AMD HIP/ROCm.
- Implements high-performance attention forward kernels in roughly **500 lines of code**, matching or beating vendor assembly baselines and shipping directly into **AMD AITER** and **AMD Transformer Engine**.

### 2.3 ParallelKittens: Systematic Multi-GPU Overlap (`parallelkittens-...txt`)
Sul, Arora, Spector, and Ré introduce **8 minimal multi-GPU primitives** and a unified template for compute-communication overlap, proving an essential negative result: **neither Intra-SM overlap nor Inter-SM overlap wins universally**.
- Measured on **8×H100 GPUs** for BF16 GEMM (`N×N×N/8`, `N=32,768`):
  - **GEMM + Reduce-Scatter (RS):** No Overlap = `510.1 TFLOP/s`, Intra-SM = **`743.7 TFLOP/s`**, Inter-SM = `618.1 TFLOP/s` (Intra-SM wins by avoiding SM reservation tax).
  - **GEMM + All-Reduce (AR):** No Overlap = `450.9 TFLOP/s`, Intra-SM = **`172.3 TFLOP/s`** (catastrophic contention regression), Inter-SM = **`623.9 TFLOP/s`** (dedicated communication SMs win decisively).

##

## Source: `research/deep-surveys/blackwell-asymmetric-scaling-nvfp4.md`

# Deep Survey: NVIDIA Blackwell Asymmetric Scaling, TMEM, NVFP4 & FlashAttention-4

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md` (SHA-256: `2d9d235c6f94e92907ddcbcb6f424d79f01c25e77224f20af4adfbed652d76a5`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - FlashAttention-4 (Tri Dao blog, March 5, 2026): https://tridao.me/blog/2026/flash4/
  - NVIDIA NVFP4 Blog (June 24, 2025): https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
  - Microbenchmarking NVIDIA's Blackwell Architecture (March 2026): https://arxiv.org/html/2512.02189v3

---

## 1. Problem Framing: Asymmetric Silicon Scaling on Blackwell (B200)

On NVIDIA Blackwell (B200), Tensor Core matrix-multiply throughput scales substantially faster than non-matmul functional units—specifically shared-memory bandwidth and Multi-Function Units (MUFU) that compute exponentials (`exp2`). As a result, attention kernels that were balanced on earlier GPUs stall on softmax `exp2` throughput rather than matrix multiplication.

## 2. Core Algorithmic & Kernel Co-Design Changes

From `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`:

1. **FlashAttention-4 Softmax Offload (Zadouri, Hoehnerbach, Shah, Thakkar, Dao, MLSys 2026):**
   - Offloads part of the softmax `exp2` bottleneck from saturated MUFU units to underutilized FMA units via software emulation: Cody-Waite range reduction ($2^x = 2^n \cdot 2^f$) plus a Sollya-optimized degree-3 Horner polynomial approximation ($p_0 = 1.0, p_1 \approx 0.6951, p_2 \approx 0.2276, p_3 \approx 0.0771$) with IEEE 754 exponent shift-and-add.
   - Uses Blackwell 5th-generation Tensor Cores and Tensor Memory (TMEM) with deeper asynchronous software pipelining.
2. **Microscaled FP4 (NVFP4 / MXFP4):**
   - Blackwell 5th-generation Tensor Cores provide native hardware microscaling for NVFP4/MXFP4.

## 3. Verified Measurements & Production Footprint

From `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`:

- **FlashAttention-4 on B200:** Reaches up to **1,605 TFLOPs/s** (**71% hardware utilization**), running **1.3x faster than cuDNN 9.13** and **2.7x faster than Triton-based** implementations.
- **70B Dense Model in MXFP4 on a Single 192 GB HBM3e B200:**
  - Quantized weights occupy ~**35 GB**.
  - Combined with ~**50 GB** KV cache (128K context, 32 concurrent streams), total footprint leaves **>100 GB headroom** on a single 192 GB B200.
  - Sustains ~**2x H100 SXM5 FP8 throughput** at iso-quality on calibration-friendly workloads, though domain-specific fine-tunes can suffer perplexity degradation requiring FP8 fallback.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `boundary_constraint` — asymmetric silicon scaling creates an execution-unit ceiling on MUFU `exp2` and shared-memory bandwidth; offloading `exp2` to FMA and using TMEM pipelining relaxes that unit bottleneck.
- **What the inspected source does not establish:** `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md` is a selected-sections frontier note; it does not list exact perplexity deltas across every domain-specific fine-tune where MXFP4 requires FP8 fallback.

## Source: `research/deep-surveys/fleet-profiling-goodput-and-resilient-serving.md`

# Deep Survey: Zero-Overhead eBPF/Stack Profiling, ML Productivity Goodput, Determinism & Resilient Serving

> **Theme 8 (Wave 2 · Plane 4)** · **Fundamental Limit:** `information`
> **Primary Pinned Sources:**
> - `raw-material/extracted/profinfer-an-ebpf-based-fine-grained-llm-inference-profiler.txt` (`sha256: 03dbc11a22e7` / local index)
> - `raw-material/extracted/xprof-an-open-scalable-and-extensible-profiling-system-for-the-m.txt` (`sha256: b793ab86c219`)
> - `raw-material/extracted/machine-learning-fleet-efficiency-improving-tpu-systems-at-scale.txt` (`sha256: 7a60f46b29cd`)
> - `raw-material/extracted/raidserve-high-performance-resilient-serving.txt` (`sha256: 59727876d678`)
> - `raw-material/extracted/hawkeye-reproducing-gpu-level-non-determinism.txt` (`sha256: a9ebd0fe3164`)
> - `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`

---

## 1. The First-Principles Bottleneck: Measurement Blind Spots, Utilization Illusions & Silent Drift

Operating thousands of accelerators for training and LLM serving fails when teams lack accurate, low-overhead **information** about what the hardware is actually doing:
1. **The Utilization Illusion:** Traditional HPC utilization metrics (duty cycle, SM occupancy) can read 80%+ while actual **useful ML progress** collapses due to stragglers, recompilations, checkpoint rollbacks, idle host input pipelines, or redundant KV recomputation after a fault.
2. **Profiling Observer Effect:** Heavyweight trace profilers perturb the very sub-millisecond LLM serving latencies they try to measure, so teams turn them off in production and fly blind.
3. **Silent GPU Non-Determinism & Fault Fragility:** IEEE-754 floating-point non-associativity combined with dynamic batching makes greedy decoding drift across requests, undermining RLVR training-inference alignment and verifiable AI auditing. Meanwhile, tight Tensor Parallelism (TP) coupling means a single GPU failure halts the whole replica and forces costly KV-cache recomputation.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 ProfInfer & XProf: Cross-Stack Observability (`profinfer-...txt`, `xprof-...txt`)
- **`ProfInfer`** (Zou, Roy, Chen et al.): Uses **eBPF** to attach fine-grained, low-overhead probes across host runtime and GPU inference boundaries without modifying application logic or distorting serving tail latency.
- **`XProf`** (Hundt, Kumar, Baiocchi Paredes et al., Google): Open, scalable, extensible profiler for the OpenXLA ecosystem providing a unified host (CPU) + device (TPU/GPU) view and automated optimization recommendations across thousands of accelerators.

### 2.2 ML Productivity Goodput (`machine-learning-fleet-efficiency-...txt`)
Wongpanich, Oguntebi, Kumar, Janapa Reddi et al. (Google) analyze production TPU fleets at warehouse scale:
- Exposes critical blind spots in conventional hardware utilization metrics and introduces **ML Productivity Goodput**, decomposing fleet losses across the full stack (hardware, model architecture, data pipelines, frameworks, compilers, and cluster schedulers).

### 2.3 Hawkeye: Bit-Exact GPU-to-CPU Arithmetic Reproduction (`hawkeye-...txt`)
Badash, Boneh, Komargodski, Srivastava present **Hawkeye**:
- Uses a systematic probe suite to characterize NVIDIA Tensor Core rounding direction, subnormal handling, and non-associative accumulation order.
- Enables anyone to **re-execute GPU matrix multiplications bit-for-bit on a CPU** without precision loss or heavy prover overhead — turning opaque GPU non-determinism into verifiable arithmetic.

### 2.4 RaidServe: Fault-Tolerant Tensor-Parallel Serving (`raidserve-...txt`)
Xu, Xie, Gandhi, Kozyrakis break TP fragility:
- Sustains serving under irregular GPU availability and single-GPU failures without halting execution, triggering full KV-cache recomputation, or leaving long-term compute/memory imbalance.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Proves GPU Tensor Core accumulation order can be reverse-engineered and reproduced bit-exact on CPUs (`Hawkeye`), and designs fault-tolerant TP serving (`RaidServe`) and eBPF serving profilers (`ProfInfer`).
- **Industrial Labs:** Google (`XProf`, `ML Fleet Efficiency`) shifts warehouse-scale operations from raw utilization to full-stack **ML Productivity Goodput**; Thinking Machines and vLLM pursue batch-invariant kernels on H100+.
- **Industry Production Reality:** Full-stack goodput accounting and eBPF tracing pay for themselves immediately at fleet sca

## Source: `research/deep-surveys/gpu-non-determinism-batch-invariance.md`

# Deep Survey: GPU Non-Determinism, Floating-Point Non-Associativity & Batch Invariance

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` (SHA-256: `8d5bf46ce0ab11a634f44cf41556475c8325e3747ff463df3aed45a08fdcadcb`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - Catching Misreporting About ML Hardware (Dec 2025): https://nacicankaya.substack.com/p/catching-misreporting-about-ml-hardware
  - Deterministic Decoding in Transformer Models (Feb 2026): https://medium.com/@gwrx2005/deterministic-decoding-in-transformer-models-challenges-and-solutions-3ede45b3d039

---

## 1. Problem Framing: Why Temperature-0 Greedy Decoding Still Drifts

Even at temperature 0 (greedy decoding), LLM serving outputs vary across identical requests. As documented in `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`, this drift is not a random number generator bug—it arises from **IEEE-754 floating-point non-associativity** ($(a + b) + c \neq a + (b + c)$) interacting with **dynamic continuous batching**, which changes reduction/accumulation order and MoE token-capacity routing depending on which other requests happen to be in the same batch.

## 2. Same-Method Bitwise Determinism vs. Batch Invariance

From `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`:

- **Same-method bitwise determinism:** Modern GPU kernels often produce bitwise-identical outputs when the exact batch size and production kernel execution path are held fixed.
- **Batch-neighborhood drift:** Under dynamic continuous batching, a request's batch neighborhood changes from run to run, altering parallel reduction trees and top-$k$ logprobs enough to flip greedy token choices.

## 3. Throughput vs. Batch-Invariance Tradeoff

From `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`:

- Enforcing **batch-invariant kernels** (as pursued by Thinking Machines and vLLM batch-invariant modes on H100+) requires **fixed reduction topologies** and **deterministic MoE token sorting**.
- This trades away peak dynamic packing throughput in exchange for **reproducible auditing**, **RLVR training-inference alignment**, and **governance verification**.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `boundary_constraint` — IEEE-754 finite-precision arithmetic is inherently non-associative, so any system that varies parallel summation order across batch sizes cannot guarantee bitwise invariance without constraining the reduction topology.
- **What the inspected source does not establish:** `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md` is a selected-sections frontier note; it does not report exact tokens/sec throughput penalties across every model size or batch-invariant kernel implementation.

## Source: `research/deep-surveys/megakernel-dsl-and-compiler-autotuning.md`

# Deep Survey: Dynamic Megakernel Compilation, Symbolic ML DSLs & Fleet Compiler Autotuning

> **Theme 2 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/event-tensor-a-unified-abstraction-for-compiling-dynamic-megaker.txt` (`sha256: d1e92e08f26e`)
> - `raw-material/extracted/wave-a-symbolic-python-dsl-and-compiler-for-high-performance-mac.txt` (`sha256: da02fa37f730`)
> - `raw-material/extracted/catwild-compiler-autotuning-for-tpu-workloads-in-the-wild.txt` (`sha256: 6e01e7dcdd16`)

---

## 1. The First-Principles Bottleneck: Launch Barriers, Addressing Complexity & Static Cost Models

Traditional ML compilers lower a model graph into a sequence of discrete kernels (RMSNorm → QKV projection → RoPE → Attention → O-proj → MLP). Between every kernel launch, the GPU hits three walls:
1. **Host Dispatch & Grid-Wide Barrier Waiting:** Each kernel launch requires CPU-side command submission and a full grid-level synchronization barrier before the next operator reads its inputs. Even with CUDA Graphs, a barrier forces all Streaming Multiprocessors (SMs) to drain and flush intermediate activations back to HBM/L2.
2. **Hardware Addressing Burden:** Modern matrix cores require intricate thread-to-data swizzling and shared-memory bank-conflict-free layouts. Hand-coding these index expressions is error-prone and non-portable across GPU vendors.
3. **Static Compiler Heuristic Blindness:** Fleet-scale compilers (XLA, Inductor) rely on analytical cost models that cannot capture every interaction among fusion, tiling, register pressure, and memory layout across diverse production workloads.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Event Tensor: Compiling Dynamic Megakernels (`event-tensor-...txt`)
Jin, Hou, Wang, Lai, Jia, Chen et al. introduce **Event Tensor**, a unified compiler abstraction for compiling whole multi-operator subgraphs into a single persistent **dynamic megakernel**:
- Instead of global kernel-to-kernel barriers, every intermediate tensor is paired with fine-grained **producer-consumer synchronization events** at tile granularity.
- As soon as a producer block finishes writing an output tile (e.g., a slice of QKV or RMSNorm), the consumer block starts immediately without waiting for the rest of the grid to finish or bouncing through host launch queues.
- **Why this matters:** Eliminates host launch latency and converts coarse sequential operator boundaries into overlapped on-chip producer-consumer pipelines.

### 2.2 Wave: Symbolic Python DSL & Compiler (`wave-...txt`)
Menon, Zinenko, Verma et al. present **Wave**, a Python-embedded symbolic DSL for authoring matrix-core kernels:
- Kernel authors express tile-level math symbolically (index spaces, constraints, memory scopes) while the Wave compiler automatically synthesizes complex hardware-specific matrix-core address computations, vectorization, and shared-memory layouts.
- Bridges the gap between raw assembly/C++ performance and Python productivity across modern GPU matrix cores.

### 2.3 CATWILD: Compiler Autotuning for TPU Workloads in the Wild (`catwild-...txt`)
Cano, Wang, Burrows, Phothilimthana et al. (Google) deploy fleet-scale compiler autotuning on production TPU workloads:
- Shows that static analytical heuristics leave substantial datacenter capacity on the table because tunable flags (tiling, fusion, layout, rematerialization) interact non-linearly across real workloads.
- Replaces one-size-fits-all static heuristics with empirical autotuning in the wild, capturing real hardware timing feedback instead of approximate analytical cost models.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Formalizes fine-grained tile-level event graphs (`Event Tensor`) and symbolic layout synthesis (`Wave`) so persistent megakernels can be compiled rather than hand-crafted in thousands of lines of CUDA.
- **Industrial Labs:** Google (`CATWILD`) and AMD/NVIDIA compiler teams combine symbolic IRs with empirical fleet autotuning to reclaim wasted accelerator cycles across heterogeneous model families.
- **Industry Production Reality:** Megakernels shine in low-latency, small-batch decode where launch overhead and HBM round-trips dominate; at very large prefill batch sizes where individual GEMMs already saturate all SMs for milliseconds, megakernel register pressure and compilation time can reduce occupancy or hurt cold-start latency. Similarly, autotuning (`CATWILD`) only p

## Source: `research/deep-surveys/moe-serving-tax-and-kv-compression.md`

# Deep Survey: Mixture-of-Experts Serving Tax, Compute-Communication Overlap & Sub-4-Bit / Sparse KV Caches

> **Theme 7 (Wave 2 · Plane 4)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/demystifying-the-mixture-of-experts-serving-tax.txt` (`sha256: bcc3cf1a36cb`)
> - `raw-material/extracted/craft-fine-grained-cost-aware-expert-replication-for-efficient-m.txt` (`sha256: 73f6a9d83d54`)
> - `raw-material/extracted/tokenweave-efficient-compute-communication-overlap-for-distribut.txt` (`sha256: 45356a3cd6d8`)
> - `raw-material/extracted/kitty-accurate-and-efficient-2-bit-kv-cache-quantization-with-dy.txt` (`sha256: 84e6e15d0874`)
> - `raw-material/extracted/skipkv-selective-skipping-of-kv-generation-and-storage-for-effic.txt` (`sha256: c78af8de1435`)
> - `raw-material/extracted/blasst-dynamic-blocked-attention-sparsity-via-softmax-thresholdi.txt` (`sha256: b1af664303df`)
> - `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`

---

## 1. The First-Principles Bottleneck: Sparse FLOPs Do Not Mean Cheap Movement

Frontier LLMs increasingly combine **Mixture-of-Experts (MoE)** layers (huge total parameters, small active FLOPs per token) with **long-context chain-of-thought reasoning** (massive KV caches). Both hit the same physical wall — **data movement and communication stalls**:
1. **The 2–3× MoE Serving Tax:** `Demystifying the Mixture of Experts Serving Tax` proves that MoE models perform **2–3× worse than FLOP-equivalent dense models** because routing skew starves cold experts while overloading hot experts, splits GEMMs into tiny low-utilization matrices, and incurs heavy all-to-all communication.
2. **Low-Batch Tensor-Parallel Communication Tax:** `TokenWeave` notes that tensor-parallel communication introduces **~20% overhead even over NVLink**, and prior overlap methods stay disabled by default in vLLM/SGLang/TensorRT-LLM because low-latency iterations process too few tokens to hide coarse communication chunks.
3. **Linear KV-Cache Bandwidth Wall:** Long reasoning chains grow the KV cache linearly per step; naive 2-bit KV quantization collapses reasoning accuracy, and unstable token-wise eviction degrades chain-of-thought quality.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 MoE Serving Tax & Cost-Aware Replication (`demystifying-...txt`, `craft-...txt`)
- **`Demystifying the MoE Serving Tax`** (Patel, Lee, Iwasaki, Krishnamurthy): Decomposes the 2–3× MoE tax across architecture, inference phase (prefill vs decode), and parallelism strategy (TP vs EP), showing exactly where memory bandwidth, kernel launch fragmentation, and all-to-all sync dominate.
- **`CRAFT`** (Zhao, Cai, Song, Vijaykumar et al.): Performs **fine-grained cost-aware expert replication**, replicating only the hottest experts where load-balancing speedup outweighs replication memory and transfer cost.

### 2.2 TokenWeave: Fine-Grained Compute-Communication Overlap (`tokenweave-...txt`)
Gond, Kwatra, Ramjee design **TokenWeave** to make compute-communication overlap practical even at low-latency serving batch sizes, hiding NVLink all-reduce latency inside fine-grained token-level compute pipelines so overlap can actually be enabled in production serving.

### 2.3 Sub-4-Bit & Sparse KV Systems (`kitty-...txt`, `skipkv-...txt`, `blasst-...txt`)
- **`Kitty`** (Xia, Wu, Li, Song et al.): Achieves near-2-bit KV cache memory with near-zero reasoning accuracy drop via **Dynamic Channel-wise Precision Boost** — ranking Key-cache channels by sensitivity and promoting only a small sensitive fraction to 4-bit while co-designing GPU memory layouts for mixed 2-bit/4-bit reads.
- **`SkipKV`** (Tian, Azizi, Pedram, Kundu et al.): Shows that naive token-wise KV eviction fails on CoT reasoning due to unstable attention scores, and instead **selectively skips KV generation and storage** cleanly during verbose reasoning.
- **`BLASST`** (Yuan, Shinn, Han, Mao et al.): Drop-in **Dynamic Blocked Attention Sparsity** that skips low-contribution attention blocks using a single fixed scalar softmax threshold with zero retraining.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Quantifies the 2–3× MoE serving tax and proves that channel-sensitive mixed-precision KV (`Kitty`), selective KV skipping (`SkipKV`), and thresholded block sparsity (`BLASST`) break the linear KV wall without retraining.
- **Industrial Labs:** SGLang's Wide-EP DeepSeek-V3 deployment (96×H100) reaches **
