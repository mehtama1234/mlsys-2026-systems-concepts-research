# mlsys-2026-systems-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 8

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

## Source: `research/deep-surveys/pragmatic-inference-disaggregation.md`

# Deep Survey: Pragmatic Prefill-Decode Disaggregation, Superchip Rotary Scheduling & Cold Starts

> **Theme 5 (Wave 2 · Plane 4)** · **Fundamental Limit:** `boundary_constraint`
> **Primary Pinned Sources:**
> - `raw-material/extracted/beyond-the-buzz-a-pragmatic-take-on-inference-disaggregation.txt` (`sha256: a2ac788f2597`)
> - `raw-material/extracted/triinfer-hybrid-epd-disaggregation-for-efficient-multimodal-larg.txt` (`sha256: 0028c8d4be80`)
> - `raw-material/extracted/superinfer-slo-aware-rotary-scheduling-and-memory-management-for.txt` (`sha256: 07fd64f9316f`)
> - `raw-material/extracted/breaking-the-ice-analyzing-cold-start-latency-in-vllm.txt` (`sha256: a945bcd6ef77`)
> - `raw-material/frontier-sources/pd-disaggregation-vs-multiplexing-reality.md`

---

## 1. The First-Principles Bottleneck: Conflicting SLO Boundaries, KV Transfer & Cold-Start Walls

Production LLM serving must simultaneously satisfy two opposing Service Level Objectives (SLOs):
- **Time-to-First-Token (TTFT):** Governed by compute-bound prompt **prefill** (and vision encoding for multimodal models).
- **Time-Between-Tokens (TBT):** Governed by memory-bandwidth-bound autoregressive **decode**.

When prefill and decode share the same GPU (colocation), long prefills preempt ongoing decodes and cause TBT spikes. Splitting them onto separate GPU pools (**Prefill-Decode Disaggregation**) removes compute interference — but introduces three hard **boundary constraints**:
1. **Stranded Capacity Under Traffic Drift:** A static ratio of prefill-to-decode GPUs strands hardware whenever the workload's input-to-output token ratio shifts (e.g., long-context RAG vs long-chain reasoning).
2. **KV-Cache Transfer Ceiling:** Moving gigabytes of computed KV states across nodes over RDMA/NVLink consumes network bandwidth and adds transfer tail latency.
3. **Cold-Start Autoscaling Wall:** Spinning up fresh serving replicas to absorb bursts is throttled by weight loading, `torch.compile`, and CUDA graph capture.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Beyond the Buzz: A Pragmatic Take on Inference Disaggregation (`beyond-the-buzz-...txt`)
Mitra, Borkar, Darvish Rouhani et al. present a systematic at-scale study of disaggregated inference:
- Maps the **throughput-interactivity Pareto frontier** across model sizes, context lengths, and hardware interconnects.
- Proves that disaggregation is **not** a free lunch: its advantage depends sharply on the balance between interference cost under colocation, KV-transfer bandwidth, and coordination/search-space complexity across multi-node pools.

### 2.2 TriInfer: Hybrid EPD Disaggregation for Multimodal LLMs (`triinfer-...txt`)
Dong, Liu, Li et al. extend disaggregation to Multimodal LLMs (MLLMs) with **Hybrid Encode-Prefill-Decode (EPD) Disaggregation**:
- Vision encoders have distinct compute/memory profiles from text prefill and decode; coupling them causes severe resource underutilization and SLO violations.
- Dynamically schedules encode, prefill, and decode across hybrid pools (echoing vLLM's Dec 2025 EPD architecture).

### 2.3 SuperInfer: SLO-Aware Rotary Scheduling on Superchips (`superinfer-...txt`)
Yu, Hu, Lin, Zhang target coherent CPU-GPU **Superchips** (e.g., Grace-Hopper / Grace-Blackwell):
- When high request rates exhaust GPU HBM KV capacity, standard servers suffer severe **head-of-line (HOL) blocking**, and PCIe offloading is too slow to preserve tight TTFT and TBT SLOs.
- Exploits high-bandwidth coherent chip-to-chip interconnects with **SLO-aware rotary scheduling**, rotating active KV contexts cleanly without stalling in-flight tokens.

### 2.4 Breaking the Ice: Analyzing Cold Start Latency in vLLM (`breaking-the-ice-...txt`)
Kabakibo, Trivedi, Wang present the first systematic breakdown of **vLLM cold-start latency** (including the V1 API and `torch.compile`):
- Demonstrates that modern engine optimizations aimed at steady-state throughput (`torch.compile`, CUDA graph capture, weight deserialization) heavily inflate cold-start times, creating a direct tension with elastic autoscaling.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Quantifies the exact Pareto crossover between colocated chunked prefill, P/D disaggregation, EPD hybrid scheduling, and superchip rotary KV management.
- **Industrial Labs:** Production engines (vLLM V1 with NIXL/UCX, SGLang v0.5.21+ on Mooncake/Mori) are converging on **elastic role switching** (draining workers between P and D roles) and **SM-split 

## Source: `research/deep-surveys/speculative-decoding-reality-and-diffusion.md`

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
- 

## Source: `research/deep-surveys/sram-dataflow-and-block-numerics.md`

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
- 
