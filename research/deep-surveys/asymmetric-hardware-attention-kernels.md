# Asymmetric Silicon Scaling Leaves Fast Matrix Units Waiting on Softmax and Interconnects

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 1 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-a.txt` (`sha256: 69fdfd2cff18`)
  - `raw-material/extracted/hipkittens-fast-and-furious-amd-kernels.txt` (`sha256: d1e95bfeaa85`)
  - `raw-material/extracted/parallelkittens-systematic-and-practical-simplification-of-multi.txt` (`sha256: 23623a1f540f`)
  - `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md`
  - `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`

## Why Do Faster Matrix Units Stall on Softmax Exponentials and Multi-GPU Collectives?

For a decade, GPU generations scaled matrix-multiply units at roughly the same pace as on-chip memory bandwidth and special-function units. On NVIDIA Blackwell (`B200` / `GB200`) and multi-GPU clusters, matrix throughput doubles or triples while exponential units and interconnects lag behind. Why do faster matrix units sit idle? Because every attention tile must wait for softmax `exp2` rescaling between matrix multiplies, and every distributed step must wait for network collectives unless math and overlap are co-designed for the slower unit.

## 1. The First-Principles Bottleneck: Asymmetric Hardware Scaling

On Blackwell, **matrix-multiply throughput** outpaces **non-matmul units**—specifically Multi-Function Units (MUFU) that compute `exp2` in softmax, shared-memory bandwidth, and inter-GPU interconnect bandwidth:
- In tiled attention, every attention tile requires an online softmax (`exp2` and row-sum rescaling) between two matrix multiplications ($Q K^T$ and $P V$). On Hopper (`H100`), `FA-3` hid softmax behind matrix multiplies via warp specialization. On Blackwell (`B200`), matrix units finish $Q K^T$ so fast that the MUFU exponential unit becomes the critical path, leaving matrix units idle waiting for softmax outputs.
- Across multiple GPUs, the same asymmetry appears between compute and interconnect: `ParallelKittens` notes that inter-GPU communication can consume over half of total execution time in distributed LLM workloads when matrix FLOPs outpace NVLink bandwidth.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 FA-4: Co-Designing Math and Pipeline for Blackwell
Zadouri, Hoehnerbach, Shah, Thakkar, and Dao redesign tiled attention from first principles for Blackwell's 5th-generation matrix units and **dedicated on-chip matrix memory (TMEM)**:
1. **Software-Emulated `exp2` on Idle FMA Units:** Because MUFU throughput lags matrix throughput, `FA-4` splits exponential work across both hardware MUFU (`EX2`) and underutilized floating-point FMA units. Using classical Cody-Waite range reduction ($2^x = 2^n \cdot 2^f$) and a Sollya-optimized degree-3 Horner polynomial ($p_0 = 1.0, p_1 \approx 0.6951, p_2 \approx 0.2276, p_3 \approx 0.0771$) with IEEE-754 exponent bit shift-and-add, effective exponential throughput rises (`1.818x` pipeline speedup in `lab01_asymmetric_hardware_attention_kernels`, max relative error `8.9e-05`).
2. **Deep Asynchronous TMEM Pipelining:** Uses Blackwell's dedicated TMEM and asynchronous matrix instructions to keep matrix engines fed while softmax and memory transfers run concurrently.
3. **Verified Result:** Reaches up to **1,605 TFLOPs/s** on NVIDIA `B200` (**71% hardware utilization**), running **1.3x faster than cuDNN 9.13** and **2.7x faster than Triton-based** implementations.

### 2.2 HipKittens: Cross-Vendor Tile Primitives for AMD GPUs
Hu et al. challenge the belief that peak AMD CDNA3/CDNA4 speed requires raw hand-written assembly:
- Extends `ThunderKittens`' explicit tile-based programming model (register/shared-memory tiles, asynchronous copy primitives, wave-level scheduling) to AMD HIP/ROCm.
- Implements high-speed attention forward routines in roughly **500 lines of code**, matching or beating vendor assembly baselines and shipping directly into **AMD AITER** and **AMD's attention-network engine**.

### 2.3 ParallelKittens: Systematic Multi-GPU Overlap
Sul, Arora, Spector, and Ré introduce **8 minimal multi-GPU primitives** and a unified template for compute-communication overlap, proving an essential negative result: **neither Intra-SM overlap nor Inter-SM overlap wins universally**.
- Measured on **8×H100 GPUs** for BF16 GEMM (`N×N×N/8`, `N=32,768`):
  - **GEMM + Reduce-Scatter (RS):** No Overlap = `510.1 trillion ops/s`, Intra-SM = **`743.7 trillion ops/s`**, Inter-SM = `618.1 trillion ops/s` (Intra-SM wins by avoiding SM reservation tax).
  - **GEMM + All-Reduce (AR):** No Overlap = `450.9 trillion ops/s`, Intra-SM = **`172.3 trillion ops/s`** (`61.8%` contention regression in `lab01`), Inter-SM = **`623.9 trillion ops/s`** (dedicated communication SMs win decisively).

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Formalizes asymmetric hardware balance ratios ($R_{\text{matmul}} / R_{\text{mufu}}$, $R_{\text{compute}} / R_{\text{comm}}$) and proves that overlap topology (intra-SM vs. inter-SM) depends on the collective.
- **Industrial Labs:** Together AI, NVIDIA, Meta, and AMD adopt tile-centric C++/DSL routines (`FA-4`, `ThunderKittens 2.0`, `HipKittens`) as production backends rather than relying solely on monolithic black-box libraries or naive Triton lowering.
- **Industry Production Reality:** Migrating a serving or training stack to new silicon without re-profiling non-matmul bottlenecks leaves 30–60% of peak FLOPs stranded. However, hand-tuned tile routines carry maintenance cost across chip revisions and require careful numerical verification when software-emulating transcendental functions (`exp2`).
