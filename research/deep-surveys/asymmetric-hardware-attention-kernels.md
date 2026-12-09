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

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Formalizes asymmetric hardware balance ratios (`R_matmul / R_mufu`, `R_compute / R_comm`) and proves that overlap topology (intra-SM vs inter-SM) is collective-dependent.
- **Industrial Labs:** Together AI, NVIDIA, Meta, and AMD adopt tile-centric C++/DSL kernels (FlashAttention-4, ThunderKittens 2.0, HipKittens) as production backends rather than relying solely on monolithic black-box libraries or naive Triton lowering.
- **Industry Production Reality:** Migrating a serving or training stack to new silicon without re-profiling non-matmul bottlenecks leaves 30–60% of peak FLOPs stranded. However, hand-tuned tile kernels carry maintenance cost across chip revisions and require careful numerical verification when software-emulating transcendental functions (`exp2`).
