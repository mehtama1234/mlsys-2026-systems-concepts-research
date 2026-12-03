# NVIDIA Blackwell Asymmetric Scaling, TMEM, NVFP4 & FlashAttention-4 (2025–2026)

- **Primary URLs:**
  - https://tridao.me/blog/2026/flash4/ (March 5, 2026)
  - https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/ (June 24, 2025)
  - https://arxiv.org/html/2512.02189v3 (Microbenchmarking NVIDIA's Blackwell Architecture, March 2026)
- **Lens:** Industrial Research Lab & Silicon Architecture (Plane 1)

## Verified Facts & Numbers
1. **Asymmetric Hardware Scaling on Blackwell (B200):** Tensor Core matrix-multiply throughput scales substantially faster than non-matmul functional units such as shared-memory bandwidth and Multi-Function Units (MUFU) for exponentials (`exp2`).
2. **FlashAttention-4 Co-Design (Zadouri, Hoehnerbach, Shah, Thakkar, Dao, MLSys 2026):**
   - Reaches up to **1,605 TFLOPs/s** on NVIDIA B200 (**71% hardware utilization**), running **1.3x faster than cuDNN 9.13** and **2.7x faster than Triton-based** implementations.
   - Offloads part of the softmax `exp2` bottleneck from MUFU to underutilized FMA units via software emulation: Cody-Waite range reduction (`2^x = 2^n * 2^f`) plus Sollya-optimized degree-3 Horner polynomial approximation (`p0 = 1.0, p1 ≈ 0.6951, p2 ≈ 0.2276, p3 ≈ 0.0771`) with IEEE 754 exponent shift-and-add.
   - Uses Blackwell 5th-generation Tensor Cores and Tensor Memory (TMEM) with deeper asynchronous software pipelining.
3. **Microscaled FP4 (NVFP4 / MXFP4) in Production:**
   - Blackwell 5th-generation Tensor Cores provide native hardware microscaling for NVFP4/MXFP4.
   - A 70B dense model quantized to MXFP4 occupies ~35 GB of weight memory; combined with ~50 GB KV cache (128K context, 32 concurrent streams), it fits comfortably on a single 192 GB HBM3e B200 with >100 GB headroom, sustaining ~2x H100 SXM5 FP8 throughput at iso-quality on calibration-friendly workloads, though domain-specific fine-tunes can suffer perplexity degradation requiring FP8 fallback.
