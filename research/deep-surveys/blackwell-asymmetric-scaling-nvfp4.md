# Offloading Softmax to Idle FMA Units and Microscaled FP4 Open Up Blackwell Peak Throughput

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Course:** MLSys 2026 · Frontier AI Systems
- **Primary Local Source:** `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md` (`SHA-256: 2d9d235c6f94e92907ddcbcb6f424d79f01c25e77224f20af4adfbed652d76a5`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - FA-4 (Tri Dao blog, March 5, 2026): https://tridao.me/blog/2026/flash4/
  - NVIDIA NVFP4 Blog (June 24, 2025): https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
  - Microbenchmarking NVIDIA's Blackwell Architecture (March 2026): https://arxiv.org/html/2512.02189v3

## Why Does Blackwell Need Software-Emulated Exponentials and Microscaled 4-Bit Weights to Hit Peak Speed?

On NVIDIA Blackwell (`B200`), matrix-multiply throughput scales far faster than exponential math units (`MUFU`) and shared-memory bandwidth. Why can a 70B dense model run at `1,605 TFLOPs/s` and fit with 128K context on a single 192 GB `B200`? Because offloading softmax `exp2` to idle FMA units removes the exponential bottleneck, while native microscaled 4-bit weights (`NVFP4`/`MXFP4`) shrink the model footprint to `35 GB`.

## 1. Problem Framing: Asymmetric Silicon Scaling on Blackwell (`B200`)

On `B200`, matrix-multiply throughput outpaces non-matmul functional units—specifically shared-memory bandwidth and Multi-Function Units (`MUFU`) that compute `exp2`. As a result, attention routines that were balanced on earlier GPUs stall on softmax `exp2` throughput rather than matrix multiplication.

## 2. Core Algorithmic and Hardware Co-Design Changes

1. **`FA-4` Softmax Offload (Zadouri, Hoehnerbach, Shah, Thakkar, Dao, MLSys 2026):**
   - Offloads part of the softmax `exp2` bottleneck from saturated `MUFU` units to underutilized FMA units via software emulation: Cody-Waite range reduction ($2^x = 2^n \cdot 2^f$) plus a Sollya-optimized degree-3 Horner polynomial ($p_0 = 1.0, p_1 \approx 0.6951, p_2 \approx 0.2276, p_3 \approx 0.0771$) with IEEE-754 exponent shift-and-add (`9.6e-05` max relative error in `lab01_blackwell_asymmetric_scaling_nvfp4`).
   - Uses Blackwell 5th-generation matrix units and dedicated on-chip matrix memory (`TMEM`) with deeper asynchronous software pipelining.
2. **Microscaled FP4 (`NVFP4` / `MXFP4`):**
   - Blackwell 5th-generation matrix units provide native hardware microscaling for `NVFP4`/`MXFP4`.

## 3. Verified Measurements and Production Footprint

- **`FA-4` on `B200`:** Reaches up to **1,605 TFLOPs/s** (**71% hardware utilization**), running **1.3x faster than cuDNN 9.13** and **2.7x faster than Triton-based** implementations.
- **70B Dense Model in `MXFP4` on a Single 192 GB HBM3e `B200`:**
  - Compressed weights occupy ~**35 GB**.
  - Combined with ~**50 GB** history cache (128K context, 32 concurrent streams), total footprint leaves **`107.0 GB` (>100 GB) headroom** on a single 192 GB `B200`.
  - Sustains ~**2x H100 SXM5 FP8 throughput** at matched quality on calibration-friendly workloads, though domain-adapted models can suffer perplexity degradation requiring FP8 fallback.

## 4. Fundamental Limit and Evidence Boundaries

- **Fundamental Limit:** `boundary_constraint` — asymmetric silicon scaling creates an execution-unit ceiling on `MUFU` `exp2` and shared-memory bandwidth; offloading `exp2` to FMA and using `TMEM` pipelining relaxes that unit bottleneck.
- **What the inspected source does not establish:** `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md` is a selected-sections frontier note; it does not list exact perplexity deltas across every domain-adapted model where `MXFP4` requires FP8 fallback.
