# ThunderKittens 2.0, HipKittens & ParallelKittens Ecosystem (2025–2026)

- **Primary URLs:**
  - https://github.com/HazyResearch/ThunderKittens
  - https://github.com/HazyResearch/HipKittens
  - https://www.alphaxiv.org/abs/2511.13940 (ParallelKittens, Nov 2025 / MLSys 2026)
- **Lens:** Academia & Cross-Vendor Kernel Engineering (Plane 1)

## Verified Facts & Numbers
1. **Tile-Centric Minimalism:** ThunderKittens 2.0 (Jan 2026) supports Blackwell GPUs with MXFP8 and NVFP4 precision and is used in production by teams including Together AI, Jump Trading, and Cursor.
2. **Cross-Vendor AMD Adoption (HipKittens):** HipKittens targets AMD CDNA3 and CDNA4 (and MI455 Helios by Sept 2026), writing high-performance AMD attention forward kernels in ~500 lines of code and landing as official backends in AMD AITER (March 2026) and AMD Transformer Engine (June 2026).
3. **Intra-SM vs Inter-SM Compute-Communication Overlap (ParallelKittens):**
   - Communication can consume over half of execution time in large distributed LLM workloads.
   - Neither Intra-SM overlap (sharing SMs between compute and communication) nor Inter-SM overlap (dedicating SMs to communication) wins universally.
   - Measured on **8×H100 GPUs** for BF16 GEMM (`N×N×N/8`, `N=32,768`):
     - **GEMM + Reduce-Scatter (RS):** No Overlap = `510.1 TFLOP/s`, Intra-SM = `743.7 TFLOP/s`, Inter-SM = `618.1 TFLOP/s` (Intra-SM wins).
     - **GEMM + All-Reduce (AR):** No Overlap = `450.9 TFLOP/s`, Intra-SM = `172.3 TFLOP/s`, Inter-SM = `623.9 TFLOP/s` (Inter-SM wins; Intra-SM catastrophically regresses).
