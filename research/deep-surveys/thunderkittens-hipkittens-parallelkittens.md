# Deep Survey: ThunderKittens, HipKittens & ParallelKittens Overlap Regime

- **Domain:** `mlsys-2026-systems-concepts-research`
- **Primary Local Source:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` (SHA-256: `fdba001e424b59856d328b0af1587ca22d77183306249dac75118893f9484c99`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - ThunderKittens: https://github.com/HazyResearch/ThunderKittens
  - HipKittens: https://github.com/HazyResearch/HipKittens
  - ParallelKittens (Nov 2025 / MLSys 2026): https://www.alphaxiv.org/abs/2511.13940

---

## 1. Problem Framing: Cross-Vendor Kernels & Compute-Communication Overlap

In large distributed LLM workloads, collective communication can consume over half of total execution time. Meanwhile, kernel authors face steep engineering costs across NVIDIA Blackwell (MXFP8, NVFP4) and AMD CDNA3/CDNA4 architectures.

## 2. Core Design Changes

From `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`:

1. **Tile-Centric Minimalism (ThunderKittens 2.0 & HipKittens):**
   - ThunderKittens 2.0 (Jan 2026) supports Blackwell GPUs with MXFP8 and NVFP4 precision and is used in production by teams including Together AI, Jump Trading, and Cursor.
   - HipKittens targets AMD CDNA3 and CDNA4 (and MI455 Helios by Sept 2026), expressing high-performance AMD attention forward kernels in ~**500 lines of code**, landing as official backends in AMD AITER (March 2026) and AMD Transformer Engine (June 2026).
2. **Regime-Aware Overlap (ParallelKittens):**
   - Evaluates **Intra-SM overlap** (sharing SMs between compute and communication) versus **Inter-SM overlap** (dedicating separate SMs to communication).

## 3. Verified Measurements (8×H100 BF16 GEMM, `N×N×N/8`, `N=32,768`)

From `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md`:

- **GEMM + Reduce-Scatter (RS):**
  - No Overlap: **510.1 TFLOP/s**
  - Intra-SM Overlap: **743.7 TFLOP/s** (Intra-SM wins)
  - Inter-SM Overlap: **618.1 TFLOP/s**
- **GEMM + All-Reduce (AR):**
  - No Overlap: **450.9 TFLOP/s**
  - Intra-SM Overlap: **172.3 TFLOP/s** (catastrophic regression)
  - Inter-SM Overlap: **623.9 TFLOP/s** (Inter-SM wins)

Neither Intra-SM nor Inter-SM overlap wins universally; choosing the wrong overlap regime for All-Reduce drops throughput from 450.9 TFLOP/s down to 172.3 TFLOP/s.

## 4. Fundamental Limit & Evidence Boundaries

- **Fundamental Limit:** `waiting_or_movement` — overlapping communication with compute hides network wait time, but sharing SMs on heavy two-phase collectives (All-Reduce) causes resource contention that stalls compute worse than no overlap at all.
- **What the inspected source does not establish:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` is a selected-sections frontier note; it reports `N=32,768` on 8×H100 and does not exhaustively sweep all message sizes, NVLink vs. RoCE topologies, or Blackwell B200 numbers for ParallelKittens.
