# One Overlap Mode Never Wins Everywhere: Intra-SM Beats Reduce-Scatter While Inter-SM Saves All-Reduce

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Course:** MLSys 2026 · Frontier AI Systems
- **Primary Local Source:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` (`SHA-256: fdba001e424b59856d328b0af1587ca22d77183306249dac75118893f9484c99`, `inspection_scope: selected_sections_read`)
- **External Primary References Cited in Source:**
  - ThunderKittens: https://github.com/HazyResearch/ThunderKittens
  - HipKittens: https://github.com/HazyResearch/HipKittens
  - ParallelKittens (Nov 2025 / MLSys 2026): https://www.alphaxiv.org/abs/2511.13940

## Why Does Sharing SMs Between Compute and Communication Win on Reduce-Scatter Yet Collapse by 62% on All-Reduce?

On `8×H100` GPUs, sharing streaming multiprocessors (SMs) between matrix multiplies and `Reduce-Scatter` boosts throughput from `510.1` to `743.7 trillion ops/s` (`1.458x` in `lab02_thunderkittens_hipkittens_parallelkittens`), yet applying that exact same Intra-SM overlap to `All-Reduce` crashes throughput from `450.9` down to `172.3 trillion ops/s` (`0.382x`). Why does the same overlap rule help one collective and wreck another? Because `All-Reduce` is a heavy two-phase collective whose SM resource contention stalls compute worse than running without overlap at all, whereas dedicating separate SMs (`Inter-SM`) lifts `All-Reduce` to `623.9 trillion ops/s`.

## 1. Problem Framing: Cross-Vendor GPU Routines and Compute-Communication Overlap

In large distributed LLM workloads, collective communication can consume over half of total execution time. Meanwhile, authors of low-level GPU routines face steep engineering costs across NVIDIA Blackwell (`MXFP8`, `NVFP4`) and AMD `CDNA3`/`CDNA4` architectures.

## 2. Core Design Changes

1. **Tile-Centric Minimalism (`ThunderKittens 2.0` and `HipKittens`):**
   - `ThunderKittens 2.0` (Jan 2026) supports Blackwell GPUs with `MXFP8` and `NVFP4` precision and is used in production by teams including Together AI, Jump Trading, and Cursor.
   - `HipKittens` targets AMD `CDNA3` and `CDNA4` (and `MI455 Helios` by Sept 2026), expressing high-speed AMD attention forward routines in ~**500 lines of code**, landing as official backends in `AMD AITER` (March 2026) and `AMD's attention-network engine` (June 2026).
2. **Regime-Aware Overlap (`ParallelKittens`):**
   - Evaluates **Intra-SM overlap** (sharing SMs between compute and communication) versus **Inter-SM overlap** (dedicating separate SMs to communication).

## 3. Verified Measurements (`8×H100` BF16 GEMM, `N×N×N/8`, `N=32,768`)

- **GEMM + Reduce-Scatter (RS):**
  - No Overlap: **510.1 trillion ops/s**
  - Intra-SM Overlap: **743.7 trillion ops/s** (Intra-SM wins, `1.458x` in `lab02`)
  - Inter-SM Overlap: **618.1 trillion ops/s**
- **GEMM + All-Reduce (AR):**
  - No Overlap: **450.9 trillion ops/s**
  - Intra-SM Overlap: **172.3 trillion ops/s** (catastrophic contention regression, `0.382x` in `lab02`)
  - Inter-SM Overlap: **623.9 trillion ops/s** (Inter-SM wins, `1.384x` in `lab02`)

Neither Intra-SM nor Inter-SM overlap wins universally; choosing the wrong overlap regime for `All-Reduce` drops throughput from `450.9 trillion ops/s` down to `172.3 trillion ops/s`.

## 4. Fundamental Limit and Evidence Boundaries

- **Fundamental Limit:** `waiting_or_movement` — overlapping communication with compute hides network wait time, but sharing SMs on heavy two-phase collectives (`All-Reduce`) causes resource contention that stalls compute worse than no overlap at all.
- **What the inspected source does not establish:** `raw-material/frontier-sources/thunderkittens-hipkittens-parallelkittens-ecosystem.md` is a selected-sections frontier note; it reports `N=32,768` on `8×H100` and does not exhaustively sweep all message sizes, NVLink vs. RoCE topologies, or Blackwell `B200` numbers for `ParallelKittens`.
