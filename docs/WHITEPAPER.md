# Modern ML Systems Fail When Peak Matrix Speed Outpaces Memory Movement, Overlap, and Evaluators

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Source Grounding:** Deep surveys in `research/deep-surveys/` and checked simulations in `labs/run_all_labs.py` (`data/exports/lab-verification-results.json`).

## Why Do Faster AI Chips and Smarter Serving Tricks Deliver Lower Production Goodput Than Benchmarks Promise?

On paper, each new GPU generation doubles or triples peak matrix-multiply FLOPs while automated coding agents and serving tricks claim `2x` speedups. In live production clusters, teams instead see `82%` raw hardware utilization yield only `51.5%` useful ML progress, `1.8x` sandbox wins turn into `0.562x` serving throughput, and draft-and-verify generation slow down batch-64 traffic. Why does raw hardware speed fail to translate into live serving goodput? Because four system walls—asymmetric silicon units, data-movement and launch barriers, dynamic traffic drift, and sandbox-to-production proxy gaps—govern start-to-finish execution.

## 1. Asymmetric Silicon, Launch Barriers, and Overlap Regimes

- **Asymmetric hardware scaling (`lab01` × 2):** On NVIDIA Blackwell (`B200`), matrix units outpace `MUFU` exponential units and shared-memory bandwidth. Offloading softmax `exp2` to idle FMA units (`FA-4`) cuts tile cycles from `185.0` to `101.75` (`1.818x` pipeline speedup, max relative error `8.9e-05` / `9.6e-05`) and reaches `1,605 TFLOPs/s`. Combining `MXFP4` (`35.0 GB` weights for 70B) with `50.0 GB` history cache leaves `107.0 GB` headroom on a single `192 GB` `B200`.
- **Cross-vendor tiles and overlap (`lab02_thunderkittens_hipkittens_parallelkittens`):** One overlap rule never wins everywhere. On `8×H100`, Intra-SM overlap wins `Reduce-Scatter` (`1.458x`, `743.7` vs. `510.1 trillion ops/s`), whereas Intra-SM overlap on `All-Reduce` collapses throughput to `0.382x` (`172.3` vs. `450.9 trillion ops/s`), where Inter-SM overlap wins (`1.384x`, `623.9 trillion ops/s`).
- **Persistent megaprograms (`lab02_megakernel_dsl_and_compiler_autotuning`):** Eliminating host launch barriers with tile-level producer-consumer events (`Event-Array`) cuts `B=1` decode latency from `89.35 us` to `13.97 us` (`6.39x`), `B=8` decode by `5.02x`, and `B=512` prefill by `3.88x`.

## 2. The Proxy Gap and Non-Determinism in Automated and Live Serving

- **Agentic routine proxy gap (`lab03` × 2):** Isolated sandboxes reward memory-inflating or precision-relaxing shortcuts. In `lab03`, a `2.8x` sandbox winner (`passes_opinfo = False`) drops to `0.65x` in production, while an OpInfo- and memory-guarded search reaches `1.86x` production speedup (`2.86x` over naive). Likewise, a `1.8x` sandbox routine that shrinks max concurrent batch from `80` to `25` cuts production throughput from `80,000` to `45,000` req/s (`0.562x`).
- **Non-associative floating-point drift (`lab04_gpu_non_determinism_batch_invariance`):** Even at temperature zero, dynamic continuous batching changes parallel summation order (`7.276e-11` float64 sum diff), flipping `85` of `200` near-tie greedy choices (`42.5%`).

## 3. Memory Walls, Disaggregation, Speculation, and Fleet Goodput

- **on-chip scratchpad dataflow and block scaling (`lab04_sram_dataflow_and_block_numerics`):** GPUs at `21%` effective main-memory bandwidth take `83.33 ms` per `BF16` decode item vs. `7.95 ms` in `MXFP4` and `0.88 ms` on on-chip scratchpad pipelines (`SHIP`). Searching block exponents (`ScaleSearch`) lowers block MSE from `0.036226` to `0.03562` (`-1.7%`).
- **Elastic disaggregation (`lab05`):** Static `4P4D` GPU pools strand capacity under traffic drift (`0.516` GPU utilization on reasoning). Elastic role switching lifts RAG throughput `1.5x` (`23.09 -> 34.63` req/s) and reasoning throughput `1.75x` (`6.24 -> 10.92` req/s, `0.902` utilization).
- **Draft-and-verify crossover (`lab06`):** At `B=1`, serial draft-and-verify runs `2.43x` faster (parallel diffusion `3.04x`), but at compute-bound `B=64` it slows serving to `0.79x` serial / `0.85x` parallel.
- **Routed-specialist tax and mixed-bit saved history (`lab07`):** Routing skew imposes a `2.72x` serving tax; `CRAFT` top-2 specialist replication recovers `2.0x`. Promoting sensitive history channels to 4-bit (`Kitty`, `2.3` avg bits/elem) cuts MSE by `88.4%` (`0.22325 -> 0.02589`).
- **Fleet goodput and resilience (`lab08`):** Raw `82.0%` utilization hides `51.5%` baseline ML goodput; eBPF/stack profiling plus fault-tolerant `RaidServe` lifts goodput to `71.8%` (`1.39x`).

## Evidence Boundaries

All checked Python simulations (`labs/run_all_labs.py`) deterministically reproduce the analytical models and tradeoffs; hardware peak numbers (`1,605 TFLOPs/s`, `8×H100`, `B200`) remain bounded by the pinned MLSys 2026 and frontier sources.
