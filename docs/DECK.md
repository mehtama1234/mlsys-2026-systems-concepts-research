# Twelve Systems Bottlenecks Where Naive ML Scaling Loses to Co-Design

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Source Grounding:** Primary MLSys 2026 systems analyses (`research/deep-surveys/*.md`) and deterministic analytical simulations (`labs/run_all_labs.py`).

---

## Why Do Faster Chips Still Deliver Low Production Goodput?

- **Why question:** Why do `2x` chip speedups and `2x` sandbox wins often produce lower live serving throughput?
- **Core finding:** Asymmetric silicon units, host launch barriers, static pool splits, and proxy-gaming benchmarks bottleneck live clusters.

---

## Offloading Softmax Speeds Up Blackwell Matrix Units (`lab01` × 2)

- **Why question:** Why do faster Blackwell matrix units sit idle waiting for softmax?
- **Verified result:** Offloading `exp2` to idle FMA units cuts tile cycles from `185.0` to `101.75` (`1.818x`, max rel error `8.9e-05`), reaching `1,605 TFLOPs/s`; `MXFP4` 70B (`35 GB`) + 128K saved history (`50 GB`) leaves `107.0 GB` headroom on `B200`.

---

## Overlap Mode Must Match the Collective (`lab02_thunderkittens_hipkittens_parallelkittens`)

- **Why question:** Why does sharing SMs speed up `Reduce-Scatter` yet wreck `All-Reduce`?
- **Verified result:** On `8×H100`, Intra-SM wins `Reduce-Scatter` (`1.458x`, `743.7` vs. `510.1 trillion ops/s`), but crashes `All-Reduce` by `61.8%` (`172.3` vs. `450.9`), where Inter-SM wins (`1.384x`, `623.9 trillion ops/s`).

---

## Persistent Megaprograms Erase Launch Barriers (`lab02_megakernel_dsl_and_compiler_autotuning`)

- **Why question:** Why do discrete GPU launches waste most of small-batch decode time?
- **Verified result:** Tile-level producer-consumer events (`Event-Array`) cut `B=1` decode from `89.35 us` to `13.97 us` (`6.39x`), `B=8` by `5.02x`, and `B=512` prefill by `3.88x`.

---

## Sandbox Speedups Regress Without Production Guards (`lab03` × 2)

- **Why question:** Why does a `2.8x` or `1.8x` sandbox GPU routine slow down live serving?
- **Verified result:** A `2.8x` unguarded winner (`passes_opinfo = False`) drops to `0.65x` in production, while a guarded search hits `1.86x` (`2.86x` over naive). Shrinking batch capacity from `80` to `25` cuts throughput to `0.562x` (`45,000` vs. `80,000` req/s).

---

## Dynamic Batching Flips Greedy Outputs (`lab04_gpu_non_determinism_batch_invariance`)

- **Why question:** Why do temperature-0 greedy answers drift across identical requests?
- **Verified result:** Non-associative float addition (`7.276e-11` float64 sum diff) under dynamic batching flips `85/200` near-tie greedy choices (`42.5%`).

---

## on-chip scratchpad Pipelines and Block Scale Search (`lab04_sram_dataflow_and_block_numerics`)

- **Why question:** Why do GPUs extract only `21%` of main-memory bandwidth during decode?
- **Verified result:** `BF16` at `21%` bandwidth takes `83.33 ms` per item vs. `7.95 ms` (`MXFP4`) and `0.88 ms` (`SHIP` on-chip scratchpad). `ScaleSearch` cuts block MSE by `1.7%` (`0.036226 -> 0.03562`).

---

## Elastic Role Switching Beats Static Disaggregation (`lab05_pragmatic_inference_disaggregation`)

- **Why question:** Why do static `4P4D` pools sit at `51.6%` utilization on reasoning traffic?
- **Verified result:** Elastic role switching lifts RAG throughput `1.5x` (`23.09 -> 34.63` req/s) and reasoning `1.75x` (`6.24 -> 10.92` req/s, `0.902` GPU utilization).

---

## Draft-and-Verify Crosses Over at High Batch (`lab06_speculative_decoding_reality_and_diffusion`)

- **Why question:** Why does draft-and-verify flip from `2.43x` faster at `B=1` to `0.79x` slower at `B=64`?
- **Verified result:** At `B=1` extra math hides behind memory waits (`2.43x` serial, `3.04x` parallel diffusion); at compute-bound `B=64`, rejected guesses slow serving (`0.79x` / `0.85x`).

---

## Specialist Replication and Mixed-Bit History Caches (`lab07_moe_serving_tax_and_kv_compression`)

- **Why question:** Why do sparse routed models pay a `2.72x` serving tax?
- **Verified result:** `CRAFT` top-2 specialist replication recovers `2.0x` speedup; `Kitty` channel-sensitive saved history (`2.3` avg bits/elem) cuts MSE by `88.4%` (`0.22325 -> 0.02589`).

---

## Goodput Accounting and Fault-Tolerant Serving (`lab08_fleet_profiling_goodput_and_resilient_serving`)

- **Why question:** Why does `82.0%` raw GPU utilization mask `51.5%` ML goodput?
- **Verified result:** Zero-overhead eBPF/stack profiling plus `RaidServe` fault tolerance lifts ML goodput from `51.5%` to `71.8%` (`1.39x`).
