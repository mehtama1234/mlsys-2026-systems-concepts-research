# Raw Utilization Hides Wasted Fleet Work Until Goodput, eBPF Tracing, and Fault-Tolerant Serving Measure It

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 8 (Wave 2 · Plane 4)** · **Fundamental Limit:** `information`
- **Primary Pinned Sources:**
  - `raw-material/extracted/profinfer-an-ebpf-based-fine-grained-llm-inference-profiler.txt` (`sha256: 03dbc11a22e7` / local index)
  - `raw-material/extracted/xprof-an-open-scalable-and-extensible-profiling-system-for-the-m.txt` (`sha256: b793ab86c219`)
  - `raw-material/extracted/machine-learning-fleet-efficiency-improving-tpu-systems-at-scale.txt` (`sha256: 7a60f46b29cd`)
  - `raw-material/extracted/raidserve-high-performance-resilient-serving.txt` (`sha256: 59727876d678`)
  - `raw-material/extracted/hawkeye-reproducing-gpu-level-non-determinism.txt` (`sha256: a9ebd0fe3164`)
  - `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`

## Why Can a GPU Fleet Report 82% Utilization While Only 51.5% Produces Useful ML Progress?

Cluster dashboards routinely report 80%+ hardware duty cycle while actual completed ML work lags far behind. Why does high utilization hide wasted capacity? Because traditional counters count straggler waiting, recompilations, checkpoint rollbacks, and post-fault saved history recomputation as "busy" time, while heavyweight profilers distort sub-millisecond serving latency when turned on in production.

## 1. The First-Principles Bottleneck: Measurement Blind Spots, Utilization Illusions, and Silent Drift

Operating thousands of accelerators for training and LLM serving fails when teams lack accurate, low-overhead **information** about what the hardware is actually doing:
1. **The Utilization Illusion:** Traditional HPC utilization metrics (duty cycle, SM occupancy) can read `82.0%` while actual **useful ML goodput** collapses to `51.5%` (`lab08_fleet_profiling_goodput_and_resilient_serving`) due to stragglers, recompilations, checkpoint rollbacks, idle host input pipelines, or redundant saved history recomputation after a fault.
2. **Profiling Observer Effect:** Heavyweight trace profilers perturb the very sub-millisecond LLM serving latencies they try to measure, so teams turn them off in production and fly blind.
3. **Silent GPU Non-Determinism and Fault Fragility:** IEEE-754 floating-point non-associativity (`0.765625` drift between left-to-right and tree sums in `lab08`) combined with dynamic batching makes greedy decoding drift across requests, undermining verified-reward RL training-inference alignment and verifiable AI auditing. Meanwhile, tight parallel-slice coupling means a single GPU failure halts the whole replica and forces costly saved history-cache recomputation.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 ProfInfer and XProf: Cross-Stack Observability
- **`ProfInfer`** (Zou, Roy, Chen et al.): Uses **eBPF** to attach fine-grained, low-overhead probes across host runtime and GPU inference boundaries without modifying application logic or distorting serving tail latency.
- **`XProf`** (Hundt, Kumar, Baiocchi Paredes et al., Google): Open, large-fleet, extensible profiler for the OpenXLA ecosystem providing a unified host (CPU) + device (TPU/GPU) view and automated optimization recommendations across thousands of accelerators.

### 2.2 ML Productivity Goodput
Wongpanich, Oguntebi, Kumar, Janapa Reddi et al. (Google) analyze production TPU fleets at warehouse scale:
- Exposes critical blind spots in conventional hardware utilization metrics and introduces **ML Productivity Goodput**, decomposing fleet losses across the full stack (hardware, model architecture, data pipelines, frameworks, compilers, and cluster schedulers).

### 2.3 Hawkeye: Bit-Exact GPU-to-CPU Arithmetic Reproduction
Badash, Boneh, Komargodski, Srivastava present **Hawkeye**:
- Uses a systematic probe suite to characterize NVIDIA matrix-unit rounding direction, subnormal handling, and non-associative accumulation order.
- Enables anyone to **re-execute GPU matrix multiplications bit-for-bit on a CPU** without precision loss or heavy prover overhead—turning opaque GPU non-determinism into verifiable arithmetic.

### 2.4 RaidServe: Fault-Tolerant Parallel Serving
Xu, Xie, Gandhi, Kozyrakis break parallel-replica fragility:
- Sustains serving under irregular GPU availability and single-GPU failures without halting execution, triggering full saved history-cache recomputation, or leaving long-term compute and memory imbalance. In `lab08`, fleet profiling plus `RaidServe` lifts ML goodput from `51.5%` to `71.8%` (`1.39x`).

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Proves GPU matrix-unit accumulation order can be reverse-engineered and reproduced bit-exact on CPUs (`Hawkeye`), and designs fault-tolerant parallel serving (`RaidServe`) and eBPF serving profilers (`ProfInfer`).
- **Industrial Labs:** Google (`XProf`, `ML Fleet Efficiency`) shifts warehouse-scale operations from raw utilization to full-stack **ML Productivity Goodput**; Thinking Machines and `vLLM` pursue batch-invariant routines on H100+.
- **Industry Production Reality:** Full-stack goodput accounting and eBPF tracing pay for themselves immediately at fleet scale, whereas bit-exact batch-invariant execution carries a dynamic-packing throughput penalty—so operators should enable strict batch invariance selectively for verified-reward RL rollouts, regulated auditing, and reproducibility regressions.
