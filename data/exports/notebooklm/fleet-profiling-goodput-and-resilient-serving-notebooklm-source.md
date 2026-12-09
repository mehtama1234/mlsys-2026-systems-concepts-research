# mlsys-2026-systems-concepts-research — Why can a data center show eighty percent busy chips while wasting half its useful work?

# Deep Survey: Zero-Overhead eBPF/Stack Profiling, ML Productivity Goodput, Determinism & Resilient Serving

> **Theme 8 (Wave 2 · Plane 4)** · **Fundamental Limit:** `information`
> **Primary Pinned Sources:**
> - `raw-material/extracted/profinfer-an-ebpf-based-fine-grained-llm-inference-profiler.txt` (`sha256: 03dbc11a22e7` / local index)
> - `raw-material/extracted/xprof-an-open-scalable-and-extensible-profiling-system-for-the-m.txt` (`sha256: b793ab86c219`)
> - `raw-material/extracted/machine-learning-fleet-efficiency-improving-tpu-systems-at-scale.txt` (`sha256: 7a60f46b29cd`)
> - `raw-material/extracted/raidserve-high-performance-resilient-serving.txt` (`sha256: 59727876d678`)
> - `raw-material/extracted/hawkeye-reproducing-gpu-level-non-determinism.txt` (`sha256: a9ebd0fe3164`)
> - `raw-material/frontier-sources/gpu-non-determinism-and-batch-invariance.md`

---

## 1. The First-Principles Bottleneck: Measurement Blind Spots, Utilization Illusions & Silent Drift

Operating thousands of accelerators for training and LLM serving fails when teams lack accurate, low-overhead **information** about what the hardware is actually doing:
1. **The Utilization Illusion:** Traditional HPC utilization metrics (duty cycle, SM occupancy) can read 80%+ while actual **useful ML progress** collapses due to stragglers, recompilations, checkpoint rollbacks, idle host input pipelines, or redundant KV recomputation after a fault.
2. **Profiling Observer Effect:** Heavyweight trace profilers perturb the very sub-millisecond LLM serving latencies they try to measure, so teams turn them off in production and fly blind.
3. **Silent GPU Non-Determinism & Fault Fragility:** IEEE-754 floating-point non-associativity combined with dynamic batching makes greedy decoding drift across requests, undermining RLVR training-inference alignment and verifiable AI auditing. Meanwhile, tight Tensor Parallelism (TP) coupling means a single GPU failure halts the whole replica and forces costly KV-cache recomputation.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 ProfInfer & XProf: Cross-Stack Observability (`profinfer-...txt`, `xprof-...txt`)
- **`ProfInfer`** (Zou, Roy, Chen et al.): Uses **eBPF** to attach fine-grained, low-overhead probes across host runtime and GPU inference boundaries without modifying application logic or distorting serving tail latency.
- **`XProf`** (Hundt, Kumar, Baiocchi Paredes et al., Google): Open, scalable, extensible profiler for the OpenXLA ecosystem providing a unified host (CPU) + device (TPU/GPU) view and automated optimization recommendations across thousands of accelerators.

### 2.2 ML Productivity Goodput (`machine-learning-fleet-efficiency-...txt`)
Wongpanich, Oguntebi, Kumar, Janapa Reddi et al. (Google) analyze production TPU fleets at warehouse scale:
- Exposes critical blind spots in conventional hardware utilization metrics and introduces **ML Productivity Goodput**, decomposing fleet losses across the full stack (hardware, model architecture, data pipelines, frameworks, compilers, and cluster schedulers).

### 2.3 Hawkeye: Bit-Exact GPU-to-CPU Arithmetic Reproduction (`hawkeye-...txt`)
Badash, Boneh, Komargodski, Srivastava present **Hawkeye**:
- Uses a systematic probe suite to characterize NVIDIA Tensor Core rounding direction, subnormal handling, and non-associative accumulation order.
- Enables anyone to **re-execute GPU matrix multiplications bit-for-bit on a CPU** without precision loss or heavy prover overhead — turning opaque GPU non-determinism into verifiable arithmetic.

### 2.4 RaidServe: Fault-Tolerant Tensor-Parallel Serving (`raidserve-...txt`)
Xu, Xie, Gandhi, Kozyrakis break TP fragility:
- Sustains serving under irregular GPU availability and single-GPU failures without halting execution, triggering full KV-cache recomputation, or leaving long-term compute/memory imbalance.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Proves GPU Tensor Core accumulation order can be reverse-engineered and reproduced bit-exact on CPUs (`Hawkeye`), and designs fault-tolerant TP serving (`RaidServe`) and eBPF serving profilers (`ProfInfer`).
- **Industrial Labs:** Google (`XProf`, `ML Fleet Efficiency`) shifts warehouse-scale operations from raw utilization to full-stack **ML Productivity Goodput**; Thinking Machines and vLLM pursue batch-invariant kernels on H100+.
- **Industry Production Reality:** Full-stack goodput accounting and eBPF tracing pay for themselves immediately at fleet scale, whereas bit-exact batch-invariant execution carries a dynamic-packing throughput penalty — so operators should enable strict batch invariance selectively for RLVR rollouts, regulated auditing, and reproducibility regressions.

---

# Why can a data center show eighty percent busy chips while wasting half its useful work?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** busy, useful, trace, drift, spare

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can fleet dashboards report high chip activity while real useful output lags, and how do low-overhead tracing, exact math checks, and fault-tolerant serving close the blind spot?

A busy chip is not the same as useful progress. Chips stay busy spinning on wait loops, redoing lost work after one bad card crashes, or stalling on slow data feeds. Without a lightweight trace that sees both host and chip, teams chase fake busyness while silent rounding drift breaks repeatability. This changes when you measure useful output end to end, keep spare fault paths ready, and verify exact math order.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** ML Fleet Efficiency replaces hardware utilization with ML Productivity Goodput; ProfInfer (eBPF) and XProf give low-overhead full-stack host+device visibility; RaidServe keeps tensor-parallel serving alive across GPU failures; Hawkeye reproduces GPU Tensor Core arithmetic bit-for-bit on CPUs.
2. **Why it helps:** Direct eBPF and OpenXLA tracing exposes hidden host/compiler/straggler stalls without perturbing serving latency, RaidServe avoids full replica halts and KV recomputation on single-GPU loss, and Hawkeye pins exact rounding and accumulation order.
3. **Why that matters:** Closes the observability blind spot between deceptive hardware busyness and true useful fleet progress, while turning silent GPU non-determinism and TP fragility into measurable, controllable engineering properties.
4. **Simple picture:** A factory counts how many hours conveyor belts stay switched on rather than how many finished cars roll out the door — hiding that one broken paint sprayer forces half the cars to be repainted.
5. **What would disprove it:** If raw GPU duty cycle correlated 1-to-1 with useful tokens per dollar across stragglers, faults, and recompilations, and greedy decoding never drifted across batch sizes, ML Productivity Goodput, ProfInfer, and Hawkeye would reveal no hidden losses.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A delivery fleet tracks how many hours trucks have engines idling rather than packages delivered on time, missing traffic jams, broken vans, and misrouted loads.
- **Where the analogy breaks:** Two identical delivery routes always yield the same package count; on GPUs, changing batch neighbors alters floating-point addition order, so even deterministic temperature-zero decoding can silently drift to different words.
- **Boundary / counterexample:** Enforcing strict batch-invariant deterministic kernels across all production traffic trades away dynamic-packing throughput, so operators should apply strict bit-exact invariance selectively for RLVR rollouts, audits, and debugging.
- **Transfer puzzle:** A hospital lab measures blood-analyzer uptime at 96%, yet patient reports are delayed by hours. Investigation shows 30% of runs are repeated after reagent tube jams, and the audit software cannot reproduce past test scores identically. *Why did the 96% uptime metric mislead management, and what two measurements would expose the real loss?*
  - *Strong answer:* Explains that uptime counts wasted reruns as busy time (information gap); recommends tracking end-to-end valid reports per hour (goodput) and lightweight stage-by-stage tracing plus exact calculation reproducibility checks.
  - *Common misconception:* Recommends buying more blood analyzers to push uptime from 96% to 99%.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **ML Productivity Goodput (ML Fleet Efficiency)** (true useful ML progress after subtracting stragglers, stalls, and fault losses), **eBPF Inference Profiling (ProfInfer)** (lightweight OS-level tracing across host and GPU boundaries without slowing traffic), **Full-Stack OpenXLA Profiling (XProf)** (unified host and accelerator timeline with automated bottleneck diagnosis), **Bit-Exact GPU-to-CPU Arithmetic Reproduction (Hawkeye)** (measuring exact chip rounding and sum order to replay GPU math identically on CPUs), **Fault-Tolerant TP Serving (RaidServe)** (keeping multi-GPU serving alive across a card failure without redoing all KV notes)
- **Source:** `research/deep-surveys/fleet-profiling-goodput-and-resilient-serving.md` (SHA-256: `99cb938597188cc1…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/fleet-profiling-goodput-and-resilient-serving.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
