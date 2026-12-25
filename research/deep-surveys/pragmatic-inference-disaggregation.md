# Static Prefill-Decode Pools Strand GPUs Whenever Traffic Ratios Shift

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 5 (Wave 2 · Plane 4)** · **Fundamental Limit:** `boundary_constraint`
- **Primary Pinned Sources:**
  - `raw-material/extracted/beyond-the-buzz-a-pragmatic-take-on-inference-disaggregation.txt` (`sha256: a2ac788f2597`)
  - `raw-material/extracted/triinfer-hybrid-epd-disaggregation-for-efficient-multimodal-larg.txt` (`sha256: 0028c8d4be80`)
  - `raw-material/extracted/superinfer-slo-aware-rotary-scheduling-and-memory-management-for.txt` (`sha256: 07fd64f9316f`)
  - `raw-material/extracted/breaking-the-ice-analyzing-cold-start-latency-in-vllm.txt` (`sha256: a945bcd6ef77`)
  - `raw-material/frontier-sources/pd-disaggregation-vs-multiplexing-reality.md`

## Why Do Separate Prefill and Decode GPU Pools Waste Half Their Capacity on Reasoning and RAG Workloads?

Splitting prompt prefill and step-by-step decode onto separate GPU pools stops long prompts from stalling active decodes, yet a static `4P4D` split leaves GPUs sitting at `51.6%` utilization on reasoning workloads (`lab05_pragmatic_inference_disaggregation`). Why does disaggregation strand hardware? Because input-to-output length ratios swing sharply between long-context RAG and long-chain reasoning, leaving whichever pool is over-provisioned idle unless roles switch elastically.

## 1. The First-Principles Bottleneck: Conflicting SLO Boundaries, saved history Transfer, and Cold-Start Walls

Production LLM serving must simultaneously satisfy two opposing Service Level Objectives (SLOs):
- **Time-to-First-Item (TTFT):** Governed by compute-bound prompt **prefill** (and vision encoding for multimodal models).
- **Time-Between-Items (TBT):** Governed by memory-bandwidth-bound step-by-step **decode**.

When prefill and decode share the same GPU (colocation), long prefills preempt ongoing decodes and cause TBT spikes. Splitting them onto separate GPU pools (**Prefill-Decode Disaggregation**) removes compute interference—but introduces three hard **boundary constraints**:
1. **Stranded Capacity Under Traffic Drift:** A static ratio of prefill-to-decode GPUs strands hardware whenever the workload's input-to-output ratio shifts (e.g., long-context RAG vs. long-chain reasoning). In `lab05`, elastic role switching lifts RAG throughput `1.5x` (`23.09 -> 34.63` req/s) and reasoning throughput `1.75x` (`6.24 -> 10.92` req/s, raising GPU utilization from `0.516` to `0.902`).
2. **saved history-Cache Transfer Ceiling:** Moving gigabytes of computed saved history states across nodes over RDMA/NVLink consumes network bandwidth and adds transfer tail latency.
3. **Cold-Start Autoscaling Wall:** Spinning up fresh serving replicas to absorb bursts is throttled by weight loading, `torch.compile`, and CUDA graph capture.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Beyond the Buzz: A Pragmatic Take on Inference Disaggregation
Mitra, Borkar, Darvish Rouhani et al. present a systematic at-scale study of disaggregated inference:
- Maps the **throughput-interactivity Pareto frontier** across model sizes, context lengths, and hardware interconnects.
- Proves that disaggregation is **not** a free lunch: its advantage depends sharply on the balance between interference cost under colocation, saved history-transfer bandwidth, and coordination/search-space complexity across multi-node pools.

### 2.2 TriInfer: Hybrid EPD Disaggregation for Multimodal LLMs
Dong, Liu, Li et al. extend disaggregation to Multimodal LLMs (MLLMs) with **Hybrid Encode-Prefill-Decode (EPD) Disaggregation**:
- Vision encoders have distinct compute/memory profiles from text prefill and decode; coupling them causes severe resource underutilization and SLO violations.
- Dynamically schedules encode, prefill, and decode across hybrid pools (echoing `vLLM`'s Dec 2025 EPD architecture).

### 2.3 SuperInfer: SLO-Aware Rotary Scheduling on Superchips
Yu, Hu, Lin, Zhang target coherent CPU-GPU **Superchips** (e.g., Grace-Hopper / Grace-Blackwell):
- When high request rates exhaust GPU main chip memory saved history capacity, standard servers suffer severe **head-of-line (HOL) blocking**, and PCIe offloading is too slow to preserve tight TTFT and TBT SLOs.
- Uses high-bandwidth coherent chip-to-chip interconnects with **SLO-aware rotary scheduling**, rotating active saved history contexts cleanly without stalling in-flight items.

### 2.4 Breaking the Ice: Analyzing Cold Start Latency in `vLLM`
Kabakibo, Trivedi, Wang present the first systematic breakdown of **`vLLM` cold-start latency** (including the V1 API and `torch.compile`):
- Demonstrates that modern engine optimizations aimed at steady-state throughput (`torch.compile`, CUDA graph capture, weight deserialization) heavily inflate cold-start times, creating a direct tension with elastic autoscaling.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Quantifies the exact Pareto crossover between colocated chunked prefill, P/D disaggregation, EPD hybrid scheduling, and superchip rotary saved history management.
- **Industrial Labs:** Production engines (`vLLM` V1 with NIXL/UCX, `SGLang` v0.5.21+ on Mooncake/Mori) are converging on **elastic role switching** (draining workers between P and D roles) and **SM-split PD-multiplexing** to avoid static pool stranding.
- **Industry Production Reality:** Disaggregation wins on long-prompt, strict-TBT multi-node clusters with fast RDMA/NVLink and elastic routing; on small clusters, short-prompt workloads, or rapidly autoscaling serverless pools, colocated chunked prefill (plus fast cold-start snapshots) often delivers higher goodput per dollar.
