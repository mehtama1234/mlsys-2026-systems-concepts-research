# Deep Survey: Pragmatic Prefill-Decode Disaggregation, Superchip Rotary Scheduling & Cold Starts

> **Theme 5 (Wave 2 · Plane 4)** · **Fundamental Limit:** `boundary_constraint`
> **Primary Pinned Sources:**
> - `raw-material/extracted/beyond-the-buzz-a-pragmatic-take-on-inference-disaggregation.txt` (`sha256: a2ac788f2597`)
> - `raw-material/extracted/triinfer-hybrid-epd-disaggregation-for-efficient-multimodal-larg.txt` (`sha256: 0028c8d4be80`)
> - `raw-material/extracted/superinfer-slo-aware-rotary-scheduling-and-memory-management-for.txt` (`sha256: 07fd64f9316f`)
> - `raw-material/extracted/breaking-the-ice-analyzing-cold-start-latency-in-vllm.txt` (`sha256: a945bcd6ef77`)
> - `raw-material/frontier-sources/pd-disaggregation-vs-multiplexing-reality.md`

---

## 1. The First-Principles Bottleneck: Conflicting SLO Boundaries, KV Transfer & Cold-Start Walls

Production LLM serving must simultaneously satisfy two opposing Service Level Objectives (SLOs):
- **Time-to-First-Token (TTFT):** Governed by compute-bound prompt **prefill** (and vision encoding for multimodal models).
- **Time-Between-Tokens (TBT):** Governed by memory-bandwidth-bound autoregressive **decode**.

When prefill and decode share the same GPU (colocation), long prefills preempt ongoing decodes and cause TBT spikes. Splitting them onto separate GPU pools (**Prefill-Decode Disaggregation**) removes compute interference — but introduces three hard **boundary constraints**:
1. **Stranded Capacity Under Traffic Drift:** A static ratio of prefill-to-decode GPUs strands hardware whenever the workload's input-to-output token ratio shifts (e.g., long-context RAG vs long-chain reasoning).
2. **KV-Cache Transfer Ceiling:** Moving gigabytes of computed KV states across nodes over RDMA/NVLink consumes network bandwidth and adds transfer tail latency.
3. **Cold-Start Autoscaling Wall:** Spinning up fresh serving replicas to absorb bursts is throttled by weight loading, `torch.compile`, and CUDA graph capture.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Beyond the Buzz: A Pragmatic Take on Inference Disaggregation (`beyond-the-buzz-...txt`)
Mitra, Borkar, Darvish Rouhani et al. present a systematic at-scale study of disaggregated inference:
- Maps the **throughput-interactivity Pareto frontier** across model sizes, context lengths, and hardware interconnects.
- Proves that disaggregation is **not** a free lunch: its advantage depends sharply on the balance between interference cost under colocation, KV-transfer bandwidth, and coordination/search-space complexity across multi-node pools.

### 2.2 TriInfer: Hybrid EPD Disaggregation for Multimodal LLMs (`triinfer-...txt`)
Dong, Liu, Li et al. extend disaggregation to Multimodal LLMs (MLLMs) with **Hybrid Encode-Prefill-Decode (EPD) Disaggregation**:
- Vision encoders have distinct compute/memory profiles from text prefill and decode; coupling them causes severe resource underutilization and SLO violations.
- Dynamically schedules encode, prefill, and decode across hybrid pools (echoing vLLM's Dec 2025 EPD architecture).

### 2.3 SuperInfer: SLO-Aware Rotary Scheduling on Superchips (`superinfer-...txt`)
Yu, Hu, Lin, Zhang target coherent CPU-GPU **Superchips** (e.g., Grace-Hopper / Grace-Blackwell):
- When high request rates exhaust GPU HBM KV capacity, standard servers suffer severe **head-of-line (HOL) blocking**, and PCIe offloading is too slow to preserve tight TTFT and TBT SLOs.
- Exploits high-bandwidth coherent chip-to-chip interconnects with **SLO-aware rotary scheduling**, rotating active KV contexts cleanly without stalling in-flight tokens.

### 2.4 Breaking the Ice: Analyzing Cold Start Latency in vLLM (`breaking-the-ice-...txt`)
Kabakibo, Trivedi, Wang present the first systematic breakdown of **vLLM cold-start latency** (including the V1 API and `torch.compile`):
- Demonstrates that modern engine optimizations aimed at steady-state throughput (`torch.compile`, CUDA graph capture, weight deserialization) heavily inflate cold-start times, creating a direct tension with elastic autoscaling.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Quantifies the exact Pareto crossover between colocated chunked prefill, P/D disaggregation, EPD hybrid scheduling, and superchip rotary KV management.
- **Industrial Labs:** Production engines (vLLM V1 with NIXL/UCX, SGLang v0.5.21+ on Mooncake/Mori) are converging on **elastic role switching** (draining workers between P and D roles) and **SM-split PD-multiplexing** to avoid static pool stranding.
- **Industry Production Reality:** Disaggregation wins on long-prompt, strict-TBT multi-node clusters with fast RDMA/NVLink and elastic routing; on small clusters, short-prompt workloads, or rapidly autoscaling serverless pools, colocated chunked prefill (plus fast cold-start snapshots) often delivers higher goodput per dollar.
