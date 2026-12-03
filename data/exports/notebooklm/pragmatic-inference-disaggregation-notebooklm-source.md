# mlsys-2026-systems-concepts-research — Why can splitting reading and writing onto separate machines still waste hardware?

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

---

# Why can splitting reading and writing onto separate machines still waste hardware?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** reader, writer, notes, idle, startup

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does separating prompt reading from word-by-word writing fix one stall yet create idle machines or slow startups unless the split adapts?

Putting a heavy reader and a steady writer on the same desk causes stalls whenever a long book arrives. Splitting them onto separate desks stops that clash, but the reader must now ship heavy notes across the room. If traffic shifts from long prompts to long answers, fixed desks sit idle while slow startup blocks new helpers. This changes when workers can switch roles fast and ship notes over a fast link.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Beyond the Buzz maps the throughput-interactivity Pareto frontier of P/D disaggregation, TriInfer extends it to Hybrid Encode-Prefill-Decode (EPD) for multimodal models, SuperInfer adds rotary KV scheduling on coherent superchips, and Breaking the Ice profiles vLLM V1 cold-start overhead.
2. **Why it helps:** Separating compute-heavy encoding and prefill from memory-bound decode stops long prompts from preempting active decode tokens, while hybrid role switching and rotary superchip memory prevent stranded pools and head-of-line blocking.
3. **Why that matters:** Resolves conflicting TTFT and TBT service boundaries without wasting GPU pools on static P/D splits or losing autoscaling elasticity to slow torch.compile cold starts.
4. **Simple picture:** A restaurant splits prep cooks from grill cooks so chopping onions never delays steaks, but if dinner orders suddenly switch to salads, fixed grill cooks stand idle unless staff can cross-train.
5. **What would disprove it:** If input-to-output length ratios were permanently fixed, KV-cache transfer took zero time, and spinning up a fresh vLLM worker took under 100 milliseconds, static disaggregation would always dominate colocation and hybrid role switching.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital separates triage nurses from operating rooms so incoming emergencies do not interrupt ongoing surgeries, yet needs cross-trained staff when patient mix shifts suddenly.
- **Where the analogy breaks:** Patients walk between rooms at negligible bandwidth cost; in LLM serving, shipping gigabytes of KV cache across nodes consumes network bandwidth and can add tail latency that exceeds colocated chunked prefill.
- **Boundary / counterexample:** On small clusters, short-prompt workloads, or slow interconnects, colocated chunked prefill often delivers higher goodput per dollar than disaggregated P/D pools.
- **Transfer puzzle:** A customs office splits its 10 officers permanently into 5 bag-scanners and 5 passport-checkers. One morning, a flight arrives with passengers carrying no luggage; another evening, a cargo group arrives with 10 bags each. *What happens to queue delays under the fixed 5-and-5 split, and what operational change fixes both shifts?*
  - *Strong answer:* Predicts severe idle capacity and queue buildup on both days because the fixed split cannot match shifting ratios; proposes dynamic role switching (elastic pooling) with fast handoff.
  - *Common misconception:* Assumes permanent specialization always minimizes wait time regardless of traffic mix.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Prefill-Decode Disaggregation (Beyond the Buzz)** (splitting prompt reading and token writing onto separate GPU pools), **Hybrid EPD Disaggregation (TriInfer)** (separating image encoding, text reading, and text writing across flexible pools), **SLO-Aware Rotary Scheduling (SuperInfer)** (rotating active memory notes cleanly across coherent CPU-GPU links without stalling), **vLLM Cold-Start Latency (Breaking the Ice)** (startup delay from weight loading, compilation, and graph capture during autoscaling)
- **Source:** `research/deep-surveys/pragmatic-inference-disaggregation.md` (SHA-256: `3f4b4f0c6994f154…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/pragmatic-inference-disaggregation.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
