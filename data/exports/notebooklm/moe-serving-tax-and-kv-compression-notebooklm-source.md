# mlsys-2026-systems-concepts-research — Why can a model that uses fewer math steps per word still run two to three times slower?

# Deep Survey: Mixture-of-Experts Serving Tax, Compute-Communication Overlap & Sub-4-Bit / Sparse KV Caches

> **Theme 7 (Wave 2 · Plane 4)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/demystifying-the-mixture-of-experts-serving-tax.txt` (`sha256: bcc3cf1a36cb`)
> - `raw-material/extracted/craft-fine-grained-cost-aware-expert-replication-for-efficient-m.txt` (`sha256: 73f6a9d83d54`)
> - `raw-material/extracted/tokenweave-efficient-compute-communication-overlap-for-distribut.txt` (`sha256: 45356a3cd6d8`)
> - `raw-material/extracted/kitty-accurate-and-efficient-2-bit-kv-cache-quantization-with-dy.txt` (`sha256: 84e6e15d0874`)
> - `raw-material/extracted/skipkv-selective-skipping-of-kv-generation-and-storage-for-effic.txt` (`sha256: c78af8de1435`)
> - `raw-material/extracted/blasst-dynamic-blocked-attention-sparsity-via-softmax-thresholdi.txt` (`sha256: b1af664303df`)
> - `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`

---

## 1. The First-Principles Bottleneck: Sparse FLOPs Do Not Mean Cheap Movement

Frontier LLMs increasingly combine **Mixture-of-Experts (MoE)** layers (huge total parameters, small active FLOPs per token) with **long-context chain-of-thought reasoning** (massive KV caches). Both hit the same physical wall — **data movement and communication stalls**:
1. **The 2–3× MoE Serving Tax:** `Demystifying the Mixture of Experts Serving Tax` proves that MoE models perform **2–3× worse than FLOP-equivalent dense models** because routing skew starves cold experts while overloading hot experts, splits GEMMs into tiny low-utilization matrices, and incurs heavy all-to-all communication.
2. **Low-Batch Tensor-Parallel Communication Tax:** `TokenWeave` notes that tensor-parallel communication introduces **~20% overhead even over NVLink**, and prior overlap methods stay disabled by default in vLLM/SGLang/TensorRT-LLM because low-latency iterations process too few tokens to hide coarse communication chunks.
3. **Linear KV-Cache Bandwidth Wall:** Long reasoning chains grow the KV cache linearly per step; naive 2-bit KV quantization collapses reasoning accuracy, and unstable token-wise eviction degrades chain-of-thought quality.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 MoE Serving Tax & Cost-Aware Replication (`demystifying-...txt`, `craft-...txt`)
- **`Demystifying the MoE Serving Tax`** (Patel, Lee, Iwasaki, Krishnamurthy): Decomposes the 2–3× MoE tax across architecture, inference phase (prefill vs decode), and parallelism strategy (TP vs EP), showing exactly where memory bandwidth, kernel launch fragmentation, and all-to-all sync dominate.
- **`CRAFT`** (Zhao, Cai, Song, Vijaykumar et al.): Performs **fine-grained cost-aware expert replication**, replicating only the hottest experts where load-balancing speedup outweighs replication memory and transfer cost.

### 2.2 TokenWeave: Fine-Grained Compute-Communication Overlap (`tokenweave-...txt`)
Gond, Kwatra, Ramjee design **TokenWeave** to make compute-communication overlap practical even at low-latency serving batch sizes, hiding NVLink all-reduce latency inside fine-grained token-level compute pipelines so overlap can actually be enabled in production serving.

### 2.3 Sub-4-Bit & Sparse KV Systems (`kitty-...txt`, `skipkv-...txt`, `blasst-...txt`)
- **`Kitty`** (Xia, Wu, Li, Song et al.): Achieves near-2-bit KV cache memory with near-zero reasoning accuracy drop via **Dynamic Channel-wise Precision Boost** — ranking Key-cache channels by sensitivity and promoting only a small sensitive fraction to 4-bit while co-designing GPU memory layouts for mixed 2-bit/4-bit reads.
- **`SkipKV`** (Tian, Azizi, Pedram, Kundu et al.): Shows that naive token-wise KV eviction fails on CoT reasoning due to unstable attention scores, and instead **selectively skips KV generation and storage** cleanly during verbose reasoning.
- **`BLASST`** (Yuan, Shinn, Han, Mao et al.): Drop-in **Dynamic Blocked Attention Sparsity** that skips low-contribution attention blocks using a single fixed scalar softmax threshold with zero retraining.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Quantifies the 2–3× MoE serving tax and proves that channel-sensitive mixed-precision KV (`Kitty`), selective KV skipping (`SkipKV`), and thresholded block sparsity (`BLASST`) break the linear KV wall without retraining.
- **Industrial Labs:** SGLang's Wide-EP DeepSeek-V3 deployment (96×H100) reaches **52.3K input and 22.3K output tok/s per node (~5× naive TP)** by combining DeepEP, DeepGEMM, EPLB, DP Attention, and Two-Batch Overlap.
- **Industry Production Reality:** MoE serving only beats dense models in cost-per-token at sufficient concurrency to amortize expert weight loads and all-to-all traffic; at tiny batch sizes or under unmitigated routing skew, dense models still win on latency and simplicity.

---

# Why can a model that uses fewer math steps per word still run two to three times slower?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** specialist, crowd, shuffle, notes, trim

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do specialist-routing models run two to three times slower than equal-math dense models, and how do replication, overlap, and compact memory notes close that gap?

Sending each word to only a few specialist tables cuts math steps, yet it creates a heavy traffic jam. Popular specialists get a huge crowd while quiet ones sit empty, and every step must shuffle data across chips. At the same time, long thinking chains pile up memory notes that clog reading bandwidth unless you trim or shrink them smartly. This flips when you copy hot specialists, overlap the shuffle with math, and protect only the most sensitive memory channels.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Demystifying the MoE Serving Tax quantifies the 2-3x slowdown vs FLOP-equivalent dense models; CRAFT adds cost-aware hot-expert replication; TokenWeave enables low-batch compute-communication overlap; Kitty (dynamic 2-bit/4-bit channels), SkipKV, and BLASST compress or skip KV memory.
2. **Why it helps:** Replicating hot experts removes routing skew stalls, fine-grained overlap hides NVLink all-reduce latency inside token math, and channel-sensitive KV compression or block skipping slashes HBM bytes read per reasoning token.
3. **Why that matters:** Directly eliminates communication stalls, fragmented small-GEMM underutilization, and linear KV-cache bandwidth growth that make sparse MoE and reasoning serving 2-3x slower than nominal FLOPs predict.
4. **Simple picture:** A clinic hires 64 doctors so each patient only sees 2, yet 40% of patients line up at one cardiologist while hallways jam with people walking between wings.
5. **What would disprove it:** If token routing across experts were perfectly uniform, inter-GPU all-to-all communication took zero time, and KV-cache reads never saturated HBM bandwidth, MoE models would match FLOP-equivalent dense latency without CRAFT, TokenWeave, or Kitty.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A call center routes questions to specialized agents, but one billing desk gets flooded while other desks sit idle, and transferring callers wastes half the call.
- **Where the analogy breaks:** Call center transfers do not shrink matrix-multiply efficiency; on a GPU, splitting a batch across 64 experts turns one large Tensor-Core-friendly matrix multiply into dozens of tiny, low-utilization kernels.
- **Boundary / counterexample:** At very small batch sizes, MoE still loads large expert weights for few tokens, and uniform 2-bit KV compression without dynamic channel protection collapses long-context reasoning accuracy.
- **Transfer puzzle:** A university splits its library into 32 specialized reading rooms so students only visit 2 rooms per essay. However, 60% of essays need the History room, and students must haul a growing stack of photocopies between buildings. *Which two bottlenecks explain why essays take longer than in one central library, and what targeted fixes solve them without duplicating all 32 rooms?*
  - *Strong answer:* Identifies skewed History-room congestion (hot expert) and growing photocopy hauling (KV movement); proposes duplicating only the History shelf (CRAFT) and summarizing/compressing notes while keeping key citations intact (Kitty/SkipKV).
  - *Common misconception:* Recommends opening 64 more rooms to lower per-room reading work.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **MoE Serving Tax (2-3x)** (extra latency from hot-specialist crowds, tiny matrix splits, and cross-chip shuffles), **Cost-Aware Expert Replication (CRAFT)** (copying only the busiest specialists onto extra chips when the speedup beats memory cost), **Fine-Grained Overlap (TokenWeave)** (hiding cross-chip data shuffles inside small token math steps), **Dynamic Channel-Wise Precision Boost (Kitty)** (shrinking most memory notes to 2 bits while keeping sensitive channels at 4 bits)
- **Source:** `research/deep-surveys/moe-serving-tax-and-kv-compression.md` (SHA-256: `eb8df3ec9d3595c2…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/moe-serving-tax-and-kv-compression.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
