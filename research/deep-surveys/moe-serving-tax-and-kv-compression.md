# Routing Skew and Linear saved history Growth Impose a 2.7x Serving Tax Until Selective Replication and Mixed-Bit Caches Intervene

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 7 (Wave 2 · Plane 4)** · **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/demystifying-the-mixture-of-experts-serving-tax.txt` (`sha256: bcc3cf1a36cb`)
  - `raw-material/extracted/craft-fine-grained-cost-aware-expert-replication-for-efficient-m.txt` (`sha256: 73f6a9d83d54`)
  - `raw-material/extracted/tokenweave-efficient-compute-communication-overlap-for-distribut.txt` (`sha256: 45356a3cd6d8`)
  - `raw-material/extracted/kitty-accurate-and-efficient-2-bit-kv-cache-quantization-with-dy.txt` (`sha256: 84e6e15d0874`)
  - `raw-material/extracted/skipkv-selective-skipping-of-kv-generation-and-storage-for-effic.txt` (`sha256: c78af8de1435`)
  - `raw-material/extracted/blasst-dynamic-blocked-attention-sparsity-via-softmax-thresholdi.txt` (`sha256: b1af664303df`)
  - `raw-material/frontier-sources/deepseek-v3-sglang-vllm-wide-ep-and-mtp.md`

## Why Do Sparse Routed-Specialist Models Run 2–3x Slower Than FLOP-Equivalent Dense Models in Serving?

Sparse routed-specialist layers touch only a small fraction of parameters per word piece, yet in live serving they run `2–3x` slower (`2.72x` skew tax in `lab07_moe_serving_tax_and_kv_compression`) than dense models with the exact same active math. Why do fewer FLOPs produce slower serving? Because routing skew overloads hot specialists, fragments matrix multiplies into tiny low-utilization launches, and triggers all-to-all network waits, while long reasoning chains bloat saved history caches linearly.

## 1. The First-Principles Bottleneck: Sparse FLOPs Do Not Mean Cheap Movement

Frontier LLMs increasingly combine **routed-specialist** layers (huge total parameters, small active FLOPs per step) with **long-context chain-of-thought reasoning** (massive saved history caches). Both hit the same physical wall—**data movement and communication stalls**:
1. **The 2–3x Routed-Specialist Serving Tax:** `Demystifying the Routed-Specialist Serving Tax` proves that sparse routed models perform **2–3x worse than FLOP-equivalent dense models** because routing skew starves cold specialists while overloading hot specialists, splits GEMMs into tiny low-utilization matrices, and incurs heavy all-to-all communication.
2. **Low-Batch Parallel Communication Tax:** `TokenWeave` notes that parallel-slice communication introduces **~20% overhead even over NVLink**, and prior overlap methods stay disabled by default in `vLLM`/`SGLang`/`TensorRT-LLM` because low-latency iterations process too few items to hide coarse communication chunks.
3. **Linear saved history-Cache Bandwidth Wall:** Long reasoning chains grow the history cache linearly per step; naive 2-bit saved history rounding collapses reasoning accuracy, and unstable item-wise eviction degrades chain-of-thought quality.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Routed-Specialist Serving Tax and Cost-Aware Replication
- **`Demystifying the Serving Tax`** (Patel, Lee, Iwasaki, Krishnamurthy): Decomposes the 2–3x tax across architecture, inference phase (prefill vs. decode), and parallelism strategy (TP vs. EP), showing exactly where memory bandwidth, launch fragmentation, and all-to-all sync dominate.
- **`CRAFT`** (Zhao, Cai, Song, Vijaykumar et al.): Performs **fine-grained cost-aware specialist replication**, replicating only the hottest specialists where load-balancing speedup outweighs replication memory and transfer cost (`2.0x` speedup on top-2 replication in `lab07`).

### 2.2 TokenWeave: Fine-Grained Compute-Communication Overlap
Gond, Kwatra, Ramjee design **TokenWeave** to make compute-communication overlap practical even at low-latency serving batch sizes, hiding NVLink all-reduce latency inside fine-grained step-level compute pipelines so overlap can actually be enabled in production serving.

### 2.3 Sub-4-Bit and Sparse saved history Systems
- **`Kitty`** (Xia, Wu, Li, Song et al.): Achieves near-2-bit history cache memory (`2.3` avg bits/elem in `lab07`) with near-zero reasoning accuracy drop via **Dynamic Channel-wise Precision Boost**—ranking Key-cache channels by sensitivity and promoting only a small sensitive fraction to 4-bit while co-designing GPU memory layouts for mixed 2-bit/4-bit reads (cutting saved history MSE by `88.4%`, from `0.22325` to `0.02589`, in `lab07`).
- **`SkipKV`** (Tian, Azizi, Pedram, Kundu et al.): Shows that naive item-wise saved history eviction fails on CoT reasoning due to unstable attention scores, and instead **selectively skips saved history generation and storage** cleanly during verbose reasoning.
- **`BLASST`** (Yuan, Shinn, Han, Mao et al.): Drop-in **Dynamic Blocked Attention Sparsity** that skips low-contribution attention blocks using a single fixed scalar softmax threshold with zero retraining.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Quantifies the 2–3x routed-specialist serving tax and proves that channel-sensitive mixed-precision saved history (`Kitty`), selective saved history skipping (`SkipKV`), and thresholded block sparsity (`BLASST`) break the linear saved history wall without retraining.
- **Industrial Labs:** SGLang's Wide-EP DeepSeek-V3 deployment (96×H100) reaches **52.3K input and 22.3K output items/s per node (~5x naive TP)** by combining DeepEP, DeepGEMM, EPLB, DP Attention, and Two-Batch Overlap.
- **Industry Production Reality:** Routed-specialist serving only beats dense models in cost-per-item at sufficient concurrency to amortize specialist weight loads and all-to-all traffic; at tiny batch sizes or under unmitigated routing skew, dense models still win on latency and simplicity.
