# Persistent Tile-Event Megaprograms Eliminate Host Launch Barriers on Small-Batch Decode

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Theme 2 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/event-tensor-a-unified-abstraction-for-compiling-dynamic-megaker.txt` (`sha256: d1e92e08f26e`)
  - `raw-material/extracted/wave-a-symbolic-python-dsl-and-compiler-for-high-performance-mac.txt` (`sha256: da02fa37f730`)
  - `raw-material/extracted/catwild-compiler-autotuning-for-tpu-workloads-in-the-wild.txt` (`sha256: 6e01e7dcdd16`)

## Why Do Separate GPU Launches Waste Most of Small-Batch Decode Time?

Traditional ML compilers lower a model graph into a chain of discrete GPU launches (`RMSNorm -> QKV projection -> RoPE -> Attention -> O-proj -> MLP`). At batch size 1, discrete launches take `89.35 us` while a persistent megaprogram takes `13.97 us` (`6.39x` speedup in `lab02_megakernel_dsl_and_compiler_autotuning`). Why do separate launches lose `6.39x`? Because every operator boundary forces a CPU launch submission and a grid-wide barrier that drains all streaming multiprocessors and flushes intermediate values back to main chip memory.

## 1. The First-Principles Bottleneck: Launch Barriers, Addressing Complexity, and Static Cost Models

Between every discrete GPU launch, the accelerator hits three walls:
1. **Host Dispatch and Grid-Wide Barrier Waiting:** Each launch requires CPU-side command submission and a full grid-level synchronization barrier before the next operator reads its inputs. Even with CUDA Graphs, a barrier forces all Streaming Multiprocessors (SMs) to drain and flush intermediate activations back to main chip memory/L2.
2. **Hardware Addressing Burden:** Modern matrix units require intricate thread-to-data swizzling and shared-memory bank-conflict-free layouts. Hand-coding these index expressions is error-prone and non-portable across GPU vendors.
3. **Static Compiler Cost-Model Blindness:** Fleet-scale compilers (`XLA`, `Inductor`) rely on analytical cost models and static rules of thumb that cannot capture every interaction among fusion, tiling, register pressure, and memory layout across diverse production workloads.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Event-Array: Compiling Dynamic Megaprograms
Jin, Hou, Wang, Lai, Jia, Chen et al. introduce **Event-Array**, a unified compiler abstraction for compiling whole multi-operator subgraphs into a single persistent **dynamic megaprogram**:
- Instead of global launch-to-launch barriers, every intermediate array is paired with fine-grained **producer-consumer synchronization events** at tile granularity.
- As soon as a producer block finishes writing an output tile (e.g., a slice of QKV or RMSNorm), the consumer block starts immediately without waiting for the rest of the grid to finish or bouncing through host launch queues.
- **Why this matters:** Eliminates host launch latency and converts coarse sequential operator boundaries into overlapped on-chip producer-consumer pipelines (`6.39x` at decode `B=1`, `5.02x` at decode `B=8`, `3.88x` at prefill `B=512` in `lab02`).

### 2.2 Wave: Symbolic Python DSL and Compiler
Menon, Zinenko, Verma et al. present **Wave**, a Python-embedded symbolic DSL for authoring matrix-unit GPU routines:
- Authors express tile-level math symbolically (index spaces, constraints, memory scopes) while the Wave compiler automatically synthesizes complex hardware-specific matrix-unit address computations, vectorization, and shared-memory layouts.
- Bridges the gap between raw assembly/C++ speed and Python productivity across modern GPU matrix units.

### 2.3 CATWILD: Compiler Autotuning for TPU Workloads in the Wild
Cano, Wang, Burrows, Phothilimthana et al. (Google) deploy fleet-scale compiler autotuning on production TPU workloads:
- Shows that static analytical rules leave substantial datacenter capacity on the table because tunable flags (tiling, fusion, layout, rematerialization) interact non-linearly across real workloads.
- Replaces one-size-fits-all static rules with empirical autotuning in the wild, capturing real hardware timing feedback instead of approximate analytical cost models.

## 3. 3-Lens Synthesis and Operational Boundaries

- **Academia:** Formalizes fine-grained tile-level event graphs (`Event-Array`) and symbolic layout synthesis (`Wave`) so persistent megaprograms can be compiled rather than hand-crafted in thousands of lines of CUDA.
- **Industrial Labs:** Google (`CATWILD`) and AMD/NVIDIA compiler teams combine symbolic IRs with empirical fleet autotuning to reclaim wasted accelerator cycles across diverse model families.
- **Industry Production Reality:** Megaprograms shine in low-latency, small-batch decode where launch overhead and main chip memory round-trips dominate; at very large prefill batch sizes where individual matrix multiplies already saturate all SMs for milliseconds, megaprogram register pressure and compilation time can reduce occupancy or hurt cold-start latency. Similarly, autotuning (`CATWILD`) only pays off when a workload runs long enough to amortize search time.
