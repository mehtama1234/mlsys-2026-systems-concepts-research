# Deep Survey: Dynamic Megakernel Compilation, Symbolic ML DSLs & Fleet Compiler Autotuning

> **Theme 2 (Wave 1 · Plane 1)** · **Fundamental Limit:** `waiting_or_movement`
> **Primary Pinned Sources:**
> - `raw-material/extracted/event-tensor-a-unified-abstraction-for-compiling-dynamic-megaker.txt` (`sha256: d1e92e08f26e`)
> - `raw-material/extracted/wave-a-symbolic-python-dsl-and-compiler-for-high-performance-mac.txt` (`sha256: da02fa37f730`)
> - `raw-material/extracted/catwild-compiler-autotuning-for-tpu-workloads-in-the-wild.txt` (`sha256: 6e01e7dcdd16`)

---

## 1. The First-Principles Bottleneck: Launch Barriers, Addressing Complexity & Static Cost Models

Traditional ML compilers lower a model graph into a sequence of discrete kernels (RMSNorm → QKV projection → RoPE → Attention → O-proj → MLP). Between every kernel launch, the GPU hits three walls:
1. **Host Dispatch & Grid-Wide Barrier Waiting:** Each kernel launch requires CPU-side command submission and a full grid-level synchronization barrier before the next operator reads its inputs. Even with CUDA Graphs, a barrier forces all Streaming Multiprocessors (SMs) to drain and flush intermediate activations back to HBM/L2.
2. **Hardware Addressing Burden:** Modern matrix cores require intricate thread-to-data swizzling and shared-memory bank-conflict-free layouts. Hand-coding these index expressions is error-prone and non-portable across GPU vendors.
3. **Static Compiler Heuristic Blindness:** Fleet-scale compilers (XLA, Inductor) rely on analytical cost models that cannot capture every interaction among fusion, tiling, register pressure, and memory layout across diverse production workloads.

## 2. Primary MLSys 2026 Mechanisms

### 2.1 Event Tensor: Compiling Dynamic Megakernels (`event-tensor-...txt`)
Jin, Hou, Wang, Lai, Jia, Chen et al. introduce **Event Tensor**, a unified compiler abstraction for compiling whole multi-operator subgraphs into a single persistent **dynamic megakernel**:
- Instead of global kernel-to-kernel barriers, every intermediate tensor is paired with fine-grained **producer-consumer synchronization events** at tile granularity.
- As soon as a producer block finishes writing an output tile (e.g., a slice of QKV or RMSNorm), the consumer block starts immediately without waiting for the rest of the grid to finish or bouncing through host launch queues.
- **Why this matters:** Eliminates host launch latency and converts coarse sequential operator boundaries into overlapped on-chip producer-consumer pipelines.

### 2.2 Wave: Symbolic Python DSL & Compiler (`wave-...txt`)
Menon, Zinenko, Verma et al. present **Wave**, a Python-embedded symbolic DSL for authoring matrix-core kernels:
- Kernel authors express tile-level math symbolically (index spaces, constraints, memory scopes) while the Wave compiler automatically synthesizes complex hardware-specific matrix-core address computations, vectorization, and shared-memory layouts.
- Bridges the gap between raw assembly/C++ performance and Python productivity across modern GPU matrix cores.

### 2.3 CATWILD: Compiler Autotuning for TPU Workloads in the Wild (`catwild-...txt`)
Cano, Wang, Burrows, Phothilimthana et al. (Google) deploy fleet-scale compiler autotuning on production TPU workloads:
- Shows that static analytical heuristics leave substantial datacenter capacity on the table because tunable flags (tiling, fusion, layout, rematerialization) interact non-linearly across real workloads.
- Replaces one-size-fits-all static heuristics with empirical autotuning in the wild, capturing real hardware timing feedback instead of approximate analytical cost models.

## 3. 3-Lens Synthesis & Operational Boundaries
- **Academia:** Formalizes fine-grained tile-level event graphs (`Event Tensor`) and symbolic layout synthesis (`Wave`) so persistent megakernels can be compiled rather than hand-crafted in thousands of lines of CUDA.
- **Industrial Labs:** Google (`CATWILD`) and AMD/NVIDIA compiler teams combine symbolic IRs with empirical fleet autotuning to reclaim wasted accelerator cycles across heterogeneous model families.
- **Industry Production Reality:** Megakernels shine in low-latency, small-batch decode where launch overhead and HBM round-trips dominate; at very large prefill batch sizes where individual GEMMs already saturate all SMs for milliseconds, megakernel register pressure and compilation time can reduce occupancy or hurt cold-start latency. Similarly, autotuning (`CATWILD`) only pays off when a workload runs long enough to amortize search time.
