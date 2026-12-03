# Why can launching many small fast steps be slower than running one steady worker?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** pause, handoff, ticket, worker, guess

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can splitting a model into dozens of tiny separate GPU steps waste time in pauses, and when does merging them into one steady worker win?

Stopping a whole team between every tiny chore creates a pause at every handoff. Even if each chore is quick, waiting for a fresh ticket from the manager and clearing the workbench wastes time. Merging chores into one steady worker lets each piece move forward the moment it is ready, while testing real timings beats a rough guess. This flips when each chore is already huge enough to keep every worker busy for a long stretch.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Event Tensor compiles multi-operator graphs into a single persistent dynamic megakernel with tile-level producer-consumer events, Wave automates matrix-core addressing via a symbolic Python DSL, and CATWILD replaces static TPU compiler cost guesses with fleet autotuning.
2. **Why it helps:** Tile-level events remove host dispatch gaps and grid-wide barriers between operators, while empirical autotuning measures real hardware timing instead of relying on inaccurate analytical models.
3. **Why that matters:** Removes idle wait time from kernel launch overhead, global barrier drains, and off-chip memory round-trips during low-latency decode while reclaiming stranded fleet cycles across diverse TPU shapes.
4. **Simple picture:** Instead of stopping an entire kitchen after every chopped onion to wait for the head chef's whistle, the cook hands each chopped bowl straight to the pan the second it is full.
5. **What would disprove it:** If host launch latency and global barrier drain time were zero and intermediate activations stayed resident in L2 across launches, compiling an Event Tensor megakernel would show no latency gain over discrete kernels.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A bucket brigade passing water continuously puts out a fire much faster than stopping the whole line after every bucket to count and restart.
- **Where the analogy breaks:** A bucket brigade has no register limit per person; merging too many GPU operators into one megakernel can exceed per-SM register and shared-memory budgets, reducing active warps.
- **Boundary / counterexample:** At very large prefill batch sizes where individual GEMMs already saturate all SMs for milliseconds, megakernel register pressure and autotuning compile time can outweigh launch-overhead savings.
- **Transfer puzzle:** A small print shop prints 10-page booklets by running all pages through printing, shutting down the press to inspect the whole batch, then starting the stapler. A rival links printer output directly to the stapler per booklet. *Why does the rival finish urgent 5-booklet orders much faster, and when would the rival's setup lose its edge?*
  - *Strong answer:* Explains that direct per-booklet handoff removes batch-wide wait barriers on small urgent runs, while on a massive 50,000-booklet print run the fixed setup pause becomes negligible.
  - *Common misconception:* Claims linking stages always doubles speed regardless of order size.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Event Tensor Dynamic Megakernel** (one persistent GPU worker using local tile handoff signals instead of global launch pauses), **Symbolic ML DSL (Wave)** (high-level tile math where the compiler writes hardware memory addresses automatically), **Fleet Compiler Autotuning (CATWILD)** (measuring real chip timings in production instead of trusting a static compiler guess)
- **Source:** `research/deep-surveys/megakernel-dsl-and-compiler-autotuning.md` (SHA-256: `e0ddf8f4451598f2…`)
- **What proof does not establish:** Synthesizes verified MLSys 2026 primary papers and 2025-2026 frontier reports cited in research/deep-surveys/megakernel-dsl-and-compiler-autotuning.md; does not substitute for hardware-specific profiling on your target silicon or serving traffic.
