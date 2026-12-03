# Why can launching many small fast steps be slower than running one steady worker? — Clean Companion Writeup

> **Domain:** `mlsys-2026-systems-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can splitting a model into dozens of tiny separate GPU steps waste time in pauses, and when does merging them into one steady worker win?

Stopping a whole team between every tiny chore creates a pause at every handoff. Even if each chore is quick, waiting for a fresh ticket from the manager and clearing the workbench wastes time. Merging chores into one steady worker lets each piece move forward the moment it is ready, while testing real timings beats a rough guess. This flips when each chore is already huge enough to keep every worker busy for a long stretch.

## 2. 5-Rung Why-Ladder
1. **What changed:** Event Tensor compiles multi-operator graphs into a single persistent dynamic megakernel with tile-level producer-consumer events, Wave automates matrix-core addressing via a symbolic Python DSL, and CATWILD replaces static TPU compiler cost guesses with fleet autotuning.
2. **Why it helps:** Tile-level events remove host dispatch gaps and grid-wide barriers between operators, while empirical autotuning measures real hardware timing instead of relying on inaccurate analytical models.
3. **Why that matters:** Removes idle wait time from kernel launch overhead, global barrier drains, and off-chip memory round-trips during low-latency decode while reclaiming stranded fleet cycles across diverse TPU shapes.
4. **Simple picture:** Instead of stopping an entire kitchen after every chopped onion to wait for the head chef's whistle, the cook hands each chopped bowl straight to the pan the second it is full.
5. **What would disprove it:** If host launch latency and global barrier drain time were zero and intermediate activations stayed resident in L2 across launches, compiling an Event Tensor megakernel would show no latency gain over discrete kernels.

## 3. Analogy & Where It Breaks
- **Familiar example:** A bucket brigade passing water continuously puts out a fire much faster than stopping the whole line after every bucket to count and restart.
- **Where it breaks:** A bucket brigade has no register limit per person; merging too many GPU operators into one megakernel can exceed per-SM register and shared-memory budgets, reducing active warps.

## 4. Active-Recall Transfer Check
- **Scenario:** A small print shop prints 10-page booklets by running all pages through printing, shutting down the press to inspect the whole batch, then starting the stapler. A rival links printer output directly to the stapler per booklet.
- **Question:** *Why does the rival finish urgent 5-booklet orders much faster, and when would the rival's setup lose its edge?*
- **Strong answer:** Explains that direct per-booklet handoff removes batch-wide wait barriers on small urgent runs, while on a massive 50,000-booklet print run the fixed setup pause becomes negligible.
- **Common misconception:** Claims linking stages always doubles speed regardless of order size.
