---
course: mlsys-2026-systems-concepts-research
fundamental_limit: waiting_or_movement
review_status: draft_awaiting_meaning_review
claims_allowed: false
---

# Modern AI Systems & Serving Architecture From First Principles

> Production AI systems succeed by matching software schedules, compact weights, and network topologies directly to physical chip memory and power ceilings.

## End-to-End Serving Speed Depends on the Slowest Wire in the Stack
<!-- section:core -->
*Fast models still stall in production whenever scheduling, prefix caching, or cross-node routing ignores how memory and network links behave under live load.*

**The Question:** Why do AI serving platforms with identical models and identical chips deliver wildly different costs and response times under real user traffic?

In live serving, requests arrive in uneven bursts with wildly varying prompt lengths and reply lengths. A naive server mixes giant prompt-reading jobs with tiny word-writing steps, forcing fast users to wait behind slow ones. Modern AI systems split prompt reading from word writing, reuse cached prompt prefixes across requests, route simple queries to compact models, and pack weights into compact low-bit formats so every watt and wire stays productive.

## Five Whys: From Sluggish Live AI Serving Down to Systems Scheduling Limits
<!-- section:whys -->
*Five steps from uneven response latency down to memory and scheduling physics.*

1. **Why do response times spike unpredictably on naive AI serving clusters?**
   Long incoming prompts hog compute cores and stall every ongoing word-by-word reply sharing the same chip.
2. **Why does reusing saved prompt prefixes cut both waiting time and compute bills?**
   When many requests share the same instructions or reference documents, computing their internal memory once and reusing it avoids repeating the exact same work.
3. **Why does routing easy requests to smaller models slash serving costs cleanly?**
   Most everyday requests do not need a giant hundred-billion-weight model; routing only hard questions to the big cluster saves huge memory traffic.
4. **Why do kernel compilers and low-bit weights matter as much as model architecture?**
   Fused chip kernels and compact 4-bit weights cut slow main-memory trips directly, multiplying answers per watt without waiting for new hardware.
5. **What hard limit sits at the bottom?**
   Real serving is bound by memory bandwidth, network hops, and electric power: cutting bytes moved per finished reply is the only durable path to lower cost.

## Where Modern AI Systems Work — and Where They Stop
<!-- section:boundary -->
*The exact limits of serving optimization under live traffic.*

- **What Works Today:** Split prompt-reading and word-writing pools, prefix-aware request routing, speculative draft-and-verify decoding, and compact 4-bit serving.
- **Physical Reality:** If a thousand users ask questions about the same fifty-page manual, caching that manual's processed memory once eliminates 999 redundant prompt-reading passes.
- **Where This Rule Stops:** When every single user sends a completely unique, huge private prompt with zero shared prefix, prefix caching yields zero savings and raw compute sets the floor.
- **What Would Prove This Wrong:** If a naive uncached, unsplit server matched a prefix-cached disaggregated cluster on cost per million tokens at strict latency targets, systems scheduling would not matter.

*Draft under human review.*
