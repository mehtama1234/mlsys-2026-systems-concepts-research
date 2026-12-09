# Blackwell Asymmetric Scaling, TMEM, NVFP4 & FlashAttention-4

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** engine, helper, wait, balance, precision

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does making a chip's main multiply engine much faster still leave a whole program stuck waiting on a tiny math helper?

When one main multiply engine speeds up far faster than its side helper units, the helper becomes the new bottleneck. Moving part of that helper work onto idle main math units restores balance so the engine stops waiting. Shrinking numbers to lower precision also fits big models and long notes onto one chip. This changes the answer whenever helper units or memory limits bind before the main multiply engine.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** FlashAttention-4 offloads part of softmax exp2 computation from saturated MUFU units to underutilized FMA units using Cody-Waite range reduction and a degree-3 Horner polynomial, paired with Blackwell TMEM pipelining and NVFP4 microscaling.
2. **Why it helps:** Emulating exp2 on idle FMA units removes the MUFU execution stall while Tensor Memory (TMEM) asynchronous pipelining keeps 5th-gen Tensor Cores fed, and 4-bit microscaling halves weight footprint.
3. **Why that matters:** It breaks the asymmetric silicon ceiling on B200, reaching 1,605 TFLOPs/s (71% hardware utilization, 1.3x over cuDNN 9.13) and fitting a 70B dense model plus 128K-context KV cache on a single 192 GB GPU.
4. **Simple picture:** A fast chef chops vegetables ten times faster than before, but one tiny toaster slows down the whole kitchen—so the chef starts toasting bread on the idle grill.
5. **What would disprove it:** If routing softmax exp2 back exclusively through MUFU on B200 leaves FlashAttention-4 throughput at 1,605 TFLOPs/s, the explanation is false.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A highway widens from two lanes to eight, but the single tollbooth at the exit stays one lane wide, forcing drivers to queue unless a second lane handles payments.
- **Where the analogy breaks:** A tollbooth lane only processes identical cars, whereas FMA emulation must preserve IEEE-754 numerical accuracy for exponentials via range reduction and polynomial coefficients.
- **Boundary / counterexample:** Domain-specific fine-tunes can suffer perplexity degradation under 4-bit MXFP4/NVFP4 quantization, requiring fallback to FP8.
- **Transfer puzzle:** A photo app upgrades its image filter chip so color blending is 4x faster, but its single rounding unit stays the same speed and stalls every frame while general-purpose adders sit idle. *Why did the 4x chip upgrade fail to speed up the app, and how can software restore balance?*
  - *Strong answer:* Identifies the asymmetric unit bottleneck at the rounding unit and proposes emulating/offloading rounding work onto the idle general-purpose adders.
  - *Common misconception:* Assumes upgrading the main color-blending unit automatically speeds up the whole pipeline 4x.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Asymmetric Hardware Scaling** (main multiply engine speeding up faster than side helper units), **MUFU exp2 Offload (Cody-Waite + Horner)** (moving exponential helper work onto idle main math units), **NVFP4 / MXFP4 Microscaling** (packing numbers into tiny 4-bit precision with shared group scales)
- **Source:** `raw-material/frontier-sources/blackwell-asymmetric-scaling-nvfp4.md` (SHA-256: `2d9d235c6f94e929…`)
- **What proof does not establish:** Selected-sections note does not enumerate exact perplexity deltas for every domain-specific fine-tune that requires FP8 fallback.
