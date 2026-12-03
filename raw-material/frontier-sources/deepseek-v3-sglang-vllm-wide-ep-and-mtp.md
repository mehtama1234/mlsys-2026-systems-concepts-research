# DeepSeek-V3 / SGLang / vLLM Wide-EP MoE Serving, PD Disaggregation & MTP (2025–2026)

- **Primary URLs:**
  - https://arxiv.org/pdf/2412.19437 (DeepSeek-V3 Technical Report, Feb 2025)
  - https://developers.redhat.com/articles/2025/09/08/scaling-deepseek-style-moes-vllm-and-llm-d-using-wide-ep (Sept 2025)
  - https://vllm.ai/blog/2025-12-15-vllm-epd (vLLM Encoder-Prefill-Decode Disaggregation, Dec 2025)
  - https://openlm.ai/mtp-in-sglang/ (MTP in SGLang, July 2025)
- **Lens:** Industrial Lab & Production Serving Reality (Plane 4)

## Verified Facts & Numbers
1. **DeepSeek-V3 Co-Design Baseline:** Multi-head Latent Attention (MLA) compresses KV cache; auxiliary-loss-free load balancing mitigates MoE routing degradation; FP8 mixed-precision training completed 14.8T tokens in 2.664M H800 GPU hours (~$5.576M at $2/GPU-hr).
2. **Wide Expert Parallelism + PD Disaggregation in Production:**
   - SGLang reproduced DeepSeek-scale deployment on **12 nodes × 8×H100 (96 H100s)** at 2,000-token input, reaching **52.3K input tok/s** and **22.3K output tok/s per node** (~5× faster than naive tensor parallelism) via DeepEP, DeepGEMM, EPLB, DP Attention, and Two-Batch Overlap.
   - vLLM + `llm-d` uses NVIDIA NIXL + UCX for KV transfer across disaggregated prefill and decode pools, and extended to **EPD (Encoder-Prefill-Decode)** disaggregation for multimodal LMMs in Dec 2025.
3. **Multi-Token Prediction (MTP) Speculative Decoding:** SGLang's production MTP integration on DeepSeek-V3 achieved up to **+60% output throughput (~1.8× tokens/s)** without quality loss, but speculative gains depend heavily on batch size, acceptance rate, and target verification cost.
