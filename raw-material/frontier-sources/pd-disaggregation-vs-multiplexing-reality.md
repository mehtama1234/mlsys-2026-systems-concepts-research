# Prefill-Decode Disaggregation vs Dynamic Role Switching & PD-Multiplexing (2025–2026)

- **Primary URLs:**
  - https://arxiv.org/html/2504.14489v3 (Towards High-Goodput LLM Serving with Prefill-decode Multiplexing, Feb 2026)
  - https://arxiv.org/html/2610.06917 (Nov 2026)
  - https://blog.sugiv.fyi/vllm-disaggregated-serving-reviewed (Oct 2026)
- **Lens:** Industry Production Reality (Plane 4)

## Verified Facts & Numbers
1. **Why Static PD Disaggregation Breaks Under Real Traffic:** Static prefill-to-decode GPU ratios suffer stranded capacity whenever input/output length ratios fluctuate (e.g., long-context RAG bursts vs long-chain reasoning decode bursts).
2. **KV Transfer & Third-Job Overhead:** Moving gigabytes of KV cache across nodes over RDMA/NVLink introduces tail-latency and network-congestion overhead; prefix caching (RadixAttention in SGLang, hashed blocks in vLLM) interacts non-trivially with disaggregated routing.
3. **2026 Convergence Toward Elastic / Multiplexed Architectures:** Production engines (SGLang v0.5.21+ on Mooncake/Mori, vLLM V1) added dynamic role switching (draining an instance between P and D roles), partial prefix prefill on decode workers, and intra-GPU SM-split PD-Multiplexing.
