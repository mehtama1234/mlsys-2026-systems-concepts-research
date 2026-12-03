# MLSys 2026 Systems Concepts Research (`mlsys-2026-systems-concepts-research`)

> **Signal-Desk OS Conference Repository** · Closes the **Plane 1 (Silicon-Aware Kernels, Compilers & Hardware)** and **Plane 4 (Inference, Serving, Speculation, MoE & Fleet Observability)** coverage gap across the Signal-Desk fleet.
>
> - **Primary Source:** [Proceedings of Machine Learning and Systems 8 (MLSys 2026, 135 papers)](https://proceedings.mlsys.org/paper_files/paper/2026) & [MLSys 2026 Virtual Papers](https://mlsys.org/virtual/2026/papers.html?filter=titles)
> - **Google Drive NotebookLM Folder (24 Native Docs + Prompts):** [Signal-Desk-NotebookLM / mlsys-2026-systems-concepts-research](https://drive.google.com/drive/folders/1TcuUyN8RY_Il8aSSCwfcxDI1eh2UYUZ4)
> - **Active Learning Workbench:** [`site/learn.html`](site/learn.html)
> - **Unified 8-Theme & 3-Lens Survey:** [`analysis/survey/themes-and-3-lens-survey.md`](analysis/survey/themes-and-3-lens-survey.md)

---

## Corpus & Evidence Pinning

| Layer | Directory | Count | Provenance |
|---|---|---:|---|
| Auto-Ingested Proceedings Index | `raw-material/auto-ingested/` | 1 | SHA-256 pinned (`index.json`) |
| Extracted MLSys 2026 Full-Text PDFs + 135-Paper Catalog | `raw-material/extracted/` | 33 | 32 flagship PDFs (554 pages, 2.37M chars) + full catalog, SHA-256 pinned (`index.json`) |
| 2025–2026 External Frontier Scan | `raw-material/frontier-sources/` | 6 | Blackwell/NVFP4, ThunderKittens/HipKittens/ParallelKittens, FastKernels, DeepSeek-V3/SGLang/vLLM, PD-Multiplexing, Batch Invariance (`index.json`) |
| **Total SHA-256 Pinned Primary & Frontier Sources** | | **40** | All verified local files |

---

## 8 Thematic Pillars (Plane 1 & Plane 4)

| Wave | Plane | Theme Slug | Fundamental Limit | Core MLSys 2026 Anchors | Zero-GPU Lab Highlight |
|---|---|---|---|---|---|
| Wave 1 | Plane 1 | [`asymmetric-hardware-attention-kernels`](research/deep-surveys/asymmetric-hardware-attention-kernels.md) | `waiting_or_movement` | `FlashAttention-4`, `HipKittens`, `ParallelKittens` | FMA `exp2` max rel err `8.9e-5` (`1.82x` tile speedup); `intra_sm` wins RS, `inter_sm` wins AR |
| Wave 1 | Plane 1 | [`megakernel-dsl-and-compiler-autotuning`](research/deep-surveys/megakernel-dsl-and-compiler-autotuning.md) | `waiting_or_movement` | `Event Tensor`, `Wave`, `CATWILD` | `6.39x` decode (`B=1`) megakernel speedup vs discrete launches; narrows to `3.88x` at `B=512` |
| Wave 1 | Plane 1 | [`agentic-kernel-and-asic-optimization`](research/deep-surveys/agentic-kernel-and-asic-optimization.md) | `incentive_or_proxy_gap` | `AccelOpt`, `TritorX`, `FlashInfer-Bench` | Unguarded sandbox (`2.80x`) regresses to `0.65x` in prod; guarded search hits `1.86x` (`2.86x` over naive) |
| Wave 1 | Plane 1 | [`sram-dataflow-and-block-numerics`](research/deep-surveys/sram-dataflow-and-block-numerics.md) | `waiting_or_movement` | `SHIP`, `Dataflow`, `ScaleSearch`, `FP8-Flow-MoE` | `ScaleSearch` cuts outlier 4-bit block MSE; decode TBT drops `83.33 ms` (21% HBM) → `7.95 ms` (MXFP4) → `0.88 ms` (SRAM) |
| Wave 2 | Plane 4 | [`pragmatic-inference-disaggregation`](research/deep-surveys/pragmatic-inference-disaggregation.md) | `boundary_constraint` | `Beyond the Buzz`, `TriInfer`, `SuperInfer`, `Breaking the Ice` | Static 4P:4D strands GPUs (`0.516` util on reasoning); elastic role switching lifts RPS `1.50x` (RAG) / `1.75x` (reasoning) |
| Wave 2 | Plane 4 | [`speculative-decoding-reality-and-diffusion`](research/deep-surveys/speculative-decoding-reality-and-diffusion.md) | `feedback_or_delay` | `Performance or Illusion?`, `SpecDiff-2`, `TiDAR`, `Sparse Self-Spec` | At `B=1`, `2.43x` (serial) / `3.04x` (parallel diffusion); at `B=64`, compute saturation collapses SD to `0.79x` slowdown |
| Wave 2 | Plane 4 | [`moe-serving-tax-and-kv-compression`](research/deep-surveys/moe-serving-tax-and-kv-compression.md) | `waiting_or_movement` | `MoE Serving Tax`, `CRAFT`, `TokenWeave`, `Kitty`, `SkipKV`, `BLASST` | Skew imposes `2.72x` straggler tax (`CRAFT` cuts `2.00x`); `Kitty` (`2.3` bits avg) cuts KV MSE `88.4%` vs uniform 2-bit |
| Wave 2 | Plane 4 | [`fleet-profiling-goodput-and-resilient-serving`](research/deep-surveys/fleet-profiling-goodput-and-resilient-serving.md) | `information` | `ProfInfer`, `XProf`, `ML Fleet Efficiency`, `RaidServe`, `Hawkeye` | `82.0%` raw util masks `51.5%` goodput (`ProfInfer`+`RaidServe` → `71.8%`, `1.39x`); FP32 order drift `0.765625` |

---

## Verification & Quality Gates

- **5-Rung Why-Ladder + 3-Layer MML Packets (`mml/*.json` + `mml/*.md`):** `8/8` passing `why_ladder.py validate` (`exit 0`, `review_status: "draft_awaiting_meaning_review"`, `claims_allowed: false`).
- **Deterministic Zero-GPU Labs (`labs/lab01_*.py` .. `labs/lab08_*.py`):** `8/8` passing `python3 labs/run_all_labs.py` → [`data/exports/lab-verification-results.json`](data/exports/lab-verification-results.json).
- **NotebookLM Podcast Kits (`data/exports/notebooklm/`):** `24` files (`8` clean writeups + `8` NotebookLM sources + `8` podcast prompts) + `INDEX.md`, synced cleanly to Google Drive.
- **Automated Weekly Ingestion CI:** Wired to canonical Signal-Desk Engine via [`.github/workflows/signal-desk.yml`](.github/workflows/signal-desk.yml).

## Website

`site/index.html` is the conference's start page, built from the signal-desk-ui kit: one page for each theme, a sources page
with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request.

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
