# mlsys-2026-systems-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 40

## Source: `raw-material/auto-ingested/https-proceedings-mlsys-org-paper-files-paper-2026.txt`

SOURCE_URL: https://proceedings.mlsys.org/paper_files/paper/2026

Book MLSys Proceedings Search Proceedings of Machine Learning and Systems 8 MLSys 2026 Edited by A. Chowdhery and Z. Jia 135 papers ProfInfer: An eBPF-based Fine-Grained LLM Inference Profiler Bohua Zou, Debayan Roy, Dhimankumar Yogesh Airao, Weihao Xu, Binqi Sun, Yutao Liu, Haibo Chen Conference SpecDiff-2: Scaling Diffusion Drafter Alignment For Faster Speculative Decoding Jameson Sandler, Jacob Christopher, Tom Hartvigsen, Ferdinando Fioretto Conference CDLM: Consistency Diffusion Language Models for Faster Sampling Minseo Kim, Chenfeng Xu, Coleman Hooper, Harman Singh, Ben Athiwaratkun, Ce Zhang, Kurt Keutzer, Amir Gholami Conference Unified LLM Model for Power, Performance, and Area Prediction from Hardware Code Armin Abdollahi, Mehdi Kamal, Massoud Pedram Conference SuperInfer: SLO-Aware Rotary Scheduling and Memory Management for LLM Inference on Superchips Jiahuan Yu, Mingtao Hu, Zichao Lin, Minjia Zhang Conference HELIOS : Adaptive Model And Early-Exit Selection for Efficient LLM Inference Serving Avinash Kumar, Shashank Nag, Jason Clemons, Lizy K. John, Poulami Das Conference Scaling Up Large Language Models Serving Systems for Semantic Job Search Kayhan Behdin, Qingquan Song, Sriram Vasudevan, Jian Sheng, Xiaojing Ma, Z Zhou, Chuanrui Zhu, Guoyao Li, Chanh Nguyen, Sayan Ghosh, Hejian Sang, Ata Fatahi, Sundara Raman Ramachandran, Xiaoqing Wang, Qing Lan, Vinay Y S, Qi Guo, Caleb Johnson, Zhipeng Wang, Fedor Borisyuk Conference Massive-Scale Out-Of-Core UMAP on the GPU Jinsol Park, Corey J. Nolet, Edward Raff, Tim Oates, Akira Naruse Conference AccelOpt: A Self-Improving LLM Agentic System for AI Accelerator Kernel Optimization Genghan Zhang, Shaowei Zhu, Anjiang Wei, Zhenyu Song, Allen Nie, Zhen Jia, Nandita Vijaykumar, Yida Wang, Kunle Olukotun Conference BOOST: BOttleneck-Optimized Scalable Training Framework for Low-Rank Large Language Models Zhengyang Wang, Ziyue Liu, Ruijie Zhang, Avinash Maurya, Bogdan Nicolae, Paul Hovland, Franck Cappello, Zheng Zhang Conference TiDAR: Think in Diffusion, Talk in Autoregression Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Ce Zhang, Pavlo Molchanov Conference Rethinking DVFS for Mobile LLMs: Unified Energy-Aware Scheduling with CORE Zongpu Zhang, Pranab Dash, Qiang Xu, Y. Charlie Hu, Jian Li, Haibing Guan Conference ZK-APEX: ZERO-KNOWLEDGE APPROXIMATE PERSONALIZED UNLEARNING WITH EXECUTABLE PROOFS Mohammad M Maheri, Sunil Cotterill, Alex Davidson, Hamed Haddadi Conference Zero redundancy distributed learning with differential privacy Zhiqi Bu, Justin Chiu, Ruixuan Liu, Sheng Zha, George Karypis Conference CATWILD: Compiler Autotuning for TPU workloads in the Wild Ignacio Cano, Yu Wang, Mike Burrows, Ziqiang Feng, Matheus Camargo, Chao Wang, David Liu, Tengyu Sun, Alexander Wertheim, Arissa Wongpanich, Christof Angermueller, Hyojun Kim, Wenqi Cao, Aleksey Orekhov, Amit Sabne, Emma Sevastian, Mehrdad Khani, Karthik Srinivasa Murthy, Berkin Ilbeyi, Subhankar Shah, Ryan Lefever, Arjun Khare, Ankit Sinha, Peter Ma, Matt Bierbaum, Jeremiah Wilke, Emily Donahue, Sami Abu-El-Haija, Nikhil Sarda, Vineetha Govindaraj, Shobha Vasudevan, Kirill Gugaev, Idan Nachman, Jie Sun, Jose Baiocchi Paredes, Samrat Ghosh, Domagoj Babic, Zongwei Zhou, Naveen Kumar, Phitchaya Phothilimthana Conference GriNNder: Breaking the Memory Capacity Wall in Full-Graph GNN Training with Storage Offloading Jaeyong Song, Seongyeon Park, Hongsun Jang, Jaewon Jung, Hunseong Lim, Junguk Hong, Jinho Lee Conference ExecuTorch - A Unified PyTorch Solution to Run ML Models On-Device Mergen Nachin, Digant Desai, Stephen Jia, Chen Lai, Mengwei Liu, Jacob Szwejbka, Raziel Alvarez, RJ Ascani, Dave Bort, Manuel Candales, Andrew Caples, Yanan Cao, Zhengxu Chen, Soumith Chintala, Gregory Comer, Tanvir Islam, Songhao Jia, Tarun Karuturi, Jack Khuu, Abhinay Kukkadapu, Tugsbayasgalan Manlaibaatar, Andrew Or, Kimish Patel, Siddartha Pothapragada, Lucy Qiu, Supriya Rao, Orion Reblitz-Richardson, Max Ren, Scott Roy, Anthony Shoumikhin, Scott Wolchok, Guang Yang, Angela Yi, Martin Yuan, Hansong Zhang, Jack Zhang, Jerry Zhang, Shunting Zhang, Cagatay Bilgin Conference EarthSight: A Distributed Framework for Low-Latency Satellite Intelligence Ansel Erol, Seungjun Lee, Divya Mahajan Conference XProf: An Open, Scalable, and Extensible Profiling System for the Modern ML Stack Robert Hundt, Naveen Kumar, Jose Baiocchi Paredes, Scott Goo

## Source: `raw-material/extracted/accelerating-large-scale-reasoning-model-inference-with-sparse-s.txt`

# Accelerating Large-Scale Reasoning Model Inference with Sparse Self-Speculative Decoding
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/66a026c0d17040889b50f0dfa650e5e0-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/66a026c0d17040889b50f0dfa650e5e0-Abstract-Conference.html
Pages: 15

--- PAGE 1 ---
ACCELERATING LARGE-SCALE REASONING MODEL INFERENCE:
SELF-SPECULATIVE DECODING WITH SPARSE ATTENTION
Yilong Zhao 1 * Jiaming Tang 2 * Kan Zhu 3 Zihao Ye 4 Chi-Chih Chang 5 Chaofan Lin 6 Jongseok Park 1
Guangxuan Xiao 2 Mohamed S. Abdelfattah 5 Mingyu Gao 6 Baris Kasikci 3 Song Han 2 4 Ion Stoica 1
ABSTRACT
Reasoning language models have demonstrated remarkable capabilities on challenging tasks by generating
elaborate chain-of-thought solutions. However, such lengthy generation shifts the inference bottleneck from
compute-bound to memory-bound. To generate each token, the model applies full attention to all previously
generated tokens, requiring memory access to an increasingly large KV-Cache. Consequently, longer generations
demand more memory access for every step, leading to substantial pressure on memory bandwidth.
To address this, we introduce SparseSpec, a speculative decoding framework that reuses the same model as both
the draft and target models (i.e., self-speculation). SparseSpec features a novel sparse attention mechanism,
PillarAttn, as the draft model, which accurately selects critical tokens via elegantly reusing information from the
verification stage. Furthermore, SparseSpec co-designs self-speculation with three system optimizations: (1) a
unified scheduler to batch both draft and verification phases to maximize parallelism, (2) delayed verification for
CPU/GPU overlap, and (3) dynamic KV-Cache management to enable host memory offload to maximize GPU
memory utilization. Across various models and datasets, SparseSpec outperforms state-of-the-art solutions, with
an up to 2.13× throughput gain. Code is open-sourced at github.com/sspec-project/SparseSpec.
1 INTRODUCTION
Recent advances in reasoning language models (RLMs),
such as OpenAI-o1 (OpenAI, 2024), have demonstrated re-
markable capabilities in solving complex reasoning tasks.
These models typically generate tens of thousands of to-
kens from problems described in only hundreds of tokens
through extensive chain-of-thought (CoT) (Snell et al., 2024;
DeepSeek-AI, 2025a). This lengthy, deliberate reasoning
paradigm shifts the performance bottleneck of inference
from compute-bound to memory-bound (Zhao et al., 2024b).
Due to the auto-regressive nature of RLMs, generating each
token requires loading all previously generated key-value
vectors (KV-Cache), making long-output tasks memory-
bound. In fact, the total amount of KV-Cache that needs to
be loaded increases quadratically with output length (Tang
et al., 2024). For example, when serving Qwen3-8B (Yang
et al., 2025) on an H100 with a batch size of 128 and an out-
put of 8192, loading the KV-Cache takes on average 21 ms
per step, accounting for over 70% of the end-to-end latency.
To mitigate the memory bandwidth bottleneck, researchers
*Equal contribution by coin flip. 1University of California,
Berkeley 2Massachusetts Institute of Technology 3University of
Washington 4NVIDIA 5Cornell University 6Tsinghua University.
Proceedings of the 9 th MLSys Conference, Bellevue, WA, USA,
2026. Copyright 2026 by the author(s).
have proposed a lossless technique, speculative decod-
ing (Chen et al., 2023). In a nutshell, speculative decoding
employs a smaller and faster draft model to generate mul-
tiple candidate tokens sequentially. These candidates are
then verified in parallel by the original target model. This
requires reading the large KV-Cache only once. In contrast,
without speculation, the entire KV-Cache needs to be loaded
for every token. As a result, speculative decoding substan-
tially reduces memory access and improves throughput.
However, existing speculative decoding methods require
additional training or modification for each target model,
limiting their applicability. Specifically, some solutions re-
quire training a separate standalone draft model (Chen et al.,
2023); others modify the model architecture by adding de-
coder layers (Li et al., 2025a). These additional steps in-
crease the complexity of real-world deployment. For ex-
ample, training a small draft model requires careful data
curation for a specific workload and may not gene

## Source: `raw-material/extracted/accelopt-a-self-improving-llm-agentic-system-for-ai-accelerator-.txt`

# AccelOpt: A Self-Improving LLM Agentic System for AI Accelerator Kernel Optimization
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/0f8426558905746fc38da5e335700aec-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/0f8426558905746fc38da5e335700aec-Abstract-Conference.html
Pages: 28

--- PAGE 1 ---
ACCELOPT: A SELF-IMPROVING LLM AGENTIC SYSTEM FOR AI
ACCELERATOR KERNEL OPTIMIZATION
Genghan Zhang 1 † Shaowei Zhu 2 Anjiang Wei 1 † Zhenyu Song 2 † Allen Nie 2 † Zhen Jia 2
Nandita Vijaykumar 2 3 Yida Wang 2 Kunle Olukotun 1
ABSTRACT
We present AccelOpt, a self-improving large language model (LLM) agentic system that autonomously optimizes
kernels for emerging AI acclerators, eliminating the need for expert-provided hardware-specific optimization
knowledge. AccelOpt explores the kernel optimization space through iterative generation, informed by an
optimization memory that curates experiences and insights from previously encountered slow-fast kernel pairs.
We build NKIBench, a new benchmark suite of AWS Trainium accelerator kernels with varying complexity
extracted from real-world LLM workloads to evaluate the effectiveness of AccelOpt. Our evaluation confirms that
AccelOpt’s capability improves over iterations, boosting the average percentage of peak throughput from 49% to
61% on Trainium 1 and from 45% to 59% on Trainium 2 for NKIBench kernels. Moreover, AccelOpt is highly
cost-effective: using open-source models, it matches the kernel improvements of Claude Sonnet 4 while being
26× cheaper. The code is open-sourced at https://github.com/zhang677/AccelOpt.
1 INTRODUCTION
The unprecedented demand for compute power in the age of
large models has prompted the rise of AI accelerators (Abts
et al., 2022; Lie, 2022; Jouppi et al., 2023; Prabhakar et al.,
2024; AWS, 2025). However, their performance critically
depends on the efficiency of kernels, the low-level imple-
mentations that determine how machine learning operators
are mapped onto hardware resources. Suboptimal kernels
can severely limit system performance and, when scaled to
large deployments, result in substantial waste of compute
and financial resources (Spector et al., 2024; Ye et al., 2025;
Zhao et al., 2025).
Kernel optimization, however, is notoriously difficult and de-
manding, even for well-understood architectures like GPUs.
For instance, after NVIDIA released H100 in 2022, it took
about a year for attention kernels to reach roughly 37% of
theoretical peak performance (Dao, 2023) and another year
to approach 85% (Shah et al., 2024). Achieving high ef-
ficiency requires navigating a complex interplay between
workload characteristics, memory hierarchies, parallelism,
and architecture-specific constraints. As a result, empirical
†Part of the work done while interning or working at AWS.
1Department of Computer Science, Stanford University, USA
2Amazon Web Services, USA 3Department of Computer Science,
University of Toronto, Canada. Correspondence to: Genghan
Zhang <zgh23@stanford.edu>.
Proceedings of the 9 th MLSys Conference, Bellevue, WA, USA,
2026. Copyright 2026 by the author(s).
tuning and extensive exploration of the optimization space
are necessary for producing efficient kernels (Jia et al., 2019;
Wu et al., 2025). The challenge is even greater for emerging
AI accelerators, whose architectures diverge significantly
from GPUs, leaving kernel developers with limited perfor-
mance intuition and few established optimization heuristics
(Hsu et al., 2025; Fang et al., 2025).
In this work, we focus on improving kernels for Ama-
zon Trainium (AWS, 2025), a widely deployed and rep-
resentative AI accelerator that exemplifies these challenges.
Trainium is programmed with Neuron Kernel Interface
(NKI), a Python-embedded kernel language, where both
the hardware and the programming model remain relatively
new (AWS, 2025b). Consequently, developers lack the
extensive optimization recipes and performance heuristics
available for mature platforms like GPUs (Thakkar et al.,
2023). This makes kernel optimization a critical, real-world
challenge faced by engineers today for every new accelera-
tor entering production (OpenAI, 2025; Qualcomm, 2025;
Meta, 2024; Azure, 2024).
Moreover, cost efficiency becomes increasingly important
at scale. As AI accelerators proliferate and workloads diver-
sify, practitioners face hundreds or thousands of kernels to
optimize across different configurations, hardware versions,
and 

## Source: `raw-material/extracted/agentic-operator-generation-for-ml-asics.txt`

# Agentic Operator Generation for ML ASICs
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/8c54e9bfed4119c873f575d1d1e2f0a0-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/8c54e9bfed4119c873f575d1d1e2f0a0-Abstract-Conference.html
Pages: 12

--- PAGE 1 ---
AGENTIC OPERATOR GENERATION FOR ML ASICS
Alec M. Hammond *1 Aram Markosyan *1 Aman Dontula 1 Simon Mahns 1 Zacharias Fisches 1
Dmitrii Pedchenko 1 Keyur Muzumdar 1 Natacha Supper 1 Site Cao 1 Haishan Zhu 1 Mark Sarouﬁm 1
Joe Isaacson 1 Laura Wang 1 Warren Hunt 1 Kaustubh Gondkar 1 Roman Levenstein 1 Gabriel Synnaeve 1
Richard Li 1 Jacob Kahn 1 Ajit Mathews 1
ABSTRACT
We present TritorX, an agentic AI system designed to generate functionally correct Triton PyTorch ATen kernels
at scale for emerging accelerator platforms. TritorX integrates large language models with a custom linter,
JIT compilation, and a PyTorch OpInfo-based test harness. This pipeline is compatible with both real Meta
Training and Inference Accelerator (MTIA) silicon and in hardware simulation environments for next-generation
devices. In contrast to previous kernel-generation approaches that prioritize performance for a limited set of
high-usage kernels, TritorX prioritizes coverage. Our system emphasizes correctness and generality across the
entire operator set, including diverse data types, shapes, and argument patterns. In our experiments, TritorX
successfully generated kernels and wrappers for 481 unique ATen operators that pass all corresponding PyTorch
OpInfo tests (over 20,000 in total). TritorX paves the way for overnight generation of complete PyTorch ATen
backends for new accelerator platforms.
1INTRODUCTION
The rapid adoption of machine learning (ML) and artiﬁcial
intelligence (AI) hardware is projected to drive US datacen-
ter power consumption to between 6.7% and 12.0% of total
electricity usage by 2028 (Shehabi et al., 2024), highlighting
an urgent need for efﬁcient accelerator hardware to support
large-scale model inference and training. In response, the
industry is investing heavily in heterogeneous datacenter
ﬂeets that incorporate a variety of accelerator solutions, in-
cluding custom silicon ASICs tailored to speciﬁc workloads
and requirements (Silvano et al., 2025). Namely, the Meta
Training and Inference Accelerator (MTIA) currently serves
recommendation models (DLRM) (Naumov et al., 2019) to
billions of users across Facebook, Instagram, and Threads,
while simultaneously reducing total cost of ownership by
44% compared to GPUs (Coburn et al., 2025).
However, despite the obvious advantages offered by in-
house accelerators, each new platform requires signiﬁcant
engineering labor to build a software ecosystem compatible
with existing tools such as PyTorch (Paszke et al., 2019),
given the large set of required tensor operators (Kahn et al.,
2022). An aspect therein is operator coverage, or the frac-
tion of operators in ATen (Paszke et al., 2017) — PyTorch’s
*Equal contribution 1Meta, Menlo Park, USA. Correspondence
to: Alec Hammond <alechammond@meta.com>, Jacob Kahn
<jacobkahn@meta.com>.
Proceedings of the 9 th MLSys Conference (Industry Track), Belle-
vue, WA, USA, 2026. Copyright 2026 by the author(s).
def softmax(
      input, dim,
      dtype):
    out = ...
    grid = (...,)
    softmax_kernel[grid](
      input, out, ...    
    )
    return out
aten::softmax
@triton.jit
def softmax_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols, ...):
  max_val = tl.max(...)
  exp_x = tl.exp(...)
  sum_exp = tl.sum(...)
  tl.store(...)
attn_weights = torch.softmax(Q @ K.T / sqrt_d, dim=-1) 
output = attn_weights @ V
aten::softmax
aten::mmPyTorch ATen
 Operator Set
Execute Tests
Kernel 
Generation
Operator 
Implementations
aten::softmax
aten::mm
…
A
TritorX
LLM
B
MTIA MTIA MTIA
MTIA MTIA MTIA
aten::cumsum
LLMLLMLLM
C
Figure 1. TritorX System Overview. (A) OpInfo operators and their
PyTorch docstring/signature are selected for generation. (B) Tri-
torX iterates on each operator in a ﬁnite-state machine feedback
loop. Kernel-wrapper pairs are generated using a large language
model (LLM). Production infrastructure allows for simultaneous
generation and testing at scale. (C) The generation task is success-
ful if an operator passes all corresponding OpInfo tests.

--- PAGE 2 ---
Agentic Operator Generation for ML ASICs
tensor library — that have kernels executing natively on a
particular accelerator. Establishing and maintaining compre

## Source: `raw-material/extracted/beyond-the-buzz-a-pragmatic-take-on-inference-disaggregation.txt`

# Beyond the Buzz: A Pragmatic Take on Inference Disaggregation
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/d49cee5f3a79d97d719df255689d83d7-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/d49cee5f3a79d97d719df255689d83d7-Abstract-Conference.html
Pages: 15

--- PAGE 1 ---
A PRAGMATIC EXPLORATION OF PREFILL-DECODE DISAGGREGATION IN
LARGE SCALE INFERENCE
Tiyasa Mitra 1 Ritika Borkar 1 Nidhi Bhatia 1 Shivam Raj 1 Hongkuan Zhou 1 Yan Ru Pei 1
Vishwanath Venkatesan 1 Kyle Kranen 1 Ramon Matas 1 Dheevatsa Mudigere 1 Ritchie Zhao 1
Maximilian Golub 1 Arpan Dutta 1 Suresh Nambi 1 Sailaja Madduri 1 Dharmesh Jani 1 Brian Pharris 1
Itay Neeman 1 Bita Darvish Rouhani 1
ABSTRACT
As inference scales to multi-node deployments, prefill-decode disaggregation — splitting inference into distinct
phases — offers a promising path to improving the throughput-interactivity Pareto frontier. Despite growing
enthusiasm and a surge of open-source efforts, large-scale deployment of disaggregated serving remains limited
due to the complexity of the optimization search space and system-level coordination. In this paper, we present the
first systematic study of disaggregated inference at scale, evaluating hundreds of thousands of design points across
diverse workloads and hardware configurations. We find that disaggregation is most effective for prefill-heavy
traffic patterns and larger models. Our results highlight the critical role of dynamic rate matching and elastic
scaling in achieving Pareto-optimal performance. These insights, in conjunction with the deployment flexibility
enabled by NVIDIA Dynamo, provide a foundation to navigate the trade-off between system throughput and
interactivity in efficient disaggregated deployments.
1 INTRODUCTION
One of the primary drivers of modern AI applications is
scale. Inference serving is rapidly evolving from tradi-
tional single-node endpoints to multi-node deployments
at data center scale. This shift unlocks new opportunities
for system-level optimization, enabling exploration across a
broader, more expressive design space.
The community is actively exploring a range of techniques
to improve the Pareto frontier of server throughput (amor-
tized cost) and interactivity (quality of service) for inference
serving. Disaggregation is a prominent example, offering
the potential to expand the throughput–interactivity trade-
off curve when applied effectively. Reflecting this promise,
the past year has seen a surge in research efforts and open-
source implementations to enable disaggregated serving
deployments. Despite the growing interest, adoption of dis-
aggregation at scale has been limited - mainly due to the
complexity of the underlying design space.
At its core, disaggregation is straightforward: divide infer-
ence into phases with distinct compute characteristics and
optimize each phase independently. In autoregressive LLM
1NVIDIA. Correspondence to: Tiyasa Mi-
tra <tmitra@nvidia.com>, Bita Darvish Rouhani
<brouhani@nvidia.com>.
Proceedings of the 9 th MLSys Conference (Industry Track), Belle-
vue, WA, USA, 2026. Copyright 2026 by the author(s).
inference, this corresponds to separating the prefill and de-
code phases of operation. Our work focuses on LLMs as
the primary case study due to their widespread popularity,
but the same principles apply to multimodal models.
The design space for disaggregation is broad and highly
dependent on traffic characteristics. Unlocking performance
gains through disaggregation requires careful decisions
around model sharding, concurrency, and rate matching be-
tween phases to balance throughput and interactivity trade-
offs. In this work, we systematically quantify the search
space for LLM disaggregation and examine the system-level
trade-offs and implications within this emerging landscape.
This paper seeks to clarify the practical aspects of disag-
gregated serving and to provide design guidance for large-
scale deployments. While disaggregation holds significant
promise for improving LLM inference, it also comes with
new optimization challenges. Figure 1 provides an example
of how the benefits of disaggregation, over piggybacked
co-location, can vary significantly across different traffic
patterns – i.e., Input Sequence Length (ISL) and Output
Sequence Length (OSL).
This paper, for the first time, extensively explores the design
space of large-scale disaggregated inference by simulating
millions of desi

## Source: `raw-material/extracted/blasst-dynamic-blocked-attention-sparsity-via-softmax-thresholdi.txt`

# BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/c6ee784cbe46d854843e4c883a3321ef-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/c6ee784cbe46d854843e4c883a3321ef-Abstract-Conference.html
Pages: 17

--- PAGE 1 ---
BLASST: DYNAMIC BLOCKED ATTENTION SPARSITY
VIA SOFTMAX THRESHOLDING
Jiayi Yuan * 1 Cameron Shinn * 2 Kai Xu 3 Jingze Cui 3 George Klimiashvili 3 Guangxuan Xiao 3
Perkz Zheng 3 Bo Li 3 Yuxin Zhou 3 Zhouhai Ye 3 Weijie You 3 Tian Zheng 3 Dominic Brown 3
Pengbo Wang 3 Markus Hoehnerbach 4 † Richard Cai 3 Julien Demouth 3 John D. Owens 2 Xia Hu 1
Song Han 3 Timmy Liu 3 Huizi Mao 3
ABSTRACT
The growing demand for long-context inference capabilities in Large Language Models (LLMs) has intensified
the computational and memory bottlenecks inherent to the self-attention mechanism. To address this challenge,
we introduce BLASST, a drop-in, dynamic sparse attention mechanism that accelerates inference by using only a
fixed scalar threshold to skip attention blocks. Our method targets practical inference deployment by removing
the barriers to adoption present in existing works. As such, BLASST eliminates training requirements, avoids
expensive pre-computation passes, accelerates both prefill and decode across all major attention variants (MHA,
GQA, MQA, and MLA), provides optimized support for modern hardware, and easily integrates into existing
frameworks. This is achieved by reusing online softmax statistics to identify negligible attention scores, skipping
softmax, value block loads, and the subsequent matrix multiplication. We demonstrate the BLASST algorithm by
delivering optimized kernels with negligible latency overhead. Our automated threshold calibration procedure
reveals a simple inverse relationship between optimal threshold and context length, meaning we require only a
single threshold each for prefill and decode per model. Preserving benchmark accuracy, we demonstrate a 1.52×
speedup for prefill at 71.9% sparsity and a 1.48× speedup for decode at 73.2% sparsity on modern GPUs.
1 INTRODUCTION
Large Language Models (LLMs) have revolutionized natu-
ral language processing, achieving remarkable performance
across diverse tasks. However, their practical deployment
faces a critical bottleneck: the quadratic computational com-
plexity of the attention mechanism. As applications increas-
ingly demand longer context windows—from processing
entire codebases (Roziere et al., 2023) to analyzing lengthy
documents (Zeng et al., 2025) and maintaining extended
conversations (Achiam et al., 2023)—this bottleneck be-
comes increasingly severe. Recent models like Deepseek-
R1 (Guo et al., 2025) and Qwen3 (Yang et al., 2025) support
context lengths up to 128K tokens, with some models push-
ing to 1M tokens (Comanici et al., 2025). Yet processing
such long sequences remains computationally prohibitive,
with attention computation dominating both latency and me-
*Equal contribution 1Rice University, Houston, Texas, USA
2University of California, Davis, California, USA 3NVIDIA, Santa
Clara, California, USA 4Meta, Menlo Park, California, USA.
†Work completed while at NVIDIA. Correspondence to: Timmy
Liu <jiliu@nvidia.com>, Huizi Mao <huizim@nvidia.com>.
Proceedings of the 9 th MLSys Conference, Bellevue, WA, USA,
2026. Copyright 2026 by the author(s).
KEEP SKIP KEEPSKIP SKIP KEEP
1
2
3
BLASST Kernel Mainloop
Figure 1. Overview of BLASST. Blocks along a row of the atten-
tion matrix are sequentially processed. We (1) update the running
row max (m(j)) as in FlashAttention, (2) compute the block max
( ˜m(j)) for each Sj block (QK ⊤ j ), and (3) skip subsequent work
if the block max is lower than the running max by more than the
input threshold, ln(λ). Full details can be found in Algorithm 1.

--- PAGE 2 ---
BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding
mory consumption. For a sequence of length n, the atten-
tion mechanism requires O(n2) operations and memory ac-
cesses, making real-world deployment of long-context mod-
els challenging even with state-of-the-art hardware. While
FlashAttention (Dao et al., 2022; Zadouri et al., 2026) and
its successors have optimized memory bandwidth utiliza-
tion through tiling and kernel fusion, they still compute
the full attention matrix, leaving the fundamental quadratic
complexity unaddressed.
Sparse attention methods have emerged as a promising 

## Source: `raw-material/extracted/breaking-the-ice-analyzing-cold-start-latency-in-vllm.txt`

# Breaking the Ice: Analyzing Cold Start Latency in vLLM
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/29416b66c2149872b9d1415a3fd2c5e0-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/29416b66c2149872b9d1415a3fd2c5e0-Abstract-Conference.html
Pages: 19

--- PAGE 1 ---
BREAKING THE ICE: ANALYZING COLD START LATENCY IN VLLM
Huzaifa Shaaban Kabakibo 1 Animesh Trivedi 2 Lin Wang 1
ABSTRACT
As scalable inference services become popular, the cold start latency of an inference engine becomes important.
Today, vLLM has evolved into the de-facto inference engine of choice for many inference workloads. Although
popular, due to its complexity and rapid evolution, there has not been a systematic study on the startup latency of
its engine. With major architectural innovations under it (e.g., the V1 API, introduction of torch.compile),
in this paper, we present the first detailed performance characterization of vLLM startup latency. We break down
the startup process into six foundational steps and demonstrate that this process is predominantly CPU-bound.
Each step exhibits consistent and interpretable scaling trends with respect to model- and system-level parameters,
enabling fine-grained attribution of latency sources. Building on these insights, we develop a lightweight analytical
model that accurately predicts vLLM’s startup latency for a given hardware configuration, providing actionable
guidance for resource planning in large-scale inference environments. All our benchmarking datasets, analysis
tools, and prediction scripts are open-sourced at https://github.com/upb-cn/vllm-startup-profiler.
1 INTRODUCTION
Despite the success of Large Language Models (LLMs)
in various domains (Daivi, 2024; Anastasiya Zharovskikh,
2023; CellStrat, 2023), deploying LLMs at scale still poses
significant challenges with respect to GPU resource provi-
sioning, request scheduling, and performance scaling (Khare
et al., 2025). To address these issues, serverless computing
has emerged as an attractive paradigm for LLM serving (Fu
et al., 2024; Hu et al., 2025; Lou et al., 2025; Qin et al.,
2025; Zeng et al., 2025). In this paradigm, users provide
LLMs while the serverless platform dynamically provisions
resources to match workload variations, enabling a pay-
as-you-go model that enhances cost efficiency by scaling
automatically on-demand. Despite these advantages, server-
less deployments face a critical challenge: cold start la-
tency. Under bursty workloads, cloud providers frequently
spin up new cold LLM container instances to handle traf-
fic spikes, introducing significantly higher latency, often
orders of magnitude greater than serving requests on warm
instances (Zeng et al., 2025; Du et al., 2020; Oakes et al.,
2018). This latency primarily impacts the Time-to-First-
Token (TTFT), a key performance metric in LLM infer-
ence (Agrawal et al., 2024; Zeng et al., 2025; Fu et al.,
2024).
A growing body of work has sought to mitigate the cold start
1Paderborn University, Paderborn, Germany 2IBM Research
Europe, Zurich, Switzerland. Correspondence to: Lin Wang
<lin.wang@uni-paderborn.de>.
Proceedings of the 9 th MLSys Conference, Bellevue, WA, USA,
2026. Copyright 2026 by the author(s).
latency through techniques such as accelerated checkpoint
loading (Fu et al., 2024), reducing runtime initialization
overhead (Akkus et al., 2018; Fuerst & Sharma, 2021; Li
et al., 2022; Roy et al., 2022; Yu et al., 2024), fast state mate-
rialization (Zeng et al., 2025), and pipeline parallelism (Lou
et al., 2025). However, these efforts focus on individual
components of the startup process, with limited analysis
of the process as a whole. This gap hinders our ability to
design scalable and efficient serverless systems to meet the
performance demands of LLM inference requests.
This gap is particularly evident in vLLM (Kwon et al.,
2023), a widely adopted and rapidly evolving open-source
framework for LLM inference. Despite its widespread
adoption, the startup behavior of vLLM still lacks a clear
structural understanding within the community. This is re-
flected in multiple user discussions and issue reports that
attempt to diagnose or mitigate startup latency, often with-
out a shared decomposition of the underlying steps (vLLM
Project, 2025a;b;c;d;e). Only recently has a dedicated
startup-time benchmark been added to the vLLM codebase,
suggesting that this aspect of the system had not yet been
systematical

## Source: `raw-material/extracted/catwild-compiler-autotuning-for-tpu-workloads-in-the-wild.txt`

# CATWILD: Compiler Autotuning for TPU workloads in the Wild
URL: https://proceedings.mlsys.org/paper_files/paper/2026/file/2093ed77c549eda95bd6f7212b735b43-Paper-Conference.pdf
Abstract URL: https://proceedings.mlsys.org/paper_files/paper/2026/hash/2093ed77c549eda95bd6f7212b735b43-Abstract-Conference.html
Pages: 18

--- PAGE 1 ---
CATWILD: COMPILER AUTOTUNING FOR TPU WORKLOADS IN THE WILD
Ignacio Cano 1 Yu Emma Wang 1 Mike Burrows 1 Ziqiang Feng 1 Matheus Camargo 1 Chao Wang 1
David H. Liu 1 Tengyu Sun 1 Alexander Wertheim 1 Arissa Wongpanich 1 Christof Angermueller 1
Hyojun Kim 1 Wenqi Cao * Aleksey Orekhov * Amit Sabne 1 Emma Sevastian 1 Mehrdad Khani 1
Karthik Srinivasa Murthy 1 Berkin Ilbeyi 1 Subhankar Shah 1 Ryan Lefever 1 Arjun Khare 1 Ankit Sinha 1
Peter Ma 1 Matthew Bierbaum 1 Jeremiah Wilke 2 Emily Donahue 1 Sami Abu-El-Haija * Nikhil Sarda *
Vineetha Govindaraj 1 Shobha Vasudevan 3 * Kirill Gugaev 1 Idan Nachman 1 Jie Sun * Jose Baiocchi Paredes 1
Samrat Ghosh 1 Domagoj Babic 4 Zongwei Zhou 4 Naveen Kumar 1 Phitchaya Mangpo Phothilimthana 5 *
ABSTRACT
Compilers play a fundamental role at achieving peak performance for machine learning (ML) workloads. However,
given the diverse nature of workloads and accelerators, compilers’ heuristics and analytical cost models can
result in sub-optimal performance, and thus waste precious datacenter resources. Furthermore, the multitude
of tunable parameters and their complex interplay often make it impossible for human experts to manually find
optimal configurations. In this paper, we present CATWILD, a system that automatically optimizes ML jobs in
Google’s TPU fleet using compiler autotuning techniques. We describe CATWILD’s design and implementation,
and evaluate its performance using a handful of representative metrics. We further report experiences and lessons
learned from its five-year development and operation. To the best of our knowledge, CATWILD represents the
first ML compiler autotuning solution deployed in datacenters at scale. Its successful rollout yielded substantial
benefits, generating tuned configurations for a large portion of Google’s TPU training workloads and achieving
significant chip savings.
1 INTRODUCTION
Optimizing machine learning (ML) workloads for peak per-
formance is a critical endeavor, especially within large-scale
computing environments like Google’s fleet. At the core
of Google’s ML stack lies XLA (Sabne, 2020), a widely
used ML compiler designed to accelerate computations on
various hardware, including CPUs, GPUs, and TPUs. Tradi-
tionally, XLA’s optimizations have relied on a combination
of heuristics and cost models, often requiring manual inter-
vention by engineers to identify and resolve performance
bottlenecks on a case-by-case basis. This manual process in-
volves analyzing performance traces, applying expert knowl-
edge, and conducting numerous experiments, which is time-
consuming and difficult to scale across heterogeneous and
constantly evolving ML environments (Chaudhary et al.,
2020; Jeon et al., 2019; Feng et al., 2023). Worse, the
number of configurable parameters and their complex inter-
actions create an optimization space that is often intractable
for human experts to navigate and reason about (Jia et al.,
1Google 2NVIDIA 3Amazon 4Meta 5OpenAI. *Work done
while at Google. Correspondence to: Ignacio Cano <na-
chocano@google.com>.
Proceedings of the 9 th MLSys Conference (Industry Track), Belle-
vue, WA, USA, 2026. Copyright 2026 by the author(s).
2019a). To overcome these limitations, the concept of com-
piler autotuning emerges as a powerful solution. Instead of
relying solely on default compiler heuristics, autotuning sys-
tematically searches a space of program configurations and
selects the optimal configuration based on a defined perfor-
mance metric (Adams et al., 2019; Chen et al., 2018a; Zheng
et al., 2020a; Phothilimthana et al., 2021). However, given
that the landscape of ML workloads is highly dynamic, with
models, datasets, and hardware targets rapidly changing,
one-off autotuned-based optimizations can quickly become
sub-optimal, highlighting the need for an adaptive system
that can automatically and continuously improve workload
efficiency over time (Weng et al., 2022).
Based on these observations, we designed and implemented
CATWILD, a system that automatically tunes the top TPU
training workloads in Google’s fleet. CATWILD bor-
rows ideas from traditional feedback directed optimizations
(FDO) to mak
