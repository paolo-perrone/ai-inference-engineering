# The inference engineering glossary

Every term used in *AI Inference Engineering: Serving LLMs in Production*
(Manning, in progress), defined once, in one place you can link to.

**The rule for every entry: if a term has a formula, the formula is here and it is worked
on a real model.** A glossary that says "the KV cache stores keys and values for previous
tokens" has told you nothing you could act on. One that shows 84 GB for Llama 70B at 128k
context, against 140 GB of weights, has told you why your batch size is what it is.

**Why this lives in a repo rather than only in the book's appendix.** A definition you can
link to is worth more than a definition you can cite. An engineer who never buys the book
can still get the answer, and a reader can send a colleague a URL rather than a page
number.

## Status

**The index below is complete. The entries are being written.**

Each term gets its entry as its chapter gets written, never in a separate pass at the end.
A term defined by someone who has just spent a week inside the mechanism reads differently
from one defined from memory, and the difference is the whole value of the thing.

180 terms, twelve chapters. If you want a particular entry written next, open an issue
naming the term.

---

## Part 1. Foundations

### Chapter 1. Why inference is its own discipline

Context window · Cost per completed task · Cost per token · Goodput · Inference · Inference engineering · ISL and OSL · Latency · Little's Law · Percentile (p50, p90, p99) · Prefill-heavy and decode-heavy · Prompt · Serving · Tail latency · Throughput · Time per output token (TPOT) · Time to first token (TTFT) · Token

### Chapter 2. How GPUs run models

Arithmetic intensity · Compute-bound · CUDA core · CUDA graph · FLOPs against FLOPS · GDDR against HBM · HBM · Kernel · Kernel launch overhead · L1 and L2 cache · Machine balance point · Memory bandwidth · Memory-bound · Occupancy · Ops:byte ratio · Overhead-bound · Register file · Roofline model · SRAM · Streaming multiprocessor (SM) · Tensor core · TFLOPS · Thread block · VRAM · Warp

### Chapter 3. The forward pass and the kernels that run it

Attention head · Autoregressive generation · Causal mask · Decode · Decoder-only · Embedding · Feed-forward network · FlashAttention · Forward pass · Hidden state · Kernel fusion · Layer normalisation · Logits · Matrix-matrix against vector-matrix · Memory round trip · Prefill · Query, key, value · Residual stream · Sampling, temperature, top-k, top-p · Softmax · Tiling · Tokenizer · Transformer block

### Chapter 4. The accelerator landscape

Compiler-first · CPU offload · CUDA moat · Dense versus sparse FLOPS · Inferentia and Trainium · MIG · NPU · NVLink, NVSwitch, InfiniBand · ROCm · Systolic array · Thermal and power budget · TPU · Unified memory

Every entry below is worked on the book's mini-session: the first turn of the coding agent, about 1,457 prompt tokens and 180 output tokens from Qwen2.5-7B-Instruct in bf16, which streams 14.1 GB of weights per decode step and does about 19 trillion operations in prefill.

#### Compiler-first

A chip whose compiler turns the whole forward pass into one program per input shape before serving, instead of launching kernels one by one at run time. Google's TPU and Amazon's Trainium work this way. The price is the shape: a request is padded to the next compiled shape, and a shape nobody compiled cannot run until it is compiled. On Trainium2, the mini-session's 1,457 prompt tokens pad to 2,048, about 41 percent more prefill work. A decode program compiled for 131,072 tokens streams 21.6 GB per step at batch one against the 14.2 GB the request needs, a floor of 7.5 ms against 4.9 at 2.9 TB/s. Every context bucket you add trims those bytes and adds a program to compile: 6 batch buckets times 7 context buckets is 42 decode programs.

#### CPU offload

Keeping some of a model's layers in the host's memory when the GPU cannot hold them all. A decode step then takes the sum of 2 divisions:

    step = GPU bytes / bandwidth the GPU reached + host bytes / host bandwidth

On an L4 with 7 of 28 layers on the host at 2 CPU threads: 10.85 GB at 255 GB/s is 42.6 ms, plus 3.25 GB at 56.3 GB/s is 57.7 ms, so 100.3 ms predicted. llama.cpp v1.0.0 measured 110.0 ms, against 55.4 with every layer on the GPU. Measure the host's bandwidth at the engine's thread count: at 4 threads it read 99.4 GB/s. A tool that copies the host's layers to the GPU on every pass crosses PCIe instead; transformers 5.17.0 took 349.8 ms for the same split.

#### CUDA moat

NVIDIA's head start in software, which shows up on another vendor's card as the kernel each job gets. Price it for one model on one card: read which kernel the engine picked, time the alternatives, and compare at the prompt lengths you serve. On an AMD Instinct MI350X under vLLM 0.30.0, the default attention backend gave Qwen2.5-7B a time to first token of 1.00 s on a 32,000-token prompt, and AMD's own FlashAttention, named with 1 flag and 4 environment variables, gave 0.673 s: 1.49 times. At the mini-session's 1,457 tokens the 2 tied, because attention is about 2 percent of prefill's operations there and a third at 32,000.

#### Dense versus sparse FLOPS

A vendor's peak rate is often quoted with sparsity, twice the dense rate that a model's ordinary matrix multiplications can reach. Divide prefill by the dense rate. NVIDIA's RTX PRO 4500 Blackwell Server Edition page prints 406 bf16 TFLOPS with no sparsity label; the dense rate is 202. The mini-session's 19 trillion operations give a prefill floor of 94 ms at 202, and 47 ms at 406, an answer twice too fast.

#### Inferentia and Trainium

Amazon's accelerators, built around large matrix units that the Neuron compiler programs ahead of time, fed from PyTorch or JAX model code; see compiler-first. The Neuron documentation lists Trainium2 at 96 GiB of HBM, 2.9 TB/s and 667 dense bf16 TFLOPS, a balance point of about 230 operations per byte, so the bandwidth and compute divisions apply unchanged: a decode floor of 4.9 ms for the mini-session's 14.1 GB. What sets the chip apart is the compiled shape, not the silicon.

#### NPU

A neural processing unit: a small accelerator for matrix work beside a CPU and an integrated GPU on one chip, all reading one shared memory. AMD's Ryzen AI software splits a model by phase in what AMD calls hybrid mode: the NPU runs prefill, and the integrated GPU runs decode. Each division then belongs to one processor:

    prefill time = prefill operations / NPU TFLOPS
    decode step  = bytes per step / bandwidth the GPU reaches in the shared memory

#### ROCm

AMD's counterpart to CUDA: the driver, compiler and libraries that run code on its Instinct cards. vLLM publishes a ROCm build as the container image `vllm/vllm-openai-rocm:v0.30.0`, and it starts from the same command as on an NVIDIA card. Its default kernels can differ from NVIDIA's: AMD's tuned AITER kernels stay off until `VLLM_ROCM_USE_AITER=1`, which also turns on AITER's matrix-multiplication and RMSNorm kernels unless 3 more variables switch them off, and its FlashAttention runs only when named with `--attention-backend ROCM_AITER_FA`. See CUDA moat for what that default cost.

#### Thermal and power budget

The watts and the temperature a GPU may reach. The driver enforces both by lowering the SM clock, and the field `clocks_event_reasons.active` in nvidia-smi says which reason is acting. A lower clock slows compute-bound prefill and leaves memory-bound decode nearly alone. On a DGX Spark under vLLM 0.30.0, locking the SM clock at 1,400 MHz (a median of 1,397 against the driver's 2,567) took the mini-session's time to first token from 0.264 s to 0.381, 44 percent longer, while the decode step went from 72.34 ms to 73.84, about 2 percent. At 1,800 MHz the GPU's power reading fell from 36.1 to 16.2 W for a 1 percent longer step. A capped or hot GPU delays the first token most.

#### TPU

Google's tensor processing unit, a compiler-first chip programmed through XLA. The TPU v5e documentation lists 197 TFLOPS, 819 GB/s and 16 GiB of HBM, a balance point of about 240 operations per byte. For the mini-session, its floors are 17 ms per decode step and 96 ms of prefill. The TPU plugin for vLLM pads token counts by doubling from one compiled size to the next, and every padded size is a program compiled at warmup.

#### Unified memory

One memory pool shared by a chip's CPU and GPU. A decode step reads every byte at the pool's bandwidth, so its floor is one division, and whatever the CPU and the operating system hold comes out of the model's memory. NVIDIA's DGX Spark holds 128 GB of LPDDR5x at 273 GB/s: a floor of 51.6 ms for the mini-session's 14.1 GB, against 47 ms on an L4 with 24 GB at 300 GB/s. Measured under vLLM 0.30.0, the Spark's step took 71.79 ms against the L4's 56.77, and it held a 131,072-token session the L4 cannot. Size its KV cache in bytes with `--kv-cache-memory-bytes`, because the engine's default share of memory counts the CPU's part of the pool too.

## Part 2. Serving a single model

### Chapter 5. Model-level optimization

Acceptance rate · Calibration set · Constrained generation · Distillation · Draft model · FP16 and BF16 · FP8 · INT4 and INT8 · Perplexity against task accuracy · Pruning · Quantization-aware training versus post-training quantization · Response caching · Speculative decoding · Weight-only quantization

### Chapter 6. The KV cache

Attention complexity · Block table · Cache hit rate · Fragmentation · Grouped-query attention (GQA) · KV cache eviction · KV cache size · KV head · KV quantization · Multi-head attention (MHA) · Multi-query attention (MQA) · PagedAttention · Prefix caching · Sliding-window attention · Streaming attention

### Chapter 7. Batching and scheduling

Admission control · Arrival rate · Batch size · Chunked prefill · Continuous batching · Dynamic batching · Generation stall · Head-of-line blocking · Iteration-level scheduling · Preemption · Queueing · Scheduler · Static batching · Token budget

### Chapter 8. Inference engines as systems

Cascade and routing · Engine · Kernel backend · KV manager · LoRA adapter · Multi-LoRA serving · Multi-tenancy · RadixAttention · Request lifecycle · SGLang · TensorRT-LLM · The build-buy line · vLLM

## Part 3. Scale

### Chapter 9. Multi-GPU parallelism

Activation memory · Capacity factor · Communication volume · Context and sequence parallelism · Data parallelism · Expert parallelism · Expert routing · Mixture of experts (MoE) · Pipeline parallelism · Sharding · Tensor parallelism

### Chapter 10. Coordination and cluster scale

All-reduce, all-gather, all-to-all · Bandwidth against latency in a fabric · Collective operation · Disaggregated prefill and decode · Interconnect topology · KV cache transfer · Load balancing · NCCL · Overlap of communication and compute · Prefill-decode disaggregation · Ring and hierarchical collectives

## Part 4. Production

### Chapter 11. Operating inference in production

Autoscaling · Cold start · Determinism under batching · Hot swap · Load generator · MLPerf Inference · Model deprecation · Model FLOPs utilisation (MFU) · NCCL hang · Nondeterminism · Service tier · Showback and chargeback · Silent failure · SLO and SLA · Straggler · Tokenizer fertility · Warm pool · Weight loading

### Chapter 12. Designing an inference system end to end

Capacity planning · Error budget · Headroom · SLO · Workload characterisation
