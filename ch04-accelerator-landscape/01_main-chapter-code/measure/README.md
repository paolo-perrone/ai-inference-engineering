# Chapter 4 measurements

Every measured number in chapter 4, each on the machine it needs. One entry point, one
subcommand per measurement, one result file each:

```
python run.py --list                  # the ids for a rented NVIDIA L4, in run order
python run.py --list --machine spark  # the ids for another machine: l4, spark, amd, api, none
python run.py m01                     # writes results/m01.json
python run.py all --machine l4        # every L4 id; one failure is recorded and the rest run
python run.py all --dry-run --machine amd   # no GPU: prints every command and checks the config
python test_run.py                    # parser and contract tests, no GPU
```

Each `results/<id>.json` holds the measured values under `fields`, medians of 5 runs with their
spread (max minus min), every command that ran, and a run log: the accelerator and its driver
(nvidia-smi or rocm-smi), the CPU model, cores and host memory, and the vLLM, PyTorch,
transformers and accelerate versions. A failed or incomplete measurement still writes its file,
with `error` or `missing_fields` saying what is missing.

Pins: vLLM 0.30.0, PyTorch 2.13.0, transformers 5.17.0, accelerate 1.16.0, llama.cpp v1.0.0,
`Qwen/Qwen2.5-7B-Instruct` in bf16, greedy, the mini-session's first turn (1,457 prompt tokens
by chapter 2's estimate, 180 output tokens). The vLLM runs use chapter 2's harness in
`examples/mini-session/measure.py`: prefix caching off, `--generation-config vllm`,
`temperature: 0` and `ignore_eos`.

## The measurements

Minutes are estimates for a first run, model already downloaded, not measurements.

| Id | What it measures | Machine | Est. min |
|---|---|---|---|
| m04 | Output tokens per dollar on the L4 at a batch of one, from chapter 2's measured 56.77 ms step and 0.71 dollars an hour | none | 0 |
| m01 | The offload ablation. Host memory bandwidth (a STREAM-style triad at 2 and 4 threads and at all threads) and host-to-GPU bandwidth (pinned and pageable). Then llama.cpp's decode step with 0, 7 and 14 of 28 layers in host memory, each at 2 and at 4 CPU threads, and the thread verdict. Then the same 3 splits in transformers, where accelerate copies CPU-mapped layers to the GPU every pass | rented L4, more than 16 GB of host memory | 45 |
| m03 | TTFT and decode step at the default power limit, 50 W and the card's minimum, with the SM clock, memory clock and power draw sampled every 0.5 s; the limit is restored at the end | rented L4 with root, or a DGX Spark | 10 |
| m02 | Chapter 2's command on a DGX Spark: decode step, TTFT, the bandwidth the step reaches as a share of 273 GB/s, and the prefill TFLOPS its TTFT implies, since NVIDIA prints no dense bf16 rate for the Spark | DGX Spark | 15 |
| m05 | The fixture under vLLM 0.30.0 on ROCm twice: default flags, then `VLLM_ROCM_USE_AITER=1` with `--attention-backend ROCM_AITER_FA`; the startup log line naming each run's backend | rented MI300X or MI355X | 25 |
| m06 | One 180-token answer from Groq's and Cerebras's APIs, timed from outside: TTFT and the step per token | API keys in `GROQ_API_KEY` and `CEREBRAS_API_KEY`, the model in `CH4_GROQ_MODEL` and `CH4_CEREBRAS_MODEL` | 2 |

`run.py --list` prints the L4 ids, so `examples/colab/run_all.py` runs m04, m01 and m03 in the
same rented L4 session as the other chapters. m02, m05 and m06 run on their own machines with
`--machine spark`, `--machine amd` and `--machine api`.

## What each flag does, read from the source

- **llama.cpp v1.0.0.** `-ngl 29,22,15` puts 0, 7 and 14 layers in host memory with the output
  head on the GPU: `src/llama-model.cpp` sets `i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0)`
  and counts the head as layer 28. `-p 0 -n 180 -d 1457` times 180 generated tokens after a
  1,457-token context, and the depth prefill runs before the timer starts
  (`tools/llama-bench/llama-bench.cpp`). `-nopo 1` turns off op offload, so the CPU computes the
  layers it holds. The run builds llama-bench with CUDA and converts the model with
  `convert_hf_to_gguf.py --outtype bf16`, both at the tag.
- **The thread verdict.** If the 7-layer step at 4 threads stays within 5 percent of the step at
  2 threads, the verdict is `holds`: the CPU's layers wait on memory, and the chapter's 2-term sum
  stands. Otherwise `shortens`: the CPU's arithmetic sets the second term. The 5 percent is this
  folder's choice; the ratio is recorded beside it.
- **accelerate 1.16.0.** A layer the device map sends to the CPU is copied to the GPU before
  every forward pass (`big_modeling.py`, lines 396 to 401), so the transformers arm times the
  PCIe link.
- **vLLM 0.30.0 on ROCm.** `vllm/platforms/rocm.py`, `_get_backend_priorities`, lists
  `ROCM_ATTN` first for a decoder model; `VLLM_ROCM_USE_AITER` defaults to off (`envs.py`), and
  with it on, `ROCM_AITER_FA` still ranks below `ROCM_ATTN`, so the second run names it with
  `--attention-backend`.
- **Not checked against their documentation:** the Groq and Cerebras request fields
  (`max_completion_tokens`, `stream_options`). A refused field shows as the run's error.
