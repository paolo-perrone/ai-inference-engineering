# Chapter 4 measurements

Every measured number in chapter 4, each on the machine it needs. One entry point, one
subcommand per measurement, one result file each:

```
python run.py --list                  # the ids for a rented NVIDIA L4, in run order
python run.py --list --machine spark  # the ids for another machine: l4, spark, amd, api, none
python run.py m01                     # writes results/m01.json, over the book's run
python run.py all --machine l4        # every L4 id; one failure is recorded and the rest run
python run.py all --dry-run --machine amd   # no GPU: prints every command and checks the config
python test_run.py                    # parser and contract tests, no GPU
python run.py compare m02 --against ~/ch4-mine   # your run beside the book's; exit 1 past 15 percent
```

Each `results/<id>.json` holds the measured values under `fields`, medians of 5 runs with their
spread (max minus min), every command that ran, and a run log: the accelerator and its driver
(nvidia-smi or rocm-smi), the CPU model, cores and host memory, and the vLLM, PyTorch,
transformers and accelerate versions. A failed or incomplete measurement still writes its file,
with `error` or `missing_fields` saying what is missing.

**Your run overwrites the book's.** `results/` holds the runs chapter 4 prints. Set `CH4_RESULTS=~/ch4-mine` before running to write yours elsewhere and keep both, then compare the two files' `fields`.

Pins: vLLM 0.30.0, PyTorch 2.13.0, transformers 5.17.0, accelerate 1.16.0, llama.cpp v1.0.0,
`Qwen/Qwen2.5-7B-Instruct` in bf16, greedy, the mini-session's first turn (1,457 prompt tokens
by chapter 2's estimate, 180 output tokens). The vLLM runs use chapter 2's harness in
`examples/mini-session/measure.py`: prefix caching off, `--generation-config vllm`,
`temperature: 0` and `ignore_eos`.

## The measurements

Minutes are estimates for a first run, model already downloaded, not measurements.

| Id | What it measures | Machine | Est. min |
|---|---|---|---|
| m04 | Output tokens per dollar on the L4 at a batch of one, from chapter 2's measured 56.77 ms step, at chapter 2's 0.71 dollars an hour (89,315) and at the 0.69 Runpod listed on 2026-12-07, the price chapter 4 prints (91,904) | none | 0 |
| m01 | The offload ablation. Host memory bandwidth (a STREAM-style triad at 2 and 4 threads and at all threads) and host-to-GPU bandwidth (pinned and pageable). Then llama.cpp's decode step with 0, 7 and 14 of 28 layers in host memory, each at 2 and at 4 CPU threads, and the thread verdict. Then the same 3 splits in transformers, where accelerate copies CPU-mapped layers to the GPU every pass | rented L4, more than 16 GB of host memory | 45 |
| m03 | TTFT and decode step at the default power limit, 50 W and the card's minimum, with the SM clock, memory clock, power draw and applied limit sampled every 0.5 s. Each cap is read back after it is set, a cap the card did not apply is recorded as that cap's error, and the limit the card had before the run is restored. A machine whose driver prints no power limit records `unsupported` | rented L4 with root (the DGX Spark's driver prints no power limit; m07 is its version) | 10 |
| m02 | Chapter 2's command on a DGX Spark: decode step, TTFT, the bandwidth the step reaches as a share of 273 GB/s, and the prefill TFLOPS its TTFT implies, since NVIDIA prints no dense bf16 rate for the Spark | DGX Spark | 15 |
| m05 | The fixture under vLLM 0.30.0 on ROCm twice: default flags with every inherited `VLLM_ROCM_USE_AITER*` variable cleared, then `VLLM_ROCM_USE_AITER=1` with AITER's linear, Triton GEMM and RMSNorm kernels switched off and `--attention-backend ROCM_AITER_FA`, so the 2 runs differ in attention only. Each run times the mini-session's prompt and a 32,000-token prompt, where the 2 backends split by 1.49 times in TTFT. It records the startup log line naming each run's backend and every `VLLM_*` variable in effect. `results/m05-2026-11-27.json` is the earlier, identical run the chapter compares the decode step against | rented AMD Instinct MI350X (gfx950), in the container `vllm/vllm-openai-rocm:v0.30.0` | 25 |
| m06 | One 180-token answer from Groq's and Cerebras's APIs, timed from outside: TTFT and the step per token | API keys in `GROQ_API_KEY` and `CEREBRAS_API_KEY`, the model in `CH4_GROQ_MODEL` and `CH4_CEREBRAS_MODEL` | 2 |
| m07 | The mini-session's 2 phases under a locked SM clock: TTFT and decode step at the driver's own clock, then with the SM clock locked at 1,800, 1,400, 1,000 and 600 MHz (`nvidia-smi -lgc`), the SM clock and power draw sampled every 0.5 s, and the driver's clock restored (`nvidia-smi -rgc`). A power cap acts by lowering the SM clock, and the DGX Spark's driver prints no power limit, so the lock sets that lever directly. A lock the clock did not follow is recorded as that lock's error. Needs `sudo -v` first in the same terminal | DGX Spark (`--machine spark`) | 12 |

A failed arm, cap or provider is recorded in its own entry and the others still run, and a measurement with any entry missing is marked incomplete.

`run.py --list` prints the L4 ids, so `examples/colab/run_all.py` runs m04, m01 and m03 in the
same rented L4 session as the other chapters. m02 and m07 run on a DGX Spark with `--machine spark`,
m05 with `--machine amd` and m06 with `--machine api`. On an Arm host such as the Spark, every vLLM start adds
`--kv-cache-memory-bytes 8589934592` (8 GiB), because vLLM's default 92 percent share would also
claim the memory the CPU and the operating system use.

## What each flag does, read from the source

- **llama.cpp v1.0.0.** `-ngl 29,22,15` puts 0, 7 and 14 layers in host memory with the output
  head on the GPU: `src/llama-model.cpp` sets `i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0)`
  and counts the head as layer 28. `-p 0 -n 180 -d 1457` times 180 generated tokens after a
  1,457-token context, and the depth prefill runs before the timer starts
  (`tools/llama-bench/llama-bench.cpp`). `-nopo 1` turns off op offload, so the CPU computes the
  layers it holds. The run builds llama-bench with CUDA and converts the model with
  `convert_hf_to_gguf.py --outtype bf16`, both at the tag, and refuses a clone at another tag.
  The converter's requirements pin their own torch and transformers, so they install into a venv
  under `results/raw/` and never into the interpreter the measurements use.
- **The thread verdict and the prediction check.** The verdict compares the 7-layer step at 2 and 4
  threads (`holds` within 5 percent, else `shortens`). On some servers host bandwidth itself rises with
  threads, so the verdict alone cannot separate memory from compute. The prediction check settles it:
  for every split and thread count it predicts the step from the all-GPU step plus the host's layers
  over the host bandwidth measured at that thread count, and records measured over predicted.
  `CH4_REUSE_RAW=1 python run.py m01` rebuilds the fields from a finished run's files with no GPU.

- **accelerate 1.16.0.** A layer the device map sends to the CPU is copied to the GPU before
  every forward pass (`big_modeling.py`, lines 396 to 401), so the transformers arm times the
  PCIe link. It runs greedy with Qwen's repetition penalty of 1.05 turned off, as vLLM's
  `--generation-config vllm` does.
- **vLLM 0.30.0 on ROCm.** `vllm/platforms/rocm.py`, `_get_backend_priorities`, lists
  `ROCM_ATTN` first for a decoder model; `VLLM_ROCM_USE_AITER` defaults to off (`envs.py`), and
  with it on, `ROCM_AITER_FA` still ranks below `ROCM_ATTN`, so the second run names it with
  `--attention-backend`.
- **Reasoning models over the APIs.** A `reasoning` or `reasoning_content` delta counts as a token
  arriving, since `completion_tokens` counts both kinds; the result records whether any arrived.
- **Not checked against their documentation:** the Groq and Cerebras request fields
  (`max_completion_tokens`, `stream_options`). A refused field shows as the run's error.
