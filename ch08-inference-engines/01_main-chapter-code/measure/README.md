# Chapter 8 measurements

Every measured number in chapter 8, "Inference engines as systems", comes from this folder,
run on one NVIDIA L4 with Qwen/Qwen2.5-7B-Instruct, FP8 weights and the KV cache in bf16,
at 131,072 tokens. Each measurement is a subcommand of `run.py` and writes
`results/<id>.json`: the measured values, each timing as the median of 5 runs with its
spread, the prediction written before the run, and a run log (host processor, vCPUs and
memory, card, driver, CUDA, engine versions, every command).

```
run.py           the entry point: --list, one id, all, prepare, report; --dry-run on every one
engines.py       vLLM 0.30.0, SGLang 0.5.20 and TensorRT-LLM 1.2.1 behind one interface
session.py       the 6-turn session's prompts as token ids, the same for every engine
quantize_fp8.py  TensorRT-LLM's FP8 checkpoint, made once with ModelOpt
fixtures.md      each prediction of the plan with the subcommand and field that measures it
test_run.py      parsers, commands, the simulator's counts, both streaming readers; no GPU
../radix.py      the 2 prefix caches on a laptop: `python radix.py session`
../beneath/      the pass-through attention backend plugin of section 8.5
```

It reuses chapter 6's `vlog.py` (vLLM's log lines), `prompts.py` (the corpus and the
planted-fact check) and `engine.py` (the YaRN override), and the mini-session's
`measure.py` for `baseline.json`.

## On the Mac first

```bash
python3 test_run.py              # 18 tests, no GPU
python3 run.py all --dry-run     # every command each id would run
python3 ../radix.py session      # the counts m04 predicts, both structures
```

## On the L4

The host needs 32 GiB of memory or more for m04's 14 GiB host tier, and 8 logical
processors or more for m02's 8-vCPU arm. Each engine goes in its own environment, because
their PyTorch pins differ:

```bash
uv venv ~/venvs/vllm   && uv pip install -p ~/venvs/vllm   vllm==0.30.0 arctic-inference==0.1.1 fastokens
uv venv ~/venvs/sglang && uv pip install -p ~/venvs/sglang "sglang==0.5.20"
uv venv ~/venvs/trtllm && uv pip install -p ~/venvs/trtllm tensorrt_llm==1.2.1 \
    --extra-index-url https://pypi.nvidia.com
~/venvs/vllm/bin/pip install -e ../beneath          # m05's plugin
```

SGLang 0.5.20 ships for CUDA 13 only, so the driver must be R580 or newer. Then:

```bash
B="--vllm-bin ~/venvs/vllm/bin --sglang-bin ~/venvs/sglang/bin --trtllm-bin ~/venvs/trtllm/bin"
~/venvs/vllm/bin/python run.py prepare $B                    # the YaRN copy of the model
~/venvs/trtllm/bin/python quantize_fp8.py models/qwen2.5-7b-yarn models/qwen2.5-7b-yarn-fp8
~/venvs/vllm/bin/python run.py m01 $B                        # first and alone
```

Read `results/m01.json` against the plan's surprises 1 and 2 before anything else runs. m01
sets m04's pool, and says for each engine whether it takes token ids, reports cached
tokens and empties its cache on a reset call. Then `run.py all $B --skip-existing`, and
`run.py report`, which prints each prediction beside its result and writes the session's
total wait into the mini-session's `baseline.json`.

## What is not checked on the Mac

Nothing here has run on a card. Every flag was read in its engine's source at the pinned
version, and the tests check that each command uses only those flags; whether each engine
accepts them together on the L4 is what m01 finds out. Three things m01 settles that the
source did not: whether SGLang reads YaRN from the copied config.json, whether TensorRT-LLM
1.2.1 starts on the L4 at all (NVIDIA's hardware list names L20, L40 and L40S), and whether
TensorRT-LLM's server reports cached tokens and takes token ids.
