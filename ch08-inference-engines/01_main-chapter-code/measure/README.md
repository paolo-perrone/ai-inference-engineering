# Chapter 8 measurements

Every measured number in chapter 8, "Inference engines as systems", comes from this folder,
run on one NVIDIA L4 with Qwen/Qwen2.5-7B-Instruct, FP8 weights and the KV cache in bf16,
at 131,072 tokens. Each measurement is a subcommand of `run.py` and writes
`results/<id>.json`: the measured values, each timing as the median of 5 runs with its
spread, the prediction written before the run, and the host, card, versions and commands.

```
session.sh       the whole rented session: installs, smoke, every id, then it stops the pod
run.py           the entry point: --list, one id, all, prepare, report; --dry-run on every one
budget.py        the session's clock: it ends at 530 minutes or $6.10, whichever is first
engines.py       vLLM 0.30.0, SGLang 0.5.20 and TensorRT-LLM 1.2.1 behind one interface
session.py       the prompts, as token ids and as text that tokenizes back to them
host_stages.py   the tokenizers and the block hashing, timed in their own process
quantize_fp8.py  TensorRT-LLM's FP8 checkpoint, made once with ModelOpt
simulate.py      the whole session on a simulated card: its minutes, and the failure tests
fixtures.md      each prediction of the plan with the field that measures it
test_run.py      the tests; no GPU
../radix.py      the 2 prefix caches on a laptop: `python radix.py session`
../beneath/      the pass-through attention backend plugin of section 8.5
```

It reuses chapter 6's `vlog.py` (vLLM's log lines), `prompts.py` (the corpus and the
planted-fact check) and `engine.py` (the YaRN override), and the mini-session's
`measure.py` for `baseline.json`.

## On a laptop first

```bash
python3 test_run.py              # every test, about 40 seconds
python3 run.py all --dry-run     # every command each id would run
python3 simulate.py              # the minutes each id takes as coded, and the cost
```

## On the L4

The machine: one L4 with 32 GiB of memory or more for m04's 14 GiB host tier, 8 logical
processors or more for m02, driver R580 or newer for CUDA 13, Ubuntu 24.04, a 100 GB
container disk and a 10 GB volume at `/workspace`. The models and the 3 environments go on
the container disk, which a stopped pod erases and does not bill. Put this repository on the
volume, where the results survive the stop.

1. Create the pod with its stop time (`stopAt`) 15 minutes ahead, and have its own start
   command clone this repository to `/workspace` and run
   `tmux new -d -s ch08 'SESSION_START=<when the pod was created, date +%s> bash session.sh > /workspace/session.out 2>&1'`.
   A pod that waits for a command from a laptop bills while it waits.
2. Move the stop time to the session's end only once `/workspace/session.out` says "the
   session ends in". If the session never starts, Runpod stops the pod after 15 minutes.
3. Copy `results/*.json` off as they land, and `ch08-results.tgz` at the end. The script
   stops the pod itself, whether it finished, failed or ran out of time.
4. Delete the pod once the results are copied. A stopped pod still bills its volume.

`session.sh` installs the 3 engines side by side and runs `run.py all`, which opens with
`smoke`: the host, the imports, then one start and 3 requests of 40,000 tokens on each
engine. That length is past the model's shipped 32,768, so an answer proves the length
limit is gone, and the third request follows a reset sent the moment the second one closes.
A failed host, vLLM or SGLang stops the pod there. A failed TensorRT-LLM is recorded and
left out, because the chapter stands without its run.

## What a failure costs

Each result file holds arms, one for each engine or server, and is written after every arm
and every pass. A failure keeps what came before it, the next arm runs, and running the same
id again does only what is missing. `ok` is true only when every arm has its numbers.

- **Time.** The clock is read before every start, pass and request. A request gets 5 minutes
  and a start gets 15. `timeout` in `session.sh` ends the steps even when a script hangs.
- **A used cache.** Between passes the engine has to accept a reset, asked again for a
  minute, or the server restarts. The pass's first turn then has to find 0 cached tokens and
  take longer than the L4 needs to compute it, or the pass is thrown away.
- **A wrong length.** Every reply has to report the prompt length that was sent and the
  answer length that was asked.
- **A leftover process.** Stopping a server waits for every process it started, and the next
  start waits for an empty card.
- **A small pool.** m04 leaves out an engine whose own pool is under 97 percent of vLLM's.
  Pinning every engine down to it would print another session.

## What is not checked on a laptop

Until `results/smoke.json` says `ok`, no engine has answered a request on the card. Every
flag was read in its engine's source at the pinned version. The smoke run settles what the
source cannot: whether SGLang's forward pass fits in the 2.2 GiB its raised memory share
leaves, whether TensorRT-LLM 1.2.1 starts on the L4 at all (NVIDIA's hardware list names L20,
L40 and L40S), and whether the host tier lets go of its blocks when it is asked to.
