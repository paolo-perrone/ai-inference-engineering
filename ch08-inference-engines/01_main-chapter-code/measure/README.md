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
boot.sh          the pod's start command: it runs the session on the expected commit or stops the pod
first_run.sh     the 15-minute run that comes first: can a pod stop itself, and say why it failed
stop_pod.py      stops the pod with the pod's own key, with or without runpodctl (chapter 11's)
last_words.py    before the stop: a stop time 10 minutes away, and what failed in the pod's name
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
python3 test_run.py              # every test, about 2 and a half minutes
python3 run.py all --dry-run     # every command each id would run
python3 simulate.py              # the minutes each id takes as coded, and the cost
```

## The small run first

Before the session, 15 minutes at most and $0.18 at the L4's $0.69 an hour (read 2026-12-25). It
runs on the stopped pod of the fourth start, `aie-ch08-l4-d`, whose start command sees that its
session ended and starts nothing. It starts a rented machine, so it needs its own yes. On the
computer that rents, with the account's key in `RUNPOD_API_KEY`:

```bash
bash first_run.sh card
```

1. It starts the pod, with a stop time 15 minutes ahead in the same call, and copies this
   folder's `stop_pod.py` and `last_words.py` over the pod's.
2. It copies the end of the fourth start, `smoke-sglang.log`, off the pod. When that log does not
   say the card ran out of memory, it stops the pod and ends: the fix answers another fault.
3. It runs `stop_pod.py --check` on the pod and keeps both of Runpod's raw answers, the key hidden.
4. It runs `last_words.py`, reads the pod's new name, and says whether the new name restarted the
   container.
5. It runs `stop_pod.py`. That passed when Runpod lists the pod as `EXITED` before its stop time.

It prints `1 of 4` to `4 of 4`, each `PASSED` or not, and keeps everything in
`results/first-run-<time>/`. The pod stays, stopped, with its volume.

When that machine has no free card, the first line prints Runpod's refusal. Then:

```bash
bash first_run.sh cpu
```

It does steps 3 to 5 on a new processor-only pod, $0.06 an hour (read 2026-12-25), 2 cents, and
deletes that pod once it has stopped itself. Step 2 stays open until the card's pod starts.

What it says decides what is next:

- **4 of 4 passed:** the session can be rented.
- **Only `2 of 4` failed:** a pod's key may stop a pod and not read it. The session would then
  refuse every pod, so `why_not` in `stop_pod.py` has to accept the answer seen here first.
- **`4 of 4` failed:** rent nothing. The script asks for the stop with the account's key as well.

## On the L4

The machine: one L4 with 32 GiB of memory or more for m04's 14 GiB host tier, 8 logical
processors or more for m02, driver R580 or newer for CUDA 13, Ubuntu 24.04, a 100 GB
container disk and a 10 GB volume at `/workspace`. The models and the 3 environments go on
the container disk, which a stopped pod erases and does not bill. Put this repository on the
volume, where the results survive the stop.

1. Push the branch, then see that GitHub holds the commit to run. Both lines print the same one:

   ```bash
   git rev-parse HEAD
   git ls-remote origin measure-first-ch08 | cut -f1
   ```
2. Create the pod with its stop time (`stopAt`) 15 minutes ahead in the same call. Its command
   (`cmd`) is `["bash", "-c", <the text of boot.sh>]`, and its variables hold `CH08_COMMIT`, that
   commit, and `CH08_USED_S`, the seconds of the $6.10 limit that earlier pods already spent, or 0
   for a full session. This prints both parts as JSON:

   ```bash
   python3 -c 'import json, sys; print(json.dumps({"cmd": ["bash", "-c", sys.argv[1]], "env": {"CH08_COMMIT": sys.argv[2], "CH08_USED_S": sys.argv[3]}}))' "$(cat boot.sh)" "$(git rev-parse HEAD)" 0
   ```

   `boot.sh` clones this repository to `/workspace`. When the commit it fetched is not
   `CH08_COMMIT` it asks Runpod to stop the pod, once a minute until the pod is gone, and otherwise
   it starts the session. `/workspace/boot.out` holds what it said. A pod that waits for a command
   from a laptop bills while it waits.
3. Move the stop time only when `/workspace/session.out` says "vLLM and SGLang are installed", to
   the time that line names. Never at "the session ends in": that line comes before Runpod has
   answered the pod's own key and before the installs. When the 15-minute stop time comes first,
   let it.

   ```bash
   curl -X PATCH "https://api.runpod.io/v2/pods/<pod id>" -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' -d '{"stopAt": "<the time that line names>"}'
   ```
4. Copy `results/*.json` off as they land, and `ch08-results.tgz` at the end. The script
   stops the pod itself, whether it finished, failed or ran out of time, and asks again once a
   minute until the pod is gone. On every ending it first sets a stop time 10 minutes away, the
   way out when the stop does not work. What failed goes into the pod's name in Runpod's list,
   where it survives the stop with nobody watching: `FAILED:` after a session that ended early,
   `FINISHED, FAILED:` after one that ran to its end without some of its arms. The full logs stay
   on the pod's volume.
5. Delete the pod once the results are copied. A stopped pod still bills its volume.

`session.sh` installs the 3 engines side by side and runs `run.py all`, which opens with
`smoke`: the host, the imports, then one start and 3 requests of 40,000 tokens on each
engine. That length is past the model's shipped 32,768, so an answer proves the length
limit is gone, and the third request follows a reset sent the moment the second one closes.
SGLang then gets m01's prompt of 131,032 tokens, the longest it will be sent: it cuts an answer
that does not fit without an error, and m04 leaves out an engine that m01 could not probe.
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

vLLM passed its smoke run on the L4 on 2026-12-24, host tier and reset included. SGLang and
TensorRT-LLM have not answered a request there yet.

- **SGLang.** Its start that day had 0.58 GiB left for a first pass that needs 0.59, because
  its default table for 2,048 requests took 1.00 GiB. It now plans for 8, which leaves
  1.7 GiB by the same arithmetic. The
  memory its 50 prefill graphs take is an estimate, so a start that runs out of memory is
  tried once more without them, and `smoke.json` records which one worked. A FlashInfer kernel
  that does not compile would still stop it: SGLang compiles them in its first pass.
- **TensorRT-LLM.** It has never started on an L4, and NVIDIA's hardware list names L20, L40
  and L40S. An import that fails leaves its whole error in `results/logs/smoke-trtllm.log`:
  most of its dependencies carry no version. Its worker starts through MPI, which can fail on
  its own. Without it the session goes on.
- **The stop, the 10-minute stop time and the reason in the pod's name.** All were tested against
  a stand-in for Runpod's API, never on a pod. Whether a new name restarts a pod is not settled in
  Runpod's documentation. The small run above answers all of it.
