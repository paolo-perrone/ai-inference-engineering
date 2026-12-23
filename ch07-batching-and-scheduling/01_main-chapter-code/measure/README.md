# Chapter 7 measurements

Every measured number in chapter 7, produced on one NVIDIA L4 under vLLM 0.30.0 with
Qwen2.5-7B-Instruct in FP8 weights and the KV cache in bf16, the setup chapter 5 chose.
One entry point, one subcommand per run or sweep, one result file per subcommand.

```
run.py          the entry point: python run.py <id>, --list, --dry-run, all, summary, report
ch7lib.py       parsers, percentiles, the replay schedule, the streaming client
traffic.json    every input, each with its source; UNDEFINED marks a free choice
predictions.md  every prediction in the plan -> subcommand and result field
test_run.py     parser, statistics, batcher and end-to-end tests against a fake vllm; no GPU
../batcher.py   the chapter's own batcher; the summary checks it against the static run
results/        <id>.json, written by each subcommand
runs/           the vllm serve log of every start
```

It reuses chapter 1's fixture in `examples/mini-session/measure.py`: the prompt text, the
port and stop helpers, the run log (card, driver, CUDA, vLLM) and `write_baseline`. Prompts
are that text, tokenized by the server's own `/tokenize` and tiled to exact token counts.

## Run it on a rented L4

Any Linux L4 with Python 3.12 or newer and a CUDA 13 driver. On Runpod, chapter 5's pod
(driver 595.112.07) took the plain install:

```
git clone https://github.com/paolo-perrone/ai-inference-engineering.git
cd ai-inference-engineering && git checkout measure-first-ch07
cd ch07-batching-and-scheduling/01_main-chapter-code/measure
pip install vllm==0.30.0
python test_run.py
python run.py all --dry-run
setsid -f python run.py all > all.log 2>&1
```

`all` runs the subcommands in `--list` order and stops after `sweepshort` if its steps at
1, 4 or 16 sessions are more than 10 percent off chapter 5's (plan, surprise 5). Each
subcommand starts its own engine, stops it and writes its result even when the start fails.
Copy `results/` and `runs/` off the pod after each subcommand, so a lost pod costs one run.

## The runs, and what they take

GPU-minutes are the plan's estimates (plan, "The run, and what it takes"), not measurements.

| order | id | what it measures | GPU-minutes |
|---|---|---|---|
| 1 | `launches` | the 128k start twice: the second start's pool, concurrency line, attention backend | 7 |
| 2 | `sweepshort` | 1 to 96 warm mini-sessions: the decode step, against chapter 5's | 30, with 3 |
| 3 | `sweep32k` | 1 to 6 warm 32k sessions, nothing shared | |
| 4 | `sweepshared` | 1 to 10 sessions on one cached 120k prefix, 8k tails, one server | 45 |
| 5 | `static` | 8 answers: client batches of 4 against continuous batching on 4 slots | 6 |
| 6 | `runA` | the paste replay, vLLM's defaults, with a control run before each paste run | 53, with 7 to 10 |
| 7 | `runA-mid` | one session mid-answer when the paste lands, no follow-ups, defaults | |
| 8 | `runB` | the paste replay, `--long-prefill-token-threshold 1024` and nothing else | |
| 9 | `runB-mid` | the mid-answer run with the threshold | |
| 10 | `runC` | run B at `--max-num-seqs` equal to the operating point `sweepshared` gives | |
| 11 | `cascade` | 16 sessions, 4k tails, flag off then on; then one outside request, then 14 sessions (single runs) | 34 |
| 12 | `summary` | operating point, multiples, prices, the batcher check; no GPU | 0 |
| | **total** | | **about 175** |

Each of the 5 replay subcommands starts its own engine and prefills the 120k prefix once,
about 1.5 minutes each by chapter 5's 90.3 s at 128k, so that row may run a few minutes over.
`python run.py report` then writes the two numbers the reader keeps into the mini-session's
`baseline.json`, key `chapter_7`.

## What every result file holds

`fields` holds the numbers under the names `predictions.md` cites. A measured field is an
object: `median` (of the runs), `spread` (largest minus smallest), `values` and `n`.
`environment` names the GPU, driver, CUDA, vLLM and PyTorch. `server_commands` and
`client_command` are the exact commands. `provisional_inputs` lists every input the plan
does not define.

The decode step is the median gap over each request's last 80 tokens (`late_gap_ms`), the
reading of chapter 5's raw files the plan's predictions use; chapter 5's printed time per
token includes other requests' prefills. TTFT is send to first token, TPOT is
(latency - TTFT) / (tokens - 1), as `vllm bench serve` defines them. Queue time is the
server's own per request (`--enable-per-request-metrics`). Every price is decode only, on
warm sessions; the paste's card time is priced beside it.

## The rules that reject a run

A rejected run stays in the result file, is left out of every median, and is replaced, at
most twice.

1. The replays and the cascade test pin the pool at 12,900 blocks (`--kv-cache-memory-bytes`
   11,835,801,600). A start whose log lacks the pinned line measures nothing.
2. A control run, the follow-ups with no paste, comes before every paste run.
3. A follow-up that reports fewer than 128,176 cached tokens rejects its run.
4. A paste that reports cached tokens past its first block rejects its run.
5. Every warm sweep run applies rule 3 to its own warm part.

## Risks on one L4

- **The pinned pool on a first start.** 12,900 blocks is 15 under the second start's pool
  (chapter 6). A first start compiles the model and reserves more working memory, so a
  pinned first start can run out of memory. `launches` runs first and fills the compile
  cache for these flags; if a replay start still fails, lower `pool_blocks`, which
  `check_layout` re-checks against every layout.
- **Cascade attention logs nothing when it runs.** The step time and the 16 planted facts
  are the evidence; the plan names what each outcome means (surprise 4).
- **Sampling matches the earlier chapters.** `--generation-config vllm` keeps Qwen's 1.05
  repetition penalty out, as the mini-session's own server does and as chapter 5's bench
  requests did.
- **runC needs sweepshared.** It reads the operating point from `results/sweepshared.json`;
  `--cap N` overrides it.
