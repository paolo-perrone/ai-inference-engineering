# Chapter 07. Batching and scheduling

Runnable examples for this chapter.

Every listing here is pinned and expected to run as printed.
When an engine or driver moves under it, the fix lands here first and the
change is recorded in `../appendix/`.

## Start here: the chapter's tables in ten seconds, no GPU

```bash
cd ch07-batching-and-scheduling/01_main-chapter-code
python3 batcher.py         # the continuous batcher built from scratch, every demonstration
python3 test_batcher.py    # the chapter's arithmetic as known answers, 11 checks
```

Standard library only, Python 3.11 or later. It imports chapter 6's `kvcache.py` for the
pool and `measure/ch7lib.py` for the replay's arrival schedule, so clone the whole repository.

## Listings

| File | What runs | What it shows | Time |
|---|---|---|---|
| `batcher.py` | vLLM v0.30.0's scheduler step in 120 lines: the running list first, then admission from the waiting queue under the sequence cap and the step budget, a long-prefill threshold, admission as a memory decision on chapter 6's paged cache, preemption of the last request admitted. Step times are the chapters' arithmetic: bytes over the L4's 300 GB/s, or operations over its 121 TFLOPS, whichever is longer | `step` prints table 7.1's arithmetic column (50, 53, 60 ms at batch 1, 2, 4; the pool holding 5 of 8). `static` seals a batch of four and shows a fifth request start on step 181, then on step 21 once the batch rebuilds every step. `replay` runs A, B and C on the L4 harness's own arrival schedule and prints table 7.3's rows. `sweep` prints table 7.4 (59 to 121 ms, 17 to 50 tokens/s), the operating point under 100 ms, $11.7 against $4.73 per million output tokens, and the 4k ceiling at $0.37 | 10 s |
| `test_batcher.py` | 11 known answers from the chapter's own arithmetic | Table 7.1, figure 7.3's steps, table 7.3's shape, table 7.4, the operating point, the price | 8 s |
| `measure/` | The chapter's 12 measurements on one NVIDIA L4 with vLLM 0.30.0, one subcommand each (`python run.py --list`) | Every `[FIXTURE]` number in the chapter: the cold paste, runs A to D, the two 128k admissions, the three sweeps, the summary | about 2 h for all |

## Two things the replay shows before the card does

`python3 batcher.py replay` runs on chapter 6's 5.0 GB pool estimate. On that pool the cold
32k paste does not fit beside four live sessions: it needs 2,060 blocks and finds about
1,280 free, so it waits for answers to end, and under first-come-first-served every
follow-up behind it waits too. That is a memory wait, and the long-prefill threshold does
not shorten it. Rerun with `--pool-gib 5.12` (5.5 GB, the top of chapter 6's range) and the
paste is admitted at once: run A's follow-ups then pay the prefill freeze and run B cuts it.
Which of the two your card shows depends on the `Available KV cache memory` line in its
startup log, which `--pool-gib` takes.

The replay's p99 depends on when the follow-ups land inside the paste's sixteen steps. On
the harness's seed-7 schedule the worst follow-up arrives about two seconds before the
prefill ends, so run A's p99 reads about 2 seconds, not the ten a follow-up arriving at the
paste's first step would pay.

## What the build leaves out, on purpose

No model and no tokens: a step's cost is its bytes and its operations, by the arithmetic the
chapter does out loud, and the measured columns of every table come from `measure/` on the
card. The one-step-ahead scheduling vLLM runs by default (run D's flag) is not modelled;
neither is the attention kernel's own time, which is why the measured columns sit above
the arithmetic ones.
