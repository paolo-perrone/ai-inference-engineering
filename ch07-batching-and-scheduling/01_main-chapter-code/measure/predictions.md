# Chapter 7 predictions, mapped to the runs that test them

Every prediction in the author's chapter 7 plan of 2026-12-23 ("Predictions,
written before the run"), with the subcommand and the result field that holds its measured
value. Times in `_s` are seconds, in `_ms` milliseconds. A field ending in `.median` is the
median of the runs; its `spread` and `values` sit beside it. test_run.py fails if a row names
a subcommand that does not exist or a field the code never writes.

| subcommand | plan's prediction | where the plan says it | field |
|---|---|---|---|
| `launches` | 206,704 tokens on the second start | Predictions, launches | `fields.kv_cache_tokens` |
| `launches` | the replay's pinned pool fits that pool | What the new configuration changes 1 | `fields.pinned_pool_fits` |
| `sweepshort` | 34.6, 35.8, 40.9, 47.5, 61 and 74 ms at 1, 4, 16, 32, 64, 96 sessions | Predictions, sweepshort | `fields.<n>.late_gap_ms.median` |
| `sweepshort` | within 10 percent of chapter 5 at 1, 4, 16, or the run stops | surprise 5 | `fields.matches_chapter_5` |
| `sweepshort` | about 45 times decode throughput inside the target | Why, Who Cares | `summary.fields.short_prompt_multiple` |
| `sweep32k` | 40, 48, 64 and 80 ms at 1, 2, 4, 6 sessions | Predictions, sweep32k | `fields.<n>.late_gap_ms.median` |
| `sweepshared` | 63, 94, 125, 156, 218, 281, 343 ms; or 63, 92, 121, 150, 208, 266, 324 | Predictions, sweepshared | `fields.<n>.late_gap_ms.median` |
| `sweepshared` | which rate reading holds | Predictions, the second row | `summary.fields.shared_prefix_rate_readings` |
| `sweepshared` | 16 output tokens a second at 1, 29 at 10 | Predictions, sweepshared | `fields.<n>.decode_tokens_per_s.median` |
| `sweepshared` | the operating point is 2 (surprise 1: it may be 1) | 7.4 and surprise 1 | `summary.fields.operating_point_sessions` |
| `sweepshared` | about 1.3 times inside the target | Why, Who Cares | `summary.fields.shared_prefix_multiple` |
| `static` | continuous wins by about 1.2 to 1.3 times | Predictions, static | `fields.continuous_speedup` |
| `static` | the batcher's finish order holds on the card | What the chapter gains 1 | `summary.fields.batcher_check` |
| `runA` | first output about 9.5, 7.5, 5, 2.5 s after each follow-up | Predictions, runA | `fields.followup_ttft_s.<i>.median` |
| `runA` | last output about 39, 37, 35, 32 s | Predictions, runA | `fields.followup_last_s.<i>.median` |
| `runA` | all 5 answers done at about 39.5 s | Predictions, runA | `fields.burst_end_s.median` |
| `runB` | first output about 1 s, rising to about 1.5 | Predictions, runB | `fields.followup_ttft_s.<i>.median` |
| `runB` | last output about 37, 36, 34, 32 s; done at about 39.5 s | Predictions, runB | `fields.followup_last_s.<i>.median` |
| `runB` | 0.25 to 0.56 s between outputs until the paste is read | Predictions, runB | `fields.gap_during_paste_p50_ms.median` |
| `runB` | the paste's own first output after about 12 to 15 s | Predictions, runB | `fields.paste_ttft_s.median` |
| `runA-mid` | about 0.63 s between outputs while the paste is read | Predictions, mid runs | `fields.mid_gap_during_paste_ms.median` |
| `runB-mid` | about 0.34 s between outputs while the paste is read | Predictions, mid runs | `fields.mid_gap_during_paste_ms.median` |
| `runC` | at a cap of 2, waits of about 19.6, 19.1, 30.9 s after the first; done at about 50.0 s | Predictions, runC | `fields.followup_ttft_s.<i>.median` |
| `runC` | at a cap of 1, first output about 17, 27, 35, 44 s; done at about 62.4 | Predictions, runC | `fields.burst_end_s.median` |
| `runC` | queue time shows the cap's wait | rule 5 | `fields.followup_queue_s.<i>.median` |
| `cascade` | 513 ms off | Predictions, cascade | `fields.step_off_ms` |
| `cascade` | on, no better than 78 ms | Predictions, cascade | `fields.step_on_ms` |
| `cascade` | back to about 513 while the outside request runs | Predictions, cascade | `fields.step_with_outside_ms` |
| `cascade` | about 452 at 14 sessions | Predictions, cascade | `fields.step_at_cliff_ms` |
| `cascade` | 16 of 16 facts recovered, flag off and on | surprise 4 | `fields.on.recovered.median` |
| `summary` | dollars per million output, decode only, warm | 7.5 | `fields.dollars_per_million_at_operating_point` |
| `summary` | the paste's card time, priced beside it | 7.5 | `fields.paste_card_dollars` |
| `summary` | the proximal win: the follow-up 0.5 s after the paste, off and on | The proximal win | `fields.baseline_fields` |

Rows whose field starts `summary.` are computed by `python run.py summary`.
