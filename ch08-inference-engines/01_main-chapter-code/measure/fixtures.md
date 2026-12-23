# Chapter 8: each prediction and the field that measures it

The plan's predictions (plan.md, "Predictions, written before the run") with the result
field that replaces each. There is no draft yet, so there are no placeholders to fill.

| id | prediction | field in results/<id>.json |
|---|---|---|
| m01 | vLLM pool 206,704 tokens, FLASH_ATTN, Model Runner V2 | engines.vllm.summary.pool_tokens, .attention_backend, .runner |
| m01 | SGLang starts, flashinfer, 4,096-token chunks | engines.sglang.started, summary.attention_backend, summary.prefill_chunk |
| m01 | TensorRT-LLM: not predicted | engines.trtllm.started, summary.first_error_line |
| m01 | each engine takes token ids, reports cached tokens, empties on reset | engines.<e>.takes_token_ids, reports_cached_tokens, reset_empties_cache |
| m01 | the planted fact comes back at 131,072 | engines.<e>.planted_fact.recovered |
| m02 | tokenizer about 0.37 s, hashing 0.01 s, Rust tokenizer about 0.02 s | servers.m02-default-8vcpu.host_stages.<n>.tokenizer_s, hashing_s, rust_tokenizer_s |
| m02 | the card 0.15 to 0.3 s for 50 new tokens, about 1.0 s for 875 | servers.<s>.<n>-ids-alone.rows[].request_prefill_time_seconds_sum |
| m02 | 4 against 8 vCPUs: no difference alone, gaps widen at 4 beside streams | servers.m02-default-<v>vcpu.<n>-text-streams.ttft_s, stream_max_gap_ms |
| m02 | suffix decoding on: about 0.065 s more on the host | servers.m02-ch05-suffix.50-ids-alone.ttft_s |
| m03 | on: V1, no overlap, pool 195,632; off: V2, overlap, 206,704 | m03-suffix-<on/off>.parsed.runner, .async_scheduling, .pool_tokens |
| m03 | V1 forced: TPOT within 3 percent of V2 at a batch of 1 | m03-suffix-off-v1.batch1.tpot_ms against m03-suffix-off.batch1.tpot_ms |
| m04 | vLLM cached 0, 128,048, 2,048, 80,512, 80,048, 80,288; 48.2 percent | engines.vllm.summary.turns.<T>.cached_tokens, .hit_rate |
| m04 | SGLang 0, 128,050, 2,048, 77,824, 79,872, 77,824; 47.5 percent | engines.sglang.summary.turns.<T>.cached_tokens, .hit_rate |
| m04 | vLLM waits 85, 0.3, 85, 47, 47, 47 s, 311 in all | engines.vllm.summary.turns.<T>.ttft_s, .total_wait_s |
| m04 | the 2-term curve per engine | engines.<e>.summary.fit |
| m04 | 14 GiB host tier: turns 4 to 6 about 1 s, 173 in all | vllm_host_tier.summary.turns.<T>.ttft_s, .total_wait_s |
| m05 | decode step at 79 percent of a 50.3 ms floor; cold prefill 2.5 times its 35.6 s floor | profile.kernels.top_kernels_ms, floors |
| m05 | the plugin starts, stays on V2, holds the step | plugin.parsed.attention_backend, .runner, plugin.mini.median |
| m06 | a rank-16 slot under 1 percent of the pool | lora.parsed.pool_tokens against no_lora.parsed.pool_tokens |
| m06 | A first 0 cached, again warm, B 0, A after B about 78,000 | lora.passes[].<turn>.cached_tokens |
| m06 | TPOT 3 to 10 percent longer with the adapter | lora.tpot_ms |
| m07 | level 1 wake under 1 s; 8.7 to about 15 GB held on the host | level1.wake_s, level1.host_gib_held |
| m07 | the first 128k turn after the wake is cold, 85 to 90 s | level1.rounds[].first_turn_after |
| m08 | both start; the 7B keeps its session; each step lengthens beside the other | parsed_7b, parsed_1_5b, warm_A2_beside, tpot_ms_alone, tpot_ms_together |

## Choices this fixture made that the plan did not

1. **The 2-term curve is fitted to the 6 turns.** vLLM 0.30.0 exports no per-chunk time,
   so each turn is one point: its new tokens, the depth they start at, its wait.
2. **The adapters are random.** 2 rank-16 adapters on q, k, v and o of all 28 layers,
   written by `run.py`. The chapter measures their cost and their cache key, never their
   answers.
3. **m08's second start asks for 0.24 of the card.** vLLM 0.30.0 refuses a start whose
   utilization share is more than the free memory (`vllm/v1/worker/utils.py`,
   `request_memory`), pinned pool or not. The arithmetic is in `run.py`, m08.
4. **m07's "fits the 16 GiB instance" leaves 6 GiB** for the system and the server's own
   process. The held memory is read from MemAvailable around each sleep.
5. **TensorRT-LLM's FP8 checkpoint is calibrated on its own package's source,** since
   vLLM's source is not installed in its environment.
