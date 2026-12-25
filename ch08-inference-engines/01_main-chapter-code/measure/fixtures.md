# Chapter 8: each prediction and the field that measures it

The plan's predictions (plan.md, "Predictions, written before the run") with the result
field that replaces each. There is no draft yet, so there are no
placeholders to fill. Every field sits under `arms`.

| id | prediction | field, under `arms` in results/<id>.json |
|---|---|---|
| m01 | vLLM pool 206,704 tokens, FLASH_ATTN, Model Runner V2 | vllm.parsed.pool_tokens, .attention_backend, .runner |
| m01 | SGLang starts, flashinfer, 4,096-token chunks | sglang.ok, .parsed.attention_backend, .parsed.prefill_chunk |
| m01 | TensorRT-LLM: not predicted | trtllm.ok, .error, .not_installed |
| m01 | each engine takes token ids, reports cached tokens, empties on reset | <engine>.takes_token_ids, .reports_cached_tokens, .reset_empties_cache |
| m01 | the planted fact comes back at 131,072 (choice 10) | <engine>.planted_fact.recovered |
| m02 | tokenizer about 0.37 s, hashing 0.01 s, Rust tokenizer about 0.02 s | host_stages.tokenizer.<n>.seconds, .hashing, .rust_tokenizer |
| m02 | the card 0.15 to 0.3 s for 50 new tokens, about 1.0 s for 875 | m02-default-8vcpu.conditions.<n>-ids-alone.prefill_s |
| m02 | 4 against 8 vCPUs: no difference alone, gaps widen at 4 beside streams | m02-default-<v>vcpu.conditions.<n>-text-alone.ttft_s, .streams.p99_ms |
| m02 | suffix decoding on: about 0.065 s more on the host | m02-ch05-suffix.conditions.50-ids-alone.ttft_s |
| m03 (choice 11) | on: V1, no overlap, pool 195,632; off: V2, overlap, 206,704 | m03-suffix-<on/off>.parsed.runner, .async_scheduling, .pool_tokens |
| m03 | V1 forced: TPOT within 3 percent of V2 at a batch of 1 | m03-suffix-off-v1.batch1.tpot_ms against m03-suffix-off.batch1.tpot_ms |
| m04 | vLLM cached 0, 128,048, 2,048, 80,512, 80,048, 80,288; 48.2 percent | vllm.summary.turns.<T>.cached_tokens, .hit_rate |
| m04 | SGLang 0, 128,050, 2,048, 77,824, 79,872, 77,824; 47.5 percent | sglang.summary.turns.<T>.cached_tokens, .hit_rate |
| m04 | vLLM waits 85, 0.3, 85, 47, 47, 47 s, 311 in all | vllm.summary.turns.<T>.ttft_s, .total_wait_s |
| m04 | the 2-term curve per engine | <engine>.summary.fit |
| m04 | 14 GiB host tier: turns 4 to 6 about 1 s, 173 in all | vllm_host_tier.summary.turns.<T>.ttft_s, .total_wait_s |
| m05 | decode step at 79 percent of a 50.3 ms floor | profile.decode_steps.tpot_ms, .kernels |
| m05 | cold prefill 2.5 times its 35.6 s floor, and which kernels hold the gap | profile.prefill_slice.kernels, m04's vllm A1 |
| m05 | the plugin starts, stays on V2, holds the step | plugin.parsed.attention_backend, .runner, .mini_tpot_ms |
| m06 | a rank-16 slot under 1 percent of the pool | lora.pool_tokens |
| m06 | A first 0 cached, again warm, B 0, A after B about 78,000 | lora.summary.<turn>.cached_tokens |
| m06 | TPOT 3 to 10 percent longer with the adapter | lora.tpot_ms |
| m07 | level 1 wake under 1 s; 8.7 to about 15 GB held on the host | level1.wake_s, .gib_held, .gib_needed, .fits_16_gib_instance |
| m07 | the first 128k turn after the wake is cold, 85 to 90 s | level1.rounds[].first_turn_after |
| m08 | both start; the 7B keeps its session; each step lengthens beside the other | beside.share, .warm_A2_beside, .tpot_ms_alone, .tpot_ms_together |

## Choices this fixture made that the plan did not

1. **The 2-term curve is fitted to the 6 turns.** vLLM 0.30.0 exports no per-chunk time,
   so each turn is one point: its new tokens, the depth they start at, its wait.
2. **Answers are 8 tokens where only the first token is timed:** m02, m06's passes, and m07.
   m04 keeps the plan's 180.
3. **A server starts twice only where a new vLLM configuration's pool is read:** m01, m03
   with suffix decoding on, and m06. m04 pins its pool, and the rest read none.
4. **The pool of the win's 2 runs is vLLM's own,** as m01 read it, and the other engines are
   set to the same number.
5. **SGLang starts with 0.895 of the card's free memory, and room and decode graphs for 8
   requests.** Its default share leaves about 120,000 tokens, less than one session, and its
   default table for 2,048 requests takes 1.00 GiB of what the graphs need. When its prefill
   graphs still do not fit, it runs without them, and `smoke.json` says so.
6. **m03 times suffix decoding with its tree of earlier answers off,** as chapter 5 did, on
   the mini-session's first turn and not its 5 recorded ones.
7. **The adapters are random.** 2 rank-16 adapters on q, k, v and o of all 28 layers. The
   chapter measures their cost and their cache key, never their answers.
8. **m07 reads the host's memory 3 ways,** every sleep against one reading taken before the
   first, and reports the one that grew most, because pinned memory can be missing from any
   one of them. Cached files never count. The 16 GiB verdict leaves 2 GiB for the system.
9. **TensorRT-LLM's FP8 checkpoint is calibrated on its own package's source,** since vLLM's
   source is not installed in its environment.
10. **m01's long prompt is 131,032 tokens,** and its 32-token answer ends 8 short of 131,072.
   SGLang 0.5.20 keeps 2 tokens of the context and cuts an answer that does not fit, without an
   error. The smoke run sends SGLang the same prompt first.
11. **vLLM's overlap and its step's token limit are read from other lines.** At INFO vLLM 0.30.0
   prints neither. Overlap is on unless it warns "Async scheduling not supported with", and the
   limit is the end of the last compile range in the engine's config line, 2,048 on the L4.
