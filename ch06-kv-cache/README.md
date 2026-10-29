# Chapter 06. The KV cache

Runnable examples for this chapter.

Every listing here is pinned and expected to run as printed.
When an engine or driver moves under it, the fix lands here first and the
change is recorded in `../appendix/`.

## Start here: a result in under a second, no GPU

```bash
cd ch06-kv-cache/01_main-chapter-code
python3 kv_size.py        # one token's cache entry, from the model's config.json
python3 kvcache.py        # the paged cache built from scratch, every demonstration
python3 test_kvcache.py   # the chapter's arithmetic as known answers, 14 checks
```

Standard library only, Python 3.11 or later. The three commands together take about half a
second on a laptop.

## Listings

| File | What runs | What it shows | Time |
|---|---|---|---|
| `kv_size.py` | Reads Qwen2.5-7B's `config.json` (shipped in `configs/`, or any Hugging Face model id) and multiplies the four fields section 6.1 names | 57,344 bytes per token in bf16; 84 MB for the mini-session, 1.9 GB at 32k, 7.5 GB at 131,072; 7x that under multi-head attention; `--fp8` halves it | 0.05 s |
| `kvcache.py` | A paged KV cache in 150 lines: 16-token blocks, block tables, a least-recently-freed queue, a SHA-256 hash chain over full blocks, reference counts. The bookkeeping vLLM v0.30.0 keeps, with no keys and values inside | Six demonstrations, one per claim the chapter makes: `pool` prints vLLM's concurrency line from a pool size; `slab` fits 2 sessions where paging fits 52; `turns` hits 1,632 of turn two's 1,638 tokens; `layout` shows a timestamp at the top missing everything; `shared` fits 6 sessions over one 120k repository where 1 fit; `evict` shows a second agent overwriting the first one's prefix | 0.3 s |
| `test_kvcache.py` | 14 known answers from the chapter's own arithmetic | 103 blocks per mini-session, 11 empty slots, 2.7x at 32,768, 4 to 9 shared sessions, the chain breaking on eviction | 0.3 s |
| `measure/` | The chapter's 14 measurements on one NVIDIA L4 with vLLM 0.30.0, one subcommand each (`python run.py --list`) | Every `[FIXTURE]` number in the chapter: the refused 128k start, the pool waterfall, the concurrency lines, TTFT with prefix caching off and on, fp8 retrieval | 0.1 to 40 min per id, about 2.5 h for all |

## The pool is yours to set

`kvcache.py` defaults to the chapter's estimate of a 5.0 GB pool. vLLM prints the real one
at startup, in GiB, as `Available KV cache memory`. Pass it and the concurrency lines match
the engine's own:

```bash
python3 kvcache.py pool --pool-gib 4.95
python3 kvcache.py pool --from-results measure/results/m03.json   # after the L4 run
```

## What the build leaves out, on purpose

No attention kernel and no tensors. Section 6.4 says why: the kernel the 2023 paper named is
gone from vLLM, and the block design stayed. The build is the block design. Keys and values
would sit in each block's `tokens` list; here the token ids stand in for them, because the
allocator never looks inside a block.
