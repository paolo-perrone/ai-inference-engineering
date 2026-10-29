#!/usr/bin/env python3
"""A paged KV cache built from scratch: the memory manager chapter 6 describes, small enough to read.

It is the part of a serving engine chapter 1 promised you would build. It holds no keys and
values, only the bookkeeping an engine keeps around them: a pool cut into 16-token blocks,
one block table per request, a free queue in least-recently-freed order, and a hash chain
over full blocks so a later request can reuse an earlier one's prefix. Every rule below is
vLLM v0.30.0's, as chapter 6 reads it; every number is Qwen2.5-7B's, from its config.json.

  python3 kvcache.py              every demonstration below, in the chapter's order
  python3 kvcache.py pool         the pool in tokens and vLLM's concurrency line (section 6.3)
  python3 kvcache.py slab         slab allocation against paging, same pool (section 6.4)
  python3 kvcache.py turns        turn two of the mini-session, prefix caching off and on (section 6.5)
  python3 kvcache.py layout       a timestamp at the top of the prompt, and what it costs (section 6.5)
  python3 kvcache.py shared       sessions over one 120k repository, with and without sharing (section 6.3)
  python3 kvcache.py evict        a second agent evicts the first one's prefix (section 6.5)

  --pool-gib 4.66                 the KV pool in GiB, the unit vLLM prints at startup as
                                  "Available KV cache memory"; the default is the chapter's 5.0 GB estimate
  --from-results measure/results/m03.json   read the pool from the chapter's L4 measurement instead

Standard library only. The whole file runs in under a second on a laptop.
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kv_size import bytes_per_token, load_config  # noqa: E402

BLOCK = 16                  # tokens per block, vLLM's default (section 6.4)
GIB = 1024 ** 3
ESTIMATED_POOL_BYTES = 5_000_000_000   # section 6.3: "near 4.5 to 5.5 GB"; your startup log replaces it

# The mini-session, from examples/mini-session/baseline.json: a 1,457-token prompt and a
# 180-token answer per turn; turn two carries turn one's answer plus a one-token question.
BASELINE = json.load(open(HERE.parents[1] / "examples" / "mini-session" / "baseline.json"))
PROMPT = BASELINE["context_tokens"]                          # 1,457
ANSWER = BASELINE["per_turn"][0]["completion_tokens"]        # 180
TURN_TWO_PROMPT = BASELINE["per_turn"][1]["prompt_tokens"]   # 1,638


# ------------------------------------------------------------------ the cache

class Block:
    __slots__ = ("id", "ref_count", "hash", "tokens")

    def __init__(self, id_):
        self.id = id_
        self.ref_count = 0
        self.hash = None        # set once the block holds its 16 tokens
        self.tokens = []        # the token ids it holds; an engine holds keys and values here


class Request:
    __slots__ = ("name", "tokens", "block_table", "hit_tokens", "computed_tokens")

    def __init__(self, name):
        self.name = name
        self.tokens = []            # every token the request holds, prompt then generated
        self.block_table = []       # logical block i -> physical block id
        self.hit_tokens = 0         # prompt tokens found in the prefix cache
        self.computed_tokens = 0    # prompt tokens that went through prefill


class PagedKVCache:
    """The pool, the free queue, the block tables and the prefix hash chain."""

    def __init__(self, pool_bytes, bytes_per_token, block_size=BLOCK, prefix_caching=True):
        self.block_size = block_size
        self.block_bytes = block_size * bytes_per_token
        self.num_blocks = pool_bytes // self.block_bytes          # whole blocks only
        self.blocks = [Block(i) for i in range(self.num_blocks)]
        # A freed block joins the tail. Allocation takes the head, the least recently freed
        # block, so a cached prefix is overwritten in LRU order (section 6.5).
        self.free_queue = collections.deque(self.blocks)
        self.prefix_caching = prefix_caching
        self.cached = {}            # block hash -> Block, what a later request can reuse
        self.evictions = 0          # cached blocks whose contents were overwritten

    # -- reading the pool the way the startup log does
    @property
    def tokens(self):
        return self.num_blocks * self.block_size

    def concurrency_line(self, max_model_len):
        """vLLM's own wording, kv_cache_utils.py in v0.30.0."""
        return (f"GPU KV cache size: {self.tokens:,} tokens, Maximum concurrency for "
                f"{max_model_len:,} tokens per request: {self.tokens / max_model_len:.2f}x")

    @property
    def usage(self):
        return 1 - len(self.free_queue) / self.num_blocks

    # -- the allocator
    def _take_free_block(self):
        b = self.free_queue.popleft()
        if b.hash is not None:              # its old contents were findable; now they are gone
            if self.cached.get(b.hash) is b:
                del self.cached[b.hash]
                self.evictions += 1
            b.hash = None
        b.tokens = []
        b.ref_count = 1
        return b

    @staticmethod
    def _hash(parent, tokens):
        h = hashlib.sha256()
        h.update(parent or b"")
        h.update(",".join(map(str, tokens)).encode())
        return h.digest()

    def admit(self, req, prompt_tokens):
        """Prefill: reuse every full block the chain finds, then allocate for the rest.

        Returns False, holding nothing, when the pool cannot take the request. That is the
        scheduler's cue to wait or to preempt (section 6.4)."""
        matched = 0
        if self.prefix_caching:
            parent = None
            for i in range(len(prompt_tokens) // self.block_size):   # only full blocks hash
                chunk = prompt_tokens[i * self.block_size:(i + 1) * self.block_size]
                h = self._hash(parent, chunk)
                b = self.cached.get(h)
                if b is None:
                    break                                       # first miss: the rest misses too
                if b.ref_count == 0:                            # waiting in the free queue
                    self.free_queue.remove(b)
                b.ref_count += 1
                req.block_table.append(b.id)
                matched += self.block_size
                parent = h
        req.hit_tokens = matched
        req.tokens = list(prompt_tokens[:matched])
        rest = prompt_tokens[matched:]
        if not self.append(req, rest):
            self.free(req)
            req.hit_tokens = 0
            return False
        req.computed_tokens = len(rest)
        return True

    def append(self, req, tokens):
        """allocate_slots: the new tokens over the block size, rounded up, from the free queue."""
        bs = self.block_size
        have = len(req.block_table) * bs - len(req.tokens)      # empty slots in the last block
        need = max(0, math.ceil((len(tokens) - have) / bs))
        if need > len(self.free_queue):
            return False
        for _ in range(need):
            req.block_table.append(self._take_free_block().id)
        for t in tokens:
            idx = len(req.tokens) // bs
            b = self.blocks[req.block_table[idx]]
            b.tokens.append(t)
            req.tokens.append(t)
            if len(b.tokens) == bs and self.prefix_caching and b.hash is None:
                parent = self.blocks[req.block_table[idx - 1]].hash if idx else None
                b.hash = self._hash(parent, b.tokens)
                self.cached.setdefault(b.hash, b)
        return True

    def decode(self, req, n):
        """n decode steps: one token each, into the last block until it fills."""
        base = 1_000_000 + len(req.tokens)
        return self.append(req, [base + i for i in range(n)])

    def free(self, req):
        """The request ends. Its blocks keep their hashes and join the free queue's tail."""
        for bid in req.block_table:
            b = self.blocks[bid]
            b.ref_count -= 1
            if b.ref_count == 0:
                self.free_queue.append(b)
        req.block_table = []
        req.tokens = []

    def blocks_of(self, req):
        return len(req.block_table)

    def empty_slots(self, req):
        return len(req.block_table) * self.block_size - len(req.tokens)


class SlabAllocator:
    """Section 6.4's naive allocator: every request reserves max_model_len up front."""

    def __init__(self, pool_bytes, bytes_per_token, max_model_len):
        self.slab_bytes = max_model_len * bytes_per_token
        self.slabs = pool_bytes // self.slab_bytes
        self.live = 0

    def admit(self):
        if self.live >= self.slabs:
            return False
        self.live += 1
        return True


# ------------------------------------------------------------------ token streams

def repo_tokens(n, seed=0):
    """Deterministic token ids standing in for a repository. The ids never matter, only
    whether two requests agree position by position."""
    return [seed * 1_000_003 + i for i in range(n)]


# ------------------------------------------------------------------ demonstrations

def gb(n):
    return f"{n / 1e9:.2f} GB"


def demo_pool(a, cfg):
    print(f"pool: {a.pool_bytes / GIB:.2f} GiB, {gb(a.pool_bytes)} ({a.pool_source})")
    for name, width in (("bf16", 2), ("fp8", 1)):
        per = bytes_per_token(cfg, width)
        c = PagedKVCache(a.pool_bytes, per)
        print(f"\n{name}: {per:,} bytes per token, {c.block_bytes:,} bytes per {BLOCK}-token block, "
              f"{c.num_blocks:,} blocks")
        for max_len in (4096, 32768, 131072):
            print("  " + c.concurrency_line(max_len))
        session = PROMPT + ANSWER
        print(f"  whole mini-sessions of {session:,} tokens that fit: {c.tokens // session}")
    print("\nThe line never mentions the tensor cores. Memory caps the batch (section 6.3).")


def demo_slab(a, cfg):
    per = bytes_per_token(cfg, 2)
    max_len = 32768
    slab = SlabAllocator(a.pool_bytes, per, max_len)
    n_slab = 0
    while slab.admit():
        n_slab += 1
    paged = PagedKVCache(a.pool_bytes, per)
    n_paged, last = 0, None
    while True:
        r = Request(f"s{n_paged}")
        if not paged.admit(r, repo_tokens(PROMPT, seed=n_paged + 1)) or not paged.decode(r, ANSWER):
            break
        n_paged += 1
        last = r
    waste_per = paged.empty_slots(last) * per
    print(f"pool {gb(a.pool_bytes)}, bf16, every session {PROMPT:,} prompt + {ANSWER} generated tokens")
    print(f"\nslab allocator, one {gb(slab.slab_bytes)} reservation per session at --max-model-len {max_len:,}:")
    print(f"  sessions that fit: {n_slab}   each fills {(PROMPT + ANSWER) / max_len:.0%} of its slab")
    print(f"\npaged allocator, {BLOCK}-token blocks handed out as the session grows:")
    print(f"  sessions that fit: {n_paged}   blocks per session: {paged.blocks_of(last)}   "
          f"empty slots in the last block: {paged.empty_slots(last)} ({waste_per / 1e6:.1f} MB)")
    print(f"  tail waste across all {n_paged} sessions: {n_paged * waste_per / 1e6:.0f} MB, "
          f"{n_paged * waste_per / a.pool_bytes:.1%} of the pool; pool usage {paged.usage:.1%}")


def demo_turns(a, cfg):
    per = bytes_per_token(cfg, 2)
    repo = repo_tokens(PROMPT)
    print("the mini-session, turn one then turn two; turn two carries turn one's answer")
    for on in (False, True):
        c = PagedKVCache(a.pool_bytes, per, prefix_caching=on)
        t1 = Request("turn one")
        c.admit(t1, repo)
        c.decode(t1, ANSWER)
        answer = t1.tokens[PROMPT:]
        c.free(t1)                       # the request ends; its blocks wait in the free queue
        t2 = Request("turn two")
        prompt2 = repo + answer + [999_999]      # the same context, the answer, one new question
        assert len(prompt2) == TURN_TWO_PROMPT
        c.admit(t2, prompt2)
        print(f"\nprefix caching {'on ' if on else 'off'}: turn two's {len(prompt2):,}-token prompt: "
              f"{t2.hit_tokens:,} tokens hit the cache, {t2.computed_tokens:,} go through prefill")
        if on:
            print(f"  {t2.hit_tokens // BLOCK} full blocks matched; the trailing partial block "
                  f"always recomputes")
    print("\nThe hit count is exact. What it buys in TTFT, the chapter measures on the L4 (section 6.5).")


def demo_layout(a, cfg):
    per = bytes_per_token(cfg, 2)
    repo = repo_tokens(PROMPT)
    stamp_a, stamp_b = [777_001], [777_002]       # two different timestamps, one token each
    print("the same repository prompt, laid out two ways, across two turns")
    for label, first, second in (
        ("timestamp first", stamp_a + repo, stamp_b + repo),
        ("timestamp last ", repo + stamp_a, repo + stamp_b),
    ):
        c = PagedKVCache(a.pool_bytes, per)
        t1 = Request("t1")
        c.admit(t1, first)
        c.free(t1)
        t2 = Request("t2")
        c.admit(t2, second)
        print(f"  {label}: turn two hits {t2.hit_tokens:,} tokens, prefills {t2.computed_tokens:,}")
    print("\nA prefix matches from the first token or not at all: stable material first, "
          "the per-turn part last.")


def demo_shared(a, cfg):
    per = bytes_per_token(cfg, 1)                 # fp8, the cache that fits 128k on the L4
    max_len = 131072
    prefix, tail, question = 120_000, 8_000, 50
    repo = repo_tokens(prefix)
    print(f"fp8 cache, {per:,} bytes per token, one 120k repository, 8k tails, --max-model-len {max_len:,}")
    print("  " + PagedKVCache(a.pool_bytes, per).concurrency_line(max_len))
    for sharing in (False, True):
        c = PagedKVCache(a.pool_bytes, per, prefix_caching=sharing)
        live = []
        while True:
            r = Request(f"agent {len(live) + 1}")
            prompt = repo + repo_tokens(tail, seed=len(live) + 2) + [50_000 + len(live)] * question
            if not c.admit(r, prompt) or not c.decode(r, ANSWER):
                break
            live.append(r)
        print(f"\n{'with' if sharing else 'without'} prefix sharing: {len(live)} "
              f"session{'s' if len(live) != 1 else ''} running when admission stalled, "
              f"pool usage {c.usage:.1%}")
        if sharing and live:
            own = c.blocks_of(live[-1]) - prefix // BLOCK
            print(f"  the repository's {prefix // BLOCK:,} blocks are stored once and listed in "
                  f"{len(live)} block tables; each session adds {own:,} blocks of its own")
    print("\nSharing the memory does not share the reading: every step still reads the "
          "repository once per session (section 6.3).")


def demo_evict(a, cfg):
    per = bytes_per_token(cfg, 1)
    repo_a, repo_b = repo_tokens(120_000, seed=1), repo_tokens(120_000, seed=2)
    c = PagedKVCache(a.pool_bytes, per)
    print("two coding agents on different repositories, fp8 cache, one L4")
    a1 = Request("agent A, turn one")
    c.admit(a1, repo_a + [1] * 50)
    c.decode(a1, ANSWER)
    answer_a = a1.tokens[len(repo_a) + 50:]
    c.free(a1)
    print("  agent A finishes turn one and pauses for a tool call; its blocks wait in the free queue")
    b1 = Request("agent B, turn one")
    ok = c.admit(b1, repo_b + [2] * 50)
    print(f"  agent B's 120k prompt arrives: admitted {ok}, {c.evictions:,} of A's cached blocks overwritten")
    a2 = Request("agent A, turn two")
    prompt_a2 = repo_a + [1] * 50 + answer_a + [3]
    ok = c.admit(a2, prompt_a2)
    print(f"  agent A's turn two while B runs: admitted {ok} (the pool holds one 128k session)")
    c.free(b1)
    ok = c.admit(a2, prompt_a2)
    print(f"  agent A's turn two after B finishes: admitted {ok}, hits {a2.hit_tokens:,} tokens, "
          f"prefills {a2.computed_tokens:,}")
    print("\nNo pin and no time-to-live ship in vLLM v0.30.0; the CPU tier is the lever (section 6.5).")


DEMOS = [("pool", demo_pool), ("slab", demo_slab), ("turns", demo_turns),
         ("layout", demo_layout), ("shared", demo_shared), ("evict", demo_evict)]


def pool_from_results(path):
    r = json.load(open(path))
    gib = r.get("available_kv_cache_gib") or r.get("fields", {}).get("available_kv_cache_gib")
    if gib is None:
        sys.exit(f"{path} has no available_kv_cache_gib field")
    return int(float(gib) * GIB), f"measured, {pathlib.Path(path).name}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demo", nargs="?", choices=[d for d, _ in DEMOS])
    ap.add_argument("--pool-gib", type=float)
    ap.add_argument("--from-results")
    ap.add_argument("--config", default=str(HERE / "configs" / "Qwen2.5-7B-Instruct.json"))
    a = ap.parse_args(argv)
    if a.from_results:
        a.pool_bytes, a.pool_source = pool_from_results(a.from_results)
    elif a.pool_gib:
        a.pool_bytes, a.pool_source = int(a.pool_gib * GIB), "--pool-gib"
    else:
        a.pool_bytes = ESTIMATED_POOL_BYTES
        a.pool_source = "the chapter's estimate; pass --pool-gib from your own startup log"
    cfg = load_config(a.config)
    for name, fn in DEMOS:
        if a.demo and a.demo != name:
            continue
        print(f"=== {name}")
        fn(a, cfg)
        print()


if __name__ == "__main__":
    main()
