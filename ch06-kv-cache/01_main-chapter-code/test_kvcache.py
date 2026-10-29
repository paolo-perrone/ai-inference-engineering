#!/usr/bin/env python3
"""Known answers from chapter 6's own arithmetic, checked against the from-scratch cache.

  python3 test_kvcache.py        no GPU, no network, under a second
"""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kvcache as kc  # noqa: E402
from kv_size import bytes_per_token, load_config  # noqa: E402

CFG = load_config(str(HERE / "configs" / "Qwen2.5-7B-Instruct.json"))
POOL = kc.ESTIMATED_POOL_BYTES          # 5.0 GB, section 6.3's estimate


class Sizing(unittest.TestCase):
    def test_bytes_per_token(self):                      # section 6.1: 2 x 28 x 4 x 128 x 2
        self.assertEqual(bytes_per_token(CFG, 2), 57_344)
        self.assertEqual(bytes_per_token(CFG, 1), 28_672)

    def test_mha_would_cost_seven_times(self):           # figure 6.3: 392 KB under MHA
        mha = 2 * 28 * 28 * 128 * 2
        self.assertEqual(mha, 401_408)
        self.assertEqual(mha // bytes_per_token(CFG, 2), 7)

    def test_block_bytes(self):                          # section 6.4: 16 x 57,344
        c = kc.PagedKVCache(POOL, 57_344)
        self.assertEqual(c.block_bytes, 917_504)


class Pool(unittest.TestCase):
    def test_concurrency_line_is_tokens_over_limit(self):   # section 6.3: 87,000 tokens, 2.7x
        c = kc.PagedKVCache(POOL, 57_344)
        self.assertAlmostEqual(c.tokens, 87_000, delta=300)
        self.assertEqual(c.concurrency_line(32_768),
                         f"GPU KV cache size: {c.tokens:,} tokens, Maximum concurrency for "
                         f"32,768 tokens per request: {c.tokens / 32_768:.2f}x")
        self.assertAlmostEqual(c.tokens / 32_768, 2.7, delta=0.1)

    def test_fp8_doubles_the_count(self):                # section 6.3: exactly 1 at 131,072
        bf16 = kc.PagedKVCache(POOL, 57_344)
        fp8 = kc.PagedKVCache(POOL, 28_672)
        self.assertLess(bf16.tokens / 131_072, 1)
        self.assertGreaterEqual(fp8.tokens / 131_072, 1)
        self.assertLess(fp8.tokens / 131_072, 2)


class Paging(unittest.TestCase):
    def test_mini_session_holds_103_blocks(self):        # section 6.4: 92 at prefill, 103 after decode
        c = kc.PagedKVCache(POOL, 57_344)
        r = kc.Request("s")
        self.assertTrue(c.admit(r, kc.repo_tokens(kc.PROMPT)))
        self.assertEqual(c.blocks_of(r), 92)
        self.assertTrue(c.decode(r, kc.ANSWER))
        self.assertEqual(c.blocks_of(r), 103)
        self.assertEqual(c.empty_slots(r), 11)

    def test_slab_fits_two_and_paging_about_fifty(self):   # section 6.4
        slab = kc.SlabAllocator(POOL, 57_344, 32_768)
        self.assertEqual(slab.slabs, 2)
        c = kc.PagedKVCache(POOL, 57_344)
        n = 0
        while True:
            r = kc.Request(str(n))
            if not c.admit(r, kc.repo_tokens(kc.PROMPT, seed=n + 1)) or not c.decode(r, kc.ANSWER):
                break
            n += 1
        self.assertTrue(48 <= n <= 58, n)

    def test_admission_refuses_without_holding(self):    # section 6.4: no slab one layer up
        c = kc.PagedKVCache(10 * 917_504, 57_344)        # ten blocks
        r = kc.Request("big")
        self.assertFalse(c.admit(r, kc.repo_tokens(200)))
        self.assertEqual(c.blocks_of(r), 0)
        self.assertEqual(len(c.free_queue), 10)


class PrefixCaching(unittest.TestCase):
    def _two_turns(self, on):
        c = kc.PagedKVCache(POOL, 57_344, prefix_caching=on)
        repo = kc.repo_tokens(kc.PROMPT)
        t1 = kc.Request("t1")
        c.admit(t1, repo)
        c.decode(t1, kc.ANSWER)
        answer = t1.tokens[kc.PROMPT:]
        c.free(t1)
        t2 = kc.Request("t2")
        c.admit(t2, repo + answer + [999_999])
        return t2

    def test_off_prefills_everything(self):
        t2 = self._two_turns(False)
        self.assertEqual(t2.hit_tokens, 0)
        self.assertEqual(t2.computed_tokens, kc.TURN_TWO_PROMPT)

    def test_on_hits_every_full_block(self):             # 1,637 shared tokens = 102 full blocks
        t2 = self._two_turns(True)
        self.assertEqual(t2.hit_tokens, 102 * 16)
        self.assertEqual(t2.computed_tokens, kc.TURN_TWO_PROMPT - 102 * 16)

    def test_a_timestamp_at_the_top_misses_everything(self):   # section 6.5
        c = kc.PagedKVCache(POOL, 57_344)
        repo = kc.repo_tokens(kc.PROMPT)
        t1 = kc.Request("t1")
        c.admit(t1, [1] + repo)
        c.free(t1)
        t2 = kc.Request("t2")
        c.admit(t2, [2] + repo)
        self.assertEqual(t2.hit_tokens, 0)

    def test_shared_repository_holds_four_to_nine(self):   # section 6.3: 4 to 9 at 120k + 8k
        c = kc.PagedKVCache(POOL, 28_672)
        repo = kc.repo_tokens(120_000)
        n = 0
        while True:
            r = kc.Request(str(n))
            prompt = repo + kc.repo_tokens(8_000, seed=n + 2) + [5] * 50
            if not c.admit(r, prompt) or not c.decode(r, kc.ANSWER):
                break
            n += 1
        self.assertTrue(4 <= n <= 9, n)

    def test_lru_eviction_breaks_the_chain(self):        # section 6.5: the second agent evicts
        c = kc.PagedKVCache(POOL, 28_672)
        a = kc.Request("a")
        c.admit(a, kc.repo_tokens(120_000, seed=1))
        c.free(a)
        b = kc.Request("b")
        self.assertTrue(c.admit(b, kc.repo_tokens(120_000, seed=2)))
        self.assertGreater(c.evictions, 0)
        c.free(b)
        a2 = kc.Request("a2")
        c.admit(a2, kc.repo_tokens(120_000, seed=1))
        self.assertEqual(a2.hit_tokens, 0)

    def test_freed_blocks_keep_their_hash_until_reused(self):
        c = kc.PagedKVCache(POOL, 57_344)
        a = kc.Request("a")
        c.admit(a, kc.repo_tokens(64))
        c.free(a)
        self.assertEqual(len(c.cached), 4)
        b = kc.Request("b")
        c.admit(b, kc.repo_tokens(64))
        self.assertEqual(b.hit_tokens, 64)
        self.assertEqual(c.evictions, 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
