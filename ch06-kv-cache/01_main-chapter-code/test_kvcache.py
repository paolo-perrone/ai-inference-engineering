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
POOL = kc.POOL_BYTES                    # 95,120 tokens, section 6.3's bf16 start
BIG = kc.FP8_WEIGHTS_POOL_BYTES         # 206,704 tokens, section 6.6's FP8 weights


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
    def test_concurrency_line_is_the_startup_logs(self):   # section 6.3: 95,120 tokens, 2.90x
        self.assertEqual(kc.PagedKVCache(POOL, 57_344).concurrency_line(32_768),
                         "GPU KV cache size: 95,120 tokens, Maximum concurrency for "
                         "32,768 tokens per request: 2.90x")

    def test_fp8_weights_pool_holds_one_128k_session(self):   # section 6.6: 206,704 tokens, 1.58x
        self.assertEqual(kc.PagedKVCache(BIG, 57_344).concurrency_line(131_072),
                         "GPU KV cache size: 206,704 tokens, Maximum concurrency for "
                         "131,072 tokens per request: 1.58x")


class Paging(unittest.TestCase):
    def _fill(self):
        c, n = kc.PagedKVCache(POOL, 57_344), 0
        while True:
            r = kc.Request(str(n))
            if not c.admit(r, kc.repo_tokens(kc.LAST_PROMPT, seed=n + 1)) or not c.decode(r, kc.ANSWER):
                return c, n
            n, self.last = n + 1, r

    def test_slab_fits_2_and_paging_43(self):            # section 6.4: 137 blocks, 12 empty slots
        self.assertEqual(kc.SlabAllocator(POOL, 57_344, 32_768).slabs, 2)
        c, n = self._fill()
        self.assertEqual((n, c.blocks_of(self.last), c.empty_slots(self.last)), (43, 137, 12))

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

    def test_shared_repository_holds_full_tails_by_division(self):   # section 6.3: 10 full tails
        c, n = kc.PagedKVCache(BIG, 57_344), 0
        while c.admit(kc.Request(str(n)), kc.repo_tokens(120_000) + kc.repo_tokens(8_000, seed=n + 2)):
            n += 1
        self.assertEqual(n, 10)

    def test_second_agent_overwrites_the_tail_first(self):   # section 6.5: the front survives
        c = kc.PagedKVCache(BIG, 57_344)
        a = kc.Request("a")
        c.admit(a, kc.repo_tokens(120_000, seed=1))
        c.free(a)
        b = kc.Request("b")
        self.assertTrue(c.admit(b, kc.repo_tokens(120_000, seed=2)))
        self.assertGreater(c.evictions, 0)
        c.free(b)
        a2 = kc.Request("a2")
        c.admit(a2, kc.repo_tokens(120_000, seed=1))
        self.assertEqual(a2.hit_tokens, 206_704 - 120_000)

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
