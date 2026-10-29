#!/usr/bin/env python3
"""Known answers from chapter 7's own arithmetic, checked against the from-scratch batcher.

  python3 test_batcher.py        no GPU, no network, a few seconds
"""
import argparse
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batcher as bt  # noqa: E402
from kvcache import ESTIMATED_POOL_BYTES, GIB, PROMPT, repo_tokens  # noqa: E402

A = argparse.Namespace(pool_bytes=ESTIMATED_POOL_BYTES, efficiency=0.6)   # the chapter's 5.0 GB estimate


def decode_only(n, ctx):
    """n sessions of ctx tokens, warmed, decoding together: TPOT p50 in ms and tokens/s."""
    cache = bt.new_cache(A.pool_bytes)
    sched = bt.Scheduler(cache, max_num_seqs=n)
    seqs = [bt.Seq(f"s{i}", repo_tokens(ctx, seed=i + 1), bt.ANSWER) for i in range(n)]
    bt.warm(sched, [s.prompt for s in seqs])
    for s in seqs:
        sched.submit(s)
    sched.run()
    tpot = bt.lib.percentile([s.tpot() for s in seqs], 50)
    return tpot * 1000, max(sched.running_batch), n / tpot


class Table71(unittest.TestCase):
    """One decode step at 32k in fp8: 50, 53 and 60 ms at batch 1, 2 and 4."""

    def test_step_grows_by_a_fifth_while_output_quadruples(self):
        ctx = int(bt.val("sweep32k_prompt_tokens"))
        one, _, tps1 = decode_only(1, ctx)
        four, _, tps4 = decode_only(4, ctx)
        self.assertAlmostEqual(one, 50, delta=1.5)
        self.assertAlmostEqual(four, 60, delta=1.5)
        self.assertAlmostEqual(four / one, 1.2, delta=0.03)
        self.assertAlmostEqual(tps4 / tps1, 3.3, delta=0.2)

    def test_the_pool_caps_batch_8_at_five_or_six(self):      # section 7.4: 32k sweep
        _, running, _ = decode_only(8, int(bt.val("sweep32k_prompt_tokens")))
        self.assertIn(running, (5, 6))


class Section72(unittest.TestCase):
    """Figure 7.3: a sealed batch opens at step 180; continuous refills on step 21."""

    def _fifth(self, static):
        cache = bt.new_cache(A.pool_bytes)
        sched = bt.Scheduler(cache, max_num_seqs=4, static=static)
        base = repo_tokens(PROMPT)
        bt.warm(sched, [base])
        for i, n in enumerate((20, 90, 130, 180)):
            sched.submit(bt.Seq(str(i), base + repo_tokens(50, seed=60 + i), n))
        sched.step()
        sched.step()
        fifth = bt.Seq("fifth", base + repo_tokens(50, seed=70), 20)
        fifth.arrival = sched.now
        sched.submit(fifth)
        while not fifth.outputs:
            sched.step()
        return sched.steps, fifth.ttft()

    def test_static_waits_for_the_longest_answer(self):
        step, ttft = self._fifth(static=True)
        self.assertEqual(step, 181)
        self.assertAlmostEqual(ttft, 9, delta=1)          # about nine seconds at 50 ms a step

    def test_continuous_takes_the_freed_slot(self):
        step, ttft = self._fifth(static=False)
        self.assertEqual(step, 21)
        self.assertLess(ttft, 1.5)

    def test_a_modest_gain_on_the_fixtures_eight_answers(self):
        base = repo_tokens(PROMPT)
        lengths = [int(x) for x in bt.val("static_answer_lengths")]
        times = {}
        for static in (True, False):
            cache = bt.new_cache(A.pool_bytes)
            sched = bt.Scheduler(cache, max_num_seqs=4, static=static)
            bt.warm(sched, [base])
            seqs = [bt.Seq(str(i), base + repo_tokens(50, seed=50 + i), n) for i, n in enumerate(lengths)]
            for s in seqs:
                sched.submit(s)
            sched.run()
            times[static] = max(s.outputs[-1] for s in seqs)
        self.assertEqual(sched.steps, 310)
        self.assertTrue(1.1 < times[True] / times[False] < 1.5, times)


class Section73(unittest.TestCase):
    """The replay on the harness's own schedule. The pool decides which wait the follow-ups pay."""

    def test_on_a_pool_that_fits_the_paste_the_threshold_cuts_the_freeze(self):
        a = argparse.Namespace(pool_bytes=int(5.12 * GIB), efficiency=0.6)    # 5.5 GB
        ra, rb = bt.replay("A", a), bt.replay("B", a)
        self.assertLess(ra["paste_queue_time_s"], 1)
        self.assertAlmostEqual(ra["paste_ttft_s"], 9, delta=2)             # sixteen steps near 0.6 s
        self.assertLess(rb["followup_ttft_p99_s"], ra["followup_ttft_p99_s"])
        self.assertLess(rb["followup_ttft_p99_s"], 1.5)
        self.assertAlmostEqual(rb["total_output_tokens_per_s"], ra["total_output_tokens_per_s"], delta=2)

    def test_on_the_estimated_pool_the_paste_waits_for_memory(self):
        ra, rb, rc = (bt.replay(l, A) for l in "ABC")
        self.assertGreater(ra["paste_queue_time_s"], 5)
        self.assertIsNotNone(ra["paste_free_blocks_when_blocked"])
        self.assertLess(ra["paste_free_blocks_when_blocked"], ra["paste_blocks_needed"])
        self.assertAlmostEqual(rb["followup_ttft_p99_s"], ra["followup_ttft_p99_s"], delta=5)   # no help
        self.assertLess(rc["followup_ttft_p99_s"], 5)                       # priority passes the waiting paste


class Table74(unittest.TestCase):
    """The shared-prefix sweep: 59 to 121 ms, 17 to 50 tokens/s, operating point 4, $11.7 against $4.73."""

    @classmethod
    def setUpClass(cls):
        pts = [int(x) for x in bt.val("sweepshared_points")]
        cls.rows = {r["n"]: r for r in bt.sweep(pts, lambda n: bt.shared_prefix_prompts(n, 50, seed=1), A)}

    def test_step_and_throughput_columns(self):
        for n, step, tps in ((1, 59, 17), (2, 72, 28), (3, 84, 36), (4, 96, 42), (5, 108, 46), (6, 121, 50)):
            self.assertAlmostEqual(self.rows[n]["tpot_p50_ms"], step, delta=1.5, msg=n)
            self.assertAlmostEqual(self.rows[n]["tokens_per_s"], tps, delta=1, msg=n)

    def test_operating_point_is_four(self):
        under = [n for n, r in self.rows.items() if r["tpot_p99_ms"] <= bt.TARGET_MS]
        self.assertEqual(max(under), 4)

    def test_dollars_per_million(self):
        self.assertAlmostEqual(self.rows[1]["dollars_per_million"], 11.7, delta=0.1)
        self.assertAlmostEqual(self.rows[4]["dollars_per_million"], 4.73, delta=0.05)
        self.assertAlmostEqual(self.rows[1]["dollars_per_million"] / self.rows[4]["dollars_per_million"], 2.5, delta=0.1)

    def test_short_context_ceiling(self):                   # section 7.4: 32 at 4k, 60 ms, 538 tokens/s, $0.37
        ctx = int(bt.val("sweep4k_prompt_tokens"))
        r = bt.sweep([32], lambda n: ([repo_tokens(ctx, seed=i + 1) for i in range(n)],
                                      [repo_tokens(ctx, seed=i + 1) for i in range(n)]), A)[0]
        self.assertAlmostEqual(r["tpot_p50_ms"], 60, delta=1.5)
        self.assertAlmostEqual(r["tokens_per_s"], 538, delta=5)
        self.assertAlmostEqual(r["dollars_per_million"], 0.37, delta=0.01)


if __name__ == "__main__":
    unittest.main(verbosity=1)
