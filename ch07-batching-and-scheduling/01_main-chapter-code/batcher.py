#!/usr/bin/env python3
"""A continuous batcher built from scratch: vLLM v0.30.0's scheduler step, as chapter 7 reads it.

It is the second part of a serving engine chapter 1 promised you would build. The loop
turns once per token. Each step serves the running list first, in admission order, then
admits from the waiting queue with whatever step budget is left, under two caps: the
sequence cap (--max-num-seqs) and the step budget (--max-num-batched-tokens). A
long-prefill threshold caps how much of one prompt a step may take. Admission is a memory
decision made on chapter 6's paged cache, and a full pool preempts the last request
admitted. Each step's time is the chapters' own arithmetic: bytes over the L4's bandwidth,
or operations over its dense peak, whichever is longer.

  python3 batcher.py            every demonstration below, in the chapter's order
  python3 batcher.py step       one decode step at batch 1, 2, 4, 8 at 32k in fp8 (section 7.1, table 7.1)
  python3 batcher.py static     a sealed batch of four against the per-step rebuild (section 7.2, figure 7.3)
  python3 batcher.py replay     the team replay: runs A, B and C on the harness's own schedule (section 7.3)
  python3 batcher.py sweep      --max-num-seqs 1 to 6 over one shared 120k prefix, and the price (sections 7.4, 7.5)

  --pool-gib 4.66               the KV pool in GiB, as vLLM prints it; default is chapter 6's 5.0 GB estimate
  --efficiency 0.6              the share of the L4's dense peak prefill kernels reach (section 7.3: 50 to 75 percent)

Standard library only, with chapter 6's kvcache.py and this chapter's measure/ch7lib.py and
measure/traffic.json, so the laptop replay and the L4 replay share one arrival schedule.
A few seconds on a laptop.
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "ch06-kv-cache" / "01_main-chapter-code"))
sys.path.insert(0, str(HERE / "measure"))
from kvcache import ESTIMATED_POOL_BYTES, GIB, PROMPT, PagedKVCache, repo_tokens  # noqa: E402
from kvcache import Request as CacheRequest  # noqa: E402
import ch7lib as lib  # noqa: E402

TRAFFIC = json.loads((HERE / "measure" / "traffic.json").read_text(encoding="utf-8"))


def val(key):
    return TRAFFIC[key]["value"]


# The card and the model, by the chapters' arithmetic. Each line names its source.
WEIGHTS_STREAMED = 14.1e9          # chapter 2: the 15.2 GB checkpoint minus the embedding table
BANDWIDTH = 300e9                  # NVIDIA's L4 datasheet, bytes per second
PEAK_FLOPS = 121e12                # dense bf16, the same datasheet
PARAMS = 7.6e9                     # Qwen2.5-7B's model card
HIDDEN, LAYERS = 3584, 28          # config.json
FP8_BYTES_PER_TOKEN = 28_672       # chapter 6, section 6.6
STEP_BUDGET_DEFAULT = 2048         # --max-num-batched-tokens on a card under 70 GB (section 7.2)
MAX_NUM_SEQS_DEFAULT = 256         # --max-num-seqs, the L4's default (section 7.2)
ANSWER = int(val("completion_tokens"))        # 180
PRICE = float(val("price_per_hour_usd"))       # 0.71, the L4 on demand
TARGET_MS = float(val("tpot_target_p99_ms"))   # 100, MLPerf's Server scenario


# ------------------------------------------------------------------ the batcher

class Seq:
    """One request as the scheduler sees it."""

    def __init__(self, name, prompt, max_tokens, arrival=0.0, priority=0):
        self.name, self.prompt, self.max_tokens = name, list(prompt), max_tokens
        self.arrival, self.priority = arrival, priority
        self.cache = CacheRequest(name)
        self.computed = 0          # prompt tokens whose keys and values exist, hits included
        self.outputs = []          # the time each output token landed
        self.admitted_at = None
        self.preemptions = 0
        self.blocked_at = None                 # first time the pool refused it
        self.free_blocks_when_blocked = None

    @property
    def prefilled(self):
        return self.computed == len(self.prompt)

    @property
    def done(self):
        return len(self.outputs) == self.max_tokens

    @property
    def context(self):
        """Tokens a step reads for this sequence: everything in its cache so far."""
        return self.computed + len(self.outputs)

    def needs(self):
        return 1 if self.prefilled else len(self.prompt) - self.computed

    def blocks_needed(self):
        return -(-(len(self.prompt) + self.max_tokens) // 16)

    # chapter 7's three per-request numbers
    def ttft(self):
        return self.outputs[0] - self.arrival

    def queue_time(self):
        return self.admitted_at - self.arrival

    def tpot(self):
        return (self.outputs[-1] - self.outputs[0]) / (len(self.outputs) - 1)

    def itl(self):
        return [b - a for a, b in zip(self.outputs, self.outputs[1:])]


class Scheduler:
    """vLLM v0.30.0's step, in the order section 7.2 spells out."""

    def __init__(self, cache, max_num_seqs=MAX_NUM_SEQS_DEFAULT, max_num_batched_tokens=STEP_BUDGET_DEFAULT,
                 long_prefill_token_threshold=0, policy="fcfs", static=False, efficiency=0.6):
        self.cache = cache
        self.max_num_seqs = max_num_seqs
        self.budget = max_num_batched_tokens
        self.threshold = long_prefill_token_threshold
        self.policy = policy
        self.static = static               # section 7.2's sealed batch: admit only into an empty step
        self.efficiency = efficiency
        self.running, self.waiting, self.finished = [], [], []
        self.now = 0.0
        self.steps, self.preemptions, self.max_waiting = 0, 0, 0
        self.running_batch = []            # sequences per step, for the 32k sweep

    def submit(self, seq):
        self.waiting.append(seq)

    def _chunk(self, seq, budget):
        """How much of this request one step may take: the rest of its prompt, capped by the
        long-prefill threshold when it is set, then by the step budget left."""
        n = seq.needs()
        if self.threshold and n > 1:
            n = min(n, self.threshold)
        return min(n, budget)

    def _preempt_last(self):
        victim = self.running.pop()
        self.cache.free(victim.cache)
        # Its progress resets to zero: the prompt it recomputes now includes what it generated.
        victim.prompt = victim.prompt + [2_000_000 + i for i in range(len(victim.outputs))]
        victim.computed = 0
        victim.preemptions += 1
        self.preemptions += 1
        self.waiting.insert(0, victim)
        return victim

    def _queue(self):
        if self.policy == "priority":
            return sorted(self.waiting, key=lambda s: (s.priority, s.arrival))
        return list(self.waiting)

    def step(self):
        budget = self.budget
        scheduled = []
        # 1. the running list first, in admission order
        for seq in list(self.running):
            if budget == 0:
                break
            if seq.prefilled:                                   # decode: one new cache slot
                while not self.cache.append(seq.cache, [3_000_000 + seq.context]):
                    if self._preempt_last() is seq:
                        break
                if seq not in self.running:
                    continue
            n = self._chunk(seq, budget)
            scheduled.append((seq, n))
            budget -= n
        # 2. then the waiting queue, with the budget that is left
        sealed = self.static and bool(self.running)           # a static batch admits only into an empty step
        for seq in self._queue():
            if budget == 0 or len(self.running) >= self.max_num_seqs or sealed:
                break
            if not self.cache.admit(seq.cache, seq.prompt):      # reserve_full_isl: all of it, or wait
                if seq.blocked_at is None:
                    seq.blocked_at = self.now
                    seq.free_blocks_when_blocked = len(self.cache.free_queue)
                break
            seq.computed = min(seq.cache.hit_tokens, len(seq.prompt) - 1)   # hits skip prefill
            self.waiting.remove(seq)
            self.running.append(seq)
            seq.admitted_at = self.now
            n = self._chunk(seq, budget)
            scheduled.append((seq, n))
            budget -= n
        self.max_waiting = max(self.max_waiting, len(self.waiting))
        dt = self.step_time(scheduled)
        self.now += dt
        self.steps += 1
        self.running_batch.append(len(scheduled))
        # 3. the step ran: prompts advance, and every sequence past its prompt emits one token
        for seq, n in scheduled:
            if seq.prefilled:
                seq.outputs.append(self.now)
            else:
                seq.computed += n
                if seq.prefilled:
                    seq.outputs.append(self.now)                # the last prefill step emits token one
            if seq.done:
                self.running.remove(seq)
                self.cache.free(seq.cache)
                self.finished.append(seq)
        return dt, scheduled

    def step_time(self, scheduled):
        """Section 7.1's division with section 7.3's operation count: the step is whichever
        takes longer, moving its bytes or doing its arithmetic."""
        if not scheduled:
            return 0.0
        bytes_ = WEIGHTS_STREAMED + sum(s.context * FP8_BYTES_PER_TOKEN for s, _ in scheduled)
        flops = sum(2 * PARAMS * n + 2 * n * (s.context + n) * HIDDEN * LAYERS for s, n in scheduled)
        return max(bytes_ / BANDWIDTH, flops / (PEAK_FLOPS * self.efficiency))

    def run(self, events=()):
        """Drive the loop: submit each (time, seq) as its time comes, idle when nothing waits."""
        pending = sorted(events, key=lambda e: e[0])
        while pending or self.running or self.waiting:
            while pending and pending[0][0] <= self.now:
                self.submit(pending.pop(0)[1])
            if not self.running and not self.waiting:
                self.now = pending[0][0]
                continue
            dt, scheduled = self.step()
            if not scheduled and pending:                        # nothing fits until something ends
                self.now = max(self.now, pending[0][0])


# ------------------------------------------------------------------ traffic

def new_cache(pool_bytes):
    return PagedKVCache(pool_bytes, FP8_BYTES_PER_TOKEN)


def warm(sched, prompts):
    """What the harness does before timing: one max_tokens=1 request per prompt, so the
    prefix sits in the pool and later requests hit it."""
    for i, p in enumerate(prompts):
        sched.submit(Seq(f"warm-{i}", p, 1))
    sched.run()
    sched.finished.clear()
    sched.steps, sched.running_batch = 0, []
    sched.now = 0.0


def shared_prefix_prompts(n, new_tokens, seed=0):
    prefix = repo_tokens(int(val("prefix_tokens")))
    tails = [repo_tokens(int(val("tail_tokens")), seed=s + 2) for s in range(n)]
    return [prefix + tails[s] for s in range(n)], \
           [prefix + tails[s] + repo_tokens(new_tokens, seed=1000 + 10 * seed + s) for s in range(n)]


def ms(x):
    return f"{x * 1000:.0f} ms"


# ------------------------------------------------------------------ demonstrations

def demo_step(a):
    ctx = int(val("sweep32k_prompt_tokens"))     # 32,588 + the 180-token answer is 32k
    print(f"one decode step, Qwen2.5-7B on the L4, {ctx:,}-token sessions, fp8 cache, by the bytes alone")
    print(f"  weights streamed each step: {WEIGHTS_STREAMED / 1e9:.1f} GB; each session's cache: "
          f"{ctx * FP8_BYTES_PER_TOKEN / 1e9:.2f} GB")
    print(f"\n  {'batch':>5} {'bytes per step':>15} {'step':>8} {'tokens/s':>9}  pool")
    for n in (1, 2, 4, 8):
        cache = new_cache(a.pool_bytes)
        sched = Scheduler(cache, max_num_seqs=n, efficiency=a.efficiency)
        seqs = [Seq(f"s{i}", repo_tokens(ctx, seed=i + 1), ANSWER) for i in range(n)]
        warm(sched, [s.prompt for s in seqs])
        for s in seqs:
            sched.submit(s)
        sched.run()
        decode_steps = [s for s in seqs if s.done]
        tpot = lib.percentile([s.tpot() for s in decode_steps], 50)
        running = max(sched.running_batch)
        fit = "" if running == n else (f"the pool holds {running} of {n}; the rest wait, and the warm-up "
                                        f"evicted {n - running} prefixes, which prefill cold")
        print(f"  {n:>5} {(WEIGHTS_STREAMED + running * ctx * FP8_BYTES_PER_TOKEN) / 1e9:>12.1f} GB "
              f"{ms(tpot):>8} {running / tpot:>9.0f}  {fit}")
    print("\nEach added session costs its own cache read; the weight read is shared (section 7.1).")


def demo_static(a):
    lengths = [int(x) for x in val("static_answer_lengths")]
    b = int(val("static_batch"))
    nf = int(val("followup_new_tokens"))
    base = repo_tokens(PROMPT)                      # the mini-session's prompt
    print(f"eight follow-ups on the mini-session's prompt, answers {lengths}, four slots")
    results = {}
    for mode in ("static", "continuous"):
        cache = new_cache(a.pool_bytes)
        sched = Scheduler(cache, max_num_seqs=b, static=(mode == "static"), efficiency=a.efficiency)
        warm(sched, [base])
        seqs = [Seq(f"{mode}-{i}", base + repo_tokens(nf, seed=50 + i), n) for i, n in enumerate(lengths)]
        for s in seqs:
            sched.submit(s)
        sched.run()
        end = max(s.outputs[-1] for s in seqs)
        toks = sum(len(s.outputs) for s in seqs)
        results[mode] = (end, toks / end, sched.steps)
        print(f"\n{mode}: {'batches of four, the next sent after the slowest ends' if mode == 'static' else 'all eight sent together, --max-num-seqs 4'}")
        print(f"  total completion time {end:.1f} s, {toks / end:.0f} output tokens/s, {sched.steps} steps")
        if mode == "static":
            waste = sum(max(lengths[i:i + b]) * b - sum(lengths[i:i + b]) for i in range(0, len(lengths), b))
            print(f"  slot-steps wasted: {waste} of {sum(max(lengths[i:i + b]) * b for i in range(0, len(lengths), b))}; "
                  f"the 20-token answer's slot alone sits empty for {max(lengths) - min(lengths)} steps")
    print(f"\ncontinuous over static: {results['static'][0] / results['continuous'][0]:.2f}x on completion time")
    # figure 7.3: a fifth request arrives at step 2
    print("\na fifth request arriving at step 2, same four answers in the slots:")
    for mode in ("static", "continuous"):
        cache = new_cache(a.pool_bytes)
        sched = Scheduler(cache, max_num_seqs=b, static=(mode == "static"), efficiency=a.efficiency)
        warm(sched, [base])
        four = [Seq(f"{i}", base + repo_tokens(nf, seed=60 + i), n) for i, n in enumerate(lengths[:b])]
        fifth = Seq("fifth", base + repo_tokens(nf, seed=70), 20)
        for s in four:
            sched.submit(s)
        sched.step()                                  # step 1: prefill, token one for all four
        sched.step()                                  # step 2: the fifth arrives
        fifth.arrival = sched.now
        sched.submit(fifth)
        while not fifth.outputs:
            sched.step()
        print(f"  {mode:>10}: first token on step {sched.steps}, after {fifth.ttft():.1f} s")
    print("\nContinuous batching refills a finished slot on the next step (section 7.2).")


RUNS = {
    "A": dict(max_num_batched_tokens=STEP_BUDGET_DEFAULT, long_prefill_token_threshold=0),
    "B": dict(max_num_batched_tokens=8192, long_prefill_token_threshold=2048),
    "C": dict(max_num_batched_tokens=STEP_BUDGET_DEFAULT, long_prefill_token_threshold=0, policy="priority"),
}
RUN_NAMES = {"A": "vLLM's defaults", "B": "step budget 8,192, long-prefill threshold 2,048",
             "C": "--scheduling-policy priority, paste at 1"}


def replay(label, a, seed=None):
    seed = int(val("seed")) if seed is None else seed
    sessions = int(val("sessions"))
    nf, paste_n = int(val("followup_new_tokens")), int(val("cold_paste_tokens"))
    prio = val("runC_priorities") if label == "C" else {"followup": 0, "paste": 0}
    cache = new_cache(a.pool_bytes)
    sched = Scheduler(cache, efficiency=a.efficiency, **RUNS[label])
    warm_prompts, _ = shared_prefix_prompts(sessions, nf)
    warm(sched, warm_prompts)
    events = []
    for t, kind, s, i in lib.arrival_schedule(TRAFFIC, seed):
        if kind == "paste":
            seq = Seq("paste", repo_tokens(paste_n, seed=99), int(val("cold_paste_max_tokens")), t, prio["paste"])
        else:
            seq = Seq(f"followup-{s}-{i}", warm_prompts[s] + repo_tokens(nf, seed=1000 + 100 * s + i),
                      ANSWER, t, prio["followup"])
        events.append((t, seq))
    sched.run(events)
    fus = [s for s in sched.finished if s.name.startswith("followup")]
    paste = next(s for s in sched.finished if s.name == "paste")
    first_send = min(s.arrival for s in sched.finished)
    end = max(s.outputs[-1] for s in sched.finished)
    itl = [g for s in fus for g in s.itl()]
    return {
        "followups": len(fus),
        "followup_ttft_p50_s": lib.percentile([s.ttft() for s in fus], 50),
        "followup_ttft_p99_s": lib.percentile([s.ttft() for s in fus], 99),
        "followup_queue_time_p50_s": lib.percentile([s.queue_time() for s in fus], 50),
        "followup_itl_p50_ms": lib.percentile(itl, 50) * 1000,
        "followup_itl_p99_ms": lib.percentile(itl, 99) * 1000,
        "paste_ttft_s": paste.ttft(),
        "paste_queue_time_s": paste.queue_time(),
        "paste_blocks_needed": paste.blocks_needed(),
        "paste_free_blocks_when_blocked": paste.free_blocks_when_blocked,
        "total_output_tokens_per_s": sum(len(s.outputs) for s in sched.finished) / (end - first_send),
        "preemptions": sched.preemptions,
        "max_waiting": sched.max_waiting,
        "max_kv_cache_usage": None,
    }


def demo_replay(a):
    sessions = int(val("sessions"))
    print(f"{sessions} sessions over one cached {int(val('prefix_tokens')):,}-token repository send "
          f"{val('followup_new_tokens')}-token follow-ups for {val('replay_duration_s'):.0f} s; "
          f"a cold {int(val('cold_paste_tokens')):,}-token paste lands at {val('paste_at_s'):.0f} s "
          f"(measure/traffic.json, seed {val('seed')}, the schedule the L4 replay uses)")
    rows = {label: replay(label, a) for label in ("A", "B", "C")}
    print(f"\n  {'':34} {'run A':>10} {'run B':>10} {'run C':>10}")
    for key, name, fmt in (
        ("followup_ttft_p50_s", "follow-ups' TTFT p50", "{:.2f} s"),
        ("followup_ttft_p99_s", "follow-ups' TTFT p99", "{:.2f} s"),
        ("followup_queue_time_p50_s", "follow-ups' queue time p50", "{:.2f} s"),
        ("followup_itl_p50_ms", "follow-ups' ITL p50", "{:.0f} ms"),
        ("followup_itl_p99_ms", "follow-ups' ITL p99", "{:.0f} ms"),
        ("paste_ttft_s", "cold paste TTFT", "{:.2f} s"),
        ("paste_queue_time_s", "cold paste queue time", "{:.2f} s"),
        ("total_output_tokens_per_s", "total output tokens/s", "{:.1f}"),
        ("preemptions", "preemptions", "{}"),
    ):
        print(f"  {name:34} " + " ".join(f"{fmt.format(rows[l][key]):>10}" for l in ("A", "B", "C")))
    print(f"\n  A: {RUN_NAMES['A']}; B: {RUN_NAMES['B']}; C: {RUN_NAMES['C']}")
    print(f"  {rows['A']['followups']} follow-ups per run; pool {a.pool_bytes / 1e9:.2f} GB")
    pa = rows["A"]
    if pa["paste_free_blocks_when_blocked"] is not None:
        print(f"\n  the paste needs {pa['paste_blocks_needed']:,} blocks and found "
              f"{pa['paste_free_blocks_when_blocked']:,} free beside the live sessions, so it waited "
              f"{pa['paste_queue_time_s']:.1f} s for answers to end. Under fcfs every follow-up behind it waited too: "
              f"a memory wait, which no threshold shortens. Rerun with --pool-gib 5.12 (5.5 GB) to see the prefill freeze instead.")
    print("\nIn run A the paste takes sixteen whole steps and the follow-ups queue outside. In run B each "
          "step carries a 2,048-token slice and 6,144 tokens of budget for everyone else (section 7.3).")


def sweep(points, prompts_for, a, warm_each=True):
    rows = []
    for n in points:
        cache = new_cache(a.pool_bytes)
        sched = Scheduler(cache, max_num_seqs=n, efficiency=a.efficiency)
        warm_prompts, prompts = prompts_for(n)
        if warm_each:
            warm(sched, warm_prompts)
        seqs = [Seq(f"s{i}", p, ANSWER) for i, p in enumerate(prompts)]
        for s in seqs:
            sched.submit(s)
        sched.run()
        end = max(s.outputs[-1] for s in seqs)
        tps = n * ANSWER / end
        rows.append({"n": n, "tpot_p50_ms": lib.percentile([s.tpot() for s in seqs], 50) * 1000,
                     "tpot_p99_ms": lib.percentile([s.tpot() for s in seqs], 99) * 1000,
                     "tokens_per_s": tps, "answers_per_s": n / end,
                     "running_batch_max": max(sched.running_batch), "preemptions": sched.preemptions,
                     "dollars_per_million": lib.dollars_per_million(PRICE, tps), "pool_usage": cache.usage})
    return rows


def demo_sweep(a):
    pts = [int(x) for x in val("sweepshared_points")]
    nf = int(val("followup_new_tokens"))
    rows = sweep(pts, lambda n: shared_prefix_prompts(n, nf, seed=1), a)
    print(f"--max-num-seqs sweep over one shared {int(val('prefix_tokens')):,}-token prefix with "
          f"{int(val('tail_tokens')):,}-token tails, fp8, {ANSWER}-token answers (table 7.4)")
    print(f"\n  {'max-num-seqs':>12} {'step':>8} {'tokens/s':>9} {'TPOT p99':>9} {'$/M output tokens':>18}  target {TARGET_MS:.0f} ms")
    op = None
    for r in rows:
        under = r["tpot_p99_ms"] <= TARGET_MS
        op = r["n"] if under else op
        print(f"  {r['n']:>12} {r['tpot_p50_ms']:>6.0f} ms {r['tokens_per_s']:>9.1f} {r['tpot_p99_ms']:>6.0f} ms "
              f"{r['dollars_per_million']:>18.2f}  {'under' if under else 'over'}")
    at = {r["n"]: r for r in rows}
    print(f"\n  operating point: the largest --max-num-seqs under the target, {op}")
    print(f"  dollars per million output tokens: ${at[1]['dollars_per_million']:.2f} at batch 1, "
          f"${at[op]['dollars_per_million']:.2f} at the operating point, "
          f"{at[1]['dollars_per_million'] / at[op]['dollars_per_million']:.1f}x apart")
    print(f"  the same card empty half the day: ${2 * at[op]['dollars_per_million']:.2f}")
    print(f"  answers per second at the operating point: {at[op]['answers_per_s']:.2f}, "
          f"about {at[op]['answers_per_s'] * 60:.0f} a minute; plan for 70 percent, "
          f"about {at[op]['answers_per_s'] * 60 * 0.7:.0f}")
    # short context: the ceiling
    n4, ctx4 = int(val("sweep4k_points")[-1]), int(val("sweep4k_prompt_tokens"))
    r4 = sweep([n4], lambda n: ([repo_tokens(ctx4, seed=i + 1) for i in range(n)],
                                 [repo_tokens(ctx4, seed=i + 1) for i in range(n)]), a)[0]
    print(f"\n  short context, {n4} sessions at 4k: {r4['tpot_p50_ms']:.0f} ms a step, "
          f"{r4['tokens_per_s']:.0f} tokens/s, ${r4['dollars_per_million']:.2f} per million: "
          f"the ceiling for chat-shaped work")
    # long context without a shared prefix: memory sets the batch
    pts32 = [int(x) for x in val("sweep32k_points")]
    ctx32 = int(val("sweep32k_prompt_tokens"))
    r32 = sweep(pts32, lambda n: ([repo_tokens(ctx32, seed=i + 1) for i in range(n)],
                                  [repo_tokens(ctx32, seed=i + 1) for i in range(n)]), a)
    print(f"\n  32k sessions with nothing shared, --max-num-seqs {', '.join(map(str, pts32))}:")
    print(f"    running batch: {', '.join(str(r['running_batch_max']) for r in r32)}")
    print(f"    tokens/s:      {', '.join(f'{r['tokens_per_s']:.0f}' for r in r32)}")
    print(f"    TPOT p99:      {', '.join(f'{r['tpot_p99_ms']:.0f} ms' for r in r32)}")
    print("\nThe latency target caps the shared-prefix batch before memory does; at 32k the pool caps it "
          "first, and the sequence cap never binds (section 7.4).")


DEMOS = [("step", demo_step), ("static", demo_static), ("replay", demo_replay), ("sweep", demo_sweep)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demo", nargs="?", choices=[d for d, _ in DEMOS])
    ap.add_argument("--pool-gib", type=float)
    ap.add_argument("--efficiency", type=float, default=0.6)
    a = ap.parse_args(argv)
    a.pool_bytes = int(a.pool_gib * GIB) if a.pool_gib else ESTIMATED_POOL_BYTES
    for name, fn in DEMOS:
        if a.demo and a.demo != name:
            continue
        print(f"=== {name}")
        fn(a)
        print()


if __name__ == "__main__":
    main()
